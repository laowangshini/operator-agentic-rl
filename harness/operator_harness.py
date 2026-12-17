"""Explicit operator Agent Harness: context formatting, action parsing, tool
dispatch, observation write-back and failure-step detection.

Kept separate from the verl-agent rollout collector and from OperatorEnv so the
same harness can be reused by training adapters, local evaluation and remote
tool-service deployments.
"""
import json


def format_history(history):
    return ('Read the conversation and output exactly one JSON object with tool and arguments.\n'
            + json.dumps(history, ensure_ascii=False))


def parse_action(text):
    """Parse one model action JSON object; never raise on malformed output."""
    try:
        action = json.loads(text)
    except (ValueError, TypeError):
        return {}, False
    if not isinstance(action, dict):
        return {}, False
    return action, True


def is_step_failed(tool, observation):
    """Classify a tool step as failed for failure-aware credit assignment.

    Failed here means compile/check/benchmark returned failed or the action was
    invalid; business feedback failures remain normal environment observations
    and are not treated as invalid-action penalties.
    """
    if not isinstance(observation, dict) or observation.get('ok') is False:
        return True
    if tool in ('compile', 'check_correctness', 'benchmark') and observation.get('passed') is False:
        return True
    return False


def update_history(history, model_text, observation):
    history.append({'role': 'assistant', 'content': model_text})
    history.append({'role': 'tool', 'content': observation})


class OperatorHarness:
    """Per-episode harness wrapping one OperatorEnv instance."""

    def __init__(self, env, max_history_chars=12000):
        self.env = env
        self.max_history_chars = max_history_chars
        self.history = []
        self.events = []

    def reset(self, case):
        opening = self.env.reset(case)
        self.history = [{'role': 'user', 'content': opening}]
        self.events = []
        return opening

    def model_text(self):
        return format_history(self.history)

    def step(self, text_action):
        """Execute one model output and return harness transition metadata."""
        decision_anchor = self.env.visible_state_key()
        decision_tags = self.env.visible_state_tags()
        action, parsed = parse_action(text_action)
        if not parsed:
            action = {}
        result = self.env.step(action)
        observation = result['observation']
        tool = action.get('tool') if isinstance(action, dict) else None
        failed = is_step_failed(tool, observation)
        update_history(self.history, text_action, observation)
        record = {
            'step': self.env.steps,
            'anchor': decision_anchor,
            'anchor_tags': decision_tags,
            'action': action,
            'tool': tool,
            'result': result,
            'step_failed': failed,
        }
        self.events.append(record)
        return record

    def ended(self):
        return self.env.ended
