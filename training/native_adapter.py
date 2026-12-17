"""Adapter for the pinned verl-agent environment-manager contract (operator task).

The upstream collector, probability calculation, masks and GiGPO objective are
unchanged.  Environment payloads carry IDs only; hidden test cases stay on the
host.  Step anchors come from OperatorEnv's coarse visible-state tags.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from operator_env import OperatorEnv
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'harness'))
from operator_harness import OperatorHarness


class OperatorBatch:
    def __init__(self, data_root, split, group_n, max_steps=8):
        if split not in ('train', 'dev', 'test'):
            raise ValueError('Unknown split')
        self.path = Path(data_root) / f'{split}.jsonl'
        self.fingerprint = hashlib.sha256(self.path.read_bytes()).hexdigest()
        self.cases = {r['task_id']: r for r in map(json.loads, self.path.read_text().splitlines())}
        self.split, self.group_n, self.max_steps = split, group_n, max_steps
        self.envs = []
        self.harnesses = []
        self.task_ids = []
        self.batch_number = 0
        self._stats = {}
        self._stats_batch = None
        self.trace_root = Path(os.environ['OPERATOR_TRACE_DIR']) if os.environ.get('OPERATOR_TRACE_DIR') else None

    def record(self, event):
        # Host-side observations for checking behavior, never added to the prompt.
        if self.trace_root is None:
            return
        self.trace_root.mkdir(parents=True, exist_ok=True)
        with (self.trace_root / f'{self.split}-{os.getpid()}.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'time': time.time(), 'split': self.split,
                                     'batch': self.batch_number, **event}, ensure_ascii=False) + '\n')

    def _finalize_collision_stats(self):
        if self._stats_batch is None:
            return
        total = sum(self._stats.values())
        matched = sum(count for count in self._stats.values() if count >= 2)
        groups_ge2 = sum(1 for count in self._stats.values() if count >= 2)
        max_group = max(self._stats.values(), default=0)
        pair_hits = sum(count * (count - 1) // 2 for count in self._stats.values())
        by_task = {}
        for (task_id, _anchor), count in self._stats.items():
            by_task[task_id] = by_task.get(task_id, 0) + count
        total_pairs = sum(n * (n - 1) // 2 for n in by_task.values())
        self.record({
            'event': 'collision_stats',
            'stats_batch': self._stats_batch,
            'total_steps': total,
            'matched_steps': matched,
            'step_match_rate': round(matched / total, 6) if total else 0.0,
            'pair_hits': pair_hits,
            'total_pairs': total_pairs,
            'collision_rate': round(pair_hits / total_pairs, 6) if total_pairs else 0.0,
            'groups': len(self._stats),
            'groups_ge2': groups_ge2,
            'max_group': max_group,
        })

    def reset(self, kwargs):
        if any(not e.ended for e in self.envs):
            raise RuntimeError('Active episodes must finish before reset')
        self._finalize_collision_stats()
        specs = list(kwargs)
        if not specs or len(specs) % self.group_n:
            raise ValueError('Invalid group size')
        for i, item in enumerate(specs):
            if set(item) != {'task_id', 'split', 'fingerprint'} or item['split'] != self.split \
                    or item['fingerprint'] != self.fingerprint:
                raise ValueError('Wrong data identity or nonpublic fields')
            if item != specs[(i // self.group_n) * self.group_n]:
                raise ValueError('A trajectory group mixes tasks')
        self.envs = []
        self.harnesses = []
        self.task_ids = []
        self.batch_number += 1
        self._stats = {}
        self._stats_batch = self.batch_number
        for item in specs:
            env = OperatorEnv(self.max_steps)
            harness = OperatorHarness(env)
            opening = harness.reset(self.cases[item['task_id']])
            self.envs.append(env)
            self.harnesses.append(harness)
            self.task_ids.append(item['task_id'])
            self.record({'event': 'reset', 'slot': len(self.envs) - 1,
                         'task_id': item['task_id'], 'observation': opening})
        return self.observations(), [self.info(i) for i in range(len(self.envs))]

    def info(self, i):
        env = self.envs[i]
        return {'data_source': 'operator_v1', 'task_id': self.task_ids[i],
                'won': bool(env.grade()['success']) if env.ended else False,
                'end_reason': env.end_reason}

    def observations(self):
        texts = [h.model_text() for h in self.harnesses]
        return {'text': texts, 'image': None,
                'anchor': [e.visible_state_key() for e in self.envs]}

    def step(self, text_actions):
        if len(text_actions) != len(self.envs):
            raise ValueError('One response per slot required')
        rewards, dones, infos = [], [], []
        for i, (env, text) in enumerate(zip(self.envs, text_actions)):
            if env.ended:
                rewards.append(0.0)
                dones.append(True)
                infos.append({**self.info(i), 'is_action_valid': True,
                              'already_done': True, 'tool_calling': False})
                continue
            # Harness owns parsing, tool dispatch, observation write-back and
            # failure-step classification.  Anchor is captured before env.step.
            transition = self.harnesses[i].step(text)
            decision_anchor = transition['anchor']
            key = (self.task_ids[i], decision_anchor)
            self._stats[key] = self._stats.get(key, 0) + 1
            result = transition['result']
            self.record({
                'event': 'step', 'slot': i, 'task_id': self.task_ids[i],
                'step': transition['step'],
                'anchor': decision_anchor, 'anchor_tags': transition['anchor_tags'],
                'response': text, 'result': result,
                'step_failed': transition['step_failed'],
                'grade': env.grade() if env.ended else None,
            })
            rewards.append(float(env.grade()['reward']) if env.ended else 0.0)
            dones.append(env.ended)
            action = transition['action']
            infos.append({**self.info(i),
                          'is_action_valid': bool(result['observation'].get('ok', False)),
                          'step_failed': bool(transition['step_failed']),
                          'tool_calling': isinstance(action, dict) and action.get('tool') != 'finish'})
        return self.observations(), rewards, dones, infos

    def success_evaluator(self, **kwargs):
        if any(not e.ended for e in self.envs):
            raise RuntimeError('Collector stopped before environment termination')
        return {'success_rate': [float(e.grade()['success']) for e in self.envs]}

    def close(self):
        for env in self.envs:
            if not env.ended:
                env.ended, env.end_reason = True, 'manager_closed'
        self._finalize_collision_stats()


def make_envs(config):
    import numpy as np
    from agent_system.environments.base import EnvironmentManagerBase
    if config.env.env_name != 'operator_v1':
        raise ValueError('Wrong environment')
    if config.actor_rollout_ref.rollout.n != 1:
        raise ValueError('Grouping is owned by env.rollout.n')

    class Manager(EnvironmentManagerBase):
        def __init__(self, core):
            self.core = core
            self.envs = core

        def reset(self, kwargs):
            return self.core.reset(kwargs)

        def step(self, actions):
            obs, r, d, i = self.core.step(actions)
            return obs, np.asarray(r, dtype=np.float32), np.asarray(d, dtype=bool), i

        def success_evaluator(self, **kwargs):
            return {k: np.asarray(v, dtype=np.float32)
                    for k, v in self.core.success_evaluator(**kwargs).items()}

        def close(self):
            self.core.close()

    evaluation_split = config.env.operator.get('evaluation_split', 'dev')
    if evaluation_split == 'test' and not config.trainer.get('val_only', False):
        raise ValueError('Test tasks cannot be used while training')
    return tuple(
        Manager(OperatorBatch(config.env.operator.data_root, s, n, config.env.max_steps))
        for s, n in [('train', config.env.rollout.n), (evaluation_split, 1)]
    )


def install():
    from dataset_compat import install as repair_dataset_classifier
    repair_dataset_classifier()
    from sampling_compat import install as repair_sampling_mode
    repair_sampling_mode()
    import agent_system.environments as package
    import agent_system.environments.env_manager as manager
    package.make_envs = make_envs
    manager.make_envs = make_envs
    from operator_monitor import install as install_monitor
    install_monitor()


def export_rows(data_root, output, splits=('train', 'dev', 'test')):
    import pyarrow as pa
    import pyarrow.parquet as pq
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result = {}
    for split in splits:
        core = OperatorBatch(data_root, split, 1)
        rows = [{
            'data_source': 'operator_v1',
            'ability': 'operator_optimization',
            'prompt': [{'role': 'user', 'content': c['spec']['description']}],
            'env_kwargs': {'task_id': tid, 'split': split, 'fingerprint': core.fingerprint},
            'extra_info': {'task_id': tid, 'split': split, 'need_tools_kwargs': False},
        } for tid, c in core.cases.items()]
        path = output / f'{split}.parquet'
        if path.exists():
            if pq.read_table(path).to_pylist() != rows:
                raise RuntimeError('Existing native dataset differs')
        else:
            pq.write_table(pa.Table.from_pylist(rows), path)
        assert pq.read_table(path).to_pylist() == rows
        result[split] = {'rows': len(rows), 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    (output / 'manifest.json').write_text(json.dumps(result, indent=2))
    return result
