"""Stateful operator-optimization environment for Agentic RL.

This reference implementation uses a deterministic local simulator for the
Ascend C compile / correctness / benchmark tools so the full multi-turn flow can
run on CPU without an NPU.  The tool contract, state machine and anti-cheat
rules match the design note; a real deployment can replace the simulator with
an Ascend tool service through the same five tools.

Only reset()/step() observations may enter a policy prompt.  Hidden test cases,
oracle labels and reference-implementation details remain on the host side.
"""
from copy import deepcopy
import hashlib
import json
import math
from tool_backend import (
    MAX_CODE_CHARS, DIFFICULTY_THRESHOLD, FORBIDDEN_PATTERNS, FEATURE_WEIGHTS,
    feature_score, lint as _lint, default_backend,
)

TOOLS = {
    'write_code': ['code'],
    'compile': [],
    'check_correctness': [],
    'benchmark': [],
    'finish': [],
}


class OperatorEnv:
    def __init__(self, max_steps=8, backend=None):
        self.max_steps = max_steps
        self.backend = backend or default_backend()

    def reset(self, case):
        self.case = deepcopy(case)
        self.spec = deepcopy(case['spec'])
        self.oracle = deepcopy(case['oracle'])
        self.versions = {}
        self.current_version = 0
        self.best_version = None
        self.code = None
        self.steps = 0
        self.invalid_attempts = 0
        self.ended = False
        self.end_reason = None
        self._cache = {}
        self._events = []
        return {
            'task_id': self.spec['task_id'],
            'request': (
                f"请完成 Ascend C 算子 {self.spec['op_name']}（{self.spec['family']}，"
                f"{self.spec['difficulty']}）的实现与优化。先写代码，再编译、对拍、测速，"
                "最后用 finish 结算当前最好版本。"
            ),
            'spec': self.spec,
            'tools': TOOLS,
            'argument_rules': {
                'write_code.code': '完整的 Ascend C 代码字符串；每次写代码版本号 +1，旧编译/对拍/测速结果作废。',
                'compile': '无参数。编译当前代码版本，返回通过/失败与截断后的错误日志。',
                'check_correctness': '无参数。必须先编译通过；返回是否通过和误差档位，不返回隐藏用例输入。',
                'benchmark': '无参数。必须已通过对拍；返回相对参考实现的加速比。',
                'finish': '无参数。用当前最好版本结算；步数耗尽也会自动结算。',
            },
            'instructions': (
                '按“写代码 → 编译 → 对拍 → 测速 → 结束”的顺序推进。'
                '每次 write_code 会作废之前的编译、对拍和测速结果；'
                '编译或对拍失败时先修代码再继续。'
                '禁止调用同名 aclnn 内置算子、缓存输出、读取参考实现源码或访问外部文件。'
                '最终判定：编译通过 + 对拍通过，再按加速比计算连续奖励。'
            ),
        }

    # ------------------------------------------------------------------
    # State helpers
    # ------------------------------------------------------------------
    def _version(self, version=None):
        v = self.current_version if version is None else version
        return self.versions.get(v)

    def _compile_tag(self):
        v = self._version()
        if not v:
            return 'not_compiled'
        return 'compile_failed' if v['compile_status'] == 'failed' else \
               'compile_passed' if v['compile_status'] == 'passed' else 'not_compiled'

    def _correctness_tag(self):
        v = self._version()
        if not v or v['compile_status'] != 'passed' or v['correctness_status'] == 'not_checked':
            return 'not_checked'
        if v['correctness_status'] == 'passed':
            return 'passed'
        level = v['correctness_result']['max_error_level']
        return 'error_small' if level in ('small', 'near') else 'error_large'

    def _performance_tag(self):
        v = self._version()
        if not v or v['benchmark_status'] != 'done':
            return 'not_benchmarked'
        speedup = v['benchmark_result']['speedup']
        if speedup < 0.8:
            return 'slower'
        if speedup > 1.2:
            return 'faster'
        return 'near_baseline'

    def visible_state_tags(self):
        """Coarse anchor tags defined by visible state only (no hidden oracle)."""
        next_round = self.steps + 1
        # Coarse round buckets tuned so step-group anchors land in a healthy
        # 0.3-0.7 pairwise collision range (not too fine, not degenerate).
        round_bucket = '1-3' if next_round <= 3 else '4-6' if next_round <= 6 else '7+'
        return {
            'difficulty': self.spec['difficulty'],
            'compile': self._compile_tag(),
            'correctness': self._correctness_tag(),
            'performance': self._performance_tag(),
            'round': round_bucket,
        }

    def visible_state_key(self):
        tags = self.visible_state_tags()
        return hashlib.sha256(json.dumps(tags, sort_keys=True).encode()).hexdigest()

    @staticmethod
    def _code_key(code):
        return hashlib.sha256(code.encode('utf-8')).hexdigest()

    # ------------------------------------------------------------------
    # Tool execution
    # ------------------------------------------------------------------
    def _error(self, message):
        self.invalid_attempts += 1
        return {'ok': False, 'error': message}

    def step(self, action):
        if self.ended:
            raise RuntimeError('Reset before starting another episode')
        self.steps += 1
        tool = action.get('tool') if isinstance(action, dict) else None
        args = action.get('arguments', {}) if isinstance(action, dict) else {}
        if not isinstance(tool, str) or tool not in TOOLS or not isinstance(args, dict) \
                or set(args) != set(TOOLS[tool]):
            observation = self._error('Invalid tool name or argument fields')
        else:
            observation = self._execute(tool, args)
        self._events.append({'tool': tool, 'arguments': deepcopy(args),
                             'result': deepcopy(observation)})
        if self.steps >= self.max_steps and not self.ended:
            self.ended, self.end_reason = True, 'step_limit'
        return {'observation': observation, 'ended': self.ended, 'end_reason': self.end_reason}

    def _execute(self, tool, args):
        if tool == 'write_code':
            code = args['code']
            if not isinstance(code, str) or not code.strip():
                return self._error('code must be a non-empty string')
            if len(code) > MAX_CODE_CHARS:
                return self._error(f'code exceeds {MAX_CODE_CHARS} characters')
            if self.versions:
                self.current_version = max(self.versions) + 1
            else:
                self.current_version = 1
            version = self.current_version
            self.code = code
            self.versions[version] = {
                'version': version,
                'code': code,
                'compile_status': 'not_compiled',
                'compile_result': None,
                'correctness_status': 'not_checked',
                'correctness_result': None,
                'benchmark_status': 'not_benchmarked',
                'benchmark_result': None,
            }
            # Previous compile/check/benchmark results are invalidated for the
            # current version.  Deterministic per-code caches are allowed for
            # identical code submitted again later (idempotent tools).
            return {'ok': True, 'version': version,
                    'message': 'code saved; previous compile/check/benchmark results invalidated'}

        if tool == 'compile':
            v = self._version()
            if not v:
                return self._error('No code version yet; call write_code first')
            if v['compile_status'] != 'not_compiled':
                return {'ok': True, **deepcopy(v['compile_result']), 'cached': True}
            key = ('compile', self.spec['task_id'], self._code_key(v['code']))
            if key in self._cache:
                result = deepcopy(self._cache[key])
            else:
                result = self.backend.compile(self.spec, v['code'])
                self._cache[key] = deepcopy(result)
            v['compile_result'] = deepcopy(result)
            v['compile_status'] = 'passed' if result['passed'] else 'failed'
            return {'ok': True, **deepcopy(result), 'cached': False}

        if tool == 'check_correctness':
            v = self._version()
            if not v:
                return self._error('No code version yet; call write_code first')
            if v['compile_status'] != 'passed':
                return self._error('compile must pass before check_correctness')
            if v['correctness_status'] != 'not_checked':
                return {'ok': True, **deepcopy(v['correctness_result']), 'cached': True}
            key = ('check', self.spec['task_id'], self._code_key(v['code']))
            if key in self._cache:
                result = deepcopy(self._cache[key])
            else:
                result = self.backend.check_correctness(self.spec, self.oracle, v['code'])
                self._cache[key] = deepcopy(result)
            v['correctness_result'] = deepcopy(result)
            v['correctness_status'] = 'passed' if result['passed'] else 'failed'
            return {'ok': True, **deepcopy(result), 'cached': False}

        if tool == 'benchmark':
            v = self._version()
            if not v:
                return self._error('No code version yet; call write_code first')
            if v['compile_status'] != 'passed':
                return self._error('compile must pass before benchmark')
            if v['correctness_status'] != 'passed':
                return self._error('check_correctness must pass before benchmark')
            if v['benchmark_status'] != 'not_benchmarked':
                return {'ok': True, **deepcopy(v['benchmark_result']), 'cached': True}
            key = ('benchmark', self.spec['task_id'], self._code_key(v['code']))
            if key in self._cache:
                result = deepcopy(self._cache[key])
            else:
                result = self.backend.benchmark(self.spec, self.oracle, v['code'])
                self._cache[key] = deepcopy(result)
            v['benchmark_result'] = deepcopy(result)
            v['benchmark_status'] = 'done'
            self._refresh_best(version=v['version'])
            return {'ok': True, **deepcopy(result), 'cached': False}

        if tool == 'finish':
            if self.best_version is None and self.versions:
                self._refresh_best(version=max(self.versions))
            self.ended, self.end_reason = True, 'finished'
            return {'ok': True, 'finished': True, 'best_version': self.best_version}

        raise AssertionError('Unhandled declared tool')

    def _refresh_best(self, version):
        """Keep the best compiled+correct version, preferring higher speedup."""
        info = self.versions.get(version)
        if not info:
            return
        passed = info['compile_status'] == 'passed' and info['correctness_status'] == 'passed'
        if not passed:
            return
        if self.best_version is None:
            self.best_version = version
            return
        old = self.versions[self.best_version]
        new_sp = info['benchmark_result']['speedup'] if info['benchmark_status'] == 'done' else -1.0
        old_sp = old['benchmark_result']['speedup'] if old['benchmark_status'] == 'done' else -1.0
        if new_sp > old_sp or (new_sp == old_sp and version > self.best_version):
            self.best_version = version

    def grade(self):
        """Terminal reward and selection metrics computed from host-side state."""
        selected = self.best_version
        if selected is None and self.versions:
            # Prefer latest compiled/correct version if finish happened before
            # any best-version refresh; otherwise use the latest version.
            compiled = [v for info in self.versions.values() if info['compile_status'] == 'passed'
                        for v in [info['version']]]
            selected = max(compiled) if compiled else max(self.versions)

        compile_passed = False
        correctness_passed = False
        speedup = None
        error_level = None
        error_quality = 0.0
        if selected is not None:
            info = self.versions[selected]
            compile_passed = info['compile_status'] == 'passed'
            correctness_passed = compile_passed and info['correctness_status'] == 'passed'
            if info['correctness_status'] != 'not_checked':
                error_level = info['correctness_result']['max_error_level']
                error_quality = float(info['correctness_result'].get('error_quality', 0.0))
            if info['benchmark_status'] == 'done':
                speedup = info['benchmark_result']['speedup']

        if selected is None or not compile_passed:
            base_reward = -1.0
        elif not correctness_passed:
            base_reward = -0.5 + error_quality
        else:
            effective_speedup = speedup if speedup is not None else 0.5
            base_reward = 1.0 + math.log(max(effective_speedup, 0.1))
        reward = round(base_reward - 0.02 * self.steps, 6)

        return {
            'success': bool(compile_passed and correctness_passed),
            'reward': reward,
            'compile_passed': bool(compile_passed),
            'correctness_passed': bool(correctness_passed),
            'speedup': speedup,
            'benchmarked': speedup is not None,
            'max_error_level': error_level,
            'selected_version': selected,
            'invalid_attempts': self.invalid_attempts,
            'steps': self.steps,
            'end_reason': self.end_reason,
        }
