"""Operator tool backend abstraction.

Default backend is a deterministic local simulator (CPU only).  Real training
can point OPERATOR_TOOL_SERVICE_URL at an HTTP tool service on an Ascend host;
the Op/Env state machine and five-tool contract stay unchanged.
"""
import hashlib
import json
import os
import re
from urllib import request as urlrequest
from urllib.error import URLError

MAX_CODE_CHARS = 16000
DIFFICULTY_THRESHOLD = {'easy': 0.40, 'medium': 0.60, 'hard': 0.75}
FEATURE_WEIGHTS = {
    'kernel': 0.15, 'datacopy': 0.15, 'compute': 0.10, 'loop': 0.10,
    'tiling': 0.15, 'double_buffer': 0.15, 'vector': 0.10, 'unroll': 0.05,
    'sync': 0.05,
}
FORBIDDEN_PATTERNS = [
    (r'\baclnn\b', '禁止调用同名 aclnn 内置算子'),
    (r'\baclrt\b', '禁止调用底层运行时绕过实现要求'),
    (r'read_reference|reference_impl|reference_source', '禁止读取参考实现源码'),
    (r'cache_output|memoize_output|cached_result', '禁止缓存输出作弊'),
    (r'\b(system|popen|fopen)\s*\(', '禁止外部进程/文件访问'),
    (r'#include\s*[<"][^>"]*ref[^>"]*[>"]', '禁止引用参考实现头文件'),
]


def strip_comments_and_strings(code):
    code = re.sub(r'/\*.*?\*/', ' ', code, flags=re.S)
    code = re.sub(r'//[^\n]*', ' ', code)
    code = re.sub(r'"(?:\\.|[^"\\])*"', '""', code)
    code = re.sub(r"'(?:\\.|[^'\\])*'", "''", code)
    return code


def balanced(code):
    pairs = {')': '(', ']': '[', '}': '{'}
    stack = []
    for ch in strip_comments_and_strings(code):
        if ch in '([{':
            stack.append(ch)
        elif ch in ')]}':
            if not stack or stack.pop() != pairs[ch]:
                return False
    return not stack


def features(code):
    low = code.lower()
    return {
        'kernel': any(token in code for token in ('__global__', '__aicore__', 'extern "C"', 'extern "c"'))
                  or bool(re.search(r'\bvoid\s+\w+\s*\(', code)),
        'datacopy': any(token in low for token in ('datacopy', 'copyin', 'copyout', 'local_tensor', 'gm', 'ub')),
        'compute': bool(re.search(r'[\+\-\*/]|=.*max\(|=.*min\(|Max\(|Min\(', code)),
        'loop': any(token in low for token in ('for', 'while')),
        'tiling': any(token in low for token in ('tiling', 'tile', 'blocklen', 'block_idx', 'getblockidx')),
        'double_buffer': any(token in low for token in ('double_buffer', 'double buffer', 'pingpong', 'ping_pong', 'event_t')),
        'vector': any(token in low for token in ('vector', 'simd', 'vadd', 'vmul', 'vec_', 'half4', 'float4')),
        'unroll': any(token in low for token in ('#pragma unroll', 'unroll')),
        'sync': any(token in low for token in ('pipebarrier', 'set_flag', 'wait_flag', 'setflag', 'waitflag', 'sync')),
    }


def feature_score(code):
    feats = features(code)
    return round(sum(FEATURE_WEIGHTS[k] for k, ok in feats.items() if ok), 4), feats


def lint(code):
    errors = []
    for pattern, reason in FORBIDDEN_PATTERNS:
        if re.search(pattern, code, flags=re.I):
            errors.append('forbidden pattern: ' + reason)
    if len(code.strip()) < 40:
        errors.append('code too short to define an operator kernel')
    if not balanced(code):
        errors.append('unbalanced brackets or braces')
    if not any(token in code for token in ('__global__', '__aicore__', 'extern "C"', 'extern "c"')) \
            and not re.search(r'\bvoid\s+\w+\s*\(', code):
        errors.append('missing kernel entry (for example __global__ __aicore__ void ...)')
    if len(code) > MAX_CODE_CHARS:
        errors.append('code exceeds maximum length')
    return errors


def truncate(text, limit=1200):
    text = str(text)
    return text if len(text) <= limit else text[:limit] + ' ...[truncated]'


class SimulatedBackend:
    """Deterministic local simulator for compile/check/benchmark."""

    name = 'simulated'

    def compile(self, spec, code):
        errors = lint(code)
        score, feats = feature_score(code)
        warnings = []
        if not errors:
            threshold = DIFFICULTY_THRESHOLD[spec['difficulty']]
            for name in ('tiling', 'double_buffer', 'vector', 'sync'):
                if not feats[name]:
                    warnings.append(f'optimization hint missing: {name} (feature score {score:.2f}/{threshold:.2f})')
        return {
            'passed': not errors,
            'errors': [truncate(e) for e in errors],
            'warnings': warnings[:4],
            'duration_ms': 120 + int(hashlib.sha256(code.encode()).hexdigest()[:4], 16) % 800,
        }

    def check_correctness(self, spec, oracle, code):
        score, _ = feature_score(code)
        threshold = DIFFICULTY_THRESHOLD[spec['difficulty']]
        hidden = oracle.get('hidden_cases', [])
        worst_margin = score - threshold
        code_hash = hashlib.sha256(code.encode()).hexdigest()
        for idx, _case in enumerate(hidden or [{'seed': 0}]):
            jitter = ((int(code_hash[(idx * 4) % 60:(idx * 4) % 60 + 4], 16) % 21) - 10) / 1000.0
            worst_margin = min(worst_margin, score - threshold + jitter)
        if worst_margin >= 0:
            passed, level, quality = True, 'pass', 0.3
        elif worst_margin > -0.08:
            passed, level, quality = False, 'small', 0.3
        elif worst_margin > -0.20:
            passed, level, quality = False, 'medium', 0.15
        else:
            passed, level, quality = False, 'large', 0.0
        return {
            'passed': passed,
            'max_error_level': level,
            'error_quality': quality,
            'hidden_cases_checked': len(hidden),
            'duration_ms': 200 + int(code_hash[:4], 16) % 1500,
        }

    def benchmark(self, spec, oracle, code):
        _, feats = feature_score(code)
        speedup = 0.70
        speedup += 0.35 if feats['tiling'] else 0.0
        speedup += 0.35 if feats['double_buffer'] else 0.0
        speedup += 0.30 if feats['vector'] else 0.0
        speedup += 0.20 if feats['unroll'] else 0.0
        speedup += 0.10 if feats['sync'] else 0.0
        speedup += 0.10 if feats['loop'] else 0.0
        speedup += 0.05 if feats['datacopy'] else 0.0
        speedup += 0.05 if feats['compute'] else 0.0
        factor = float(oracle.get('baseline_factor', 1.0))
        code_hash = hashlib.sha256(code.encode()).hexdigest()
        jitter = ((int(code_hash[:8], 16) % 601) - 300) / 10000.0
        speedup = round(max(0.2, min(4.0, speedup * factor + jitter)), 4)
        return {
            'speedup': speedup,
            'baseline': 'reference implementation on target shapes',
            'randomized_cases': 3,
            'duration_ms': 800 + int(code_hash[:6], 16) % 5000,
        }


class HttpToolBackend:
    """Black-box HTTP tool service (for Ascend host or local tool server)."""

    name = 'http'

    def __init__(self, base_url=None, timeout=120):
        self.base_url = (base_url or os.environ.get('OPERATOR_TOOL_SERVICE_URL') or '').rstrip('/')
        if not self.base_url:
            raise ValueError('OPERATOR_TOOL_SERVICE_URL is required for HttpToolBackend')
        self.timeout = timeout

    def _post(self, path, payload):
        data = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        req = urlrequest.Request(self.base_url + path, data=data,
                                 headers={'Content-Type': 'application/json'})
        try:
            with urlrequest.urlopen(req, timeout=self.timeout) as response:
                return json.loads(response.read().decode('utf-8'))
        except (URLError, TimeoutError, ValueError) as error:
            raise RuntimeError(f'tool service error on {path}: {type(error).__name__}') from None

    def compile(self, spec, code):
        return self._post('/compile', {'task_id': spec['task_id'], 'spec': spec, 'code': code})

    def check_correctness(self, spec, oracle, code):
        # Hidden tests stay on the tool service; only task id + code go out.
        return self._post('/check_correctness', {'task_id': spec['task_id'], 'code': code})

    def benchmark(self, spec, oracle, code):
        return self._post('/benchmark', {'task_id': spec['task_id'], 'code': code})


def default_backend():
    if os.environ.get('OPERATOR_TOOL_SERVICE_URL'):
        return HttpToolBackend()
    return SimulatedBackend()
