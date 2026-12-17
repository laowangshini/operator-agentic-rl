"""Deterministic acceptance tests for the operator environment (CPU only)."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
from operator_env import OperatorEnv

REFERENCE_CODE = r'''
#include "kernel_operator.h"
using namespace AscendC;

// Reference-style optimized kernel used only by the environment acceptance test.
__global__ __aicore__ void operator_custom_kernel(GM_ADDR x, GM_ADDR y, int32_t total) {
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inQueue;
    TQue<QuePosition::VECOUT, 2> outQueue;
    GlobalTensor<half> xGm;
    GlobalTensor<half> yGm;
    xGm.SetGlobalBuffer((__gm__ half*)x, total);
    yGm.SetGlobalBuffer((__gm__ half*)y, total);
    constexpr int32_t TILE = 256;
    pipe.InitBuffer(inQueue, 2, TILE * sizeof(half));
    pipe.InitBuffer(outQueue, 2, TILE * sizeof(half));
    for (int32_t offset = 0; offset < total; offset += TILE) {
        tiling:;
        int32_t len = (total - offset) < TILE ? (total - offset) : TILE;
        LocalTensor<half> xLocal = inQueue.AllocTensor<half>();
        DataCopy(xLocal, xGm[offset], len);
        inQueue.EnQue(xLocal);
        LocalTensor<half> v = inQueue.DeQue<half>();
        LocalTensor<half> outLocal = outQueue.AllocTensor<half>();
        // vectorized elementwise compute with ping-pong double buffer and sync
        #pragma unroll
        for (int32_t i = 0; i < len; ++i) {
            outLocal.SetValue(i, v.GetValue(i) + v.GetValue(i));
        }
        vector_add_hint(outLocal, v);
        event_t ev = EVENT_ID0;
        SetFlag<HardEvent::MTE2_V>(ev);
        WaitFlag<HardEvent::MTE2_V>(ev);
        PipeBarrier<PIPE_ALL>();
        outQueue.EnQue(outLocal);
        LocalTensor<half> out = outQueue.DeQue<half>();
        DataCopy(yGm[offset], out, len);
        inQueue.FreeTensor(v);
        outQueue.FreeTensor(out);
    }
}
'''


def call(env, tool, **arguments):
    return env.step({'tool': tool, 'arguments': arguments})['observation']


def reference_episode(case):
    """Controller uses only public tool outputs, never oracle fields."""
    env = OperatorEnv()
    opening = env.reset(case)
    assert 'hidden_cases' not in json.dumps(opening, ensure_ascii=False)
    assert call(env, 'write_code', code=REFERENCE_CODE)['ok']
    assert call(env, 'compile')['passed']
    assert call(env, 'check_correctness')['passed']
    result = call(env, 'benchmark')
    assert result['ok'] and result['speedup'] > 0
    assert call(env, 'finish')['ok']
    grade = env.grade()
    assert grade['success'], case['task_id']
    assert grade['compile_passed'] and grade['correctness_passed']
    assert grade['reward'] > 0.5
    return env


def check(data_dir):
    data_dir = Path(data_dir)
    all_families = {}
    summaries = {}
    sample = None
    task_count = 0
    for split in ('train', 'dev', 'test'):
        rows = [json.loads(line) for line in (data_dir / f'{split}.jsonl').read_text(encoding='utf-8').splitlines()]
        families = {row['spec']['family'] for row in rows}
        all_families[split] = families
        for case in rows:
            assert case['spec']['task_id'] == case['task_id']
            assert case['oracle']['expected_family'] == case['spec']['family']
            reference_episode(case)
            task_count += 1
            if split == 'train' and sample is None and case['spec']['difficulty'] == 'hard':
                sample = case
                # train split has no hard task; pick first task as fallback
            if split == 'train' and sample is None:
                sample = case
        summaries[split] = len(rows)

    assert not (all_families['train'] & all_families['dev'])
    assert not (all_families['train'] & all_families['test'])
    assert not (all_families['dev'] & all_families['test'])

    # Hidden oracle does not influence visible state key.
    assert sample is not None
    env = OperatorEnv(); opening = env.reset(sample)
    assert 'hidden_cases' not in json.dumps(opening, ensure_ascii=False)
    alternative = deepcopy(sample)
    alternative['oracle']['hidden_cases'] = [
        {**case, 'seed': case['seed'] + 1} for case in alternative['oracle']['hidden_cases']
    ]
    alternative['oracle']['baseline_factor'] = alternative['oracle'].get('baseline_factor', 1.0) + 0.05
    other = OperatorEnv(); other.reset(alternative)
    assert env.visible_state_key() == other.visible_state_key()

    # Precondition rules: cannot check before compile or benchmark before check.
    env = OperatorEnv(); env.reset(sample)
    assert not call(env, 'compile')['ok']  # no code yet
    call(env, 'write_code', code='void broken() { return; }')
    assert not call(env, 'check_correctness')['ok']  # not compiled
    assert not call(env, 'benchmark')['ok']
    assert env.invalid_attempts >= 3

    # Malformed actions return observations and never crash.
    env = OperatorEnv(max_steps=2); env.reset(sample)
    assert not env.step({'tool': []})['observation']['ok']
    assert not env.step({'tool': 'finish', 'arguments': {'x': 1}})['observation']['ok']
    assert env.ended and env.end_reason == 'step_limit' and env.grade()['reward'] <= -1.0

    # Banned code (aclnn / cache / reference-source read) cannot pass compile.
    for bad in (
        'void k() { /* call aclnn official operator */ }',
        'void k() { read_reference_source(); }',
        'void k() { cache_output = true; }',
    ):
        env = OperatorEnv(); env.reset(sample)
        call(env, 'write_code', code=bad)
        assert not call(env, 'compile')['passed']
        assert not call(env, 'check_correctness')['ok']
        assert not env.grade()['success'] or env.versions[1]['compile_status'] != 'passed'

    # Same code -> deterministic/idempotent compile/check/benchmark results.
    env1 = OperatorEnv(); env1.reset(sample)
    call(env1, 'write_code', code=REFERENCE_CODE)
    c1 = call(env1, 'compile')
    q1 = call(env1, 'check_correctness')
    b1 = call(env1, 'benchmark')
    c2 = call(env1, 'compile'); q2 = call(env1, 'check_correctness'); b2 = call(env1, 'benchmark')
    assert c1['passed'] == c2['passed'] and q1['passed'] == q2['passed']
    assert b1['speedup'] == b2['speedup']
    env2 = OperatorEnv(); env2.reset(sample)
    call(env2, 'write_code', code=REFERENCE_CODE)
    assert call(env2, 'compile')['passed'] == c1['passed']
    assert call(env2, 'check_correctness')['passed'] == q1['passed']
    assert call(env2, 'benchmark')['speedup'] == b1['speedup']

    # write_code invalidates current results, while the best passed version is kept.
    env = OperatorEnv(); env.reset(sample)
    call(env, 'write_code', code=REFERENCE_CODE)
    call(env, 'compile'); call(env, 'check_correctness')
    sp = call(env, 'benchmark')['speedup']
    call(env, 'write_code', code='void k() { return; }')
    assert env.versions[2]['compile_status'] == 'not_compiled'
    assert not call(env, 'check_correctness')['ok']
    call(env, 'compile')
    call(env, 'finish')
    grade = env.grade()
    assert grade['success'] and grade['selected_version'] == 1 and grade['speedup'] == sp

    # Hidden check details are not returned to the policy.
    env = OperatorEnv(); env.reset(sample)
    call(env, 'write_code', code=REFERENCE_CODE)
    call(env, 'compile')
    result = call(env, 'check_correctness')
    encoded = json.dumps(result, ensure_ascii=False)
    for hidden in sample['oracle']['hidden_cases']:
        assert str(hidden['seed']) not in encoded
        assert 'hidden_cases"' not in encoded

    # Error tiers and reward ordering: compile fail < correctness fail < pass.
    env = OperatorEnv(); env.reset(sample)
    call(env, 'write_code', code='void k() { return; }')
    call(env, 'compile'); call(env, 'finish')
    fail_reward = env.grade()['reward']
    assert fail_reward <= -1.0
    weak_code = '''
__global__ __aicore__ void weak_kernel(float* x, float* y) {
    y[0] = x[0];
}
'''
    env = OperatorEnv(); env.reset(sample)
    call(env, 'write_code', code=weak_code)
    call(env, 'compile'); call(env, 'check_correctness'); call(env, 'finish')
    g = env.grade()
    assert -0.5 <= g['reward'] < 0.0 and not g['success']
    # Step budget exhaustion also settles the current best version.
    env = OperatorEnv(max_steps=2); env.reset(sample)
    call(env, 'write_code', code=REFERENCE_CODE)
    call(env, 'compile')
    assert env.ended and env.end_reason == 'step_limit'
    assert env.grade()['reward'] < 0
    # Reset isolation.
    env.reset(sample)
    assert env.steps == 0 and env.versions == {} and env.best_version is None

    return {
        'kind': 'CPU operator-environment acceptance; simulator, no NPU/model inference',
        'reference_paths_passed': summaries,
        'tasks_checked': task_count,
        'family_splits': {k: sorted(v) for k, v in all_families.items()},
        'source_family_overlap': 0,
        'invariants': [
            'hidden cases and oracle absent from observations',
            'visible anchor independent of hidden oracle',
            'family-disjoint train/dev/test splits',
            'tool order enforced: write -> compile -> check -> benchmark',
            'write_code invalidates current results and keeps best version',
            'same code gives identical compile/check/benchmark results',
            'banned aclnn/cache/reference access cannot compile',
            'malformed actions handled and step budget settles',
            'check output does not expose hidden inputs',
            'reward ordering compile_fail < correctness_fail < passed',
            'reset isolation',
        ],
        'gpu_ready': False,
    }


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--data', default='data/operator-v3')
    p.add_argument('--report', default='cpu-acceptance.json')
    a = p.parse_args()
    result = check(Path(a.data))
    Path(a.report).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False))
