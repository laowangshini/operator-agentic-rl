"""Create a deterministic operator-task dataset before any model scoring.

The task taxonomy follows public operator families (elementwise, reduction,
fusion/attention; inspired by ops-math and CANN Bench).  This reference pack
constructs task instances locally so the project is runnable offline; replace
this generator with an exporter from ops-math/CANN Bench for real experiments.
Splits are separated by operator family: no family appears in two splits.
"""
from pathlib import Path
import hashlib
import json
import random

# family -> public specification profile
FAMILIES = {
    # train families: elementwise + reduction
    'add': {
        'difficulty': 'easy',
        'formula': 'y = x1 + x2',
        'shapes': [[1024], [4096], [8, 256], [16, 1024], [32, 512]],
        'dtypes': ['float16', 'float32'],
    },
    'mul': {
        'difficulty': 'easy',
        'formula': 'y = x1 * x2',
        'shapes': [[1024], [4096], [8, 256], [16, 1024], [32, 512]],
        'dtypes': ['float16', 'float32'],
    },
    'relu': {
        'difficulty': 'easy',
        'formula': 'y = max(x, 0)',
        'shapes': [[1024], [8192], [16, 512], [32, 1024]],
        'dtypes': ['float16', 'bfloat16', 'float32'],
    },
    'reduce_sum': {
        'difficulty': 'medium',
        'formula': 'y = sum(x, axis=-1)',
        'shapes': [[8, 1024], [64, 512], [128, 4096], [4, 2048, 64]],
        'dtypes': ['float16', 'float32'],
    },
    'reduce_max': {
        'difficulty': 'medium',
        'formula': 'y = max(x, axis=-1)',
        'shapes': [[8, 1024], [64, 512], [128, 4096], [4, 2048, 64]],
        'dtypes': ['float16', 'float32'],
    },
    'softmax': {
        'difficulty': 'medium',
        'formula': 'y = softmax(x, axis=-1)',
        'shapes': [[8, 1024], [64, 512], [32, 2048], [4, 1024, 64]],
        'dtypes': ['float16', 'bfloat16'],
    },
    # dev families: unseen elementwise/activation + normalization
    'sigmoid': {
        'difficulty': 'easy',
        'formula': 'y = 1 / (1 + exp(-x))',
        'shapes': [[1024], [4096], [16, 512], [32, 1024]],
        'dtypes': ['float16', 'float32'],
    },
    'gelu': {
        'difficulty': 'medium',
        'formula': 'y = gelu(x)',
        'shapes': [[1024], [4096], [16, 512], [32, 1024]],
        'dtypes': ['float16', 'bfloat16', 'float32'],
    },
    'layernorm': {
        'difficulty': 'hard',
        'formula': 'y = (x - mean(x, axis=-1)) / sqrt(var(x, axis=-1) + eps) * gamma + beta',
        'shapes': [[8, 256], [16, 512], [32, 1024]],
        'dtypes': ['float16', 'float32'],
    },
    # test families: held-out fusion / attention families
    'fused_add_rmsnorm': {
        'difficulty': 'hard',
        'formula': 'y = rmsnorm(x + residual)',
        'shapes': [[8, 256], [16, 512], [32, 1024]],
        'dtypes': ['float16', 'bfloat16'],
    },
    'matmul_bias_relu': {
        'difficulty': 'hard',
        'formula': 'y = relu(x @ w + bias)',
        'shapes': [[64, 64, 64], [128, 128, 64], [32, 256, 128]],
        'dtypes': ['float16', 'bfloat16'],
    },
    'flash_attention': {
        'difficulty': 'hard',
        'formula': 'y = softmax(QK^T / sqrt(d)) V',
        'shapes': [[2, 8, 128, 64], [1, 16, 256, 64], [4, 4, 512, 128]],
        'dtypes': ['float16', 'bfloat16'],
    },
}

SPLIT_FAMILIES = {
    'train': ['add', 'mul', 'relu', 'reduce_sum', 'reduce_max', 'softmax'],
    'dev': ['sigmoid', 'gelu', 'layernorm'],
    'test': ['fused_add_rmsnorm', 'matmul_bias_relu', 'flash_attention'],
}

SPLIT_COUNTS = {'train': 3072, 'dev': 192, 'test': 384}
SEED = 20261216


def _tolerance(dtype):
    if dtype == 'float32':
        return {'rtol': 1e-4, 'atol': 1e-4}
    if dtype == 'bfloat16':
        return {'rtol': 2e-2, 'atol': 2e-2}
    return {'rtol': 1e-2, 'atol': 1e-2}


def _make_case(rng, split, family, index):
    profile = FAMILIES[family]
    difficulty = profile['difficulty']
    shape = list(rng.choice(profile['shapes']))
    dtype = rng.choice(profile['dtypes'])
    task_id = 'OP-' + rng.randbytes(8).hex()
    constraints = [
        '使用 Ascend C 实现，不能调用同名 aclnn 内置算子',
        '不能缓存输出，不能读取参考实现源码或外部文件',
        '测速会随机更换输入地址与数据，不能依赖固定地址缓存',
        '先编译通过，再对拍通过，才能测速',
    ]
    if difficulty == 'hard':
        constraints.append('需要处理分块/tiling 与流水同步，避免整张量一次搬运')
    spec = {
        'task_id': task_id,
        'op_name': family,
        'family': family,
        'difficulty': difficulty,
        'description': f"实现并优化 Ascend C 算子 {family}: {profile['formula']}",
        'formula': profile['formula'],
        'input_shapes': [shape],
        'dtypes': [dtype],
        'tolerance': _tolerance(dtype),
        'baseline': 'reference implementation (kept on host)',
        'constraints': constraints,
    }
    # Hidden test material never enters reset()/step() observations.
    hidden_cases = []
    for j in range(3):
        hidden_cases.append({
            'seed': rng.randrange(1, 2**31),
            'shape': list(rng.choice(profile['shapes'])),
            'dtype': rng.choice(profile['dtypes']),
            'note': f'hidden-case-{j}',
        })
    oracle = {
        'hidden_cases': hidden_cases,
        'reference_implementation': 'host-side only; not exposed to policy',
        'baseline_factor': round(rng.uniform(0.90, 1.10), 4),
        'expected_family': family,
        'expected_difficulty': difficulty,
    }
    return {'task_id': task_id, 'split': split, 'spec': spec, 'oracle': oracle}


def build(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(SEED)
    report = {
        'version': 'operator-v1',
        'source': 'Locally constructed task instances over public operator families '
                  '(ops-math / CANN Bench style); no vendor hidden tests or real customer data.',
        'seed': SEED,
        'family_splits': SPLIT_FAMILIES,
        'splits': {},
        'limitation': 'Reference implementation uses a deterministic local compile/'
                      'correctness/benchmark simulator; real experiments should swap in '
                      'actual Ascend C tooling and public benchmark task exports. '
                      'Splits are disjoint by operator family, not a guarantee of real-hardware generalization.',
    }
    all_ids = set()
    for split, count in SPLIT_COUNTS.items():
        families = SPLIT_FAMILIES[split]
        if count % len(families):
            raise ValueError('split count must be divisible by family count')
        per_family = count // len(families)
        rows = []
        for family in families:
            for i in range(per_family):
                row = _make_case(rng, split, family, i)
                if row['task_id'] in all_ids:
                    raise RuntimeError('duplicated task id')
                all_ids.add(row['task_id'])
                rows.append(row)
        rng.shuffle(rows)
        payload = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows).encode()
        path = output / f'{split}.jsonl'
        if path.exists() and path.read_bytes() != payload:
            raise RuntimeError(f'Refusing to replace dataset: {path}')
        path.write_bytes(payload)
        report['splits'][split] = {
            'tasks': count,
            'families': {family: per_family for family in families},
            'difficulty': {
                level: sum(1 for r in rows if r['spec']['difficulty'] == level)
                for level in ('easy', 'medium', 'hard')
            },
            'sha256': hashlib.sha256(payload).hexdigest(),
        }
    (output / 'manifest.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    return report


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--output', default='data/operator-v3')
    a = p.parse_args()
    print(json.dumps(build(a.output), ensure_ascii=False))
