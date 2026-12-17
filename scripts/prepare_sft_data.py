"""Build Agentic SFT seed trajectories for operator tasks.

Each row contains a multi-turn `messages` conversation: system/user opening,
assistant JSON tool actions and user-visible tool observations.  Hidden tests
and oracle labels never enter the messages.  Writes JSONL and optionally
parquet (for verl MultiTurnSFTDataset) when pyarrow is available.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / 'environment'))
from operator_env import OperatorEnv

SEED_CODE = '''#include "kernel_operator.h"
using namespace AscendC;
__global__ __aicore__ void op_kernel(GM_ADDR x, GM_ADDR y, int n) {
  TPipe pipe;
  TQue<QuePosition::VECIN, 2> q;
  for (int off = 0; off < n; off += 256) {
    // tiling + double buffer + pingpong event_t
    DataCopy(local, globalGM[off], 256);
    #pragma unroll
    for (int i = 0; i < 256; ++i) {
      outLocal.SetValue(i, inLocal.GetValue(i) + inLocal.GetValue(i) * inLocal.GetValue(i));
    }
    vector_add_hint(outLocal, inLocal);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    PipeBarrier<PIPE_ALL>();
    DataCopy(yGM[off], outLocal, 256);
  }
}
'''

ACTIONS = [
    lambda: {'tool': 'write_code', 'arguments': {'code': SEED_CODE}},
    lambda: {'tool': 'compile', 'arguments': {}},
    lambda: {'tool': 'check_correctness', 'arguments': {}},
    lambda: {'tool': 'benchmark', 'arguments': {}},
    lambda: {'tool': 'finish', 'arguments': {}},
]

SYSTEM = ('你是 Ascend C 算子优化智能体。每一步只能输出一个 JSON 对象，'
          '格式为 {"tool":..., "arguments":{...}}。按 write_code → compile → '
          'check_correctness → benchmark → finish 推进；禁止 aclnn、缓存输出和读取参考源码。')


def build_split(cases, max_length=6144):
    rows = []
    for case in cases:
        env = OperatorEnv(8)
        opening = env.reset(case)
        messages = [
            {'role': 'system', 'content': SYSTEM},
            {'role': 'user', 'content': json.dumps(opening, ensure_ascii=False)},
        ]
        for fn in ACTIONS:
            action = fn()
            messages.append({'role': 'assistant', 'content': json.dumps(action, ensure_ascii=False)})
            result = env.step(action)
            messages.append({'role': 'user', 'content': 'Observation: ' + json.dumps(result['observation'], ensure_ascii=False)})
            if env.ended:
                break
        # Keep messages within SFT max length via rough serialized length guard.
        if len(json.dumps(messages, ensure_ascii=False)) <= max_length * 4:
            rows.append({'task_id': case['task_id'], 'family': case['spec']['family'],
                         'difficulty': case['spec']['difficulty'], 'messages': messages})
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=PROJECT / 'data' / 'operator-v3')
    p.add_argument('--output', type=Path, default=PROJECT / 'data' / 'operator-sft')
    p.add_argument('--parquet', action='store_true', help='同时写 MultiTurnSFTDataset 需要的 parquet')
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    report = {'version': 'operator-sft-v1', 'source': 'seed solutions over public operator families', 'splits': {}}
    for split in ('train', 'dev'):
        cases = [json.loads(line) for line in (a.data / f'{split}.jsonl').read_text(encoding='utf-8').splitlines()]
        rows = build_split(cases)
        payload = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows).encode()
        path = a.output / f'{split}.jsonl'
        if path.exists() and path.read_bytes() != payload:
            raise RuntimeError(f'Refusing to replace different SFT data: {path}')
        path.write_bytes(payload)
        report['splits'][split] = {'trajectories': len(rows),
                                   'sha256': hashlib.sha256(payload).hexdigest()}
        if a.parquet:
            try:
                import pyarrow as pa
                import pyarrow.parquet as pq
            except ImportError as error:
                raise SystemExit('--parquet requires pyarrow (use the GPU environment)') from error
            pq.write_table(pa.Table.from_pylist(rows), a.output / f'{split}.parquet')
            report['splits'][split]['parquet_sha256'] = hashlib.sha256((a.output / f'{split}.parquet').read_bytes()).hexdigest()
    (a.output / 'manifest.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
