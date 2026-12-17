"""逐步操作/校验算子环境，不调用模型或 GPU。

用法（在项目根目录）：
  python3 environment/run_environment.py --verify --output results/environment-check.json
  python3 environment/run_environment.py --case 0 --output results/reference-task.json
  python3 environment/run_environment.py --interactive --case 0 --output results/my-task.json
"""
import argparse
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
sys.path.insert(0, str(HERE))
from operator_env import OperatorEnv
from verify_environment import check, reference_episode


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--verify', action='store_true', help='检查全部数据上的算子环境约束，不测量模型能力')
    p.add_argument('--interactive', action='store_true', help='自己输入工具动作')
    p.add_argument('--case', type=int, default=0, help='训练集任务索引')
    p.add_argument('--data', type=Path, default=PROJECT / 'data',
                   help='数据根目录（包含 operator-v3）')
    p.add_argument('--output', type=Path, default=PROJECT / 'results/my-environment.json')
    a = p.parse_args()
    data = a.data.resolve() / 'operator-v3'
    if not (data / 'train.jsonl').is_file():
        p.error('缺少数据，请先执行: python3 environment/prepare_data.py --output data/operator-v3')
    if a.output.exists():
        p.error('输出文件已存在，请用 --output 选择新文件。')
    if a.verify:
        report = check(data)
    else:
        cases = [json.loads(line) for line in (data / 'train.jsonl').read_text(encoding='utf-8').splitlines()]
        if not 0 <= a.case < len(cases):
            p.error('案例索引超出训练集范围。')
        case = cases[a.case]
        env = OperatorEnv()
        initial = env.reset(case)
        print(json.dumps(initial, ensure_ascii=False, indent=2))
        if a.interactive:
            print('输入工具 JSON，例如 {"tool":"write_code","arguments":{"code":"..."}}；输入 q 退出。')
            while not env.ended:
                try:
                    raw = input('动作 > ')
                    if raw.strip() == 'q':
                        break
                    action = json.loads(raw)
                except json.JSONDecodeError:
                    print('请输入合法 JSON。')
                    continue
                except EOFError:
                    break
                print(json.dumps(env.step(action), ensure_ascii=False, indent=2))
        else:
            # Fixed reference controller illustrates the interface, not a trained policy.
            env = reference_episode(case)
        report = {'mode': 'manual' if a.interactive else 'reference_controller',
                  'task_id': case['task_id'], 'family': case['spec']['family'],
                  'difficulty': case['spec']['difficulty'],
                  'initial_observation': initial,
                  'events': env._events, 'grade': env.grade(), 'model_called': False}
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print('结果文件：', a.output)


if __name__ == '__main__':
    main()
