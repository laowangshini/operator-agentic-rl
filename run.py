"""算子智能体项目统一入口：训练、评价、导出。

默认只打印运行计划；传入 --execute 才会真正启动 GPU 训练/评价。
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

PROJECT = Path(__file__).resolve().parent
TRAINING = PROJECT / 'training'
ENV_DIR = PROJECT / 'environment'
UPSTREAM = PROJECT / 'reference/verl-agent'


def main():
    parser = argparse.ArgumentParser(description='先预览运行计划；加 --execute 才启动模型。')
    parser.add_argument('action', choices=['sft', 'train', 'evaluate', 'export'])
    parser.add_argument('--python', default=sys.executable, help='本项目独立 GPU 环境的 Python')
    parser.add_argument('--model', type=Path, help='本地模型目录：训练用底模，评价也可用训练后模型')
    parser.add_argument('--checkpoint', type=Path, help='开发集选出的原生 global_step 目录')
    parser.add_argument('--split', choices=['dev', 'test'], default='dev')
    parser.add_argument('--data-root', type=Path, help='数据根目录，默认项目内 data/')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--execute', action='store_true')
    args = parser.parse_args()
    if args.action == 'sft' and (args.checkpoint or args.split == 'test'):
        parser.error('SFT 训练只使用训练集和开发集。')
    if args.action == 'train' and args.split == 'test':
        parser.error('RL 训练只使用训练集和开发集；--checkpoint 可用于续训。')
    if args.action == 'export' and not args.checkpoint:
        parser.error('导出需要 --checkpoint。')
    if args.action != 'export' and not args.model:
        parser.error('请用 --model 指向本地模型目录。')
    output = args.output.resolve()
    data_root = (args.data_root or PROJECT / 'data').resolve()
    plan = {
        'experiment': 'operator-gigpo', 'action': args.action, 'split': args.split,
        'model': str(args.model.resolve()) if args.model else None,
        'checkpoint': str(args.checkpoint.resolve()) if args.checkpoint else None,
        'data_root': str(data_root), 'output': str(output), 'python': args.python,
        'external_model_api': False, 'execute': args.execute,
        'training': {
            'stage': 'agentic_sft_then_gigpo' if args.action == 'sft' else 'gigpo',
            'maximum_updates': 96, 'development_every': 8, 'minimum_updates': 24,
            'patience': 3, 'tasks_per_batch': 4, 'trajectories_per_task': 8, 'max_steps': 8,
            'sft_epochs': 2 if args.action == 'sft' else None,
        },
    }
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if not args.execute:
        return
    if sys.platform != 'linux':
        parser.error('训练和模型评价使用 Linux GPU 环境；CPU 可运行数据生成和环境校验。')
    if output.exists():
        parser.error('输出目录已经存在，请为本次运行选择新目录。')
    if args.model and not (args.model / 'config.json').is_file():
        parser.error('模型目录缺少 config.json，请先完成资源准备。')
    if args.checkpoint and not (args.checkpoint / 'actor').is_dir():
        parser.error('请选择包含 actor/ 的原生检查点，不是 HF 导出目录。')
    if args.action != 'export' and not (data_root / 'operator-v3/train.jsonl').is_file():
        parser.error('缺少数据，请先执行: python3 environment/prepare_data.py --output data/operator-v3')

    import fcntl
    runtime = PROJECT / 'runtime'
    runtime.mkdir(exist_ok=True)
    with (runtime / 'gpu.lock').open('a') as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error('已有训练任务正在使用 GPU，请等待它结束。')
        output.mkdir(parents=True)
        (output / 'plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding='utf-8')
        env = {
            **os.environ, 'HF_HUB_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1',
            'CUDA_VISIBLE_DEVICES': '0', 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4',
            'TOKENIZERS_PARALLELISM': 'false', 'PYTHONUNBUFFERED': '1',
        }
        if args.action == 'export':
            command = [args.python, str(UPSTREAM / 'scripts/model_merger.py')]
            env['PYTHONPATH'] = str(UPSTREAM)
            command += ['merge', '--backend', 'fsdp',
                        '--local_dir', str(args.checkpoint.resolve() / 'actor'),
                        '--target_dir', str(output / 'model')]
            env['CUDA_VISIBLE_DEVICES'] = ''
        elif args.action == 'sft':
            env['PYTHONPATH'] = os.pathsep.join([str(ENV_DIR), str(PROJECT / 'harness'),
                                                 str(TRAINING), str(UPSTREAM)])
            sft_data = data_root / 'operator-sft'
            if not (sft_data / 'train.parquet').is_file():
                prep = subprocess.run(
                    [args.python, str(PROJECT / 'scripts/prepare_sft_data.py'),
                     '--data', str(data_root / 'operator-v3'), '--output', str(sft_data), '--parquet'],
                    cwd=PROJECT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                if prep.returncode:
                    raise SystemExit('SFT 数据生成失败：' + prep.stdout[-2000:])
            # Single-process distributed init: the trainer calls
            # torch.distributed.init_process_group() directly; provide the
            # minimal env:// rendezvous variables for world_size=1.
            env.setdefault('RANK', '0')
            env.setdefault('LOCAL_RANK', '0')
            env.setdefault('WORLD_SIZE', '1')
            env.setdefault('MASTER_ADDR', '127.0.0.1')
            env.setdefault('MASTER_PORT', '29500')
            command = [
                args.python, '-m', 'verl.trainer.fsdp_sft_trainer',
                '--config-path', str(PROJECT / 'configs'),
                '--config-name', 'operator_sft',
                f'data.train_files={sft_data / "train.parquet"}',
                f'data.val_files={sft_data / "dev.parquet"}',
                'data.multiturn.enable=true',
                'data.multiturn.messages_key=messages',
                'data.max_length=4096',
                f'model.partial_pretrain={args.model.resolve()}',
                f'trainer.default_local_dir={output / "sft"}',
                'trainer.project_name=operator-sft',
                'trainer.experiment_name=operator_sft',
                'trainer.total_epochs=2',
                'trainer.logger=[console]',
            ]
        else:
            env['OPERATOR_MODEL_PATH'] = str(args.model.resolve())
            env['OPERATOR_DATA_ROOT'] = str(data_root)
            command = [args.python, str(TRAINING / 'run_experiment.py'), '--mode',
                       'train' if args.action == 'train' else 'evaluate',
                       '--output', str(output / 'experiment'), '--split', args.split,
                       '--data-root', str(data_root)]
            if args.checkpoint:
                command += ['--checkpoint', str(args.checkpoint.resolve())]
        state = {'status': 'running', 'started_at': time.time(), 'command': command}
        child = None
        try:
            with (output / 'run.log').open('w', encoding='utf-8') as log:
                child = subprocess.Popen(command, cwd=PROJECT, env=env, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
                state['pid'] = child.pid
                (output / 'state.json').write_text(json.dumps(state, indent=2), encoding='utf-8')
                default_timeout = 86400 if args.action in ('sft', 'train') else 7200
                timeout = int(os.environ.get('OPERATOR_STAGE_TIMEOUT_SECONDS', default_timeout))
                code = child.wait(timeout=None if timeout <= 0 else timeout)
                state.update(status='completed' if code == 0 else 'failed', exit_code=code)
        except BaseException as error:
            state.update(status='interrupted', error=type(error).__name__)
            if child and child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=45)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
            raise
        finally:
            state['finished_at'] = time.time()
            (output / 'state.json').write_text(json.dumps(state, indent=2), encoding='utf-8')
        if state.get('exit_code'):
            raise SystemExit(state['exit_code'])
        print('运行结束，请查看输出目录中的评价与检查点。')


if __name__ == '__main__':
    main()
