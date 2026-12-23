#!/usr/bin/env python3
"""Versioned, resumable experiment pipeline for operator-agentic-rl.

Features:
- records git commit/diff, config/data/model hashes, environment freeze, GPU info;
- writes metadata/state/registry/summary for every run under outputs/runs/<run>/;
- runs SFT -> GiGPO RL -> base/SFT/RL test -> export with per-stage logs;
- samples nvidia-smi GPU utilization/power into logs/gpu-<stage>.jsonl;
- resumes at completed stage boundaries and never overwrites a previous run.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone

PROJECT = Path(__file__).resolve().parents[1]


def utc_now():
    return datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def sha256_file(path: Path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def run_capture(cmd, cwd=None, timeout=30):
    try:
        p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                           text=True, timeout=timeout)
        return p.returncode, p.stdout.strip()
    except Exception as error:
        return -1, f'{type(error).__name__}: {error}'


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    tmp.replace(path)


def append_jsonl(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(value, ensure_ascii=False, default=str) + '\n')


def git_info():
    git = ['git', '-c', f'safe.directory={PROJECT}', '-C', str(PROJECT)]
    info = {}
    for key, args in {
        'branch': ['branch', '--show-current'],
        'commit': ['rev-parse', 'HEAD'],
        'remote': ['remote', '-v'],
        'status': ['status', '--porcelain'],
    }.items():
        rc, out = run_capture(git + args)
        info[key] = out if rc == 0 else None
    rc, diff = run_capture(git + ['diff', '--binary'])
    info['diff'] = diff if rc == 0 else ''
    return info


def collect_metadata(args, run_root: Path, outputs_root: Path):
    versions = outputs_root / 'versions'
    versions.mkdir(parents=True, exist_ok=True)
    meta = {
        'run_name': args.run_name,
        'created_at': utc_now(),
        'project': str(PROJECT),
        'hostname': socket.gethostname(),
        'python': args.python,
        'shell_python': args.shell_python,
        'args': vars(args),
        'git': git_info(),
    }
    # config and data fingerprints
    files = {}
    for rel in ['configs/operator.yaml', 'configs/operator_sft.yaml',
                'data/operator-v3/manifest.json', 'data/operator-sft/manifest.json']:
        p = PROJECT / rel
        if p.is_file():
            files[rel] = sha256_file(p)
    for split in ['train', 'dev', 'test']:
        p = PROJECT / 'data' / 'operator-v3' / f'{split}.jsonl'
        if p.is_file():
            files[f'data/operator-v3/{split}.jsonl'] = sha256_file(p)
    for split in ['train', 'dev']:
        p = PROJECT / 'data' / 'operator-sft' / f'{split}.jsonl'
        if p.is_file():
            files[f'data/operator-sft/{split}.jsonl'] = sha256_file(p)
    meta['file_sha256'] = files
    # model manifest
    model_path = Path(args.model).resolve()
    model_meta = {'path': str(model_path), 'files': {}}
    for name in ['config.json', 'download-source.json', 'model.safetensors.index.json']:
        p = model_path / name
        if p.is_file():
            model_meta['files'][name] = {'bytes': p.stat().st_size, 'sha256': sha256_file(p)}
    meta['model'] = model_meta
    # env versions
    rc, freeze = run_capture([args.python, '-m', 'pip', 'freeze'], timeout=60)
    (versions / f'{args.run_name}-requirements-frozen.txt').write_text(freeze + '\n', encoding='utf-8')
    meta['pip_freeze_sha256'] = sha256_file(versions / f'{args.run_name}-requirements-frozen.txt')
    # GPU/CPU/disk snapshot
    rc, gpu = run_capture(['nvidia-smi', '--query-gpu=index,name,memory.total,driver_version,compute_cap',
                           '--format=csv'], timeout=15)
    meta['gpu'] = gpu
    rc, nvcc = run_capture(['bash', '-lc', '/usr/local/cuda-12.8/bin/nvcc --version || nvcc --version'], timeout=15)
    meta['nvcc'] = nvcc
    meta['cgroup'] = {}
    for name, path in [('memory_max', '/sys/fs/cgroup/memory.max'), ('cpu_max', '/sys/fs/cgroup/cpu.max')]:
        try:
            meta['cgroup'][name] = Path(path).read_text().strip()
        except OSError:
            meta['cgroup'][name] = None
    rc, disk = run_capture(['df', '-h', str(PROJECT.parent)], timeout=15)
    meta['disk'] = disk
    # snapshot code/config for sustainability
    snap = run_root / 'snapshots'
    snap.mkdir(parents=True, exist_ok=True)
    for rel in ['configs/operator.yaml', 'configs/operator_sft.yaml', 'scripts/experiment_pipeline.py']:
        p = PROJECT / rel
        if p.is_file():
            target = snap / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(p.read_bytes())
    commit = meta['git'].get('commit')
    if commit:
        bundle = snap / f'source-{commit[:12]}.tar.gz'
        if not bundle.exists():
            rc, out = run_capture(['git', '-c', f'safe.directory={PROJECT}', '-C', str(PROJECT),
                                   'archive', '--format=tar.gz', '-o', str(bundle), 'HEAD'], timeout=60)
            if rc != 0:
                meta['git_archive_error'] = out
        if meta['git'].get('diff'):
            (snap / 'working-tree.patch').write_text(meta['git']['diff'], encoding='utf-8')
    write_json(run_root / 'metadata.json', meta)
    write_json(versions / f'{args.run_name}-metadata.json', meta)
    return meta


def sample_gpu(path: Path):
    rc, out = run_capture(['nvidia-smi',
        '--query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total,power.draw',
        '--format=csv,noheader,nounits'], timeout=10)
    if rc == 0 and out:
        with path.open('a', encoding='utf-8') as f:
            for line in out.splitlines():
                parts = [x.strip() for x in line.split(',')]
                if len(parts) >= 6:
                    f.write(json.dumps({'time': parts[0], 'index': parts[1], 'gpu_util': parts[2],
                                        'mem_used_mib': parts[3], 'mem_total_mib': parts[4],
                                        'power_w': parts[5]}, ensure_ascii=False) + '\n')


ACTIVE = {'proc': None}


def _terminate(signum, frame):
    proc = ACTIVE.get('proc')
    if proc and proc.poll() is None:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        except Exception:
            proc.terminate()
    raise SystemExit(128 + signum)


def run_stage(name, command, stage_out: Path, run_root: Path, state, state_path: Path,
              registry_path: Path, timeout=None):
    logs = run_root / 'logs'
    logs.mkdir(parents=True, exist_ok=True)
    attempt = state['stages'].get(name, {}).get('attempt', 0) + 1
    log_path = logs / f'{name}-attempt-{attempt}.log'
    gpu_log = logs / f'gpu-{name}-attempt-{attempt}.jsonl'
    info = {
        'name': name, 'attempt': attempt, 'status': 'running', 'command': command,
        'output': str(stage_out), 'log': str(log_path), 'gpu_log': str(gpu_log),
        'started_at': utc_now(), 'pid': None, 'exit_code': None,
    }
    state['stages'][name] = info
    state['updated_at'] = utc_now()
    write_json(state_path, state)
    append_jsonl(registry_path, {'run_name': run_root.name, 'event': 'stage_started',
                                 'stage': name, 'time': utc_now(), 'command': command,
                                 'output': str(stage_out)})
    env = os.environ.copy()
    env.update({
        'PYTHONUNBUFFERED': '1',
        'CUDA_VISIBLE_DEVICES': '0',
        'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True',
        'HF_HUB_OFFLINE': '1',
        'HF_DATASETS_OFFLINE': '1',
        'TOKENIZERS_PARALLELISM': 'false',
    })
    started = time.time()
    with log_path.open('w', encoding='utf-8') as log:
        proc = subprocess.Popen(command, cwd=PROJECT, env=env, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
        ACTIVE['proc'] = proc
        info['pid'] = proc.pid
        state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
        last_heartbeat = 0
        while proc.poll() is None:
            time.sleep(5)
            now = time.time()
            if now - last_heartbeat >= 15:
                sample_gpu(gpu_log)
                last_heartbeat = now
                info['elapsed_seconds'] = round(now - started, 1)
                state['updated_at'] = utc_now()
                state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
            if timeout and now - started > timeout:
                info['status'] = 'timeout'
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except Exception:
                    proc.terminate()
                proc.wait(timeout=60)
                break
        code = proc.wait()
    info['exit_code'] = code
    info['finished_at'] = utc_now()
    info['elapsed_seconds'] = round(time.time() - started, 1)
    info['status'] = 'completed' if code == 0 else info.get('status', 'failed')
    state['stages'][name] = info
    state['updated_at'] = utc_now()
    write_json(state_path, state)
    append_jsonl(registry_path, {'run_name': run_root.name, 'event': 'stage_finished',
                                 'stage': name, 'time': utc_now(), 'status': info['status'],
                                 'exit_code': code, 'elapsed_seconds': info['elapsed_seconds'],
                                 'output': str(stage_out)})
    ACTIVE['proc'] = None
    return code


def latest_sft_model(sft_out: Path):
    root = sft_out / 'sft'
    candidates = []
    if root.exists():
        for d in root.glob('global_step_*'):
            if d.is_dir() and (d / 'config.json').is_file():
                m = re.search(r'(\d+)$', d.name)
                candidates.append((int(m.group(1)) if m else 0, d))
    if not candidates:
        return None
    return max(candidates, key=lambda x: x[0])[1]


def best_rl_checkpoint(rl_out: Path):
    exp = rl_out / 'experiment'
    dev = exp / 'development-selection.json'
    if dev.is_file():
        data = json.loads(dev.read_text(encoding='utf-8'))
        step = data.get('best_step')
        if step is not None:
            ckpt = exp / f'global_step_{step}'
            if (ckpt / 'actor').is_dir():
                return step, ckpt
    candidates = []
    if exp.exists():
        for d in exp.glob('global_step_*'):
            if (d / 'actor').is_dir():
                m = re.search(r'(\d+)$', d.name)
                candidates.append((int(m.group(1)) if m else 0, d))
    if candidates:
        step, path = max(candidates, key=lambda x: x[0])
        return step, path
    return None, None


def summarize_stage(stage_out: Path, kind: str):
    out = {'output': str(stage_out)}
    if kind == 'sft':
        final = stage_out / 'sft' / 'final-summary.json'
        if final.is_file():
            out['final_summary'] = json.loads(final.read_text(encoding='utf-8'))
        out['checkpoints'] = [str(p) for p in sorted((stage_out / 'sft').glob('global_step_*'))] \
            if (stage_out / 'sft').exists() else []
    elif kind == 'rl':
        exp = stage_out / 'experiment'
        for name in ['development-selection.json', 'collision-summary.json']:
            p = exp / name
            if p.is_file():
                out[name.replace('.json', '')] = json.loads(p.read_text(encoding='utf-8'))
        p = exp / 'training-metrics.jsonl'
        if p.is_file():
            lines = [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
            if lines:
                out['last_training_metrics'] = lines[-1]
    elif kind.startswith('eval'):
        exp = stage_out / 'experiment'
        p = exp / 'development-selection.json'
        if p.is_file():
            out['development_selection'] = json.loads(p.read_text(encoding='utf-8'))
        p = exp / 'training-metrics.jsonl'
        if p.is_file():
            lines = [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
            if lines:
                out['metrics'] = lines[-1]
    return out


def write_summary(run_root: Path, state, meta):
    summary = {'run_name': run_root.name, 'updated_at': utc_now(), 'stages': {}}
    for name, info in state.get('stages', {}).items():
        out = Path(info.get('output', ''))
        kind = 'sft' if name == 'sft' else 'rl' if name == 'train' else name
        summary['stages'][name] = {'status': info.get('status'), 'exit_code': info.get('exit_code'),
                                   'elapsed_seconds': info.get('elapsed_seconds'),
                                   'log': info.get('log'), 'gpu_log': info.get('gpu_log'),
                                   'result': summarize_stage(out, kind)}
    write_json(run_root / 'summary.json', summary)
    lines = [f'# Experiment Summary: {run_root.name}', '',
             f'- Created: {meta.get("created_at")}',
             f'- Git commit: `{meta.get("git", {}).get("commit")}`',
             f'- GPU: {meta.get("gpu", "").splitlines()[-1] if meta.get("gpu") else "N/A"}', '']
    lines += ['| stage | status | elapsed(s) | output | log |', '| --- | --- | ---: | --- | --- |']
    for name, info in state.get('stages', {}).items():
        lines.append(f"| {name} | {info.get('status')} | {info.get('elapsed_seconds', '')} | "
                     f"`{info.get('output')}` | `{info.get('log')}` |")
    (run_root / 'SUMMARY.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-name', default=datetime.now().strftime('operator-rl-%Y%m%d-%H%M%S'))
    p.add_argument('--python', default='/root/autodl-tmp/envs/operator-gigpo/bin/python',
                   help='GPU venv python (used to execute training)')
    p.add_argument('--shell-python', default=sys.executable,
                   help='python used to invoke run.py / environment scripts')
    p.add_argument('--model', default='/root/autodl-tmp/models/operator-base')
    p.add_argument('--outputs', type=Path, default=PROJECT / 'outputs')
    p.add_argument('--execute', action='store_true', help='actually run stages (default: plan only)')
    p.add_argument('--resume', action='store_true', help='skip completed stages from existing run state')
    p.add_argument('--resume-checkpoint', type=Path, default=None,
                   help='optional native global_step checkpoint for RL train continuation')
    p.add_argument('--skip-eval-base', action='store_true')
    p.add_argument('--skip-export', action='store_true')
    args = p.parse_args()

    args.outputs = args.outputs.resolve()
    run_root = args.outputs / 'runs' / args.run_name
    state_path = run_root / 'pipeline-state.json'
    registry_path = args.outputs / 'experiment-registry.jsonl'
    state = {'run_name': args.run_name, 'created_at': utc_now(), 'status': 'initialized',
             'stages': {}}
    if args.resume and state_path.is_file():
        state = json.loads(state_path.read_text(encoding='utf-8'))
    else:
        run_root.mkdir(parents=True, exist_ok=True)

    if not args.execute:
        plan = {
            'run_name': args.run_name, 'run_root': str(run_root),
            'stages': ['preflight', 'sft', 'train', 'eval-base', 'eval-sft', 'eval-trained', 'export'],
            'model': args.model, 'python': args.python,
            'note': 'Use --execute to actually run; completed stages are skipped with --resume.',
        }
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return

    signal.signal(signal.SIGTERM, _terminate)
    signal.signal(signal.SIGINT, _terminate)
    run_root.mkdir(parents=True, exist_ok=True)
    meta = collect_metadata(args, run_root, args.outputs)
    state['status'] = 'running'
    write_json(state_path, state)
    append_jsonl(registry_path, {'run_name': args.run_name, 'event': 'run_started',
                                 'time': utc_now(), 'git_commit': meta['git'].get('commit'),
                                 'args': vars(args)})
    print(f'[pipeline] run_root={run_root}', flush=True)

    def completed(name):
        return args.resume and state.get('stages', {}).get(name, {}).get('status') == 'completed'

    stages = []
    stages.append(('preflight', None))
    stages.append(('sft', None))
    stages.append(('train', None))
    if not args.skip_eval_base:
        stages.append(('eval-base', None))
    stages.append(('eval-sft', None))
    stages.append(('eval-trained', None))
    if not args.skip_export:
        stages.append(('export', None))

    def next_output(stage):
        base = run_root / stage
        if not base.exists():
            return base
        n = 2
        while (run_root / f'{stage}-retry-{n}').exists():
            n += 1
        return run_root / f'{stage}-retry-{n}'

    stage_dirs = {}
    sft_model = None
    best_step = None
    best_ckpt = None
    for stage, _ in stages:
        if completed(stage):
            info = state['stages'][stage]
            stage_dirs[stage] = Path(info['output'])
            print(f'[pipeline] skip completed stage {stage}: {info["output"]}', flush=True)
            if stage == 'sft':
                sft_model = latest_sft_model(stage_dirs['sft'])
            if stage == 'train':
                best_step, best_ckpt = best_rl_checkpoint(stage_dirs['train'])
            continue
        out = next_output(stage)
        stage_dirs[stage] = out
        if stage == 'preflight':
            rc = run_stage(stage, [args.shell_python, str(PROJECT / 'environment/run_environment.py'),
                                   '--verify', '--output', str(run_root / 'environment-check.json')],
                           out, run_root, state, state_path, registry_path)
            if rc != 0:
                break
        elif stage == 'sft':
            rc = run_stage(stage, [args.shell_python, str(PROJECT / 'run.py'), 'sft',
                                   '--python', args.python, '--model', args.model,
                                   '--output', str(out), '--execute'],
                           out, run_root, state, state_path, registry_path)
            if rc != 0:
                break
            sft_model = latest_sft_model(out)
            if sft_model is None:
                print('[pipeline] ERROR: SFT finished but no global_step_* HF model found', flush=True)
                break
            print(f'[pipeline] SFT model: {sft_model}', flush=True)
        elif stage == 'train':
            cmd = [args.shell_python, str(PROJECT / 'run.py'), 'train',
                   '--python', args.python, '--model', str(sft_model or args.model),
                   '--output', str(out), '--execute']
            if args.resume_checkpoint:
                cmd += ['--checkpoint', str(args.resume_checkpoint.resolve())]
            rc = run_stage(stage, cmd, out, run_root, state, state_path, registry_path)
            if rc != 0:
                break
            best_step, best_ckpt = best_rl_checkpoint(out)
            print(f'[pipeline] RL best_step={best_step} checkpoint={best_ckpt}', flush=True)
        elif stage == 'eval-base':
            rc = run_stage(stage, [args.shell_python, str(PROJECT / 'run.py'), 'evaluate',
                                   '--python', args.python, '--model', args.model, '--split', 'test',
                                   '--output', str(out), '--execute'],
                           out, run_root, state, state_path, registry_path)
            if rc != 0:
                break
        elif stage == 'eval-sft':
            rc = run_stage(stage, [args.shell_python, str(PROJECT / 'run.py'), 'evaluate',
                                   '--python', args.python, '--model', str(sft_model or args.model),
                                   '--split', 'test', '--output', str(out), '--execute'],
                           out, run_root, state, state_path, registry_path)
            if rc != 0:
                break
        elif stage == 'eval-trained':
            if best_ckpt is None:
                print('[pipeline] ERROR: no RL checkpoint found for eval-trained', flush=True)
                break
            rc = run_stage(stage, [args.shell_python, str(PROJECT / 'run.py'), 'evaluate',
                                   '--python', args.python, '--model', args.model,
                                   '--checkpoint', str(best_ckpt), '--split', 'test',
                                   '--output', str(out), '--execute'],
                           out, run_root, state, state_path, registry_path)
            if rc != 0:
                break
        elif stage == 'export':
            if best_ckpt is None:
                print('[pipeline] ERROR: no RL checkpoint found for export', flush=True)
                break
            rc = run_stage(stage, [args.shell_python, str(PROJECT / 'run.py'), 'export',
                                   '--python', args.python, '--checkpoint', str(best_ckpt),
                                   '--output', str(out), '--execute'],
                           out, run_root, state, state_path, registry_path)
            if rc != 0:
                break

    failed = [n for n, i in state.get('stages', {}).items() if i.get('status') != 'completed']
    state['status'] = 'completed' if not failed else 'failed'
    state['finished_at'] = utc_now()
    write_json(state_path, state)
    summary = write_summary(run_root, state, meta)
    append_jsonl(registry_path, {'run_name': args.run_name, 'event': 'run_finished',
                                 'time': utc_now(), 'status': state['status'],
                                 'failed_stages': failed})
    latest = args.outputs / 'latest'
    try:
        if latest.is_symlink() or latest.exists():
            if latest.is_symlink() or latest.is_file():
                latest.unlink()
            else:
                import shutil
                shutil.rmtree(latest)
        latest.symlink_to(run_root)
    except Exception:
        pass
    write_json(args.outputs / 'current-run.json', {'run_name': args.run_name,
                                                   'run_root': str(run_root),
                                                   'status': state['status'],
                                                   'updated_at': utc_now()})
    print(json.dumps({'run_root': str(run_root), 'status': state['status'],
                      'failed_stages': failed, 'summary': str(run_root / 'summary.json')},
                     ensure_ascii=False, indent=2), flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
