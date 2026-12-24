"""Native GiGPO training/evaluation entry point for the operator agent.

The caller normally goes through ``run.py`` at the project root.  This module
turns the fixed YAML recipe into a resolved run configuration, prepares the
native parquet dataset if needed, registers the operator environment with the
pinned verl-agent runtime, starts Ray/PPO (GiGPO), and writes a step-group
collision summary for the coarse anchor tags.
"""
import argparse
import hashlib
import json
import os
import shutil
import signal
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent
ENV_DIR = PROJECT / 'environment'
HARNESS_DIR = PROJECT / 'harness'
UP = PROJECT / 'reference/verl-agent'
CONFIG_FILE = PROJECT / 'configs/operator.yaml'
sys.path.insert(0, str(UP))
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ENV_DIR))
sys.path.insert(0, str(HARNESS_DIR))


def data_root(value=None):
    if value is not None:
        return Path(value).resolve()
    if os.environ.get('OPERATOR_DATA_ROOT'):
        return Path(os.environ['OPERATOR_DATA_ROOT']).resolve()
    return PROJECT / 'data'


def ensure_data(root):
    """Create the deterministic JSONL split and native parquet view if absent."""
    env_data = root / 'operator-v3'
    if not all((env_data / f'{split}.jsonl').is_file() for split in ('train', 'dev', 'test')):
        from prepare_data import build
        build(env_data)
    from native_adapter import export_rows
    export_rows(env_data, root / 'operator-native-v3', splits=('train', 'dev', 'test'))


def seed_resume_state(output, checkpoint):
    """Carry development history and the previous best checkpoint into a resumed run."""
    previous = checkpoint.parent
    selection = previous / 'development-selection.json'
    if not selection.is_file():
        return None
    output = output.resolve()
    target = output / 'development-selection.json'
    shutil.copy2(selection, target)
    metrics = previous / 'training-metrics.jsonl'
    if metrics.is_file():
        resume_step = int(checkpoint.name.rsplit('_', 1)[1])
        kept = []
        for line in metrics.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            try:
                step = int(json.loads(line).get('step', -1))
            except (ValueError, TypeError):
                continue
            if step <= resume_step:
                kept.append(line)
        if kept:
            (output / 'training-metrics.jsonl').write_text('\n'.join(kept) + '\n', encoding='utf-8')
    try:
        data = json.loads(selection.read_text(encoding='utf-8'))
        best_step = data.get('best_step')
    except (OSError, ValueError):
        best_step = None
    if best_step is not None:
        source = previous / f'global_step_{best_step}'
        destination = output / f'global_step_{best_step}'
        if (source / 'actor').is_dir() and not destination.exists():
            try:
                shutil.copytree(source, destination, copy_function=os.link)
            except OSError:
                if destination.exists():
                    shutil.rmtree(destination)
                shutil.copytree(source, destination)
    return target


def summarize_collisions(trace_root, output_path):
    """Aggregate per-batch step-group collision stats written by OperatorBatch."""
    rows = []
    if trace_root.exists():
        for path in sorted(trace_root.glob('*.jsonl')):
            try:
                with path.open(encoding='utf-8') as stream:
                    for line in stream:
                        try:
                            event = json.loads(line)
                        except ValueError:
                            continue
                        if event.get('event') == 'collision_stats':
                            rows.append(event)
            except OSError:
                continue

    def aggregate(items):
        total = sum(int(r.get('total_steps', 0)) for r in items)
        matched = sum(int(r.get('matched_steps', 0)) for r in items)
        pair_hits = sum(int(r.get('pair_hits', 0)) for r in items)
        total_pairs = sum(int(r.get('total_pairs', 0)) for r in items)
        rate = (pair_hits / total_pairs) if total_pairs else (matched / total if total else 0.0)
        return {
            'batches': len(items),
            'total_steps': total,
            'matched_steps': matched,
            'step_match_rate': round(matched / total, 6) if total else 0.0,
            'pair_hits': pair_hits,
            'total_pairs': total_pairs,
            'collision_rate': round(rate, 6),
            'batches_with_group_ge2': sum(1 for r in items if int(r.get('groups_ge2', 0)) > 0),
            'max_group_size': max((int(r.get('max_group', 0)) for r in items), default=0),
        }

    by_split = {}
    for split in ('train', 'dev', 'test'):
        subset = [r for r in rows if r.get('split') == split]
        if subset:
            by_split[split] = aggregate(subset)
    overall = aggregate(rows)
    if 'train' in by_split:
        primary = by_split['train']
        rate = primary['collision_rate']
        warning = None if (not primary['total_steps'] or rate >= 0.3) else \
            'Collision rate below 0.3: anchors may be too fine or rollouts per task too few.'
    else:
        rate = overall['collision_rate']
        warning = None
    summary = {**overall, 'collision_rate': rate, 'by_split': by_split, 'warning': warning}
    output_path.write_text(json.dumps(summary, indent=2), encoding='utf-8')
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=['plan', 'train', 'evaluate'], default='plan')
    p.add_argument('--output', type=Path)
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--split', choices=['dev', 'test'], default='dev')
    p.add_argument('--data-root', type=Path, help='默认使用项目内 data/，也可用 OPERATOR_DATA_ROOT 指定')
    a = p.parse_args()
    if a.mode == 'train' and a.split == 'test':
        p.error('Test tasks cannot be used during training')
    if a.mode == 'plan' and a.checkpoint:
        p.error('Checkpoint is for train resume or evaluate only')
    if a.mode != 'plan' and (a.output is None or a.output.exists()):
        p.error('Use a new --output directory')
    if a.mode == 'plan':
        print(json.dumps({'protocol': 'operator-v1', 'train_tasks': 3072, 'dev_tasks': 192,
                          'test_tasks': 384, 'training_steps': 96, 'cases_per_batch': 4,
                          'trajectories_per_case': 8, 'max_steps': 8,
                          'checkpoints_every': 8,
                          'anchors': ['difficulty', 'compile', 'correctness', 'performance', 'round'],
                          'heldout_rule': 'Dev selects checkpoint; test families are unseen'}, indent=2))
        return

    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('GPU required for training/evaluation')

    data = data_root(a.data_root)
    a.output.mkdir(parents=True)
    ensure_data(data)

    from omegaconf import OmegaConf
    # Resolve paths inside this extracted project; recipe hyperparameters stay fixed.
    config = OmegaConf.create(CONFIG_FILE.read_text(encoding='utf-8'))
    OmegaConf.update(config, 'data.train_files', str(data / 'operator-native-v3/train.parquet'))
    OmegaConf.update(config, 'data.val_files', str(data / 'operator-native-v3' / f'{a.split}.parquet'))
    OmegaConf.update(config, 'env.operator.data_root', str(data / 'operator-v3'))
    model_path = os.environ.get('OPERATOR_MODEL_PATH', str(PROJECT / 'models/operator-base'))
    for field in ['actor_rollout_ref.model.path', 'critic.model.path',
                  'critic.model.tokenizer_path', 'reward_model.model.input_tokenizer']:
        OmegaConf.update(config, field, model_path)

    for key, value in {
        'data.max_prompt_length': 10240, 'data.max_response_length': 1024,
        'data.val_batch_size': 192 if a.split == 'dev' else 384,
        'actor_rollout_ref.model.use_remove_padding': True,
        'actor_rollout_ref.rollout.max_model_len': 11264,
        'actor_rollout_ref.rollout.prompt_length': 10240,
        'actor_rollout_ref.rollout.response_length': 1024,
        'actor_rollout_ref.rollout.max_num_seqs': 48,
        'actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu': 1,
        'trainer.total_training_steps': 96, 'trainer.test_freq': 8, 'trainer.save_freq': 8,
        'trainer.max_actor_ckpt_to_keep': None, 'trainer.val_only': a.mode == 'evaluate',
        'trainer.experiment_name': 'operator_gigpo',
        'env.operator.evaluation_split': a.split,
    }.items():
        OmegaConf.update(config, key, value, force_add=True)
    resume_selection = None
    if a.checkpoint:
        checkpoint = a.checkpoint.resolve()
        if not (checkpoint / 'actor').is_dir():
            p.error('Expected a native global_step checkpoint')
        config.trainer.resume_mode = 'resume_path'
        config.trainer.resume_from_path = str(checkpoint)
        resume_selection = seed_resume_state(a.output, checkpoint)

    os.environ.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
    if resume_selection is not None:
        os.environ['OPERATOR_RESUME_SELECTION'] = str(resume_selection)
    trace = str(a.output.resolve() / 'episodes')
    os.environ['OPERATOR_TRACE_DIR'] = trace
    settings = a.output.resolve() / 'early-stop-config.json'
    settings.write_text(json.dumps({
        'split': a.split, 'validation_cases': 192 if a.split == 'dev' else 384,
        'minimum_steps': 24, 'patience': 3, 'maximum_steps': 96, 'evaluation_every': 8,
    }, indent=2))
    os.environ['OPERATOR_STUDY_CONFIG'] = str(settings)

    env = {
        'PYTHONPATH': os.pathsep.join([str(ENV_DIR), str(HARNESS_DIR), str(HERE), str(UP)]),
        'OPERATOR_TRACE_DIR': trace,
        'OPERATOR_STUDY_CONFIG': str(settings),
        'PYTHONUNBUFFERED': '1',
        'HF_HUB_OFFLINE': '1',
        'HF_DATASETS_OFFLINE': '1',
        'TOKENIZERS_PARALLELISM': 'false',
    }
    if resume_selection is not None:
        env['OPERATOR_RESUME_SELECTION'] = str(resume_selection)
    config.ray_init.runtime_env.env_vars = env
    config.ray_init._temp_dir = '/tmp/operator-gigpo-ray'
    config.trainer.default_local_dir = str(a.output.resolve())
    config.trainer.validation_data_dir = str(a.output.resolve() / 'validation')
    config.trainer.rollout_data_dir = str(a.output.resolve() / 'rollouts')

    receipt = {'protocol': 'operator-v1', 'mode': a.mode, 'split': a.split,
               'source_sha256': {}, 'data_sha256': {}}
    for folder in (HERE, ENV_DIR):
        for file in sorted(folder.glob('*.py')):
            receipt['source_sha256'][f'{folder.name}/{file.name}'] = \
                hashlib.sha256(file.read_bytes()).hexdigest()
    for name in ['train', 'dev', 'test']:
        file = data / 'operator-v3' / f'{name}.jsonl'
        receipt['data_sha256'][name] = hashlib.sha256(file.read_bytes()).hexdigest()
    (a.output / 'protocol.json').write_text(json.dumps(receipt, indent=2))
    OmegaConf.save(config, a.output / 'resolved.yaml', resolve=True)

    from native_adapter import install
    install()
    import ray
    if ray.is_initialized():
        raise RuntimeError('Existing Ray instance')

    def terminate(*_):
        raise KeyboardInterrupt('Supervisor requested a graceful stop')

    signal.signal(signal.SIGTERM, terminate)
    try:
        from verl.trainer.main_ppo import run_ppo
        run_ppo(config)
    finally:
        if ray.is_initialized():
            ray.shutdown()
        summarize_collisions(a.output.resolve() / 'episodes',
                             a.output.resolve() / 'collision-summary.json')


if __name__ == '__main__':
    main()
