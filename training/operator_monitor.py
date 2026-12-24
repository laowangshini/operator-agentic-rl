"""Task-level development selection around native GiGPO for operator tasks.

Selection order: correctness-passed count -> average speedup -> fewer steps.
Early stop only checks whether correctness-passed count improved.
"""
import json
import os
from pathlib import Path
import re
import shutil
import time


class EarlyStop(Exception):
    pass


def install():
    from verl.trainer.ppo.ray_trainer import RayPPOTrainer
    from verl.utils.tracking import Tracking
    cls = RayPPOTrainer
    if getattr(cls, '_operator_monitor', False):
        return
    config = json.loads(Path(os.environ['OPERATOR_STUDY_CONFIG']).read_text())
    context = {'stop_step': None, 'saved': False, 'best': None, 'best_step': 0,
               'best_passed': -1, 'stale': 0, 'history': []}
    # Seeded by run_experiment.py when continuing from a native RL checkpoint so
    # development history, early-stop patience and the previous best checkpoint
    # survive across resumed training attempts.
    resume_selection = os.environ.get('OPERATOR_RESUME_SELECTION')
    if resume_selection and Path(resume_selection).is_file():
        try:
            previous = json.loads(Path(resume_selection).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            previous = {}
        history = previous.get('history') or []
        if isinstance(history, list):
            context['history'] = [row for row in history if isinstance(row, dict)]
            ranks = []
            for row in context['history']:
                passed = int(row.get('correctness_passed', 0) or 0)
                speedup = float(row.get('avg_speedup', 0.0) or 0.0)
                actions = int(row.get('actions', 0) or 0)
                ranks.append(((passed, speedup, -actions), int(row.get('step', 0) or 0)))
            if ranks:
                best_rank, _ = max(ranks, key=lambda item: item[0])
                context['best'] = best_rank
                recorded_step = previous.get('best_step')
                context['best_step'] = int(recorded_step) if recorded_step is not None else max(
                    ranks, key=lambda item: item[0])[1]
                context['best_passed'] = max(rank[0][0] for rank in ranks)
                for row in reversed(context['history']):
                    if 'stale_checks' in row:
                        context['stale'] = int(row.get('stale_checks', 0) or 0)
                        break
    original_validate, original_save, original_fit, original_log = \
        cls._validate, cls._save_checkpoint, cls.fit, Tracking.log

    def validate(self):
        trace = Path(os.environ['OPERATOR_TRACE_DIR']) / f"{config['split']}-{os.getpid()}.jsonl"
        offset = trace.stat().st_size if trace.exists() else 0
        metrics = original_validate(self)
        with trace.open() as stream:
            stream.seek(offset)
            events = [json.loads(line) for line in stream]
        completed = [r for r in events if r['event'] == 'step' and r['grade'] is not None]
        if len(completed) != config['validation_cases'] or \
                len({r['task_id'] for r in completed}) != len(completed):
            raise RuntimeError('Incomplete or duplicated development tasks')
        passed = sum(bool(r['grade'].get('correctness_passed')) for r in completed)
        invalid = sum(r['grade']['invalid_attempts'] for r in completed)
        actions = sum(r['grade']['steps'] for r in completed)
        speeds = [float(r['grade']['speedup']) for r in completed
                  if r['grade'].get('correctness_passed') and r['grade'].get('speedup') is not None]
        avg_speedup = round(sum(speeds) / len(speeds), 6) if speeds else 0.0
        rank = (passed, avg_speedup, -actions)
        step = int(self.global_steps)
        if context['best'] is None or rank > context['best']:
            context.update(best=rank, best_step=step)
        if passed > context['best_passed']:
            context.update(best_passed=passed, stale=0)
        elif step > 0:
            context['stale'] += 1
        stop = step >= config['minimum_steps'] and context['stale'] >= config['patience']
        row = {'step': step, 'correctness_passed': passed, 'cases': len(completed),
               'avg_speedup': avg_speedup, 'speedup_tasks': len(speeds),
               'invalid_attempts': invalid, 'actions': actions,
               'stale_checks': context['stale'], 'early_stop': stop, 'time': time.time()}
        context['history'].append(row)
        root = Path(self.config.trainer.default_local_dir)
        root.mkdir(parents=True, exist_ok=True)
        (root / 'development-selection.json').write_text(json.dumps({
            'config': config, 'best_step': context['best_step'], 'history': context['history'],
            'test_used': config['split'] == 'test',
        }, indent=2))
        if stop and not self.config.trainer.get('val_only', False):
            context['stop_step'] = step
        return metrics

    def save(self):
        original_save(self)
        root = Path(self.config.trainer.default_local_dir).resolve()
        current = root / f'global_step_{self.global_steps}'
        if not (current / 'actor/model_world_size_1_rank_0.pt').is_file():
            raise RuntimeError('Checkpoint weights missing')
        keep = {int(self.global_steps), context['best_step']}
        for folder in root.glob('global_step_*'):
            if folder.is_symlink() or not re.fullmatch(r'global_step_\d+', folder.name) \
                    or folder.resolve().parent != root:
                raise ValueError('Unsafe checkpoint retirement path')
            if int(folder.name.rsplit('_', 1)[1]) in keep:
                continue
            catalogue = [{'name': str(p.relative_to(folder)), 'bytes': p.stat().st_size}
                         for p in folder.rglob('*') if p.is_file()]
            with (root / 'retired-checkpoints.jsonl').open('a') as stream:
                stream.write(json.dumps({'checkpoint': folder.name, 'files': catalogue,
                                         'time': time.time()}) + '\n')
            shutil.rmtree(folder)
        context['saved'] = context['stop_step'] == int(self.global_steps)

    def log(self, data, step, *args, **kwargs):
        result = original_log(self, data, step, *args, **kwargs)
        trace = Path(os.environ['OPERATOR_TRACE_DIR'])
        trace.mkdir(parents=True, exist_ok=True)
        serial = {k: float(v) for k, v in data.items() if isinstance(v, (int, float))}
        with (trace.parent / 'training-metrics.jsonl').open('a') as stream:
            stream.write(json.dumps({'step': step, 'time': time.time(),
                                     'values': serial}, allow_nan=False) + '\n')
        if context['saved'] and step == context['stop_step']:
            raise EarlyStop('Development plateau; checkpoint and metrics saved')
        return result

    def fit(self):
        try:
            return original_fit(self)
        except EarlyStop as error:
            print(str(error), flush=True)

    cls._validate, cls._save_checkpoint, cls.fit, Tracking.log = validate, save, fit, log
    cls._operator_monitor = True
