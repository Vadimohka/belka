"""Execute an already verified plan using a stable snapshot of its input generations."""
from __future__ import annotations
import fcntl
import math
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

from data_pipeline.contracts import corpus_generation
from tools.h200_resources import compile_cache_env, hardware_identity, remaining_disk
from tools.training_artifacts import PACK, atomic_json, digest, file_hash, inside, positive, read_json


def commands(plan, batch, *, cpu=False, base_resume=None, sft_resume=None, base_step=None):
    p, b = plan['profile_config'], plan['budgets']
    common = ['--run=dummy', '--model-tag='+plan['model_tag'], '--device-type='+('cpu' if cpu else 'cuda')]
    early = [f'--early-stopping-patience={p["early_stopping_patience"]}']
    base = [plan['python'], '-m', 'scripts.base_train', *common, *early,
        f'--depth={p["depth"]}', f'--aspect-ratio={p["aspect_ratio"]}', f'--head-dim={p["head_dim"]}',
        f'--max-seq-len={p["max_seq_len"]}', f'--window-pattern={p["window_pattern"]}',
        f'--device-batch-size={batch}', f'--total-batch-size={p["total_batch_size"]}',
        f'--horizon-policy={plan["horizon_policy"]}',
        f'--num-iterations={b["base_iterations"]}', f'--eval-every={b["eval_every"]}',
        f'--eval-tokens={b["eval_tokens"]}', f'--save-every={b["save_every"]}',
        '--core-metric-every=-1', '--sample-every=-1',
        f'--warmup-steps={min(40, max(0, b["base_iterations"]//20))}']
    if base_resume is not None:
        base += [f'--resume-from-step={base_resume}']
    sft = [plan['python'], '-m', 'scripts.chat_sft_be', *common, *early,
        f'--max-seq-len={b["sft_max_seq_len"]}', f'--device-batch-size={b["sft_device_batch_size"]}',
        f'--total-batch-size={b["sft_total_batch_size"]}', f'--num-iterations={b["sft_iterations"]}',
        f'--eval-every={b["sft_eval_every"]}', f'--eval-tokens={b["sft_eval_tokens"]}',
        f'--save-every={b["sft_eval_every"]}', '--chatcore-every=-1']
    if base_step is not None:
        sft += [f'--model-step={base_step}']
    if sft_resume is not None:
        sft += [f'--resume-from-step={sft_resume}']
    return base, sft


def snapshot(plan):
    run = inside(plan['run_base'])
    existing = run/'PLAN.json'
    if existing.exists():
        if read_json(existing) != plan:
            raise ValueError('run already belongs to a different plan; select a new model tag')
    else:
        if run.exists() and any(run.iterdir()):
            raise ValueError('unmanaged run directory retained; select a new model tag')
        run.mkdir(parents=True, exist_ok=True)
        atomic_json(existing, plan)
    for name, target in (('base_data_climbmix', plan['assets']['corpus_dir']),
                         ('tokenizer', plan['assets']['tokenizer_dir'])):
        link = run/name
        if link.is_symlink():
            if link.resolve(strict=True) != Path(target):
                raise ValueError('run input bridge was changed')
        elif link.exists():
            raise ValueError('unmanaged run input path')
        else:
            link.symlink_to(target, target_is_directory=True)
    live = run/'.sft_current'
    if not live.exists():
        with corpus_generation(live) as stage:
            for source in Path(plan['assets']['sft_dir']).iterdir():
                if source.is_symlink() or not source.is_file():
                    raise ValueError('unexpected SFT generation payload')
                shutil.copy2(source, stage/source.name)
    sft = live.resolve(strict=True)
    if sft.parent != run/'..sft_current.generations':
        raise ValueError('run SFT generation pointer was changed')
    if file_hash(sft/'SFT_BUILD_MANIFEST.json') != plan['assets']['sft_manifest_sha256']:
        raise ValueError('run SFT manifest changed')
    from tools.training_artifacts import verify_inventory
    verify_inventory(sft, plan['assets']['sft_files'])
    return run


def committed_steps(folder):
    if not folder.exists():
        return []
    # Readers below validate full commit metadata/hash membership, not names alone.
    steps = []
    for path in folder.iterdir():
        match = re.fullmatch(r'commit_(\d+)\.json', path.name)
        if match:
            step = int(match.group(1))
            if path.name != f'commit_{step:06d}.json' or path.is_symlink() or not path.is_file():
                raise ValueError(f'invalid checkpoint commit marker: {path.name}')
            steps.append(step)
    return sorted(steps)


def checkpoint_choices(folder):
    from nanochat.belka_checkpoint import validate_checkpoint
    candidates = []
    for step in committed_steps(folder):
        # API validation is supplied by the runtime; validate hashes before choosing.
        validate_checkpoint(str(folder), step, load_optimizer=False, rank=0)
        meta = read_json(folder/f'meta_{step:06d}.json')
        score = meta.get('val_bpb')
        if step > 0 and meta.get('val_step') == step and type(score) in (int, float) and math.isfinite(score):
            candidates.append((score, step))
    if not candidates:
        raise ValueError(f'no committed checkpoint with a finite validation score: {folder}')
    return min(candidates)[1]


def phase_finished(folder, horizon):
    # Only the newest committed step can end a phase. A stale early-stop
    # summary must not silently override a newer interrupted checkpoint.
    steps = committed_steps(folder)
    if not steps:
        return None
    step = steps[-1]
    path = folder / f'result_{step:06d}.json'
    if path.is_symlink() or step > horizon:
        raise ValueError('invalid phase summary path or step beyond the plan')
    if not path.exists():
        return None
    summary = read_json(path)
    if summary.get('completion_reason') == 'invocation_stop' and step < horizon:
        return None
    reason = 'horizon' if step == horizon else 'early_stopping'
    if (summary.get('schema') != 'belka-training-result-v1' or step < 1
            or type(summary.get('completed_optimizer_steps')) is not int
            or summary['completed_optimizer_steps'] != step
            or type(summary.get('planned_optimizer_steps')) is not int
            or summary['planned_optimizer_steps'] != horizon
            or summary.get('training_complete') is not True
            or summary.get('stopped_before_horizon') is not (step < horizon)
            or summary.get('completion_reason') != reason):
        raise ValueError('completion summary disagrees with the committed step or plan horizon')
    from nanochat.belka_checkpoint import validate_checkpoint
    validate_checkpoint(str(folder), step, load_optimizer=True, rank=0)
    return summary


def execution_record(run, plan, hardware, *, cpu_smoke, resume):
    """Bind the initial deadline to the execution. Resume must never recreate it."""
    execution_file = run/'EXECUTION.json'
    budget_file = run/'RUN_BUDGET.json'
    hardware_file = run/'HARDWARE.json'
    identity = {'plan_sha256': plan['sha256'], 'mode': 'cpu_smoke' if cpu_smoke else 'single_h200',
                'hardware_report_sha256': hardware['sha256'] if hardware else None}
    if resume:
        records = [run/'PLAN.json', execution_file, budget_file]
        if hardware is not None:
            records.append(hardware_file)
        if any(path.is_symlink() or not path.is_file() for path in records):
            raise ValueError('resume requires the original run records, including the time budget')
        if read_json(run/'PLAN.json') != plan or (hardware is not None and read_json(hardware_file) != hardware):
            raise ValueError('saved plan or hardware report changed since the initial execution')
        budget = read_json(budget_file)
        if read_json(execution_file) != dict(identity, budget_sha256=digest(budget)):
            raise ValueError('execution mode, hardware report or time budget changed')
        start = positive(budget['started_at_unix'], 'run start time')
        end = positive(budget['deadline_unix'], 'run deadline')
        if (budget.get('plan_sha256') != plan['sha256'] or start > time.time()
                or not math.isclose(end-start, plan['budget_hours']*3600, rel_tol=0, abs_tol=0.001)):
            raise ValueError('saved wall-time budget differs from the immutable plan')
    else:
        if any(p.exists() or p.is_symlink() for p in (execution_file, budget_file, hardware_file)):
            raise ValueError('run already initialized. Use --resume with the original plan')
        now = time.time()
        budget = {'plan_sha256': plan['sha256'], 'started_at_unix': now,
                  'deadline_unix': now + plan['budget_hours']*3600}
        atomic_json(budget_file, budget)
        if hardware is not None:
            atomic_json(hardware_file, hardware)
        atomic_json(execution_file, dict(identity, budget_sha256=digest(budget)))
    return identity, budget


def check_run_disk(plan, folders, *, resume):
    """Apply the same reserve at launch, without billing completed slots twice."""
    budget = plan['checkpoint_budget']
    required = budget['required_free_bytes']
    root = Path(plan['prepared_base'])
    for folder in folders:
        # Verify the filesystem where the bytes will actually be written.
        parent = folder
        while not parent.exists() and parent != root:
            if parent.is_symlink() or parent == parent.parent:
                raise ValueError('invalid checkpoint path')
            parent = parent.parent
        if parent.resolve() != parent or parent.stat().st_dev != root.stat().st_dev:
            raise ValueError('checkpoint storage must share the measured filesystem')
    if resume:
        b = plan['budgets']
        slots = []
        for folder, horizon, interval in (
            (folders[0], b['base_iterations'], b['save_every']),
            (folders[1], b['sft_iterations'], b['sft_eval_every']),
        ):
            steps = committed_steps(folder)
            if steps:
                expected = [min(i * interval, horizon) for i in range(1, len(steps) + 1)]
                if not horizon or steps != expected:
                    raise ValueError('checkpoint history differs from the planned save schedule')
                from nanochat.belka_checkpoint import validate_checkpoint
                validate_checkpoint(str(folder), steps[-1], load_optimizer=True, rank=0)
            slots.append(len(steps))
        required = remaining_disk(budget, *slots)
    free = shutil.disk_usage(root).free
    if free <= required:
        raise ValueError(f'insufficient disk for remaining saves and headroom: {free} free, need > {required}')
    return required


def execute(plan, hardware, *, resume=False, cpu_smoke=False):
    from tools.training_plan import check_plan
    check_plan(plan, hardware)
    if cpu_smoke:
        if plan['profile'] != 'smoke' or plan['budgets']['base_iterations'] > 10 or plan['budgets']['sft_iterations'] > 10:
            raise ValueError('CPU acceptance is limited to the tiny smoke profile and <=10 steps per phase')
    elif hardware is None:
        raise ValueError('execute requires a matching measured H200 report; run tools/h200_probe.py first')
    if any(name in os.environ for name in ('WORLD_SIZE', 'RANK', 'LOCAL_RANK')):
        raise ValueError('do not wrap the single-H200 entrypoint in torchrun/DDP')
    if hardware is not None and not cpu_smoke:
        if hardware_identity(plan['profile_config']) != hardware['hardware']:
            raise ValueError('GPU/software identity differs from the measured probe')
        import torch
        free, total = torch.cuda.mem_get_info(0)
        if free < int(total * plan['memory_fraction']):
            raise ValueError('device is too busy to preserve the measured VRAM budget')
        from tools.attention_backend import verify_probe_backend
        backend_env = verify_probe_backend(plan, hardware)
    else:
        backend_env = {}
    run = inside(plan['run_base'])
    lock_root = inside(Path(plan['prepared_base'])/'.runlocks')
    lock_root.mkdir(exist_ok=True)
    fd = os.open(lock_root/(plan['model_tag']+'.lock'), os.O_CREAT | os.O_WRONLY | os.O_NOFOLLOW, 0o600)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('another process owns this run') from exc
        folders = [run/k/plan['model_tag'] for k in ('base_checkpoints', 'chatsft_checkpoints')]
        if not resume and any(committed_steps(p) for p in folders):
            raise ValueError('checkpoints already exist; use --resume with the original plan')
        import sys
        sys.path.insert(0, plan['nanochat_dir'])
        os.environ['NANOCHAT_BASE_DIR'] = str(run)
        if not cpu_smoke:
            check_run_disk(plan, folders, resume=resume)
        if not resume:
            snapshot(plan)
        execution_identity, wall_budget = execution_record(run, plan, hardware, cpu_smoke=cpu_smoke, resume=resume)
        if resume:
            snapshot(plan)
        batch = min(plan['profile_config']['device_batch_candidates']) if cpu_smoke else hardware['selected_device_batch_size']
        env = dict(os.environ, **{k: str(v) for k, v in plan['environment'].items()})
        env.update(backend_env)
        env.update(NANOCHAT_BASE_DIR=str(run), NANOCHAT_DIR=plan['nanochat_dir'],
                   PACK_DIR=str(PACK), PYTHONNOUSERSITE='1',
                   PYTHONPATH=os.pathsep.join([plan['nanochat_dir'], str(PACK)]))
        if cpu_smoke:
            env.update(CUDA_VISIBLE_DEVICES='', NANOCHAT_DTYPE='', TORCHDYNAMO_DISABLE='1')
        else:
            storage = plan['checkpoint_budget']
            env.update(compile_cache_env(PACK, plan['sha256']))
            env.update(BELKA_CHECKPOINT_SLOT_BYTES=str(storage['slot_bytes']),
                       BELKA_DISK_FLOOR_BYTES=str(storage['workspace_headroom_bytes']))
        os.environ['NANOCHAT_DTYPE'] = env['NANOCHAT_DTYPE']
        best_base = None
        results = {}
        for phase, folder, horizon in zip(('base', 'sft'), folders,
                                         (plan['budgets']['base_iterations'], plan['budgets']['sft_iterations'])):
            if phase == 'sft' and plan['budgets']['skip_sft']:
                break
            prior = phase_finished(folder, horizon)
            steps = committed_steps(folder)
            if resume:
                from nanochat.belka_checkpoint import recover_incomplete_checkpoints
                recovery = recover_incomplete_checkpoints(str(folder), max(steps) if steps else None)
                if recovery.get('archive'):
                    atomic_json(run/f'{phase}_RECOVERY_{time.time_ns()}.json', recovery)
            resuming = max(steps) if resume and steps and not prior else None
            base_cmd, sft_cmd = commands(plan, batch, cpu=cpu_smoke,
                                        base_resume=resuming if phase == 'base' else None,
                                        sft_resume=resuming if phase == 'sft' else None, base_step=best_base)
            cmd = base_cmd if phase == 'base' else sft_cmd
            if not prior:
                from tools.provenance import build_manifest
                config = {'argv': cmd, 'plan_sha256': plan['sha256'], 'resolved_device_batch_size': batch,
                          'phase': phase, 'horizon': horizon, 'model': plan['model'],
                          'hardware_report_sha256': execution_identity['hardware_report_sha256']}
                proof = build_manifest(model_tag=plan['model_tag'], phase=phase, config=config,
                    dataset_dir=plan['assets']['corpus_dir'] if phase == 'base' else str((run/'.sft_current').resolve()),
                    tokenizer_path=Path(plan['assets']['tokenizer_dir'])/'tokenizer.pkl', runtime_dir=plan['nanochat_dir'])
                attempt = time.time_ns()
                atomic_json(run/'run_manifests'/f'{phase}_{attempt}_PREPARED_RUN_MANIFEST.json', proof)
                log = run/f'{phase}_{attempt}.log'
                print(f'{phase}: {" ".join(cmd)}\nlog: {log}', flush=True)
                remaining = wall_budget['deadline_unix'] - time.time()
                if remaining <= 0:
                    raise ValueError('run wall-time budget exhausted; committed checkpoints are retained')
                with log.open('x') as stream:
                    try:
                        subprocess.run(cmd, cwd=plan['nanochat_dir'], env=env, stdout=stream,
                                       stderr=subprocess.STDOUT, check=True, timeout=remaining)
                    except subprocess.TimeoutExpired as exc:
                        atomic_json(run/'BUDGET_EXHAUSTED.json', {'plan_sha256': plan['sha256'],
                            'phase': phase, 'deadline_unix': wall_budget['deadline_unix'],
                            'completed': False, 'checkpoints_retained': True}, replace=True)
                        raise ValueError('run wall-time budget exhausted; last committed checkpoints are retained') from exc
                prior = phase_finished(folder, horizon)
                if prior is None:
                    raise ValueError(f'{phase} returned without a committed completion summary')
            best = checkpoint_choices(folder)
            from tools.provenance import build_manifest
            recorded = build_manifest(model_tag=plan['model_tag'], phase=phase,
                config={'argv': cmd, 'plan_sha256': plan['sha256'], 'resolved_device_batch_size': batch,
                        'phase': phase, 'horizon': horizon, 'model': plan['model'], 'selected_step': best,
                        'hardware_report_sha256': execution_identity['hardware_report_sha256']},
                dataset_dir=plan['assets']['corpus_dir'] if phase == 'base' else str((run/'.sft_current').resolve()),
                tokenizer_path=Path(plan['assets']['tokenizer_dir'])/'tokenizer.pkl',
                runtime_dir=plan['nanochat_dir'], checkpoint_path=folder/f'model_{best:06d}.pt')
            from tools.provenance import artifact
            recorded['checkpoints'] = [artifact(folder/f'model_{step:06d}.pt') for step in committed_steps(folder)]
            atomic_json(run/'run_manifests'/f'{phase}_{time.time_ns()}_RECORDED_RUN_MANIFEST.json', recorded)
            if phase == 'base':
                best_base = best
            results[phase] = dict(prior, selected_best_step=best, checkpoint_dir=str(folder))
        result = {'schema': 'belka-training-result-v1', 'plan_sha256': plan['sha256'],
                  'status': 'CPU_SMOKE_COMPLETE' if cpu_smoke else 'TRAINING_COMPLETE',
                  'run_base': str(run), 'phases': results, 'model_quality_accepted': False}
        atomic_json(run/'RESULT.json', result, replace=True)
        return result
    finally:
        os.close(fd)
