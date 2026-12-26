#!/usr/bin/env python3
"""Hash-bound single-H200 plan/check/execute. Planning never trains or repoints data."""
from __future__ import annotations
import argparse
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.training_artifacts import (PACK, atomic_json, digest, file_hash, inside,
    model_tag, positive, python_executable, read_json, signed_document, split_files, verify_document, verify_inventory)

from tools.h200_resources import (BASE_INTERVALS, DEFAULT_PROFILE, MIG_KIND, SFT_INTERVALS,
    checkpoint_budget, parameter_count, runtime_environment, verify_h200)

SCHEMA = 'belka-single-h200-plan-v2'
HARDWARE_SCHEMA = 'belka-h200-probe-v2'
BASE_HORIZON_POLICY = 'actual-v1'
PROBE_STEPS = 3
TIME_MARGIN = 1.35


def implementation_identity():
    paths = ('tools/training_plan.py', 'tools/training_artifacts.py', 'tools/h200_resources.py',
             'tools/execute_training_plan.py', 'tools/h200_probe.py', 'tools/attention_backend.py', 'tools/provenance.py',
             'data_pipeline/h200_evidence.py', 'ops/local/run_belka_h200_maxquality.sh')
    return {name: file_hash(PACK/name) for name in paths}


def load_profile(name, path=PACK/'configs/profiles_h200.yaml'):
    import yaml
    config = yaml.safe_load(Path(path).read_text())
    canonical = config.get('aliases', {}).get(name, name)
    if canonical not in config['profiles']:
        raise ValueError(f'unknown single-H200 profile {name!r}; choose {", ".join(config["profiles"])}')
    profile = dict(config['profiles'][canonical])
    for key in ('depth', 'aspect_ratio', 'head_dim', 'max_seq_len', 'total_batch_size',
                'sft_max_seq_len', 'sft_device_batch_size', 'sft_total_batch_size'):
        positive(profile[key], key, integer=True)
    if config['target']['ngpus'] != 1 or config['target']['precision'] != 'bfloat16':
        raise ValueError('this entrypoint supports one H200 with BF16')
    if canonical == DEFAULT_PROFILE:
        # A smaller device can change execution policy only. The architecture,
        # context, token budgets, validation and SFT recipe stay identical.
        quality = {key: value for key, value in profile.items()
                   if key not in ('description', 'device_batch_candidates', 'runtime_env', 'device')}
        reference = {key: value for key, value in config['profiles']['h200_max'].items()
                     if key not in ('description', 'device_batch_candidates')}
        if quality != reference or profile.get('device') != MIG_KIND:
            raise ValueError('MIG must preserve the full D24 quality recipe')
    elif profile.get('device', 'full') != 'full':
        raise ValueError('unexpected accelerator override for a full H200 profile')
    batches = profile['device_batch_candidates']
    if not batches or len(set(batches)) != len(batches):
        raise ValueError('batch candidates must be nonempty and unique')
    for batch in batches:
        positive(batch, 'device batch', integer=True)
        if profile['total_batch_size'] % (batch * profile['max_seq_len']):
            raise ValueError('global batch must be divisible by every candidate microbatch')
    if profile['sft_total_batch_size'] % (profile['sft_device_batch_size'] * profile['sft_max_seq_len']):
        raise ValueError('SFT global batch must be divisible by its microbatch')
    return canonical, profile, config


def runtime_identity(runtime):
    from ops.local.patch_nanochat_runtime import install
    runtime = Path(runtime).resolve(strict=True)
    path = runtime/'BELKA_RUNTIME_MANIFEST.json'
    # Verify every output against the independently rebuilt overlay. Read back
    # with strict JSON parsing so duplicate fields cannot change its meaning.
    if install(runtime, verify_only=True) != read_json(path):
        raise ValueError('runtime manifest changed while checking the overlay')
    return file_hash(path)


def verify_interpreter(python):
    """The operator chooses the venv. A plan can only confirm that choice."""
    requested = python_executable(python)
    running = Path(sys.executable)
    # Do not resolve the final symlink: two venvs can share one base interpreter.
    if (str(requested) != python or requested.parent.resolve() != running.parent.resolve()
            or requested.name != running.name):
        raise ValueError('plan Python differs from the active interpreter. Set BELKA_PYTHON '
                         'to the trusted environment used for planning')


def verify_tokenizer_runtime(runtime, assets, canonical, profile):
    for name, sha in assets['tokenizer_runtime_sha256'].items():
        if file_hash(inside(runtime/name, root=runtime, exists=True)) != sha:
            raise ValueError('tokenizer runtime differs from the one used for BPE/census')
    if canonical != 'smoke' and assets['vocab_size'] != profile['tokenizer_vocab_size']:
        raise ValueError('prepared vocabulary differs from profile')


def prepared_assets(base, *, data_report=None):
    if (base/'.belka_bundle').exists() or (base/'.belka_bundle').is_symlink():
        raise ValueError('historical bundle cannot shadow a prepared H200 corpus')
    tok = inside(base/'tokenizer', exists=True)
    tm = read_json(tok/'TOKENIZER_TRAINING_MANIFEST.json')
    if tm.get('schema') != 'belka-h200-tokenizer-v1':
        raise ValueError('train a new tokenizer on the cleaned training split first')
    if (tm['training'].get('source_split') != 'train' or tm['training'].get('validation_used') is not False
            or tm['training'].get('holdout_used') is not False):
        raise ValueError('tokenizer must be trained only on training data')
    # Content identities survive transferring the prepared directory to a server.
    # Recorded build-host paths remain provenance; local bridges select the input.
    corpus = inside(base/'.corpus_current', exists=True)
    actual_names = {p.name for split in ('train', 'val') for p in split_files(corpus, split)}
    if actual_names != {f['name'] for f in tm['corpus_files']}:
        raise ValueError('token census does not cover all current corpus shards')
    verify_inventory(corpus, tm['corpus_files'])
    if digest(tm['corpus_files']) != tm['corpus_sha256']:
        raise ValueError('invalid corpus fingerprint')
    verify_inventory(tok, tm['files'])
    if {f['name'] for f in tm['files']} != {'tokenizer.pkl', 'token_bytes.pt'}:
        raise ValueError('tokenizer inventory must bind vocabulary and byte lengths')
    if set(tm.get('tokenizer_runtime_sha256', {})) != {
            'nanochat/tokenizer.py', 'nanochat/belka_token_bytes.py', 'nanochat/belka_runtime.py'}:
        raise ValueError('tokenizer census must bind its runtime implementation')
    sft = inside(base/'.sft_current', exists=True)
    verify_inventory(sft, tm['sft_files'])
    sm = read_json(sft/'SFT_BUILD_MANIFEST.json')
    if sm.get('schema') != 'belka-sft-v9' or sm.get('dataset_version') != 'v9':
        raise ValueError('expected validated SFT v9 generation')
    for f in tm['sft_files']:
        stats = sm['validation'][f['name']]
        if stats.get('errors') != 0 or stats.get('rows', 0) <= 0 or sm['files'].get(f['name']) != f['sha256']:
            raise ValueError('SFT schema/hash validation failed')
    for split, name in [('train', 'identity_conversations.jsonl'), ('val', 'identity_conversations_val.jsonl')]:
        counts = tm['sft_counts'][split]
        for field in ('rows', 'rendered_tokens', 'supervised_tokens', 'max_rendered_tokens'):
            positive(counts[field], f'SFT {split} {field}', integer=True)
        if counts['rows'] != sm['validation'][name]['rows'] or counts['supervised_tokens'] >= counts['rendered_tokens']:
            raise ValueError('SFT token census disagrees with the validated generation')
    report_path = inside(data_report or corpus/'H200_CORPUS_MANIFEST.json', exists=True)
    dr = read_json(report_path)
    if dr.get('schema') != 'belka-h200-data-v1' or dr.get('status') != 'READY_FOR_TOKENIZER':
        raise ValueError('corpus preparation did not pass; inspect the data report')
    from data_pipeline.h200_evidence import validate_corpus_evidence
    evidence = validate_corpus_evidence(corpus, document=dr, sft_dir=sft)
    coverage = evidence['validation_coverage']
    benchmark = dr['benchmark_decontamination']
    reported = {Path(f['path']).name: f['sha256'] for f in dr['files']}
    if len(reported) != len(dr['files']) or reported != {f['name']: f['sha256'] for f in tm['corpus_files']}:
        raise ValueError('data report does not describe these corpus shards')
    if {Path(f['path']).name: f['sha256'] for f in dr['sft']['files']} != {f['name']: f['sha256'] for f in tm['sft_files']}:
        raise ValueError('SFT holdout check does not bind the current conversations')
    for split in ('train', 'val'):
        stats = tm['counts'][split]
        for field in ('tokens', 'content_tokens', 'documents', 'chars', 'utf8_bytes'):
            positive(stats[field], f'{split} {field}', integer=True)
        if stats['tokens'] != stats['content_tokens'] + stats['bos_tokens'] or stats['bos_tokens'] != stats['documents']:
            raise ValueError('token counts must include one BOS per document')
        if stats['documents'] != dr['splits'][split]['rows'] or stats['chars'] != dr['splits'][split]['chars']:
            raise ValueError('token census disagrees with preparation row/character counts')
        sources = stats.get('sources', {})
        if not sources or sum(s['tokens'] for s in sources.values()) != stats['tokens']:
            raise ValueError('per-source token census is missing or inconsistent')
        described = {name: {'rows': s['documents'], 'chars': s['chars']} for name, s in sources.items()}
        if described != dr['splits'][split].get('sources'):
            raise ValueError('per-source token census does not match the prepared mixture')
    return {
        'corpus_dir': str(corpus), 'corpus_files': tm['corpus_files'],
        'corpus_sha256': tm['corpus_sha256'], 'counts': tm['counts'],
        'tokenizer_dir': str(tok), 'tokenizer_files': tm['files'],
        'tokenizer_manifest_sha256': file_hash(tok/'TOKENIZER_TRAINING_MANIFEST.json'),
        'tokenizer_fingerprint': tm['tokenizer_fingerprint'], 'vocab_size': tm['vocab_size'],
        'tokenizer_runtime_sha256': tm['tokenizer_runtime_sha256'],
        'sft_dir': str(sft), 'sft_files': tm['sft_files'], 'sft_counts': tm['sft_counts'],
        'sft_manifest_sha256': file_hash(sft/'SFT_BUILD_MANIFEST.json'),
        'data_report': str(report_path), 'data_report_sha256': file_hash(report_path),
        'benchmark_coverage': benchmark['coverage'],
        'benchmark_manifest_sha256': benchmark['manifest_sha256'],
        'validation_coverage': coverage,
    }


def budgets(profile, assets, *, base_iterations=None, epochs=None, sft_iterations=None,
            sft_epochs=None, skip_sft=False):
    if base_iterations is not None and epochs is not None:
        raise ValueError('choose explicit base iterations or epochs, not both')
    if sft_iterations is not None and sft_epochs is not None:
        raise ValueError('choose explicit SFT iterations or epochs, not both')
    if skip_sft and (sft_iterations is not None or sft_epochs is not None):
        raise ValueError('skip-sft cannot be combined with an SFT budget')
    base_steps = base_iterations if base_iterations is not None else (
        profile.get('base_iterations') if epochs is None else None)
    if base_steps is None:
        epochs = positive(epochs if epochs is not None else profile['target_epochs'], 'epochs')
        base_steps = math.ceil(epochs * assets['counts']['train']['tokens'] / profile['total_batch_size'])
    positive(base_steps, 'base_iterations', integer=True)
    maximum_sft = max(v['max_rendered_tokens'] for v in assets['sft_counts'].values())
    sft_seq = max(profile['sft_max_seq_len'], 128 * math.ceil(maximum_sft / 128))
    if sft_seq > profile['max_seq_len']:
        raise ValueError('SFT row exceeds model context; no silent truncation')
    sft_batch = profile['sft_device_batch_size']
    sft_total = math.ceil(profile['sft_total_batch_size'] / (sft_seq * sft_batch)) * sft_seq * sft_batch
    sft_steps = 0
    if not skip_sft:
        sft_steps = sft_iterations if sft_iterations is not None else (
            profile.get('sft_iterations') if sft_epochs is None else None)
        if sft_steps is None:
            epochs_sft = positive(sft_epochs if sft_epochs is not None else profile['sft_epochs'], 'sft_epochs')
            sft_steps = max(1, math.ceil(epochs_sft * assets['sft_counts']['train']['rendered_tokens'] / sft_total))
        positive(sft_steps, 'sft_iterations', integer=True)
    interval = max(1, math.ceil(base_steps / BASE_INTERVALS))
    eval_tokens = max(profile['total_batch_size'], 4 * max(profile['device_batch_candidates']) * profile['max_seq_len'],
                      0 if profile.get('base_iterations') else 1048576)
    return {
        'base_iterations': base_steps, 'base_tokens': base_steps * profile['total_batch_size'],
        'base_dataset_passes': base_steps * profile['total_batch_size'] / assets['counts']['train']['tokens'],
        'eval_every': interval, 'save_every': interval, 'eval_tokens': eval_tokens,
        'sft_iterations': sft_steps, 'skip_sft': skip_sft,
        'sft_max_seq_len': sft_seq, 'sft_device_batch_size': sft_batch,
        'sft_total_batch_size': sft_total, 'sft_eval_every': max(1, math.ceil(sft_steps / SFT_INTERVALS)),
        'sft_eval_tokens': max(sft_total, sft_batch * sft_seq * 4,
                              2 * assets['sft_counts']['val']['rendered_tokens']),
        'sft_requested_token_passes': sft_steps * sft_total / assets['sft_counts']['train']['rendered_tokens'],
        'sft_epoch_note': 'Nominal packed-token budget; trainer records actual content/supervised tokens. Padding makes this an upper bound on content passes.',
    }


def model_config(profile, vocab_size):
    """Use one shape definition for planning, verification and the offline inventory."""
    dimension = math.ceil(profile['depth'] * profile['aspect_ratio'] / profile['head_dim']) * profile['head_dim']
    heads = dimension // profile['head_dim']
    return dict(sequence_len=profile['max_seq_len'], vocab_size=vocab_size, n_layer=profile['depth'],
                n_embd=dimension, n_head=heads, n_kv_head=heads, window_pattern=profile['window_pattern'])


def create_plan(args):
    runtime = inside(args.nanochat_dir, exists=True)
    base = inside(args.base_dir, exists=True)
    tag = model_tag(args.model_tag)
    canonical, profile, config = load_profile(args.profile)
    if args.device_batch_size is not None:
        positive(args.device_batch_size, 'device_batch_size', integer=True)
        if profile['total_batch_size'] % (args.device_batch_size * profile['max_seq_len']):
            raise ValueError('requested microbatch does not divide global batch')
        profile['device_batch_candidates'] = [args.device_batch_size]
    runtime_sha = runtime_identity(runtime)
    assets = prepared_assets(base, data_report=args.data_report)
    verify_tokenizer_runtime(runtime, assets, canonical, profile)
    steps = budgets(profile, assets, base_iterations=args.base_iterations, epochs=args.epochs,
                    sft_iterations=args.sft_iterations, sft_epochs=args.sft_epochs, skip_sft=args.skip_sft)
    hours = positive(args.budget_hours, 'budget_hours')
    model = model_config(profile, assets['vocab_size'])
    plan = {
        'schema': SCHEMA, 'requested_profile': args.profile, 'profile': canonical,
        'model_tag': tag, 'world_size': 1, 'precision': 'bfloat16',
        'horizon_policy': BASE_HORIZON_POLICY,
        'nanochat_dir': str(runtime), 'prepared_base': str(base), 'run_base': str(base/'runs'/tag),
        'python': str(python_executable(args.python or runtime/'.venv/bin/python')),
        'runtime_manifest_sha256': runtime_sha,
        'profile_file_sha256': file_hash(PACK/'configs/profiles_h200.yaml'),
        'entrypoint_sha256': file_hash(Path(__file__)),
        'implementation_sha256': implementation_identity(),
        'model': model, 'checkpoint_budget': checkpoint_budget(model, steps),
        'profile_config': profile, 'assets': assets, 'budgets': steps,
        'budget_hours': hours, 'memory_fraction': config['target']['memory_fraction'],
        'environment': runtime_environment(profile, config),
        'quality_limits': ['A profile does not prove model quality without held-out evaluation.',
                           'Independent native-speaker acceptance is separate from deterministic data checks.',
                           'Memory and runtime estimates require the matching measured H200 probe.'],
    }
    minor_gaps = assets['validation_coverage']['train_only_minor_sources']
    if minor_gaps:
        plan['quality_limits'].append('Validation has no independent examples for these minor sources: '
                                      + ', '.join(minor_gaps) + '.')
    return signed_document(plan)


def verify_measurement(row, plan, identity, backend):
    """Check all measured candidates, including those above the memory limit."""
    base = row['mode'] == 'base'
    b = plan['budgets']
    sequence = plan['model']['sequence_len'] if base else b['sft_max_seq_len']
    total = plan['profile_config']['total_batch_size'] if base else b['sft_total_batch_size']
    limit = int(identity['memory_bytes'] * plan['memory_fraction'])
    expected = dict(plan_sha256=plan['sha256'], hardware=identity, model_config=plan['model'],
                    compute_dtype='torch.bfloat16', attention_backend=backend, attention=backend['attention'],
                    optimizer='MuonAdamW', random_initial_weights=True, global_batch_tokens=total,
                    sequence=sequence, gradient_accumulation_steps=total // (row['batch'] * sequence),
                    memory_limit_bytes=limit, measured_optimizer_steps=PROBE_STEPS)
    if any(row.get(k) != v or type(row.get(k)) is not type(v) for k, v in expected.items()):
        raise ValueError('probe measurement differs from planned model, device or optimizer workload')
    peak = positive(row['peak_memory_bytes'], 'measured peak memory', integer=True)
    if row['status'] != ('PASS' if peak <= limit else 'MEMORY_RESERVE_EXCEEDED'):
        raise ValueError('probe result disagrees with the measured memory reserve')
    for key in ('optimizer_step_seconds', 'measured_losses', 'supervised_tokens_per_step'):
        if not isinstance(row.get(key), list) or len(row[key]) != PROBE_STEPS:
            raise ValueError(f'incomplete probe measurements: {key}')
    for seconds in row['optimizer_step_seconds']:
        positive(seconds, 'optimizer step duration')
    for loss in row['measured_losses']:
        if type(loss) not in (int, float) or not math.isfinite(loss) or loss < 0:
            raise ValueError('invalid measured loss')
    for tokens in row['supervised_tokens_per_step']:
        positive(tokens, 'measured token count', integer=True)
        if tokens > total or (base and tokens != total):
            raise ValueError('probe supervised token count differs from batch')
    median = statistics.median(row['optimizer_step_seconds'])
    speed = positive(row['tokens_per_second'], 'measured throughput')
    if row.get('median_optimizer_step_seconds') != median or speed != total / median:
        raise ValueError('probe throughput disagrees with optimizer timings')
    if positive(row['parameters'], 'measured parameters', integer=True) != parameter_count(plan['model']):
        raise ValueError('measured parameter count differs from the planned model')
    positive(row['flops_per_token'], 'measured FLOPs per token')


def probe_summary(plan, identity, backend, candidates, disk_free):
    """Recompute a probe decision from its measurements without touching CUDA."""
    verify_h200(identity, plan['profile_config'])
    if plan['profile_config'].get('device') == MIG_KIND:
        requested = plan['environment']['BELKA_SDPA_BACKEND']
        flags = {k + '_sdp_enabled': k == requested for k in ('flash', 'mem_efficient', 'math', 'cudnn')}
        if (backend.get('attention') != 'SDPA' or backend.get('sdpa_dispatch_flags') != flags
                or (requested == 'cudnn' and not backend.get('cudnn_version'))):
            raise ValueError('measured attention backend differs from the MIG plan')
    if (not identity['torch'] or not identity['cuda'] or identity['torch'] != backend['torch']
            or identity['cuda'] != backend['cuda'] or backend['compute_dtype'] != 'torch.bfloat16'
            or backend['attention'] != ('FA3' if backend['kernel'] else 'SDPA')):
        raise ValueError('probe backend differs from the GPU/software identity')
    positive(disk_free, 'disk_free_bytes', integer=True)
    if not isinstance(candidates, list) or not all(isinstance(row, dict) for row in candidates):
        raise ValueError('expected a list of probe candidate measurements')
    budgets = plan['budgets']
    expected = {('base', batch) for batch in plan['profile_config']['device_batch_candidates']}
    if not budgets['skip_sft']:
        expected.add(('sft', budgets['sft_device_batch_size']))
    base, sft, shapes = [], None, set()
    for row in candidates:
        key = (row['mode'], positive(row['batch'], 'probe batch', integer=True))
        if key not in expected or row.get('plan_sha256') != plan['sha256']:
            raise ValueError('unplanned or duplicate hardware candidate')
        expected.remove(key)
        if row.get('status') == 'OOM':
            continue
        verify_measurement(row, plan, identity, backend)
        shapes.add((row['parameters'], row['flops_per_token']))
        if row['status'] == 'PASS':
            if row['mode'] == 'base':
                base.append(row)
            else:
                sft = row
    if expected or not base or (not budgets['skip_sft'] and sft is None) or len(shapes) != 1:
        raise ValueError('incomplete or inconsistent base/SFT probe evidence')
    best = max(base, key=lambda row: row['tokens_per_second'])
    seconds = budgets['base_tokens'] / best['tokens_per_second']
    if sft is not None:
        seconds += budgets['sft_iterations'] * budgets['sft_total_batch_size'] / sft['tokens_per_second']
    estimate = positive(TIME_MARGIN * seconds / 3600, 'estimated_training_hours')
    reserve = checkpoint_budget(plan['model'], budgets)['required_free_bytes']
    within_budget = estimate <= plan['budget_hours'] and disk_free > reserve
    return dict(status='PASS' if within_budget else 'BUDGET_EXCEEDED',
                selected_device_batch_size=best['batch'], estimated_training_hours=estimate,
                estimated_checkpoint_bytes=reserve, safety_multiplier=TIME_MARGIN,
                estimate_is_measurement_based_not_a_guarantee=True, production_weights_written=False)


def check_plan(plan, hardware=None):
    verify_document(plan, SCHEMA)
    model_tag(plan['model_tag'])
    if type(plan['world_size']) is not int or plan['world_size'] != 1 or plan['precision'] != 'bfloat16':
        raise ValueError('plan is not a single-H200 BF16 plan')
    if plan.get('horizon_policy') != BASE_HORIZON_POLICY:
        raise ValueError('base horizon policy differs from the trainer. Create a new plan')
    verify_interpreter(plan['python'])
    runtime = inside(plan['nanochat_dir'], exists=True)
    base = inside(plan['prepared_base'], exists=True)
    if str(runtime) != plan['nanochat_dir'] or str(base) != plan['prepared_base']:
        raise ValueError('runtime and prepared paths must be canonical')
    if (str(base/'runs'/plan['model_tag']) != plan['run_base']
            or str(inside(plan['run_base'])) != plan['run_base']):
        raise ValueError('run output path differs from model tag')
    if runtime_identity(runtime) != plan['runtime_manifest_sha256']:
        raise ValueError('runtime changed since planning')
    if file_hash(PACK/'configs/profiles_h200.yaml') != plan['profile_file_sha256'] or file_hash(Path(__file__)) != plan['entrypoint_sha256']:
        raise ValueError('profile/entrypoint changed since planning; create a new plan')
    if implementation_identity() != plan['implementation_sha256']:
        raise ValueError('launch/probe implementation changed; create a new plan')
    canonical, expected, policy = load_profile(plan['profile'])
    if plan['environment'] != runtime_environment(expected, policy) or plan['memory_fraction'] != policy['target']['memory_fraction']:
        raise ValueError('planned environment/precision/memory reserve differs from policy')
    if load_profile(plan['requested_profile'])[0] != canonical:
        raise ValueError('requested profile and resolved profile differ')
    if canonical != plan['profile']:
        raise ValueError('non-canonical profile identity')
    selected = plan['profile_config']
    if set(expected) != set(selected):
        raise ValueError('profile contains unknown or missing fields')
    for key, value in expected.items():
        if key != 'device_batch_candidates' and selected.get(key) != value:
            raise ValueError(f'plan profile was changed: {key}')
    batches = selected['device_batch_candidates']
    if not batches or len(set(batches)) != len(batches):
        raise ValueError('invalid planned microbatches')
    for batch in batches:
        positive(batch, 'planned device batch', integer=True)
        if selected['total_batch_size'] % (batch * selected['max_seq_len']):
            raise ValueError('planned microbatch does not divide global batch')
    b = plan['budgets']
    if type(b['skip_sft']) is not bool:
        raise ValueError('skip_sft must be a boolean')
    expected_budget = budgets(selected, plan['assets'], base_iterations=b['base_iterations'],
        sft_iterations=None if b['skip_sft'] else b['sft_iterations'], skip_sft=b['skip_sft'])
    if b != expected_budget:
        raise ValueError('plan budget was changed or is inconsistent')
    expected_model = model_config(selected, plan['assets']['vocab_size'])
    if plan['model'] != expected_model:
        raise ValueError('model architecture differs from its selected profile')
    if plan.get('checkpoint_budget') != checkpoint_budget(expected_model, expected_budget):
        raise ValueError('checkpoint storage budget differs from model or schedule')
    positive(plan['budget_hours'], 'budget_hours')
    positive(plan['memory_fraction'], 'memory_fraction')
    if plan['memory_fraction'] >= 1:
        raise ValueError('hardware memory reserve is required')
    if prepared_assets(base, data_report=plan['assets']['data_report']) != plan['assets']:
        raise ValueError('prepared data/tokenizer/SFT changed since planning')
    verify_tokenizer_runtime(runtime, plan['assets'], canonical, selected)
    if hardware is not None:
        verify_document(hardware, HARDWARE_SCHEMA)
        if hardware.get('plan_sha256') != plan['sha256'] or hardware.get('status') != 'PASS':
            raise ValueError('hardware report did not pass for this exact plan')
        from tools.attention_backend import SCHEMA as BACKEND_SCHEMA, verify_cache
        backend = hardware.get('attention_backend', {})
        if backend.get('schema') != BACKEND_SCHEMA or backend.get('compute_dtype') != 'torch.bfloat16':
            raise ValueError('hardware report lacks a bound BF16 attention backend')
        verify_cache(inside(hardware['backend_cache'], exists=True), backend)
        expected = probe_summary(plan, hardware['hardware'], backend, hardware['candidates'],
                                 hardware['disk_free_bytes'])
        if any(hardware.get(k) != v or type(hardware.get(k)) is not type(v) for k, v in expected.items()):
            raise ValueError('hardware decision disagrees with measured batch, time or disk budget')
    return {'status': 'PASS', 'plan_sha256': plan['sha256'],
            'software_and_artifacts_verified': True, 'hardware_verified': hardware is not None,
            'production_launch_ready': hardware is not None}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest='command', required=True)
    make = commands.add_parser('plan', help='read-only resolution; optional new immutable plan file')
    make.add_argument('--profile', default=DEFAULT_PROFILE, help='default %(default)s')
    make.add_argument('--nanochat-dir', type=Path, default=PACK/'.workspace/nanochat')
    make.add_argument('--base-dir', type=Path, default=PACK/'.workspace/h200-ready/data')
    make.add_argument('--python', type=Path)
    make.add_argument('--model-tag', required=True)
    make.add_argument('--output', type=Path)
    make.add_argument('--data-report', type=Path)
    make.add_argument('--base-iterations', type=int)
    make.add_argument('--epochs', type=float)
    make.add_argument('--sft-iterations', type=int)
    make.add_argument('--sft-epochs', type=float)
    make.add_argument('--skip-sft', action='store_true')
    make.add_argument('--device-batch-size', type=int)
    make.add_argument('--budget-hours', type=float, default=168)
    for name in ('check', 'execute'):
        sub = commands.add_parser(name)
        sub.add_argument('--plan', type=Path, required=True)
        sub.add_argument('--hardware-report', type=Path)
        if name == 'execute':
            sub.add_argument('--resume', action='store_true')
            sub.add_argument('--allow-cpu-smoke', action='store_true')
    args = p.parse_args()
    try:
        if args.command == 'plan':
            result = create_plan(args)
            if args.output:
                atomic_json(inside(args.output), result)
        else:
            plan = read_json(inside(args.plan, exists=True))
            hardware = read_json(inside(args.hardware_report, exists=True)) if args.hardware_report else None
            if args.command == 'execute':
                from tools.execute_training_plan import execute
                result = execute(plan, hardware, resume=args.resume, cpu_smoke=args.allow_cpu_smoke)
            else:
                result = check_plan(plan, hardware)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, OSError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        p.exit(2, f'ERROR: {exc}\n')


if __name__ == '__main__':
    main()
