"""Read-only launch decisions using synthetic measurements, no data or GPU."""
from argparse import Namespace
from contextlib import nullcontext
import copy
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import pytest

from ops.nanochat_fork.nanochat import belka_training_horizon
from tools import h200_probe, training_plan
from tools.attention_backend import SCHEMA as BACKEND_SCHEMA
from tools.execute_training_plan import commands
from tools.training_artifacts import PACK, atomic_json, file_hash, signed_document


def signed_copy(document, **changes):
    payload = dict(document, **changes)
    payload.pop('sha256', None)
    return signed_document(payload)


@pytest.fixture
def scenario(monkeypatch, request):
    with tempfile.TemporaryDirectory(prefix='.test-h200-', dir=PACK) as folder:
        root = Path(folder)
        runtime = root/'runtime'
        runtime.mkdir()
        (runtime/'tokenizer.py').write_text('# stub')
        assets = dict(
            tokenizer_runtime_sha256={'tokenizer.py': file_hash(runtime/'tokenizer.py')},
            data_report='stub', vocab_size=32768, validation_coverage={'train_only_minor_sources': []},
            counts={'train': {'tokens': 2_000_000}},
            sft_counts={s: {'rendered_tokens': 8192, 'max_rendered_tokens': 230} for s in ('train', 'val')},
        )
        monkeypatch.setattr(training_plan, 'prepared_assets', lambda *a, **k: copy.deepcopy(assets))
        monkeypatch.setattr(training_plan, 'runtime_identity', lambda r: 'fixture')
        mig = getattr(request, 'param', '') == 'mig'
        args = Namespace(profile=training_plan.DEFAULT_PROFILE if mig else 'h200_max', nanochat_dir=runtime, base_dir=root, python=Path(sys.executable),
                         model_tag='fixture', data_report=None, device_batch_size=None, base_iterations=1000,
                         epochs=None, sft_iterations=20, sft_epochs=None, skip_sft=False, budget_hours=168)
        plan = training_plan.create_plan(args)
        identity = dict(name='NVIDIA H200', uuid='GPU-fixture', compute_capability=[9, 0],
                        memory_bytes=140_000_000_000, torch='torch-fixture', cuda='cuda-fixture')
        backend = dict(schema=BACKEND_SCHEMA, attention='SDPA', compute_dtype='torch.bfloat16',
                       torch=identity['torch'], cuda=identity['cuda'], kernel=None)
        if mig:
            identity.update(name='NVIDIA H200 NVL MIG 4g.71gb', sm_count=64, memory_bytes=74_893_492_224,
                            uuid='12345678-1000-2000-3000-0123456789ab')
            backend.update(cudnn_version=91002, sdpa_dispatch_flags={
                'math_sdp_enabled': False, 'mem_efficient_sdp_enabled': False,
                'flash_sdp_enabled': False, 'cudnn_sdp_enabled': True})
        cache = root/'cache'
        atomic_json(cache/'BACKEND.json', backend)

        def row(mode, batch, duration):
            base = mode == 'base'
            total = 262144 if base else 4096
            sequence = 2048 if base else 256
            return dict(
                mode=mode, batch=batch, status='PASS', plan_sha256=plan['sha256'], model_config=plan['model'],
                hardware=identity, compute_dtype='torch.bfloat16', attention_backend=backend,
                attention='SDPA', optimizer='MuonAdamW', random_initial_weights=True,
                global_batch_tokens=total, sequence=sequence, gradient_accumulation_steps=total//(sequence * batch),
                memory_limit_bytes=int(identity['memory_bytes'] * 0.88), peak_memory_bytes=47_000_000_000 if mig else 80_000_000_000,
                parameters=1_384_122_122, flops_per_token=10_000_000_000, measured_optimizer_steps=3,
                optimizer_step_seconds=[duration * 1.1, duration * 0.9, duration],
                median_optimizer_step_seconds=duration, tokens_per_second=total/duration,
                measured_losses=[5.0, 4.5, 5.2], supervised_tokens_per_step=[total if base else 73] * 3,
            )

        candidates = [
            row('base', 4, 12.0), row('base', 8, 10.0),
            dict(row('base', 16, 8.0), status='MEMORY_RESERVE_EXCEEDED', peak_memory_bytes=130_000_000_000),
            dict(mode='base', batch=32, status='OOM', plan_sha256=plan['sha256']),
            row('sft', 4, 2.0),
        ]
        if mig:
            candidates.extend((row('base', 1, 21.), row('base', 2, 15.)))
            candidates[2]['peak_memory_bytes'] = 68_000_000_000
        free = 271_600_000_000 if mig else 500_000_000_000
        summary = training_plan.probe_summary(plan, identity, backend, candidates, free)
        report = signed_document(dict(schema=training_plan.HARDWARE_SCHEMA, plan_sha256=plan['sha256'],
            hardware=identity, attention_backend=backend, backend_cache=str(cache),
            candidates=candidates, disk_free_bytes=free, **summary))
        yield plan, report


def test_recompute_all_candidates_and_budgets(scenario):
    plan, report = scenario
    assert report['selected_device_batch_size'] == 8
    assert report['estimated_training_hours'] == pytest.approx((1000*10 + 20*2)*1.35/3600)
    # 8 base checkpoints, 5 SFT, a spare slot and 24 GiB of working space.
    assert report['estimated_checkpoint_bytes'] == 14 * 14_027_537_336 + (24 << 30)
    base_cmd, _ = commands(plan, 8)
    assert '--horizon-policy=actual-v1' in base_cmd
    assert not training_plan.check_plan(plan)['production_launch_ready']
    assert training_plan.check_plan(plan, report)['production_launch_ready']
    assert not Path(plan['run_base']).exists()


@pytest.mark.parametrize('bad', [
    {'selected_device_batch_size': 4}, {'estimated_checkpoint_bytes': 1}, {'disk_free_bytes': 1024},
    {'estimated_training_hours': .5}, {'safety_multiplier': 1.0}, {'production_weights_written': True},
])
def test_digest_alone_cannot_validate_hardware_decision(scenario, bad):
    plan, report = scenario
    with pytest.raises(ValueError, match='hardware decision'):
        training_plan.check_plan(plan, signed_copy(report, **bad))


@pytest.mark.parametrize('bad', [
    {'tokens_per_second': 1.0}, {'optimizer_step_seconds': [12.0]}, {'measured_losses': [2, -1, 0]},
    {'supervised_tokens_per_step': [1, 2, 3]}, {'gradient_accumulation_steps': 1},
    {'measured_optimizer_steps': 0}, {'peak_memory_bytes': 130_000_000_000},
    {'random_initial_weights': False}, {'model_config': {}}, {'plan_sha256': 'wrong'}, {'parameters': 12},
])
def test_unselected_candidate_must_also_be_consistent(scenario, bad):
    plan, report = scenario
    report['candidates'][0].update(bad)
    with pytest.raises(ValueError):
        training_plan.check_plan(plan, signed_copy(report))


def test_incomplete_or_duplicate_probe_results(scenario):
    plan, report = scenario
    rows = report['candidates']
    for incomplete in (rows[1:], rows[:-1], [*rows, rows[-1]]):
        with pytest.raises(ValueError, match='incomplete|duplicate'):
            training_plan.check_plan(plan, signed_copy(report, candidates=incomplete))


@pytest.mark.parametrize('changes', [
    {'name': 'NVIDIA H200 MIG 4g.71gb'}, {'uuid': 'MIG-1234'}, {'memory_bytes': 71_000_000_000},
    {'name': 'NVIDIA H100'}, {'compute_capability': [8, 9]},
])
def test_full_device_required_for_live_and_recorded_identity(scenario, changes):
    _, report = scenario
    with pytest.raises(ValueError, match='full H200'):
        training_plan.verify_h200(dict(report['hardware'], **changes))


def test_reject_other_venv_even_when_interpreter_targets_match(scenario):
    plan, _ = scenario
    alias = Path(plan['prepared_base'])/Path(sys.executable).name
    alias.symlink_to(sys.executable)
    with pytest.raises(ValueError, match='active interpreter'):
        training_plan.check_plan(signed_copy(plan, python=str(alias)))


def test_recheck_tokenizer_implementation_and_horizon_policy(scenario):
    plan, _ = scenario
    with pytest.raises(ValueError, match='horizon policy'):
        training_plan.check_plan(signed_copy(plan, horizon_policy='legacy'))
    (Path(plan['nanochat_dir'])/'tokenizer.py').write_text('# drift')
    with pytest.raises(ValueError, match='tokenizer runtime'):
        training_plan.check_plan(plan)


def test_probe_optimizer_scales_decay_by_planned_tokens(monkeypatch):
    # No Torch operations or optimizer steps. Record only the setup arguments.
    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(device=lambda d: nullcontext()))
    monkeypatch.setitem(sys.modules, 'nanochat.belka_training_horizon', belka_training_horizon)
    reference = SimpleNamespace(num_scaling_params=lambda: dict(transformer_matrices=900, lm_head=100))
    monkeypatch.setitem(sys.modules, 'nanochat.gpt', SimpleNamespace(GPT=lambda c: reference, GPTConfig=dict))
    model = SimpleNamespace(num_scaling_params=lambda: dict(transformer_matrices=9000, lm_head=1000),
                            estimate_flops=lambda: 13000, setup_optimizer=dict)
    defaults = dict(target_param_data_ratio=12, target_flops=-1., weight_decay=.28, unembedding_lr=.008,
                    embedding_lr=.3, matrix_lr=.02, scalar_lr=.5, warmdown_ratio=.65)
    monkeypatch.setattr(h200_probe, 'trainer_defaults', lambda *args: defaults)
    plan = dict(nanochat_dir='stub', model={}, profile_config=dict(total_batch_size=512, head_dim=128,
                aspect_ratio=64), budgets={'base_iterations': 100}, horizon_policy='actual-v1')
    first, _ = h200_probe.probe_optimizer(model, plan, 'base')
    plan['budgets']['base_iterations'] *= 2
    second, _ = h200_probe.probe_optimizer(model, plan, 'base')
    assert first['weight_decay'] == pytest.approx(.28 * (512/524288)**.5 * (12*1000)/(100*512))
    assert second['weight_decay'] == first['weight_decay'] / 2
    assert first['matrix_lr'] == second['matrix_lr']


def test_resume_cannot_create_new_execution_or_reset_deadline(scenario):
    from tools.execute_training_plan import execution_record
    from tools.training_artifacts import read_json

    plan, report = scenario
    run = Path(plan['run_base'])
    with pytest.raises(ValueError, match='original run records'):
        execution_record(run, plan, report, cpu_smoke=False, resume=True)
    assert not run.exists()
    atomic_json(run/'PLAN.json', plan)
    first = execution_record(run, plan, report, cpu_smoke=False, resume=False)
    assert first == execution_record(run, plan, report, cpu_smoke=False, resume=True)
    assert first[1]['deadline_unix'] - first[1]['started_at_unix'] == pytest.approx(168 * 3600)
    with pytest.raises(ValueError, match='already initialized'):
        execution_record(run, plan, report, cpu_smoke=False, resume=False)
    path = run/'RUN_BUDGET.json'
    shifted = read_json(path)
    shifted['deadline_unix'] += 60
    shifted['started_at_unix'] += 60
    atomic_json(path, shifted, replace=True)
    with pytest.raises(ValueError, match='time budget changed'):
        execution_record(run, plan, report, cpu_smoke=False, resume=True)
    path.unlink()
    with pytest.raises(ValueError, match='original run records'):
        execution_record(run, plan, report, cpu_smoke=False, resume=True)
    assert not path.exists()


def test_only_latest_complete_checkpoint_can_end_phase(tmp_path, monkeypatch):
    from tools.execute_training_plan import phase_finished

    verified = []
    monkeypatch.setitem(sys.modules, 'nanochat.belka_checkpoint',
                        SimpleNamespace(validate_checkpoint=lambda p, step, **kw: verified.append(step)))
    summary = dict(schema='belka-training-result-v1', completed_optimizer_steps=1, planned_optimizer_steps=3,
                   training_complete=True, stopped_before_horizon=True, completion_reason='early_stopping')
    atomic_json(tmp_path/'commit_000001.json', {})
    atomic_json(tmp_path/'result_000001.json', summary)
    assert phase_finished(tmp_path, 3) == summary
    atomic_json(tmp_path/'commit_000003.json', {})
    assert phase_finished(tmp_path, 3) is None
    final = dict(summary, completed_optimizer_steps=3, stopped_before_horizon=False, completion_reason='horizon')
    for bad in ({'planned_optimizer_steps': 4}, {'training_complete': False}, {'completed_optimizer_steps': 2}):
        atomic_json(tmp_path/'result_000003.json', dict(final, **bad), replace=True)
        with pytest.raises(ValueError, match='completion summary'):
            phase_finished(tmp_path, 3)
    atomic_json(tmp_path/'result_000003.json', final, replace=True)
    assert phase_finished(tmp_path, 3) == final
    assert verified == [1, 3]


def test_consistently_understated_parameter_count_cannot_reduce_disk_reserve(scenario):
    plan, report = scenario
    rows = [dict(row, parameters=100) for row in report['candidates']]
    with pytest.raises(ValueError, match='parameter count'):
        training_plan.probe_summary(plan, report['hardware'], report['attention_backend'], rows, 1024**4)


@pytest.mark.parametrize('scenario', ['mig'], indirect=True)
def test_mig_end_to_end_admission_and_rejection(scenario):
    plan, report = scenario
    assert training_plan.check_plan(plan, report)['production_launch_ready']
    assert report['selected_device_batch_size'] == 8
    assert report['estimated_checkpoint_bytes'] < report['disk_free_bytes']
    assert plan['environment']['BELKA_SDPA_BACKEND'] == 'cudnn'
    assert plan['environment']['BELKA_CUDA_MEMORY_FRACTION'] == '0.88'
    assert plan['environment']['HF_HUB_OFFLINE'] == '1'
    assert plan['environment']['NANOCHAT_DTYPE'] == 'bfloat16'
    for changes in ({'sm_count': 60}, {'memory_bytes': 140_000_000_000},
                    {'name': 'NVIDIA H200 NVL'}, {'name': 'NVIDIA H200 NVL MIG 3g.71gb'},
                    {'compute_capability': [8, 0]}, {'uuid': 'unavailable'}):
        other = signed_copy(report, hardware=dict(report['hardware'], **changes))
        with pytest.raises(ValueError):
            training_plan.check_plan(plan, other)
    with pytest.raises(ValueError, match='attention backend'):
        training_plan.probe_summary(plan, report['hardware'],
            dict(report['attention_backend'], sdpa_dispatch_flags={}), report['candidates'], 271_000_000_000)
    with pytest.raises(ValueError, match='storage budget'):
        training_plan.check_plan(signed_copy(plan, checkpoint_budget={'required_free_bytes': 1}))
    with pytest.raises(ValueError, match='disagrees'):
        training_plan.check_plan(plan, signed_copy(report, disk_free_bytes=report['estimated_checkpoint_bytes']))
    with pytest.raises(ValueError, match='profile'):
        training_plan.check_plan(signed_copy(plan, profile_config=dict(plan['profile_config'], device='full')))
    with pytest.raises(ValueError, match='environment'):
        training_plan.check_plan(signed_copy(plan, environment=dict(plan['environment'], NANOCHAT_DTYPE='float16')))
    with pytest.raises(ValueError, match='identity|model|device'):
        training_plan.check_plan(plan, signed_copy(report, hardware=dict(report['hardware'],
            uuid='12345678-1000-2000-3000-0123456789ac')))
