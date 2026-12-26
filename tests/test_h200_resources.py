"""Resource policy tests, with synthetic records only. No training or data access."""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace
import pytest

from ops.nanochat_fork.nanochat import belka_checkpoint
from ops.nanochat_fork.nanochat.belka_stream import SequencePacker, TokenizedSource
from tools.execute_training_plan import check_run_disk
from tools.h200_resources import (DEFAULT_PROFILE, checkpoint_budget, compile_cache_env,
                                  parameter_layout, remaining_disk)
from tools.training_artifacts import PACK
from tools.training_plan import budgets, load_profile, model_config, parameter_count


def d24(name=DEFAULT_PROFILE):
    p = load_profile(name)[1]
    return p, model_config(p, p['tokenizer_vocab_size'])


def test_same_model_tokens_eval_and_sft_across_devices():
    full, full_shape = d24('h200_max')
    mig, shape = d24()
    assert shape == full_shape
    assert shape['n_layer'] == 24 and shape['sequence_len'] == 2048
    assert parameter_count(shape) == 1_384_122_122
    assets = dict(counts={'train': {'tokens': 1_635_285_758}},
                  sft_counts={s: {'rendered_tokens': 320_000, 'max_rendered_tokens': 450}
                              for s in ('train', 'val')})
    plan = budgets(mig, assets)
    assert plan == budgets(full, assets)
    assert plan['base_tokens'] >= 3 * assets['counts']['train']['tokens']
    assert plan['sft_max_seq_len'] == 512
    assert mig['device_batch_candidates'] == [1, 2, 4, 8, 16, 32]
    for b in mig['device_batch_candidates']:
        assert 262144 // (b * 2048) * (b * 2048) == 262144
    expected = checkpoint_budget(shape, plan)
    assert expected == checkpoint_budget(shape)
    assert expected['required_free_bytes'] == 236_182_863_816
    assert expected['required_free_bytes'] + 2 * 7_349_667_840 < 271_600_000_000


@pytest.mark.parametrize('profile', [DEFAULT_PROFILE, 'h200_max', 'h200_large', 'h200_quality', 'smoke'])
def test_all_storage_terms_match_real_parameter_shapes(profile, monkeypatch):
    torch = pytest.importorskip('torch')
    path = Path(os.environ.get('NANOCHAT_DIR', PACK/'.workspace/nanochat'))
    if not (path/'nanochat/gpt.py').exists():
        pytest.skip('installed runtime required')
    monkeypatch.syspath_prepend(str(path))
    from nanochat.gpt import GPT, GPTConfig
    _, shape = d24(profile)
    with torch.device('meta'):
        model = GPT(GPTConfig(**shape))
    layout = parameter_layout(shape)
    matrices = list(model.transformer.h.parameters())
    assert all(p.ndim == 2 for p in matrices)
    assert layout['factored'] == sum(max(p.shape) for p in matrices)
    assert layout['muon'] == sum(p.numel() for p in matrices)
    embedding_size = sum(p.numel() for p in model.value_embeds.parameters()) + model.transformer.wte.weight.numel()
    assert layout['embeddings'] == embedding_size
    adam = sum(p.numel() for p in model.parameters()) - layout['muon']
    nbytes = 4 * (sum(2 * p.numel() + max(p.shape) for p in matrices) + 3 * adam)
    assert checkpoint_budget(shape)['tensor_bytes_fp32_upper'] == nbytes


def test_resume_accounts_for_committed_files_only(tmp_path, monkeypatch):
    _, model = d24()
    b = dict(base_iterations=17, eval_every=3, save_every=3, sft_iterations=0, sft_eval_every=1, skip_sft=True)
    storage = checkpoint_budget(model, b)
    assert (storage['base_slots'], storage['sft_slots']) == (6, 0)
    plan = dict(prepared_base=str(tmp_path), checkpoint_budget=storage, budgets=b)
    folders = [tmp_path/'base', tmp_path/'sft']
    folders[0].mkdir()
    checked = []
    monkeypatch.setitem(sys.modules, 'nanochat.belka_checkpoint',
        SimpleNamespace(validate_checkpoint=lambda path, step, **kw: checked.append((step, kw))))
    for step in (3, 6, 9):
        (folders[0]/f'commit_{step:06d}.json').write_text('{}')
    (folders[0]/'pending_000012.json').write_text('{}')
    need = remaining_disk(storage, 3)
    monkeypatch.setattr(shutil, 'disk_usage', lambda p: SimpleNamespace(free=need + 1))
    assert check_run_disk(plan, folders, resume=True) == need
    assert checked == [(9, {'load_optimizer': True, 'rank': 0})]
    with pytest.raises(ValueError, match='insufficient disk'):
        check_run_disk(plan, folders, resume=False)
    monkeypatch.setattr(shutil, 'disk_usage', lambda p: SimpleNamespace(free=need))
    with pytest.raises(ValueError, match='insufficient disk'):
        check_run_disk(plan, folders, resume=True)
    (folders[0]/'commit_000006.json').unlink()
    with pytest.raises(ValueError, match='schedule'):
        check_run_disk(plan, folders, resume=True)
    with pytest.raises(ValueError):
        remaining_disk(storage, 7)


def test_partial_write_guard_is_prepublication(tmp_path, monkeypatch):
    torch = pytest.importorskip('torch')
    monkeypatch.setenv('BELKA_DISK_FLOOR_BYTES', '1024')
    monkeypatch.setenv('BELKA_CHECKPOINT_SLOT_BYTES', str(16 << 20))
    monkeypatch.setattr(shutil, 'disk_usage', lambda path: SimpleNamespace(free=(16 << 20) + 1024))
    target = tmp_path/'new'
    with pytest.raises(ValueError, match='insufficient free disk'):
        belka_checkpoint._check_save_space(target, {}, {}, 20, 1)
    monkeypatch.setattr(shutil, 'disk_usage', lambda path: SimpleNamespace(free=1 << 30))
    # A tiny view still serializes its full backing storage.
    view = torch.empty(3_000_000, dtype=torch.float32)[:1]
    with pytest.raises(ValueError, match='exceed'):
        belka_checkpoint._check_save_space(target, {'view': view}, {}, 20, 1)
    belka_checkpoint._check_save_space(target, {'view': view.clone()}, {}, 20, 1)
    assert not target.exists()


def test_compile_cache_isolated_by_plan_and_backend(tmp_path):
    keys = ['forward-cudnn', 'forward-flash', 'a'*64, 'b'*64]
    envs = [compile_cache_env(tmp_path, k) for k in keys]
    for k in envs[0]:
        assert len({env[k] for env in envs}) == len(keys)
    with pytest.raises(ValueError):
        compile_cache_env(tmp_path, '../cache')


class TextSource:
    def __init__(self):
        self.counter = 0

    def state_dict(self):
        return {'counter': self.counter}

    def restore(self, state):
        self.counter = state['counter']

    def __next__(self):
        self.counter += 1
        return ('вожык ' * (1 + self.counter % 11)) + str(self.counter)


class Tokenizer:
    def encode(self, texts, prepend, num_threads):
        assert num_threads == 4
        return [[prepend] + list(t.encode()) for t in texts]


@pytest.mark.parametrize('documents', [1, 3, 128])
@pytest.mark.parametrize('size', [1, 4, 16])
def test_batched_read_ahead_preserves_pending_inputs_and_cursor(documents, size):
    def make(batch, state=None):
        source = TextSource()
        if batch:
            source = TokenizedSource(source, Tokenizer(), 300, documents, 4)
        return SequencePacker(source, lambda t: t if batch else [300] + list(t.encode()), size, 47, 'v1', state)
    batched, serial = make(True), make(False)
    for i in range(20):
        rows, state = next(batched)
        assert (rows, state) == next(serial)
        if i % 4 == 0:
            saved = json.loads(json.dumps(state))
            assert next(make(False, saved)) == next(make(True, saved)) == (rows, state)


def test_failed_batch_never_advances_cursor():
    source = TextSource()
    broken = SimpleNamespace(encode=lambda *a, **k: [])
    batched = TokenizedSource(source, broken, 300, 10, 4)
    state = batched.state_dict()
    with pytest.raises(ValueError, match='document count'):
        next(batched)
    assert batched.state_dict() == source.state_dict() == state


def test_real_cpu_tokenizer_and_stream_resume_without_assets(monkeypatch):
    """Fixed byte encoding with explicit ranks, no fitting, downloads or corpus."""
    torch = pytest.importorskip('torch')
    tiktoken = pytest.importorskip('tiktoken')
    runtime = Path(os.environ.get('NANOCHAT_DIR', PACK/'.workspace/nanochat'))
    if not (runtime/'nanochat/tokenizer.py').is_file():
        pytest.skip('installed runtime required')
    monkeypatch.syspath_prepend(str(runtime))
    from nanochat.tokenizer import SPLIT_PATTERN, RustBPETokenizer
    encoding = tiktoken.Encoding('local-bytetest', pat_str=SPLIT_PATTERN,
        mergeable_ranks={bytes([i]): i for i in range(256)}, special_tokens={'<|bos|>': 256})
    tokenizer = RustBPETokenizer(encoding, '<|bos|>')
    source = TokenizedSource(TextSource(), tokenizer, 256, 128, 8)
    serial = SequencePacker(TextSource(), lambda s: tokenizer.encode(s, prepend=256), 4, 2048, 'fixed')
    batched = SequencePacker(source, lambda ids: ids, 4, 2048, 'fixed')
    for _ in range(6):
        actual, before = next(batched)
        expected, cursor = next(serial)
        assert before == cursor and torch.equal(torch.tensor(actual), torch.tensor(expected))


def test_inference_report_never_accepted_as_training_measurement():
    from tools.training_plan import HARDWARE_SCHEMA
    from tools.training_artifacts import signed_document, verify_document
    report = signed_document(dict(schema='belka-forward-only-v1', status='PASS',
                                  production_launch_ready=False, optimizer_steps=0))
    with pytest.raises(ValueError):
        verify_document(report, HARDWARE_SCHEMA)


def test_device_limits_applied_before_first_kernel(monkeypatch):
    torch = pytest.importorskip('torch')
    from ops.nanochat_fork.nanochat.belka_attention import select_cuda_sdpa
    calls = {}
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.backends.cudnn, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'set_per_process_memory_fraction',
                        lambda x, device: calls.update(memory=(x, device)))
    for backend in ('flash', 'math', 'cudnn', 'mem_efficient'):
        monkeypatch.setattr(torch.backends.cuda, 'enable_' + backend + '_sdp',
                            lambda on, name=backend: calls.update({name: on}))
    select_cuda_sdpa('cudnn', '0.88')
    assert calls == dict(memory=(0.88, 0), flash=False, math=False, cudnn=True, mem_efficient=False)
    for fraction in ('-1', '0', '1', 'nan'):
        with pytest.raises(ValueError):
            select_cuda_sdpa('cudnn', fraction)
