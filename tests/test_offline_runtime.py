"""Integration with a local pinned checkout. No network, datasets or optimization."""
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from ops.local.patch_nanochat_runtime import install
from tools import runtime_check

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='module')
def runtime():
    path = Path(os.environ.get('NANOCHAT_DIR', ROOT/'.workspace/nanochat'))
    if not (path/'BELKA_RUNTIME_MANIFEST.json').is_file():
        if os.environ.get('BELKA_REQUIRE_RUNTIME_TESTS') == '1':
            pytest.fail('A verified Belka runtime is required')
        pytest.skip('requires installed Belka runtime')
    install(path, verify_only=True)
    return path


@pytest.fixture
def checkout(runtime, tmp_path):
    target = tmp_path/'standalone'
    shutil.copytree(runtime/'.belka-originals', target)
    for name in ('pyproject.toml', 'uv.lock'):
        shutil.copyfile(runtime/name, target/name)
    install(target)
    return target


def test_install_and_recheck_are_idempotent(checkout):
    def snapshot():
        return {p.relative_to(checkout): p.stat().st_mtime_ns for p in checkout.rglob('*')}
    before = snapshot()
    assert install(checkout) == install(checkout, verify_only=True)
    assert snapshot() == before
    for name, symbols in [('dataloader', ['tokenizing_distributed_data_loader_bos_bestfit']),
                          ('loss_eval', ['evaluate_bpb']),
                          ('checkpoint_manager', ['save_checkpoint', 'load_checkpoint', 'find_last_step']),
                          ('flash_attention', ['_sdpa_attention'])]:
        tree = ast.parse((checkout/'nanochat'/f'{name}.py').read_text())
        assert not {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}.intersection(symbols)
    sft = (checkout/'scripts/chat_sft_be.py').read_text()
    assert sft.count('CustomJSON(filepath=identity_conversations_filepath)') == 1
    assert '--gsm8k-epochs' not in sft and '--mmlu-epochs' not in sft


@pytest.mark.parametrize('fault', ['empty', 'omitted', 'edited', 'extra', 'symlink',
                                   'lock', 'original', 'module', 'metadata'])
def test_local_runtime_manifest_is_not_authoritative(checkout, fault, tmp_path):
    manifest = checkout/'BELKA_RUNTIME_MANIFEST.json'
    obj = json.loads(manifest.read_text())
    target = checkout/'nanochat/engine.py'
    if fault == 'empty':
        obj['files'] = {}
    elif fault == 'omitted':
        del obj['files']['scripts/base_train.py']
    elif fault == 'edited':
        target.write_text('raise RuntimeError("never import me")\n')
        obj['files']['nanochat/engine.py'] = hashlib.sha256(target.read_bytes()).hexdigest()
    elif fault == 'extra':
        obj['files']['../outside'] = '0' * 64
    elif fault == 'symlink':
        outside = tmp_path/'external'
        target.rename(outside)
        target.symlink_to(outside)
    elif fault == 'lock':
        (checkout/'uv.lock').write_text('drift')
    elif fault == 'original':
        (checkout/'.belka-originals/scripts/base_train.py').write_text('drift')
    elif fault == 'module':
        (checkout/'nanochat/debug.py').write_text('# unverified')
    else:
        obj['sft_loss'] = 'unreviewed'
    manifest.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        install(checkout, verify_only=True)


def test_refuse_to_modify_unrecognized_source(checkout):
    local = checkout/'scripts/chat_web.py'
    local.write_text('# local edit\n')
    with pytest.raises(ValueError, match='unknown local edits'):
        install(checkout)
    assert local.read_text() == '# local edit\n'


def test_runtime_only_is_independent_of_sft(checkout, tmp_path):
    absent = tmp_path/'absent'
    cli = [sys.executable, str(ROOT/'ops/local/verify_nanochat_patch.py'),
           '--nanochat-dir', str(checkout), '--base-dir', str(absent), '--require-dtype-patch']
    result = subprocess.run([*cli, '--runtime-only'], text=True, capture_output=True, check=True)
    assert json.loads(result.stdout)['scope'] == 'runtime'
    result = subprocess.run(cli, text=True, capture_output=True)
    assert result.returncode == 1 and not json.loads(result.stdout)['ok']
    assert not absent.exists()


def test_checkpoint_load_materializes_only_saved_parameters(runtime, monkeypatch):
    torch = pytest.importorskip('torch')
    monkeypatch.syspath_prepend(str(runtime))
    from nanochat import checkpoint_manager as manager
    from nanochat.gpt import GPT, GPTConfig
    config = GPTConfig(sequence_len=16, vocab_size=256, n_layer=2, n_embd=64, n_head=2, n_kv_head=1)
    original = GPT(config).eval()
    original.init_weights()
    state = original.state_dict()
    monkeypatch.setattr(manager, 'load_checkpoint', lambda *a, **k: (state, None, {'model_config': vars(config)}))
    monkeypatch.setattr(manager, 'get_tokenizer', lambda: SimpleNamespace(get_vocab_size=lambda: 256))
    monkeypatch.setattr(GPT, 'init_weights', lambda *a: pytest.fail('checkpoint load initialized random weights'))
    rng = torch.get_rng_state()
    loaded, _, _ = manager.build_model('synthetic', 1, torch.device('cpu'), 'eval')
    assert torch.equal(torch.get_rng_state(), rng)
    assert all(p.data_ptr() == state[k].data_ptr() for k, p in loaded.named_parameters())
    with torch.inference_mode():
        ids = torch.arange(8).view(1, -1)
        torch.testing.assert_close(original(ids), loaded(ids), rtol=0, atol=0)


def test_gpu_inventory_redacts_identifiers(monkeypatch):
    listing = 'GPU 0: NVIDIA H200 NVL (UUID: GPU-private)\n  MIG 4g.71gb     Device  0: (UUID: MIG-private)\n'
    monkeypatch.setattr(subprocess, 'run', lambda *a, **k: SimpleNamespace(stdout=listing))
    assert runtime_check.gpu_inventory() == {
        'inventory': 'nvidia-smi', 'devices': ['NVIDIA H200 NVL'], 'mig_profiles': ['4g.71gb']}


def test_environment_repair_never_deletes_assets():
    text = (ROOT/'ops/local/clean_rebuild_env.sh').read_text()
    assert 'rm -' not in text
    assert 'exit 2' in next(line for line in text.splitlines() if '--delete-checkpoints)' in line)


@pytest.mark.parametrize('name', ['smoke', 'h200_quality', 'h200_max', 'h200_large', 'h200_mig_71gb'])
def test_profile_disk_budget_uses_exact_model_size(runtime, monkeypatch, name):
    torch = pytest.importorskip('torch')
    monkeypatch.syspath_prepend(str(runtime))
    from nanochat.gpt import GPT, GPTConfig
    profile = runtime_check.load_profile(name)[1]
    config = runtime_check.model_config(profile, profile['tokenizer_vocab_size'])
    with torch.device('meta'):
        model = GPT(GPTConfig(**config))
    assert runtime_check.parameter_count(config) == sum(p.numel() for p in model.parameters())
