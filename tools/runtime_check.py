"""Offline Belka inventory and inference check. No corpus, training or GPU allocation."""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tools.training_artifacts import inside, read_json
from tools.training_plan import (
    load_profile, model_config, parameter_count, runtime_identity,
)
from tools.h200_resources import DEFAULT_PROFILE, MIG_KIND, checkpoint_budget


def gpu_inventory():
    """List physical GPUs and MIG profiles. Omit machine-specific UUIDs."""
    try:
        result = subprocess.run(['nvidia-smi', '-L'], capture_output=True,
                                text=True, timeout=8, check=True)
    except (OSError, subprocess.SubprocessError):
        return {'inventory': 'unavailable', 'devices': [], 'mig_profiles': []}
    return {
        'inventory': 'nvidia-smi',
        'devices': re.findall(r'^GPU \d+:\s*(.*?)\s+\(UUID:', result.stdout, re.M),
        'mig_profiles': re.findall(r'^\s*MIG\s+(\S+)\s+Device ', result.stdout, re.M),
    }


def inference_check():
    """Compare cached and full logits on two fixed integer sequences."""
    import torch
    from nanochat.engine import KVCache
    from nanochat.gpt import GPT, GPTConfig

    torch.set_num_threads(1)
    with torch.inference_mode(), torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(19)
        model = GPT(GPTConfig(sequence_len=16, vocab_size=256, n_layer=2, n_embd=64,
                              n_head=2, n_kv_head=1, window_pattern='SL')).eval()
        model.init_weights()
        # Exercise both attention and the embedding carried between chunks.
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(0, .03)
        model.smear_lambda.fill_(.25)
        tokens = torch.arange(24, device='cpu').reshape(2, 12)
        full = model(tokens)
        cache = KVCache(2, 1, 16, 32, 2, 'cpu', torch.float32)
        cached = torch.cat([model(x, kv_cache=cache) for x in tokens.split([7, 4, 1], dim=1)], 1)
        if cache.get_pos() != 12 or not torch.isfinite(full).all():
            raise ValueError('invalid KV position or non-finite CPU logits')
        torch.testing.assert_close(cached, full, rtol=3e-5, atol=3e-5)
        return {'device': 'cpu', 'synthetic': True, 'kv_max_abs_error': float((cached - full).abs().max())}


def check(runtime, profile_name):
    runtime = inside(runtime, exists=True)
    fingerprint = runtime_identity(runtime)
    manifest = read_json(runtime / 'BELKA_RUNTIME_MANIFEST.json')
    sys.path.insert(0, str(runtime))
    for module in ('torch', 'tiktoken', 'rustbpe', 'pyarrow.parquet', 'fastapi', 'uvicorn',
                   'nanochat.dataloader', 'nanochat.loss_eval', 'nanochat.checkpoint_manager',
                   'nanochat.engine', 'scripts.chat_web', 'tasks.customjson'):
        imported = importlib.import_module(module)
        if module.startswith(('nanochat.', 'scripts.', 'tasks.')):
            if not Path(imported.__file__).resolve().is_relative_to(runtime):
                raise ValueError(f'wrong runtime for {module}')
    import torch
    from nanochat.gpt import GPT, GPTConfig
    canonical, profile, _ = load_profile(profile_name)
    config = model_config(profile, profile['tokenizer_vocab_size'])
    with torch.device('meta'):
        model = GPT(GPTConfig(**config))
    parameters = sum(p.numel() for p in model.parameters())
    if parameters != parameter_count(config):
        raise ValueError('planned parameter count differs from the runtime model')
    storage = checkpoint_budget(config)
    reserve = storage['required_free_bytes']
    free = shutil.disk_usage(ROOT).free
    gpu = gpu_inventory()
    warnings = []
    mig = profile.get('device') == MIG_KIND
    if mig and '4g.71gb' not in gpu['mig_profiles']:
        warnings.append('The selected profile requires an H200 MIG 4g.71gb instance.')
    elif not mig and gpu['mig_profiles']:
        warnings.append('MIG detected. The production profile requires a full H200.')
    if not any('H200' in name.upper() for name in gpu['devices']):
        warnings.append('No H200 visible in nvidia-smi inventory.')
    if free <= reserve:
        warnings.append('Insufficient free disk for the planned checkpoint reserve.')
    if torch.__version__.split('+')[0] != '2.9.1':
        warnings.append('Installed PyTorch differs from the upstream 2.9.1 pin.')
    return {
        'software': 'PASS', 'python': platform.python_version(), 'torch': torch.__version__,
        'torch_cuda_build': torch.version.cuda, 'nanochat_commit': manifest['upstream_commit'],
        'runtime_sha256': fingerprint, 'verified_files': len(manifest['files']),
        'inference': inference_check(), 'profile': canonical, 'parameters': parameters,
        'checkpoint_budget': storage, 'checkpoint_reserve_bytes': reserve, 'disk_free_bytes': free,
        'disk_headroom_bytes': free - reserve, 'disk_budget_fits': free > reserve,
        'device_batch_candidates': profile['device_batch_candidates'],
        'accumulation_by_batch': {b: profile['total_batch_size'] // (b * profile['max_seq_len'])
                                  for b in profile['device_batch_candidates']},
        'gpu': gpu, 'warnings': warnings, 'data_checked': False, 'hardware_probe_run': False,
        'production_launch_ready': False,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--nanochat-dir', type=Path, default=ROOT/'.workspace/nanochat')
    parser.add_argument('--profile', default=DEFAULT_PROFILE)
    args = parser.parse_args()
    # Set before Torch and nanochat imports, including optional kernel discovery.
    os.environ.update(CUDA_VISIBLE_DEVICES='', HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
                      WANDB_MODE='disabled', NANOCHAT_DTYPE='float32', TORCH_COMPILE_DISABLE='1')
    for key in ('BELKA_SDPA_BACKEND', 'BELKA_CUDA_MEMORY_FRACTION'):
        os.environ.pop(key, None)
    try:
        result = check(args.nanochat_dir, args.profile)
    except (AssertionError, ImportError, KeyError, OSError, RuntimeError, ValueError,
            subprocess.SubprocessError) as exc:
        print(json.dumps({'software': 'FAIL', 'error': str(exc), 'production_launch_ready': False}))
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
