#!/usr/bin/env python3
"""Offline, inference-only MIG acceptance on an untrained, synthetic D24 GPT.

Runs in its own process. No datasets, tokenizer, checkpoints, training scripts,
optimizer, targets, autograd or model publication. Does not authorize training.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.h200_resources import (DEFAULT_PROFILE, compile_cache_env, hardware_identity,
                                  parameter_count, runtime_environment)
from tools.training_artifacts import PACK, inside
from tools.training_plan import load_profile, model_config, runtime_identity


def run(runtime, batch, compile_model, backend):
    runtime = inside(runtime, exists=True)
    fingerprint = runtime_identity(runtime)
    name, profile, config = load_profile(DEFAULT_PROFILE)
    if batch not in profile['device_batch_candidates'] or batch > 16:
        raise ValueError('use a supported inference batch from 1 to 16')
    os.environ.update(TRANSFORMERS_OFFLINE='1', PYTHONDONTWRITEBYTECODE='1')
    identity = hardware_identity(profile)
    identity.pop('uuid')
    import torch
    free, total = torch.cuda.mem_get_info(0)
    if free < config['target']['memory_fraction'] * total:
        raise ValueError('MIG device is busy, forward check deferred')
    sys.path.insert(0, str(runtime))
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.common import COMPUTE_DTYPE
    from tools.attention_backend import attention_identity
    if COMPUTE_DTYPE != torch.bfloat16 or torch.is_grad_enabled():
        raise ValueError('BF16 and inference-only execution required')
    model_shape = model_config(profile, profile['tokenizer_vocab_size'])
    torch.manual_seed(471)
    torch.set_float32_matmul_precision('high')
    with torch.device('meta'):
        model = GPT(GPTConfig(**model_shape))
    model.to_empty(device='cuda:0')
    model.eval().requires_grad_(False)
    model.init_weights()
    # Do not let zero-initialized residual projections hide broken attention.
    for block in model.transformer.h:
        block.attn.c_proj.weight.normal_(0, .005)
        block.mlp.c_proj.weight.normal_(0, .002)
    parameters = sum(p.numel() for p in model.parameters())
    if parameters != parameter_count(model_shape):
        raise ValueError('parameter count differs from the planned GPT')
    sequence = model_shape['sequence_len']
    ids = torch.randint(model_shape['vocab_size'], (batch, sequence), device='cuda')
    records = []
    samples = []

    def measure(net, variant):
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        values = net(ids)
        torch.cuda.synchronize()
        first = time.perf_counter() - start
        if values.shape != (batch, sequence, model_shape['vocab_size']) or values.requires_grad:
            raise ValueError('invalid forward shape or unexpected gradient recording')
        lo, hi = torch.aminmax(values)
        if not (math.isfinite(float(lo)) and math.isfinite(float(hi))):
            raise ValueError('non-finite output')
        sample = values[:, [0, sequence//2, -1], ::64].contiguous()
        samples.append(sample.flatten().tolist())
        del values
        for _ in range(2):
            net(ids)
        times = []
        for _ in range(7):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            net(ids)
            b.record()
            b.synchronize()
            times.append(a.elapsed_time(b))
        median = statistics.median(times)
        # Verify the lowered graph. Dispatch flags alone do not prove which
        # attention operator a persisted Inductor graph actually used.
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as trace:
            net(ids)
            torch.cuda.synchronize()
        operator = f'aten::_scaled_dot_product_{backend}_attention'
        calls = sum(e.count for e in trace.key_averages() if e.key == operator)
        if calls != model_shape['n_layer']:
            raise ValueError(f'expected {model_shape["n_layer"]} {operator} calls, got {calls}')
        records.append(dict(variant=variant, first_seconds=first, median_ms=median, durations_ms=times,
                            operator=operator, attention_calls=calls,
                            forward_tokens_per_second=batch * sequence * 1000 / median,
                            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                            peak_reserved_bytes=torch.cuda.max_memory_reserved()))

    measure(model, backend + '-eager')
    if compile_model:
        if os.environ.get('TORCH_COMPILE_DISABLE') == '1' or os.environ.get('TORCHDYNAMO_DISABLE') == '1':
            raise ValueError('torch.compile disabled in the active environment')
        measure(torch.compile(model, dynamic=False, fullgraph=True), backend + '-compiled')
    cached, _ = attention_identity()
    return dict(schema='belka-forward-only-v1', status='PASS', profile=name, hardware=identity,
                backend=cached, runtime_sha256=fingerprint, parameters=parameters, batch=batch,
                sequence_length=sequence, synthetic=True, inference_only=True,
                memory_limit_bytes=int(config['target']['memory_fraction'] * total),
                compared_token_positions=[0, sequence//2, sequence-1], sampled_vocab_stride=64,
                optimizer_steps=0, training_probe_run=False, production_launch_ready=False,
                measurements=records, samples=samples)


def compare_backends(args):
    # Independent processes also isolate the CUDA allocator and kernel caches.
    reference = None
    for backend in ('flash', 'cudnn'):
        command = [sys.executable, '-B', str(Path(__file__).resolve()), '--worker', backend,
                   '--nanochat-dir', str(args.nanochat_dir), '--batch', str(args.batch)]
        if args.compile:
            command.append('--compile')
        worker = subprocess.run(command, cwd=PACK, check=True, stdout=subprocess.PIPE,
                                text=True, timeout=600)
        result = json.loads(worker.stdout)
        samples = result.pop('samples')
        if reference is None:
            reference, baseline = result, samples
            continue
        if any(result[key] != reference[key] for key in ('hardware', 'runtime_sha256', 'parameters',
                                                         'batch', 'sequence_length')):
            raise ValueError('forward measurements come from different environments')
        for record, base, actual, expected in zip(result['measurements'], reference['measurements'],
                                                  samples, baseline, strict=True):
            diff = math.fsum((a - b)**2 for a, b in zip(actual, expected, strict=True))
            norm = math.fsum(b*b for b in expected)
            error = math.sqrt(diff/norm) if norm > 0 else math.inf
            if not 0 <= error < .05:
                raise ValueError(f'large sampled logit deviation in synthetic forward: {error}')
            record.update(relative_l2=error, compared_with=base['variant'],
                          throughput_ratio=base['median_ms']/record['median_ms'])
        result['measurements'] = reference['measurements'] + result['measurements']
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', default=8, type=int)
    parser.add_argument('--compile', action='store_true', help='also test full-graph Inductor forward')
    parser.add_argument('--nanochat-dir', type=Path, default=PACK/'.workspace/nanochat')
    parser.add_argument('--worker', choices=['flash', 'cudnn'], help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.nanochat_dir = inside(args.nanochat_dir, exists=True)
    if args.worker:
        os.environ.update(runtime_environment(*load_profile(DEFAULT_PROFILE)[1:]))
        os.environ['BELKA_SDPA_BACKEND'] = args.worker
        os.environ.update(compile_cache_env(PACK, 'forward-' + args.worker))
        import torch
        with torch.inference_mode(), contextlib.redirect_stdout(sys.stderr):
            report = run(args.nanochat_dir, args.batch, args.compile, args.worker)
    else:
        lock = inside(PACK/'.workspace/h200-forward.lock')
        with lock.open('a') as f:
            fcntl.flock(f, fcntl.LOCK_NB | fcntl.LOCK_EX)
            report = compare_backends(args)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
