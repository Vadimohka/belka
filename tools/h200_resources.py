"""One-device contracts for D24 on full H200 and H200 MIG.

No Torch imports here. The private hardware report binds a CUDA UUID. Inventory
and public diagnostics deliberately omit that identifier.
"""
from __future__ import annotations

import math
import re
from tools.training_artifacts import positive

DEFAULT_PROFILE = 'h200_mig_71gb'
MIG_KIND = 'mig-4g.71gb'
BASE_INTERVALS = 8
SFT_INTERVALS = 6
GiB = 1 << 30
SLOT_PADDING = 128 << 20
WORKSPACE_HEADROOM = 24 * GiB


def verify_h200(identity, profile=None):
    """Match the device seen by CUDA, never the capacity of the MIG parent."""
    name, uid = identity['name'], identity['uuid']
    memory = positive(identity['memory_bytes'], 'GPU memory', integer=True)
    cc = identity['compute_capability']
    if (not isinstance(name, str) or not re.search(r'\bH200\b', name, re.I)
            or not isinstance(uid, str) or not uid.strip() or uid == 'unavailable'
            or not isinstance(cc, list) or any(type(n) is not int for n in cc) or cc != [9, 0]):
        raise ValueError('expected a full H200 or the explicitly selected H200 MIG profile with CUDA identity')
    kind = (profile or {}).get('device', 'full')
    if kind == MIG_KIND:
        if (not re.search(r'\bMIG\s+4g\.71gb$', name, re.I)
                or not re.fullmatch(r'(?:MIG-)?[0-9a-f]{8}-(?:[0-9a-f]{4}-){3}[0-9a-f]{12}', uid, re.I)
                or type(identity.get('sm_count')) is not int or identity['sm_count'] != 64
                or not 70_000_000_000 <= memory <= 78_000_000_000):
            raise ValueError(f'expected H200 MIG 4g.71gb (64 SM), found {name} with {memory} bytes')
    elif kind != 'full' or 'MIG' in name.upper() or uid.upper().startswith('MIG-') or memory < 120_000_000_000:
        raise ValueError(f'expected a full H200 without MIG, found {name} with {memory} bytes')


def parameter_layout(model):
    """Count pinned GPT tensors grouped by optimizer, including Muon's factored state."""
    layers, width = model['n_layer'], model['n_embd']
    vocab = ((model['vocab_size'] + 63) // 64) * 64
    heads = model['n_kv_head']
    kv = (width // model['n_head']) * heads
    ve = (layers + 1) // 2
    # q, k, v, projection, MLP up and down. Each value gate is a matrix too.
    shapes = [(width, width), (kv, width), (kv, width), (width, width),
              (4 * width, width), (width, 4 * width)]
    matrices = layers * sum(m * n for m, n in shapes) + ve * 12 * heads
    factors = layers * sum(max(m, n) for m, n in shapes) + ve * max(12, heads)
    # Token and value embeddings use BF16 on this profile. Reserve FP32 on disk
    # even for them, so no saving depends on reducing checkpoint precision.
    embeddings = vocab * (width + ve * kv)
    other_adam = vocab * width + 2 * layers + 26
    return dict(muon=matrices, factored=factors, embeddings=embeddings, other_adam=other_adam)


def parameter_count(model):
    layout = parameter_layout(model)
    return layout['muon'] + layout['embeddings'] + layout['other_adam']


def checkpoint_budget(model, budgets=None):
    """Disk upper bound for append-only one-rank MuonAdamW checkpoints.

    Both trainers evaluate and save at the same steps. The final partial
    interval counts once. Early stopping can only reduce the total. No file
    is rotated, compressed, quantized or removed to meet this bound.
    """
    base, sft = BASE_INTERVALS, SFT_INTERVALS
    if budgets is not None:
        if budgets['save_every'] != budgets['eval_every']:
            raise ValueError('separate save and validation schedules require a new checkpoint budget')
        base = math.ceil(budgets['base_iterations'] / budgets['save_every'])
        sft = 0 if budgets['skip_sft'] else math.ceil(budgets['sft_iterations'] / budgets['sft_eval_every'])
    layout = parameter_layout(model)
    # Muon saves parameters, a full momentum and a row/column variance vector.
    # AdamW saves parameters and two full moments. Gradients are never serialized.
    muon = 4 * (2 * layout['muon'] + layout['factored'])
    adam = 4 * 3 * (layout['embeddings'] + layout['other_adam'])
    upper = muon + adam
    slot = upper + SLOT_PADDING   # archive headers, both metadata copies, RNG and manifest
    # Keep one additional whole slot for interrupted writes, plus headroom for
    # caches, run records and other usage on the shared volume.
    required = (base + sft + 1) * slot + WORKSPACE_HEADROOM
    return dict(schema='belka-checkpoint-budget-v1', base_slots=base, sft_slots=sft,
                tensor_bytes_fp32_upper=upper, slot_bytes=slot, interrupted_write_slots=1,
                workspace_headroom_bytes=WORKSPACE_HEADROOM, required_free_bytes=required)


def remaining_disk(budget, base_done=0, sft_done=0):
    """Subtract only slots backed by committed steps on the verified schedule."""
    for phase, done in [('base', base_done), ('sft', sft_done)]:
        if type(done) is not int or not 0 <= done <= budget[phase + '_slots']:
            raise ValueError(f'invalid committed {phase} slot count')
    return budget['required_free_bytes'] - (base_done + sft_done) * budget['slot_bytes']


def runtime_environment(profile, policy):
    env = dict(policy['common_env'], **profile.get('runtime_env', {}))
    if profile.get('device') == MIG_KIND:
        env['BELKA_CUDA_MEMORY_FRACTION'] = str(policy['target']['memory_fraction'])
    return env


def hardware_identity(profile=None):
    import torch
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise ValueError('expose exactly one H200 with CUDA_VISIBLE_DEVICES; CUDA is unavailable or device count differs')
    props = torch.cuda.get_device_properties(0)
    identity = {'name': props.name, 'uuid': str(getattr(props, 'uuid', 'unavailable')),
                'memory_bytes': props.total_memory, 'sm_count': props.multi_processor_count, 'compute_capability': [props.major, props.minor],
                'torch': torch.__version__, 'cuda': torch.version.cuda}
    verify_h200(identity, profile)
    if not torch.cuda.is_bf16_supported():
        raise ValueError('BF16 is unavailable')
    return identity


def compile_cache_env(root, key):
    # A cached AOT graph can contain the previously lowered attention kernel.
    # Isolate by signed plan for production and by backend for diagnostics.
    if not re.fullmatch(r'[0-9a-f]{64}|forward-(?:flash|cudnn)', key):
        raise ValueError('invalid compile cache identity')
    root = root/'.workspace'/'cuda'/key
    return {'TORCHINDUCTOR_CACHE_DIR': str(root/'inductor'),
            'TRITON_CACHE_DIR': str(root/'triton'), 'CUDA_CACHE_PATH': str(root/'cuda-cache')}
