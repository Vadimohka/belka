"""SDPA fallback with bottom-right causal alignment and batched KV decoding."""
import torch
import torch.nn.functional as F


def select_cuda_sdpa(backend, memory_fraction):
    """Select one installed PyTorch backend for the isolated single-device job."""
    if backend not in ('cudnn', 'flash'):
        raise ValueError('unknown BELKA_SDPA_BACKEND')
    if not torch.cuda.is_available():
        raise ValueError('a CUDA SDPA backend was requested without CUDA')
    if memory_fraction is not None:
        fraction = float(memory_fraction)
        if not 0 < fraction < 1:
            raise ValueError('CUDA memory fraction must reserve device headroom')
        torch.cuda.set_per_process_memory_fraction(fraction, device=0)
    if backend == 'cudnn' and not torch.backends.cudnn.is_available():
        raise ValueError('this profile requires cuDNN')
    torch.backends.cuda.enable_flash_sdp(backend == 'flash')
    torch.backends.cuda.enable_cudnn_sdp(backend == 'cudnn')
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(False)


def _check_window(window_size):
    if (not isinstance(window_size, (tuple, list)) or len(window_size) != 2
            or any(type(w) is not int or w < -1 for w in window_size)):
        raise ValueError('invalid attention window')


def sdpa_attention(q, k, v, window_size=(-1, -1), enable_gqa=False, causal=True):
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4 or k.shape != v.shape:
        raise ValueError('expected compatible (B,H,T,D) q/k/v tensors')
    if q.device != k.device or q.device != v.device:
        raise ValueError('q/k/v devices differ')
    tq, tk = q.size(2), k.size(2)
    if tq < 1 or tk < tq:
        raise ValueError('query/key lengths cannot be empty or negatively aligned')
    _check_window(window_size)
    left, right = window_size

    # The first query aligns to key tk - tq. Even that query cannot see
    # anything earlier than tk - tq - left. Slice before any dtype conversion.
    if left >= 0 and tk > tq + left:
        k, v = k[:, :, -(tq + left):], v[:, :, -(tq + left):]
        tk = tq + left
    k, v = k.to(q.dtype), v.to(q.dtype)
    if tq == 1:
        # The sole query is at the last key. PyTorch's is_causal=True would
        # align it to the first key of a non-square attention matrix.
        return F.scaled_dot_product_attention(q, k, v, enable_gqa=enable_gqa)
    if (left < 0 or left >= tk - 1) and (causal or right < 0 or right >= tk - 1) and tq == tk:
        return F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=enable_gqa)
    row = (tk - tq) + torch.arange(tq, device=q.device).unsqueeze(1)
    col = torch.arange(tk, device=q.device).unsqueeze(0)
    mask = torch.ones((tq, tk), dtype=torch.bool, device=q.device)
    if causal:
        mask &= col <= row
    if left >= 0:
        mask &= row - col <= left
    if right >= 0:
        mask &= col - row <= right
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=enable_gqa)


def fallback_with_kvcache(q, k_cache, v_cache, k=None, v=None, cache_seqlens=None,
                          causal=False, window_size=(-1, -1)):
    """Validate all rows, append optional KV, and attend to the populated prefix."""
    if q.ndim != 4 or k_cache.ndim != 4 or v_cache.ndim != 4:
        raise ValueError('q and cache must have four dimensions')
    batch, length, heads, dim = q.shape
    if (k_cache.shape != v_cache.shape or k_cache.size(0) != batch or k_cache.size(3) != dim
            or min(q.shape) < 1 or k_cache.size(2) < 1 or heads % k_cache.size(2)
            or q.device != k_cache.device or q.device != v_cache.device):
        raise ValueError('invalid KV cache shape')
    if (k is None) != (v is None):
        raise ValueError('k and v must be supplied together')
    if not isinstance(cache_seqlens, torch.Tensor) or cache_seqlens.shape != (batch,):
        raise ValueError('cache_seqlens must contain one position per row')
    positions = cache_seqlens.detach().cpu().tolist()
    append = length if k is not None else 0
    if any(type(p) is not int or p < 0 or p + append > k_cache.size(1) for p in positions):
        raise ValueError('KV write exceeds cache bounds')
    if k is not None and (k.shape != v.shape or k.shape[:2] != (batch, length)
                          or k.shape[2:] != k_cache.shape[2:]):
        raise ValueError('new KV shape differs from cache')
    if any(p + append < length for p in positions):
        raise ValueError('not enough keys for query positions')
    _check_window(window_size)
    if k is not None and (k.device != q.device or v.device != q.device):
        raise ValueError('new KV devices differ')
    if not all(t.is_floating_point() for t in (q, k_cache, v_cache, k, v) if t is not None):
        raise ValueError('expected floating-point query, keys, values and cache')

    def attend(rows, pos):
        end = pos + append
        if k is not None:
            k_cache[rows, pos:end] = k[rows]
            v_cache[rows, pos:end] = v[rows]
        return sdpa_attention(
            q[rows].transpose(1, 2),
            k_cache[rows, :end].transpose(1, 2),
            v_cache[rows, :end].transpose(1, 2),
            window_size, heads != k_cache.size(2), causal,
        ).transpose(1, 2)

    # Native GPT advances the whole batch together. Keep the per-row path for
    # direct callers with heterogeneous positions instead of padding their KV.
    if all(pos == positions[0] for pos in positions):
        return attend(slice(None), positions[0])
    return torch.cat([attend(slice(i, i + 1), pos) for i, pos in enumerate(positions)], dim=0)
