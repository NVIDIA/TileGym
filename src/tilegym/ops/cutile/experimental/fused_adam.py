# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Fused multi-tensor Adam / AdamW step (experimental).

One kernel launch updates every parameter in a list:

* Scheduling: the host builds, once per set of parameter sizes, a tile table with one entry per
  tile of the concatenated tile space (which tensor, which tile inside it). A persistent grid of
  blocks reads its entries directly, so no block walks the tensor list.
* Optimizer state: exp_avg and exp_avg_sq each live in ONE flat buffer made by
  `fused_adam_state`. Every parameter's segment starts at a multiple of STATE_ALIGN elements, so
  the state of tile j of tensor i is tile (state_base[i] + j) of the flat buffer for any supported
  tile size. Passing two flat buffers instead of two tensor lists halves the per-launch host cost,
  which grows with the number of list entries.
* Math in fp32 for every storage dtype. 1 - beta, 1 - lr * weight_decay and the bias corrections
  are formed in fp64 on the host and passed in, because forming 1 - 0.999 from an fp32 beta is
  off by about 1.3e-5 relative.

Semantics follow torch.optim.Adam / AdamW (amsgrad=False, maximize=False): weight_decay == 0
skips the decay term; AdamW decays with p * (1 - lr * wd) as torch's for-loop, foreach and
CPU-fused paths do (torch's CUDA fused kernel uses p - lr * wd * p, which differs only for inf
params: there inf becomes nan, here it stays inf).

Not supported: tensor-list arguments cannot be captured in CUDA graphs by cuda-tile yet; no
amsgrad, maximize or AMP grad scaling; one step count shared by every tensor of a call.
"""

import functools
import math

import cuda.tile as ct
import torch

from tilegym.backend import register_impl
from tilegym.experimental import experimental_kernel

ConstInt = ct.Constant[int]
ConstBool = ct.Constant[bool]

# Each parameter's state segment starts at a multiple of this many elements. Every supported tile
# size divides it, so one state layout works with every kernel config.
STATE_ALIGN = 4096
_SUPPORTED_TILES = (256, 512, 1024, 2048, 4096)
_SUPPORTED_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_CONFIG_KEYS = {"tile", "num_blocks", "latency", "occupancy", "check_inputs"}

# Default config per (param dtype, state dtype), from sweeps on A100-SXM4-80GB over tile size,
# blocks per SM and the load-latency / occupancy hints (TinyLlama-1.1B parameter shapes). The best
# config differs by dtype; using the bf16 one for fp32 costs about 12%, for bf16 params with fp32
# state about 37%.
_DEFAULT_CONFIGS = {
    "16bit": dict(tile=2048, blocks_per_sm=8, latency=10, occupancy=8),
    "fp32": dict(tile=4096, blocks_per_sm=16, latency=10, occupancy=0),
    "16bit_fp32_state": dict(tile=1024, blocks_per_sm=16, latency=0, occupancy=16),
}


@ct.function
def _load_f32(arr, j, TILE: ConstInt, LATENCY: ConstInt):
    if LATENCY == 0:
        t = ct.load(arr, index=(j,), shape=(TILE,), padding_mode=ct.PaddingMode.ZERO)
    else:
        t = ct.load(arr, index=(j,), shape=(TILE,), padding_mode=ct.PaddingMode.ZERO, latency=LATENCY)
    return ct.astype(t, ct.float32)


@ct.function
def _adam_math(
    p,
    g,
    m,
    v,
    beta1,
    one_minus_beta1,
    beta2,
    one_minus_beta2,
    eps,
    weight_decay,
    decay_factor,
    step_size,
    bias_correction2_sqrt,
    ADAMW: ConstBool,
    HAS_WD: ConstBool,
):
    """Adam / AdamW update on fp32 tiles. Returns the new (p, m, v)."""
    if HAS_WD:
        if ADAMW:
            p = p * decay_factor
        else:
            g = g + p * weight_decay
    m = m * beta1 + g * one_minus_beta1
    v = v * beta2 + g * g * one_minus_beta2
    denom = ct.sqrt(v) / bias_correction2_sqrt + eps
    p = p - m / denom * step_size
    return p, m, v


def _fused_adam_body(
    params,  # list of 1D arrays (one dtype), updated in place
    grads,  # list of 1D arrays, same sizes as params
    exp_avg,  # flat 1D state buffer from fused_adam_state, updated in place
    exp_avg_sq,  # flat 1D state buffer from fused_adam_state, updated in place
    tile_tensor,  # int32 [total tiles]: which tensor tile t belongs to
    tile_local,  # int32 [total tiles]: which tile inside that tensor
    state_base,  # int32 [num tensors]: first state tile of each tensor's segment
    beta1,
    one_minus_beta1,
    beta2,
    one_minus_beta2,
    eps,
    weight_decay,
    decay_factor,  # 1 - lr * weight_decay
    step_size,  # lr / (1 - beta1 ** step)
    bias_correction2_sqrt,  # sqrt(1 - beta2 ** step)
    TILE: ConstInt,
    NUM_BLOCKS: ConstInt,
    ADAMW: ConstBool,
    HAS_WD: ConstBool,
    LATENCY: ConstInt,
):
    t = ct.bid(0)
    total = tile_tensor.shape[0]
    while t < total:
        i = ct.gather(tile_tensor, t)
        j = ct.gather(tile_local, t)
        s = ct.gather(state_base, i) + j
        p_arr = params[i]
        g_arr = grads[i]
        p = _load_f32(p_arr, j, TILE, LATENCY)
        g = _load_f32(g_arr, j, TILE, LATENCY)
        m = _load_f32(exp_avg, s, TILE, LATENCY)
        v = _load_f32(exp_avg_sq, s, TILE, LATENCY)
        p, m, v = _adam_math(
            p,
            g,
            m,
            v,
            beta1,
            one_minus_beta1,
            beta2,
            one_minus_beta2,
            eps,
            weight_decay,
            decay_factor,
            step_size,
            bias_correction2_sqrt,
            ADAMW,
            HAS_WD,
        )
        ct.store(p_arr, index=(j,), tile=ct.astype(p, p_arr.dtype))
        ct.store(exp_avg, index=(s,), tile=ct.astype(m, exp_avg.dtype))
        ct.store(exp_avg_sq, index=(s,), tile=ct.astype(v, exp_avg_sq.dtype))
        t += NUM_BLOCKS


@functools.lru_cache(maxsize=None)
def _make_fused_adam_kernel(occupancy: int):
    kernel = ct.kernel(_fused_adam_body, occupancy=occupancy) if occupancy else ct.kernel(_fused_adam_body)
    return experimental_kernel(kernel)


@functools.lru_cache(maxsize=16)
def _state_size(numels):
    return _state_layout(numels)[1]


def _state_layout(numels):
    """Start offset (elements) of each parameter's state segment, and the total buffer size."""
    starts, offset = [], 0
    for n in numels:
        starts.append(offset)
        offset += (n + STATE_ALIGN - 1) // STATE_ALIGN * STATE_ALIGN
    return starts, offset


@functools.lru_cache(maxsize=16)
def _tile_table(numels, tile, device):
    """(tile_tensor, tile_local, state_base) int32 tables for one set of parameter sizes."""
    n_tiles = torch.tensor([(n + tile - 1) // tile for n in numels], dtype=torch.int64)
    total = int(n_tiles.sum())
    if total >= 2**31:
        raise ValueError("fused_adam: too many tiles for int32 tables; use a larger tile")
    tile_tensor = torch.repeat_interleave(torch.arange(len(numels)), n_tiles)
    first_tile = torch.cumsum(n_tiles, 0) - n_tiles
    tile_local = torch.arange(total) - torch.repeat_interleave(first_tile, n_tiles)
    starts, _ = _state_layout(numels)
    state_base = torch.tensor([s // tile for s in starts], dtype=torch.int64)
    return tuple(x.to(device=device, dtype=torch.int32) for x in (tile_tensor, tile_local, state_base))


def fused_adam_state(params, state_dtype=None):
    """Zero-initialized (exp_avg, exp_avg_sq) flat buffers for `params`, in the layout the kernel
    expects: one segment per parameter, each starting at a multiple of STATE_ALIGN elements.

    Args:
        params: list of parameter tensors (one dtype, one device).
        state_dtype: dtype of the state buffers; defaults to the parameter dtype. float32 state
            with bfloat16 / float16 params is supported.
    """
    if not params:
        raise ValueError("fused_adam_state: empty parameter list")
    dtype = state_dtype or params[0].dtype
    if dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"fused_adam_state: unsupported state dtype {dtype}")
    _, total = _state_layout([p.numel() for p in params])
    device = params[0].device
    return (
        torch.zeros(total, dtype=dtype, device=device),
        torch.zeros(total, dtype=dtype, device=device),
    )


def fused_adam_state_views(params, flat_state):
    """Per-parameter views (each with the parameter's shape) into one flat state buffer, for
    inspection or checkpointing. Writing to a view writes to the buffer."""
    starts, total = _state_layout([p.numel() for p in params])
    if flat_state.numel() != total:
        raise ValueError(f"fused_adam_state_views: buffer has {flat_state.numel()} elements, expected {total}")
    return [flat_state[s : s + p.numel()].view(p.shape) for s, p in zip(starts, params)]


def _default_config(param_dtype, state_dtype):
    if param_dtype == torch.float32:
        return _DEFAULT_CONFIGS["fp32"]
    if state_dtype == torch.float32:
        return _DEFAULT_CONFIGS["16bit_fp32_state"]
    return _DEFAULT_CONFIGS["16bit"]


def _explain_bad_lists(params, grads):
    """Slow path, only after the fast checks failed: find the first offending tensor for the error."""
    device = params[0].device
    for name, tensors in (("params", params), ("grads", grads)):
        dtype = tensors[0].dtype
        if dtype not in _SUPPORTED_DTYPES:
            raise ValueError(f"fused_adam: unsupported {name} dtype {dtype}")
        for t in tensors:
            if t.dtype != dtype:
                raise ValueError(f"fused_adam: all {name} must have one dtype, got {dtype} and {t.dtype}")
            if t.device != device:
                raise ValueError(f"fused_adam: all tensors must be on {device}, {name} has one on {t.device}")
            if not t.is_contiguous():
                raise ValueError(f"fused_adam: {name} must be contiguous")
    for p, g in zip(params, grads):
        if g.dtype != p.dtype:
            raise ValueError(f"fused_adam: grads must have the params' dtype {p.dtype}, got {g.dtype}")
        if g.shape != p.shape:
            raise ValueError(f"fused_adam: grad shape {tuple(g.shape)} != param shape {tuple(p.shape)}")
    raise ValueError("fused_adam: invalid params / grads")


def _check_lists(params, grads, numels):
    """Every param and grad on one device with one dtype, contiguous, and each grad the size of its param.

    One C++ call groups all tensors by (device, dtype), the same helper torch's fused optimizers use,
    instead of reading .dtype / .device from thousands of tensors in Python."""
    if any(g is None for g in grads):
        i = next(k for k, g in enumerate(grads) if g is None)
        raise ValueError(f"fused_adam: grads[{i}] is None")
    try:
        groups = torch._C._group_tensors_by_device_and_dtype([params, grads], False)
    except RuntimeError:
        groups = None
    if not groups or len(groups) != 1:
        _explain_bad_lists(params, grads)
    (device, dtype) = next(iter(groups))
    if dtype not in _SUPPORTED_DTYPES:
        raise ValueError(f"fused_adam: unsupported params dtype {dtype}")
    if numels != tuple(map(torch.Tensor.numel, grads)):
        _explain_bad_lists(params, grads)
    if not (all(map(torch.Tensor.is_contiguous, params)) and all(map(torch.Tensor.is_contiguous, grads))):
        _explain_bad_lists(params, grads)


def tile_fused_adam(
    params,
    grads,
    exp_avg,
    exp_avg_sq,
    step,
    lr,
    beta1=0.9,
    beta2=0.999,
    eps=1e-8,
    weight_decay=0.0,
    adamw=True,
    **kwargs,
):
    """One Adam / AdamW step over every tensor in `params`, in place, in one kernel launch.

    Args:
        params: list of parameter tensors (one dtype: float32, bfloat16 or float16; contiguous).
        grads: list of gradients, each with its param's dtype and number of elements (shapes are not
            compared; the update is elementwise in memory order).
        exp_avg, exp_avg_sq: flat state buffers from `fused_adam_state(params, ...)`.
        step: number of this step (int, >= 1), shared by every tensor.
        lr, beta1, beta2, eps, weight_decay: as in torch.optim.Adam / AdamW.
        adamw: True for decoupled weight decay (AdamW), False for L2 (Adam).
        **kwargs: optional kernel config overrides: tile (256..4096, power of two), num_blocks,
            latency (load latency hint, 0 = compiler default), occupancy (0 = compiler default),
            check_inputs (default True).
    """
    unknown = set(kwargs) - _CONFIG_KEYS
    if unknown:
        raise TypeError(f"fused_adam: unexpected arguments {sorted(unknown)}")
    if not params:
        return
    n = len(params)
    if len(grads) != n:
        raise ValueError(f"fused_adam: got {n} params and {len(grads)} grads")
    if int(step) < 1:
        raise ValueError(f"fused_adam: step must be >= 1, got {step}")
    device = params[0].device
    if device.type != "cuda":
        raise ValueError(f"fused_adam: tensors must be on a CUDA device, got {device}")
    lr, beta1, beta2, eps, weight_decay = (float(x) for x in (lr, beta1, beta2, eps, weight_decay))

    numels = tuple(map(torch.Tensor.numel, params))
    if kwargs.get("check_inputs", True):
        _check_lists(params, grads, numels)
        for name, buf in (("exp_avg", exp_avg), ("exp_avg_sq", exp_avg_sq)):
            if buf.dim() != 1 or not buf.is_contiguous() or buf.device != device:
                raise ValueError(f"fused_adam: {name} must be a contiguous 1D buffer from fused_adam_state")
            if buf.dtype not in _SUPPORTED_DTYPES:
                raise ValueError(f"fused_adam: unsupported {name} dtype {buf.dtype}")
        if exp_avg.dtype != exp_avg_sq.dtype:
            raise ValueError("fused_adam: exp_avg and exp_avg_sq must have the same dtype")
        total = _state_size(numels)
        if exp_avg.numel() != total or exp_avg_sq.numel() != total:
            raise ValueError(
                f"fused_adam: state buffers must have {total} elements for these params "
                "(create them with fused_adam_state)"
            )

    cfg = _default_config(params[0].dtype, exp_avg.dtype)
    tile = kwargs.get("tile", cfg["tile"])
    if tile not in _SUPPORTED_TILES:
        raise ValueError(f"fused_adam: tile must be one of {_SUPPORTED_TILES}, got {tile}")
    num_blocks = kwargs.get("num_blocks") or (
        torch.cuda.get_device_properties(device).multi_processor_count * cfg["blocks_per_sm"]
    )
    latency = kwargs.get("latency", cfg["latency"])
    occupancy = kwargs.get("occupancy", cfg["occupancy"])

    flat_params = [p if p.dim() == 1 else p.view(-1) for p in params]
    flat_grads = [g if g.dim() == 1 else g.view(-1) for g in grads]
    tables = _tile_table(numels, tile, device)

    step = int(step)
    scalars = (
        beta1,
        1.0 - beta1,
        beta2,
        1.0 - beta2,
        eps,
        weight_decay,
        1.0 - lr * weight_decay,
        lr / (1.0 - beta1**step),
        math.sqrt(1.0 - beta2**step),
    )
    ct.launch(
        torch.cuda.current_stream(),
        (num_blocks, 1, 1),
        _make_fused_adam_kernel(occupancy),
        (
            flat_params,
            flat_grads,
            exp_avg,
            exp_avg_sq,
            *tables,
            *scalars,
            tile,
            num_blocks,
            bool(adamw),
            weight_decay != 0.0,
            latency,
        ),
    )


register_impl("fused_adam", backend="cutile")(tile_fused_adam)
