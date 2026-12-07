# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

import functools

import cuda.tile as ct
import torch

from tilegym.backend import register_impl

ConstInt = ct.Constant[int]
ConstFloat = ct.Constant[float]


@ct.kernel(num_worker_warps=8)
def _attn_res_fwd_kernel(
    V,
    w_query,
    w_norm,
    out,
    alpha_out,
    rstd_out,
    eps: ConstFloat,
    BLOCK_D: ConstInt,
    MAX_BLOCKS: ConstInt,
):
    tok = ct.bid(0)
    block_ids = ct.arange(MAX_BLOCKS, dtype=ct.int32)

    wq = ct.reshape(
        ct.load(w_query, index=(0,), shape=(BLOCK_D,), padding_mode=ct.PaddingMode.ZERO),
        (BLOCK_D,),
    ).astype(ct.float32)
    wn = ct.reshape(
        ct.load(w_norm, index=(0,), shape=(BLOCK_D,), padding_mode=ct.PaddingMode.ZERO),
        (BLOCK_D,),
    )

    scores = ct.full((MAX_BLOCKS,), float("-inf"), dtype=ct.float32)
    score_max = ct.full((), float("-inf"), dtype=ct.float32)

    for i in range(MAX_BLOCKS):
        if i < V.shape[0]:
            v = ct.reshape(
                ct.load(V, index=(i, tok, 0), shape=(1, 1, BLOCK_D), padding_mode=ct.PaddingMode.ZERO),
                (BLOCK_D,),
            ).astype(ct.float32)
            ms = ct.sum(v * v, axis=0) / V.shape[-1]
            rstd = ct.rsqrt(ms + eps)
            ct.scatter(rstd_out, (tok, i), rstd, check_bounds=False)

            k = ct.astype(v * rstd, wn.dtype) * wn
            score = ct.sum(wq * k.astype(ct.float32), axis=0)
            scores = ct.where(block_ids == i, score, scores)
            score_max = ct.maximum(score_max, score)

    exp_scores = ct.where(block_ids < V.shape[0], ct.exp(scores - score_max), 0.0)
    alpha = exp_scores / ct.sum(exp_scores, axis=0)

    for i in range(MAX_BLOCKS):
        if i < V.shape[0]:
            alpha_i = ct.sum(ct.where(block_ids == i, alpha, 0.0), axis=0)
            ct.scatter(alpha_out, (tok, i), alpha_i, check_bounds=False)

    h = ct.zeros((BLOCK_D,), dtype=ct.float32)
    for i in range(MAX_BLOCKS):
        if i < V.shape[0]:
            v = ct.reshape(
                ct.load(V, index=(i, tok, 0), shape=(1, 1, BLOCK_D), padding_mode=ct.PaddingMode.ZERO),
                (BLOCK_D,),
            ).astype(ct.float32)
            alpha_i = ct.sum(ct.where(block_ids == i, alpha, 0.0), axis=0)
            h = h + alpha_i * v

    ct.store(out, index=(tok, 0), tile=ct.reshape(ct.astype(h, out.dtype), (1, BLOCK_D)))


@ct.kernel(num_worker_warps=8)
def _attn_res_bwd_kernel(
    dh,
    V,
    w_query,
    w_norm,
    alpha_in,
    rstd_in,
    dV,
    dW_query,
    dW_norm,
    BLOCK_D: ConstInt,
    MAX_BLOCKS: ConstInt,
):
    tok = ct.bid(0)
    cols = ct.arange(BLOCK_D, dtype=ct.int32)
    block_ids = ct.arange(MAX_BLOCKS, dtype=ct.int32)

    dh_row = ct.reshape(
        ct.load(dh, index=(tok, 0), shape=(1, BLOCK_D), padding_mode=ct.PaddingMode.ZERO),
        (BLOCK_D,),
    ).astype(ct.float32)
    wq = ct.reshape(
        ct.load(w_query, index=(0,), shape=(BLOCK_D,), padding_mode=ct.PaddingMode.ZERO),
        (BLOCK_D,),
    ).astype(ct.float32)
    wn = ct.reshape(
        ct.load(w_norm, index=(0,), shape=(BLOCK_D,), padding_mode=ct.PaddingMode.ZERO),
        (BLOCK_D,),
    ).astype(ct.float32)

    d_alpha = ct.zeros((MAX_BLOCKS,), dtype=ct.float32)
    alpha = ct.zeros((MAX_BLOCKS,), dtype=ct.float32)

    for i in range(MAX_BLOCKS):
        if i < V.shape[0]:
            v = ct.reshape(
                ct.load(V, index=(i, tok, 0), shape=(1, 1, BLOCK_D), padding_mode=ct.PaddingMode.ZERO),
                (BLOCK_D,),
            ).astype(ct.float32)
            alpha_i = ct.gather(alpha_in, (tok, i), check_bounds=False)
            d_alpha_i = ct.sum(dh_row * v, axis=0)
            d_alpha = ct.where(block_ids == i, d_alpha_i, d_alpha)
            alpha = ct.where(block_ids == i, alpha_i, alpha)

    sum_alpha_dalpha = ct.sum(alpha * d_alpha, axis=0)
    d_scores = alpha * (d_alpha - sum_alpha_dalpha)
    dw_query_acc = ct.zeros((BLOCK_D,), dtype=ct.float32)
    dw_norm_acc = ct.zeros((BLOCK_D,), dtype=ct.float32)

    for i in range(MAX_BLOCKS):
        if i < V.shape[0]:
            v = ct.reshape(
                ct.load(V, index=(i, tok, 0), shape=(1, 1, BLOCK_D), padding_mode=ct.PaddingMode.ZERO),
                (BLOCK_D,),
            ).astype(ct.float32)
            alpha_i = ct.sum(ct.where(block_ids == i, alpha, 0.0), axis=0)
            dscore_i = ct.sum(ct.where(block_ids == i, d_scores, 0.0), axis=0)
            rstd = ct.gather(rstd_in, (tok, i), check_bounds=False)

            dv_from_sum = alpha_i * dh_row
            v_norm = v * rstd
            dk = dscore_i * wq * wn
            sum_dk_v = ct.sum(dk * v, axis=0)
            dv_from_score = rstd * dk - rstd * rstd * rstd * (sum_dk_v / V.shape[-1]) * v
            dv = dv_from_sum + dv_from_score
            ct.store(dV, index=(i, tok, 0), tile=ct.reshape(ct.astype(dv, dV.dtype), (1, 1, BLOCK_D)))

            dw_query_acc = dw_query_acc + dscore_i * v_norm * wn
            dw_norm_acc = dw_norm_acc + dscore_i * wq * v_norm

    ct.atomic_add(dW_query, cols, dw_query_acc, check_bounds=True)
    ct.atomic_add(dW_norm, cols, dw_norm_acc, check_bounds=True)


@ct.kernel(num_worker_warps=8)
def _attn_res_fwd_tile_kernel(
    V,
    w_query,
    w_norm,
    out,
    alpha_out,
    rstd_out,
    eps: ConstFloat,
    BLOCK_D: ConstInt,
    MAX_BLOCKS: ConstInt,
):
    # Same math as _attn_res_fwd_kernel, but the token's (n_blocks, D) slab of V is
    # loaded once as a 2D tile and the per-block loops become axis-1 reductions.
    tok = ct.bid(0)
    block_ids = ct.arange(MAX_BLOCKS, dtype=ct.int32)
    valid = block_ids < V.shape[0]

    wq = ct.reshape(
        ct.load(w_query, index=(0,), shape=(BLOCK_D,), padding_mode=ct.PaddingMode.ZERO),
        (1, BLOCK_D),
    ).astype(ct.float32)
    wn = ct.reshape(
        ct.load(w_norm, index=(0,), shape=(BLOCK_D,), padding_mode=ct.PaddingMode.ZERO),
        (1, BLOCK_D),
    )
    v = ct.reshape(
        ct.load(V, index=(0, tok, 0), shape=(MAX_BLOCKS, 1, BLOCK_D), padding_mode=ct.PaddingMode.ZERO),
        (MAX_BLOCKS, BLOCK_D),
    ).astype(ct.float32)

    rstd = ct.rsqrt(ct.sum(v * v, axis=1) / V.shape[-1] + eps)
    k = ct.astype(v * ct.reshape(rstd, (MAX_BLOCKS, 1)), wn.dtype) * wn
    scores = ct.where(valid, ct.sum(wq * k.astype(ct.float32), axis=1), float("-inf"))
    exp_scores = ct.where(valid, ct.exp(scores - ct.max(scores, axis=0)), 0.0)
    alpha = exp_scores / ct.sum(exp_scores, axis=0)
    h = ct.sum(ct.reshape(alpha, (MAX_BLOCKS, 1)) * v, axis=0)

    ct.scatter(rstd_out, (tok, block_ids), rstd, mask=valid)
    ct.scatter(alpha_out, (tok, block_ids), alpha, mask=valid)
    ct.store(out, index=(tok, 0), tile=ct.reshape(ct.astype(h, out.dtype), (1, BLOCK_D)))


@ct.kernel(num_worker_warps=8)
def _attn_res_bwd_tile_kernel(
    dh,
    V,
    w_query,
    w_norm,
    alpha_in,
    rstd_in,
    dV,
    dW_query,
    dW_norm,
    BLOCK_D: ConstInt,
    MAX_BLOCKS: ConstInt,
):
    # Same per-token math as _attn_res_bwd_kernel with the token's V slab loaded once.
    # Each program handles a strided set of tokens and accumulates
    # u = sum_tok sum_i d_score_i * rstd_i * v_i, so dW_query += u * w_norm and
    # dW_norm += u * w_query need one atomic each per program instead of per token.
    pid = ct.bid(0)
    num_programs = ct.num_blocks(0)
    cols = ct.arange(BLOCK_D, dtype=ct.int32)
    block_ids = ct.arange(MAX_BLOCKS, dtype=ct.int32)
    valid = block_ids < V.shape[0]

    wq = ct.reshape(
        ct.load(w_query, index=(0,), shape=(BLOCK_D,), padding_mode=ct.PaddingMode.ZERO),
        (1, BLOCK_D),
    ).astype(ct.float32)
    wn = ct.reshape(
        ct.load(w_norm, index=(0,), shape=(BLOCK_D,), padding_mode=ct.PaddingMode.ZERO),
        (1, BLOCK_D),
    ).astype(ct.float32)
    wq_wn = wq * wn
    u = ct.zeros((1, BLOCK_D), dtype=ct.float32)

    for tok in range(pid, V.shape[1], num_programs):
        dh_row = ct.reshape(
            ct.load(dh, index=(tok, 0), shape=(1, BLOCK_D), padding_mode=ct.PaddingMode.ZERO),
            (1, BLOCK_D),
        ).astype(ct.float32)
        v = ct.reshape(
            ct.load(V, index=(0, tok, 0), shape=(MAX_BLOCKS, 1, BLOCK_D), padding_mode=ct.PaddingMode.ZERO),
            (MAX_BLOCKS, BLOCK_D),
        ).astype(ct.float32)
        alpha = ct.gather(alpha_in, (tok, block_ids), mask=valid, padding_value=0.0)
        rstd = ct.gather(rstd_in, (tok, block_ids), mask=valid, padding_value=0.0)

        d_alpha = ct.sum(v * dh_row, axis=1)
        d_scores = alpha * (d_alpha - ct.sum(alpha * d_alpha, axis=0))
        # sum(dk * v) with dk = d_score * w_query * w_norm
        sum_dk_v = d_scores * ct.sum(v * wq_wn, axis=1)

        alpha_2d = ct.reshape(alpha, (MAX_BLOCKS, 1))
        rstd_2d = ct.reshape(rstd, (MAX_BLOCKS, 1))
        d_scores_2d = ct.reshape(d_scores, (MAX_BLOCKS, 1))
        coef_v = ct.reshape(rstd * rstd * rstd * (sum_dk_v / V.shape[-1]), (MAX_BLOCKS, 1))
        dv = alpha_2d * dh_row + rstd_2d * d_scores_2d * wq_wn - coef_v * v
        ct.store(dV, index=(0, tok, 0), tile=ct.reshape(ct.astype(dv, dV.dtype), (MAX_BLOCKS, 1, BLOCK_D)))
        u = u + ct.reshape(ct.sum(d_scores_2d * rstd_2d * v, axis=0), (1, BLOCK_D))

    ct.atomic_add(dW_query, cols, ct.reshape(u * wn, (BLOCK_D,)), check_bounds=True)
    ct.atomic_add(dW_norm, cols, ct.reshape(u * wq, (BLOCK_D,)), check_bounds=True)


def _next_power_of_2(value: int) -> int:
    return 1 << (value - 1).bit_length()


def _get_max_blocks(n_blocks: int) -> int:
    # Must be a power of two >= n_blocks, or the trailing blocks are skipped.
    return max(4, _next_power_of_2(n_blocks))


# The tile kernels hold a token's whole (MAX_BLOCKS, BLOCK_D) fp32 slab; above this many
# elements fall back to the per-block kernels.
_TILE_MAX_ELEMS = 32768


def _use_tile_kernels(max_blocks: int, block_d: int) -> bool:
    return max_blocks * block_d <= _TILE_MAX_ELEMS


@functools.lru_cache(maxsize=None)
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


class AttnResCuTileFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, V_stacked, w_query, w_norm, eps):
        V_stacked = V_stacked.contiguous()
        w_query = w_query.contiguous()
        w_norm = w_norm.contiguous()
        orig_shape = V_stacked.shape
        n_blocks = orig_shape[0]
        hidden_size = orig_shape[-1]
        for name, w in (("w_query", w_query), ("w_norm", w_norm)):
            if tuple(w.shape) != (hidden_size,):
                raise ValueError(f"attn_res: {name} must have shape ({hidden_size},), got {tuple(w.shape)}")
        V = V_stacked.reshape(n_blocks, -1, hidden_size).contiguous()
        n_tokens = V.shape[1]

        out = torch.empty(n_tokens, hidden_size, device=V.device, dtype=V.dtype)
        alpha = torch.empty(n_tokens, n_blocks, device=V.device, dtype=torch.float32)
        rstd = torch.empty(n_tokens, n_blocks, device=V.device, dtype=torch.float32)
        block_d = _next_power_of_2(hidden_size)
        max_blocks = _get_max_blocks(n_blocks)

        ct.launch(
            torch.cuda.current_stream(),
            (n_tokens,),
            _attn_res_fwd_tile_kernel if _use_tile_kernels(max_blocks, block_d) else _attn_res_fwd_kernel,
            (V, w_query, w_norm, out, alpha, rstd, float(eps), int(block_d), int(max_blocks)),
        )

        ctx.save_for_backward(V, w_query, w_norm, alpha, rstd)
        ctx.orig_shape = orig_shape
        return out.view(orig_shape[1:])

    @staticmethod
    def backward(ctx, dh):
        V, w_query, w_norm, alpha, rstd = ctx.saved_tensors
        n_blocks, n_tokens, hidden_size = V.shape
        dh = dh.contiguous().reshape(n_tokens, hidden_size)
        dV = torch.empty_like(V)
        dW_query = torch.zeros(hidden_size, dtype=torch.float32, device=dh.device)
        dW_norm = torch.zeros(hidden_size, dtype=torch.float32, device=dh.device)
        block_d = _next_power_of_2(hidden_size)
        max_blocks = _get_max_blocks(n_blocks)

        if _use_tile_kernels(max_blocks, block_d):
            kernel = _attn_res_bwd_tile_kernel
            grid = (min(n_tokens, _num_sms(dh.device.index)),)
        else:
            kernel = _attn_res_bwd_kernel
            grid = (n_tokens,)

        ct.launch(
            torch.cuda.current_stream(),
            grid,
            kernel,
            (
                dh,
                V,
                w_query,
                w_norm,
                alpha,
                rstd,
                dV,
                dW_query,
                dW_norm,
                int(block_d),
                int(max_blocks),
            ),
        )

        return dV.view(ctx.orig_shape), dW_query.to(w_query.dtype), dW_norm.to(w_norm.dtype), None


@register_impl("liger.attn_res", backend="cutile")
def attn_res(
    V_stacked: torch.Tensor,
    w_query: torch.Tensor,
    w_norm: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    return AttnResCuTileFunction.apply(V_stacked, w_query, w_norm, eps)
