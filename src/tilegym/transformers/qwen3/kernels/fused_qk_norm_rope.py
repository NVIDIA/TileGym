# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Qwen3 fused per-head Q/K RMSNorm + RoPE cuTile kernel.

Replaces ``q_norm``, ``k_norm`` and ``apply_rotary_pos_emb`` in ``Qwen3Attention.forward`` with one launch.
Computes in float32 and rounds to the storage dtype when stored.
"""

import cuda.tile as ct
import torch

ConstInt = ct.Constant[int]
PAD_ZERO = ct.PaddingMode.ZERO


@ct.kernel
def _fused_qk_norm_rope_kernel(
    q,  # (B, HQ, S, 2, D // 2) in-place view
    k,  # (B, HK, S, 2, D // 2) in-place view
    q_weight,  # (2, D // 2)
    k_weight,  # (2, D // 2)
    cos,  # (COS_BS, S, 2, D // 2)
    sin,  # (COS_BS, S, 2, D // 2)
    eps: float,
    COS_BS: ConstInt,
    SEQ_LEN: ConstInt,
    HEAD_DIM: ConstInt,
    TILE_QH: ConstInt,
    TILE_KH: ConstInt,
    TILE_HD: ConstInt,
):
    bid = ct.bid(0)
    batch_idx = bid // SEQ_LEN
    row_idx = bid % SEQ_LEN
    cos_batch_idx = 0 if COS_BS == 1 else batch_idx
    inv_dim = ct.truediv(1.0, HEAD_DIM)

    # cos / sin for this position. Both halves are loaded: HF's rotary tables repeat the same values in
    # each half, but the rotation below then matches ``x * cos + rotate_half(x) * sin`` for any cos / sin.
    cos_1 = (
        ct.load(cos, index=(cos_batch_idx, row_idx, 0, 0), shape=(1, 1, 1, TILE_HD), padding_mode=PAD_ZERO)
        .reshape((1, TILE_HD))
        .astype(ct.float32)
    )
    cos_2 = (
        ct.load(cos, index=(cos_batch_idx, row_idx, 1, 0), shape=(1, 1, 1, TILE_HD), padding_mode=PAD_ZERO)
        .reshape((1, TILE_HD))
        .astype(ct.float32)
    )
    sin_1 = (
        ct.load(sin, index=(cos_batch_idx, row_idx, 0, 0), shape=(1, 1, 1, TILE_HD), padding_mode=PAD_ZERO)
        .reshape((1, TILE_HD))
        .astype(ct.float32)
    )
    sin_2 = (
        ct.load(sin, index=(cos_batch_idx, row_idx, 1, 0), shape=(1, 1, 1, TILE_HD), padding_mode=PAD_ZERO)
        .reshape((1, TILE_HD))
        .astype(ct.float32)
    )

    # ####################################################################
    # Q: per-head RMSNorm over the full head (both halves), then rotate
    # ####################################################################
    q_1 = (
        ct.load(q, index=(batch_idx, 0, row_idx, 0, 0), shape=(1, TILE_QH, 1, 1, TILE_HD), padding_mode=PAD_ZERO)
        .reshape((TILE_QH, TILE_HD))
        .astype(ct.float32)
    )
    q_2 = (
        ct.load(q, index=(batch_idx, 0, row_idx, 1, 0), shape=(1, TILE_QH, 1, 1, TILE_HD), padding_mode=PAD_ZERO)
        .reshape((TILE_QH, TILE_HD))
        .astype(ct.float32)
    )
    q_w_1 = ct.load(q_weight, index=(0, 0), shape=(1, TILE_HD), padding_mode=PAD_ZERO).astype(ct.float32)
    q_w_2 = ct.load(q_weight, index=(1, 0), shape=(1, TILE_HD), padding_mode=PAD_ZERO).astype(ct.float32)

    q_mean_sq = (ct.sum(q_1 * q_1, axis=1, keepdims=True) + ct.sum(q_2 * q_2, axis=1, keepdims=True)) * inv_dim
    q_rstd = ct.rsqrt(q_mean_sq + eps)  # (TILE_QH, 1)
    q_1 = q_1 * q_rstd * q_w_1
    q_2 = q_2 * q_rstd * q_w_2

    # y = [x1, x2] * [cos_1, cos_2] + [-x2, x1] * [sin_1, sin_2]
    new_q_1 = q_1 * cos_1 - q_2 * sin_1
    new_q_2 = q_2 * cos_2 + q_1 * sin_2
    ct.store(
        q,
        index=(batch_idx, 0, row_idx, 0, 0),
        tile=new_q_1.reshape((1, TILE_QH, 1, 1, TILE_HD)).astype(q.dtype),
    )
    ct.store(
        q,
        index=(batch_idx, 0, row_idx, 1, 0),
        tile=new_q_2.reshape((1, TILE_QH, 1, 1, TILE_HD)).astype(q.dtype),
    )

    # ####################################################################
    # K: same pattern with its own weight and head count
    # ####################################################################
    k_1 = (
        ct.load(k, index=(batch_idx, 0, row_idx, 0, 0), shape=(1, TILE_KH, 1, 1, TILE_HD), padding_mode=PAD_ZERO)
        .reshape((TILE_KH, TILE_HD))
        .astype(ct.float32)
    )
    k_2 = (
        ct.load(k, index=(batch_idx, 0, row_idx, 1, 0), shape=(1, TILE_KH, 1, 1, TILE_HD), padding_mode=PAD_ZERO)
        .reshape((TILE_KH, TILE_HD))
        .astype(ct.float32)
    )
    k_w_1 = ct.load(k_weight, index=(0, 0), shape=(1, TILE_HD), padding_mode=PAD_ZERO).astype(ct.float32)
    k_w_2 = ct.load(k_weight, index=(1, 0), shape=(1, TILE_HD), padding_mode=PAD_ZERO).astype(ct.float32)

    k_mean_sq = (ct.sum(k_1 * k_1, axis=1, keepdims=True) + ct.sum(k_2 * k_2, axis=1, keepdims=True)) * inv_dim
    k_rstd = ct.rsqrt(k_mean_sq + eps)  # (TILE_KH, 1)
    k_1 = k_1 * k_rstd * k_w_1
    k_2 = k_2 * k_rstd * k_w_2

    new_k_1 = k_1 * cos_1 - k_2 * sin_1
    new_k_2 = k_2 * cos_2 + k_1 * sin_2
    ct.store(
        k,
        index=(batch_idx, 0, row_idx, 0, 0),
        tile=new_k_1.reshape((1, TILE_KH, 1, 1, TILE_HD)).astype(k.dtype),
    )
    ct.store(
        k,
        index=(batch_idx, 0, row_idx, 1, 0),
        tile=new_k_2.reshape((1, TILE_KH, 1, 1, TILE_HD)).astype(k.dtype),
    )


def _next_power_of_2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def fused_qk_norm_rope_cutile(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused per-head RMSNorm + full RoPE for Q and K in one kernel launch.

    Args:
        q: (B, HQ, S, D) projected queries, modified in place. May be a transposed view.
        k: (B, HK, S, D) projected keys, modified in place. HK may differ from HQ (GQA).
        q_weight, k_weight: (D,) ``q_norm`` / ``k_norm`` weights.
        cos, sin: (1 or B, S, D) rotary tables, full head width.
        eps: RMSNorm epsilon.

    Returns:
        ``(q, k)``, the same tensors.
    """
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError(f"q and k must be 4-D (B, H, S, D), got {tuple(q.shape)} and {tuple(k.shape)}")
    batch_size, n_q_head, seq_len, head_dim = q.shape
    n_kv_head = k.shape[1]
    if (k.shape[0], k.shape[2], k.shape[3]) != (batch_size, seq_len, head_dim):
        raise ValueError(f"q and k must agree on (B, S, D), got {tuple(q.shape)} and {tuple(k.shape)}")
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim must be even for RoPE, got {head_dim}")
    if q_weight.numel() != head_dim or k_weight.numel() != head_dim:
        raise ValueError(
            f"q_weight and k_weight must have length {head_dim}, got {q_weight.numel()} and {k_weight.numel()}"
        )
    if cos.ndim == 2:
        cos = cos.unsqueeze(0)
        sin = sin.unsqueeze(0)
    if sin.shape != cos.shape:
        raise ValueError(f"sin shape {tuple(sin.shape)} must equal cos shape {tuple(cos.shape)}")
    if cos.ndim != 3 or cos.shape[0] not in (1, batch_size) or cos.shape[1] != seq_len:
        raise ValueError(
            f"cos/sin shape {tuple(cos.shape)} must be (1 or {batch_size}, {seq_len}, {head_dim}) to match q/k"
        )
    if cos.shape[-1] != head_dim:
        raise ValueError(
            f"only full RoPE is supported: cos/sin last dim ({cos.shape[-1]}) must equal head_dim ({head_dim})"
        )

    half_dim = head_dim // 2
    ct.launch(
        torch.cuda.current_stream(),
        (batch_size * seq_len, 1, 1),
        _fused_qk_norm_rope_kernel,
        (
            q.unflatten(-1, (2, half_dim)),
            k.unflatten(-1, (2, half_dim)),
            q_weight.reshape(2, half_dim),
            k_weight.reshape(2, half_dim),
            cos.unflatten(-1, (2, half_dim)),
            sin.unflatten(-1, (2, half_dim)),
            eps,
            cos.shape[0],
            seq_len,
            head_dim,
            _next_power_of_2(n_q_head),
            _next_power_of_2(n_kv_head),
            _next_power_of_2(half_dim),
        ),
    )
    return q, k
