# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""
TileGym operations interface - unified interface for all operations.

This module provides operation interfaces that automatically dispatch to the appropriate
backend implementation based on the current backend setting.
"""

from typing import Any
from typing import List
from typing import Optional
from typing import Tuple
from typing import Union

import torch

from tilegym.backend import dispatch
from tilegym.backend import get_current_backend

# ============================================================================
# NN Operations
# ============================================================================


@dispatch(
    "get_apply_rope_func",
    fallback_backend="triton",
)
def get_apply_rope_func(model: str = "llama"):
    """
    Returns a callable that applies Rotary Position Embedding (RoPE) for a given model variant.

    Args:
        model: Model name that determines the RoPE layout transformation. Supported: 'llama', 'qwen2', 'qwen3_5', 'deepseek'

    Returns:
        Callable implementing RoPE application with signature similar to `apply_rope_base`
    """
    raise NotImplementedError(f"get_apply_rope_func is not implemented for {get_current_backend()}")


@dispatch(
    "apply_rope_base",
    fallback_backend="triton",
)
def apply_rope_base(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: Optional[torch.Tensor] = None,
    unsqueeze_dim: int = 1,
    use_tma: bool = False,
    partial_rotary_factor: float = 1.0,
):
    """
    Applies Rotary Position Embedding (RoPE) to query and key tensors.

    Args:
        q: Query tensor of shape (B, H_q, S, D)
        k: Key tensor of shape (B, H_kv, S, D)
        cos: Cosine tensor of shape (1, S, D) or (B, S, D).
             When ``partial_rotary_factor < 1.0``, D equals ``int(head_dim * partial_rotary_factor)``
             (i.e. ``rope_dim``), not ``head_dim``.
        sin: Sine tensor with the same shape as ``cos``
        position_ids: Optional - Position IDs tensor, default None
        unsqueeze_dim: Optional - Dimension to unsqueeze, default 1
        use_tma: Whether to use TMA optimized path when available
        partial_rotary_factor: Fraction of head dimensions to rotate (default 1.0 = full RoPE).
            When < 1.0, only the first ``int(head_dim * partial_rotary_factor)`` dimensions
            are rotated; the rest pass through unchanged.

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: Query and key tensor pair with RoPE applied
    """
    raise NotImplementedError(f"apply_rope_base is not implemented for {get_current_backend()}")


@dispatch(
    "get_swiglu_module",
)
def get_swiglu_module():
    """
    Returns the SwiGLU MLP module class.

    The returned module computes: down_proj(SiLU(gate_proj(x)) * up_proj(x)).

    Returns:
        nn.Module subclass implementing the SwiGLU MLP
    """
    raise NotImplementedError(f"get_swiglu_module is not implemented for {get_current_backend()}")


@dispatch(
    "get_swiglu",
)
def get_swiglu():
    """
    Returns a functional SwiGLU implementation for elementwise SiLU*mul fusion.

    The function expects two tensors `a` and `b` of the same shape and computes
    SiLU(a) * b.

    Expected input shapes:
        a: (batch_size, seq_len, intermediate_size)
        b: (batch_size, seq_len, intermediate_size)
    """
    raise NotImplementedError(f"get_swiglu is not implemented for {get_current_backend()}")


def get_fused_swiglu_module():
    """
    Returns the fused SwiGLU module class.

    This module uses a partial fused kernel for the entire SwiGLU operation:
    output = activation(input @ W1_act^T) ⊙ (input @ W1_noact^T) @ W2^T

    This eliminates ALL PyTorch linear operations and intermediate tensor materializations,
    providing better performance than get_swiglu_module().

    Note: This doesn't need backend dispatch - the PartiallyFusedSwiGLUMLP class automatically
    dispatches to the correct backend kernel internally.

    Returns:
        PartiallyFusedSwiGLUMLP class
    """
    from tilegym.ops.fused_mlp import PartiallyFusedSwiGLUMLP

    return PartiallyFusedSwiGLUMLP


@dispatch(
    "rms_norm",
    fallback_backend="triton",
)
def rms_norm(
    input: torch.Tensor,
    normalized_shape: Any,
    weight: torch.Tensor,
    eps: float,
    bias: Optional[torch.Tensor] = None,
    mode: Optional[str] = None,
    **kwargs: Any,
):
    """
    Returns the Root-Mean-Squared Norm of input along dimension N.

    Args:
        input: Tensor of shape (M, N)
        normalized_shape: Unused
        weight: Tensor of shape (N,)
        eps: small scaler to be added to variance calculation prior to division.
        bias: Bias tensor of shape (N,), default is None
        mode: Kernel selection mode (None, "static_persistent", "multi_wave_reload", "multi_wave_cached")
        **kwargs: Additional arguments for backend-specific configurations
    """
    raise NotImplementedError(f"rms_norm is not implemented for {get_current_backend()}")


@dispatch(
    "get_rms_norm_module",
)
def get_rms_norm_module(model: str = "llama"):
    """
    Returns the RMSNorm module class.
    """
    raise NotImplementedError(f"get_rms_norm_module is not implemented for {get_current_backend()}")


@dispatch(
    "silu_and_mul",
)
def silu_and_mul(
    input: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    **kwargs: Any,
):
    """
    Fused SiLU and multiply operation.

    Implements: SiLU(input[..., :H]) * input[..., H:].

    Args:
        input: Tensor with last-dimension size 2*H
        out: Optional preallocated output tensor, if specified kernel will update in-place
        **kwargs: Additional arguments for backend-specific configurations

    Returns:
        torch.Tensor with shape input[..., :H]
    """
    raise NotImplementedError(f"silu_and_mul is not implemented for {get_current_backend()}")


@dispatch(
    "dropout",
    fallback_backend="triton",
)
def dropout(
    x: torch.Tensor,
    seed: int,
    p: float = 0.5,
    training: bool = True,
    inplace: bool = False,
    **kwargs: Any,
):
    """
    Dropout operation with stateless random generation from a given seed.

    Args:
        x: Input tensor
        seed: Integer seed used to generate dropout mask in the kernel
        p: Drop probability, default is 0.5
        training: Apply dropout if True, otherwise return input
        inplace: If True, perform the operation in-place
        **kwargs: Additional arguments for backend-specific configurations

    Returns:
        Tensor of the same shape as `x` with dropout applied
    """
    raise NotImplementedError(f"dropout is not implemented for {get_current_backend()}")


@dispatch(
    "softmax",
)
def softmax(
    x: torch.Tensor,
    use_tma: bool = False,
    use_online: Optional[bool] = None,
    **kwargs: Any,
):
    """
    Performs Softmax on a 2D tensor (M, N) along the N axis.

    Args:
        x: Input tensor of shape (M, N). Softmax is computed over the last dimension (N)
        use_tma: Whether to use TMA (Tensor Memory Accelerator) implementation
        use_online: Backend hint for using online softmax accumulation (if supported)
        **kwargs: Additional arguments for backend-specific configurations

    Returns:
        torch.Tensor of shape (M, N) containing softmax probabilities
    """
    raise NotImplementedError(f"softmax is not implemented for {get_current_backend()}")


@dispatch(
    "layer_norm_legacy",
    fallback_backend="triton",
)
def layer_norm_legacy(
    x: torch.Tensor,
    normalized_shape: Any,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    weight_shift: float = 0.0,
    **kwargs: Any,
):
    """
    Legacy LayerNorm of input along dimension N.

    Args:
        x: Input tensor shape (M, N)
        normalized_shape: Unused
        weight: Tensor of shape (N,)
        bias: Tensor of shape (N,)
        eps: Numerical stability epsilon
        weight_shift: Float value to be added to the weight
        **kwargs: Additional arguments for backend-specific configurations

    Returns:
        Normalized tensor with same shape as `x`
    """
    raise NotImplementedError(f"layer_norm_legacy is not implemented for {get_current_backend()}")


@dispatch(
    "persistent_layer_norm",
    fallback_backend="triton",
)
def persistent_layer_norm(
    input: torch.Tensor,
    normalized_shape: Any,
    weight: Optional[torch.Tensor],
    bias: Optional[torch.Tensor],
    eps: float,
    mean: Optional[torch.Tensor] = None,
    rstd: Optional[torch.Tensor] = None,
    **kwargs: Any,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """
    Persistent LayerNorm with TMA support.

    This is an optimized implementation using TMA descriptors and autotune.

    Args:
        input: Input tensor of shape (N, D)
        normalized_shape: Unused (for API compatibility)
        weight: Weight tensor of shape (D,)
        bias: Bias tensor of shape (D,)
        eps: Epsilon for numerical stability
        mean: Optional pre-computed mean tensor
        rstd: Optional pre-computed reciprocal std tensor
        **kwargs: Additional arguments for backend-specific configurations

    Returns:
        Tuple of (output, mean, rstd, BLOCK_D, num_warps)
    """
    raise NotImplementedError(f"persistent_layer_norm is not implemented for {get_current_backend()}")


@dispatch(
    "cat",
)
def cat(tensors: Union[Tuple[torch.Tensor, ...], List[torch.Tensor]], dim: int = 0, **kwargs: Any):
    """
    Concatenate tensors along a given dimension.

    Args:
        tensors: Sequence of tensors to concatenate
        dim: Dimension along which to concatenate
        **kwargs: Additional arguments for backend-specific configurations

    Returns:
        Concatenated tensor
    """
    raise NotImplementedError(f"cat is not implemented for {get_current_backend()}")


@dispatch("fmha_variant", fallback_backend="triton")
def fmha_variant(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scaling: Optional[float] = None,
    is_causal: bool = True,
    q_lens: Optional[torch.Tensor] = None,
    kv_lens: Optional[torch.Tensor] = None,
    bias_type: Optional[str] = None,
    bias: Optional[torch.Tensor] = None,
    dropout: float = 0.0,
    seed: int = torch.random.initial_seed(),
    window_size: int = 0,
    random_mask: Optional[torch.Tensor] = None,
    layout: str = "bnsd",
    **kwargs: Any,
):
    """
    Fused Multi-Head Attention variant implementation.

    Args:
        q: Query tensor of shape (B, N, S_qo, D) if layout is 'bnsd'
        k: Key tensor of shape (B, N, S_kv, D) if layout is 'bnsd'
        v: Value tensor of shape (B, N, S_kv, D) if layout is 'bnsd'
        scaling: Scale factor for attention scores
        is_causal: Whether to apply causal masking
        q_lens: Query sequence lengths
        kv_lens: Key-value sequence lengths
        bias_type: Type of attention bias, now support vector, matrix, alibi
        bias: Attention bias tensor
        dropout: Dropout probability, random matrix is generated by seed in triton kernel
        seed: Random seed for dropout
        window_size: Sliding window size
        random_mask: Random attention mask of shape (B, N, S_qo, S_kv) in any layout
        layout: Tensor layout format, now support 'bnsd', 'nsbd'
        **kwargs: Additional arguments, including kernel_configs if needed

    Returns:
        Output tensor after attention computation
    """
    raise NotImplementedError(f"fmha_variant is not implemented for {get_current_backend()}")


@dispatch(
    "fmha_varlen",
)
def fmha_varlen(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scaling: Optional[float] = None,
    is_causal: bool = True,
    q_lens: Optional[torch.Tensor] = None,
    kv_lens: Optional[torch.Tensor] = None,
    **kwargs: Any,
):
    """
    Fused Multi-Head Attention varlen implementation.

    Args:
        q: Query tensor of shape (B, N, S_qo, D)
        k: Key tensor of shape (B, N, S_kv, D)
        v: Value tensor of shape (B, N, S_kv, D)
        scaling: Scale factor for attention scores
        is_causal: Whether to apply causal masking
        q_lens: Query sequence lengths
        kv_lens: Key-value sequence lengths
        **kwargs: Additional arguments, including kernel_configs if needed

    Returns:
        Output tensor after attention computation
    """
    raise NotImplementedError(f"fmha_varlen is not implemented for {get_current_backend()}")


@dispatch(
    "layer_norm",
)
def layer_norm(
    x: torch.Tensor,
    start_dim: int,
    end_dim: int,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float,
    weight_shift: float = 0.0,
    **kwargs: Any,
):
    """
    Layer Normalization. Normalization is performed starting from `start_dim`
    and ending with `end_dim` (non inclusive).

    Args:
        x: Tensor of shape (*, C1, ..., Ck, *)
            where C1 is at start_dim and Ck is at end_dim-1
        start_dim: Starting dimension of the normalized axes
        end_dim: Ending dimension of the normalized axes (non inclusive).
        weight: Tensor of shape (C1, ..., Ck)
        bias: Tensor of shape (C1, ..., Ck)
        eps: Numerical stability epsilon
        weight_shift: Float value to be added to the weight
        **kwargs: Additional arguments for backend-specific configurations

    Returns:
        Normalized tensor with same shape as `x`
    """
    raise NotImplementedError(f"layer_norm is not implemented for {get_current_backend()}")


@dispatch(
    "fmha",
)
def fmha(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    scaling: Optional[float] = None,
    is_causal: bool = True,
    **kwargs: Any,
):
    """
    Fused Multi-Head Attention (prefill) operation.

    This is the main FMHA kernel for prefill phase, corresponding to:
    - cutile: tile_fmha in tilegym.ops.cutile.attention

    Args:
        q: Query tensor of shape (B, H, S, D)
        k: Key tensor of shape (B, H, S, D)
        v: Value tensor of shape (B, H, S, D)
        scaling: Scale factor for attention scores (default: 1/sqrt(D))
        is_causal: Whether to apply causal masking
        **kwargs: Additional arguments, including:
            - has_backward (bool): The softmax log-sum-exp backward needs is always
              saved when autograd may need it; True additionally forces it outside
              autograd (default: False)
            - kernel_configs (dict): Backend-specific kernel configurations

    Returns:
        Output tensor of shape (B, H, S, D)
    """
    raise NotImplementedError(f"fmha is not implemented for {get_current_backend()}")


@dispatch(
    "fmha_decode",
)
def fmha_decode(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    sm_scale: Optional[float],
    kv_len_per_split: Optional[int] = None,
    **kwargs: Any,
):
    """
    Grouped Query Attention decoding for a single-token query.

    Args:
        q: Query tensor of shape (B, H_q, 1, D)
        k: Key tensor of shape (B, H_kv, S_kv, D)
        v: Value tensor of shape (B, H_kv, S_kv, D)
        sm_scale: Scale factor for attention computation
        kv_len_per_split: Optional KV length per split for parallelization
        **kwargs: Additional arguments for backend-specific configurations

    Returns:
        Output tensor of shape (B, H_q, 1, D)
    """
    raise NotImplementedError(f"fmha_decode is not implemented for {get_current_backend()}")


@dispatch(
    "mla",
)
def mla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qpe: torch.Tensor,
    kpe: torch.Tensor,
    is_causal: bool,
    scaling: Optional[float] = None,
    **kwargs: Any,
):
    """
    Multi-Latent Attention (MLA) prefill operation.

    This is the main MLA kernel for prefill phase, corresponding to:
    - cutile: tile_mla in tilegym.ops.cutile.mla

    Args:
        q: Query tensor of shape (B, H, S, D)
        k: Key tensor of shape (B, H, S, D)
        v: Value tensor of shape (B, H, S, D)
        qpe: Query positional embedding of shape (B, H, S, D_PE)
        kpe: Key positional embedding of shape (B, 1, S, D_PE)
        is_causal: Whether to apply causal masking
        scaling: Scale factor for attention scores (default: 1/sqrt(D + D_PE))
        **kwargs: Additional arguments, including kernel_configs if needed

    Returns:
        Output tensor of shape (B, H, S, D)
    """
    raise NotImplementedError(f"mla is not implemented for {get_current_backend()}")


@dispatch(
    "mla_decoding",
)
def mla_decoding(
    q: torch.Tensor,
    qpe: torch.Tensor,
    kv: torch.Tensor,
    kpe: torch.Tensor,
    sm_scale: Optional[float] = None,
    transpose: bool = True,
    **kwargs: Any,
):
    """
    MLA decoding kernel for a single-step query attending to KV cache.

    Args:
        q: Query tensor of shape (B, H, D) for single-token decoding
        qpe: Query positional embedding tensor of shape (B, H, D_PE)
        kv: Key/Value cache tensor shaped as required by the backend kernel
        kpe: Key positional embedding tensor compatible with KV layout
        sm_scale: Optional softmax scaling factor
        transpose: Whether to transpose internal layouts to match kernels
        **kwargs: Additional arguments for backend-specific configurations

    Returns:
        Tuple[torch.Tensor, torch.Tensor]:
            o: (B, H, D)
            l: (B, H)
    """
    raise NotImplementedError(f"mla_decoding is not implemented for {get_current_backend()}")


@dispatch(
    "mla_decoding_split_kv",
)
def mla_decoding_split_kv(
    q: torch.Tensor,
    qpe: torch.Tensor,
    kv: torch.Tensor,
    kpe: torch.Tensor,
    sm_scale: Optional[float] = None,
    kv_len_per_split: Optional[int] = None,
    **kwargs: Any,
):
    """
    MLA decoding with split-KV parallel reduction.

    Args:
        q: Query tensor of shape (B, H, D)
        qpe: Query positional embedding tensor of shape (B, H, D_PE)
        kv: Key/Value cache tensor of shape (B, S_kv, D)
        kpe: Key positional embedding tensor of shape (B, S_kv, D_PE)
        sm_scale: Optional softmax scaling factor
        kv_len_per_split: Optional per-split KV length to control parallelism
        **kwargs: Additional arguments for backend-specific configurations

    Returns:
        Output tensor of shape (B, H, D)
    """
    raise NotImplementedError(f"mla_decoding_split_kv is not implemented for {get_current_backend()}")


@dispatch(
    "sparse_mla",
)
def sparse_mla(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    qpe: torch.Tensor,
    kpe: torch.Tensor,
    is_causal: bool = True,
    scaling: Optional[float] = None,
    **kwargs: Any,
):
    """
    Sparse Multi-Latent Attention (MLA) forward (prefill).

    Same semantics as dense ``mla``, except each query position attends
    only to the top-k KV entries specified by ``indices``, rather than
    all S_kv positions.

    Args:
        q: Query tensor of shape (B, H, S, D)
        k: Key tensor of shape (B, H_kv, S_kv, D)
        v: Value tensor of shape (B, H_kv, S_kv, D)
        indices: Top-k index tensor of shape (B, S, H_kv, topk), dtype int32.
            Each entry indexes into the S_kv dimension of k/v/kpe.
            All ``topk`` entries per row must be valid indices in ``[0, S_kv)``.
            There is no sentinel value. When ``is_causal=True``, entries
            where ``indices[b, s, g, j] > s`` are masked to ``-inf`` before
            softmax, so they do not contribute to the output.
            For early tokens where fewer than ``topk`` causal positions exist,
            remaining slots should be filled with valid future indices in
            ``[s + 1, S_kv)`` — these are masked out by causal masking.
            Indices within a row are expected to be distinct; duplicate
            indices are unsupported because they change the attention
            distribution.
            Constraints: ``topk <= S_kv`` and ``topk % TILE_N == 0`` (default 64).
        qpe: Query positional embedding of shape (B, H, S, D_PE)
        kpe: Key positional embedding of shape (B, 1, S_kv, D_PE)
        is_causal: Whether to apply causal masking. An index entry is masked
            if ``indices[b, s, g, j] > s``. Default True.
        scaling: Scale factor for attention scores.
            Default: 1/sqrt(D + D_PE).
        **kwargs: Additional arguments including kernel_configs.

    Returns:
        Output tensor of shape (B, H, S, D)
    """
    raise NotImplementedError(f"sparse_mla is not implemented for {get_current_backend()}")


@dispatch(
    "splitk_reduce",
)
def splitk_reduce(
    attn_splitk_out: torch.Tensor,
    lse_splitk_out: torch.Tensor,
    attn_out: torch.Tensor,
    S_kv: int,
    **kwargs: Any,
):
    """
    Reduce the intermediate attention results and lse results into the final output for attention decode.

    Args:
        attn_splitk_out: Intermediate attention results [B, H, NUM_KV_SPLITS, D]
        lse_splitk_out: Intermediate log-sum-exp stats [B, H, NUM_KV_SPLITS]
        attn_out: Output tensor [B, H, D]
        S_kv: KV sequence length for boundary handling
        **kwargs: Additional arguments for backend-specific configurations

    Returns:
        The finalized `attn_out` tensor [B, H, D]
    """
    raise NotImplementedError(f"splitk_reduce is not implemented for {get_current_backend()}")


@dispatch(
    "mhc_gemm_rms_scale",
)
def mhc_gemm_rms_scale(
    x: torch.Tensor,
    w: torch.Tensor,
    n: int,
    alpha_pre: float,
    alpha_post: float,
    alpha_res: float,
    bias: torch.Tensor,
    **kwargs: Any,
):
    """
    GEMM + RMS reduce + scale/bias/sigmoid for mHC.

    Args:
        x: Input matrix X (M, K)
        w: Weight matrix W (K, N)
        n: Expansion factor
        alpha_pre: Scalar for pre mixing
        alpha_post: Scalar for post mixing
        alpha_res: Scalar for residual mixing
        bias: Bias vector of shape (N,)
        **kwargs: Additional arguments for backend-specific configurations

    Returns:
        Tuple[torch.Tensor, torch.Tensor]: (Y, R)
    """
    raise NotImplementedError(f"mhc_gemm_rms_scale is not implemented for {get_current_backend()}")


@dispatch(
    "mhc_apply_residual",
)
def mhc_apply_residual(
    x: torch.Tensor,
    f_out: torch.Tensor,
    y: torch.Tensor,
    n: int,
    **kwargs: Any,
):
    """
    Apply H_res and H_post to residual stream.

    Args:
        x: Input tensor X with shape (B, nC)
        f_out: Output tensor from block with shape (B, C)
        y: Coefficients tensor with shape (B, n^2 + 2n)
        n: Expansion factor
        **kwargs: Additional arguments for backend-specific configurations

    Returns:
        torch.Tensor: Output tensor with shape (B, nC)
    """
    raise NotImplementedError(f"mhc_apply_residual is not implemented for {get_current_backend()}")


@dispatch(
    "mhc_sinkhorn",
)
def mhc_sinkhorn(
    y: torch.Tensor,
    n: int,
    **kwargs: Any,
):
    """
    Sinkhorn-Knopp normalization for residual block (in-place on Y).

    Args:
        y: Input/output matrix Y (M, N), modified in-place
        n: Expansion factor
        **kwargs: Additional arguments for backend-specific configurations

    Returns:
        torch.Tensor: Output matrix (M, N)
    """
    raise NotImplementedError(f"mhc_sinkhorn is not implemented for {get_current_backend()}")


@dispatch(
    "fused_linear_cross_entropy",
)
def fused_linear_cross_entropy(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    target: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    ignore_index: int = -100,
    chunk_size: int = 4096,
    reduction: str = "mean",
    **kwargs: Any,
):
    """Forward-only chunked fused linear + cross entropy.

    Lower peak memory than dense PyTorch CE on large BT because
    full logits [BT, V] are never materialized.

    Args:
        hidden_states: Input tensor (B, S, H) or (BT, H)
        weight: Vocab projection weight (V, H)
        target: Target class indices (B, S) or (BT,)
        bias: Optional bias tensor
        ignore_index: Target value to ignore in loss (default: -100)
        chunk_size: BT chunk size for memory-efficient computation
        reduction: 'mean' or 'sum'
        **kwargs: Additional backend-specific arguments

    Returns:
        Scalar loss tensor
    """
    raise NotImplementedError(f"fused_linear_cross_entropy is not implemented for {get_current_backend()}")


@dispatch(
    "gemma_attention",
)
def gemma_attention(
    q,
    k,
    v,
    scaling=None,
    window_size=0,
    soft_cap=None,
    is_causal=True,
    **kwargs,
):
    raise NotImplementedError(f"gemma_attention is not implemented for {get_current_backend()}")


@dispatch(
    "gemma_attention_decode",
)
def gemma_attention_decode(
    q,
    k,
    v,
    scaling=None,
    window_size=0,
    soft_cap=None,
    **kwargs,
):
    """
    Gemma-specific attention decode kernel optimized for seq_len_q=1.

    Uses Split-K parallelization for efficient processing of long KV sequences.

    Args:
        q: Query tensor [B, H, 1, D]
        k: Key tensor [B, H_kv, S, D]
        v: Value tensor [B, H_kv, S, D]
        scaling: Attention scaling (default: 1/sqrt(d))
        window_size: Sliding window size (0 for global attention)
        soft_cap: Soft cap value (None for no soft cap)

    Returns:
        Output tensor [B, H, 1, D]
    """
    raise NotImplementedError(f"gemma_attention_decode is not implemented for {get_current_backend()}")


@dispatch(
    "moe_actgrad_bwd",
)
def moe_actgrad_bwd(
    dout: torch.Tensor,
    h: torch.Tensor,
    w2: torch.Tensor,
    dh: torch.Tensor,
    ds: torch.Tensor,
    b2: Optional[torch.Tensor],
    db2: Optional[torch.Tensor],
    a_prime: torch.Tensor,
    topk_scores: torch.Tensor,
    expert_frequency_offset: torch.Tensor,
    x_gather_idx: torch.Tensor,
    s_scatter_idx: torch.Tensor,
    activation_type: str,
    max_tokens_per_expert: Optional[int] = None,
) -> None:
    """
    MoE Down-Projection Activation-Gradient Backward.

    Tensor layout conventions:
      * ``w2`` is ``[E, I, H]`` (expert-major).
      * GLU ``h``/``dh`` use split layout ``[gate | up]`` (gate cols ``[0, I)``,
        up cols ``[I, 2I)``), not interleaved.

    Computes:
      1. Grouped GEMM:               dy1   = dout[x_gather_idx] @ w2^T
      2. Activation backward:        dh    = act_backward(h, dy1) * s
      3. Weighted activation output: a_prime = act_forward(h) * s
      4. Routing-score gradient:     ds    = sum(dy1 * act_forward(h), dim=N)

    Supported activations: SwiGLU, GeGLU, ReGLU, SiLU, ReLU, GELU, ReLU^2.

    Args:
        dout:                    [T,  H]   upstream gradient, original token order.
        h:                       [TK, N]   pre-activation values, grouped token order.
                                           GLU split format: gate [0..I-1], up [I..2I-1].
        w2:                      [E, I, H] down-projection weights.
        dh:                      [TK, N]   OUT: gradient w.r.t. h. Caller pre-allocates,
                                           the kernel writes into it.
        ds:                      [TK]      OUT: routing-score gradient (FP32). MUST be
                                           pre-zeroed; the kernel accumulates atomically.
        b2:                      Unused — accepted for reference-signature compatibility.
        db2:                     Unused — accepted for reference-signature compatibility.
        a_prime:                 [TK, I]   OUT: score-weighted activation output. Caller
                                           pre-allocates.
        topk_scores:             [T*K]     flat routing scores indexed via s_scatter_idx.
        expert_frequency_offset: [E+1]     exclusive prefix-sum of per-expert token counts.
        x_gather_idx:            [TK]      grouped position -> original token index in dout.
        s_scatter_idx:           [TK]      grouped position -> index into topk_scores.
        activation_type:         str       One of "swiglu", "geglu", "reglu", "silu",
                                           "relu", "gelu", "relu_sq".
        max_tokens_per_expert:   Optional[int]  Maximum tokens assigned to any single
                                           expert, used to size the kernel grid
                                           M-dimension. If None, computed internally via
                                           .item() which forces a GPU→CPU sync. Pass
                                           when known to avoid the sync (~5-15% perf
                                           hit on small shapes). Must be >= the true
                                           max; overestimates safely early-exit
                                           out-of-range blocks.
    """
    raise NotImplementedError(f"moe_actgrad_bwd is not implemented for {get_current_backend()}")


# ============================================================================
# Linear Algebra Operations
# ============================================================================


@dispatch(
    "matmul",
)
def matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    trans_a: Optional[bool] = None,
    trans_b: Optional[bool] = None,
    static_persistent: Optional[bool] = True,
    use_tma: Optional[bool] = None,
    **kwargs: Any,
):
    """
    Matrix multiplication operation that automatically selects implementation based on current backend

    Args:
        a: Input matrix A
        b: Input matrix B
        trans_a: Whether to transpose matrix A (None uses backend default)
        trans_b: Whether to transpose matrix B (None uses backend default)
        static_persistent: Whether to use static persistent mode (default: True)
        use_tma: Whether to force TMA. None lets supported backends autotune TMA vs non-TMA.
        **kwargs: Additional arguments, including kernel_configs if needed
    Returns:
        torch.Tensor: Matrix multiplication result
    """
    raise NotImplementedError(f"Matmul is not implemented for this backend: {get_current_backend()}")


@dispatch(
    "w8a8_block_fp8_matmul",
)
def w8a8_block_fp8_matmul(
    A: torch.Tensor,
    B: torch.Tensor,
    As: torch.Tensor,
    Bs: torch.Tensor,
    block_size: Optional[List[int]] = None,
    output_dtype: Optional[torch.dtype] = None,
    use_tma: Optional[bool] = True,
    **kwargs: Any,
):
    """
    FP8 block-wise matrix multiplication with quantization scales

    Performs matrix multiplication with block-wise quantization using FP8 precision.
    Takes two input tensors A and B with their corresponding quantization scales As and Bs.

    Args:
        A: Input tensor A (FP8 format, e.g., activation)
        B: Input tensor B (FP8 format, e.g., weight)
        As: Per-token-group quantization scale for A
        Bs: Per-block quantization scale for B
        block_size: Block size for per-block quantization [block_n, block_k] (None uses backend default)
        output_dtype: Output data type (None uses backend default)
        use_tma: Whether to use TMA (default: True)
        **kwargs: Additional arguments, including kernel_configs if needed with keys:
            - BLOCK_SIZE_M: Tile size for M dimension
            - BLOCK_SIZE_N: Tile size for N dimension
            - BLOCK_SIZE_K: Tile size for K dimension
            - GROUP_SIZE_M: Group size for M dimension
            - num_ctas: Number of CTAs per cluster
            - occupancy: Target occupancy
            - swap_ab: Whether to swap the A and B operands
            - use_tma: Whether to use TMA descriptors

    Returns:
        torch.Tensor: Matrix multiplication result in specified output dtype
    """
    raise NotImplementedError(f"w8a8_block_fp8_matmul is not implemented for this backend: {get_current_backend()}")


@dispatch(
    "group_gemm",
)
def group_gemm(
    group_A: List[torch.Tensor],
    group_B: List[torch.Tensor],
    static_persistent: Optional[bool] = True,
    use_tma: Optional[bool] = True,
    **kwargs: Any,
):
    """
    Group GEMM operation that automatically selects implementation based on current backend

    Performs multiple matrix multiplications in batch mode, potentially with better performance
    than running individual multiplications.

    Args:
        group_A: List of input matrices A
        group_B: List of input matrices B
        static_persistent: Whether to use static persistent mode (default: True)
        use_tma: Whether to use TMA (default: True)
        **kwargs: Additional arguments, including kernel_configs if needed with keys:
            - BLOCK_M: Tile size for M dimension
            - BLOCK_N: Tile size for N dimension
            - BLOCK_K: Tile size for K dimension
            - num_ctas: Number of CTAs per SM
    Returns:
        List[torch.Tensor]: Results of matrix multiplications
    """
    raise NotImplementedError(f"Group GEMM is not implemented for this backend: {get_current_backend()}")


@dispatch(
    "attention_sink",
)
def attention_sink(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sinks: torch.Tensor,
    sm_scale: float = 0.125,
    sliding_window: int | None = None,
    start_q: torch.LongTensor = 0,
    **kwargs: Any,
):
    """
    Attention with sink tokens operation for efficient KV-cache inference.

    This implements FlashAttention v2 with attention sink support, which maintains
    a set of "sink" tokens that accumulate attention mass to stabilize long-context
    generation. Supports optional sliding window (banded) attention.

    Args:
        query: Query tensor of shape (B, S_q, H_kv, G, D) where:
            - B: batch size
            - S_q: number of query tokens
            - H_kv: number of key-value heads
            - G: number of query groups per KV head (for GQA)
            - D: head dimension
        key: Key tensor of shape (B, S_kv, H_kv, D)
        value: Value tensor of shape (B, S_kv, H_kv, D)
        sinks: Attention sink logits of shape (H_kv * G,), representing the
            pre-softmax attention scores for sink tokens per head
        sm_scale: Softmax scale factor, typically 1/sqrt(D) (default: 0.125)
        sliding_window: If specified, applies banded attention where each query
            only attends to keys within this window size (default: None for full attention)
        start_q: Starting position offset for queries in the KV sequence,
            used for KV-cache scenarios where queries correspond to later positions
        **kwargs: Additional backend-specific arguments

    Returns:
        Output tensor of shape (B, S_q, H_kv * G * D)
    """
    raise NotImplementedError(f"Attention sink is not implemented for this backend: {get_current_backend()}")


@dispatch(
    "attention_sink_decode",
)
def attention_sink_decode(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sinks: torch.Tensor,
    sm_scale: float = 0.125,
    sliding_window: int | None = None,
    start_q: torch.LongTensor = 0,
    kv_len_per_split: int | None = None,
    **kwargs: Any,
):
    """
    Attention with sink tokens using split-KV algorithm for decode phase.

    This implementation splits the KV cache into multiple chunks and processes
    them in parallel, then reduces the partial results. This is more efficient
    for long KV caches during decode where we have a single query token.

    The sink token contribution is incorporated into the first split's LSE,
    making it compatible with the standard splitk_reduce.

    The number of splits is dynamically determined based on GPU SM count to
    maximize parallelism and SM utilization.

    Args:
        query: Query tensor of shape (B, 1, H_kv, G, D) where:
            - B: batch size
            - 1: single query token (decode)
            - H_kv: number of key-value heads
            - G: number of query groups per KV head (for GQA)
            - D: head dimension
        key: Key tensor of shape (B, S_kv, H_kv, D)
        value: Value tensor of shape (B, S_kv, H_kv, D)
        sinks: Attention sink logits of shape (H_kv * G,), representing the
            pre-softmax attention scores for sink tokens per head
        sm_scale: Softmax scale factor, typically 1/sqrt(D) (default: 0.125)
        sliding_window: If specified, applies banded attention where each query
            only attends to keys within this window size (default: None for full attention)
        start_q: Starting position offset for queries in the KV sequence,
            used for KV-cache scenarios where queries correspond to later positions
        kv_len_per_split: Optional, KV length per split (power of 2, >= BLOCK_N).
            If None, automatically determined based on GPU SM count.
        **kwargs: Additional backend-specific arguments

    Returns:
        Output tensor of shape (B, 1, H_kv * G * D)
    """
    raise NotImplementedError(f"Attention sink decode is not implemented for this backend: {get_current_backend()}")


@dispatch(
    "bmm",
)
def bmm(
    a: torch.Tensor,
    b: torch.Tensor,
    transpose_a: Optional[bool] = None,
    transpose_b: Optional[bool] = None,
    static_persistent: Optional[bool] = True,
    **kwargs: Any,
):
    """
    Batch matrix multiplication operation that automatically selects implementation based on current backend

    Args:
        a: Input matrix A
        b: Input matrix B
        transpose_a: Whether to transpose matrix A (None uses backend default)
        transpose_b: Whether to transpose matrix B (None uses backend default)
        static_persistent: Whether to use static persistent mode (default: True)
        **kwargs: Additional arguments, including kernel_configs if needed
    Returns:
        torch.Tensor: Matrix multiplication result
    """
    raise NotImplementedError(f"BMM is not implemented for this backend: {get_current_backend()}")


@dispatch(
    "transpose",
)
def transpose(
    inp: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    static_persistent: Optional[bool] = None,
    **kwargs: Any,
):
    """
    Transpose operation that automatically selects implementation based on current backend

    Args:
        inp: Input tensor
        out: Optional output tensor
        static_persistent: Whether to use static persistent mode
        **kwargs: Additional arguments for backend-specific configurations
    """
    raise NotImplementedError(f"Transpose is not implemented for this backend: {get_current_backend()}")


@dispatch(
    "linear_gluact_linear",
)
def linear_gluact_linear(
    input: torch.Tensor,
    weight_act: torch.Tensor,
    weight_noact: torch.Tensor,
    weight2: torch.Tensor,
    act_type: str = "silu",
    **kwargs: Any,
):
    """
    Fused Linear + GLU Activation + Linear operation that automatically selects implementation based on current backend.

    Computation Flow (GLU - Gated Linear Unit):
        1. input -> Linear1_act   : act_in = input @ weight_act^T
        2. act_in -> activation   : act_out = activation(act_in)
        3. input -> Linear1_noact : noact_out = input @ weight_noact^T
        4. element-wise multiply  : mul_out = act_out * noact_out  [gating mechanism]
        5. mul_out -> Linear2     : output = mul_out @ weight2^T

    Mathematical Expression:
        output = activation(input @ W1_act^T) ⊙ (input @ W1_noact^T) @ W2^T

    Args:
        input: Input tensor (*, in_features)
        weight_act: Weight for activation branch (out_features, in_features)
        weight_noact: Weight for non-activation branch (out_features, in_features)
        weight2: Weight for final linear (final_features, out_features)
        act_type: Activation type. Supported: 'silu', 'relu', 'gelu', 'gelu-tanh'. Default: 'silu'
        **kwargs: Additional arguments, including kernel_configs if needed

    Returns:
        torch.Tensor: Output tensor (*, final_features)
    """
    raise NotImplementedError(f"linear_gluact_linear is not implemented for this backend: {get_current_backend()}")


# ============================================================================
# Non-DL Operations
# ============================================================================


@dispatch(
    "fft",
)
def fft(
    x: torch.Tensor,
    decomp: Tuple[int, int, int],
    W0: torch.Tensor,
    W1: torch.Tensor,
    W2: torch.Tensor,
    T0: torch.Tensor,
    T1: torch.Tensor,
    atom: str,
    BS: int,
    occupancy: int,
    **kwargs: Any,
):
    """
    Fast Fourier Transform operation

    Args:
        x: Input tensor
        decomp: Decomposition tuple
        W0: Weight tensor 0
        W1: Weight tensor 1
        W2: Weight tensor 2
        T0: Transform tensor 0
        T1: Transform tensor 1
        atom: Load-path hint; the cuTile backend ignores it
        BS: Number of batch rows each block processes
        occupancy: Occupancy value
        **kwargs: Additional arguments for backend-specific configurations
    """
    raise NotImplementedError(f"FFT is not implemented for this backend: {get_current_backend()}")


@dispatch(
    "recurrent_gated_delta_rule",
)
def recurrent_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs: Any,
):
    """
    Recurrent gated delta rule attention (per-timestep sequential).

    Args:
        query, key: (B, T, H, K)
        value: (B, T, H, V)
        g: (B, T, H) -- log-space decay
        beta: (B, T, H) -- update gate
        initial_state: (B, H, K, V) or None
        output_final_state: bool
        use_qk_l2norm_in_kernel: bool

    Returns:
        Tuple[torch.Tensor, Optional[torch.Tensor]]: output (B, T, H, V), final_state
    """
    raise NotImplementedError(f"recurrent_gated_delta_rule is not implemented for {get_current_backend()}")


@dispatch(
    "chunk_gated_delta_rule",
)
def chunk_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
    initial_state: Optional[torch.Tensor] = None,
    output_final_state: bool = False,
    use_qk_l2norm_in_kernel: bool = False,
    **kwargs: Any,
):
    """
    Chunked gated delta rule attention (intra-chunk prepare + inter-chunk recurrence).

    Args:
        query, key: (B, T, H, K)
        value: (B, T, H, V)
        g: (B, T, H) -- log-space decay
        beta: (B, T, H) -- update gate
        chunk_size: chunk size for blocking (default 64)
        initial_state: (B, H, K, V) or None
        output_final_state: bool
        use_qk_l2norm_in_kernel: bool

    Returns:
        Tuple[torch.Tensor, Optional[torch.Tensor]]: output (B, T, H, V), final_state
    """
    raise NotImplementedError(f"chunk_gated_delta_rule is not implemented for {get_current_backend()}")


@dispatch(
    "swa_attention",
)
def swa_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    window_size: int,
    scaling: Optional[float] = None,
    is_causal: bool = True,
    **kwargs: Any,
):
    """
    Sliding window attention (SWA) forward pass.

    Computes causal attention where each query attends to at most ``window_size``
    preceding keys. Uses online softmax with exp2 + flush-to-zero for efficient
    SFU utilization on NVIDIA GPUs.

    Supports grouped-query attention (GQA): when ``k``/``v`` have fewer heads than
    ``q``, KV heads are expanded automatically via ``repeat_interleave``.

    Args:
        q: Query tensor of shape (B, H, S_Q, D), fp16
        k: Key tensor of shape (B, H_K, S_K, D), fp16
        v: Value tensor of shape (B, H_K, S_K, D), fp16
        window_size: Number of preceding keys each query can attend to.
            When window_size >= S_K, equivalent to full causal attention.
        scaling: QK scaling factor, defaults to 1/sqrt(D)
        is_causal: Whether to apply causal masking (default: True)
        **kwargs: Additional backend-specific arguments

    Returns:
        Output tensor of shape (B, H, S_Q, D), fp16
    """
    raise NotImplementedError(f"swa_attention is not implemented for {get_current_backend()}")


@dispatch(
    "nvfp4_quantize",
)
def nvfp4_quantize(
    x: torch.Tensor,
    s_enc: float = 1.0,
    **kwargs: Any,
):
    """
    Block quantize a 2D bf16/fp16/fp32 tensor to NVFP4 (fp4_e2m1fn) with
    swizzled fp8 e4m3fn scales.

    Each 128x64 tile is divided into groups of 16 consecutive elements per row.
    Per group:

        s     = fp8_e4m3fn( clamp( max(|x_i|) / 6.0 * s_enc,  eps,  fp8_max ) )
        x_q_i = fp4_e2m1fn( x_i  *  s_enc / fp32(s) )

    where eps = 1.5259e-5 prevents zero scales.

    Scales are stored in a swizzled 512-byte block per 128x64 tile.
    The 128x4 logical scale grid is interleaved across four 32-row groups,
    giving byte offset:  (r % 32) * 16  +  (r // 32) * 4  +  c
    See ops/cutile/experimental/nvfp4_quantize.py for the full layout diagram.

    Args:
        x:     Input tensor, bf16/fp16/fp32, shape (rows, cols).
               cols must be divisible by 16.
        s_enc: Global encoding scale multiplier (default 1.0).
        **kwargs: Additional backend-specific arguments.

    Returns:
        packed_out: uint8 tensor shape (rows, cols // 2) -- two fp4 values per byte.
        scales_out: uint8 tensor shape (num_tiles * 512,) -- swizzled fp8 e4m3fn scales,
                    where num_tiles = ceil(rows / 128) * ceil(cols / 64).
    """
    raise NotImplementedError(f"nvfp4_quantize is not implemented for {get_current_backend()}")


# ============================================================================
# Optimizers
# ============================================================================


@dispatch(
    "fused_adam",
)
def fused_adam(
    params: List[torch.Tensor],
    grads: List[torch.Tensor],
    exp_avg: torch.Tensor,
    exp_avg_sq: torch.Tensor,
    step: int,
    lr: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    weight_decay: float = 0.0,
    adamw: bool = True,
    **kwargs: Any,
):
    """
    One fused multi-tensor Adam / AdamW step, updating params and optimizer state in place.

    Matches torch.optim.Adam / AdamW with amsgrad=False and maximize=False:

        g = g + weight_decay * p            (Adam, if weight_decay != 0)
        p = p * (1 - lr * weight_decay)     (AdamW, if weight_decay != 0)
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g * g
        p = p - lr / (1 - beta1**step) * m / (sqrt(v) / sqrt(1 - beta2**step) + eps)

    The optimizer state lives in two flat buffers created with
    tilegym.ops.cutile.experimental.fused_adam.fused_adam_state(params, state_dtype); per-parameter
    views of them are available from fused_adam_state_views.

    Args:
        params: List of parameter tensors (float32, bfloat16 or float16; one dtype; contiguous).
        grads: List of gradients, each with its param's dtype and number of elements.
        exp_avg: Flat first-moment buffer (params' dtype, or float32 for 16-bit params).
        exp_avg_sq: Flat second-moment buffer, same dtype as exp_avg.
        step: Number of this step (>= 1), shared by every tensor.
        lr: Learning rate.
        beta1, beta2: Moment decay rates.
        eps: Term added to the denominator.
        weight_decay: Weight decay coefficient.
        adamw: True for decoupled weight decay (AdamW), False for L2 weight decay (Adam).
        **kwargs: Additional backend-specific arguments (kernel config overrides).

    Returns:
        None. params, exp_avg and exp_avg_sq are updated in place.
    """
    raise NotImplementedError(f"fused_adam is not implemented for {get_current_backend()}")


# ============================================================================
# Mamba2 SSM chunk-scan kernels
# ============================================================================


@dispatch("mamba2_chunk_forward", fallback_backend="cutile")
def mamba2_chunk_forward(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
    dt: torch.Tensor,
    init_state: torch.Tensor,
    chunk_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute the complete chunked Mamba-2 forward pass.

    Returns:
        out:         ``[batch, num_tokens, num_heads, head_size]``
        final_state: ``[batch, num_heads, head_size, state_size]``
    """
    raise NotImplementedError(f"mamba2_chunk_forward is not implemented for {get_current_backend()}")


@dispatch("mamba2_chunk_backward", fallback_backend="cutile")
def mamba2_chunk_backward(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
    dt: torch.Tensor,
    init_state: torch.Tensor,
    dout: torch.Tensor,
    dfinal_state: torch.Tensor,
    chunk_size: int = 64,
    state_dtype: torch.dtype = torch.float32,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute the complete chunked Mamba-2 backward pass.

    Returns:
        dx:          ``[batch, num_tokens, num_heads, head_size]``
        da:          ``[num_heads]``
        db, dc:      ``[batch, num_tokens, num_groups, state_size]``
        dd:          ``[num_heads]``
        ddt:         ``[batch, num_tokens, num_heads]``
        dinit_state: ``[batch, num_heads, head_size, state_size]``
    """
    raise NotImplementedError(f"mamba2_chunk_backward is not implemented for {get_current_backend()}")
