# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""cuTile backend implementations for all TileGym operations"""

from tilegym.backend import is_backend_available

# Only import if cutile backend is available
if is_backend_available("cutile"):
    # Activation functions
    # Non-DL operations
    # Linear algebra operations
    # NN operations
    from . import activation
    from . import attention
    from . import attention_sink
    from . import attention_sink_decode
    from . import attention_variant
    from . import attention_varlen
    from . import bmm
    from . import cat
    from . import dropout
    from . import fft
    from . import flash_decode
    from . import fp8_quantization_matmul
    from . import gemma_attention
    from . import gemma_attention_decode
    from . import group_gemm
    from . import layer_norm
    from . import layer_norm_legacy
    from . import linear_gluact_linear
    from . import mamba2
    from . import matmul
    from . import mla
    from . import mla_decoding
    from . import mla_decoding_split_kv
    from . import moe
    from . import moe_actgrad_bwd
    from . import moe_align_block
    from . import rms_norm
    from . import rope
    from . import silu_and_mul
    from . import softmax
    from . import splitk_reduce
    from . import swiglu
    from . import transpose

    # Import specific functions for direct access
    from .attention_sink import attention_sink
    from .attention_sink_decode import attention_sink_decode
    from .attention_variant import fmha_variant_cutile
    from .attention_varlen import tile_fmha_varlen
    from .cat import cat as cat_cutile
    from .chunk_gated_delta_rule import chunk_gated_delta_rule
    from .experimental import mhc
    from .experimental import sparse_mla
    from .experimental import squares
    from .experimental import swa_attention
    from .experimental.fused_linear_cross_entropy import fused_linear_cross_entropy
    from .experimental.mhc import mhc_apply_residual
    from .experimental.mhc import mhc_gemm_rms_scale
    from .experimental.mhc import mhc_sinkhorn
    from .experimental.nvfp4_quantize import tile_nvfp4_quantize
    from .experimental.sparse_mla import tile_sparse_mla
    from .experimental.squares import squares
    from .experimental.swa_attention import tile_swa_attention
    from .fft import fft
    from .flash_decode import fmha_decode
    from .fp8_quantization_matmul import w8a8_block_fp8_matmul
    from .mamba2 import mamba2_chunk_backward
    from .mamba2 import mamba2_chunk_forward
    from .moe import invoke_fused_moe_kernel
    from .moe_align_block import moe_align_block_size
    from .recurrent_gated_delta_rule import recurrent_gated_delta_rule
    from .rms_norm import get_rms_norm_module
    from .rms_norm import rms_norm
    from .rope import apply_rope_base
    from .rope import get_apply_rope_func
    from .silu_and_mul import silu_and_mul
    from .softmax import softmax
    from .splitk_reduce import splitk_reduce
    from .swiglu import get_swiglu
    from .swiglu import get_swiglu_module

    __all__ = [
        # NN operations
        "fmha_decode",
        "flash_decode",
        "splitk_reduce",
        "invoke_fused_moe_kernel",
        "moe_align_block_size",
        "attention",
        "attention_sink",
        "attention_sink_decode",
        "attention_varlen",
        "tile_fmha_varlen",
        "attention_variant",
        "fmha_variant_cutile",
        "mla",
        "mla_decoding",
        "get_swiglu_module",
        "get_swiglu",
        "get_apply_rope_func",
        "get_rms_norm_module",
        "rms_norm",
        "mhc_gemm_rms_scale",
        "mhc_apply_residual",
        "mhc_sinkhorn",
        "fused_linear_cross_entropy",
        "silu_and_mul",
        "dropout",
        "softmax",
        "squares",
        "mla_decoding_split_kv",
        "cat",
        "cat_cutile",
        "layer_norm",
        "moe",
        "moe_actgrad_bwd",
        "moe_align_block",
        "rope",
        "swiglu",
        "apply_rope_base",
        # Linalg operations
        "bmm",
        "matmul",
        "transpose",
        "group_gemm",
        "mhc",
        "linear_gluact_linear",
        # Non-DL operations
        "fft",
        "w8a8_block_fp8_matmul",
        "chunk_gated_delta_rule",
        "recurrent_gated_delta_rule",
        "sparse_mla",
        "swa_attention",
        "tile_swa_attention",
        "tile_nvfp4_quantize",
        "mamba2",
        "mamba2_chunk_forward",
        "mamba2_chunk_backward",
    ]
else:
    __all__ = []
