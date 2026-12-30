# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

import inspect

from transformers import PreTrainedModel

from tilegym import set_backend
from tilegym.logger import get_logger
from tilegym.ops import get_apply_rope_func
from tilegym.ops import get_fmha_interface
from tilegym.ops import get_fused_swiglu_module
from tilegym.ops import get_rms_norm_module
from tilegym.ops import get_swiglu_module
from tilegym.transformers.deepseek2.modeling_deepseek import DeepseekV2MoETileGym
from tilegym.transformers.deepseek2.modeling_deepseek import tilegym_deepseek_v2_forward
from tilegym.transformers.lfm2_moe.modeling_lfm2_moe import Lfm2MoeSparseMoeBlockTileGym
from tilegym.transformers.phi3.modeling_phi3 import Phi3MLPTileGym
from tilegym.transformers.phi3.modeling_phi3 import get_fmha_phi3_interface

logger = get_logger(__name__)


def apply_tilegym_kernel_to_llama(
    rope: bool = True,
    rms_norm: bool = True,
    swiglu: bool = True,
    attn: bool = True,
    model: PreTrainedModel = None,
    use_cutile: bool = False,
) -> None:
    """
    Apply TileGym kernels to replace original implementation in HuggingFace Llama models (2 and 3)

    Args:
        rope (bool): Whether to apply TileGym's rotary position embedding. Default is True.
        rms_norm (bool): Whether to apply TileGym's RMSNorm. Default is True.
        swiglu (bool): Whether to apply TileGym's SwiGLU MLP. Default is True.
        attn (bool): Whether to apply TileGym's attention. Default is True.
        model (PreTrainedModel): The model instance to apply TileGym kernels to, if the model has already been
        loaded. Default is None.
        use_cutile (bool): Whether to apply using cutile. Default is False.
    """
    logger.info("--------------------------------")
    logger.info("apply_tilegym_kernel_to_llama")
    logger.info("--------------------------------")
    from transformers.models.llama import modeling_llama

    if use_cutile:
        set_backend("cutile")

    if rope:
        modeling_llama.apply_rotary_pos_emb = get_apply_rope_func(model="llama")
    if rms_norm:
        modeling_llama.LlamaRMSNorm = get_rms_norm_module()
    if swiglu:
        modeling_llama.LlamaMLP = get_swiglu_module()
    if attn:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        ALL_ATTENTION_FUNCTIONS["sdpa"] = get_fmha_interface()


def apply_tilegym_kernel_to_deepseek_v2(
    rope: bool = True,
    rms_norm: bool = True,
    swiglu: bool = True,
    attn: bool = True,
    moe: bool = True,
    model: PreTrainedModel = None,
    use_cutile: bool = False,
) -> None:
    """
    Apply TileGym kernels to replace original implementation in HuggingFace DeepSeek V2 models

    Args:
        rope (bool): Whether to apply TileGym's rotary position embedding. Default is True.
        rms_norm (bool): Whether to apply TileGym's RMSNorm. Default is True.
        swiglu (bool): Whether to apply TileGym's SwiGLU MLP for shared experts. Default is True.
        attn (bool): Whether to apply TileGym's Multi-head Latent Attention. Default is True.
        moe (bool): Whether to apply TileGym's fused MoE. Default is True.
        model (PreTrainedModel): The model instance to apply kernels to, if the model has already been
        loaded. Default is None.
        use_cutile (bool): Whether to use cutile backend. Default is False.
    """
    logger.info("--------------------------------")
    logger.info("apply_tilegym_kernel_to_deepseek_v2")
    logger.info("--------------------------------")
    from transformers.models.deepseek_v2 import modeling_deepseek_v2 as modeling_deepseek

    if use_cutile:
        set_backend("cutile")

    if rope:
        modeling_deepseek.apply_rotary_emb = get_apply_rope_func(model="deepseek")

    if rms_norm:
        modeling_deepseek.DeepseekV2RMSNorm = get_rms_norm_module()

    if swiglu:
        # Replace DeepseekV2MLP with TileGym's FUSED SwiGLU implementation
        # This eliminates ALL PyTorch linear operations by fusing gate+up+down projections.
        # This is critical for shared experts which run on every token.
        modeling_deepseek.DeepseekV2MLP = get_fused_swiglu_module()

    if attn:
        # Replace attention forward with TileGym implementation
        modeling_deepseek.DeepseekV2Attention.forward = tilegym_deepseek_v2_forward
    if moe:
        # In transformers >=5.x the class was renamed from DeepseekV2MoE to DeepseekV2Moe (lowercase 'e').
        # Patch whichever name exists so the DecoderLayer picks it up.
        if hasattr(modeling_deepseek, "DeepseekV2Moe"):
            modeling_deepseek.DeepseekV2Moe = DeepseekV2MoETileGym
        else:
            modeling_deepseek.DeepseekV2MoE = DeepseekV2MoETileGym


def apply_tilegym_kernel_to_qwen2(
    rope: bool = True,
    rms_norm: bool = True,
    swiglu: bool = True,
    attn: bool = True,
    model: PreTrainedModel = None,
    use_cutile: bool = False,
) -> None:
    """
    Apply TileGym kernels to replace original implementation in HuggingFace Qwen2 models

    Args:
        rope (bool): Whether to apply TileGym's rotary position embedding. Default is True.
        rms_norm (bool): Whether to apply TileGym's RMSNorm. Default is True.
        swiglu (bool): Whether to apply TileGym's SwiGLU MLP. Default is True.
        attn (bool): Whether to apply TileGym's attention. Default is True.
        model (PreTrainedModel): The model instance to apply TileGym kernels to, if the model has already been
        loaded. Default is None.
        use_cutile (bool): Whether to apply using cutile. Default is False.
    """
    logger.info("--------------------------------")
    logger.info("apply_tilegym_kernel_to_qwen2")
    logger.info("--------------------------------")
    from transformers.models.qwen2 import modeling_qwen2

    if use_cutile:
        set_backend("cutile")

    if rope:
        modeling_qwen2.apply_rotary_pos_emb = get_apply_rope_func(model="qwen2")
    if rms_norm:
        modeling_qwen2.Qwen2RMSNorm = get_rms_norm_module()
    if swiglu:
        modeling_qwen2.Qwen2MLP = get_swiglu_module()
    if attn:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        ALL_ATTENTION_FUNCTIONS["sdpa"] = get_fmha_interface()


def apply_tilegym_kernel_to_qwen3_dense(
    rope: bool = True,
    rms_norm: bool = True,
    swiglu: bool = True,
    attn: bool = True,
    fused_qk_norm_rope: bool = True,
    model: PreTrainedModel = None,
    use_cutile: bool = False,
) -> None:
    """
    Apply TileGym kernels to replace original implementation in HuggingFace Qwen3 dense models

    Args:
        rope (bool): Whether to apply TileGym's rotary position embedding. Default is True.
        rms_norm (bool): Whether to apply TileGym's RMSNorm. Default is True.
        swiglu (bool): Whether to apply TileGym's SwiGLU MLP. Default is True.
        attn (bool): Whether to apply TileGym's attention. Default is True.
        fused_qk_norm_rope (bool): With ``use_cutile``, whether to patch ``Qwen3Attention.forward`` so that
        q_norm, k_norm and RoPE run as one fused cuTile kernel. When active it takes precedence over the
        ``rope`` flag and over the ``rms_norm`` swap for q_norm / k_norm inside attention. Default is True.
        model (PreTrainedModel): The model instance to apply TileGym kernels to, if the model has already been
        loaded. Default is None.
        use_cutile (bool): Whether to apply using cutile. Default is False.
    """
    logger.info("--------------------------------")
    logger.info("apply_tilegym_kernel_to_qwen3_dense")
    logger.info("--------------------------------")
    from transformers.models.qwen3 import modeling_qwen3

    if use_cutile:
        set_backend("cutile")

    if rope:
        # Same full rotate-half RoPE layout as Qwen2
        modeling_qwen3.apply_rotary_pos_emb = get_apply_rope_func(model="qwen2")
    if rms_norm:
        modeling_qwen3.Qwen3RMSNorm = get_rms_norm_module()
    if swiglu:
        modeling_qwen3.Qwen3MLP = get_swiglu_module()
    if attn:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        ALL_ATTENTION_FUNCTIONS["sdpa"] = get_fmha_interface()

    if use_cutile and fused_qk_norm_rope:
        from tilegym.transformers.qwen3.modeling_qwen3 import _attention_forward_tilegym

        modeling_qwen3.Qwen3Attention.forward = _attention_forward_tilegym
        logger.info("Patched Qwen3Attention.forward with fused Q/K RMSNorm + RoPE")


def apply_tilegym_kernel_to_qwen3_moe(
    rope: bool = True,
    rms_norm: bool = True,
    swiglu: bool = True,
    attn: bool = False,
    moe: bool = True,
    model: PreTrainedModel = None,
    use_cutile: bool = False,
) -> None:
    """
    Apply TileGym kernels to replace original implementation in HuggingFace Qwen3 MoE models
    (model_type "qwen3_moe", e.g. Qwen/Qwen3-30B-A3B).

    Args:
        rope (bool): Whether to apply TileGym's rotary position embedding. Default is True.
        rms_norm (bool): Whether to apply TileGym's RMSNorm. Default is True.
        swiglu (bool): Whether to apply TileGym's SwiGLU MLP to the dense layers selected by
            `mlp_only_layers` / `decoder_sparse_step`. Qwen3-30B-A3B has none. Default is True.
        attn (bool): Whether to apply TileGym's attention. Default is False, because it does not apply
            `attention_mask` (#191). Only enable it for unpadded inference.
        moe (bool): Whether to apply TileGym's fused MoE. Default is True.
        model (PreTrainedModel): The model instance to apply TileGym kernels to, if the model has already been
        loaded. Default is None.
        use_cutile (bool): Whether to apply using cutile. Default is False.
    """
    logger.info("--------------------------------")
    logger.info("apply_tilegym_kernel_to_qwen3_moe")
    logger.info("--------------------------------")
    from transformers.models.qwen3_moe import modeling_qwen3_moe

    if use_cutile:
        set_backend("cutile")

    if rope:
        # Same full rotate-half RoPE layout as Qwen2 / Qwen3 dense
        modeling_qwen3_moe.apply_rotary_pos_emb = get_apply_rope_func(model="qwen2")
    if rms_norm:
        modeling_qwen3_moe.Qwen3MoeRMSNorm = get_rms_norm_module()
    if swiglu:
        modeling_qwen3_moe.Qwen3MoeMLP = get_swiglu_module()
    if attn:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        ALL_ATTENTION_FUNCTIONS["sdpa"] = get_fmha_interface()
    if moe:
        from tilegym.transformers.qwen3_moe.modeling_qwen3_moe import Qwen3MoeSparseMoeBlockTileGym

        modeling_qwen3_moe.Qwen3MoeSparseMoeBlock = Qwen3MoeSparseMoeBlockTileGym


def apply_tilegym_kernel_to_qwen3(
    rope: bool = True,
    rms_norm: bool = True,
    swiglu: bool = True,
    attn: bool = True,
    gated_delta_rule: bool = True,
    decode_gemv: bool = False,
    group_gemm: bool = False,
    model: PreTrainedModel = None,
    use_cutile: bool = False,
) -> None:
    """
    Apply TileGym kernels to replace original implementation in HuggingFace Qwen3.5 models.

    Qwen3.5 is a hybrid model with both standard attention layers and gated delta rule
    linear attention layers. This function patches both types.

    Args:
        rope (bool): Whether to apply TileGym's rotary position embedding. Default is True.
        rms_norm (bool): Whether to apply TileGym's RMSNorm. Default is True.
        swiglu (bool): Whether to apply TileGym's SwiGLU MLP. Default is True.
        attn (bool): Whether to apply TileGym's attention for full attention layers. Default is True.
        gated_delta_rule (bool): Whether to apply TileGym's gated delta rule kernels
            for linear attention layers. Default is True.
        decode_gemv (bool): Whether to route decode-time skinny Linear projections (M == 1)
            with measured winning shapes to the cuTile skinny_gemm_tn kernel; non-winning
            shapes keep cuBLAS via a guarded nn.Linear replacement. Default is False.
        group_gemm (bool): Whether to fuse the parallel decode projection groups — the Gated
            DeltaNet in-projections (x4 mixed-N group kernel) and the attention k/v projection
            pair (stacked group kernel) — into one launch each. Default is False.
        model (PreTrainedModel): The model instance to apply TileGym kernels to, if the model has already been
        loaded. Default is None.
        use_cutile (bool): Whether to apply using cutile. Default is False.
    """
    logger.info("--------------------------------")
    logger.info("apply_tilegym_kernel_to_qwen3")
    logger.info("--------------------------------")
    from transformers.models.qwen3_5 import modeling_qwen3_5

    if use_cutile:
        set_backend("cutile")

    if decode_gemv:
        import torch.nn as nn

        from tilegym.transformers.qwen3_5.modeling_qwen3_5 import Qwen3_5SkinnyLinearTileGym

        nn.Linear = Qwen3_5SkinnyLinearTileGym
        modeling_qwen3_5.nn.Linear = Qwen3_5SkinnyLinearTileGym
        logger.info("Replaced nn.Linear with guarded skinny-GEMV decode Linear")

    # Always propagate the flag: repeated calls with group_gemm=False must turn the
    # grouped path back off (the module-level switch otherwise leaks across calls).
    from tilegym.transformers.qwen3_5.modeling_qwen3_5 import set_group_gemm_enabled

    set_group_gemm_enabled(group_gemm)
    if group_gemm:
        logger.info("Enabled grouped skinny-GEMM projections (x4 GDN in-proj + stacked kv)")

    if rope:
        from tilegym.ops import get_apply_rope_func

        modeling_qwen3_5.apply_rotary_pos_emb = get_apply_rope_func(model="qwen3_5")
    if rms_norm:
        # Qwen3.5 uses Gemma-style RMSNorm: weights init to zeros, applied as (1 + w) * norm(x)
        modeling_qwen3_5.Qwen3_5RMSNorm = get_rms_norm_module(model="gemma3")
    if swiglu:
        from tilegym.transformers.qwen3_5.modeling_qwen3_5 import Qwen3_5MLPTileGym

        modeling_qwen3_5.Qwen3_5MLP = Qwen3_5MLPTileGym
    if attn:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        from tilegym.transformers.qwen3_5.modeling_qwen3_5 import get_fmha_qwen3_5_interface

        ALL_ATTENTION_FUNCTIONS["sdpa"] = get_fmha_qwen3_5_interface()
    if gated_delta_rule:
        from tilegym.ops import chunk_gated_delta_rule as tilegym_chunk_gated_delta_rule
        from tilegym.ops import recurrent_gated_delta_rule as tilegym_recurrent_gated_delta_rule

        modeling_qwen3_5.torch_chunk_gated_delta_rule = tilegym_chunk_gated_delta_rule
        modeling_qwen3_5.torch_recurrent_gated_delta_rule = tilegym_recurrent_gated_delta_rule

    if use_cutile:
        from tilegym.transformers.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNormGatedTileGym
        from tilegym.transformers.qwen3_5.modeling_qwen3_5 import _attention_forward_tilegym
        from tilegym.transformers.qwen3_5.modeling_qwen3_5 import _gated_delta_net_forward_tilegym
        from tilegym.transformers.qwen3_5.modeling_qwen3_5 import causal_conv1d_update_silu_cutile

        # Fused causal conv1d: set module-level so GatedDeltaNet.__init__ picks it up
        modeling_qwen3_5.causal_conv1d_update = causal_conv1d_update_silu_cutile

        # Fused RMSNormGated with SiLU gate
        modeling_qwen3_5.Qwen3_5RMSNormGated = Qwen3_5RMSNormGatedTileGym

        # Patch GatedDeltaNet forward for fused gate preprocessing
        modeling_qwen3_5.Qwen3_5GatedDeltaNet.forward = _gated_delta_net_forward_tilegym

        # Patch Attention forward for fused sigmoid gate
        modeling_qwen3_5.Qwen3_5Attention.forward = _attention_forward_tilegym

        # Patch DecoderLayer forward for fused residual add + RMSNorm
        from tilegym.transformers.qwen3_5.modeling_qwen3_5 import _decoder_layer_forward_tilegym

        modeling_qwen3_5.Qwen3_5DecoderLayer.forward = _decoder_layer_forward_tilegym


def apply_tilegym_kernel_to_gpt_oss(
    rope: bool = True,
    rms_norm: bool = True,
    swiglu: bool = False,  # Set to False by default since GPT-OSS has custom expert implementation
    attn: bool = True,
    use_cutile: bool = False,
) -> None:
    """
    Apply TileGym kernels to replace original implementation in HuggingFace GPT-OSS models.

    NOTE: GPT-OSS is supported in transformers >= 4.55.0
    NOTE: SwiGLU patching is disabled by default for GPT-OSS as it uses a custom expert
          implementation with clamping and MXFP4 quantization.

    Args:
        rope (bool): Whether to apply TileGym's rotary position embedding. Default is True.
        rms_norm (bool): Whether to apply TileGym's RMSNorm. Default is True.
        swiglu (bool): Whether to apply TileGym's SwiGLU MLP. Default is False.
            Note: GPT-OSS uses a custom expert implementation, so SwiGLU patching is disabled by default.
        attn (bool): Whether to apply TileGym's attention. Default is True.
        use_cutile (bool): Whether to use cutile backend. Default is False.
    """
    import transformers
    from packaging import version

    if version.parse(transformers.__version__) < version.parse("4.55.0"):
        logger.warning("GPT-OSS support requires transformers >= 4.55.0")
        return

    logger.info("--------------------------------")
    logger.info("apply_tilegym_kernel_to_gpt_oss")
    logger.info("--------------------------------")

    from transformers.models.gpt_oss import modeling_gpt_oss

    if use_cutile:
        set_backend("cutile")

    if rope:
        modeling_gpt_oss.apply_rotary_pos_emb = get_apply_rope_func(model="gpt-oss")

    if rms_norm:
        modeling_gpt_oss.GptOssRMSNorm = get_rms_norm_module()

    if attn:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        from tilegym.ops import get_attention_sink_interface

        # GPT-OSS uses attention sinks, so we use the attention sink interface
        modeling_gpt_oss.eager_attention_forward = get_attention_sink_interface()


def apply_tilegym_kernel_to_gemma3(
    rope: bool = True,
    rms_norm: bool = True,
    mlp: bool = True,
    attn: bool = True,
    model: PreTrainedModel = None,
    use_cutile: bool = False,
) -> None:
    """
    Apply TileGym kernels to replace original implementation in HuggingFace Gemma3 models

    Args:
        rope (bool): Whether to apply TileGym's rotary position embedding. Default is True.
        rms_norm (bool): Whether to apply TileGym's RMSNorm. Default is True.
        mlp (bool): Whether to apply TileGym's MLP (GEGLU). Default is True.
        attn (bool): Whether to apply TileGym's attention. Default is True.
        model (PreTrainedModel): The model instance to apply TileGym kernels to, if the model has already been
        loaded. Default is None.
        use_cutile (bool): Whether to apply using cutile. Default is False.
    """
    logger.info("--------------------------------")
    logger.info("apply_tilegym_kernel_to_gemma3")
    logger.info("--------------------------------")
    from transformers.models.gemma3 import modeling_gemma3 as modeling_gemma

    if use_cutile:
        set_backend("cutile")

    if rope:
        modeling_gemma.apply_rotary_pos_emb = get_apply_rope_func(model="gemma3")
    if rms_norm:
        modeling_gemma.Gemma3RMSNorm = get_rms_norm_module(model="gemma3")
    if mlp:
        # Use PartiallyFusedGEGLUMLP for Gemma3 which uses GELU activation
        from tilegym.ops.fused_mlp import PartiallyFusedGEGLUMLP

        modeling_gemma.Gemma3MLP = PartiallyFusedGEGLUMLP
        logger.info("✅ Replaced Gemma3MLP with PartiallyFusedGEGLUMLP (GEGLU fusion)")
    if attn:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        from tilegym.ops import get_fmha_gemma3_interface

        gemma3_interface = get_fmha_gemma3_interface()

        ALL_ATTENTION_FUNCTIONS["eager"] = gemma3_interface
        ALL_ATTENTION_FUNCTIONS["sdpa"] = gemma3_interface

        if hasattr(modeling_gemma, "eager_attention_forward"):
            modeling_gemma.eager_attention_forward = gemma3_interface
            logger.info("✅ Replaced Gemma3 attention with TileGym FMHA (soft cap + sliding window)")
            logger.info("   Registered to: eager, sdpa, and replaced eager_attention_forward")
        else:
            logger.info("✅ Replaced Gemma3 attention with TileGym FMHA (soft cap + sliding window)")
            logger.info("   Registered to: eager, sdpa")


def apply_tilegym_kernel_to_mistral(
    rope: bool = True,
    rms_norm: bool = True,
    swiglu: bool = True,
    attn: bool = True,
    model: PreTrainedModel = None,
    use_cutile: bool = False,
) -> None:
    """
    Apply TileGym kernels to replace original implementation in HuggingFace Mistral models.

    Mistral uses the same core architecture as Llama (GQA attention with RoPE, SwiGLU MLP,
    RMSNorm) with the addition of sliding window attention.

    Args:
        rope (bool): Whether to apply TileGym's rotary position embedding. Default is True.
        rms_norm (bool): Whether to apply TileGym's RMSNorm. Default is True.
        swiglu (bool): Whether to apply TileGym's SwiGLU MLP. Default is True.
        attn (bool): Whether to apply TileGym's attention. Default is True.
        model (PreTrainedModel): The model instance to apply TileGym kernels to, if the model has already been
        loaded. Default is None.
        use_cutile (bool): Whether to apply using cutile. Default is False.
    """
    logger.info("--------------------------------")
    logger.info("apply_tilegym_kernel_to_mistral")
    logger.info("--------------------------------")
    from transformers.models.mistral import modeling_mistral

    if use_cutile:
        set_backend("cutile")

    if rope:
        modeling_mistral.apply_rotary_pos_emb = get_apply_rope_func(model="llama")
    if rms_norm:
        modeling_mistral.MistralRMSNorm = get_rms_norm_module()
    if swiglu:
        modeling_mistral.MistralMLP = get_swiglu_module()
    if attn:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        ALL_ATTENTION_FUNCTIONS["sdpa"] = get_fmha_interface()


def apply_tilegym_kernel_to_phi3(
    rope: bool = True,
    rms_norm: bool = True,
    swiglu: bool = True,
    attn: bool = True,
    model: PreTrainedModel = None,
    use_cutile: bool = False,
) -> None:
    """
    Apply TileGym kernels to replace original implementation in HuggingFace Phi-3 models.

    Phi-3 uses fused gate_up_proj for MLP, so we keep checkpoint compatibility with a
    TileGym-aware Phi3MLP replacement that preserves original parameter names.

    Args:
        rope (bool): Whether to apply TileGym's rotary position embedding. Default is True.
        rms_norm (bool): Whether to apply TileGym's RMSNorm. Default is True.
        swiglu (bool): Whether to apply TileGym's SwiGLU path for Phi3MLP. Default is True.
        attn (bool): Whether to apply TileGym's attention. Default is True.
        model (PreTrainedModel): The model instance to apply TileGym kernels to, if the model has already been
        loaded. Default is None.
        use_cutile (bool): Whether to apply using cutile. Default is False.
    """
    logger.info("--------------------------------")
    logger.info("apply_tilegym_kernel_to_phi3")
    logger.info("--------------------------------")
    from transformers.models.phi3 import modeling_phi3

    if use_cutile:
        set_backend("cutile")

    if rope:
        # Phi-3 rotary semantics match LLaMA-style apply_rotary_pos_emb.
        modeling_phi3.apply_rotary_pos_emb = get_apply_rope_func(model="llama")
    if rms_norm:
        modeling_phi3.Phi3RMSNorm = get_rms_norm_module()
    if swiglu:
        modeling_phi3.Phi3MLP = Phi3MLPTileGym
    if attn:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        ALL_ATTENTION_FUNCTIONS["sdpa"] = get_fmha_phi3_interface()


def apply_tilegym_kernel_to_olmoe(
    rope: bool = True,
    rms_norm: bool = True,
    attn: bool = True,
    moe: bool = True,
    model: PreTrainedModel = None,
    use_cutile: bool = False,
) -> None:
    """
    Apply TileGym kernels to replace original implementation in HuggingFace OLMoE models
    (e.g. allenai/OLMoE-1B-7B-0924).

    OLMoE is a sparse Mixture-of-Experts model with 64 experts and top-8 routing.
    Per-layer compute:
    - Llama-style RMSNorm at five sites (input/post-attn LN, Q/K-norm, model norm)
    - Standard RoPE (full rotation, rope_theta=10000.0)
    - Standard FMHA: 16 Q heads, 16 KV heads (no GQA), head_dim=128, causal
    - OlmoeSparseMoeBlock with OlmoeTopKRouter (softmax-then-topk, norm_topk_prob=False)
      and OlmoeExperts whose gate_up_proj (E, 2I, H) and down_proj (E, H, I) are already
      stacked in the format TileGym's fused_moe expects.

    Args:
        rope (bool): Patch `apply_rotary_pos_emb`. Default True.
        rms_norm (bool): Patch `OlmoeRMSNorm`. Default True.
        attn (bool): Patch `ALL_ATTENTION_FUNCTIONS["sdpa"]` with FMHA. Default True.
        moe (bool): Patch `OlmoeSparseMoeBlock` with the TileGym fused-MoE variant. Default True.
        model (PreTrainedModel): Unused; present for API symmetry with sibling helpers.
        use_cutile (bool): Switch the TileGym backend to cuTile. Default False.
    """
    logger.info("--------------------------------")
    logger.info("apply_tilegym_kernel_to_olmoe")
    logger.info("--------------------------------")
    from transformers.models.olmoe import modeling_olmoe

    if use_cutile:
        set_backend("cutile")

    if rope:
        modeling_olmoe.apply_rotary_pos_emb = get_apply_rope_func(model="llama")
    if rms_norm:
        modeling_olmoe.OlmoeRMSNorm = get_rms_norm_module()
    if attn:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        ALL_ATTENTION_FUNCTIONS["sdpa"] = get_fmha_interface()
    if moe:
        from tilegym.transformers.olmoe.modeling_olmoe import OlmoeSparseMoeBlockTileGym

        modeling_olmoe.OlmoeSparseMoeBlock = OlmoeSparseMoeBlockTileGym

    if use_cutile:
        from tilegym.transformers.olmoe.modeling_olmoe import _attention_forward_tilegym
        from tilegym.transformers.olmoe.modeling_olmoe import _decoder_layer_forward_tilegym

        modeling_olmoe.OlmoeAttention.forward = _attention_forward_tilegym
        modeling_olmoe.OlmoeDecoderLayer.forward = _decoder_layer_forward_tilegym


def apply_tilegym_kernel_to_olmo3(
    rope: bool = True,
    rms_norm: bool = True,
    swiglu: bool = True,
    attn: bool = True,
    model: PreTrainedModel = None,
    use_cutile: bool = False,
) -> None:
    """
    Apply TileGym kernels to replace original implementation in HuggingFace OLMo-3 models.

    OLMo-3 uses a Llama-like architecture with:
    - Post-normalization (RMSNorm after residual addition)
    - Q/K normalization (RMSNorm on projected Q and K before attention)
    - SwiGLU MLP (separate gate/up/down projections with SiLU)
    - YARN RoPE for extended context
    - Mixed sliding window + full attention (3:1 pattern)

    Args:
        rope (bool): Whether to apply TileGym's rotary position embedding. Default is True.
        rms_norm (bool): Whether to apply TileGym's RMSNorm. Default is True.
        swiglu (bool): Whether to apply TileGym's SwiGLU MLP. Default is True.
        attn (bool): Whether to apply TileGym's attention. Default is True.
        model (PreTrainedModel): The model instance to apply TileGym kernels to, if the model has already been
        loaded. Default is None.
        use_cutile (bool): Whether to apply using cutile. Default is False.
    """
    logger.info("--------------------------------")
    logger.info("apply_tilegym_kernel_to_olmo3")
    logger.info("--------------------------------")
    from transformers.models.olmo3 import modeling_olmo3

    if use_cutile:
        set_backend("cutile")

    if rope:
        modeling_olmo3.apply_rotary_pos_emb = get_apply_rope_func(model="llama")
    if rms_norm:
        modeling_olmo3.Olmo3RMSNorm = get_rms_norm_module()
    if swiglu:
        modeling_olmo3.Olmo3MLP = get_fused_swiglu_module()
    if attn:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        ALL_ATTENTION_FUNCTIONS["sdpa"] = get_fmha_interface()

    if use_cutile:
        from tilegym.transformers.olmo3.modeling_olmo3 import FusedOlmo3MLP
        from tilegym.transformers.olmo3.modeling_olmo3 import _attention_forward_tilegym
        from tilegym.transformers.olmo3.modeling_olmo3 import _decoder_layer_forward_tilegym

        if swiglu:
            modeling_olmo3.Olmo3MLP = FusedOlmo3MLP
            logger.info("Replaced Olmo3MLP with FusedOlmo3MLP (linear_gluact_linear)")
        modeling_olmo3.Olmo3Attention.forward = _attention_forward_tilegym
        logger.info("Patched Olmo3Attention.forward with fused dual Q/K RMSNorm")
        modeling_olmo3.Olmo3DecoderLayer.forward = _decoder_layer_forward_tilegym
        logger.info("Patched Olmo3DecoderLayer.forward with fused residual_add+RMSNorm")


def apply_tilegym_kernel_to_lfm2_moe(
    rope: bool = True,
    rms_norm: bool = True,
    attn: bool = True,
    moe: bool = True,
    swiglu: bool = True,
    conv: bool = True,
    model: PreTrainedModel = None,
    use_cutile: bool = False,
) -> None:
    """
    Apply TileGym kernels to replace original implementation in HuggingFace LFM2-MoE models
    (e.g. LiquidAI/LFM2-8B-A1B).

    LFM2-MoE is a hybrid Mixture-of-Experts model. For LFM2-8B-A1B (24 layers): the
    token mixer is a short convolution in 18 layers and grouped-query attention in 6
    layers; the channel mixer is a dense MLP in the first `num_dense_layers` (2) layers
    and a sparse MoE block (32 experts, top-4) in the remaining 22 layers.
    Per-component compute this patch replaces:
    - Llama-style RMSNorm (operator/ffn/embedding norms + per-head Q/K norms)
    - Standard RoPE (full rotation, rope_theta=1e6)
    - GQA FMHA for the `full_attention` layers (32 Q heads, 8 KV heads, head_dim=64)
    - Lfm2MoeSparseMoeBlock with Lfm2MoeTopKRouter (sigmoid routing + expert-bias
      selection, norm_topk_prob, routed_scaling_factor) and Lfm2MoeExperts whose
      gate_up_proj (E, 2I, H) and down_proj (E, H, I) are already stacked in the format
      TileGym's fused_moe expects.
    - Dense SwiGLU MLP (`Lfm2MoeMLP`, w1/w3/w2) with a fused silu-and-mul path.
    - Short-convolution operator layers via fused cuTile depthwise causal conv1d
      kernels (prefill + decode-update, kernel_size=3, no activation). Requires
      `use_cutile=True` since these are cuTile kernels.

    Args:
        rope (bool): Patch `apply_rotary_pos_emb`. Default True.
        rms_norm (bool): Patch `Lfm2MoeRMSNorm`. Default True.
        attn (bool): Patch `ALL_ATTENTION_FUNCTIONS["sdpa"]` with FMHA. Default True.
        moe (bool): Patch `Lfm2MoeSparseMoeBlock` with the TileGym fused-MoE variant. Default True.
        swiglu (bool): Patch the dense `Lfm2MoeMLP` with a fused silu-and-mul MLP. Default True.
        conv (bool): Patch the short-conv path with fused cuTile causal conv1d kernels.
            Only takes effect when `use_cutile=True` (cuTile kernels). Default True.
        model (PreTrainedModel): Unused; present for API symmetry with sibling helpers.
        use_cutile (bool): Switch the TileGym backend to cuTile. Default False.
    """
    import transformers
    from packaging import version

    # Degrade gracefully on transformers installs that predate
    # `transformers.models.lfm2_moe` rather than crashing the dispatcher.
    if version.parse(transformers.__version__) < version.parse("4.57.0"):
        logger.warning("LFM2-MoE support requires a transformers release that ships `models.lfm2_moe`")
        return

    logger.info("--------------------------------")
    logger.info("apply_tilegym_kernel_to_lfm2_moe")
    logger.info("--------------------------------")

    try:
        from transformers.models.lfm2_moe import modeling_lfm2_moe
    except ImportError:
        logger.warning("transformers.models.lfm2_moe is not available in this transformers install")
        return

    if use_cutile:
        set_backend("cutile")

    if rope:
        # `apply_rotary_pos_emb` is a module-level global resolved at call time in
        # Lfm2MoeAttention.forward, so reassigning it takes effect like the other
        # models. (A user-invoked kernels-hub `kernelize()` exchange could shadow
        # this, but that is not the default generate path.)
        modeling_lfm2_moe.apply_rotary_pos_emb = get_apply_rope_func(model="llama")
    if rms_norm:
        modeling_lfm2_moe.Lfm2MoeRMSNorm = get_rms_norm_module()
    if attn:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        ALL_ATTENTION_FUNCTIONS["sdpa"] = get_fmha_interface()
    if moe:
        modeling_lfm2_moe.Lfm2MoeSparseMoeBlock = Lfm2MoeSparseMoeBlockTileGym
    if swiglu:
        from tilegym.transformers.lfm2_moe.modeling_lfm2_moe import Lfm2MoeMLPTileGym

        modeling_lfm2_moe.Lfm2MoeMLP = Lfm2MoeMLPTileGym

    if use_cutile and conv:
        # Fused cuTile depthwise causal conv1d for the short-conv operator layers.
        # `causal_conv1d_fn` / `causal_conv1d_update` are read as module-level
        # globals in Lfm2MoeShortConv.forward at call time, so patching the
        # globals routes both the prefill and the single-token decode-update
        # through the TileGym kernels. `is_fast_path_available` only exists on
        # some transformers versions; flipping it on is harmless where absent.
        from tilegym.transformers.lfm2_moe.kernels.causal_conv1d_prefill import lfm2_causal_conv1d_fn_cutile
        from tilegym.transformers.lfm2_moe.kernels.causal_conv1d_update import lfm2_causal_conv1d_update_cutile

        modeling_lfm2_moe.causal_conv1d_fn = lfm2_causal_conv1d_fn_cutile
        modeling_lfm2_moe.causal_conv1d_update = lfm2_causal_conv1d_update_cutile
        modeling_lfm2_moe.is_fast_path_available = True


MODEL_TYPE_TO_APPLY_TILEGYM_FN = {
    "llama": apply_tilegym_kernel_to_llama,
    "deepseek_v2": apply_tilegym_kernel_to_deepseek_v2,
    "gpt_oss": apply_tilegym_kernel_to_gpt_oss,
    "mistral": apply_tilegym_kernel_to_mistral,
    "qwen2": apply_tilegym_kernel_to_qwen2,
    "qwen3": apply_tilegym_kernel_to_qwen3_dense,
    "qwen3_moe": apply_tilegym_kernel_to_qwen3_moe,
    "qwen3_5": apply_tilegym_kernel_to_qwen3,
    "gemma3": apply_tilegym_kernel_to_gemma3,
    "phi3": apply_tilegym_kernel_to_phi3,
    "olmo3": apply_tilegym_kernel_to_olmo3,
    "olmoe": apply_tilegym_kernel_to_olmoe,
    "lfm2_moe": apply_tilegym_kernel_to_lfm2_moe,
}


def _apply_tilegym_kernel(model_type: str, **kwargs) -> None:
    """
    Applies TileGym kernels based on the specified model type. The custom
    kernels for the specified model type will be applied with the provided
    keyword arguments, otherwise the default configuration will be used.

    ** Note: This must be called before model initialization.

    Args:
        - model_type: the model types as defined in transformers/models/auto/modeling_auto.py
          and specified in the model's config.json
        - kwargs: keyword arguments that are passed to the corresponding apply_TileGym_kernel_to_* function.
    """
    if not model_type:
        logger.info("Model type was not provided. No TileGym kernels will be applied.")
        return

    if model_type not in MODEL_TYPE_TO_APPLY_TILEGYM_FN.keys():
        logger.info(f"There are currently no TileGym kernels supported for model type: {model_type}.")
        return

    apply_fn = MODEL_TYPE_TO_APPLY_TILEGYM_FN[model_type]
    apply_fn_signature = inspect.signature(apply_fn)

    # Filter out the keyword arguments that are not supported by the apply function
    applicable_kwargs = {key: value for key, value in kwargs.items() if key in apply_fn_signature.parameters}

    logger.info(f"Applying TileGym kernels for model type: {model_type} with kwargs: {applicable_kwargs}")

    # Assume this is invoked pre-model initialization, so we only need to patch transformers code
    apply_fn(**applicable_kwargs)
