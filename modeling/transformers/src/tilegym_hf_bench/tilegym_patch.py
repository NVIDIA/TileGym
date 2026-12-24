# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

import re

from tilegym.transformers import apply_tilegym_kernel_to_deepseek_v2
from tilegym.transformers import apply_tilegym_kernel_to_gemma3
from tilegym.transformers import apply_tilegym_kernel_to_gpt_oss
from tilegym.transformers import apply_tilegym_kernel_to_lfm2_moe
from tilegym.transformers import apply_tilegym_kernel_to_llama
from tilegym.transformers import apply_tilegym_kernel_to_mistral
from tilegym.transformers import apply_tilegym_kernel_to_olmo3
from tilegym.transformers import apply_tilegym_kernel_to_olmoe
from tilegym.transformers import apply_tilegym_kernel_to_phi3
from tilegym.transformers import apply_tilegym_kernel_to_qwen2
from tilegym.transformers import apply_tilegym_kernel_to_qwen3
from tilegym.transformers import apply_tilegym_kernel_to_qwen3_dense
from tilegym.transformers import apply_tilegym_kernel_to_qwen3_moe


def apply_tilegym_patch(model_id, use_attn=False, use_cutile=False):
    model_name = model_id.lower()
    if "llama" in model_name:
        apply_tilegym_kernel_to_llama(rope=True, swiglu=True, rms_norm=True, attn=use_attn, use_cutile=use_cutile)
    elif "deepseek" in model_name:
        apply_tilegym_kernel_to_deepseek_v2(
            rope=True, rms_norm=True, swiglu=True, attn=use_attn, moe=True, use_cutile=use_cutile
        )
    elif "gpt-oss" in model_name:
        apply_tilegym_kernel_to_gpt_oss(rope=True, rms_norm=True, swiglu=False, attn=use_attn, use_cutile=use_cutile)
    elif "mistral" in model_name:
        apply_tilegym_kernel_to_mistral(rope=True, rms_norm=True, swiglu=True, attn=use_attn, use_cutile=use_cutile)
    elif any(tag in model_name for tag in ("qwen3.5", "qwen3_5", "qwen3.8", "qwen3_8")):
        # Qwen3.5 / Qwen3.8 share the qwen3_5 hybrid architecture (Gated DeltaNet
        # linear attention + gated full attention), so both use the qwen3_5 patch.
        apply_tilegym_kernel_to_qwen3(
            rope=True,
            rms_norm=True,
            swiglu=True,
            attn=use_attn,
            gated_delta_rule=True,
            decode_gemv=use_cutile,
            group_gemm=use_cutile,
            use_cutile=use_cutile,
        )
    elif re.search(r"qwen3[-_]moe|qwen3-(coder-)?\d+b-a\d+b", model_name):
        # Qwen3 MoE (model_type "qwen3_moe", e.g. Qwen/Qwen3-30B-A3B, Qwen/Qwen3-Coder-30B-A3B-Instruct).
        # Must come before the Qwen3 dense branch. Qwen3-Next / -VL / -Omni are different
        # architectures and deliberately do not match.
        apply_tilegym_kernel_to_qwen3_moe(
            rope=True, rms_norm=True, swiglu=True, attn=use_attn, moe=True, use_cutile=use_cutile
        )
    elif "qwen3" in model_name:
        # Qwen3 dense (model_type "qwen3", e.g. Qwen/Qwen3-8B). Must come after the
        # Qwen3.5 / Qwen3.8 branch above and before the generic "qwen" (Qwen2) branch.
        apply_tilegym_kernel_to_qwen3_dense(rope=True, rms_norm=True, swiglu=True, attn=use_attn, use_cutile=use_cutile)
    elif "qwen" in model_name:
        apply_tilegym_kernel_to_qwen2(rope=True, rms_norm=True, swiglu=True, attn=use_attn, use_cutile=use_cutile)
    elif "gemma-3" in model_name or "gemma3" in model_name:
        apply_tilegym_kernel_to_gemma3(rope=True, rms_norm=True, mlp=True, attn=use_attn, use_cutile=use_cutile)
    elif "gemma" in model_name:
        print(f"Warning: Gemma variant {model_id} is not supported in tilegym patch. No optimizations will be applied.")
    elif "phi-3" in model_name or "phi3" in model_name:
        apply_tilegym_kernel_to_phi3(rope=True, rms_norm=True, swiglu=True, attn=use_attn, use_cutile=use_cutile)
    elif "olmoe" in model_name:
        apply_tilegym_kernel_to_olmoe(rope=True, rms_norm=True, attn=use_attn, moe=True, use_cutile=use_cutile)
    elif "olmo-3" in model_name or "olmo3" in model_name:
        apply_tilegym_kernel_to_olmo3(rope=True, rms_norm=True, swiglu=True, attn=use_attn, use_cutile=use_cutile)
    elif "lfm2" in model_name and ("moe" in model_name or "a1b" in model_name):
        # LFM2-MoE checkpoints (e.g. LiquidAI/LFM2-8B-A1B). The dense LFM2 family is
        # not supported, so only match the MoE variants (…moe / …A1B).
        apply_tilegym_kernel_to_lfm2_moe(rope=True, rms_norm=True, attn=use_attn, moe=True, use_cutile=use_cutile)
    else:
        print(f"Warning: Model {model_id} is not supported in tilegym patch. No optimizations will be applied.")
