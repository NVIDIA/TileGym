# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Qwen3 (dense) specific cuTile kernel wrappers and patched attention forward."""

import torch

from tilegym.transformers.qwen3.kernels.fused_qk_norm_rope import fused_qk_norm_rope_cutile


def _attention_forward_tilegym(
    self,
    hidden_states: torch.Tensor,
    position_embeddings: tuple,
    attention_mask=None,
    past_key_values=None,
    **kwargs,
):
    """Patched Qwen3Attention.forward with fused per-head Q/K RMSNorm + RoPE.

    Identical to the upstream forward except that ``q_norm``, ``k_norm`` and ``apply_rotary_pos_emb``
    (three kernel launches) are replaced by one in-place fused kernel. ``q_norm`` / ``k_norm`` are kept
    as modules so checkpoints load unchanged; only their weight and epsilon are read here.
    """
    from transformers.models.qwen3.modeling_qwen3 import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen3.modeling_qwen3 import eager_attention_forward

    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, self.head_dim)

    query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

    cos, sin = position_embeddings
    # HF's Qwen3RMSNorm stores ``variance_epsilon``; TileGym's RMSNorm module stores ``eps``.
    qk_norm_eps = getattr(self.q_norm, "variance_epsilon", getattr(self.q_norm, "eps", 1e-6))
    query_states, key_states = fused_qk_norm_rope_cutile(
        query_states,
        key_states,
        self.q_norm.weight,
        self.k_norm.weight,
        cos,
        sin,
        qk_norm_eps,
    )

    if past_key_values is not None:
        key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)

    attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(
        self.config._attn_implementation, eager_attention_forward
    )

    attn_output, attn_weights = attention_interface(
        self,
        query_states,
        key_states,
        value_states,
        attention_mask,
        dropout=0.0 if not self.training else self.attention_dropout,
        scaling=self.scaling,
        sliding_window=self.sliding_window,
        **kwargs,
    )

    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = self.o_proj(attn_output)
    return attn_output, attn_weights
