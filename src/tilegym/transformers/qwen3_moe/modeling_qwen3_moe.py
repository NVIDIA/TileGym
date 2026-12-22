# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""TileGym replacement modules for `transformers.models.qwen3_moe.modeling_qwen3_moe`.

Only the sparse MoE block is replaced here; RoPE / RMSNorm / dense SwiGLU MLP /
attention are patched by `apply_tilegym_kernel_to_qwen3_moe`.

Weight layout: HF stores `experts.gate_up_proj` as ``(E, 2*I, H)`` with the gate
rows first and `experts.down_proj` as ``(E, H, I)``. This is exactly what
`fused_moe` expects for ``w1`` and ``w2``, so the parameters are passed through
without a merge or reorder.
"""

import torch
from torch import nn

from tilegym.ops import fused_moe


class Qwen3MoeSparseMoeBlockTileGym(nn.Module):
    """Inference-only replacement for ``Qwen3MoeSparseMoeBlock`` that runs the
    experts through TileGym's ``fused_moe``.

    ``self.experts`` and ``self.gate`` are the stock HF modules, so checkpoint
    keys are unchanged. The router is called as a module rather than inlined:
    HF collects ``output_router_logits`` through a forward hook on
    ``Qwen3MoeTopKRouter``, and the router also applies ``norm_topk_prob``.
    """

    def __init__(self, config):
        super().__init__()
        from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeExperts
        from transformers.models.qwen3_moe.modeling_qwen3_moe import Qwen3MoeTopKRouter

        if config.hidden_act not in ("silu", "swish"):
            raise ValueError(f"fused_moe only supports SiLU experts, got hidden_act={config.hidden_act!r}.")

        self.experts = Qwen3MoeExperts(config)
        self.gate = Qwen3MoeTopKRouter(config)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        hidden_flat = hidden_states.reshape(-1, hidden_states.shape[-1]).contiguous()
        _, topk_weights, topk_ids = self.gate(hidden_flat)
        out = fused_moe(
            hidden_flat,
            w1=self.experts.gate_up_proj,
            w2=self.experts.down_proj,
            topk_weights=topk_weights,
            topk_ids=topk_ids.to(torch.int32),
        )
        return out.to(hidden_states.dtype).view(hidden_states.shape)
