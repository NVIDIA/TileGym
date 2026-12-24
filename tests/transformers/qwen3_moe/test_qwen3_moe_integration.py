# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Qwen3 MoE integration tests on a tiny randomly initialized model.

The CPU tests swap `fused_moe` for a PyTorch reference and check the wiring
against stock HF. The CUDA tests run the real kernels end to end.
"""

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen3MoeConfig
from transformers import Qwen3MoeForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3_moe import modeling_qwen3_moe

from tilegym import set_backend
from tilegym.backend import get_current_backend
from tilegym.transformers import apply_tilegym_kernel_to_qwen3_moe
from tilegym.transformers.qwen3_moe import modeling_qwen3_moe as tilegym_qwen3_moe

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


@pytest.fixture(autouse=True)
def restore_transformers(monkeypatch):
    """The patch mutates module globals; put the stock classes back after each test."""
    for name in ("apply_rotary_pos_emb", "Qwen3MoeRMSNorm", "Qwen3MoeMLP", "Qwen3MoeSparseMoeBlock"):
        monkeypatch.setattr(modeling_qwen3_moe, name, getattr(modeling_qwen3_moe, name))
    sdpa, backend = ALL_ATTENTION_FUNCTIONS["sdpa"], get_current_backend()
    yield
    ALL_ATTENTION_FUNCTIONS["sdpa"] = sdpa
    set_backend(backend)


def _config(norm_topk_prob=True, num_experts=8, top_k=2):
    return Qwen3MoeConfig(
        vocab_size=1000,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=128,  # != hidden_size / num_attention_heads, as in Qwen3-30B-A3B
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        norm_topk_prob=norm_topk_prob,
        mlp_only_layers=[0],  # layer 0 dense, layers 1-2 MoE
        max_position_embeddings=512,
    )


def _stock_model(config, dtype=torch.float32, device="cpu"):
    torch.manual_seed(0)
    return Qwen3MoeForCausalLM(config).eval().to(device=device, dtype=dtype)


def _patched_copy(stock, dtype=torch.float32, device="cpu", **patch_kwargs):
    apply_tilegym_kernel_to_qwen3_moe(use_cutile=True, **patch_kwargs)
    model = Qwen3MoeForCausalLM(stock.config).eval().to(device=device, dtype=dtype)
    model.load_state_dict(stock.state_dict(), strict=True)
    return model


def _fused_moe_reference(hidden_states, w1, w2, topk_weights, topk_ids):
    out = torch.zeros_like(hidden_states)
    for slot in range(topk_ids.shape[1]):
        ids = topk_ids[:, slot].long()
        gate, up = torch.einsum("mk,mnk->mn", hidden_states, w1[ids]).chunk(2, dim=-1)
        out += torch.einsum("mk,mnk->mn", F.silu(gate) * up, w2[ids]) * topk_weights[:, slot, None]
    return out


@pytest.mark.parametrize("norm_topk_prob", [True, False])
@pytest.mark.parametrize("num_experts, top_k", [(8, 2), (128, 8)])
def test_moe_wiring_matches_hf(monkeypatch, norm_topk_prob, num_experts, top_k):
    monkeypatch.setattr(tilegym_qwen3_moe, "fused_moe", _fused_moe_reference)
    stock = _stock_model(_config(norm_topk_prob, num_experts, top_k))
    ids = torch.randint(0, 1000, (2, 24))
    with torch.no_grad():
        expected = stock(ids, output_router_logits=True)
        patched = _patched_copy(stock, rope=False, rms_norm=False, swiglu=False, attn=False)
        actual = patched(ids, output_router_logits=True)

    blocks = [type(layer.mlp).__name__ for layer in patched.model.layers]
    assert blocks == ["Qwen3MoeMLP"] + ["Qwen3MoeSparseMoeBlockTileGym"] * 2
    torch.testing.assert_close(actual.logits, expected.logits, atol=1e-5, rtol=1e-5)
    assert len(actual.router_logits) == len(expected.router_logits) == 2
    for a, e in zip(actual.router_logits, expected.router_logits):
        torch.testing.assert_close(a, e, atol=1e-5, rtol=1e-5)


def test_attention_is_opt_in():
    stock_sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]
    apply_tilegym_kernel_to_qwen3_moe(use_cutile=True)
    assert ALL_ATTENTION_FUNCTIONS["sdpa"] is stock_sdpa
    apply_tilegym_kernel_to_qwen3_moe(attn=True, use_cutile=True)
    assert ALL_ATTENTION_FUNCTIONS["sdpa"] is not stock_sdpa


def _padded_logits(model, device="cpu", prefill=48, decode=4):
    """Left-padded batch of two prompts, prefill then cached decode. Returns logits of real tokens only."""
    generator = torch.Generator().manual_seed(1)
    ids = torch.randint(0, 1000, (2, prefill + decode), generator=generator).to(device)
    mask = torch.ones_like(ids)
    mask[0, : prefill // 2] = 0  # first prompt is half as long
    position_ids = (mask.cumsum(-1) - 1).clamp_min(0)
    with torch.no_grad():
        out = model(ids[:, :prefill], attention_mask=mask[:, :prefill], position_ids=position_ids[:, :prefill])
        logits = [out.logits]
        for t in range(prefill, prefill + decode):
            out = model(
                ids[:, t : t + 1],
                attention_mask=mask[:, : t + 1],
                position_ids=position_ids[:, t : t + 1],
                past_key_values=out.past_key_values,
            )
            logits.append(out.logits)
    return torch.cat(logits, dim=1)[mask.bool()].float()


def test_padded_batch_matches_hf(monkeypatch):
    """The default patch must respect attention_mask (#191)."""
    monkeypatch.setattr(tilegym_qwen3_moe, "fused_moe", _fused_moe_reference)
    stock = _stock_model(_config())
    expected = _padded_logits(stock)
    actual = _padded_logits(_patched_copy(stock, rope=False, rms_norm=False, swiglu=False))
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_patch_replaces_every_component():
    stock = _stock_model(_config())
    patched = _patched_copy(stock)
    layer = patched.model.layers[0]
    for module in (layer.self_attn.q_norm, layer.input_layernorm, layer.mlp, patched.model.norm):
        assert type(module).__module__.startswith("tilegym.")
    assert patched.state_dict().keys() == stock.state_dict().keys()


def test_non_silu_experts_are_rejected():
    config = _config()
    config.hidden_act = "gelu"
    with pytest.raises(ValueError, match="SiLU"):
        tilegym_qwen3_moe.Qwen3MoeSparseMoeBlockTileGym(config)


@requires_cuda
@pytest.mark.parametrize("norm_topk_prob", [True, False])
@pytest.mark.parametrize("num_experts, top_k", [(8, 2), (128, 8)])
def test_moe_block_matches_hf_cuda(norm_topk_prob, num_experts, top_k):
    """Same input to both blocks, so routing is identical and only fused_moe differs."""
    config = _config(norm_topk_prob, num_experts, top_k)
    stock = _stock_model(config, torch.bfloat16, "cuda").model.layers[1].mlp
    set_backend("cutile")
    block = tilegym_qwen3_moe.Qwen3MoeSparseMoeBlockTileGym(config).to("cuda", torch.bfloat16)
    block.load_state_dict(stock.state_dict(), strict=True)
    for batch, seq in ((1, 1), (2, 300)):
        x = torch.randn(batch, seq, config.hidden_size, device="cuda", dtype=torch.bfloat16)
        _assert_moe_close(stock, block, x)


@torch.no_grad()
def _assert_moe_close(stock, block, x):
    expected, actual = stock(x).float(), block(x).float()
    assert torch.isfinite(actual).all()
    error = actual - expected
    relative_error = error.norm() / expected.norm().clamp_min(1e-12)
    token_error = error.norm(dim=-1) / expected.norm(dim=-1).clamp_min(1e-12)
    assert relative_error < 2e-2, f"shape {tuple(x.shape)}: relative error {relative_error.item():.2e}"
    assert token_error.max() < 3e-2, f"shape {tuple(x.shape)}: max token error {token_error.max().item():.2e}"


@requires_cuda
def test_qwen3_30b_expert_dimensions_cuda():
    """Exercise real checkpoint expert dimensions without downloading its 48 layers."""
    config = Qwen3MoeConfig(
        hidden_size=2048,
        moe_intermediate_size=768,
        num_experts=128,
        num_experts_per_tok=8,
        norm_topk_prob=True,
        hidden_act="silu",
    )
    config._experts_implementation = "eager"  # correctness oracle, not the benchmark baseline
    torch.manual_seed(0)
    set_backend("cutile")
    with torch.device("cuda"):
        stock = modeling_qwen3_moe.Qwen3MoeSparseMoeBlock(config).to(dtype=torch.bfloat16)
        block = tilegym_qwen3_moe.Qwen3MoeSparseMoeBlockTileGym(config).to(dtype=torch.bfloat16)

    # Standalone HF modules have not gone through PreTrainedModel._init_weights.
    with torch.no_grad():
        for param in stock.parameters():
            param.normal_(mean=0.0, std=0.02)
    stock.eval()
    block.eval()
    block.load_state_dict(stock.state_dict(), strict=True)
    # Decode, sparse prefill and larger prefill; all use the real top-8 router.
    for seq in (1, 33, 600):
        x = torch.randn(1, seq, config.hidden_size, device="cuda", dtype=torch.bfloat16)
        _assert_moe_close(stock, block, x)


@requires_cuda
def test_prefill_and_decode_logits_match_hf_cuda():
    """Every kernel patched, including opt-in attention. Both bf16 models are scored against stock HF in fp32."""
    config, prefill = _config(), 60
    config._attn_implementation = "sdpa"
    ids = torch.randint(0, 1000, (1, 64), device="cuda")

    @torch.no_grad()
    def run(model):
        out = model(ids[:, :prefill], use_cache=True)
        logits = [out.logits]
        for t in range(prefill, ids.shape[1]):
            out = model(ids[:, t : t + 1], past_key_values=out.past_key_values, use_cache=True)
            logits.append(out.logits)
        return torch.cat(logits, dim=1).float()

    stock = _stock_model(config, device="cuda")
    truth = run(stock)
    hf_error = (run(stock.to(torch.bfloat16)) - truth).norm() / truth.norm()
    patched = _patched_copy(stock, torch.bfloat16, "cuda", attn=True)
    tilegym_error = (run(patched) - truth).norm() / truth.norm()
    assert tilegym_error < 2 * hf_error + 1e-3, f"TileGym {tilegym_error.item():.2e}, HF bf16 {hf_error.item():.2e}"


@requires_cuda
def test_padded_batch_matches_hf_cuda():
    """Default configuration with the real kernels on a left-padded batch (#191)."""
    stock = _stock_model(_config(), device="cuda")
    truth = _padded_logits(stock, "cuda")
    hf_error = (_padded_logits(stock.to(torch.bfloat16), "cuda") - truth).norm() / truth.norm()
    patched = _patched_copy(stock, torch.bfloat16, "cuda")
    tilegym_error = (_padded_logits(patched, "cuda") - truth).norm() / truth.norm()
    assert tilegym_error < 2 * hf_error + 1e-3, f"TileGym {tilegym_error.item():.2e}, HF bf16 {hf_error.item():.2e}"
