# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Qwen3 dense integration tests for the fused Q/K RMSNorm + RoPE path, on a tiny randomly initialized model.

The CPU tests swap the fused kernel for a PyTorch reference and check the patched attention forward
against stock HF. The CUDA tests run the real kernels end to end.
"""

import pytest
import torch
from transformers import Qwen3Config
from transformers import Qwen3ForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen3 import modeling_qwen3

from tilegym import set_backend
from tilegym.backend import get_current_backend
from tilegym.transformers import apply_tilegym_kernel_to_qwen3_dense
from tilegym.transformers.qwen3 import modeling_qwen3 as tilegym_qwen3

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA GPU required")


@pytest.fixture(autouse=True)
def restore_transformers(monkeypatch):
    """The patch mutates module globals and Qwen3Attention.forward; put the stock ones back after each test."""
    for name in ("apply_rotary_pos_emb", "Qwen3RMSNorm", "Qwen3MLP"):
        monkeypatch.setattr(modeling_qwen3, name, getattr(modeling_qwen3, name))
    monkeypatch.setattr(modeling_qwen3.Qwen3Attention, "forward", modeling_qwen3.Qwen3Attention.forward)
    sdpa, backend = ALL_ATTENTION_FUNCTIONS["sdpa"], get_current_backend()
    yield
    ALL_ATTENTION_FUNCTIONS["sdpa"] = sdpa
    set_backend(backend)


def _config():
    return Qwen3Config(
        vocab_size=1000,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,  # GQA: HQ != HK
        head_dim=128,  # != hidden_size / num_attention_heads, as in Qwen3-0.6B
        max_position_embeddings=512,
    )


def _stock_model(config, dtype=torch.float32, device="cpu"):
    torch.manual_seed(0)
    model = Qwen3ForCausalLM(config).eval()
    with torch.no_grad():  # RMSNorm weights initialize to 1; make q_norm / k_norm matter
        for layer in model.model.layers:
            layer.self_attn.q_norm.weight.normal_(1.0, 0.3)
            layer.self_attn.k_norm.weight.normal_(1.0, 0.3)
    return model.to(device=device, dtype=dtype)


def _patched_copy(stock, dtype=torch.float32, device="cpu", **patch_kwargs):
    apply_tilegym_kernel_to_qwen3_dense(use_cutile=True, **patch_kwargs)
    model = Qwen3ForCausalLM(stock.config).eval().to(device=device, dtype=dtype)
    model.load_state_dict(stock.state_dict(), strict=True)
    return model


def _fused_reference(q, k, q_weight, k_weight, cos, sin, eps):
    """PyTorch stand-in for fused_qk_norm_rope_cutile: per-head RMSNorm, then rotate-half RoPE."""

    def norm_then_rotate(x, weight):
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * weight.float()
        x1, x2 = xf.chunk(2, dim=-1)
        return (xf * cos.float().unsqueeze(1) + torch.cat((-x2, x1), dim=-1) * sin.float().unsqueeze(1)).to(x.dtype)

    return norm_then_rotate(q, q_weight), norm_then_rotate(k, k_weight)


@torch.no_grad()
def _prefill_then_decode_logits(model, ids, prefill):
    out = model(ids[:, :prefill], use_cache=True)
    logits = [out.logits]
    for t in range(prefill, ids.shape[1]):
        out = model(ids[:, t : t + 1], past_key_values=out.past_key_values, use_cache=True)
        logits.append(out.logits)
    return torch.cat(logits, dim=1).float()


def _padded_logits(model, device="cpu", prefill=48, decode=4):
    """Left-padded batch of two prompts, prefill then cached decode. Returns logits of real tokens only.

    The two rows have different position ids, so cos / sin carry a real batch dimension.
    """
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


def test_fused_forward_wiring_matches_hf(monkeypatch):
    """Only the fused attention forward is patched; prefill and cached decode must reproduce stock HF."""
    calls = []

    def counting_reference(*args):
        calls.append(args[0].shape)
        return _fused_reference(*args)

    monkeypatch.setattr(tilegym_qwen3, "fused_qk_norm_rope_cutile", counting_reference)
    stock = _stock_model(_config())
    ids = torch.randint(0, 1000, (2, 28))
    expected = _prefill_then_decode_logits(stock, ids, prefill=24)
    patched = _patched_copy(stock, rope=False, rms_norm=False, swiglu=False, attn=False)
    actual = _prefill_then_decode_logits(patched, ids, prefill=24)

    assert modeling_qwen3.Qwen3Attention.forward is tilegym_qwen3._attention_forward_tilegym
    assert len(calls) == 3 * (1 + 4)  # every layer, on the prefill and on each of the 4 decode steps
    assert calls[0] == (2, 4, 24, 128) and calls[-1] == (2, 4, 1, 128)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_padded_batch_matches_hf(monkeypatch):
    """Per-row position ids and an attention mask (#191) go through the fused forward unchanged."""
    monkeypatch.setattr(tilegym_qwen3, "fused_qk_norm_rope_cutile", _fused_reference)
    stock = _stock_model(_config())
    expected = _padded_logits(stock)
    actual = _padded_logits(_patched_copy(stock, rope=False, rms_norm=False, swiglu=False, attn=False))
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_fused_forward_reads_eps_from_either_rms_norm_class(monkeypatch):
    """q_norm may be HF's Qwen3RMSNorm (variance_epsilon) or TileGym's RMSNorm module (eps)."""
    seen = []

    def recording_reference(*args):
        seen.append(args[-1])
        return _fused_reference(*args)

    monkeypatch.setattr(tilegym_qwen3, "fused_qk_norm_rope_cutile", recording_reference)
    config = _config()
    config.rms_norm_eps = 3e-5
    stock = _stock_model(config)
    ids = torch.randint(0, 1000, (1, 8))
    with torch.no_grad():
        _patched_copy(stock, rope=False, rms_norm=False, swiglu=False, attn=False)(ids)
    assert seen and all(eps == pytest.approx(3e-5) for eps in seen)


def test_fused_forward_is_gated_by_flag_and_backend():
    stock_forward = modeling_qwen3.Qwen3Attention.forward
    apply_tilegym_kernel_to_qwen3_dense(use_cutile=True, fused_qk_norm_rope=False, attn=False)
    assert modeling_qwen3.Qwen3Attention.forward is stock_forward
    apply_tilegym_kernel_to_qwen3_dense(use_cutile=False, attn=False)
    assert modeling_qwen3.Qwen3Attention.forward is stock_forward
    apply_tilegym_kernel_to_qwen3_dense(use_cutile=True, attn=False)
    assert modeling_qwen3.Qwen3Attention.forward is tilegym_qwen3._attention_forward_tilegym


def test_patch_keeps_checkpoint_layout():
    stock = _stock_model(_config())
    patched = _patched_copy(stock, attn=False)
    attn = patched.model.layers[0].self_attn
    assert type(attn.q_norm).__module__.startswith("tilegym.")  # still a module, so its weight still loads
    assert patched.state_dict().keys() == stock.state_dict().keys()
    torch.testing.assert_close(attn.q_norm.weight, stock.model.layers[0].self_attn.q_norm.weight)


@requires_cuda
@pytest.mark.parametrize("fused", [True, False])
def test_prefill_and_decode_logits_match_hf_cuda(fused):
    """Every kernel patched. Both bf16 models are scored against stock HF in fp32."""
    config = _config()
    config._attn_implementation = "sdpa"
    ids = torch.randint(0, 1000, (1, 64), device="cuda")

    stock = _stock_model(config, device="cuda")
    truth = _prefill_then_decode_logits(stock, ids, prefill=60)
    hf_error = (_prefill_then_decode_logits(stock.to(torch.bfloat16), ids, prefill=60) - truth).norm() / truth.norm()
    patched = _patched_copy(stock, torch.bfloat16, "cuda", fused_qk_norm_rope=fused)
    tilegym_error = (_prefill_then_decode_logits(patched, ids, prefill=60) - truth).norm() / truth.norm()
    assert tilegym_error < 2 * hf_error + 1e-3, f"TileGym {tilegym_error.item():.2e}, HF bf16 {hf_error.item():.2e}"


@requires_cuda
def test_padded_batch_matches_hf_cuda():
    """Real fused kernel on a left-padded batch: per-row cos / sin, with stock (mask-respecting) attention."""
    stock = _stock_model(_config(), device="cuda")
    truth = _padded_logits(stock, "cuda")
    hf_error = (_padded_logits(stock.to(torch.bfloat16), "cuda") - truth).norm() / truth.norm()
    patched = _patched_copy(stock, torch.bfloat16, "cuda", attn=False)
    tilegym_error = (_padded_logits(patched, "cuda") - truth).norm() / truth.norm()
    assert tilegym_error < 2 * hf_error + 1e-3, f"TileGym {tilegym_error.item():.2e}, HF bf16 {hf_error.item():.2e}"
