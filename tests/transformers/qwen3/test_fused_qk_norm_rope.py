# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Correctness tests for the Qwen3 fused per-head Q/K RMSNorm + RoPE cuTile kernel.

The wrapper is not a backend-dispatched op, so it is exercised directly against a pure-torch reference that
mirrors ``Qwen3Attention``'s stock semantics (``q_norm`` / ``k_norm`` over ``head_dim`` followed by
``apply_rotary_pos_emb``). Requires a CUDA device with cuTile; skipped otherwise.
"""

import pytest
import torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Qwen3 fused QK-norm+RoPE kernel requires CUDA/cuTile"
)

EPS = 1e-6

# (B, HQ, HK, S, D)
SHAPES = [
    (1, 16, 8, 128, 128),  # Qwen3 prefill (GQA 16/8, head_dim 128)
    (1, 16, 8, 1, 128),  # Qwen3 decode
    (4, 16, 8, 33, 128),  # batch > 1, odd sequence length
    (2, 6, 2, 5, 64),  # head counts that are not powers of 2
    (1, 4, 4, 7, 96),  # head_dim // 2 not a power of 2, HQ == HK
]


def _reference(q, k, q_weight, k_weight, cos, sin, eps=EPS):
    """float32 norm + rotate-half RoPE, rounded once to the storage dtype.

    The kernel upcasts to float32 and rounds once on store. HF's stock path rounds to the storage dtype
    between the norm, the weight multiply and the rotation, so in bf16/fp16 it is *less* accurate than the
    kernel; comparing against it would show spurious 1-2 ulp differences.
    """
    cos_f = cos.float().unsqueeze(1)
    sin_f = sin.float().unsqueeze(1)
    outs = []
    for x, weight in ((q, q_weight), (k, k_weight)):
        xf = x.float()
        xf = xf * torch.rsqrt((xf * xf).mean(-1, keepdim=True) + eps) * weight.float()
        x1, x2 = xf.chunk(2, dim=-1)
        outs.append((xf * cos_f + torch.cat((-x2, x1), dim=-1) * sin_f).to(x.dtype))
    return outs


def _make_inputs(B, HQ, HK, S, D, dtype, cos_batch=None, seed=0):
    torch.manual_seed(seed)
    device = torch.device("cuda")
    q = torch.randn(B, HQ, S, D, dtype=dtype, device=device)
    k = torch.randn(B, HK, S, D, dtype=dtype, device=device)
    q_weight = (1.0 + 0.5 * torch.randn(D, device=device)).to(dtype)
    k_weight = (1.0 + 0.5 * torch.randn(D, device=device)).to(dtype)
    # Real rotary tables: angle = position * inv_freq, duplicated across the two halves.
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, D, 2, device=device, dtype=torch.float32) / D))
    cos_bs = B if cos_batch is None else cos_batch
    positions = (
        torch.arange(S, device=device, dtype=torch.float32)[None, :]
        + 3.0 * torch.arange(cos_bs, device=device, dtype=torch.float32)[:, None]
    )
    angles = positions[..., None] * inv_freq
    emb = torch.cat((angles, angles), dim=-1)
    return q, k, q_weight, k_weight, emb.cos().to(dtype), emb.sin().to(dtype)


def _tolerances(dtype):
    if dtype == torch.float32:
        return dict(atol=1e-5, rtol=1e-5)
    return dict(atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("B, HQ, HK, S, D", SHAPES)
def test_op_matches_reference(B, HQ, HK, S, D, dtype):
    from tilegym.transformers.qwen3.kernels.fused_qk_norm_rope import fused_qk_norm_rope_cutile

    q, k, q_weight, k_weight, cos, sin = _make_inputs(B, HQ, HK, S, D, dtype)
    q_ref, k_ref = _reference(q, k, q_weight, k_weight, cos, sin)

    q_out, k_out = fused_qk_norm_rope_cutile(q, k, q_weight, k_weight, cos, sin, EPS)

    assert q_out is q and k_out is k, "kernel must operate in place and return its inputs"
    torch.testing.assert_close(q.float(), q_ref.float(), **_tolerances(dtype))
    torch.testing.assert_close(k.float(), k_ref.float(), **_tolerances(dtype))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_op_shared_cos_sin_batch(dtype):
    """cos/sin with a leading batch of 1 broadcast over the q/k batch."""
    from tilegym.transformers.qwen3.kernels.fused_qk_norm_rope import fused_qk_norm_rope_cutile

    q, k, q_weight, k_weight, cos, sin = _make_inputs(3, 16, 8, 17, 128, dtype, cos_batch=1)
    assert cos.shape[0] == 1
    q_ref, k_ref = _reference(q, k, q_weight, k_weight, cos, sin)

    fused_qk_norm_rope_cutile(q, k, q_weight, k_weight, cos, sin, EPS)

    torch.testing.assert_close(q.float(), q_ref.float(), **_tolerances(dtype))
    torch.testing.assert_close(k.float(), k_ref.float(), **_tolerances(dtype))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_op_arbitrary_cos_sin(dtype):
    """cos/sin whose two halves differ: the kernel must match ``x * cos + rotate_half(x) * sin`` in general.

    Real rotary tables repeat the same values in both halves; the kernel-inventory workloads use random ones.
    """
    from tilegym.transformers.qwen3.kernels.fused_qk_norm_rope import fused_qk_norm_rope_cutile

    B, HQ, HK, S, D = 2, 16, 8, 9, 128
    q, k, q_weight, k_weight, _, _ = _make_inputs(B, HQ, HK, S, D, dtype)
    torch.manual_seed(1)
    cos = torch.empty(B, S, D, device=q.device).uniform_(-1.0, 1.0).to(dtype)
    sin = torch.empty(B, S, D, device=q.device).uniform_(-1.0, 1.0).to(dtype)
    q_ref, k_ref = _reference(q, k, q_weight, k_weight, cos, sin)

    fused_qk_norm_rope_cutile(q, k, q_weight, k_weight, cos, sin, EPS)

    torch.testing.assert_close(q.float(), q_ref.float(), **_tolerances(dtype))
    torch.testing.assert_close(k.float(), k_ref.float(), **_tolerances(dtype))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_op_strided_model_layout(dtype):
    """The model passes ``proj(h).view(B, S, H, D).transpose(1, 2)``: a non-contiguous view, updated in place."""
    from tilegym.transformers.qwen3.kernels.fused_qk_norm_rope import fused_qk_norm_rope_cutile

    B, HQ, HK, S, D = 2, 16, 8, 19, 128
    q, k, q_weight, k_weight, cos, sin = _make_inputs(B, HQ, HK, S, D, dtype)
    q_base = q.transpose(1, 2).contiguous()  # (B, S, HQ, D), as a projection output would be laid out
    k_base = k.transpose(1, 2).contiguous()
    q_view = q_base.transpose(1, 2)
    k_view = k_base.transpose(1, 2)
    assert not q_view.is_contiguous() and not k_view.is_contiguous()
    q_ref, k_ref = _reference(q, k, q_weight, k_weight, cos, sin)

    fused_qk_norm_rope_cutile(q_view, k_view, q_weight, k_weight, cos, sin, EPS)

    torch.testing.assert_close(q_base.transpose(1, 2).float(), q_ref.float(), **_tolerances(dtype))
    torch.testing.assert_close(k_base.transpose(1, 2).float(), k_ref.float(), **_tolerances(dtype))


def test_op_matches_separate_norm_then_rope_in_storage_dtype():
    """Against HF's stock rounding order in bf16 (norm in fp32 -> bf16, weight and RoPE in bf16)."""
    from tilegym.transformers.qwen3.kernels.fused_qk_norm_rope import fused_qk_norm_rope_cutile

    dtype = torch.bfloat16
    q, k, q_weight, k_weight, cos, sin = _make_inputs(1, 16, 8, 64, 128, dtype)

    def hf_path(x, weight):
        xf = x.float()
        normed = weight * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS)).to(dtype)
        x1, x2 = normed.chunk(2, dim=-1)
        return normed * cos.unsqueeze(1) + torch.cat((-x2, x1), dim=-1) * sin.unsqueeze(1)

    q_hf, k_hf = hf_path(q, q_weight), hf_path(k, k_weight)

    fused_qk_norm_rope_cutile(q, k, q_weight, k_weight, cos, sin, EPS)

    # Looser: the stock path accumulates several bf16 roundings, the kernel one.
    torch.testing.assert_close(q.float(), q_hf.float(), atol=5e-2, rtol=5e-2)
    torch.testing.assert_close(k.float(), k_hf.float(), atol=5e-2, rtol=5e-2)


def test_op_rejects_partial_rope():
    from tilegym.transformers.qwen3.kernels.fused_qk_norm_rope import fused_qk_norm_rope_cutile

    q, k, q_weight, k_weight, cos, sin = _make_inputs(1, 4, 2, 3, 64, torch.float32)
    with pytest.raises(ValueError, match="full RoPE"):
        fused_qk_norm_rope_cutile(q, k, q_weight, k_weight, cos[..., :32], sin[..., :32], EPS)
