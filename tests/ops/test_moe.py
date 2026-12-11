#!/usr/bin/env python3

# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

import pytest
import torch

import tilegym
from tilegym import set_backend
from tilegym.backend import is_backend_available
from tilegym.ops.moe_interface import fused_moe

from .. import common


class Test_MOE(common.PyTestCase):
    @staticmethod
    def reference(hidden_states, w1, w2, topk_weights, topk_ids):
        """
        Pure PyTorch reference implementation for MoE operation.
        This directly computes expert outputs and applies routing weights.
        """
        import torch.nn.functional as F

        device = hidden_states.device
        dtype = hidden_states.dtype
        num_tokens, hidden_size = hidden_states.shape
        n_experts, intermediate_size_x2, _ = w1.shape
        intermediate_size = intermediate_size_x2 // 2
        _, output_size, _ = w2.shape
        top_k = topk_ids.shape[1]

        # Split w1 into gate and up projections
        w1_gate = w1[:, :intermediate_size, :]  # [n_experts, intermediate_size, hidden_size]
        w1_up = w1[:, intermediate_size:, :]  # [n_experts, intermediate_size, hidden_size]

        # Create output tensor
        final_output = torch.zeros(num_tokens, output_size, dtype=dtype, device=device)

        # Process each token
        for token_idx in range(num_tokens):
            token_output = torch.zeros(output_size, dtype=dtype, device=device)

            # Process each selected expert for this token
            for k_idx in range(top_k):
                expert_idx = topk_ids[token_idx, k_idx].item()
                weight = topk_weights[token_idx, k_idx]

                # Gate and up projections
                gate_output = torch.matmul(hidden_states[token_idx], w1_gate[expert_idx].T)
                up_output = torch.matmul(hidden_states[token_idx], w1_up[expert_idx].T)

                # SiLU activation on gate, then multiply with up
                intermediate = F.silu(gate_output) * up_output

                # Down projection
                expert_output = torch.matmul(intermediate, w2[expert_idx].T)

                # Apply routing weight and accumulate
                token_output += expert_output * weight

            final_output[token_idx] = token_output

        return final_output

    _backends = ["cutile"]
    if is_backend_available("tilecpp"):
        _backends = _backends + ["tilecpp"]
    _perf_backends = _backends

    @pytest.mark.parametrize(
        "num_tokens, hidden_size, moe_intermediate_size, n_experts, top_k",
        [
            (16, 16, 16, 8, 4),
            (16, 80, 32, 8, 2),
            (16, 512, 256, 8, 2),
            (32, 1024, 512, 16, 4),
            (64, 1024, 512, 20, 8),
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
    @pytest.mark.parametrize("backend", _backends)
    def test_op(
        self,
        num_tokens,
        hidden_size,
        moe_intermediate_size,
        n_experts,
        top_k,
        dtype,
        backend,
        arch,
    ):
        """Test correctness of MoE kernel against pure PyTorch reference implementation."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        if not common.supports_fp8(arch) and dtype == torch.float8_e4m3fn:
            pytest.skip(f"float8 needs sm89 or later, got {arch}.")
        if backend == "cutile" and dtype == torch.float8_e4m3fn:
            pytest.skip("cutile haven't support it")

        try:
            set_backend(backend)
        except Exception as e:
            pytest.skip(f"Failed to set backend {backend}: {e}")

        self.setUp()

        device = "cuda"

        init_dtype = torch.float16 if dtype == torch.float8_e4m3fn else dtype
        hidden_states = torch.randn(num_tokens, hidden_size, dtype=init_dtype, device=device).normal_(0, 0.5)

        # Create expert weights: w1 for gate+up projection, w2 for down projection
        w1 = torch.randn(
            n_experts,
            moe_intermediate_size * 2,  # Concatenated gate and up weights
            hidden_size,
            dtype=init_dtype,
            device=device,
        ).normal_(0, 0.1)
        w2 = torch.randn(
            n_experts,
            hidden_size,
            moe_intermediate_size,
            dtype=init_dtype,
            device=device,
        ).normal_(0, 0.1)

        if dtype == torch.float8_e4m3fn:
            hidden_states_fp8 = hidden_states.to(torch.float8_e4m3fn)
            w1_fp8 = w1.to(torch.float8_e4m3fn)
            w2_fp8 = w2.to(torch.float8_e4m3fn)

            hidden_states = hidden_states_fp8.to(init_dtype) * 1.5
            w1 = w1_fp8.to(init_dtype) * 1.2
            w2 = w2_fp8.to(init_dtype) * 0.5

        # Create topk_ids and topk_weights
        topk_ids = torch.randint(0, n_experts, (num_tokens, top_k), dtype=torch.long, device=device)
        topk_weights = torch.softmax(torch.randn(num_tokens, top_k, device=device), dim=-1).to(init_dtype)

        # Place hidden_states in front of NaN-filled memory so reads past its last row are caught
        storage = torch.full(((num_tokens + 8) * hidden_size,), float("nan"), dtype=init_dtype, device=device)
        hidden_states = storage[: num_tokens * hidden_size].view(num_tokens, hidden_size).copy_(hidden_states)

        # Ensure all tensors are contiguous
        w1 = w1.contiguous()
        w2 = w2.contiguous()
        topk_weights = topk_weights.contiguous()
        topk_ids = topk_ids.contiguous()

        # Define wrapper for fused_moe

        def moe_wrapper(hidden_states, w1, w2, topk_weights, topk_ids):
            return fused_moe(
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
            )

        def moe_wrapper_fp8(hidden_states, w1, w2, topk_weights, topk_ids):
            return fused_moe(
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
            )

        # Set tolerances based on dtype
        if dtype == torch.float16:
            rtol, atol = 5e-2, 5e-2
        elif dtype == torch.bfloat16:
            rtol, atol = 1e-1, 1e-1
        elif dtype == torch.float8_e4m3fn:
            rtol, atol = 5e-1, 5e-1
        else:
            rtol, atol = 1e-2, 1e-2

        # Use assertCorrectness to compare the implementations
        self.assertCorrectness(
            moe_wrapper_fp8 if dtype == torch.float8_e4m3fn else moe_wrapper,
            self.reference,
            {
                "hidden_states": hidden_states,
                "w1": w1,
                "w2": w2,
                "topk_weights": topk_weights,
                "topk_ids": topk_ids,
            },
            rtol=rtol,
            atol=atol,
        )

    @pytest.mark.parametrize("hidden_size, intermediate_size", [(16, 16), (80, 32), (128, 128)])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("backend", _backends)
    def test_op_k_tail_keeps_tokens_independent(self, backend, dtype, hidden_size, intermediate_size):
        try:
            set_backend(backend)
        except Exception as e:
            pytest.skip(f"Failed to set backend {backend}: {e}")

        self.setUp()
        device = "cuda"
        hidden_states = torch.full((4, hidden_size), 0.125, dtype=dtype, device=device)
        hidden_states[1] = float("nan")
        w1 = torch.full((1, intermediate_size * 2, hidden_size), 0.03125, dtype=dtype, device=device)
        w2 = torch.full((1, hidden_size, intermediate_size), 0.03125, dtype=dtype, device=device)
        topk_weights = torch.ones(4, 1, dtype=dtype, device=device)
        topk_ids = torch.zeros(4, 1, dtype=torch.int64, device=device)

        actual = fused_moe(hidden_states, w1, w2, topk_weights, topk_ids)
        expected = self.reference(hidden_states, w1, w2, topk_weights, topk_ids)
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-2, equal_nan=True)

    _perf_call_types = ["e2e_fused"]

    @pytest.mark.parametrize(
        "num_tokens, hidden_size, moe_intermediate_size, n_experts, top_k",
        [
            # Small configurations
            (64, 512, 256, 8, 2),
            (128, 1024, 512, 16, 4),
            # DeepSeek V2 Lite-like medium configurations
            (256, 2048, 1408, 32, 6),
            (512, 2048, 1408, 64, 6),
            # Large configurations (kept commented for regular runs)
            # (1024, 4096, 2816, 64, 6),
            # (2048, 4096, 2816, 128, 8),
            # Very large configurations (commented out for regular testing)
            # (4096, 8192, 5632, 128, 8),
        ],
    )
    @pytest.mark.parametrize(
        "dtype",
        [
            torch.float16,
            # torch.bfloat16,
            # torch.float32,  # Commented out for performance (slower)
        ],
    )
    @pytest.mark.parametrize("call_type", _perf_call_types)
    @pytest.mark.parametrize("backend", _perf_backends)
    def test_perf(
        self,
        num_tokens,
        hidden_size,
        moe_intermediate_size,
        n_experts,
        top_k,
        dtype,
        backend,
        call_type,
        record_property,
    ):
        self.setUp()
        # Skip if CUDA not available
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        try:
            set_backend(backend)
        except Exception as e:
            pytest.skip(f"Failed to set backend {backend}: {e}")

        # Create mock data based on call type
        if call_type == "e2e_fused":
            # E2E fused MoE: test fused_moe
            hidden_states = (
                torch.randn(num_tokens, hidden_size, dtype=dtype, device="cuda").normal_(0, 0.5).contiguous()
            )
            w1 = (
                torch.randn(n_experts, moe_intermediate_size * 2, hidden_size, dtype=dtype, device="cuda")
                .normal_(0, 0.1)
                .contiguous()
            )
            w2 = (
                torch.randn(n_experts, hidden_size, moe_intermediate_size, dtype=dtype, device="cuda")
                .normal_(0, 0.1)
                .contiguous()
            )
            topk_ids = torch.randint(0, n_experts, (num_tokens, top_k), dtype=torch.long, device="cuda").contiguous()
            topk_weights = torch.softmax(torch.randn(num_tokens, top_k, device="cuda"), dim=-1).to(dtype).contiguous()

            def backend_fn():
                return fused_moe(hidden_states, w1, w2, topk_weights, topk_ids)

        # Run performance benchmark
        try:
            result = common.benchmark_framework(backend, backend_fn)
            record_property("benchmark", result)
        except Exception as e:
            pytest.fail(f"Performance benchmark failed for {backend} {call_type}: {e}")
