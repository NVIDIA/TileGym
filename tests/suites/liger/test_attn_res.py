# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

import gc

import pytest
import torch

import tilegym
from tests import common
from tilegym.suites.liger.ops import attn_res


def _reference_attn_res(V, w_query, w_norm, eps=1e-6):
    # fp32 inputs use a float64 reference so cuBLAS cannot lower the einsums to reduced precision (e.g. TF32).
    acc = torch.float64 if V.dtype == torch.float32 else torch.float32
    V_acc = V.to(acc)
    rms = torch.sqrt(V_acc.square().mean(dim=-1, keepdim=True) + eps)
    K = (V_acc / rms).to(V.dtype) * w_norm
    scores = torch.einsum("d,nbtd->nbt", w_query.to(acc), K.to(acc))
    alpha = scores.softmax(dim=0)
    return torch.einsum("nbt,nbtd->btd", alpha, V_acc).to(V.dtype)


class Test_Liger_AttnRes(common.PyTestCase):
    _backends = ["cutile"]
    _perf_backends = _backends + ["pytorch"]

    @pytest.mark.parametrize(
        "shape",
        [
            (4, 2, 64, 4096),
            (8, 2, 64, 4096),
            (4, 2, 64, 8192),
            (3, 5, 37, 123),
            # More blocks than the former 32-block ceiling: tile kernels, then per-block kernels.
            (40, 1, 32, 128),
            (40, 1, 8, 4096),
        ],
    )
    @pytest.mark.parametrize(
        "dtype, atol, rtol",
        [
            (torch.float32, 1e-4, 1e-5),
            (torch.float16, 1e-2, 1e-3),
            (torch.bfloat16, 1e-1, 1e-2),
        ],
    )
    @pytest.mark.parametrize("backend", _backends)
    def test_op(self, shape, dtype, atol, rtol, backend):
        try:
            tilegym.set_backend(backend)
        except Exception as e:
            pytest.skip(f"Backend is not supported: {e}")

        self.setUp()

        V = torch.randn(shape, device="cuda", dtype=dtype)
        w_query = torch.randn(shape[-1], device="cuda", dtype=dtype) * 0.02
        w_norm = (1 + 0.1 * torch.randn(shape[-1], device="cuda")).to(dtype)

        self.assertCorrectness(
            lambda: attn_res(V, w_query, w_norm),
            lambda: _reference_attn_res(V, w_query, w_norm),
            kwargs={},
            atol=atol,
            rtol=rtol,
        )

    @pytest.mark.parametrize(
        "shape",
        [
            (4, 2, 64, 4096),
            (8, 2, 64, 4096),
            (3, 5, 37, 123),
            # More blocks than the former 32-block ceiling: tile kernels, then per-block kernels.
            (40, 1, 32, 128),
            (40, 1, 8, 4096),
        ],
    )
    @pytest.mark.parametrize(
        "dtype, atol, rtol, w_tol",
        [
            (torch.float32, 1e-3, 1e-4, 1e-5),
            (torch.float16, 5e-2, 5e-3, 5e-3),
            (torch.bfloat16, 2e-1, 2e-2, 3e-2),
        ],
    )
    @pytest.mark.parametrize("backend", _backends)
    def test_op_backward(self, shape, dtype, atol, rtol, w_tol, backend):
        try:
            tilegym.set_backend(backend)
        except Exception as e:
            pytest.skip(f"Backend is not supported: {e}")

        self.setUp()

        V = torch.randn(shape, device="cuda", dtype=dtype)
        w_query = torch.randn(shape[-1], device="cuda", dtype=dtype) * 0.02
        w_norm = (1 + 0.1 * torch.randn(shape[-1], device="cuda")).to(dtype)
        dout = torch.randn(shape[1:], device="cuda", dtype=dtype)

        actual_args = [x.detach().clone().requires_grad_(True) for x in (V, w_query, w_norm)]
        expected_args = [x.detach().clone().requires_grad_(True) for x in (V, w_query, w_norm)]
        attn_res(*actual_args).backward(dout)
        _reference_attn_res(*expected_args).backward(dout)

        torch.testing.assert_close(actual_args[0].grad, expected_args[0].grad, atol=atol, rtol=rtol)
        # Weight gradients sum over every token, so their scale is far from 1: bound the error relative to the
        # largest reference entry. w_tol is ~4x the measured error, which is set by rounding the result to dtype.
        for actual, expected in zip(actual_args[1:], expected_args[1:]):
            w_atol = w_tol * expected.grad.abs().max().item()
            torch.testing.assert_close(actual.grad, expected.grad, atol=w_atol, rtol=rtol)

    @pytest.mark.parametrize("backend", _backends)
    def test_op_invalid_inputs(self, backend):
        try:
            tilegym.set_backend(backend)
        except Exception as e:
            pytest.skip(f"Backend is not supported: {e}")

        self.setUp()

        w = torch.ones(64, device="cuda")
        with pytest.raises(ValueError, match="w_query must have shape"):
            attn_res(torch.randn(4, 2, 4, 64, device="cuda"), w[:32], w)
        with pytest.raises(ValueError, match="w_norm must have shape"):
            attn_res(torch.randn(4, 2, 4, 64, device="cuda"), w, w[:32])

    @pytest.mark.parametrize("backend", _backends)
    def test_op_large_offset(self, backend):
        # V and dV element offsets cross 2**31 here; 32-bit offset arithmetic would read and write the wrong rows.
        try:
            tilegym.set_backend(backend)
        except Exception as e:
            pytest.skip(f"Backend is not supported: {e}")

        self.setUp()

        n_blocks, n_tokens, hidden = 4, 140_000, 4096
        assert n_blocks * n_tokens * hidden > 2**31
        if torch.cuda.mem_get_info()[0] < 28 * 1024**3:
            pytest.skip("needs 28 GiB of free GPU memory")

        dtype = torch.bfloat16
        V = torch.randn(n_blocks, 1, n_tokens, hidden, device="cuda", dtype=dtype, requires_grad=True)
        w_query = torch.randn(hidden, device="cuda", dtype=dtype) * 0.02
        w_norm = (1 + 0.1 * torch.randn(hidden, device="cuda")).to(dtype)

        out = attn_res(V, w_query, w_norm)
        out.sum().backward()

        # Tokens are independent, so check slices from both ends against the reference.
        for tokens in (slice(0, 256), slice(n_tokens - 256, n_tokens)):
            V_ref = V.detach()[:, :, tokens].clone().requires_grad_(True)
            ref = _reference_attn_res(V_ref, w_query, w_norm)
            ref.sum().backward()
            torch.testing.assert_close(out[:, tokens], ref, atol=1e-1, rtol=1e-2)
            torch.testing.assert_close(V.grad[:, :, tokens], V_ref.grad, atol=2e-1, rtol=2e-2)

    @pytest.mark.parametrize("seq_len", [1024, 2048, 4096, 8192])
    @pytest.mark.parametrize("operation", ["forward", "backward", "full"])
    @pytest.mark.parametrize("framework", _perf_backends)
    def test_perf(self, seq_len, operation, framework, record_property):
        self.setUp()
        if framework in self._backends:
            if tilegym.is_backend_available(framework):
                tilegym.set_backend(framework)
            else:
                pytest.skip(f"Backend {framework} is not available")

        shape = (8, 1, seq_len, 4096)
        dtype = torch.bfloat16
        V = torch.randn(shape, device="cuda", dtype=dtype, requires_grad=True)
        w_query = torch.randn(shape[-1], device="cuda", dtype=dtype) * 0.02
        w_norm = torch.ones(shape[-1], device="cuda", dtype=dtype)

        if framework in self._backends:
            framework_fn = lambda: attn_res(V, w_query, w_norm)
        elif framework == "pytorch":
            framework_fn = lambda: _reference_attn_res(V, w_query, w_norm)
        else:
            pytest.skip(f"Backend {framework} is not supported")

        if framework != "pytorch":
            self.assertCorrectness(
                framework_fn,
                lambda: _reference_attn_res(V, w_query, w_norm),
                kwargs={},
                atol=1e-1,
                rtol=1e-2,
            )

        if operation == "full":

            def full_fn():
                output = framework_fn()
                output.backward(torch.randn_like(output))

            result = common.benchmark_framework(
                framework,
                full_fn,
                mode="forward",
                grad_to_none=[V],
            )
            result[framework]["full"] = result[framework].pop("forward")
        else:
            result = common.benchmark_framework(
                framework,
                framework_fn,
                mode=operation,
                grad_to_none=[V],
            )
        record_property("benchmark", result)

        del V, w_query, w_norm, framework_fn
        torch.cuda.empty_cache()
        gc.collect()
