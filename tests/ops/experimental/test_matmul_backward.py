# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

import pytest
import torch

import tilegym

from ... import common


def _make_inputs(m, n, k, trans_a, trans_b, dtype, requires_grad_a=True, requires_grad_b=True):
    a_shape = (k, m) if trans_a else (m, k)
    b_shape = (n, k) if trans_b else (k, n)
    a = torch.randn(a_shape, device="cuda", dtype=dtype).requires_grad_(requires_grad_a)
    b = torch.randn(b_shape, device="cuda", dtype=dtype).requires_grad_(requires_grad_b)
    return a, b


def _reference_grads(a, b, trans_a, trans_b, dc):
    # fp32 torch reference for (dA, dB), in the layout a and b are stored in
    a_ref = a.detach().float().requires_grad_(a.requires_grad)
    b_ref = b.detach().float().requires_grad_(b.requires_grad)
    op_a = a_ref.t() if trans_a else a_ref
    op_b = b_ref.t() if trans_b else b_ref
    (op_a @ op_b).backward(dc.float())
    return a_ref.grad, b_ref.grad


class Test_MatmulBackward(common.PyTestCase):
    _backends = ["cutile"]

    def _check(self, m, n, k, trans_a, trans_b, dtype, static_persistent):
        a, b = _make_inputs(m, n, k, trans_a, trans_b, dtype)
        c = tilegym.ops.matmul(a, b, trans_a=trans_a, trans_b=trans_b, static_persistent=static_persistent)
        dc = torch.randn_like(c)
        c.backward(dc)
        # Compare against float64, not against torch in the same dtype: with randn inputs many
        # outputs come from cancellation, and torch's bf16/fp16 GEMM may reduce in lower
        # precision, so it is not an exact reference there.
        a64 = a.detach().double().requires_grad_(True)
        b64 = b.detach().double().requires_grad_(True)
        c64 = (a64.t() if trans_a else a64) @ (b64.t() if trans_b else b64)
        c64.backward(dc.double())
        # bf16/fp16 results are only rounded once at the end (fp32 accumulation); fp32 runs on
        # tensor cores as tf32, which rounds the inputs, so near-zero values can be off by
        # ~sqrt(K) * 1e-3.
        atol = 2e-1 if dtype == torch.float32 else 5e-2
        torch.testing.assert_close(c.double(), c64, rtol=1e-2, atol=atol)
        torch.testing.assert_close(a.grad.double(), a64.grad, rtol=1e-2, atol=atol)
        torch.testing.assert_close(b.grad.double(), b64.grad, rtol=1e-2, atol=atol)

    @pytest.mark.parametrize(
        "m, n, k",
        [
            (256, 512, 128),
            (1000, 777, 513),  # not multiples of any tile size
            (37, 64, 2048),  # skinny M, long K
        ],
    )
    @pytest.mark.parametrize("trans_a, trans_b", [(False, False), (False, True), (True, False), (True, True)])
    @pytest.mark.parametrize("static_persistent", [False, True])
    @pytest.mark.parametrize("backend", _backends)
    def test_op_backward(self, m, n, k, trans_a, trans_b, static_persistent, backend):
        if tilegym.is_backend_available(backend):
            tilegym.set_backend(backend)
        else:
            pytest.skip(f"Backend {backend} is not available")
        self.setUp()
        self._check(m, n, k, trans_a, trans_b, torch.bfloat16, static_persistent)

    @pytest.mark.parametrize("trans_a, trans_b", [(False, False), (False, True), (True, False), (True, True)])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
    @pytest.mark.parametrize("backend", _backends)
    def test_op_backward_dtypes(self, trans_a, trans_b, dtype, backend):
        if tilegym.is_backend_available(backend):
            tilegym.set_backend(backend)
        else:
            pytest.skip(f"Backend {backend} is not available")
        self.setUp()
        self._check(1000, 777, 513, trans_a, trans_b, dtype, False)

    @pytest.mark.parametrize("trans_a, trans_b", [(False, False), (False, True), (True, False), (True, True)])
    @pytest.mark.parametrize("requires_grad_a, requires_grad_b", [(True, False), (False, True)])
    @pytest.mark.parametrize("backend", _backends)
    def test_op_backward_partial_grads(self, trans_a, trans_b, requires_grad_a, requires_grad_b, backend):
        if tilegym.is_backend_available(backend):
            tilegym.set_backend(backend)
        else:
            pytest.skip(f"Backend {backend} is not available")
        self.setUp()
        m, n, k = 384, 320, 200
        a, b = _make_inputs(m, n, k, trans_a, trans_b, torch.bfloat16, requires_grad_a, requires_grad_b)
        c = tilegym.ops.matmul(a, b, trans_a=trans_a, trans_b=trans_b)
        dc = torch.randn_like(c)
        c.backward(dc)
        da_ref, db_ref = _reference_grads(a, b, trans_a, trans_b, dc)
        if requires_grad_a:
            torch.testing.assert_close(a.grad.float(), da_ref, rtol=2e-2, atol=1e-1)
        else:
            assert a.grad is None
        if requires_grad_b:
            torch.testing.assert_close(b.grad.float(), db_ref, rtol=2e-2, atol=1e-1)
        else:
            assert b.grad is None

    @pytest.mark.parametrize("dc_layout", ["transposed_view", "strided"])
    @pytest.mark.parametrize("trans_a, trans_b", [(False, False), (False, True), (True, False), (True, True)])
    @pytest.mark.parametrize("backend", _backends)
    def test_op_backward_non_contiguous_grad(self, dc_layout, trans_a, trans_b, backend):
        if tilegym.is_backend_available(backend):
            tilegym.set_backend(backend)
        else:
            pytest.skip(f"Backend {backend} is not available")
        self.setUp()
        m, n, k = 320, 192, 448
        a, b = _make_inputs(m, n, k, trans_a, trans_b, torch.float16)
        c = tilegym.ops.matmul(a, b, trans_a=trans_a, trans_b=trans_b)
        if dc_layout == "transposed_view":
            # what a downstream c.t() sends back: an (m, n) view of an (n, m) tensor
            dc = torch.randn((n, m), device="cuda", dtype=c.dtype).t()
        else:
            # every other column of a wider tensor: neither it nor its transpose is contiguous
            dc = torch.randn((m, 2 * n), device="cuda", dtype=c.dtype)[:, ::2]
        assert not dc.is_contiguous()
        da, db = torch.autograd.grad(c, (a, b), grad_outputs=dc)
        da_ref, db_ref = _reference_grads(a, b, trans_a, trans_b, dc)
        torch.testing.assert_close(da.float(), da_ref, rtol=2e-2, atol=1e-1)
        torch.testing.assert_close(db.float(), db_ref, rtol=2e-2, atol=1e-1)

    @pytest.mark.parametrize("backend", _backends)
    def test_op_no_grad_keeps_forward_path(self, backend):
        if tilegym.is_backend_available(backend):
            tilegym.set_backend(backend)
        else:
            pytest.skip(f"Backend {backend} is not available")
        self.setUp()
        a, b = _make_inputs(256, 256, 256, False, False, torch.float16)
        with torch.no_grad():
            c = tilegym.ops.matmul(a, b)
        assert not c.requires_grad
        assert c.grad_fn is None

    @pytest.mark.parametrize("backend", _backends)
    def test_op_double_backward_raises(self, backend):
        # first-order gradients only: a second backward through the gradient must raise, not
        # return wrong values
        if tilegym.is_backend_available(backend):
            tilegym.set_backend(backend)
        else:
            pytest.skip(f"Backend {backend} is not available")
        self.setUp()
        a, b = _make_inputs(128, 128, 128, False, False, torch.float16)
        c = tilegym.ops.matmul(a, b)
        (da,) = torch.autograd.grad((c * c).sum(), a, create_graph=True)
        with pytest.raises(RuntimeError):
            da.sum().backward()
