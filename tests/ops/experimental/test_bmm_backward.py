# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

import pytest
import torch

import tilegym

from ... import common


def _make_inputs(q, m, n, k, transpose_a, transpose_b, dtype, requires_grad_a=True, requires_grad_b=True):
    a_shape = (q, k, m) if transpose_a else (q, m, k)
    b_shape = (q, n, k) if transpose_b else (q, k, n)
    a = torch.randn(a_shape, device="cuda", dtype=dtype).requires_grad_(requires_grad_a)
    b = torch.randn(b_shape, device="cuda", dtype=dtype).requires_grad_(requires_grad_b)
    return a, b


def _reference_grads(a, b, transpose_a, transpose_b, dc):
    # fp32 torch reference for (dA, dB), in the layout a and b are stored in
    a_ref = a.detach().float().requires_grad_(a.requires_grad)
    b_ref = b.detach().float().requires_grad_(b.requires_grad)
    op_a = a_ref.transpose(1, 2) if transpose_a else a_ref
    op_b = b_ref.transpose(1, 2) if transpose_b else b_ref
    torch.bmm(op_a, op_b).backward(dc.float())
    return a_ref.grad, b_ref.grad


class Test_BMMBackward(common.PyTestCase):
    @staticmethod
    def reference(a, b, transpose_a=False, transpose_b=False):
        if transpose_a:
            a = torch.transpose(a, 1, 2)
        if transpose_b:
            b = torch.transpose(b, 1, 2)
        return torch.bmm(a, b)

    _backends = ["cutile"]

    def _check(self, q, m, n, k, transpose_a, transpose_b, dtype):
        a, b = _make_inputs(q, m, n, k, transpose_a, transpose_b, dtype)
        # same tolerances as the matmul backward test, in case fp32 runs on tensor cores as tf32
        self.assertCorrectness(
            tilegym.ops.bmm,
            self.reference,
            {"a": a, "b": b, "transpose_a": transpose_a, "transpose_b": transpose_b},
            extra_test_kwargs={"static_persistent": True},
            gradient=torch.randn_like,
            rtol=2e-2,
            atol=2e-1 if dtype == torch.float32 else 1e-1,
        )

    @pytest.mark.parametrize(
        "q, m, n, k",
        [
            (4, 128, 256, 512),
            (3, 129, 257, 65),  # not multiples of any tile size
            (8, 64, 128, 1024),  # long K
        ],
    )
    @pytest.mark.parametrize("transpose_a, transpose_b", [(False, False), (False, True), (True, False), (True, True)])
    @pytest.mark.parametrize("backend", _backends)
    def test_op_backward(self, q, m, n, k, transpose_a, transpose_b, backend):
        if tilegym.is_backend_available(backend):
            tilegym.set_backend(backend)
        else:
            pytest.skip(f"Backend {backend} is not available")
        self.setUp()
        self._check(q, m, n, k, transpose_a, transpose_b, torch.bfloat16)

    @pytest.mark.parametrize("transpose_a, transpose_b", [(False, False), (False, True), (True, False), (True, True)])
    @pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
    @pytest.mark.parametrize("backend", _backends)
    def test_op_backward_dtypes(self, transpose_a, transpose_b, dtype, backend):
        if tilegym.is_backend_available(backend):
            tilegym.set_backend(backend)
        else:
            pytest.skip(f"Backend {backend} is not available")
        self.setUp()
        self._check(2, 1000, 333, 96, transpose_a, transpose_b, dtype)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("backend", _backends)
    def test_op_backward_non_persistent_forward(self, dtype, backend):
        # The non-persistent forward kernel takes no transposed operands; the backward needs
        # them, so it runs on the persistent kernel even when the forward did not.
        if tilegym.is_backend_available(backend):
            tilegym.set_backend(backend)
        else:
            pytest.skip(f"Backend {backend} is not available")
        self.setUp()
        a, b = _make_inputs(4, 256, 192, 320, False, False, dtype)
        self.assertCorrectness(
            tilegym.ops.bmm,
            self.reference,
            {"a": a, "b": b},
            extra_test_kwargs={"static_persistent": False},
            gradient=torch.randn_like,
            rtol=2e-2,
            atol=1e-1,
        )

    @pytest.mark.parametrize("transpose_a, transpose_b", [(False, False), (False, True), (True, False), (True, True)])
    @pytest.mark.parametrize("requires_grad_a, requires_grad_b", [(True, False), (False, True)])
    @pytest.mark.parametrize("backend", _backends)
    def test_op_backward_partial_grads(self, transpose_a, transpose_b, requires_grad_a, requires_grad_b, backend):
        if tilegym.is_backend_available(backend):
            tilegym.set_backend(backend)
        else:
            pytest.skip(f"Backend {backend} is not available")
        self.setUp()
        a, b = _make_inputs(
            3, 192, 160, 224, transpose_a, transpose_b, torch.bfloat16, requires_grad_a, requires_grad_b
        )
        c = tilegym.ops.bmm(a, b, transpose_a=transpose_a, transpose_b=transpose_b)
        dc = torch.randn_like(c)
        c.backward(dc)
        da_ref, db_ref = _reference_grads(a, b, transpose_a, transpose_b, dc)
        if requires_grad_a:
            torch.testing.assert_close(a.grad.float(), da_ref, rtol=2e-2, atol=1e-1)
        else:
            assert a.grad is None
        if requires_grad_b:
            torch.testing.assert_close(b.grad.float(), db_ref, rtol=2e-2, atol=1e-1)
        else:
            assert b.grad is None

    @pytest.mark.parametrize("dc_layout", ["transposed_view", "strided"])
    @pytest.mark.parametrize("transpose_a, transpose_b", [(False, False), (False, True), (True, False), (True, True)])
    @pytest.mark.parametrize("backend", _backends)
    def test_op_backward_non_contiguous_grad(self, dc_layout, transpose_a, transpose_b, backend):
        if tilegym.is_backend_available(backend):
            tilegym.set_backend(backend)
        else:
            pytest.skip(f"Backend {backend} is not available")
        self.setUp()
        q, m, n, k = 2, 320, 192, 448
        a, b = _make_inputs(q, m, n, k, transpose_a, transpose_b, torch.float16)
        c = tilegym.ops.bmm(a, b, transpose_a=transpose_a, transpose_b=transpose_b)
        if dc_layout == "transposed_view":
            # what a downstream c.transpose(1, 2) sends back
            dc = torch.randn((q, n, m), device="cuda", dtype=c.dtype).transpose(1, 2)
        else:
            # every other column of a wider tensor: neither it nor its transpose is contiguous
            dc = torch.randn((q, m, 2 * n), device="cuda", dtype=c.dtype)[:, :, ::2]
        assert not dc.is_contiguous()
        da, db = torch.autograd.grad(c, (a, b), grad_outputs=dc)
        da_ref, db_ref = _reference_grads(a, b, transpose_a, transpose_b, dc)
        torch.testing.assert_close(da.float(), da_ref, rtol=2e-2, atol=1e-1)
        torch.testing.assert_close(db.float(), db_ref, rtol=2e-2, atol=1e-1)

    @pytest.mark.parametrize("backend", _backends)
    def test_op_double_backward_raises(self, backend):
        # first-order gradients only: a second backward through the gradient must raise, not
        # return wrong values
        if tilegym.is_backend_available(backend):
            tilegym.set_backend(backend)
        else:
            pytest.skip(f"Backend {backend} is not available")
        self.setUp()
        a, b = _make_inputs(2, 128, 128, 128, False, False, torch.float16)
        c = tilegym.ops.bmm(a, b)
        (da,) = torch.autograd.grad((c * c).sum(), a, create_graph=True)
        with pytest.raises(RuntimeError):
            da.sum().backward()
