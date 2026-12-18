# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

import importlib

import pytest
import torch

import tilegym

from ... import common


@pytest.fixture(autouse=True)
def _one_bmm_config(monkeypatch):
    # The persistent bmm kernel takes M, N and K as compile-time constants, so every new shape
    # compiles all autotune configs, and one backward adds two new shapes (dA and dB). That
    # makes each case take minutes. These tests check the gradients, which do not depend on
    # the tile config (test_bmm.py covers the configs), so use the first config only.
    if not tilegym.is_backend_available("cutile"):
        return
    bmm_mod = importlib.import_module("tilegym.ops.cutile.bmm")
    first = next(iter(bmm_mod._bmm_autotune_configs()))
    monkeypatch.setattr(bmm_mod, "_bmm_autotune_configs", lambda: iter([first]))
    monkeypatch.setattr(bmm_mod, "_bmm_tune_cache", {})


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
    _backends = ["cutile"]

    def _check(self, q, m, n, k, transpose_a, transpose_b, dtype, static_persistent=True):
        a, b = _make_inputs(q, m, n, k, transpose_a, transpose_b, dtype)
        c = tilegym.ops.bmm(a, b, transpose_a=transpose_a, transpose_b=transpose_b, static_persistent=static_persistent)
        dc = torch.randn_like(c)
        c.backward(dc)
        # float64 reference, for the same reason as in the matmul backward test
        a64 = a.detach().double().requires_grad_(True)
        b64 = b.detach().double().requires_grad_(True)
        op_a = a64.transpose(1, 2) if transpose_a else a64
        op_b = b64.transpose(1, 2) if transpose_b else b64
        torch.bmm(op_a, op_b).backward(dc.double())
        c64 = torch.bmm(op_a.detach(), op_b.detach())
        atol = 2e-1 if dtype == torch.float32 else 5e-2
        torch.testing.assert_close(c.double(), c64, rtol=1e-2, atol=atol)
        torch.testing.assert_close(a.grad.double(), a64.grad, rtol=1e-2, atol=atol)
        torch.testing.assert_close(b.grad.double(), b64.grad, rtol=1e-2, atol=atol)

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
        self._check(4, 256, 192, 320, False, False, dtype, static_persistent=False)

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
