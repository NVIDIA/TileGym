# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

import pytest
import torch

import tilegym

from ... import common


def _reference_grads(x, weight, bias, dy, eps, weight_shift):
    # fp32 torch reference for (dx, dweight, dbias)
    x_r = x.detach().float().requires_grad_(True)
    w_r = weight.detach().float().requires_grad_(True)
    b_r = bias.detach().float().requires_grad_(True)
    y = torch.nn.functional.layer_norm(x_r, (x.shape[-1],), w_r + weight_shift, b_r, eps)
    return torch.autograd.grad(y, (x_r, w_r, b_r), dy.float())


class Test_LayerNormLegacyBackward(common.PyTestCase):
    _backends = ["cutile"]

    @pytest.mark.parametrize(
        "shape, weight_shift",
        [
            ((256, 256), 0.0),
            ((9, 9), 0.0),
            ((1000, 1024), 1.0),
            ((1004, 2456), 0.0),
            ((4, 128, 4096), 0.0),  # (batch, seq, hidden): rows are every dim but the last
            ((512, 12288), 1.0),  # long rows: the chunked dx kernel and the separate dw/db kernel
            ((1, 4096), 0.0),
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
    @pytest.mark.parametrize("backend", _backends)
    def test_op_backward(self, shape, weight_shift, dtype, backend):
        if tilegym.is_backend_available(backend):
            tilegym.set_backend(backend)
        else:
            pytest.skip(f"Backend {backend} is not available")
        self.setUp()
        eps = 1e-5
        n = shape[-1]
        x = torch.randn(shape, dtype=dtype, device="cuda", requires_grad=True)
        weight = torch.randn((n,), dtype=dtype, device="cuda", requires_grad=True)
        bias = torch.randn((n,), dtype=dtype, device="cuda", requires_grad=True)
        dy = torch.randn(shape, dtype=dtype, device="cuda")

        y = tilegym.ops.layer_norm_legacy(x, (n,), weight, bias, eps, weight_shift)
        dx, dw, db = torch.autograd.grad(y, (x, weight, bias), dy)
        dx_r, dw_r, db_r = _reference_grads(x, weight, bias, dy, eps, weight_shift)
        # dw / db are fp32 sums over all rows cast to the weight dtype, so they get the same
        # tolerance as the layer_norm backward tests
        torch.testing.assert_close(dx.float(), dx_r, rtol=1e-2, atol=5e-2)
        torch.testing.assert_close(dw.float(), dw_r, rtol=1e-2, atol=5e-2)
        torch.testing.assert_close(db.float(), db_r, rtol=1e-2, atol=5e-2)

    @pytest.mark.parametrize(
        "need_x, need_w, need_b",
        [(True, False, False), (False, True, False), (False, False, True), (True, True, False)],
    )
    @pytest.mark.parametrize("backend", _backends)
    def test_op_backward_partial_grads(self, need_x, need_w, need_b, backend):
        if tilegym.is_backend_available(backend):
            tilegym.set_backend(backend)
        else:
            pytest.skip(f"Backend {backend} is not available")
        self.setUp()
        eps = 1e-5
        shape = (300, 1024)
        x = torch.randn(shape, dtype=torch.bfloat16, device="cuda").requires_grad_(need_x)
        weight = torch.randn((1024,), dtype=torch.bfloat16, device="cuda").requires_grad_(need_w)
        bias = torch.randn((1024,), dtype=torch.bfloat16, device="cuda").requires_grad_(need_b)
        dy = torch.randn(shape, dtype=torch.bfloat16, device="cuda")

        y = tilegym.ops.layer_norm_legacy(x, (1024,), weight, bias, eps, 0.0)
        y.backward(dy)
        dx_r, dw_r, db_r = _reference_grads(x, weight, bias, dy, eps, 0.0)
        for t, need, ref in [(x, need_x, dx_r), (weight, need_w, dw_r), (bias, need_b, db_r)]:
            if need:
                torch.testing.assert_close(t.grad.float(), ref, rtol=1e-2, atol=5e-2)
            else:
                assert t.grad is None

    @pytest.mark.parametrize("backend", _backends)
    def test_op_backward_non_contiguous(self, backend):
        # x as a transposed view and dy as a strided view; both are made contiguous internally
        if tilegym.is_backend_available(backend):
            tilegym.set_backend(backend)
        else:
            pytest.skip(f"Backend {backend} is not available")
        self.setUp()
        eps = 1e-5
        x = torch.randn((2048, 384), dtype=torch.float16, device="cuda").t().requires_grad_(True)
        weight = torch.randn((2048,), dtype=torch.float16, device="cuda", requires_grad=True)
        bias = torch.randn((2048,), dtype=torch.float16, device="cuda", requires_grad=True)
        dy = torch.randn((384, 4096), dtype=torch.float16, device="cuda")[:, ::2]
        assert not x.is_contiguous() and not dy.is_contiguous()

        y = tilegym.ops.layer_norm_legacy(x, (2048,), weight, bias, eps, 0.0)
        dx, dw, db = torch.autograd.grad(y, (x, weight, bias), dy)
        dx_r, dw_r, db_r = _reference_grads(x, weight, bias, dy, eps, 0.0)
        torch.testing.assert_close(dx.float(), dx_r, rtol=1e-2, atol=5e-2)
        torch.testing.assert_close(dw.float(), dw_r, rtol=1e-2, atol=5e-2)
        torch.testing.assert_close(db.float(), db_r, rtol=1e-2, atol=5e-2)

    @pytest.mark.parametrize("backend", _backends)
    def test_op_backward_mixed_dtypes(self, backend):
        # fp16 weight with fp32 bias: db must be cast straight from fp32, not through fp16
        if tilegym.is_backend_available(backend):
            tilegym.set_backend(backend)
        else:
            pytest.skip(f"Backend {backend} is not available")
        self.setUp()
        torch.manual_seed(0)
        x = torch.randn((8192, 256), dtype=torch.float16, device="cuda", requires_grad=True)
        weight = torch.randn((256,), dtype=torch.float16, device="cuda", requires_grad=True)
        bias = torch.randn((256,), dtype=torch.float32, device="cuda", requires_grad=True)
        dy = torch.full((8192, 256), 10.0, dtype=torch.float16, device="cuda")
        tilegym.ops.layer_norm_legacy(x, (256,), weight, bias, 1e-5, 0.0).backward(dy)
        dx_r, dw_r, db_r = _reference_grads(x, weight, bias, dy, 1e-5, 0.0)

        assert weight.grad.dtype == torch.float16
        assert bias.grad.dtype == torch.float32
        # each db entry is 8192 * 10 = 81920, more than fp16 can hold
        torch.testing.assert_close(bias.grad, db_r, rtol=1e-5, atol=1e-3)
        torch.testing.assert_close(weight.grad.float(), dw_r, rtol=1e-2, atol=1.0)
        torch.testing.assert_close(x.grad.float(), dx_r, rtol=1e-2, atol=1e-2)
