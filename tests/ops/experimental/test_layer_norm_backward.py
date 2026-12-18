# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

import pytest
import torch

import tilegym
from tilegym.backend import is_backend_available

if is_backend_available("cutile"):
    from tilegym.ops.cutile import layer_norm as ln
else:
    ln = None

from ... import common


class Test_LayerNormBackward(common.PyTestCase):
    _backends = ["cutile"]

    @staticmethod
    def reference(x, start_dim, end_dim, weight, bias, eps, weight_shift):
        # move the normalized dims to the end so torch layer_norm can be used
        shape = x.shape
        n = 1
        for i in range(start_dim):
            n *= shape[i]
        c = weight.numel()
        x3 = x.reshape(n, c, -1).transpose(1, 2)
        y = torch.nn.functional.layer_norm(x3, (c,), weight.reshape(-1) + weight_shift, bias.reshape(-1), eps)
        return y.transpose(1, 2).reshape(shape)

    @pytest.mark.parametrize(
        "shape, start_dim, end_dim, weight_shift",
        [
            ((256, 256), 1, 2, 0.0),
            ((9, 9), 1, 2, 0.0),
            ((1004, 2456), 1, 2, 1.0),
            ((4096, 4096), 1, 2, 0.0),
            ((512, 2048), 1, 2, 0.0),
            ((1000, 1024), 1, 2, 0.0),
            ((37, 20000), 1, 2, 0.0),
            ((256, 12288), 1, 2, 1.0),
            ((100, 16384), 1, 2, 0.0),
            ((2, 512, 256), 1, 2, 0.0),
            ((16, 256, 128), 1, 2, 1.0),
            ((8, 300, 5), 1, 2, 0.0),
            ((4, 33, 1000), 1, 2, 0.0),
            ((2, 3, 2560), 2, 3, 0.0),
        ],
        ids=lambda x: str(x),
    )
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
    @pytest.mark.parametrize("backend", _backends)
    def test_op_backward(self, shape, start_dim, end_dim, weight_shift, dtype, backend):
        if tilegym.is_backend_available(backend):
            tilegym.set_backend(backend)
        else:
            pytest.skip(f"Backend {backend} is not available")
        self.setUp()
        torch.manual_seed(0)
        device = torch.device("cuda")
        eps = 1e-5

        w_shape = shape[start_dim:end_dim]
        x = torch.rand(shape, dtype=dtype, device=device).mul_(0.5).add_(-2.3)
        weight = torch.randn(w_shape, dtype=dtype, device=device)
        bias = torch.rand(w_shape, dtype=dtype, device=device)
        dy = 0.1 * torch.randn(shape, dtype=dtype, device=device)

        x_t = x.clone().requires_grad_(True)
        w_t = weight.clone().requires_grad_(True)
        b_t = bias.clone().requires_grad_(True)
        # fill free allocator blocks with NaN so any unwritten dx element shows up
        torch.full((4 * x.numel(),), float("nan"), device=device, dtype=dtype)
        y = tilegym.ops.layer_norm(x_t, start_dim, end_dim, w_t, b_t, eps, weight_shift)
        y.backward(dy)
        torch.cuda.synchronize()

        x_r = x.float().requires_grad_(True)
        w_r = weight.float().requires_grad_(True)
        b_r = bias.float().requires_grad_(True)
        y_r = self.reference(x_r, start_dim, end_dim, w_r, b_r, eps, weight_shift)
        y_r.backward(dy.float())

        tol = {torch.float32: 1e-3, torch.float16: 1e-2, torch.bfloat16: 5e-2}[dtype]
        torch.testing.assert_close(y.float(), y_r, rtol=tol, atol=tol)
        torch.testing.assert_close(x_t.grad.float(), x_r.grad, rtol=tol, atol=tol)
        torch.testing.assert_close(w_t.grad.float(), w_r.grad, rtol=tol, atol=tol)
        torch.testing.assert_close(b_t.grad.float(), b_r.grad, rtol=tol, atol=tol)

    @pytest.mark.parametrize(
        "shape, start_dim, end_dim, weight_shift",
        [
            ((256, 256), 1, 2, 0.0),
            ((1004, 2456), 1, 2, 1.0),
            ((512, 8192), 1, 2, 0.0),
            ((100, 16384), 1, 2, 0.0),
            ((16, 256, 128), 1, 2, 1.0),
            ((8, 300, 5), 1, 2, 0.0),
        ],
        ids=lambda x: str(x),
    )
    @pytest.mark.parametrize("cfg_name", ["_BWD_CFG_DEFAULT", "_BWD_CFG_BLACKWELL_DC", "_BWD_CFG_BLACKWELL"])
    @pytest.mark.parametrize("backend", _backends)
    def test_op_backward_all_configs(self, shape, start_dim, end_dim, weight_shift, cfg_name, backend, monkeypatch):
        # run all three tile configs on whatever GPU this is, not only the one picked for it
        if not tilegym.is_backend_available(backend):
            pytest.skip(f"Backend {backend} is not available")
        cfg = getattr(ln, cfg_name)
        original = ln._bwd_config
        monkeypatch.setattr(ln, "_bwd_config", lambda device_index: (cfg, original(device_index)[1]))
        self.test_op_backward(shape, start_dim, end_dim, weight_shift, torch.bfloat16, backend)

    @pytest.mark.parametrize("backend", _backends)
    def test_op_backward_large_w(self, backend):
        # W > 65535 * 128 used to put more than 65535 blocks on grid.y in the dx kernel
        self.test_op_backward((1, 4, 8388608), 1, 2, 0.0, torch.float16, backend)

    @pytest.mark.parametrize("backend", _backends)
    def test_op_backward_mixed_dtypes(self, backend):
        # fp16 weight with fp32 bias: db must be cast straight from fp32, not through fp16
        if tilegym.is_backend_available(backend):
            tilegym.set_backend(backend)
        else:
            pytest.skip(f"Backend {backend} is not available")
        self.setUp()
        torch.manual_seed(0)
        device = torch.device("cuda")
        x = torch.randn((8192, 256), dtype=torch.float16, device=device, requires_grad=True)
        weight = torch.randn((256,), dtype=torch.float16, device=device, requires_grad=True)
        bias = torch.randn((256,), dtype=torch.float32, device=device, requires_grad=True)
        dy = torch.full((8192, 256), 10.0, dtype=torch.float16, device=device)
        tilegym.ops.layer_norm(x, 1, 2, weight, bias, 1e-5).backward(dy)

        x_r = x.detach().float().requires_grad_(True)
        w_r = weight.detach().float().requires_grad_(True)
        b_r = bias.detach().clone().requires_grad_(True)
        self.reference(x_r, 1, 2, w_r, b_r, 1e-5, 0.0).backward(dy.float())

        assert weight.grad.dtype == torch.float16
        assert bias.grad.dtype == torch.float32
        # each db entry is 8192 * 10 = 81920, more than fp16 can hold
        torch.testing.assert_close(bias.grad, b_r.grad, rtol=1e-5, atol=1e-3)
        torch.testing.assert_close(weight.grad.float(), w_r.grad, rtol=1e-2, atol=1.0)
        torch.testing.assert_close(x.grad.float(), x_r.grad, rtol=1e-2, atol=1e-2)

    @pytest.mark.parametrize("shape", [(256, 512), (4, 64, 256)], ids=lambda x: str(x))
    @pytest.mark.parametrize("w_grad, b_grad", [(False, False), (True, False), (False, True), (True, True)])
    @pytest.mark.parametrize("backend", _backends)
    def test_op_backward_partial_grads(self, shape, w_grad, b_grad, backend):
        # weight and bias need grad independently; the one that doesn't must stay None
        if tilegym.is_backend_available(backend):
            tilegym.set_backend(backend)
        else:
            pytest.skip(f"Backend {backend} is not available")
        self.setUp()
        torch.manual_seed(0)
        device = torch.device("cuda")
        c = shape[1]
        x = torch.randn(shape, device=device, requires_grad=True)
        weight = torch.randn((c,), device=device, requires_grad=w_grad)
        bias = torch.randn((c,), device=device, requires_grad=b_grad)
        dy = torch.randn_like(x)
        tilegym.ops.layer_norm(x, 1, 2, weight, bias, 1e-5).backward(dy)

        x_r = x.detach().clone().requires_grad_(True)
        w_r = weight.detach().clone().requires_grad_(True)
        b_r = bias.detach().clone().requires_grad_(True)
        self.reference(x_r, 1, 2, w_r, b_r, 1e-5, 0.0).backward(dy)
        torch.testing.assert_close(x.grad, x_r.grad, rtol=1e-3, atol=1e-3)
        if w_grad:
            torch.testing.assert_close(weight.grad, w_r.grad, rtol=1e-3, atol=1e-3)
        else:
            assert weight.grad is None
        if b_grad:
            torch.testing.assert_close(bias.grad, b_r.grad, rtol=1e-3, atol=1e-3)
        else:
            assert bias.grad is None
