# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

import pytest
import torch

import tilegym

from ... import common


class Test_Squares(common.PyTestCase):
    @staticmethod
    def reference(x):
        return torch.square(x)

    _backends = ["cutile"]

    @pytest.mark.parametrize(
        "shape",
        [
            (1,),
            (4096,),  # exactly one block
            (4097,),  # one element into a second block
            (1000, 777),
            (8, 128, 4096),
            (3, 5, 7, 11),
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
    @pytest.mark.parametrize("backend", _backends)
    def test_op(self, shape, dtype, backend):
        if tilegym.is_backend_available(backend):
            tilegym.set_backend(backend)
        else:
            pytest.skip(f"Backend {backend} is not available")
        self.setUp()
        x = torch.randn(shape, device="cuda", dtype=dtype)
        # x * x is rounded once in both, so the results match exactly
        self.assertCorrectness(tilegym.ops.squares, self.reference, {"x": x}, rtol=0, atol=0)

    @pytest.mark.parametrize("backend", _backends)
    def test_op_non_contiguous(self, backend):
        if tilegym.is_backend_available(backend):
            tilegym.set_backend(backend)
        else:
            pytest.skip(f"Backend {backend} is not available")
        self.setUp()
        x = torch.randn((512, 1024), device="cuda", dtype=torch.float16).t()
        y = tilegym.ops.squares(x)
        assert y.shape == x.shape
        torch.testing.assert_close(y, torch.square(x), rtol=0, atol=0)

    @pytest.mark.parametrize("backend", _backends)
    def test_op_out(self, backend):
        if tilegym.is_backend_available(backend):
            tilegym.set_backend(backend)
        else:
            pytest.skip(f"Backend {backend} is not available")
        self.setUp()
        x = torch.randn((300, 70), device="cuda", dtype=torch.bfloat16)
        out = torch.empty_like(x)
        y = tilegym.ops.squares(x, out=out)
        assert y.data_ptr() == out.data_ptr()
        torch.testing.assert_close(out, torch.square(x), rtol=0, atol=0)
        with pytest.raises(AssertionError):
            tilegym.ops.squares(x, out=torch.empty(x.shape, dtype=x.dtype))  # out on the CPU

    @pytest.mark.parametrize("backend", _backends)
    def test_op_special_values(self, backend):
        if tilegym.is_backend_available(backend):
            tilegym.set_backend(backend)
        else:
            pytest.skip(f"Backend {backend} is not available")
        self.setUp()
        # inf, nan, -0.0, and values whose square overflows or underflows fp16
        x = torch.tensor(
            [float("inf"), float("-inf"), float("nan"), -0.0, 0.0, 300.0, -300.0, 1e-4, -1e-4],
            device="cuda",
            dtype=torch.float16,
        )
        torch.testing.assert_close(tilegym.ops.squares(x), torch.square(x), rtol=0, atol=0, equal_nan=True)

    @pytest.mark.parametrize("backend", _backends)
    def test_op_empty(self, backend):
        if tilegym.is_backend_available(backend):
            tilegym.set_backend(backend)
        else:
            pytest.skip(f"Backend {backend} is not available")
        self.setUp()
        x = torch.empty((0, 16), device="cuda", dtype=torch.float32)
        y = tilegym.ops.squares(x)
        assert y.shape == (0, 16)
