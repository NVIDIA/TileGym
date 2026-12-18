# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

import cuda.tile as ct
import torch

from tilegym.backend import register_impl
from tilegym.experimental import experimental_kernel

# Elements per block. The op only reads x and writes x * x, so it is bound by memory
# bandwidth; a few thousand elements per block keeps enough loads in flight per SM.
_BLOCK_SIZE = 4096


@experimental_kernel
@ct.kernel
def _squares_kernel(x, y, BLOCK_SIZE: ct.Constant[int]):
    bid = ct.bid(0)
    x_tile = ct.load(x, index=(bid,), shape=(BLOCK_SIZE,), padding_mode=ct.PaddingMode.ZERO)
    # The product of two fp16/bf16/fp32 values is rounded once, the same as torch.square.
    ct.store(y, index=(bid,), tile=x_tile * x_tile)


def _squares_fwd(x, out):
    if out is None:
        out = torch.empty_like(x, memory_format=torch.contiguous_format)
    else:
        assert out.device == x.device, f"out is on {out.device}, expected {x.device}"
        assert out.shape == x.shape, f"out has shape {tuple(out.shape)}, expected {tuple(x.shape)}"
        assert out.dtype == x.dtype, f"out has dtype {out.dtype}, expected {x.dtype}"
        assert out.is_contiguous(), "out must be contiguous"
    n = x.numel()
    if n == 0:
        return out
    x_flat = x.contiguous().view(-1)
    y_flat = out.view(-1)
    grid = ((n + _BLOCK_SIZE - 1) // _BLOCK_SIZE, 1, 1)
    ct.launch(torch.cuda.current_stream(), grid, _squares_kernel, (x_flat, y_flat, _BLOCK_SIZE))
    return out


class _SquaresFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, out):
        return _squares_fwd(x, out)

    @staticmethod
    def backward(ctx, dy):
        raise NotImplementedError("squares backward is not implemented for the cuTile backend")


@register_impl("squares", backend="cutile")
def squares(x: torch.Tensor, out: torch.Tensor = None, **kwargs) -> torch.Tensor:
    """Elementwise square, x * x, with the same shape and dtype as x."""
    if torch.is_grad_enabled() and x.requires_grad:
        if out is not None:
            raise ValueError("out is not supported when x requires grad")
        return _SquaresFunction.apply(x, None)
    return _squares_fwd(x, out)
