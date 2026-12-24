# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

import torch
import triton
import triton.testing

import tilegym
from tilegym.backend import is_backend_available
from tilegym.backend import register_impl

ALL_BACKENDS = [
    ("cutile", "CuTile", ("orange", "-")) if is_backend_available("cutile") else None,
    ("torch", "PyTorch", ("green", "-")),
]


def get_supported_backends():
    return [p for p in ALL_BACKENDS if p is not None]


def reference_squares(x: torch.Tensor, out: torch.Tensor = None, **kwargs):
    return torch.square(x, out=out)


register_impl("squares", "torch")(reference_squares)


def create_benchmark_config(datatype):
    backends, names, styles = zip(*get_supported_backends())
    dtype_name = str(datatype).split(".")[-1]
    return triton.testing.Benchmark(
        x_names=["N"],
        x_vals=[2**i for i in range(16, 29, 2)],
        line_arg="backend",
        line_vals=list(backends),
        line_names=list(names),
        styles=list(styles),
        xlabel="Number of elements",
        ylabel="GB/s",
        plot_name=f"squares-{dtype_name}-GBps",
        args={"datatype": datatype},
    )


@triton.testing.perf_report([create_benchmark_config(datatype) for datatype in [torch.bfloat16, torch.float32]])
def bench_squares(N, backend, datatype, device="cuda"):
    x = torch.randn(N, device=device, dtype=datatype)

    fn = lambda: tilegym.ops.squares(x, backend=backend)
    ref = lambda: reference_squares(x)
    torch.testing.assert_close(fn(), ref(), rtol=0, atol=0)

    ms = triton.testing.do_bench(fn)
    # read x and write y
    gbps = 2 * x.numel() * x.element_size() * 1e-9 / (ms * 1e-3)
    return gbps


if __name__ == "__main__":
    bench_squares.run(print_data=True)
