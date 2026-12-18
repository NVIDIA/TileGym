# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

import torch
import triton

import tilegym
from tilegym.backend import is_backend_available

DEVICE = triton.runtime.driver.active.get_active_torch_device()

ALL_BACKENDS = [
    ("cutile", "CuTile", ("orange", "-")) if is_backend_available("cutile") else None,
    ("torch", "PyTorch", ("green", "-")),
]


def get_supported_backends():
    return [p for p in ALL_BACKENDS if p is not None]


def reference_bmm(a, b, transpose_a=False, transpose_b=False):
    if transpose_a:
        a = torch.transpose(a, 1, 2)
    if transpose_b:
        b = torch.transpose(b, 1, 2)
    return torch.bmm(a, b)


def create_benchmark_config(batch_size, transpose_a, transpose_b, datatype):
    backends, names, styles = zip(*get_supported_backends())
    dtype_name = str(datatype).split(".")[-1]
    return triton.testing.Benchmark(
        x_names=["M", "N", "K"],
        # bmm compiles one kernel per (M, N, K) for every autotune config, so keep the sizes few
        x_vals=[1024, 2048, 4096],
        line_arg="backend",
        line_vals=list(backends),
        line_names=list(names),
        styles=list(styles),
        xlabel="M/N/K",
        ylabel="TFLOPS",
        plot_name=f"bmm-backward-batch{batch_size}-transpose_a{transpose_a}-transpose_b{transpose_b}-{dtype_name}-TFLOPS",
        args={
            "batch_size": batch_size,
            "transpose_a": transpose_a,
            "transpose_b": transpose_b,
            "datatype": datatype,
        },
    )


@triton.testing.perf_report(
    [
        create_benchmark_config(batch_size, transpose_a, transpose_b, datatype)
        for batch_size in [8]
        for transpose_a, transpose_b in [(False, False), (False, True)]
        for datatype in [torch.bfloat16]
    ]
)
def bench_bmm_backward(M, N, K, batch_size, transpose_a, transpose_b, backend, datatype):
    a_shape = (batch_size, K, M) if transpose_a else (batch_size, M, K)
    b_shape = (batch_size, N, K) if transpose_b else (batch_size, K, N)
    a = torch.randn(a_shape, device=DEVICE, dtype=datatype, requires_grad=True)
    b = torch.randn(b_shape, device=DEVICE, dtype=datatype, requires_grad=True)
    dc = torch.randn((batch_size, M, N), device=DEVICE, dtype=datatype)

    if backend == "torch":
        c = reference_bmm(a, b, transpose_a, transpose_b)
    else:
        c = tilegym.ops.bmm(a, b, transpose_a=transpose_a, transpose_b=transpose_b, backend=backend)

    # backward only: dA and dB from the same forward graph
    fn = lambda: torch.autograd.grad(c, (a, b), grad_outputs=dc, retain_graph=True)

    da, db = fn()
    a_ref = a.detach().requires_grad_()
    b_ref = b.detach().requires_grad_()
    reference_bmm(a_ref, b_ref, transpose_a, transpose_b).backward(dc)
    torch.testing.assert_close(da, a_ref.grad, rtol=2e-2, atol=1e-1)
    torch.testing.assert_close(db, b_ref.grad, rtol=2e-2, atol=1e-1)

    ms, min_ms, max_ms = triton.testing.do_bench(fn, quantiles=[0.5, 0.2, 0.8])
    # two batched matmuls of 2*batch*M*N*K flops each
    perf = lambda ms: 4 * batch_size * M * N * K * 1e-12 / (ms * 1e-3)
    return perf(ms), perf(max_ms), perf(min_ms)


if __name__ == "__main__":
    bench_bmm_backward.run(print_data=True)
