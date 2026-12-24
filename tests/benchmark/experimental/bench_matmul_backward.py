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


def create_benchmark_config(datatype, trans_b, static_persistent):
    backends, names, styles = zip(*get_supported_backends())
    dtype_name = str(datatype).split(".")[-1]
    return triton.testing.Benchmark(
        x_names=["M", "N", "K"],
        x_vals=[2**i for i in range(10, 14)],
        line_arg="backend",
        line_vals=list(backends),
        line_names=list(names),
        styles=list(styles),
        xlabel="M/N/K",
        ylabel="TFLOPS",
        plot_name=f"matmul-backward-{dtype_name}-trans_b{trans_b}-static_persistent{static_persistent}-TFLOPS",
        args={"datatype": datatype, "trans_b": trans_b, "static_persistent": static_persistent},
    )


# The SM80 matmul tests run only the non-persistent kernel, so the benchmark does the same there.
_persistent = [False] if torch.cuda.get_device_capability()[0] == 8 else [False, True]


@triton.testing.perf_report(
    [
        create_benchmark_config(datatype, trans_b, static_persistent)
        for datatype in [torch.bfloat16, torch.float16]
        for trans_b in [False, True]  # trans_b=True is the nn.Linear case, x @ W.T
        for static_persistent in _persistent
    ]
)
def bench_matmul_backward(M, N, K, backend, datatype, trans_b, static_persistent):
    a = torch.randn((M, K), device=DEVICE, dtype=datatype, requires_grad=True)
    b = torch.randn((N, K) if trans_b else (K, N), device=DEVICE, dtype=datatype, requires_grad=True)
    dc = torch.randn((M, N), device=DEVICE, dtype=datatype)

    if backend == "torch":
        c = a @ (b.t() if trans_b else b)
    else:
        c = tilegym.ops.matmul(a, b, trans_b=trans_b, static_persistent=static_persistent, backend=backend)

    # backward only: dA and dB from the same forward graph
    fn = lambda: torch.autograd.grad(c, (a, b), grad_outputs=dc, retain_graph=True)

    da, db = fn()
    a_ref = a.detach().requires_grad_()
    b_ref = b.detach().requires_grad_()
    (a_ref @ (b_ref.t() if trans_b else b_ref)).backward(dc)
    torch.testing.assert_close(da, a_ref.grad, rtol=2e-2, atol=1e-1)
    torch.testing.assert_close(db, b_ref.grad, rtol=2e-2, atol=1e-1)

    ms, min_ms, max_ms = triton.testing.do_bench(fn, quantiles=[0.5, 0.2, 0.8])
    # two matmuls of 2*M*N*K flops each
    perf = lambda ms: 4 * M * N * K * 1e-12 / (ms * 1e-3)
    return perf(ms), perf(max_ms), perf(min_ms)


if __name__ == "__main__":
    bench_matmul_backward.run(print_data=True)
