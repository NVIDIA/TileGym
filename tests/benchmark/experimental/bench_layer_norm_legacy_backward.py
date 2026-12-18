# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Benchmark: tilegym.ops.layer_norm_legacy backward (dx, dweight, dbias)."""

import sys
from pathlib import Path

import torch
import triton

# run_all_json.py runs each benchmark from its own folder, so add tests/benchmark for bench_utils
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_utils import profile_with_l2flush

import tilegym
from tilegym.backend import is_backend_available

DEVICE = triton.runtime.driver.active.get_active_torch_device()

ALL_BACKENDS = [
    ("cutile", "CuTile", ("blue", "-")) if is_backend_available("cutile") else None,
    ("pytorch", "PyTorch", ("green", "-")),
]


def create_benchmark_config(M, datatype):
    backends, names, styles = zip(*[p for p in ALL_BACKENDS if p is not None])
    dtype_name = str(datatype).split(".")[-1]
    return triton.testing.Benchmark(
        x_names=["N"],
        x_vals=[512, 1024, 2048, 4096, 8192, 12288, 16384],
        line_arg="backend",
        line_vals=list(backends),
        line_names=list(names),
        styles=list(styles),
        xlabel="Row length",
        ylabel="GB/s",
        plot_name=f"layer-norm-legacy-backward-M{M}-{dtype_name}-GBps",
        args={"M": M, "datatype": datatype},
    )


@triton.testing.perf_report([create_benchmark_config(4096, dtype) for dtype in [torch.bfloat16, torch.float16]])
def bench_layer_norm_legacy_backward(N, M, backend, datatype, device=DEVICE):
    torch.manual_seed(0)
    eps = 1e-5
    x = torch.randn((M, N), dtype=datatype, device=device, requires_grad=True)
    w = torch.randn((N,), dtype=datatype, device=device, requires_grad=True)
    b = torch.randn((N,), dtype=datatype, device=device, requires_grad=True)
    dy = torch.randn((M, N), dtype=datatype, device=device)

    if backend == "cutile":
        y = tilegym.ops.layer_norm_legacy(x, (N,), w, b, eps, 0.0, backend="cutile")
    else:
        y = torch.nn.functional.layer_norm(x, (N,), w, b, eps)
    fn = lambda: torch.autograd.grad(y, (x, w, b), dy, retain_graph=True)

    if backend == "cutile":
        x_r = x.detach().float().requires_grad_(True)
        w_r = w.detach().float().requires_grad_(True)
        b_r = b.detach().float().requires_grad_(True)
        y_r = torch.nn.functional.layer_norm(x_r, (N,), w_r, b_r, eps)
        ref_grads = torch.autograd.grad(y_r, (x_r, w_r, b_r), dy.float())
        for g, g_r in zip(fn(), ref_grads):
            torch.testing.assert_close(g.float(), g_r, atol=5e-2, rtol=5e-2)

    ms = profile_with_l2flush(fn)
    # read x and dy, write dx
    return 3 * x.numel() * x.element_size() * 1e-9 / (ms * 1e-3)


if __name__ == "__main__":
    bench_layer_norm_legacy_backward.run(print_data=True)
