# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

"""Benchmark: tilegym.ops.layer_norm backward (dx, dweight, dbias)."""

import sys
from pathlib import Path

import torch
import triton

# run_all_json.py runs each benchmark from its own folder, so add tests/benchmark for bench_utils
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_utils import profile_with_l2flush

import tilegym
import tilegym.suites.liger
from tilegym.backend import is_backend_available

DEVICE = triton.runtime.driver.active.get_active_torch_device()


def make_layer_norm(backend, start_dim, end_dim, eps):
    if backend == "cutile":
        return lambda x, w, b: tilegym.ops.layer_norm(x, start_dim, end_dim, w, b, eps, backend="cutile")
    if backend == "liger_cutile":
        # Liger's cuTile layer norm only normalizes the last dim
        return lambda x, w, b: tilegym.suites.liger.layer_norm(x, w, b, eps, backend="cutile")

    def torch_layer_norm(x, w, b):
        if end_dim == x.dim():
            return torch.nn.functional.layer_norm(x, w.shape, w, b, eps)
        y = torch.nn.functional.layer_norm(x.transpose(start_dim, end_dim), w.shape, w, b, eps)
        return y.transpose(start_dim, end_dim)

    return torch_layer_norm


def backward_bytes(x):
    # read x and dy, write dx
    return 3 * x.numel() * x.element_size()


def run_backward(x_shape, w_shape, start_dim, end_dim, dtype, backend, device):
    torch.manual_seed(0)
    eps = 1e-5
    x = torch.randn(x_shape, dtype=dtype, device=device, requires_grad=True)
    w = torch.randn(w_shape, dtype=dtype, device=device, requires_grad=True)
    b = torch.randn(w_shape, dtype=dtype, device=device, requires_grad=True)
    dy = torch.randn(x_shape, dtype=dtype, device=device)

    layer_norm = make_layer_norm(backend, start_dim, end_dim, eps)
    y = layer_norm(x, w, b)
    fn = lambda: torch.autograd.grad(y, (x, w, b), dy, retain_graph=True)

    # only check the kernel under test; the baselines are just timed
    # (Liger keeps mean/rstd in the input dtype, so its bf16 dweight drifts more)
    if backend == "cutile":
        ref = make_layer_norm("pytorch", start_dim, end_dim, eps)
        x_r = x.detach().float().requires_grad_(True)
        w_r = w.detach().float().requires_grad_(True)
        b_r = b.detach().float().requires_grad_(True)
        ref_grads = torch.autograd.grad(ref(x_r, w_r, b_r), (x_r, w_r, b_r), dy.float())
        for g, g_r in zip(fn(), ref_grads):
            torch.testing.assert_close(g.float(), g_r, atol=5e-2, rtol=5e-2)

    ms = profile_with_l2flush(fn)
    return backward_bytes(x) * 1e-9 / (ms * 1e-3)


def _cfg(plot_name, x_vals, backends, **args):
    lines = [
        ("cutile", "CuTile", ("blue", "-")) if is_backend_available("cutile") else None,
        ("liger_cutile", "Liger CuTile", ("orange", "-")) if is_backend_available("cutile") else None,
        ("pytorch", "PyTorch", ("green", "-")),
    ]
    lines = [p for p in lines if p is not None and p[0] in backends]
    names, labels, styles = zip(*lines)
    return triton.testing.Benchmark(
        x_names=["N"],
        x_vals=x_vals,
        line_arg="backend",
        line_vals=list(names),
        line_names=list(labels),
        styles=list(styles),
        ylabel="GB/s",
        plot_name=plot_name,
        args=args,
    )


@triton.testing.perf_report(
    [
        _cfg(
            f"layer-norm-backward-M4096-{str(dtype).split('.')[-1]}-GBps",
            [512, 1024, 2048, 4096, 8192, 12288, 16384],
            ["cutile", "liger_cutile", "pytorch"],
            M=4096,
            dtype=dtype,
        )
        for dtype in [torch.bfloat16, torch.float16]
    ]
)
def bench_layer_norm_backward_2d(M, N, dtype, backend, device=DEVICE):
    """Normalize over the last dim of an (M, N) input."""
    return run_backward((M, N), (N,), 1, 2, dtype, backend, device)


@triton.testing.perf_report(
    [
        _cfg(
            f"layer-norm-backward-NCW-B32-C256-{str(dtype).split('.')[-1]}-GBps",
            [256, 1024, 4096],
            ["cutile", "pytorch"],
            B=32,
            C=256,
            dtype=dtype,
        )
        for dtype in [torch.bfloat16]
    ]
)
def bench_layer_norm_backward_ncw(B, C, N, dtype, backend, device=DEVICE):
    """Normalize over the middle dim of a (B, C, N) input, the NCHW case."""
    return run_backward((B, C, N), (C,), 1, 2, dtype, backend, device)


if __name__ == "__main__":
    bench_layer_norm_backward_2d.run(print_data=True)
    bench_layer_norm_backward_ncw.run(print_data=True)
