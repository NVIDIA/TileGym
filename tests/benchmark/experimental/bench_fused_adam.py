# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

"""Benchmark: tilegym.ops.fused_adam (one AdamW step), cuTile vs PyTorch's fused multi-tensor AdamW kernel
(registered as the "torch" backend of the same op, run on per-parameter views of the same flat state).

GPU time only (torch.profiler, L2 flushed between reps). Host time is not included: with thousands of
small tensors, ct.launch's per-list-entry submission cost dominates the cuTile wall time, which is
reported in the PR rather than here. Both sides run the same step (step=1) every rep.
"""

import functools
import sys
from pathlib import Path

import torch
import triton

# run_all_json.py runs each benchmark from its own folder, so add tests/benchmark for bench_utils
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bench_utils import profile_with_l2flush

import tilegym
from tilegym.backend import is_backend_available
from tilegym.backend import register_impl

if is_backend_available("cutile"):
    from tilegym.ops.cutile.experimental.fused_adam import fused_adam_state
    from tilegym.ops.cutile.experimental.fused_adam import fused_adam_state_views
else:
    fused_adam_state = None
    fused_adam_state_views = None

DEVICE = triton.runtime.driver.active.get_active_torch_device()
LR, BETA1, BETA2, EPS, WD = 1e-3, 0.9, 0.999, 1e-8, 0.01


def tinyllama_shapes(layers, hidden=2048, inter=5632, vocab=32000, n_heads=32, n_kv=4):
    """Parameter shapes of a TinyLlama-1.1B-style model (grouped-query attention) with `layers` layers."""
    kv = hidden // n_heads * n_kv
    shapes = [(vocab, hidden)]
    for _ in range(layers):
        shapes += [(hidden, hidden), (kv, hidden), (kv, hidden), (hidden, hidden)]  # q, k, v, o
        shapes += [(inter, hidden), (inter, hidden), (hidden, inter)]  # gate, up, down
        shapes += [(hidden,), (hidden,)]  # norms
    return shapes + [(hidden,), (vocab, hidden)]


@functools.lru_cache(maxsize=None)
def _step_tensor(step, device):
    return torch.full((), float(step), device=device)


def reference_fused_adam(
    params,
    grads,
    exp_avg,
    exp_avg_sq,
    step,
    lr,
    beta1=0.9,
    beta2=0.999,
    eps=1e-8,
    weight_decay=0.0,
    adamw=True,
    **kwargs,
):
    """PyTorch's fused multi-tensor Adam / AdamW kernel on per-parameter views of the same flat state."""
    exp_avgs = fused_adam_state_views(params, exp_avg)
    exp_avg_sqs = fused_adam_state_views(params, exp_avg_sq)
    steps = [_step_tensor(step, params[0].device)] * len(params)
    fn = torch._fused_adamw_ if adamw else torch._fused_adam_
    fn(
        params,
        grads,
        exp_avgs,
        exp_avg_sqs,
        [],
        steps,
        lr=lr,
        beta1=beta1,
        beta2=beta2,
        weight_decay=weight_decay,
        eps=eps,
        amsgrad=False,
        maximize=False,
    )


if fused_adam_state_views is not None:
    register_impl("fused_adam", "torch")(reference_fused_adam)


def make_inputs(shapes, param_dtype, state_dtype, device):
    torch.manual_seed(0)
    params = [torch.randn(s, device=device).to(param_dtype).mul_(0.02) for s in shapes]
    grads = [torch.randn(s, device=device).to(param_dtype).mul_(0.01) for s in shapes]
    exp_avg, exp_avg_sq = fused_adam_state(params, state_dtype=state_dtype)
    return params, grads, exp_avg, exp_avg_sq


def run(shapes, param_dtype, state_dtype, backend, device, check):
    params, grads, exp_avg, exp_avg_sq = make_inputs(shapes, param_dtype, state_dtype, device)

    def fn(backend=backend):
        tilegym.ops.fused_adam(params, grads, exp_avg, exp_avg_sq, 1, LR, BETA1, BETA2, EPS, WD, True, backend=backend)

    if check and backend == "cutile" and param_dtype == state_dtype:
        # one step of each from the same start; only the kernel under test is checked
        ref_p, ref_m = [p.clone() for p in params], exp_avg.clone()
        ref_v = exp_avg_sq.clone()
        tilegym.ops.fused_adam(params, grads, exp_avg, exp_avg_sq, 1, LR, BETA1, BETA2, EPS, WD, True, backend="cutile")
        tilegym.ops.fused_adam(ref_p, grads, ref_m, ref_v, 1, LR, BETA1, BETA2, EPS, WD, True, backend="torch")
        tol = dict(rtol=1e-5, atol=1e-7) if param_dtype == torch.float32 else dict(rtol=2e-2, atol=1e-5)
        for a, b in zip(params, ref_p):
            torch.testing.assert_close(a, b, **tol)
        torch.testing.assert_close(exp_avg, ref_m, **tol)
        torch.testing.assert_close(exp_avg_sq, ref_v, **tol)

    ms = profile_with_l2flush(fn)
    n = sum(p.numel() for p in params)
    p_bytes = torch.tensor([], dtype=param_dtype).element_size()
    s_bytes = torch.tensor([], dtype=state_dtype).element_size()
    total_bytes = n * (3 * p_bytes + 4 * s_bytes)  # read p, g, m, v; write p, m, v
    return total_bytes * 1e-9 / (ms * 1e-3)


def available(backends):
    return [b for b in backends if b != "cutile" or is_backend_available("cutile")]


def _cfg(plot_name, x_name, x_vals, backends, **args):
    backends = available(backends)
    names = {"cutile": "CuTile", "torch": "PyTorch fused"}
    styles = {"cutile": ("blue", "-"), "torch": ("green", "-")}
    return triton.testing.Benchmark(
        x_names=[x_name],
        x_vals=x_vals,
        line_arg="backend",
        line_vals=backends,
        line_names=[names[b] for b in backends],
        styles=[styles[b] for b in backends],
        ylabel="GB/s",
        plot_name=plot_name,
        args=args,
    )


@triton.testing.perf_report(
    [
        _cfg(
            f"fused-adamw-tinyllama-shapes-{str(dtype).split('.')[-1]}-GBps",
            "layers",
            [2, 8, 22],
            ["cutile", "torch"],
            dtype=dtype,
        )
        for dtype in [torch.bfloat16, torch.float32]
    ]
)
def bench_fused_adamw_model(layers, dtype, backend, device=DEVICE):
    """A TinyLlama-1.1B-style parameter set (22 layers = 1.1B params)."""
    return run(tinyllama_shapes(layers), dtype, dtype, backend, device, check=layers == 2)


@triton.testing.perf_report(
    [_cfg("fused-adamw-many-small-tensors-bfloat16-GBps", "num_tensors", [100, 500, 2000], ["cutile", "torch"])]
)
def bench_fused_adamw_many_tensors(num_tensors, backend, device=DEVICE):
    """num_tensors tensors of 4096 elements each."""
    return run([(4096,)] * num_tensors, torch.bfloat16, torch.bfloat16, backend, device, check=num_tensors == 100)


@triton.testing.perf_report(
    [_cfg("fused-adamw-tinyllama-shapes-bf16-params-fp32-state-GBps", "layers", [2, 8, 22], ["cutile"])]
)
def bench_fused_adamw_fp32_state(layers, backend, device=DEVICE):
    """bfloat16 params with float32 optimizer state (torch's fused kernel keeps state in the param dtype)."""
    return run(tinyllama_shapes(layers), torch.bfloat16, torch.float32, backend, device, check=False)


if __name__ == "__main__":
    bench_fused_adamw_model.run(print_data=True)
    bench_fused_adamw_many_tensors.run(print_data=True)
    bench_fused_adamw_fp32_state.run(print_data=True)
