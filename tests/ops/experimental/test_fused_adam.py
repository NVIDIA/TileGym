# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

import math
import struct

import pytest
import torch

import tilegym
from tilegym.backend import is_backend_available

if is_backend_available("cutile"):
    from tilegym.ops.cutile.experimental import fused_adam as fa
else:
    fa = None

from ... import common

DEVICE = "cuda"
HP = dict(beta1=0.9, beta2=0.999, eps=1e-8)
# odd sizes: partial tiles, 1-element tensors, sizes around tile boundaries, 2D params
SHAPES = [(1,), (7,), (1000,), (1023,), (1024,), (1025,), (4097,), (33, 17), (128, 130), (2048,), (300, 64)]
ZERO_GRAD = 3  # this tensor always gets an all-zero gradient
SPECIAL = 6  # with specials=True this tensor gets inf / -inf / nan / signed zeros / subnormals
DTYPE_PAIRS = [
    (torch.float32, torch.float32),
    (torch.bfloat16, torch.bfloat16),
    (torch.float16, torch.float16),
    (torch.bfloat16, torch.float32),
    (torch.float16, torch.float32),
]
VARIANTS = [(False, 0.0), (False, 0.01), (True, 0.01), (True, 0.0)]  # (adamw, weight_decay)


def _f32(x):
    """A Python float rounded to the nearest fp32 value."""
    return struct.unpack("f", struct.pack("f", x))[0]


def _lr(step):
    """A different lr every step, large enough that 16-bit params near 0.02 visibly change."""
    return 1e-3 * (2.0 + math.cos(2.0 * math.pi * step / 20))


def reference_step(p, g, m, v, step, lr, beta1, beta2, eps, weight_decay, adamw, fp32_scalars=False):
    """One Adam / AdamW step in float64 from the stored inputs.

    Returns the new (p, m, v) and, for each, the magnitude of the terms that formed it: rounding
    error scales with those, not with the result, so cancellation (g + wd * p with opposite signs,
    momentum after a sign flip) is covered. fp32_scalars=True models torch's CUDA fused kernel,
    which rounds lr, betas, eps and weight decay to fp32 before forming 1 - beta and the bias
    corrections."""
    if fp32_scalars:
        lr, beta1, beta2, eps, weight_decay = (_f32(x) for x in (lr, beta1, beta2, eps, weight_decay))
    wd = weight_decay
    p, g, m, v = (x.double() for x in (p, g, m, v))
    if wd == 0.0:
        p_dec, ge, g_mag = p, g, g.abs()
    elif adamw:
        p_dec, ge, g_mag = p * (1 - lr * wd), g, g.abs()
    else:
        p_dec, ge, g_mag = p, g + p * wd, g.abs() + wd * p.abs()
    m_new = beta1 * m + (1 - beta1) * ge
    v_new = beta2 * v + (1 - beta2) * ge * ge
    denom = v_new.sqrt() / math.sqrt(1 - beta2**step) + eps
    step_size = lr / (1 - beta1**step)
    update = step_size * m_new / denom
    p_new = p_dec - update
    m_scale = beta1 * m.abs() + (1 - beta1) * g_mag
    v_scale = beta2 * v + (1 - beta2) * g_mag * g_mag
    update_scale = step_size * m_scale / denom + update.abs() * v_scale / v_new.clamp_min(
        torch.finfo(torch.float64).tiny
    )
    return (p_new, m_new, v_new), (p.abs() + update_scale, m_scale, v_scale)


def error_bound(scale, dtype, k):
    """k machine epsilons of the storage dtype times the term magnitude, plus two of its smallest
    subnormals (values that underflow in fp16 are not flagged)."""
    fi = torch.finfo(dtype)
    return k * fi.eps * scale + 2 * fi.tiny * fi.eps


def assert_matches(what, got, want, limit):
    """Elementwise check of `got` (storage dtype) against `want` (float64).

    Non-finite values are compared by category, never through err > limit (inf > inf is False):
    if either side is inf / nan after rounding to the storage dtype, both must be the same special
    value; if both are finite, the error must be within a finite limit."""
    want_st = want.to(got.dtype)
    fin_w, fin_g = torch.isfinite(want_st), torch.isfinite(got)
    same_special = ~fin_w & ~fin_g & ((got == want_st) | (got.isnan() & want_st.isnan()))
    err = (got.double() - want).abs()
    finite_bad = fin_w & fin_g & (~torch.isfinite(limit) | (err > limit))
    special_bad = (~fin_w | ~fin_g) & ~same_special
    bad = finite_bad | special_bad
    if bad.any():
        i = int(bad.flatten().nonzero()[0])
        kind = "special-value mismatch" if bool(special_bad.flatten()[i]) else "error over the bound"
        raise AssertionError(
            f"{what}: {int(bad.sum())} bad elements; first at flat index {i} ({kind}): got "
            f"{got.flatten()[i].item():.6e}, want {want.flatten()[i].item():.6e}, limit {limit.flatten()[i].item():.2e}"
        )


class Test_FusedAdam(common.PyTestCase):
    _backends = ["cutile"]

    def _use(self, backend):
        if tilegym.is_backend_available(backend):
            tilegym.set_backend(backend)
        else:
            pytest.skip(f"Backend {backend} is not available")
        self.setUp()

    @staticmethod
    def _make(shapes, pdt, sdt, nonzero_state, specials=False, seed=0):
        gen = torch.Generator(device=DEVICE).manual_seed(seed)
        params = []
        for s in shapes:
            base = 1.0 if s == (2048,) else 0.0  # one norm-like weight near 1, the rest near 0
            params.append((torch.randn(s, device=DEVICE, generator=gen) * 0.02 + base).to(pdt))
        if specials:
            fi = torch.finfo(pdt)
            vals = [math.inf, -math.inf, math.nan, 0.0, -0.0, fi.tiny * fi.eps, -fi.tiny, 1e4]
            params[SPECIAL][: len(vals)] = torch.tensor(vals, device=DEVICE).to(pdt)
        exp_avg, exp_avg_sq = fa.fused_adam_state(params, state_dtype=sdt)
        if nonzero_state:
            for m, v in zip(fa.fused_adam_state_views(params, exp_avg), fa.fused_adam_state_views(params, exp_avg_sq)):
                m.copy_(torch.randn(m.shape, device=DEVICE, generator=gen) * 0.01)
                v.copy_((torch.randn(v.shape, device=DEVICE, generator=gen) * 0.01) ** 2)
        return params, exp_avg, exp_avg_sq

    @staticmethod
    def _grads(shapes, pdt, step, specials=False, seed=0):
        gen = torch.Generator(device=DEVICE).manual_seed(seed * 1000 + step)
        scale = 0.05 * (10.0 if step % 5 == 0 else 1.0)  # every 5th step: 10x larger
        sign = -1.0 if step % 7 == 0 else 1.0  # every 7th step: flipped sign
        grads = []
        for i, s in enumerate(shapes):
            g = torch.randn(s, device=DEVICE, generator=gen) * scale * sign
            if i == ZERO_GRAD:
                g.zero_()
            grads.append(g.to(pdt))
        if specials:
            fi = torch.finfo(pdt)
            vals = [math.inf, -math.inf, math.nan, 0.0, -0.0, fi.tiny * fi.eps]
            grads[SPECIAL][20 : 20 + len(vals)] = torch.tensor(vals, device=DEVICE).to(pdt)
        return grads

    def _run(self, shapes, pdt, sdt, adamw, wd, nonzero_state, steps, specials=False, **cfg):
        """Run `steps` steps and check every one of them, for every tensor, against the float64
        reference and (when param and state dtypes match) torch's own fused kernel."""
        params, exp_avg, exp_avg_sq = self._make(shapes, pdt, sdt, nonzero_state, specials)
        m_views = fa.fused_adam_state_views(params, exp_avg)
        v_views = fa.fused_adam_state_views(params, exp_avg_sq)
        k = 16 if pdt == torch.float32 and sdt == torch.float32 else 4
        use_torch = pdt == sdt and not specials
        min_changed = 1.0
        for step in range(1, steps + 1):
            lr = _lr(step)
            grads = self._grads(shapes, pdt, step, specials)
            before = [(p.clone(), g, m.clone(), v.clone()) for p, g, m, v in zip(params, grads, m_views, v_views)]
            if use_torch:
                tp, tm, tv = (
                    [b[0].clone() for b in before],
                    [b[2].clone() for b in before],
                    [b[3].clone() for b in before],
                )
                steps_t = [torch.full((), float(step), device=DEVICE) for _ in params]
                torch_fn = torch._fused_adamw_ if adamw else torch._fused_adam_
                torch_fn(
                    tp, list(grads), tm, tv, [], steps_t, lr=lr, weight_decay=wd, amsgrad=False, maximize=False, **HP
                )

            tilegym.ops.fused_adam(
                params, grads, exp_avg, exp_avg_sq, step, lr, weight_decay=wd, adamw=adamw, **HP, **cfg
            )

            changed = total = 0
            for i, (p0, g0, m0, v0) in enumerate(before):
                ref, scales = reference_step(p0, g0, m0, v0, step, lr, weight_decay=wd, adamw=adamw, **HP)
                got = (params[i], m_views[i], v_views[i])
                for name, gt, want, sc in zip(("param", "exp_avg", "exp_avg_sq"), got, ref, scales):
                    assert_matches(
                        f"step {step}, tensor {i} {tuple(p0.shape)}, {name} vs float64 reference",
                        gt,
                        want,
                        error_bound(sc, gt.dtype, k),
                    )
                if use_torch:
                    # |ours - torch| <= |ours - exact| + |exact - torch's fp32-scalar model| + |model - torch|
                    ref_t, _ = reference_step(
                        p0, g0, m0, v0, step, lr, weight_decay=wd, adamw=adamw, fp32_scalars=True, **HP
                    )
                    # documented difference: torch's CUDA fused AdamW turns inf params into nan
                    keep = ~torch.isinf(p0) if (adamw and wd != 0.0) else torch.ones_like(p0, dtype=torch.bool)
                    for j, (name, gt, want) in enumerate(
                        zip(("param", "exp_avg", "exp_avg_sq"), got, (tp[i], tm[i], tv[i]))
                    ):
                        lim = 2 * error_bound(scales[j], gt.dtype, k) + (ref[j] - ref_t[j]).abs()
                        msk = keep if name == "param" else torch.ones_like(keep)
                        assert_matches(
                            f"step {step}, tensor {i}, {name} vs torch fused", gt[msk], want.double()[msk], lim[msk]
                        )
                if i != ZERO_GRAD:
                    changed += int((ref[0].to(pdt) != p0).sum())
                    total += p0.numel()
            min_changed = min(min_changed, changed / total)
        # the checks only mean something if the update is visible in the stored dtype
        assert min_changed >= 0.3, f"test is vacuous: only {min_changed:.0%} of params changed on some step"

    @pytest.mark.parametrize("pdt, sdt", DTYPE_PAIRS, ids=lambda x: str(x).split(".")[-1])
    @pytest.mark.parametrize("adamw, weight_decay", VARIANTS)
    @pytest.mark.parametrize("nonzero_state", [False, True])
    @pytest.mark.parametrize("backend", _backends)
    def test_op(self, pdt, sdt, adamw, weight_decay, nonzero_state, backend):
        self._use(backend)
        self._run(SHAPES, pdt, sdt, adamw, weight_decay, nonzero_state, steps=12)

    @pytest.mark.parametrize(
        "pdt, sdt",
        [(torch.float32, torch.float32), (torch.bfloat16, torch.float32)],
        ids=lambda x: str(x).split(".")[-1],
    )
    @pytest.mark.parametrize("backend", _backends)
    def test_op_100_steps(self, pdt, sdt, backend):
        self._use(backend)
        self._run(SHAPES, pdt, sdt, True, 0.01, True, steps=100)

    @pytest.mark.parametrize(
        "pdt, sdt",
        [(torch.float32, torch.float32), (torch.bfloat16, torch.float32)],
        ids=lambda x: str(x).split(".")[-1],
    )
    @pytest.mark.parametrize("adamw, weight_decay", VARIANTS)
    @pytest.mark.parametrize("backend", _backends)
    def test_op_special_values(self, pdt, sdt, adamw, weight_decay, backend):
        self._use(backend)
        self._run(SHAPES, pdt, sdt, adamw, weight_decay, True, steps=3, specials=True)

    @pytest.mark.parametrize(
        "cfg",
        [
            dict(num_blocks=1),  # one block walks every tile
            dict(num_blocks=7),
            dict(num_blocks=100000),  # more blocks than tiles
            dict(tile=256),
            dict(tile=4096),
            dict(tile=1024, latency=0, occupancy=0),
        ],
        ids=lambda c: ",".join(f"{k}={v}" for k, v in c.items()),
    )
    @pytest.mark.parametrize("backend", _backends)
    def test_op_kernel_configs(self, cfg, backend):
        self._use(backend)
        self._run(SHAPES, torch.bfloat16, torch.float32, True, 0.01, True, steps=3, **cfg)

    @pytest.mark.parametrize("backend", _backends)
    def test_op_many_tensors(self, backend):
        self._use(backend)
        shapes = [(4096,)] * 2000 + [(17,)] * 300
        self._run(shapes, torch.bfloat16, torch.bfloat16, True, 0.01, True, steps=3)

    @pytest.mark.parametrize("backend", _backends)
    def test_state_views(self, backend):
        self._use(backend)
        params = [torch.randn(s, device=DEVICE) for s in SHAPES]
        exp_avg, exp_avg_sq = fa.fused_adam_state(params, state_dtype=torch.float32)
        views = fa.fused_adam_state_views(params, exp_avg)
        assert [v.shape for v in views] == [p.shape for p in params]
        grads = [torch.ones_like(p) for p in params]
        tilegym.ops.fused_adam(params, grads, exp_avg, exp_avg_sq, 1, 1e-3)
        # after one step from zero state, exp_avg = (1 - beta1) * grad everywhere, seen through the views
        for v in views:
            torch.testing.assert_close(v, torch.full_like(v, 0.1))
        assert exp_avg_sq.numel() % fa.STATE_ALIGN == 0

    @pytest.mark.parametrize("backend", _backends)
    def test_input_validation(self, backend):
        self._use(backend)
        params = [torch.randn(10, device=DEVICE), torch.randn(3, 4, device=DEVICE)]
        grads = [torch.randn_like(p) for p in params]
        m, v = fa.fused_adam_state(params)
        ok = dict(step=1, lr=1e-3)
        cases = [
            (dict(grads=grads[:1]), "params and"),
            (dict(grads=[grads[0], torch.randn(5, 4, device=DEVICE)]), "grad shape"),
            (dict(grads=[grads[0], None]), "None"),
            (dict(grads=[grads[0], grads[1].half()]), "dtype"),
            (dict(grads=[grads[0], torch.randn(3, 4, device=DEVICE).t().contiguous().t()]), "contiguous"),
            (dict(params=[params[0], params[1].half()]), "one dtype"),
            (dict(exp_avg=m[:-1]), "elements"),
            (dict(step=0), "step"),
            (dict(tile=3000), "tile"),
        ]
        for override, msg in cases:
            args = dict(params=params, grads=grads, exp_avg=m, exp_avg_sq=v, **ok)
            args.update(override)
            with pytest.raises(ValueError, match=msg):
                tilegym.ops.fused_adam(**args)
        with pytest.raises(ValueError, match="dtype"):
            fa.fused_adam_state([torch.randn(4, device=DEVICE, dtype=torch.float64)])
        with pytest.raises(TypeError, match="unexpected"):
            tilegym.ops.fused_adam(params, grads, m, v, 1, 1e-3, tiles=1024)
