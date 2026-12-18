---
id: kernel-softmax
kind: kernel
title: Row softmax (forward and backward)
summary: Batch of independent row reductions plus elementwise normalization; passes-over-the-row, occupancy-vs-row-width, and host dispatch between kernel variants dominate, with online accumulation replacing a full pass at wide rows.
---

<!--- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. --->

<!--- SPDX-License-Identifier: MIT --->

# Row softmax (forward and backward)

## What it computes

Row-wise softmax over a 2D tensor `(n_rows, n_cols)`:

```
forward:   y[i, :] = exp(x[i, :] - max(x[i, :])) / sum(exp(x[i, :] - max(x[i, :])))
backward:  dx[i, :] = y[i, :] * (dy[i, :] - sum(y[i, :] * dy[i, :]))
```

The max subtraction is mandatory for numerical stability on unbounded inputs (attention-style
kernels with a range proof on the scores can elide it — `tech-softmax-max-elision`). Accumulation is fp32 regardless of I/O
dtype — every kernel converts on load. In the forward kernels padded lanes arrive as `-inf` so they
drop out of both statistics; the backward kernels pad with zero, which drops out of the `y·dy` sum.
The gather-persistent kernel shows both forward conventions plus the grid-stride row loop — see `reference/softmax-persistent-row-loop.md`.

Forward needs two
row statistics with a dependency between them (max, then sum of shifted exponentials); backward needs
only one (the `y·dy` dot product), which makes backward structurally simpler than forward.

## Computational shape

A batch of independent per-row pipelines: reduce → broadcast → elementwise map → store. Rows never
interact, so the grid parallelizes over rows and all interesting structure is *within* a row. The
two-statistic dependency chain forces one of three shapes:

1. **Full-row residency** — the whole row in one tile; both reductions are register-local, one read
   and one write per element. Only viable while the tile fits the register/SMEM budget.
2. **Multi-pass** — re-read the row once per statistic: max pass, sum pass, normalize pass (three
   reads, one write). The chunked kernel (`cutile/softmax.py`) is this shape.
3. **Online (streaming)** — a single pass maintains a running max `m` and running sum `l`, rescaling
   the sum when the max improves; a second pass normalizes. Two reads, one write — one full-row read
   cheaper than multi-pass, at the cost of one extra `exp` per chunk. `_online_softmax_kernel`
   (`cutile/softmax.py`) walks the row in fixed-width tiles and runs the normalize pass from the last
   tile back, so the most recently read tiles are likely still in L2. The accumulator update — see
   `reference/softmax-online-max.md`.

Backward needs only a single reduction (`sum(y·dy)`), so its pass count follows the selected
kernel: `_online_softmax_kernel_backward` is a two-pass tiled kernel (pass 1 accumulates
`sum(y·dy)`, pass 2 emits `y·(dy - sum)`, no rescaling) launched on a persistent grid capped at
`min(2 × SMs, n_rows)`, which bounds the rows in flight and can help keep `(y, dy)` in L2 for the
second pass; `_softmax_kernel_backward` and `_softmax_kernel_backward_tma` are single-pass
one-block-per-row kernels that hold the whole row in one tile (all in `cutile/softmax.py`).

The op is memory-bound at the wide end (traffic = passes × row bytes) and launch/occupancy-bound at
the narrow end; in between, fp32 `exp` throughput and the reduction dependency can become visible.

## What dominates performance

- **Number of full passes over the row.** The minimum is one read + one write for forward; every
  extra statistic pass adds a full row read. Once rows exceed register residency, the choice among
  full-row, online two-pass, and chunked three-pass directly sets global-memory traffic — measure
  the crossover on the target GPU and toolchain rather than assuming a fixed cutoff.
- **Occupancy and launch-hint tuning.** Wider rows mean bigger tiles, more registers/SMEM per CTA,
  and fewer resident CTAs. The gather and TMA launchers (forward and single-tile backward) search a
  small set of launch hints on first use (unless autotuning is disabled) and cache the winner per
  device, dtype, and shape; for the
  narrow gather kernel the set also spans the grid regime (a persistent `min(NUM_SM * 4, n_rows)`
  grid or one block per row). The full-row TMA forward uses the selected occupancy for both the
  compiler hint and the persistent-grid multiplier (`min(NUM_SM * occupancy, n_rows)`); the online
  kernels launch with fixed hints (plus an arch-specific override for backward on SM107; all in
  `cutile/softmax.py`).
  Register and shared-memory pressure generally favor lower occupancy as row width grows, but the
  winner can be non-monotonic because grid-wave and compiler effects also matter. Autotuning adapts
  those effects to the installed compiler instead of encoding version-specific shape tiers.
- **Host variant dispatch.** The repo keeps five forward kernels alive — gather-persistent,
  one-CTA-per-row register-cached (`use_multi_wave`), full-row TMA persistent (`use_tma`), chunked
  three-pass (`use_chunked`), and online two-pass (`use_online`). `_Softmax.forward`
  (`cutile/softmax.py`) does **not** implement an automatic multi-band router: it dispatches by
  caller flags in `if`/`elif` order (`use_multi_wave` → `use_chunked` → `use_tma` → `use_online` →
  default gather), asserts `not (use_tma and use_chunked)`, and on pre-SM90 warns and falls back
  from `use_tma=True` to the non-TMA path. Only when `use_online` is unset (`None`) does autograd
  default it via `n_cols >= 16384`; the TMA launchers (`_launch_softmax_kernel_tma` and
  `_launch_softmax_backward_kernel_tma`) defer to the online kernels whenever the resolved
  `use_online` is `True`, so `use_tma=True` reaches `_softmax_kernel_tma` /
  `_softmax_kernel_backward_tma` only when `use_online` resolves to `False` (their own `32768`
  thresholds apply only to direct calls with `use_online=None`, since autograd forwards its
  resolved boolean). Treat those thresholds as shape/arch/toolchain-sensitive defaults to
  re-measure rather than fixed winner bands.
- **Tile rounding and padding.** Full-row kernels use `TILE_SIZE = next_power_of_2(n_cols)`, so a
  non-power-of-two row wastes up to half its lanes; padded lanes load as `-inf` (`padding_mode NEG_INF`
  / `padding_value=-math.inf`, as in the gather snippet, `reference/softmax-persistent-row-loop.md`) so
  `max` ignores them and `exp(-inf) = 0` drops out of the sum. Compile-time bounds-check elision
  depends on the kernel: the full-row gather kernels (`_softmax_kernel`,
  `_softmax_kernel_multi_wave_full_row_reg_cached_ldg`, `_softmax_kernel_backward`) elide checks when
  `TILE_SIZE == N` (exact power of two; see `reference/softmax-bounds-check.md`), the online kernels
  check `(N_COLS % TILE_SIZE) != 0` (exact tile-width divisibility), and `_softmax_kernel_chunked`
  always keeps `check_bounds=True`.
- **Grid regime: persistent vs one-CTA-per-row.** Grid-stride persistent scheduling amortizes launch
  and setup when `n_rows >> num_SMs`; a one-block-per-row grid ("multi-wave") is simpler and can win
  when rows are few or the loop overhead matters (`_softmax_kernel_multi_wave_full_row_reg_cached_ldg`
  in `cutile/softmax.py`).

## Applicable techniques

- **Online (streaming) reduction** — replaces one full-row pass with a rescaled running accumulator;
  applies to forward only (backward's single statistic gains nothing from rescaling).
- **Persistent grid-stride scheduling** (`tech-persistent-grid`) — decouples grid size from `n_rows`;
  pair the grid multiple with the kernel's selected occupancy.
- **Occupancy autotuning** (`tech-occupancy`) — search a bounded set and cache the winner instead of
  accepting the compiler default or encoding compiler-version-specific shape tiers.
- **TMA vs gather loads** (`tech-tma-load`) — full-row `ct.load` with padding mode vs `ct.gather` with
  index tiles; both paths exist and the winner is shape-, arch-, and toolchain-dependent.
- **Compile-time bounds-check elision** — use a constexpr check flag (`TILE_SIZE != N` on full-row
  gather kernels, `(N_COLS % TILE_SIZE) != 0` on tiled online kernels) so aligned widths skip
  per-lane predication.
- **Host-side variant dispatch** — expose explicit variant flags and re-measured width defaults
  (with capability fallbacks such as pre-SM90 TMA fallback) rather than hardcoding permanent
  winner bands.

## Where it lives

- Dispatch: `softmax` in `src/tilegym/ops/ops.py`.
- cuTile implementation (forward, backward, all variants + routing):
  `src/tilegym/ops/cutile/softmax.py`.
- Tests: `tests/ops/test_softmax.py` (`Test_Softmax`, forward and backward; TMA / chunked / multi-wave
  parametrized; `test_perf_online_softmax` forces the online path).
