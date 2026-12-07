---
id: kernel-fft
kind: kernel
title: FFT (batched, tensor-factorized)
summary: Batched 1D complex FFT as three small-DFT matmul stages with twiddle multiplies and in-tile permutes — packing layout and twiddle reuse across the batch tile set the perf floor.
---

<!--- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. --->

<!--- SPDX-License-Identifier: MIT --->

# FFT (batched, tensor-factorized)

## What it computes

A batched 1D complex FFT of size N, decomposed as N = F0 · F1 · F2 (a three-level Cooley–Tukey
factorization). Instead of a log2(N)-deep butterfly network, the transform runs as three stages, each of
which is a small complex matmul against a precomputed F_i × F_i DFT matrix, with an element-wise
twiddle multiply and a dimension permute between stages (`fft_kernel`, `src/tilegym/ops/cutile/fft.py`).
The DFT matrices W0/W1/W2 and inter-stage twiddle factors T0/T1 are precomputed by the caller and passed
in as tensors (dispatch signature in `src/tilegym/ops/ops.py`; twiddle construction in
`tests/ops/test_fft.py`).

Supported problem points in the test grid: decompositions (16,16,16) and (8,8,16) — N = 4096 and 1024 —
in complex32 with fp16 DFT/twiddle matrices, batch sizes from 2 to 16384, checked against `torch.fft.fft`
(`tests/ops/test_fft.py`).

## Computational shape

- **Butterfly recast as batched small GEMMs.** Each stage contracts one factor axis with its DFT matrix:
  reshape to (BS, F_i, N/F_i), complex-multiply as four real matmuls, twiddle, permute the factor axes,
  repeat. Stage 0's complex product — see `reference/fft-butterfly-complex-matmul.md`.

  This converts a
  latency-bound shuffle network into MMA-shaped work — the reason the whole kernel is viable in a tile
  language at all.
- **One CTA owns the whole transform for a batch tile.** The batch tile `BS` is a caller argument and
  the host derives the grid from it, `grid = (math.ceil(batch / BS), 1, 1)`
  (`src/tilegym/ops/cutile/fft.py`; see `reference/fft-row-block-size.md`). The input tile is loaded
  once, all three stages run on live tiles (reshape/permute/extract, no global-memory round trips between
  stages), and the result is stored once.
  Work per batch row is N·(F0+F1+F2) complex MACs versus N² for a dense DFT.
- **Packing dimensions.** Real/imaginary parts are interleaved (`torch.view_as_real`) and viewed as
  (batch, N·2/D, D). The host sets `D = N * 2` — one tile row per interleaved row — so each CTA loads a
  (BS, 1, 2N) tile and reshapes it to (BS, N, 2) before splitting real and imaginary parts
  (`src/tilegym/ops/cutile/fft.py`). The packed last dim, not N, is what the load/store path sees.
- **Twiddle reuse.** W0/W1/W2 (each F_i × F_i) and T0/T1 are loaded once per CTA and reused across all BS
  rows of the batch tile; T1 needs only (F1, F2) rather than the full product because the pattern repeats
  across the remaining axis (`tests/ops/test_fft.py`). Raising BS amortizes these fixed loads over more
  rows.
- **Permutes are in-tile data movement.** The inter-stage `ct.permute`/`ct.reshape` chain
  (`src/tilegym/ops/cutile/fft.py`) is register/shared-memory traffic scheduled by
  the compiler — the classic FFT "bit-reversal" cost shows up here as tile-layout churn, not as global
  transactions.

## What dominates performance

- **Small-matmul efficiency.** The contraction matrices are only F_i × F_i (16×16 for the (16,16,16)
  split of N = 4096) — far below MMA-sweet tile sizes, so per-stage efficiency depends on how well the
  compiler maps thin factor axes onto MMA tiles and keeps the four-real-matmul complex product fused.
  Skewing the factorization (e.g. (32,16,8) vs (16,16,16)) changes every stage's matmul shape at
  constant N.
- **Register/shared footprint of whole-transform-in-one-CTA.** All of X_r/X_i plus three W tiles and two T
  tiles are live simultaneously; BS multiplies that footprint. BS and the occupancy hint are caller
  arguments — the host applies occupancy through `replace_hints` (`src/tilegym/ops/cutile/fft.py`) — and
  the test grid sweeps BS ∈ {1,2,4,8} × occupancy ∈ {1,2,3,4} (`tests/ops/test_fft.py`). The BS↑
  (twiddle amortization) vs occupancy↓ (footprint) tradeoff is the kernel's principal tuning axis.
- **The packed load/store path.** One big load and one big store per CTA move all payload bytes. Every
  load and store in the kernel passes `allow_tma=False`: each tile is loaded once and consumed from
  registers, so the kernel uses plain vector loads and stores instead of TMA
  (`src/tilegym/ops/cutile/fft.py`). How those accesses vectorize is set by the (N·2/D, D) packing.
  Layout experiments dominate over arithmetic ones for small F.
- **Persistent-scheduling candidate.** The workload consists of uniform, independent tiles with
  shared invariant operands (the W/T matrices). The shipped launcher uses `ceil(batch / BS)` CTAs
  (one per batch tile), and large batches (up to 16384 rows in tests, `tests/ops/test_fft.py`)
  create far more tiles than SMs. A persistent tile-stride loop is therefore a candidate worth
  measuring: it can amortize invariant W/T loads once per persistent CTA rather than once per tile,
  but must be weighed against live-range, register-pressure, and occupancy tradeoffs.
- **Caller-side twiddle precomputation** keeps the trigonometry out of the kernel: the caller builds the
  W/T tables (`F0² + F1² + F2² + N + F1·F2` complex entries — `O(N)` for balanced factorizations such
  as the tested splits, though `F_i²` terms can grow faster than `N` for heavily skewed factors) once
  with torch ops — `make_twiddles` in `tests/ops/test_fft.py` — and the kernel never evaluates `exp`.

## Applicable techniques

- `tech-tile-size` — BS (batch rows per CTA) is the tile knob; it trades twiddle amortization
  against register pressure and occupancy.
- `tech-occupancy` — large live-tile footprint keeps natural occupancy low; sweep it jointly with BS
  (`tests/ops/test_fft.py`).
- `tech-tma-load` / `tech-tma-store-disable` — a case where TMA is turned off on every load and store
  (the packed load/store path above). The op's `atom` argument is only a load-path hint, and the cuTile
  backend ignores it (`src/tilegym/ops/ops.py`).
- `tech-persistent-grid` — uniform independent tiles + invariant W/T operands fit a tile-stride loop
  when batch ≫ SM count.
- (BS, occupancy, decomposition) is a small, well-defined autotune space; the
  decomposition itself is a legal tuning axis at constant N.
- `tech-copy-batching` — W/T matrices are caller-precomputed tensors; keep their construction cached
  across calls rather than rebuilt per launch.

## Where it lives

| What | Path |
|---|---|
| cuTile kernel + host launcher | `src/tilegym/ops/cutile/fft.py` |
| Dispatch registration (`fft`) | `src/tilegym/ops/ops.py` |
| Correctness vs `torch.fft.fft` + parameter grid (decomp/BS/occupancy), perf test | `tests/ops/test_fft.py` |
