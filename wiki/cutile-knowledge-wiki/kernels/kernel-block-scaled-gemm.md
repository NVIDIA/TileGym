---
id: kernel-block-scaled-gemm
kind: kernel
title: Block-scaled GEMM (per-block quantization scales)
summary: GEMM whose operands carry per-block quantization scales — the scale-load path and where scaling is applied decide performance alongside tile geometry and scheduling.
---

<!--- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. --->

<!--- SPDX-License-Identifier: MIT --->

# Block-scaled GEMM (per-block quantization scales)

## What it computes

`C = (A · scale_A) @ (B · scale_B)` where A and B are narrow-precision (FP8 e4m3/e5m2 or FP4 e2m1,
FP4 packed two values per byte) and the scales are one factor per block of VEC_SIZE consecutive
K elements (MX style: VEC_SIZE=32 with e8m0 scales; NVFP4 style: VEC_SIZE=16 with e4m3 scales —
`_maybe_view_scale_dtype`, `src/tilegym/suites/flashinfer/cutile/gemm/gemm_block_scale.py`).

Variants in the repo:

- **bs_matmul** — single block-scaled GEMM with a hardware `ct.mma_scaled` fast path and a manual
  `ct.mma` fallback.
- **w8a8_block_fp8_matmul** — FP8 weights with per-block scales, activations with per-token-group
  scales (`src/tilegym/ops/cutile/fp8_quantization_matmul.py`).
- **ragged_block_scaled_bmm** — batch of segments packed along M with `m_indptr` offsets
  (MoE/grouped inference: per-expert token counts differ).
- **ragged_scaled_bmm** — the same ragged batch for MXFP8, MXFP4, NVFP4 and mixed FP8×FP4 operands,
  on the `ct.mma_scaled` path only: NT layout, swizzled scales, and A scales sliced per segment.
  Every `m_indptr` entry must be a multiple of 128 — a caller contract (for example from
  `moe_align_block_size`) that the wrapper does not validate on host to avoid a GPU→CPU sync.

## Computational shape

The GEMM body is the dense tile loop (see kernel-gemm) plus a second, much smaller operand stream:
the scales. Per K-tile each CTA needs a `(TILE_M, TILE_K/VEC_SIZE)` sliver of A-scales and the
matching B-scales, and must apply them at the right granularity. The w8a8 and
`ragged_block_scaled_bmm` kernels compute an FP8 dot product for each K tile, multiply it by the
combined A/B scales, and add the scaled result to the fp32 accumulator. `bs_matmul` has two
dequant points:

- **In-MMA (fast path)**: `ct.mma_scaled` consumes logical operand tiles `[..., M, K]` / `[..., K, N]`
  and paired scale tiles `[..., M, K_s]` / `[..., K_s, N]` with matching operand dtypes (in the
  mixed fp8×fp4 path, `bs_gemm_scaled_kernel_cutile` downcasts A from fp8 to fp4 in-kernel before
  calling `ct.mma_scaled`). The `bs_matmul` host entry (`_bs_matmul_impl_cutile`,
  `gemm_block_scale.py`) checks for SM10x/SM12x, selects this fast path on NT layout
  (`transpose_a=False, transpose_b=True`), and validates 5D MX-swizzled scales
  `[1, P//128, Q//4, 2, 256]` with `M` and `N` multiples of 128 and `K` a multiple of
  `4 × VEC_SIZE`; the kernel TMA-loads those 5D blocks and unswizzles them in-register with
  reshape+permute+reshape before `ct.mma_scaled` — see `reference/block-scaled-gemm-scale-load.md`.

- **Manual (fallback)**: selected for non-NT layouts in `bs_matmul` (still behind the entry point's
  SM10x/SM12x check). The host accepts either 5D packed scales (unpacking them to 2D via
  `_unpack_scale_5d_to_2d`) or 2D scales. The K-tile is cut into VEC_SIZE sub-tiles; each
  sub-tile is upcast to fp32, multiplied by its broadcast scale, then `ct.mma`-accumulated
  (`bs_gemm_manual_kernel_cutile`, `gemm_block_scale.py`). That is
  `TILE_K/VEC_SIZE`× more MMA calls plus fp32 operand register pressure — the fallback's config
  space uses deliberately smaller tiles for exactly this reason.

FP4 operands arrive as packed uint8 and are expanded with `ct.unpack_from_bytes` after the load;
the unpack/reshape pattern depends on which axis was packed (`gemm_block_scale.py`).

Ragged variants add an outer per-segment loop with a runtime `valid_m` bound and `Array.slice`
views into the packed A (`_ragged_block_scaled_bmm_kernel`,
`src/tilegym/suites/flashinfer/cutile/gemm/ragged_block_scaled_bmm.py`).

## What dominates performance

- **Which dequant path runs.** Quantized operands cut operand bytes 2–4×, raising arithmetic
  intensity, so these kernels reach the compute-bound regime earlier than the bf16 GEMM — but only
  the `ct.mma_scaled` path keeps the dequant free. The manual fallback pays the sub-tile MMA split
  and fp32 upcasts and is bound by vector ALU + registers, not tensor cores.

- **The scale-load path.** Scales are tiny, so how they are fetched matters more than how much:
  - Host pre-packing the scales into the 5D MX-swizzled layout the fast path consumes (dtype
    preserved so the kernel reinterprets without a copy) keeps that cost out of the kernel:
    `bs_matmul` takes the packed 5D scales as input, and its test packs them with
    `_pack_scale_2d_to_5d` (`tests/suites/flashinfer/test_matmul_block_scale.py`).

  - The w8a8 kernel gathers per-row A scales and a scalar B scale. Its TMA operand path
    uses `latency=4` on both scale gathers — see `reference/fp8-quant-matmul-scale-gather.md`.
    Operand loads have separate TMA and gather paths selected by `use_tma`; the scale
    gathers remain in both paths (`src/tilegym/ops/cutile/fp8_quantization_matmul.py`).

  - **Where scalar loads hurt**: `ragged_block_scaled_bmm` fetches `b_scale` as a single scalar per
    (K-tile, N-tile) inside the K loop and broadcasts it — a serialized dependent load per
    iteration whose latency is exposed when segments are small — see `reference/ragged-bmm-scale-load.md`.

    The config space varies both tile sizes and layout (`swap_ab`) to match segment sizes
    (`ragged_block_scaled_bmm.py`).
- **Ragged-batch tile geometry.** Per-segment M varies, so a fixed BLOCK_M wastes tail work on
  short segments. The autotune space varies tile sizes, `swap_ab`, GROUP_SIZE_M, occupancy,
  and launch variant. The per-expert persistent kernel schedules each segment's actual tile
  count; uniform and swapped variants mask tiles past each segment's `valid_m`.
  The `swap_ab` layout computes `(B@A^T)^T`, exchanging which operand occupies the MMA M axis.
  Re-measure the available layouts for the segment-length distribution rather than treating
  one tile or threshold as a universal choice (`ragged_block_scaled_bmm.py`).
- **TMA alignment constrains the space.** Blackwell configs keep BLOCK_K=128 to preserve TMA
  alignment for block-scaled operands (`gemm_block_scale.py`). A gather→TMA transposed-B
  rewrite for fp8_quantization_matmul on B200 was reverted — treat
  TMA-transposed scale/operand loads as a measure-per-kernel change, not a default win.

## Applicable techniques

- `tech-tile-size` — smaller tiles for the fp32 manual path; BLOCK_M vs segment-length matching in
  ragged batch; BLOCK_N/BLOCK_K pinned to quantization block sizes in w8a8 so scale indexing stays
  one-per-tile (`fp8_quantization_matmul.py`).
- Layout choices belong in the autotune space: `swap_ab` × BLOCK_SIZE_M × occupancy in
  w8a8; swap_ab + GROUP_SIZE_M variants in ragged bmm
  (`ragged_block_scaled_bmm.py`).
- `tech-num-ctas` — BLOCK_M=256 tiles pair with `num_ctas=2` on Blackwell while 128-row tiles keep
  `num_ctas=1` (`gemm_block_scale.py`); w8a8 pins `num_ctas=1` in every config
  (`fp8_quantization_matmul.py`).
- `tech-group-swizzle` — same GROUP_SIZE_M pid remap as dense GEMM, in-kernel in the bs_gemm and
  ragged kernels (`gemm_block_scale.py`, `ragged_block_scaled_bmm.py`, `ragged_scaled_bmm.py`) and
  in w8a8 (`_gemm_calculate_pid_ct`, `fp8_quantization_matmul.py`).
- `tech-tma-load` — 5D packed scale loads; the >= 16-byte-row constraint decides gather vs TMA per
  tensor (the w8a8 kernels keep per-row and scalar scales on `ct.gather`; in-file note in
  `src/tilegym/suites/unsloth/cutile/fp8.py`); tune the w8a8 TMA operand path against its gather
  path; the reverted TMA-transposed-load attempt is the caveat.
- `tech-latency-hint` — on scale gathers (`latency=4`, snippet `reference/fp8-quant-matmul-scale-gather.md`).
- `tech-persistent-grid` — distribute actual per-expert tile counts across a bounded launch grid
  in `_ragged_block_scaled_bmm_kernel`; the bs_gemm kernels are persistent-friendly via
  `range(pid, total_tiles, num_programs)` with `persistent_mode` picking the grid
  (`_compute_num_programs`, `gemm_block_scale.py`).
- `tech-copy-batching` — scale pre-pack on host.

## Where it lives

- `src/tilegym/suites/flashinfer/cutile/gemm/gemm_block_scale.py` — bs_matmul: `ct.mma_scaled`
  fast path, manual fallback, 5D-to-2D scale unpack helper for the fallback.
- `src/tilegym/suites/flashinfer/cutile/gemm/ragged_block_scaled_bmm.py` — ragged batch, normal +
  swap_ab kernels.
- `src/tilegym/suites/flashinfer/cutile/gemm/ragged_scaled_bmm.py` — ragged batch on the
  `ct.mma_scaled` path, swizzled scales, optional global scales.
- `src/tilegym/ops/cutile/fp8_quantization_matmul.py` — w8a8 kernel with gather and TMA operand
  paths (`use_tma`).
- Dispatch: `"w8a8_block_fp8_matmul"` (`src/tilegym/ops/ops.py`),
  `"flashinfer.gemm.bs_matmul"`, `"flashinfer.gemm.ragged_block_scaled_bmm"`,
  `"flashinfer.gemm.ragged_scaled_bmm"` (`src/tilegym/suites/flashinfer/ops.py`).
