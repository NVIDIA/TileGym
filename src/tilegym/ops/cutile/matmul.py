# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

from math import ceil
from types import SimpleNamespace

import cuda.tile as ct
import torch
from cuda.tile.tune import exhaustive_search
from torch.autograd.function import once_differentiable

from tilegym.autotune import is_autotune_disabled
from tilegym.backend import register_impl
from tilegym.logger import get_logger

# Module-level tune caches: (M, N, K, dtype, device) -> (best_cfg, tuned_kernel)
_matmul_tune_cache: dict = {}
_static_persistent_matmul_tune_cache: dict = {}

logger = get_logger(__name__)

ConstInt = ct.Constant[int]

_FP64_MATMUL_CONFIGS = {
    (8, 0): ((64, 64, 64, 1, 2),),
    (9, 0): ((16, 16, 32, 1, 2), (128, 64, 16, 1, 2)),
    (10, 0): ((16, 16, 32, 1, 2), (64, 64, 16, 1, 2)),
    (10, 3): ((16, 16, 32, 1, 2),),
    (10, 7): ((16, 16, 32, 1, 2), (64, 64, 16, 1, 2), (128, 64, 16, 1, 2)),
    (12, 0): ((64, 64, 32, 1, 2),),
    (12, 1): ((64, 64, 32, 1, 2),),
}

_FP64_PERSISTENT_MATMUL_CONFIGS = {
    (9, 0): ((64, 128, 16), (32, 16, 32), (128, 64, 16)),
    (10, 0): ((64, 128, 16), (32, 16, 32)),
    (10, 3): ((32, 16, 32),),
    (10, 7): ((32, 16, 32), (64, 128, 16), (128, 64, 16)),
    (12, 0): ((64, 64, 64),),
    (12, 1): ((64, 64, 64),),
}


def _swizzle_2d(M, N, TILE_SIZE_M, TILE_SIZE_N, GROUP_SIZE_M):
    # Get the global IDs of the current CUDA block (CTA) in a 1D grid.
    bid = ct.bid(0)
    num_bid_m = ct.cdiv(M, TILE_SIZE_M)
    num_bid_n = ct.cdiv(N, TILE_SIZE_N)
    num_bid_in_group = GROUP_SIZE_M * num_bid_n
    group_id = bid // num_bid_in_group
    first_bid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_bid_m - first_bid_m, GROUP_SIZE_M)
    bid_m = first_bid_m + (bid % group_size_m)
    bid_n = (bid % num_bid_in_group) // group_size_m
    return bid_m, bid_n


def _compute_bid(tile_id, num_bid_in_group, num_bid_m, GROUP_SIZE_M):
    group_id = tile_id // num_bid_in_group
    first_bid_m = group_id * GROUP_SIZE_M
    group_size_m = ct.minimum(num_bid_m - first_bid_m, GROUP_SIZE_M)
    bid_m = first_bid_m + (tile_id % group_size_m)
    bid_n = (tile_id % num_bid_in_group) // group_size_m
    return bid_m, bid_n


def _matmul_autotune_configs(dtype):
    """
    Iterator of autotune configurations for matmul kernel.
    """
    gpu_capability = torch.cuda.get_device_capability()

    if dtype == torch.float64 and gpu_capability in _FP64_MATMUL_CONFIGS:
        for TILE_M, TILE_N, TILE_K, num_ctas, occupancy in _FP64_MATMUL_CONFIGS[gpu_capability]:
            yield SimpleNamespace(
                TILE_SIZE_M=TILE_M,
                TILE_SIZE_N=TILE_N,
                TILE_SIZE_K=TILE_K,
                num_ctas=num_ctas,
                occupancy=occupancy,
            )
        return

    if gpu_capability in [(12, 0), (12, 1)]:
        # sm120, sm121
        yield SimpleNamespace(TILE_SIZE_M=128, TILE_SIZE_N=64, TILE_SIZE_K=64, num_ctas=1, occupancy=1)
        yield SimpleNamespace(TILE_SIZE_M=128, TILE_SIZE_N=64, TILE_SIZE_K=32, num_ctas=1, occupancy=2)
    elif gpu_capability[0] < 9:
        # Pre-SM90: num_ctas=1 (CGA unsupported); sweep TILE_K in [32, 64, 128]
        for TILE_M in [64, 128]:
            for TILE_N in [64, 128]:
                for TILE_K in [32, 64, 128]:
                    for occ in [1, 2]:
                        yield SimpleNamespace(
                            TILE_SIZE_M=TILE_M, TILE_SIZE_N=TILE_N, TILE_SIZE_K=TILE_K, num_ctas=1, occupancy=occ
                        )
    else:
        # sm100+ (Blackwell)
        yield SimpleNamespace(TILE_SIZE_M=128, TILE_SIZE_N=128, TILE_SIZE_K=32, num_ctas=1, occupancy=1)
        yield SimpleNamespace(TILE_SIZE_M=256, TILE_SIZE_N=256, TILE_SIZE_K=64, num_ctas=2, occupancy=1)
        yield SimpleNamespace(TILE_SIZE_M=256, TILE_SIZE_N=256, TILE_SIZE_K=64, num_ctas=4, occupancy=1)
        yield SimpleNamespace(TILE_SIZE_M=512, TILE_SIZE_N=256, TILE_SIZE_K=64, num_ctas=2, occupancy=1)


def _static_persistent_matmul_autotune_configs(dtype):
    """
    Iterator of autotune configurations for static persistent matmul kernel.
    """
    gpu_capability = torch.cuda.get_device_capability()

    # LOAD_LATENCY = ct.load cost hint (1..10, -1 = compiler-inferred). Only sm90 tunes it
    # today; all other arches pass -1 (compiler-inferred = original behavior), but every
    # config must carry the field since the kernel reads cfg.LOAD_LATENCY unconditionally.
    if dtype == torch.float64 and gpu_capability in _FP64_PERSISTENT_MATMUL_CONFIGS:
        for TILE_M, TILE_N, TILE_K in _FP64_PERSISTENT_MATMUL_CONFIGS[gpu_capability]:
            yield SimpleNamespace(
                TILE_SIZE_M=TILE_M,
                TILE_SIZE_N=TILE_N,
                TILE_SIZE_K=TILE_K,
                GROUP_SIZE_M=8,
                num_ctas=1,
                occupancy=2,
                LOAD_LATENCY=-1,
            )
        return

    if gpu_capability in [(12, 0), (12, 1)]:
        # sm120, sm121
        yield SimpleNamespace(
            TILE_SIZE_M=64, TILE_SIZE_N=64, TILE_SIZE_K=64, GROUP_SIZE_M=8, num_ctas=1, occupancy=2, LOAD_LATENCY=-1
        )
        yield SimpleNamespace(
            TILE_SIZE_M=64, TILE_SIZE_N=64, TILE_SIZE_K=64, GROUP_SIZE_M=8, num_ctas=1, occupancy=4, LOAD_LATENCY=-1
        )
        yield SimpleNamespace(
            TILE_SIZE_M=64, TILE_SIZE_N=64, TILE_SIZE_K=64, GROUP_SIZE_M=8, num_ctas=1, occupancy=1, LOAD_LATENCY=-1
        )
        yield SimpleNamespace(
            TILE_SIZE_M=128, TILE_SIZE_N=64, TILE_SIZE_K=64, GROUP_SIZE_M=8, num_ctas=1, occupancy=2, LOAD_LATENCY=-1
        )
        yield SimpleNamespace(
            TILE_SIZE_M=128, TILE_SIZE_N=64, TILE_SIZE_K=64, GROUP_SIZE_M=8, num_ctas=1, occupancy=1, LOAD_LATENCY=-1
        )
        yield SimpleNamespace(
            TILE_SIZE_M=128, TILE_SIZE_N=64, TILE_SIZE_K=64, GROUP_SIZE_M=8, num_ctas=1, occupancy=4, LOAD_LATENCY=-1
        )
        yield SimpleNamespace(
            TILE_SIZE_M=256, TILE_SIZE_N=256, TILE_SIZE_K=64, GROUP_SIZE_M=8, num_ctas=1, occupancy=1, LOAD_LATENCY=-1
        )
        # Narrow-K (K=32) / wide-N candidates for extreme-skinny shapes (large M,
        # small N/K), where the K=64 tiles above underutilize the persistent grid.
        yield SimpleNamespace(
            TILE_SIZE_M=64, TILE_SIZE_N=128, TILE_SIZE_K=32, GROUP_SIZE_M=8, num_ctas=1, occupancy=2, LOAD_LATENCY=-1
        )
        yield SimpleNamespace(
            TILE_SIZE_M=128, TILE_SIZE_N=64, TILE_SIZE_K=32, GROUP_SIZE_M=8, num_ctas=1, occupancy=2, LOAD_LATENCY=-1
        )
        yield SimpleNamespace(
            TILE_SIZE_M=128, TILE_SIZE_N=128, TILE_SIZE_K=32, GROUP_SIZE_M=8, num_ctas=1, occupancy=2, LOAD_LATENCY=-1
        )
        yield SimpleNamespace(
            TILE_SIZE_M=128, TILE_SIZE_N=128, TILE_SIZE_K=32, GROUP_SIZE_M=8, num_ctas=1, occupancy=1, LOAD_LATENCY=-1
        )
    elif gpu_capability[0] < 9:
        # sm80 (A100)
        yield SimpleNamespace(
            TILE_SIZE_M=64, TILE_SIZE_N=64, TILE_SIZE_K=32, GROUP_SIZE_M=8, num_ctas=1, occupancy=2, LOAD_LATENCY=-1
        )
        yield SimpleNamespace(
            TILE_SIZE_M=64, TILE_SIZE_N=128, TILE_SIZE_K=32, GROUP_SIZE_M=8, num_ctas=1, occupancy=2, LOAD_LATENCY=-1
        )
        yield SimpleNamespace(
            TILE_SIZE_M=128, TILE_SIZE_N=64, TILE_SIZE_K=32, GROUP_SIZE_M=8, num_ctas=1, occupancy=2, LOAD_LATENCY=-1
        )
        yield SimpleNamespace(
            TILE_SIZE_M=128, TILE_SIZE_N=128, TILE_SIZE_K=32, GROUP_SIZE_M=8, num_ctas=1, occupancy=1, LOAD_LATENCY=-1
        )
        yield SimpleNamespace(
            TILE_SIZE_M=128, TILE_SIZE_N=128, TILE_SIZE_K=32, GROUP_SIZE_M=8, num_ctas=1, occupancy=2, LOAD_LATENCY=-1
        )
    else:
        # sm100+ (Blackwell)
        yield SimpleNamespace(
            TILE_SIZE_M=128, TILE_SIZE_N=512, TILE_SIZE_K=64, GROUP_SIZE_M=8, num_ctas=4, occupancy=1, LOAD_LATENCY=-1
        )
        yield SimpleNamespace(
            TILE_SIZE_M=256, TILE_SIZE_N=256, TILE_SIZE_K=64, GROUP_SIZE_M=8, num_ctas=2, occupancy=1, LOAD_LATENCY=-1
        )
        # Wide-N and load-cost-tuned tiles for extreme-skinny shapes (large M, small
        # N/K), where the square tiles above leave the persistent grid underutilized.
        yield SimpleNamespace(
            TILE_SIZE_M=256, TILE_SIZE_N=512, TILE_SIZE_K=64, GROUP_SIZE_M=8, num_ctas=2, occupancy=1, LOAD_LATENCY=-1
        )
        yield SimpleNamespace(
            TILE_SIZE_M=256, TILE_SIZE_N=256, TILE_SIZE_K=64, GROUP_SIZE_M=8, num_ctas=2, occupancy=1, LOAD_LATENCY=4
        )
        yield SimpleNamespace(
            TILE_SIZE_M=256, TILE_SIZE_N=256, TILE_SIZE_K=64, GROUP_SIZE_M=8, num_ctas=1, occupancy=1, LOAD_LATENCY=-1
        )
        yield SimpleNamespace(
            TILE_SIZE_M=256, TILE_SIZE_N=256, TILE_SIZE_K=128, GROUP_SIZE_M=8, num_ctas=2, occupancy=1, LOAD_LATENCY=-1
        )
        # Narrow-K tile for extreme-skinny float32 shapes: fp32 doubles per-tile shared
        # memory, so the K=64 tiles above exceed the smem budget and are unrealizable,
        # leaving no wide/large-tile candidate for the skinny fp32 case without this one.
        yield SimpleNamespace(
            TILE_SIZE_M=256, TILE_SIZE_N=128, TILE_SIZE_K=32, GROUP_SIZE_M=8, num_ctas=2, occupancy=1, LOAD_LATENCY=-1
        )
        # Small-tile candidate for small/rectangular GEMMs, where the entries above cap
        # the persistent grid at 16-32 tile-jobs and strand most SMs.
        yield SimpleNamespace(
            TILE_SIZE_M=128, TILE_SIZE_N=128, TILE_SIZE_K=64, GROUP_SIZE_M=8, num_ctas=1, occupancy=1, LOAD_LATENCY=-1
        )


@ct.kernel
def _matmul_kernel(
    A,
    B,
    C,
    TILE_SIZE_M: ConstInt,  # Tile size along M dimension (rows of C)
    TILE_SIZE_N: ConstInt,  # Tile size along N dimension (columns of C)
    TILE_SIZE_K: ConstInt,  # Tile size along K dimension (inner product dimension)
    TRANSPOSE_A: ct.Constant[bool],
    TRANSPOSE_B: ct.Constant[bool],
):
    """
    cuTile kernel for performing matrix multiplication C = A @ B.

    This kernel uses a tiled approach, where each CUDA thread block (CTA)
    computes a `TILE_SIZE_M` x `TILE_SIZE_N` tile of the output matrix C. The computation
    involves iterating over the K-dimension in chunks of `TILE_SIZE_K`.

    Args:
        A: Input matrix A (M x K), or (K x M) if TRANSPOSE_A.
        B: Input matrix B (K x N), or (N x K) if TRANSPOSE_B.
        C: Output matrix C (M x N).
        TILE_SIZE_M (ConstInt): The height of the output tile computed by this block.
                       Corresponds to rows of A and C.
        TILE_SIZE_N (ConstInt): The width of the output tile computed by this block.
                       Corresponds to columns of B and C.
        TILE_SIZE_K (ConstInt): The depth of the inner loop (K-dimension) tile size.
                       Corresponds to columns of A and rows of B.
        TRANSPOSE_A (bool): A is stored as (K x M).
        TRANSPOSE_B (bool): B is stored as (N x K).
    """
    GROUP_SIZE_M = 8
    M = A.shape[1] if TRANSPOSE_A else A.shape[0]
    N = B.shape[0] if TRANSPOSE_B else B.shape[1]
    bidx, bidy = _swizzle_2d(M, N, TILE_SIZE_M, TILE_SIZE_N, GROUP_SIZE_M)

    # Calculate the total number of K-tiles that need to be processed.
    # `ct.num_tiles(A, axis=..., shape=...)` extracts the K-dimension from matrix A's shape
    # and implicitly performs ceiling division by `TILE_SIZE_K` to get the number of K-tiles.
    if TRANSPOSE_A:
        num_tiles_k = ct.num_tiles(A, axis=0, shape=(TILE_SIZE_K, TILE_SIZE_M))
    else:
        num_tiles_k = ct.num_tiles(A, axis=1, shape=(TILE_SIZE_M, TILE_SIZE_K))

    # Initialize an accumulator for the current output tile (TILE_SIZE_M x TILE_SIZE_N).
    # It's common practice to use `float32` for accumulation even with `float16` inputs
    # to maintain higher precision during the sum-reduction of the matrix multiplication.
    accumulator_dtype = ct.float64 if A.dtype == ct.float64 else ct.float32
    accumulator = ct.full((TILE_SIZE_M, TILE_SIZE_N), 0, dtype=accumulator_dtype)
    zero_pad = ct.PaddingMode.ZERO

    # Convert fp32 to tf32 to use tensorcore
    dtype = ct.tfloat32 if A.dtype == ct.float32 else A.dtype

    # K-dimension loop: Iterate over the K-dimension in chunks of 'TILE_SIZE_K'.
    # In each iteration, a `TILE_SIZE_M` x `TILE_SIZE_K` tile from A and a `TILE_SIZE_K` x `TILE_SIZE_N` tile from B
    # are loaded, multiplied, and accumulated.
    for k in range(num_tiles_k):
        # Load tile from matrix A.
        # The `index=(bidx, k_tile_idx)` specifies which (M-tile, K-tile) to load
        # from global memory A. `shape=(TILE_SIZE_M, TILE_SIZE_K)` defines the size of this tile.
        # A transposed A is loaded from its (K, M) layout and transposed in registers.
        if TRANSPOSE_A:
            a = ct.load(A, index=(k, bidx), shape=(TILE_SIZE_K, TILE_SIZE_M), padding_mode=zero_pad)
            a = ct.transpose(a).astype(dtype)
        else:
            a = ct.load(A, index=(bidx, k), shape=(TILE_SIZE_M, TILE_SIZE_K), padding_mode=zero_pad).astype(dtype)

        # Load tile from matrix B.
        # The `index=(k_tile_idx, bidy)` specifies which (K-tile, N-tile) to load
        # from global memory B. `shape=(TILE_SIZE_K, TILE_SIZE_N)` defines the size of this tile.
        # A transposed B is loaded from its (N, K) layout and transposed in registers.
        if TRANSPOSE_B:
            b = ct.load(B, index=(bidy, k), shape=(TILE_SIZE_N, TILE_SIZE_K), padding_mode=zero_pad)
            b = ct.transpose(b).astype(dtype)
        else:
            b = ct.load(B, index=(k, bidy), shape=(TILE_SIZE_K, TILE_SIZE_N), padding_mode=zero_pad).astype(dtype)

        # Perform Matrix Multiplication for the current tiles.
        # `ct.mma` computes the product of the two loaded tiles and accumulates the result.
        accumulator = ct.mma(a, b, accumulator)

    # Convert the final accumulated result to the desired output data type (C.dtype).
    # This might downcast from float32 to float16 if the output is float16.
    accumulator = ct.astype(accumulator, C.dtype)

    # Store the computed tile to the global memory of the output matrix C.
    # The `(bidx, bidy)` directly corresponds to the tile's position in the 2D output matrix.
    ct.store(C, index=(bidx, bidy), tile=accumulator)


@ct.kernel
def _static_persistent_matmul_kernel(
    A,
    B,
    C,
    M: int,
    N: int,
    K: int,
    TILE_SIZE_M: ct.Constant[int],
    TILE_SIZE_N: ct.Constant[int],
    TILE_SIZE_K: ct.Constant[int],
    TRANSPOSE_A: ct.Constant[bool],
    TRANSPOSE_B: ct.Constant[bool],
    GROUP_SIZE_M: ct.Constant[int],
    LOAD_LATENCY: ct.Constant[int],
):
    """CuTile static persistent matmul kernel: C = A @ B with static scheduling"""
    start_bid = ct.bid(0)

    # Calculate total number of tiles
    num_bid_m = ct.cdiv(M, TILE_SIZE_M)
    num_bid_n = ct.cdiv(N, TILE_SIZE_N)
    k_tiles = ct.cdiv(K, TILE_SIZE_K)
    num_tiles = num_bid_m * num_bid_n
    zero_pad = ct.PaddingMode.ZERO
    num_programs = ct.num_blocks(0)

    # Static persistent scheduling loop
    for tile_id in range(start_bid, num_tiles, num_programs):
        # Calculate tile coordinates using GROUP_SIZE_M grouping
        num_bid_in_group = GROUP_SIZE_M * num_bid_n
        bid_m, bid_n = _compute_bid(tile_id, num_bid_in_group, num_bid_m, GROUP_SIZE_M)

        # Initialize accumulator
        accumulator_dtype = ct.float64 if A.dtype == ct.float64 else ct.float32
        accumulator = ct.full((TILE_SIZE_M, TILE_SIZE_N), 0.0, dtype=accumulator_dtype)

        # K-dimension loop. LOAD_LATENCY (constexpr) in 1..10 sets the ct.load cost
        # hint on BOTH operand loads; <=0 means "compiler-inferred" (omit the kwarg,
        # since ct.load rejects -1). Explicit constexpr if/else (same pattern as
        # TRANSPOSE_*) — the cuTile tracer does NOT support **kwargs unpacking.
        for k_tile in range(k_tiles):
            # Load A tile (tuned: A's load cost is also on the critical path — tuning
            # both A and B reaches 6.74 ms vs 7.27 ms for B-only, ~7-8% better)
            if TRANSPOSE_A:
                # A is transposed: load from (K, M) layout
                if LOAD_LATENCY >= 1:
                    a = ct.load(
                        A,
                        index=(k_tile, bid_m),
                        shape=(TILE_SIZE_K, TILE_SIZE_M),
                        padding_mode=zero_pad,
                        latency=LOAD_LATENCY,
                    )
                else:
                    a = ct.load(A, index=(k_tile, bid_m), shape=(TILE_SIZE_K, TILE_SIZE_M), padding_mode=zero_pad)
                a = ct.transpose(a)  # Convert to (TILE_SIZE_M, TILE_SIZE_K)
            else:
                # A is normal: load from (M, K) layout
                if LOAD_LATENCY >= 1:
                    a = ct.load(
                        A,
                        index=(bid_m, k_tile),
                        shape=(TILE_SIZE_M, TILE_SIZE_K),
                        padding_mode=zero_pad,
                        latency=LOAD_LATENCY,
                    )
                else:
                    a = ct.load(A, index=(bid_m, k_tile), shape=(TILE_SIZE_M, TILE_SIZE_K), padding_mode=zero_pad)

            # Load B tile
            if TRANSPOSE_B:
                # B is transposed: load from (N, K) layout
                if LOAD_LATENCY >= 1:
                    b = ct.load(
                        B,
                        index=(bid_n, k_tile),
                        shape=(TILE_SIZE_N, TILE_SIZE_K),
                        padding_mode=zero_pad,
                        latency=LOAD_LATENCY,
                    )
                else:
                    b = ct.load(B, index=(bid_n, k_tile), shape=(TILE_SIZE_N, TILE_SIZE_K), padding_mode=zero_pad)
                b = ct.transpose(b)  # Convert to (TILE_SIZE_K, TILE_SIZE_N)
            else:
                # B is normal: load from (K, N) layout
                if LOAD_LATENCY >= 1:
                    b = ct.load(
                        B,
                        index=(k_tile, bid_n),
                        shape=(TILE_SIZE_K, TILE_SIZE_N),
                        padding_mode=zero_pad,
                        latency=LOAD_LATENCY,
                    )
                else:
                    b = ct.load(B, index=(k_tile, bid_n), shape=(TILE_SIZE_K, TILE_SIZE_N), padding_mode=zero_pad)

            # Convert fp32 to tf32 to use tensorcore
            dtype = ct.tfloat32 if A.dtype == ct.float32 else A.dtype
            a = ct.astype(a, dtype)
            b = ct.astype(b, dtype)

            # Matrix multiplication and accumulation
            accumulator = ct.mma(a, b, acc=accumulator)

        # Convert to output dtype and store
        result = ct.astype(accumulator, C.dtype)
        ct.store(C, index=(bid_m, bid_n), tile=result)


def _cutile_autotune_matmul(stream, a, b, c, trans_a, trans_b):
    M, N = c.shape
    K = a.shape[0] if trans_a else a.shape[1]
    cache_key = (M, N, K, trans_a, trans_b, a.dtype, str(a.device))
    if cache_key not in _matmul_tune_cache:
        configs = list(_matmul_autotune_configs(a.dtype))
        if is_autotune_disabled():
            configs = configs[:1]
        with ct.compiler_timeout(30):
            result = exhaustive_search(
                configs,
                stream,
                lambda cfg: (ceil(M / cfg.TILE_SIZE_M) * ceil(N / cfg.TILE_SIZE_N), 1, 1),
                _matmul_kernel,
                lambda cfg: (a, b, c, cfg.TILE_SIZE_M, cfg.TILE_SIZE_N, cfg.TILE_SIZE_K, trans_a, trans_b),
                lambda cfg: {"num_ctas": cfg.num_ctas, "occupancy": cfg.occupancy},
            )
        best_cfg = result.best.config
        _matmul_tune_cache[cache_key] = (
            best_cfg,
            _matmul_kernel.replace_hints(num_ctas=best_cfg.num_ctas, occupancy=best_cfg.occupancy),
        )
    best_cfg, tuned_kernel = _matmul_tune_cache[cache_key]
    ct.launch(
        stream,
        (ceil(M / best_cfg.TILE_SIZE_M) * ceil(N / best_cfg.TILE_SIZE_N), 1, 1),
        tuned_kernel,
        (a, b, c, best_cfg.TILE_SIZE_M, best_cfg.TILE_SIZE_N, best_cfg.TILE_SIZE_K, trans_a, trans_b),
    )
    return c


def _cutile_autotune_static_persistent_matmul(stream, a, b, c, M, N, K, trans_a, trans_b):
    NUM_SMS = torch.cuda.get_device_properties("cuda").multi_processor_count
    cache_key = (M, N, K, trans_a, trans_b, a.dtype, str(a.device))
    if cache_key not in _static_persistent_matmul_tune_cache:
        configs = list(_static_persistent_matmul_autotune_configs(a.dtype))
        if is_autotune_disabled():
            configs = configs[:1]
        with ct.compiler_timeout(30):
            result = exhaustive_search(
                configs,
                stream,
                lambda cfg: (
                    min(NUM_SMS // cfg.num_ctas, ceil(M / cfg.TILE_SIZE_M) * ceil(N / cfg.TILE_SIZE_N)) * cfg.occupancy,
                    1,
                    1,
                ),
                _static_persistent_matmul_kernel,
                lambda cfg: (
                    a,
                    b,
                    c,
                    M,
                    N,
                    K,
                    cfg.TILE_SIZE_M,
                    cfg.TILE_SIZE_N,
                    cfg.TILE_SIZE_K,
                    trans_a,
                    trans_b,
                    cfg.GROUP_SIZE_M,
                    cfg.LOAD_LATENCY,
                ),
                lambda cfg: {"num_ctas": cfg.num_ctas, "occupancy": cfg.occupancy},
            )
        best_cfg = result.best.config
        _static_persistent_matmul_tune_cache[cache_key] = (
            best_cfg,
            _static_persistent_matmul_kernel.replace_hints(num_ctas=best_cfg.num_ctas, occupancy=best_cfg.occupancy),
        )
    best_cfg, tuned_kernel = _static_persistent_matmul_tune_cache[cache_key]
    ct.launch(
        stream,
        (
            min(NUM_SMS // best_cfg.num_ctas, ceil(M / best_cfg.TILE_SIZE_M) * ceil(N / best_cfg.TILE_SIZE_N))
            * best_cfg.occupancy,
            1,
            1,
        ),
        tuned_kernel,
        (
            a,
            b,
            c,
            M,
            N,
            K,
            best_cfg.TILE_SIZE_M,
            best_cfg.TILE_SIZE_N,
            best_cfg.TILE_SIZE_K,
            trans_a,
            trans_b,
            best_cfg.GROUP_SIZE_M,
            best_cfg.LOAD_LATENCY,
        ),
    )
    return c


def _matmul_fwd(a, b, trans_a, trans_b, static_persistent):
    # Get matrix dimensions
    if trans_a:
        K, M = a.shape
    else:
        M, K = a.shape
    if trans_b:
        N, KB = b.shape
    else:
        KB, N = b.shape
    assert K == KB, f"Incompatible matrices: K dimension of A is {K}, K dimension of B is {KB}"

    # Create output tensor
    c = torch.empty((M, N), device=a.device, dtype=a.dtype)

    stream = torch.cuda.current_stream()
    if static_persistent:
        _cutile_autotune_static_persistent_matmul(stream, a, b, c, M, N, K, trans_a, trans_b)
    else:
        _cutile_autotune_matmul(stream, a, b, c, trans_a, trans_b)
    return c


def _stored_layout(t):
    # Returns (s, transposed) with t == s.T when transposed. A gradient that arrives as a
    # transposed view is then passed to the kernel through its transpose flag, not copied.
    if t.is_contiguous():
        return t, False
    if t.t().is_contiguous():
        return t.t(), True
    return t.contiguous(), False


class _MatmulFunction(torch.autograd.Function):
    # C = op(A) @ op(B), where op(A) is A, or A.T when A is stored as (K, M) (trans_a).
    # The backward reuses the forward kernels with transpose flags, so no operand is copied:
    #   dop(A) = dC @ op(B).T   and   dop(B) = op(A).T @ dC
    # When A or B is stored transposed, its gradient is the transpose of these, computed
    # directly in the stored layout.
    # The backward is not differentiable itself (first-order gradients only), so
    # once_differentiable makes double backward raise instead of returning wrong values.

    @staticmethod
    def forward(ctx, a, b, trans_a, trans_b, static_persistent):
        ctx.save_for_backward(a, b)
        ctx.trans_a = trans_a
        ctx.trans_b = trans_b
        ctx.static_persistent = static_persistent
        return _matmul_fwd(a, b, trans_a, trans_b, static_persistent)

    @staticmethod
    @once_differentiable
    def backward(ctx, dc):
        a, b = ctx.saved_tensors
        trans_a = ctx.trans_a
        trans_b = ctx.trans_b
        static_persistent = ctx.static_persistent
        # dC == g.T when g_t
        g, g_t = _stored_layout(dc)
        da = None
        db = None
        if ctx.needs_input_grad[0]:
            if trans_a:
                # A is stored as (K, M): dA = op(B) @ dC.T
                da = _matmul_fwd(b, g, trans_b, not g_t, static_persistent)
            else:
                # dA = dC @ op(B).T
                da = _matmul_fwd(g, b, g_t, not trans_b, static_persistent)
        if ctx.needs_input_grad[1]:
            if trans_b:
                # B is stored as (N, K): dB = dC.T @ op(A)
                db = _matmul_fwd(g, a, not g_t, trans_a, static_persistent)
            else:
                # dB = op(A).T @ dC
                db = _matmul_fwd(a, g, not trans_a, g_t, static_persistent)
        return da, db, None, None, None


@register_impl("matmul", backend="cutile")
def matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    trans_a=False,
    trans_b=False,
    static_persistent=None,
    use_tma=False,
    **kwargs,
):
    if static_persistent is None:
        static_persistent = False
    trans_a = bool(trans_a)
    trans_b = bool(trans_b)

    if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
        return _MatmulFunction.apply(a, b, trans_a, trans_b, static_persistent)
    return _matmul_fwd(a, b, trans_a, trans_b, static_persistent)
