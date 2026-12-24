# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

from math import ceil
from types import SimpleNamespace

import cuda.tile as ct
import torch
from cuda.tile.tune import exhaustive_search
from torch.autograd.function import once_differentiable

from tilegym.backend import register_impl

# Module-level tune cache: (batch_size, M, N, K, transpose_a, transpose_b, dtype, device) -> (best_cfg, tuned_kernel)
_bmm_tune_cache: dict = {}


def _bmm_autotune_configs():
    if torch.cuda.get_device_capability() in [(12, 0), (12, 1)]:
        # B200 (sm_120/121): Use smaller tiles with occupancy tuning, num_ctas=1
        for TILE_M in [64, 128]:
            for TILE_N in [64, 128]:
                for TILE_K in [32, 64]:
                    for occupancy in [1, 2, 4]:
                        yield SimpleNamespace(
                            TILE_M=TILE_M,
                            TILE_N=TILE_N,
                            TILE_K=TILE_K,
                            GROUP_SIZE_M=8,
                            occupancy=occupancy,
                            num_ctas=1,
                        )
    elif torch.cuda.get_device_capability()[0] < 9:
        # SM80 (A100): avoid 256×256 tiles and num_ctas=2 (not supported).
        for TILE_M in [64, 128]:
            for TILE_N in [64, 128]:
                for TILE_K in [32, 64, 128]:
                    for occupancy in [1, 2]:
                        yield SimpleNamespace(
                            TILE_M=TILE_M, TILE_N=TILE_N, TILE_K=TILE_K, GROUP_SIZE_M=8, occupancy=occupancy, num_ctas=1
                        )
    elif torch.cuda.get_device_capability() == (9, 0):
        # H100 (sm_90): Medium tiles with occupancy tuning
        for TILE_M in [64, 128, 256]:
            for TILE_N in [64, 128, 256]:
                for TILE_K in [64]:
                    for occupancy in [1, 2]:
                        yield SimpleNamespace(
                            TILE_M=TILE_M, TILE_N=TILE_N, TILE_K=TILE_K, GROUP_SIZE_M=8, occupancy=occupancy, num_ctas=2
                        )
    else:
        for TILE_M in [128, 256]:
            for TILE_N in [256]:
                for TILE_K in [32, 64]:
                    for occupancy in [1, 2]:
                        for LATENCY in [3, 4, 5]:
                            yield SimpleNamespace(
                                TILE_M=TILE_M,
                                TILE_N=TILE_N,
                                TILE_K=TILE_K,
                                GROUP_SIZE_M=8,
                                occupancy=occupancy,
                                num_ctas=2,
                                LATENCY=LATENCY,
                            )


# CuTile implementation of BMM kernel
@ct.kernel
def _bmm_kernel(A, B, C, TM: ct.Constant[int], TN: ct.Constant[int], TK: ct.Constant[int]):
    """CuTile kernel for batch matrix multiplication
    A has shape (Q, M, K), B has shape (Q, K, N) and C has shape (Q, M, N)
    where Q is the batch size (number of independent matrix multiplications)
    """
    bidx = ct.bid(0)  # M dimension
    bidy = ct.bid(1)  # N dimension
    bidz = ct.bid(2)  # Q (batch) dimension

    # Calculate number of K tiles using ct.num_tiles
    num_k_tiles = ct.num_tiles(A, axis=2, shape=(1, TM, TK))

    # Initialize accumulator
    sum = ct.full((TM, TN), 0.0, dtype=ct.float32)

    zero_pad = ct.PaddingMode.ZERO

    # K-dimension loop
    for k in range(num_k_tiles):
        # Load tiles with 3D index and 3D shape
        a = ct.load(A, index=(bidz, bidx, k), shape=(1, TM, TK), padding_mode=zero_pad)
        a = ct.reshape(a, (TM, TK))  # Reshape to 2D

        b = ct.load(B, index=(bidz, k, bidy), shape=(1, TK, TN), padding_mode=zero_pad)
        b = ct.reshape(b, (TK, TN))  # Reshape to 2D

        sum = ct.mma(a, b, acc=sum)

    # Convert to output dtype and store
    result = ct.astype(sum, C.dtype)
    # Store with 3D index and 3D shape
    result_3d = ct.reshape(result, (1, TM, TN))
    ct.store(C, index=(bidz, bidx, bidy), tile=result_3d)


@ct.kernel
def _static_persistent_bmm_kernel(
    A,
    B,
    C,
    Batch,
    M: ct.Constant[int],
    N: ct.Constant[int],
    K: ct.Constant[int],
    TILE_M: ct.Constant[int],
    TILE_N: ct.Constant[int],
    TILE_K: ct.Constant[int],
    GROUP_SIZE_M: ct.Constant[int],
    LATENCY: ct.Constant[int],
    TRANSPOSE_A: ct.Constant[bool],
    TRANSPOSE_B: ct.Constant[bool],
):
    """CuTile static persistent GEMM kernel: C = A @ B with static scheduling

    - Uses 2D accumulator to avoid reshape overhead
    - Proper handling of transposed inputs via order parameter
    - Static persistent scheduling with proper grid calculation
    """
    bid = ct.bid(0)

    # Calculate total number of tiles
    num_tiles_m = ct.cdiv(M, TILE_M)
    num_tiles_n = ct.cdiv(N, TILE_N)
    total_tiles = num_tiles_m * num_tiles_n * Batch

    # Static persistent scheduling loop
    num_programs = ct.num_blocks(0)
    for current_bid in range(bid, total_tiles, num_programs):
        # Inline bmm_calculate_bid logic directly in kernel
        num_bid_m = ct.cdiv(M, TILE_M)
        num_bid_n = ct.cdiv(N, TILE_N)
        bid_q = current_bid // (num_bid_m * num_bid_n)
        num_bid_in_group = GROUP_SIZE_M * num_bid_n

        current_bid_2d = current_bid % (num_bid_m * num_bid_n)
        group_id = current_bid_2d // num_bid_in_group
        first_bid_m = group_id * GROUP_SIZE_M
        group_size_m_temp = num_bid_m - first_bid_m
        group_size_m = ct.minimum(group_size_m_temp, GROUP_SIZE_M)
        bid_m = first_bid_m + (current_bid_2d % group_size_m)
        bid_n = (current_bid_2d % num_bid_in_group) // group_size_m

        # Initialize 2D accumulator (avoid 3D reshape overhead)
        accumulator = ct.full((TILE_M, TILE_N), 0.0, dtype=ct.float32)

        zero_pad = ct.PaddingMode.ZERO

        # K-dimension loop
        num_k_tiles = ct.cdiv(K, TILE_K)
        for k_tile in range(num_k_tiles):
            # Load A tile
            if TRANSPOSE_A:
                # A is transposed: physical layout (Q, K, M), load as (TILE_M, TILE_K)
                # Use order=(0, 2, 1) to read transposed
                a_tile_3d = ct.load(
                    A,
                    index=(bid_q, k_tile, bid_m),
                    shape=(1, TILE_K, TILE_M),
                    order=(0, 1, 2),
                    padding_mode=zero_pad,
                    latency=LATENCY,
                )
                # Transpose to get (1, TILE_M, TILE_K)
                a_tile_3d = ct.permute(a_tile_3d, (0, 2, 1))
            else:
                # A is normal: physical layout (Q, M, K)
                a_tile_3d = ct.load(
                    A,
                    index=(bid_q, bid_m, k_tile),
                    shape=(1, TILE_M, TILE_K),
                    order=(0, 1, 2),
                    padding_mode=zero_pad,
                    latency=LATENCY,
                )
            # Reshape to 2D for MMA
            a_tile = ct.reshape(a_tile_3d, (TILE_M, TILE_K))

            # Load B tile
            if TRANSPOSE_B:
                # B is transposed: physical layout (Q, N, K), load and transpose
                b_tile_3d = ct.load(
                    B,
                    index=(bid_q, bid_n, k_tile),
                    shape=(1, TILE_N, TILE_K),
                    order=(0, 1, 2),
                    padding_mode=zero_pad,
                    latency=LATENCY,
                )
                # Transpose to get (1, TILE_K, TILE_N)
                b_tile_3d = ct.permute(b_tile_3d, (0, 2, 1))
            else:
                # B is normal: physical layout (Q, K, N)
                b_tile_3d = ct.load(
                    B,
                    index=(bid_q, k_tile, bid_n),
                    shape=(1, TILE_K, TILE_N),
                    order=(0, 1, 2),
                    padding_mode=zero_pad,
                    latency=LATENCY,
                )
            # Reshape to 2D for MMA
            b_tile = ct.reshape(b_tile_3d, (TILE_K, TILE_N))

            # Matrix multiplication and accumulation (2D MMA)
            accumulator = ct.mma(a_tile, b_tile, acc=accumulator)

        # Convert to output dtype
        result = ct.astype(accumulator, C.dtype)
        # Reshape to 3D for store
        result_3d = ct.reshape(result, (1, TILE_M, TILE_N))
        ct.store(C, index=(bid_q, bid_m, bid_n), tile=result_3d, order=(0, 1, 2), latency=LATENCY)


def _persistent_bmm_autotune_base(stream, a, b, output, batch_size, M, N, K, transpose_a, transpose_b):
    """
    Autotuned static persistent BMM kernel

    Args:
        stream: CUDA stream
        a: Input tensor A with shape (Q, M, K) or (Q, K, M) if transposed
        b: Input tensor B with shape (Q, K, N) or (Q, N, K) if transposed
        output: Output tensor with shape (Q, M, N)
        batch_size: Batch size (Q)
        M: M dimension
        N: N dimension
        K: K dimension
        transpose_a: Whether to transpose A
        transpose_b: Whether to transpose B

    Returns:
        output: The computed result
    """

    # args_fn: maps config parameters to kernel arguments
    def args_fn(cfg):
        return (
            a,
            b,
            output,
            batch_size,
            M,
            N,
            K,
            cfg.TILE_M,
            cfg.TILE_N,
            cfg.TILE_K,
            cfg.GROUP_SIZE_M,
            getattr(cfg, "LATENCY", 3),
            transpose_a,
            transpose_b,
        )

    # grid_fn: computes grid size based on config
    def grid_fn(cfg):
        NUM_SMS = torch.cuda.get_device_properties("cuda").multi_processor_count
        num_tiles_m = (M + cfg.TILE_M - 1) // cfg.TILE_M
        num_tiles_n = (N + cfg.TILE_N - 1) // cfg.TILE_N
        total_tiles = num_tiles_m * num_tiles_n * batch_size

        occupancy = getattr(cfg, "occupancy", 1)
        num_ctas = getattr(cfg, "num_ctas", 1)

        base_programs = NUM_SMS // num_ctas
        grid_size = min(base_programs * occupancy, total_tiles)
        return (grid_size,)

    # Call autotuner to find the best config and execute the kernel
    cache_key = (batch_size, M, N, K, transpose_a, transpose_b, a.dtype, str(a.device))
    if cache_key not in _bmm_tune_cache:
        with ct.compiler_timeout(120):
            result = exhaustive_search(
                list(_bmm_autotune_configs()),
                stream,
                grid_fn,
                _static_persistent_bmm_kernel,
                args_fn,
                lambda cfg: {"num_ctas": cfg.num_ctas, "occupancy": cfg.occupancy},
            )
        best_cfg = result.best.config
        _bmm_tune_cache[cache_key] = (
            best_cfg,
            _static_persistent_bmm_kernel.replace_hints(num_ctas=best_cfg.num_ctas, occupancy=best_cfg.occupancy),
        )
    best_cfg, tuned_kernel = _bmm_tune_cache[cache_key]
    ct.launch(stream, grid_fn(best_cfg), tuned_kernel, args_fn(best_cfg))

    return output


def _bmm_fwd(a, b, transpose_a, transpose_b, static_persistent, kernel_configs=None):
    if transpose_a:
        Q_A, K_A, M = a.shape
    else:
        Q_A, M, K_A = a.shape
    if transpose_b:
        Q_B, N, K_B = b.shape
    else:
        Q_B, K_B, N = b.shape
    assert K_A == K_B, "incompatible dimensions"
    assert Q_A == Q_B, "incompatible dimensions"

    # Create output tensor
    output = torch.empty((Q_A, M, N), device=a.device, dtype=a.dtype)

    if static_persistent:
        _persistent_bmm_autotune_base(
            torch.cuda.current_stream(), a, b, output, Q_A, M, N, K_A, transpose_a, transpose_b
        )
    else:
        assert not transpose_a, "Transpose A is not supported for BMM"
        assert not transpose_b, "Transpose B is not supported for BMM"
        # Defaults for non-persistent schedule (lighter tiles)
        default_configs = {
            "TILE_M": 128,
            "TILE_N": 128,
            "TILE_K": 32,
        }
        if kernel_configs is None:
            kernel_configs = default_configs
        else:
            kernel_configs = {**default_configs, **kernel_configs}
        TILE_M = kernel_configs.get("TILE_M")
        TILE_N = kernel_configs.get("TILE_N")
        TILE_K = kernel_configs.get("TILE_K")
        # Grid calculation
        grid = (ceil(M / TILE_M), ceil(N / TILE_N), Q_A)
        ct.launch(
            torch.cuda.current_stream(),
            grid,
            _bmm_kernel,
            (a, b, output, TILE_M, TILE_N, TILE_K),
        )

    return output


def _stored_layout(t):
    # Returns (s, transposed) with t == s.transpose(1, 2) when transposed. A gradient that
    # arrives as a transposed view is then passed to the kernel through its transpose flag.
    if t.is_contiguous():
        return t, False
    if t.transpose(1, 2).is_contiguous():
        return t.transpose(1, 2), True
    return t.contiguous(), False


class _BMMFunction(torch.autograd.Function):
    # C[q] = op(A[q]) @ op(B[q]), with the same gradient formulas as matmul, per batch:
    #   dop(A) = dC @ op(B).T   and   dop(B) = op(A).T @ dC
    # The backward always uses the static persistent kernel, since the non-persistent
    # kernel does not take transposed operands.
    # The backward is not differentiable itself (first-order gradients only), so
    # once_differentiable makes double backward raise instead of returning wrong values.

    @staticmethod
    def forward(ctx, a, b, transpose_a, transpose_b, static_persistent, kernel_configs):
        ctx.save_for_backward(a, b)
        ctx.transpose_a = transpose_a
        ctx.transpose_b = transpose_b
        return _bmm_fwd(a, b, transpose_a, transpose_b, static_persistent, kernel_configs)

    @staticmethod
    @once_differentiable
    def backward(ctx, dc):
        a, b = ctx.saved_tensors
        transpose_a = ctx.transpose_a
        transpose_b = ctx.transpose_b
        # dC == g.T (per batch) when g_t
        g, g_t = _stored_layout(dc)
        da = None
        db = None
        if ctx.needs_input_grad[0]:
            if transpose_a:
                # A is stored as (Q, K, M): dA = op(B) @ dC.T
                da = _bmm_fwd(b, g, transpose_b, not g_t, True)
            else:
                # dA = dC @ op(B).T
                da = _bmm_fwd(g, b, g_t, not transpose_b, True)
        if ctx.needs_input_grad[1]:
            if transpose_b:
                # B is stored as (Q, N, K): dB = dC.T @ op(A)
                db = _bmm_fwd(g, a, not g_t, transpose_a, True)
            else:
                # dB = op(A).T @ dC
                db = _bmm_fwd(a, g, not transpose_a, g_t, True)
        return da, db, None, None, None, None


# Backend registration
@register_impl("bmm", backend="cutile")
def bmm(a, b, transpose_a=False, transpose_b=False, static_persistent=True, **kwargs):
    """
    Batch Matrix Multiplication using CuTile

    Args:
        a: Input tensor A with shape (Q, M, K) where Q is the batch size
        b: Input tensor B with shape (Q, K, N) where Q is the batch size
        transpose_a: Whether to transpose A
        transpose_b: Whether to transpose B
        static_persistent: Whether to use static persistent schedule
        **kwargs: Additional arguments, including kernel_configs if needed (TILE_M, TILE_N, TILE_K, GROUP_SIZE_M, num_ctas)

    Returns:
        Output tensor C with shape (Q, M, N) where Q is the batch size
    """
    transpose_a = bool(transpose_a)
    transpose_b = bool(transpose_b)
    kernel_configs = kwargs.get("kernel_configs", None)

    if torch.is_grad_enabled() and (a.requires_grad or b.requires_grad):
        return _BMMFunction.apply(a, b, transpose_a, transpose_b, static_persistent, kernel_configs)
    return _bmm_fwd(a, b, transpose_a, transpose_b, static_persistent, kernel_configs)
