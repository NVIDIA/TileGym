# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# SPDX-License-Identifier: MIT

import cuda.tile as ct
import torch

from tilegym.backend import register_impl
from tilegym.experimental import experimental_kernel

from .utils import next_power_of_2


@ct.kernel
def _layer_norm_fwd_kernel(
    x,  # (N, C, W)
    y,  # (N, C, W)
    w,  # (C,)
    b,  # (C,)
    mean,  # (N, W)
    rstd,  # (N, W)
    C: ct.Constant[int],
    W: ct.Constant[int],
    EPS: ct.Constant[float],
    WEIGHT_SHIFT: ct.Constant[float],
    BLOCK_SIZE_C: ct.Constant[int],
    BLOCK_SIZE_W: ct.Constant[int],
):
    """
    Grid(N, W // BLOCK_SIZE_W)
    Each block normalizes the (C, BLOCK_SIZE_W) channel column for one (row, W-tile).

    ``BLOCK_SIZE_C`` is capped by the host launcher (see CHANNEL_BLOCK_CAP), so
    for large C this loop runs multiple iterations, each reducing a bounded
    (BLOCK_SIZE_C, BLOCK_SIZE_W) tile and accumulating into ``_mean`` / ``_var``.
    This is an exact strided partial reduction over the channel axis and keeps a
    single block from materialising the whole C run (register-spill cliff);
    the same cap protects the W==1 gather kernel below.

    The inputs are kept as their natural (N, C, W) / (N, W) / (C,) tensors and the
    per-block sub-tiles are read/written with block-indexed ``ct.load``/``ct.store``
    (TMA), so each block moves a contiguous sub-tile rather than addressing every
    element individually.

    Out-of-bounds handling is provided by the hardware instead of explicit masks:
      * ``padding_mode=ZERO`` on ``ct.load`` zeroes the [C, BLOCK_SIZE_C) rows and
        [W, BLOCK_SIZE_W) columns of the last tile, so they contribute 0 to the
        mean/variance reductions. Because the load indexes the genuine ``C`` axis of
        the 3-D tensor (not a flattened buffer), an OOB channel cannot alias the
        next row's data.
      * ``ct.store`` only writes the in-range extent, so OOB channel rows / W columns
        of the last tile are never written, with no offset redirection needed.
    """
    row = ct.bid(0)
    wtile = ct.bid(1)

    # compute mean over the channel axis C for each of the BLOCK_SIZE_W positions
    _mean = ct.zeros((BLOCK_SIZE_C, BLOCK_SIZE_W), dtype=ct.float32)
    for col_start in range(0, C, BLOCK_SIZE_C):
        col_tile = col_start // BLOCK_SIZE_C
        x_tile = ct.load(
            x,
            index=(row, col_tile, wtile),
            shape=(1, BLOCK_SIZE_C, BLOCK_SIZE_W),
            padding_mode=ct.PaddingMode.ZERO,
        )
        x_tile = ct.astype(ct.reshape(x_tile, (BLOCK_SIZE_C, BLOCK_SIZE_W)), ct.float32)
        _mean = _mean + x_tile

    mean_val = ct.sum(_mean, axis=0) / C  # (BLOCK_SIZE_W,)
    ct.store(mean, index=(row, wtile), tile=ct.reshape(mean_val, (1, BLOCK_SIZE_W)), allow_tma=False)

    # compute variance
    mean_row = ct.reshape(mean_val, (1, BLOCK_SIZE_W))
    _var = ct.zeros((BLOCK_SIZE_C, BLOCK_SIZE_W), dtype=ct.float32)
    for col_start in range(0, C, BLOCK_SIZE_C):
        col_tile = col_start // BLOCK_SIZE_C
        x_tile = ct.load(
            x,
            index=(row, col_tile, wtile),
            shape=(1, BLOCK_SIZE_C, BLOCK_SIZE_W),
            padding_mode=ct.PaddingMode.ZERO,
        )
        x_tile = ct.astype(ct.reshape(x_tile, (BLOCK_SIZE_C, BLOCK_SIZE_W)), ct.float32)
        # OOB rows/cols loaded as 0; subtracting the mean would make them nonzero,
        # so re-zero the OOB channel rows before the sum of squares. Only rows can
        # alias a real mean; guard the [C, BLOCK_SIZE_C) rows explicitly.
        col_offsets = col_start + ct.arange(BLOCK_SIZE_C, dtype=ct.int32)
        mask_C = ct.reshape(col_offsets < C, (BLOCK_SIZE_C, 1))
        x_centered = ct.where(mask_C, x_tile - mean_row, ct.zeros((BLOCK_SIZE_C, BLOCK_SIZE_W), dtype=ct.float32))
        _var = _var + x_centered * x_centered

    var_val = ct.sum(_var, axis=0) / C  # (BLOCK_SIZE_W,)
    rstd_val = ct.rsqrt(var_val + EPS)
    ct.store(rstd, index=(row, wtile), tile=ct.reshape(rstd_val, (1, BLOCK_SIZE_W)), allow_tma=False)

    # normalization and affine transformation
    rstd_row = ct.reshape(rstd_val, (1, BLOCK_SIZE_W))
    for col_start in range(0, C, BLOCK_SIZE_C):
        col_tile = col_start // BLOCK_SIZE_C
        x_tile = ct.load(
            x,
            index=(row, col_tile, wtile),
            shape=(1, BLOCK_SIZE_C, BLOCK_SIZE_W),
            padding_mode=ct.PaddingMode.ZERO,
        )
        x_tile = ct.astype(ct.reshape(x_tile, (BLOCK_SIZE_C, BLOCK_SIZE_W)), ct.float32)

        w_tile = ct.load(w, index=(col_tile,), shape=(BLOCK_SIZE_C,), padding_mode=ct.PaddingMode.ZERO)
        w_tile = ct.reshape(ct.astype(w_tile, ct.float32), (BLOCK_SIZE_C, 1)) + WEIGHT_SHIFT
        b_tile = ct.load(b, index=(col_tile,), shape=(BLOCK_SIZE_C,), padding_mode=ct.PaddingMode.ZERO)
        b_tile = ct.reshape(ct.astype(b_tile, ct.float32), (BLOCK_SIZE_C, 1))

        x_hat = (x_tile - mean_row) * rstd_row
        y_tile = x_hat * w_tile + b_tile
        y_tile = ct.astype(y_tile, x.dtype)
        ct.store(
            y,
            index=(row, col_tile, wtile),
            tile=ct.reshape(y_tile, (1, BLOCK_SIZE_C, BLOCK_SIZE_W)),
            allow_tma=False,
        )


@ct.kernel
def _layer_norm_fwd_kernel_gather(
    x,
    y,
    w,
    b,
    mean,
    rstd,
    STRIDE_N: ct.Constant[int],
    STRIDE_C: ct.Constant[int],
    STRIDE_W: ct.Constant[int],
    C: ct.Constant[int],
    W: ct.Constant[int],
    EPS: ct.Constant[float],
    WEIGHT_SHIFT: ct.Constant[float],
    BLOCK_SIZE_C: ct.Constant[int],
    BLOCK_SIZE_W: ct.Constant[int],
    N_ELEMENTS: ct.Constant[int],
    STAT_N_ELEMENTS: ct.Constant[int],
):
    """
    Grid(N, W // BLOCK_SIZE_W)

    Coalescing-friendly path, selected by the host when the innermost (W) extent
    is narrower than TMA_MIN_INNER_EXTENT. Flat gather/scatter addressing walks
    the contiguous C*W slab directly, so a BLOCK_SIZE_C channel run is fetched as
    wide accesses regardless of how small W is. The block-indexed ct.load tiles
    used by _layer_norm_fwd_kernel above have an innermost box extent of only W
    elements here, which serialises the channel reads.

    Each block gets (1, C, BLOCK_SIZE_W) input data, matching (C,) weights.
    Will use a for loop to access (1, BLOCK_SIZE_C, BLOCK_SIZE_W) data every iter.
    """
    row = ct.bid(0)
    tub_start = ct.bid(1) * BLOCK_SIZE_W

    # compute mean
    if BLOCK_SIZE_W == 1:
        _mean = ct.zeros((BLOCK_SIZE_C,), dtype=ct.float32)
    else:
        _mean = ct.zeros((BLOCK_SIZE_C, BLOCK_SIZE_W), dtype=ct.float32)

    tub_offsets = tub_start + ct.arange(BLOCK_SIZE_W, dtype=ct.int32)
    mask_W = tub_offsets < W
    tub_offsets_strided = tub_offsets * STRIDE_W

    for col_start in range(0, C, BLOCK_SIZE_C):
        col_offsets = col_start + ct.arange(BLOCK_SIZE_C, dtype=ct.int32)
        mask_C = col_offsets < C

        if BLOCK_SIZE_W == 1:
            indices = row * STRIDE_N + col_offsets * STRIDE_C
            x_tile = ct.gather(x, indices, padding_value=0)
            x_tile = ct.astype(x_tile, ct.float32)
            # Mask out elements beyond C (they point to next row's data!)
            x_tile = ct.where(mask_C, x_tile, ct.zeros((BLOCK_SIZE_C,), dtype=ct.float32))
            _mean = _mean + x_tile
        else:
            offsets = ct.reshape(col_offsets, (BLOCK_SIZE_C, 1)) * STRIDE_C + ct.reshape(
                tub_offsets_strided, (1, BLOCK_SIZE_W)
            )
            offsets = row * STRIDE_N + offsets
            mask = ct.bitwise_and(
                ct.reshape(mask_C, (BLOCK_SIZE_C, 1)),
                ct.reshape(mask_W, (1, BLOCK_SIZE_W)),
            )

            x_tile = ct.gather(x, offsets, padding_value=0)
            x_tile = ct.astype(x_tile, ct.float32)
            # Mask out OOB C/W lanes: ct.gather returns the padding value only
            # when the computed offset is outside the buffer, but for OOB
            # col_offsets (>= C) the offset stride_c * col_offsets still lands
            # inside the buffer — in the next row's data — and gather returns
            # that real (wrong) value. Explicit mask mirrors what the
            # BLOCK_SIZE_W == 1 branch and the _var path already do.
            x_tile = ct.where(mask, x_tile, ct.zeros((BLOCK_SIZE_C, BLOCK_SIZE_W), dtype=ct.float32))
            _mean = _mean + x_tile

    mean_val = ct.sum(_mean, axis=0) / C

    if BLOCK_SIZE_W == 1:
        mean_offsets = ct.full((1,), row * W, dtype=ct.int32)
        mean_val_reshaped = ct.reshape(mean_val, (1,))
        ct.scatter(mean, mean_offsets, mean_val_reshaped)
    else:
        mean_offsets = row * W + tub_offsets
        # Redirect OOB W lanes (tub_offsets >= W) to an out-of-bounds sentinel
        # so they don't corrupt the next row's mean slot in the flat (N*W,) buffer.
        safe_mean_offsets = ct.where(mask_W, mean_offsets, ct.full((BLOCK_SIZE_W,), STAT_N_ELEMENTS, dtype=ct.int32))
        ct.scatter(mean, safe_mean_offsets, mean_val)

    # compute std
    if BLOCK_SIZE_W == 1:
        _var = ct.zeros((BLOCK_SIZE_C,), dtype=ct.float32)
    else:
        _var = ct.zeros((BLOCK_SIZE_C, BLOCK_SIZE_W), dtype=ct.float32)

    for col_start in range(0, C, BLOCK_SIZE_C):
        col_offsets = col_start + ct.arange(BLOCK_SIZE_C, dtype=ct.int32)
        mask_C = col_offsets < C

        if BLOCK_SIZE_W == 1:
            indices = row * STRIDE_N + col_offsets * STRIDE_C
            x_tile = ct.gather(x, indices, padding_value=0)
            x_tile = ct.astype(x_tile, ct.float32)
            x_centered = ct.where(
                mask_C,
                x_tile - mean_val,
                ct.zeros((BLOCK_SIZE_C,), dtype=ct.float32),
            )
        else:
            offsets = ct.reshape(col_offsets, (BLOCK_SIZE_C, 1)) * STRIDE_C + ct.reshape(
                tub_offsets_strided, (1, BLOCK_SIZE_W)
            )
            offsets = row * STRIDE_N + offsets
            mask = ct.bitwise_and(
                ct.reshape(mask_C, (BLOCK_SIZE_C, 1)),
                ct.reshape(mask_W, (1, BLOCK_SIZE_W)),
            )

            x_tile = ct.gather(x, offsets, padding_value=0)
            x_tile = ct.astype(x_tile, ct.float32)
            mean_val_reshaped = ct.reshape(mean_val, (1, BLOCK_SIZE_W))
            x_centered = ct.where(
                mask,
                x_tile - mean_val_reshaped,
                ct.zeros((BLOCK_SIZE_C, BLOCK_SIZE_W), dtype=ct.float32),
            )

        _var = _var + x_centered * x_centered

    var_val = ct.sum(_var, axis=0) / C
    rstd_val = ct.rsqrt(var_val + EPS)

    if BLOCK_SIZE_W == 1:
        rstd_offsets = ct.full((1,), row * W, dtype=ct.int32)
        rstd_val_reshaped = ct.reshape(rstd_val, (1,))
        ct.scatter(rstd, rstd_offsets, rstd_val_reshaped)
    else:
        rstd_offsets = row * W + tub_offsets
        # Same OOB redirection as the mean scatter above.
        safe_rstd_offsets = ct.where(mask_W, rstd_offsets, ct.full((BLOCK_SIZE_W,), STAT_N_ELEMENTS, dtype=ct.int32))
        ct.scatter(rstd, safe_rstd_offsets, rstd_val)

    # normalization and affine transformation
    if BLOCK_SIZE_W != 1:
        mean_val = ct.reshape(mean_val, (1, BLOCK_SIZE_W))
        rstd_val = ct.reshape(rstd_val, (1, BLOCK_SIZE_W))

    for col_start in range(0, C, BLOCK_SIZE_C):
        col_offsets = col_start + ct.arange(BLOCK_SIZE_C, dtype=ct.int32)
        mask_C = col_offsets < C

        if BLOCK_SIZE_W == 1:
            indices = row * STRIDE_N + col_offsets * STRIDE_C
            x_tile = ct.gather(x, indices, padding_value=0)
            x_tile = ct.astype(x_tile, ct.float32)
            w_tile = ct.gather(w, col_offsets, padding_value=0)
            w_tile = w_tile + WEIGHT_SHIFT
            b_tile = ct.gather(b, col_offsets, padding_value=0)
        else:
            offsets = ct.reshape(col_offsets, (BLOCK_SIZE_C, 1)) * STRIDE_C + ct.reshape(
                tub_offsets_strided, (1, BLOCK_SIZE_W)
            )
            offsets = row * STRIDE_N + offsets
            mask = ct.bitwise_and(
                ct.reshape(mask_C, (BLOCK_SIZE_C, 1)),
                ct.reshape(mask_W, (1, BLOCK_SIZE_W)),
            )

            x_tile = ct.gather(x, offsets, padding_value=0)
            x_tile = ct.astype(x_tile, ct.float32)
            w_tile = ct.gather(w, col_offsets, padding_value=0)
            w_tile = ct.reshape(w_tile, (BLOCK_SIZE_C, 1))
            w_tile = w_tile + WEIGHT_SHIFT
            b_tile = ct.gather(b, col_offsets, padding_value=0)
            b_tile = ct.reshape(b_tile, (BLOCK_SIZE_C, 1))

        x_hat = (x_tile - mean_val) * rstd_val
        y_tile = x_hat * w_tile + b_tile
        y_tile = ct.astype(y_tile, x.dtype)

        if BLOCK_SIZE_W == 1:
            indices = row * STRIDE_N + col_offsets * STRIDE_C
            # Redirect invalid indices to out-of-bounds (n_elements) to prevent race conditions
            safe_indices = ct.where(mask_C, indices, ct.full((BLOCK_SIZE_C,), N_ELEMENTS, dtype=ct.int32))
            ct.scatter(y, safe_indices, y_tile)
        else:
            # Redirect invalid indices to out-of-bounds (n_elements)
            safe_offsets = ct.where(mask, offsets, ct.full((BLOCK_SIZE_C, BLOCK_SIZE_W), N_ELEMENTS, dtype=ct.int32))
            ct.scatter(y, safe_offsets, y_tile)


@experimental_kernel
@ct.kernel
def _layer_norm_bwd_rows_kernel(
    dx,  # (N, C)
    dy,  # (N, C)
    x,  # (N, C)
    weight,  # (C,)
    mean,  # (N,)
    rstd,  # (N,)
    dw,  # (TILE_N,) fp32, zero filled
    db,  # (TILE_N,) fp32, zero filled
    C: ct.Constant[int],
    WEIGHT_SHIFT: ct.Constant[float],
    TILE_M: ct.Constant[int],
    TILE_N: ct.Constant[int],
):
    """
    Backward for the W == 1 case (normalize over the last dim of a 2D view).

    Persistent grid-stride loop over row tiles. A tile holds TILE_M full rows, so the
    row sums for dx are done in registers. Each block keeps its dw / db partial sums in
    registers and adds them once at the end with relaxed atomics.

    dx = rstd * (w * dy - x_hat * mean(x_hat * w * dy) - mean(w * dy))
    dw = sum over rows of dy * x_hat, db = sum over rows of dy
    """
    bid = ct.bid(0)
    blocks = ct.num_blocks(0)
    M = x.shape[0]
    upper = (M + TILE_M - 1) // TILE_M
    inv_c = 1.0 / C

    w = ct.astype(ct.load(weight, index=(0,), shape=(TILE_N,), padding_mode=ct.PaddingMode.ZERO), ct.float32)
    w = ct.reshape(w, (1, TILE_N)) + WEIGHT_SHIFT
    dw_acc = ct.full((1, TILE_N), 0.0, dtype=ct.float32)
    db_acc = ct.full((1, TILE_N), 0.0, dtype=ct.float32)

    for i in range(bid, upper, blocks):
        # padded rows/cols load as 0, so dy is 0 there and they add nothing to the sums
        xt = ct.astype(ct.load(x, index=(i, 0), shape=(TILE_M, TILE_N), padding_mode=ct.PaddingMode.ZERO), ct.float32)
        dyt = ct.astype(ct.load(dy, index=(i, 0), shape=(TILE_M, TILE_N), padding_mode=ct.PaddingMode.ZERO), ct.float32)
        mu = ct.reshape(ct.load(mean, index=(i,), shape=(TILE_M,), padding_mode=ct.PaddingMode.ZERO), (TILE_M, 1))
        r = ct.reshape(ct.load(rstd, index=(i,), shape=(TILE_M,), padding_mode=ct.PaddingMode.ZERO), (TILE_M, 1))

        xhat = (xt - mu) * r
        wdy = dyt * w
        c1 = ct.sum(xhat * wdy, axis=1, keepdims=True) * inv_c
        c2 = ct.sum(wdy, axis=1, keepdims=True) * inv_c
        dxt = (wdy - xhat * c1 - c2) * r
        ct.store(dx, index=(i, 0), tile=ct.astype(dxt, dx.dtype), allow_tma=False)

        dw_acc = dw_acc + ct.sum(dyt * xhat, axis=0, keepdims=True)
        db_acc = db_acc + ct.sum(dyt, axis=0, keepdims=True)

    offsets = ct.arange(TILE_N, dtype=ct.int32)
    ct.atomic_add(dw, offsets, ct.reshape(dw_acc, (TILE_N,)), check_bounds=False, memory_order=ct.MemoryOrder.RELAXED)
    ct.atomic_add(db, offsets, ct.reshape(db_acc, (TILE_N,)), check_bounds=False, memory_order=ct.MemoryOrder.RELAXED)


@experimental_kernel
@ct.kernel
def _layer_norm_bwd_long_rows_dx_kernel(
    dx,  # (N, C)
    dy,  # (N, C)
    x,  # (N, C)
    weight,  # (C,)
    mean,  # (N,)
    rstd,  # (N,)
    C: ct.Constant[int],
    WEIGHT_SHIFT: ct.Constant[float],
    BLOCK_SIZE_C: ct.Constant[int],
):
    """
    Grid(N,)
    dx for W == 1 when a row is too long to keep in one tile. One block per row,
    first loop over C chunks gets the two row sums, second loop writes dx.
    """
    row = ct.bid(0)
    inv_c = 1.0 / C
    mu = ct.reshape(ct.load(mean, index=(row,), shape=(1,)), (1, 1))
    r = ct.reshape(ct.load(rstd, index=(row,), shape=(1,)), (1, 1))

    _c1 = ct.zeros((1, BLOCK_SIZE_C), dtype=ct.float32)
    _c2 = ct.zeros((1, BLOCK_SIZE_C), dtype=ct.float32)
    for col_start in range(0, C, BLOCK_SIZE_C):
        col_tile = col_start // BLOCK_SIZE_C
        xt = ct.astype(
            ct.load(x, index=(row, col_tile), shape=(1, BLOCK_SIZE_C), padding_mode=ct.PaddingMode.ZERO), ct.float32
        )
        dyt = ct.astype(
            ct.load(dy, index=(row, col_tile), shape=(1, BLOCK_SIZE_C), padding_mode=ct.PaddingMode.ZERO), ct.float32
        )
        wt = ct.load(weight, index=(col_tile,), shape=(BLOCK_SIZE_C,), padding_mode=ct.PaddingMode.ZERO)
        wt = ct.reshape(ct.astype(wt, ct.float32), (1, BLOCK_SIZE_C)) + WEIGHT_SHIFT
        xhat = (xt - mu) * r
        wdy = dyt * wt
        _c1 = _c1 + xhat * wdy
        _c2 = _c2 + wdy

    c1 = ct.sum(_c1, axis=1, keepdims=True) * inv_c
    c2 = ct.sum(_c2, axis=1, keepdims=True) * inv_c

    for col_start in range(0, C, BLOCK_SIZE_C):
        col_tile = col_start // BLOCK_SIZE_C
        xt = ct.astype(
            ct.load(x, index=(row, col_tile), shape=(1, BLOCK_SIZE_C), padding_mode=ct.PaddingMode.ZERO), ct.float32
        )
        dyt = ct.astype(
            ct.load(dy, index=(row, col_tile), shape=(1, BLOCK_SIZE_C), padding_mode=ct.PaddingMode.ZERO), ct.float32
        )
        wt = ct.load(weight, index=(col_tile,), shape=(BLOCK_SIZE_C,), padding_mode=ct.PaddingMode.ZERO)
        wt = ct.reshape(ct.astype(wt, ct.float32), (1, BLOCK_SIZE_C)) + WEIGHT_SHIFT
        xhat = (xt - mu) * r
        dxt = (dyt * wt - xhat * c1 - c2) * r
        ct.store(dx, index=(row, col_tile), tile=ct.astype(dxt, dx.dtype), allow_tma=False)


# replace_hints returns a new kernel object, so the experimental marker is re-applied.
_layer_norm_bwd_long_rows_dx_kernel_occ2 = experimental_kernel(
    _layer_norm_bwd_long_rows_dx_kernel.replace_hints(occupancy=2)
)


@experimental_kernel
@ct.kernel
def _layer_norm_bwd_long_rows_dwdb_kernel(
    dy,  # (N, C)
    x,  # (N, C)
    mean,  # (N,)
    rstd,  # (N,)
    dw,  # (num C tiles * TILE_N,) fp32, zero filled
    db,  # (num C tiles * TILE_N,) fp32, zero filled
    TILE_M: ct.Constant[int],
    TILE_N: ct.Constant[int],
):
    """
    Grid(C // TILE_N, num_splits)
    dw / db for W == 1 with long rows. Each block owns one column tile and a strided
    subset of the row tiles, sums dy * x_hat and dy, then atomically adds the totals.
    """
    ctile = ct.bid(0)
    split = ct.bid(1)
    num_splits = ct.num_blocks(1)
    M = x.shape[0]
    upper = (M + TILE_M - 1) // TILE_M

    acc_dw = ct.zeros((TILE_M, TILE_N), dtype=ct.float32)
    acc_db = ct.zeros((TILE_M, TILE_N), dtype=ct.float32)
    for i in range(split, upper, num_splits):
        xt = ct.astype(
            ct.load(x, index=(i, ctile), shape=(TILE_M, TILE_N), padding_mode=ct.PaddingMode.ZERO), ct.float32
        )
        dyt = ct.astype(
            ct.load(dy, index=(i, ctile), shape=(TILE_M, TILE_N), padding_mode=ct.PaddingMode.ZERO), ct.float32
        )
        mu = ct.reshape(ct.load(mean, index=(i,), shape=(TILE_M,), padding_mode=ct.PaddingMode.ZERO), (TILE_M, 1))
        r = ct.reshape(ct.load(rstd, index=(i,), shape=(TILE_M,), padding_mode=ct.PaddingMode.ZERO), (TILE_M, 1))
        xhat = (xt - mu) * r
        acc_dw = acc_dw + dyt * xhat
        acc_db = acc_db + dyt

    offsets = ctile * TILE_N + ct.arange(TILE_N, dtype=ct.int32)
    ct.atomic_add(dw, offsets, ct.sum(acc_dw, axis=0), check_bounds=False, memory_order=ct.MemoryOrder.RELAXED)
    ct.atomic_add(db, offsets, ct.sum(acc_db, axis=0), check_bounds=False, memory_order=ct.MemoryOrder.RELAXED)


@experimental_kernel
@ct.kernel
def _layer_norm_bwd_dx_kernel(
    dx,  # (N, C, W)
    dy,  # (N, C, W)
    x,  # (N, C, W)
    w,  # (C,)
    mean,  # (N, W)
    rstd,  # (N, W)
    C: ct.Constant[int],
    WEIGHT_SHIFT: ct.Constant[float],
    BLOCK_SIZE_C: ct.Constant[int],
    BLOCK_SIZE_W: ct.Constant[int],
):
    """
    Grid(N * num_w_tiles,)
    dx for the general (N, C, W) layout, same tiling as _layer_norm_fwd_kernel.
    The grid is 1D so a large W can't go past the 65535 limit on grid.y.

    First loop over C accumulates the two channel sums for each W position,
    second loop recomputes x_hat and writes dx.
    """
    num_w_tiles = (x.shape[2] + BLOCK_SIZE_W - 1) // BLOCK_SIZE_W
    bid = ct.bid(0)
    row = bid // num_w_tiles
    wtile = bid % num_w_tiles
    inv_c = 1.0 / C

    mu = ct.load(mean, index=(row, wtile), shape=(1, BLOCK_SIZE_W), padding_mode=ct.PaddingMode.ZERO)
    r = ct.load(rstd, index=(row, wtile), shape=(1, BLOCK_SIZE_W), padding_mode=ct.PaddingMode.ZERO)

    _c1 = ct.zeros((BLOCK_SIZE_C, BLOCK_SIZE_W), dtype=ct.float32)
    _c2 = ct.zeros((BLOCK_SIZE_C, BLOCK_SIZE_W), dtype=ct.float32)
    for col_start in range(0, C, BLOCK_SIZE_C):
        col_tile = col_start // BLOCK_SIZE_C
        xt = ct.load(
            x, index=(row, col_tile, wtile), shape=(1, BLOCK_SIZE_C, BLOCK_SIZE_W), padding_mode=ct.PaddingMode.ZERO
        )
        xt = ct.astype(ct.reshape(xt, (BLOCK_SIZE_C, BLOCK_SIZE_W)), ct.float32)
        dyt = ct.load(
            dy, index=(row, col_tile, wtile), shape=(1, BLOCK_SIZE_C, BLOCK_SIZE_W), padding_mode=ct.PaddingMode.ZERO
        )
        dyt = ct.astype(ct.reshape(dyt, (BLOCK_SIZE_C, BLOCK_SIZE_W)), ct.float32)
        wt = ct.load(w, index=(col_tile,), shape=(BLOCK_SIZE_C,), padding_mode=ct.PaddingMode.ZERO)
        wt = ct.reshape(ct.astype(wt, ct.float32), (BLOCK_SIZE_C, 1)) + WEIGHT_SHIFT

        xhat = (xt - mu) * r
        wdy = dyt * wt
        _c1 = _c1 + xhat * wdy
        _c2 = _c2 + wdy

    c1 = ct.reshape(ct.sum(_c1, axis=0), (1, BLOCK_SIZE_W)) * inv_c
    c2 = ct.reshape(ct.sum(_c2, axis=0), (1, BLOCK_SIZE_W)) * inv_c

    for col_start in range(0, C, BLOCK_SIZE_C):
        col_tile = col_start // BLOCK_SIZE_C
        xt = ct.load(
            x, index=(row, col_tile, wtile), shape=(1, BLOCK_SIZE_C, BLOCK_SIZE_W), padding_mode=ct.PaddingMode.ZERO
        )
        xt = ct.astype(ct.reshape(xt, (BLOCK_SIZE_C, BLOCK_SIZE_W)), ct.float32)
        dyt = ct.load(
            dy, index=(row, col_tile, wtile), shape=(1, BLOCK_SIZE_C, BLOCK_SIZE_W), padding_mode=ct.PaddingMode.ZERO
        )
        dyt = ct.astype(ct.reshape(dyt, (BLOCK_SIZE_C, BLOCK_SIZE_W)), ct.float32)
        wt = ct.load(w, index=(col_tile,), shape=(BLOCK_SIZE_C,), padding_mode=ct.PaddingMode.ZERO)
        wt = ct.reshape(ct.astype(wt, ct.float32), (BLOCK_SIZE_C, 1)) + WEIGHT_SHIFT

        xhat = (xt - mu) * r
        dxt = (dyt * wt - xhat * c1 - c2) * r
        dxt = ct.astype(dxt, dx.dtype)
        ct.store(
            dx,
            index=(row, col_tile, wtile),
            tile=ct.reshape(dxt, (1, BLOCK_SIZE_C, BLOCK_SIZE_W)),
            allow_tma=False,
        )


@experimental_kernel
@ct.kernel
def _layer_norm_bwd_dwdb_kernel(
    dy,  # (N, C, W)
    x,  # (N, C, W)
    mean,  # (N, W)
    rstd,  # (N, W)
    dw,  # (num C tiles * BLOCK_SIZE_C,) fp32, zero filled
    db,  # (num C tiles * BLOCK_SIZE_C,) fp32, zero filled
    BLOCK_SIZE_C: ct.Constant[int],
    BLOCK_SIZE_W: ct.Constant[int],
):
    """
    Grid(C // BLOCK_SIZE_C, num_splits)
    dw / db for the general (N, C, W) layout.

    Each block owns one channel tile and a strided subset of the (row, W tile)
    pairs, so the work spreads out even when N is small and W is large. It sums
    dy * x_hat and dy over them, then atomically adds the channel totals into dw / db.
    """
    ctile = ct.bid(0)
    split = ct.bid(1)
    num_splits = ct.num_blocks(1)
    num_w_tiles = (x.shape[2] + BLOCK_SIZE_W - 1) // BLOCK_SIZE_W
    total = x.shape[0] * num_w_tiles

    acc_dw = ct.zeros((BLOCK_SIZE_C, BLOCK_SIZE_W), dtype=ct.float32)
    acc_db = ct.zeros((BLOCK_SIZE_C, BLOCK_SIZE_W), dtype=ct.float32)
    for i in range(split, total, num_splits):
        row = i // num_w_tiles
        wtile = i % num_w_tiles
        xt = ct.load(
            x, index=(row, ctile, wtile), shape=(1, BLOCK_SIZE_C, BLOCK_SIZE_W), padding_mode=ct.PaddingMode.ZERO
        )
        xt = ct.astype(ct.reshape(xt, (BLOCK_SIZE_C, BLOCK_SIZE_W)), ct.float32)
        dyt = ct.load(
            dy, index=(row, ctile, wtile), shape=(1, BLOCK_SIZE_C, BLOCK_SIZE_W), padding_mode=ct.PaddingMode.ZERO
        )
        dyt = ct.astype(ct.reshape(dyt, (BLOCK_SIZE_C, BLOCK_SIZE_W)), ct.float32)
        mu = ct.load(mean, index=(row, wtile), shape=(1, BLOCK_SIZE_W), padding_mode=ct.PaddingMode.ZERO)
        r = ct.load(rstd, index=(row, wtile), shape=(1, BLOCK_SIZE_W), padding_mode=ct.PaddingMode.ZERO)
        xhat = (xt - mu) * r
        acc_dw = acc_dw + dyt * xhat
        acc_db = acc_db + dyt

    offsets = ctile * BLOCK_SIZE_C + ct.arange(BLOCK_SIZE_C, dtype=ct.int32)
    ct.atomic_add(dw, offsets, ct.sum(acc_dw, axis=1), check_bounds=False, memory_order=ct.MemoryOrder.RELAXED)
    ct.atomic_add(db, offsets, ct.sum(acc_db, axis=1), check_bounds=False, memory_order=ct.MemoryOrder.RELAXED)


# Backward tile settings. The default is the safe one, measured on A100 (sm_80): one
# row per tile and small tiles, since multi-row tiles measured significantly slower on sm_80.
# Bigger tiles are only used on GPUs they were measured on: B300 (sm_103, used for
# all datacenter Blackwell, sm_10x) and RTX 5090 (sm_120, used for sm_12x).
_BWD_CFG_DEFAULT = {
    "rows_max_tile_n": 4096,  # longer rows use the long-rows kernels
    "rows_tile_elems": 1,  # TILE_M = max(1, rows_tile_elems // TILE_N) -> one row per tile
    "rows_grid_per_sm": 2,
    "long_dx_block_c": 2048,
    "long_dx_block_c_wide": 1024,  # rows wider than 12288
    "long_dx_occupancy2": False,
    "long_dwdb_tile": (16, 512),
    "long_dwdb_splits_per_sm": 4,
    "ncw_dx_tile_elems": 1024,
    "ncw_dwdb_block_c": 16,
    "ncw_dwdb_splits_per_sm": 4,
}
_BWD_CFG_BLACKWELL_DC = {
    "rows_max_tile_n": 8192,
    "rows_tile_elems": 4096,
    "rows_grid_per_sm": 1,
    "long_dx_block_c": 2048,
    "long_dx_block_c_wide": 1024,
    "long_dx_occupancy2": True,
    "long_dwdb_tile": (8, 1024),
    "long_dwdb_splits_per_sm": 2,
    "ncw_dx_tile_elems": 4096,
    "ncw_dwdb_block_c": 32,
    "ncw_dwdb_splits_per_sm": 2,
}
_BWD_CFG_BLACKWELL = {
    "rows_max_tile_n": 8192,
    "rows_tile_elems": 4096,
    "rows_grid_per_sm": 1,
    "long_dx_block_c": 4096,
    "long_dx_block_c_wide": 4096,
    "long_dx_occupancy2": False,
    "long_dwdb_tile": (32, 256),
    "long_dwdb_splits_per_sm": 4,
    "ncw_dx_tile_elems": 4096,
    "ncw_dwdb_block_c": 32,
    "ncw_dwdb_splits_per_sm": 2,
}
_bwd_device_info = {}  # device index -> (config, number of SMs)


def _bwd_config(device_index):
    info = _bwd_device_info.get(device_index)
    if info is None:
        props = torch.cuda.get_device_properties(device_index)
        if props.major == 10:
            cfg = _BWD_CFG_BLACKWELL_DC
        elif props.major == 12:
            cfg = _BWD_CFG_BLACKWELL
        else:
            cfg = _BWD_CFG_DEFAULT
        info = (cfg, props.multi_processor_count)
        _bwd_device_info[device_index] = info
    return info


def _squash_axis(x, start_dim, end_dim):
    """
    Squashes x to shape (N, C, W) where C are axes from start_dim to end_dim.
    """
    shape = x.shape
    # correct negative indexing
    if start_dim < 0:
        start_dim += len(shape)
    if end_dim < 0:
        end_dim += len(shape)
    assert start_dim < end_dim

    # squash N
    N = 1
    for i in range(start_dim):
        N *= shape[i]
    # squash C
    C = 1
    for i in range(start_dim, end_dim):
        C *= shape[i]

    return x.view(N, C, -1)


class _LayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, start_dim, end_dim, weight, bias, eps, weight_shift=0.0):
        # The kernel reads/writes per-block sub-tiles with block-indexed
        # ct.load/ct.store on the natural (N, C, W) tensors. Force contiguous
        # layouts so the (N, C, W) view is canonical (stride triple C*W, W, 1)
        # and matches the block indexing.
        x = x.contiguous()
        weight = weight.contiguous()
        bias = bias.contiguous()
        y = torch.empty_like(x)

        x_squashed = _squash_axis(x, start_dim, end_dim)
        N, C, W = x_squashed.shape
        # y shares x's memory layout; view it with the same squashed (N, C, W)
        # shape so ct.store block indices line up with the x load indices.
        y_squashed = _squash_axis(y, start_dim, end_dim)

        mean = torch.empty((N, W), dtype=torch.float32, device="cuda")
        rstd = torch.empty((N, W), dtype=torch.float32, device="cuda")

        def next_power_of_2(n):
            return 1 if n == 0 else 2 ** (n - 1).bit_length()

        BLOCK_SIZE_W = min(1024, next_power_of_2(W))
        MAX_FUSED_SIZE = 65536 // BLOCK_SIZE_W // x.element_size()

        # Which addressing wins is decided by the innermost (W) extent of the
        # per-block tile, not by any single W value. The block-indexed
        # ct.load/ct.store tiles of _layer_norm_fwd_kernel are (1, BLOCK_SIZE_C,
        # BLOCK_SIZE_W), but the underlying (N, C, W) tensor only has W
        # contiguous elements per channel, so the box can never fetch more than
        # W elements per row. Once W drops below a warp-quarter the channel
        # reads serialise and the whole kernel collapses.
        #
        # Measurement puts the turn at 16 *elements* in both dtypes, not at a
        # fixed byte count, so gate on the element extent. W == 1 is simply the
        # far end of this curve; W = 2/4/8 regress just as badly and must take
        # the same path.
        TMA_MIN_INNER_EXTENT = 16
        use_tiles = W >= TMA_MIN_INNER_EXTENT

        if use_tiles:
            # Per-block channel-tile cap for the tiled path. Without it,
            # BLOCK_SIZE_C = min(MAX_FUSED_SIZE, next_power_of_2(C)) lets a
            # single block materialise the whole C run in one tile and the f32
            # working set spills.
            # Each kernel's ``for col_start in range(0, C, BLOCK_SIZE_C)`` loop
            # then performs an EXACT strided partial reduction over the channel
            # axis (every channel is still summed, none dropped), so the cap is
            # numerics-preserving for arbitrary C. It only binds for large C;
            # the NCHW C=32 workload keeps BLOCK_SIZE_C == C and is unaffected.
            CHANNEL_BLOCK_CAP = 1024
            BLOCK_SIZE_C = min(MAX_FUSED_SIZE, next_power_of_2(C), CHANNEL_BLOCK_CAP)
        else:
            # The gather path is not register-bound the same way and the cap
            # is a net loss for it.
            BLOCK_SIZE_C = min(MAX_FUSED_SIZE, next_power_of_2(C))
        num_warps = min(max(BLOCK_SIZE_C // 256, 1), 8)

        if use_tiles:
            grid = (N, (W + BLOCK_SIZE_W - 1) // BLOCK_SIZE_W)

            ct.launch(
                torch.cuda.current_stream(),
                grid,
                _layer_norm_fwd_kernel,
                (
                    x_squashed,
                    y_squashed,
                    weight,
                    bias,
                    mean,
                    rstd,
                    C,
                    W,
                    eps,
                    weight_shift,
                    BLOCK_SIZE_C,
                    BLOCK_SIZE_W,
                ),
            )
        else:
            stride_n, stride_c, stride_w = x_squashed.stride()
            x_flat = x_squashed.reshape(-1)
            y_flat = y_squashed.reshape(-1)
            mean_flat = mean.reshape(-1)
            rstd_flat = rstd.reshape(-1)
            # n_elements / stat_n_elements are the OOB sentinels the gather
            # kernel redirects masked-off scatter lanes to. y_flat holds N*C*W
            # elements, mean/rstd only N*W, so they need separate sentinels.
            n_elements = y_flat.numel()
            stat_n_elements = mean_flat.numel()
            grid = (N, (W + BLOCK_SIZE_W - 1) // BLOCK_SIZE_W)

            ct.launch(
                torch.cuda.current_stream(),
                grid,
                _layer_norm_fwd_kernel_gather,
                (
                    x_flat,
                    y_flat,
                    weight,
                    bias,
                    mean_flat,
                    rstd_flat,
                    stride_n,
                    stride_c,
                    stride_w,
                    C,
                    W,
                    eps,
                    weight_shift,
                    BLOCK_SIZE_C,
                    BLOCK_SIZE_W,
                    n_elements,
                    stat_n_elements,
                ),
            )

        ctx.save_for_backward(x, weight, bias, mean, rstd)
        ctx.start_dim = start_dim
        ctx.end_dim = end_dim
        ctx.BLOCK_SIZE_C = BLOCK_SIZE_C
        ctx.BLOCK_SIZE_W = BLOCK_SIZE_W
        ctx.num_warps = num_warps
        ctx.weight_shift = weight_shift

        return y

    @staticmethod
    def backward(ctx, dy):
        x, weight, bias, mean, rstd = ctx.saved_tensors
        N, C, W = _squash_axis(x, ctx.start_dim, ctx.end_dim).shape
        dx, dw, db = _layer_norm_bwd(
            x,
            dy.contiguous(),
            weight,
            bias,
            mean,
            rstd,
            N,
            C,
            W,
            ctx.weight_shift,
            ctx.needs_input_grad[3],
            ctx.needs_input_grad[4],
        )
        return dx, None, None, dw, db, None, None


def _layer_norm_bwd(x, dy, weight, bias, mean, rstd, N, C, W, weight_shift, need_dw, need_db):
    """
    Backward of y = (x - mean) * rstd * (weight + weight_shift) + bias, normalized over C of the
    (N, C, W) view of x. Also used by the cuTile layer_norm_legacy backward (W == 1).

    x and dy must be contiguous; mean and rstd hold the N * W fp32 statistics of the forward.
    Returns (dx, dw, db), with dw / db None where not needed.
    """
    dx = torch.empty_like(x)
    x_squashed = x.view(N, C, W)
    dy_squashed = dy.view(N, C, W)
    dx_squashed = dx.view(N, C, W)
    mean = mean.view(N, W)
    rstd = rstd.view(N, W)
    w_flat = weight.reshape(-1)
    cfg, num_sms = _bwd_config(x.get_device())
    stream = torch.cuda.current_stream()
    need_dwdb = need_dw or need_db

    if W == 1 and next_power_of_2(C) <= cfg["rows_max_tile_n"]:
        # whole rows fit in one tile: one kernel for dx, dw and db
        TILE_N = next_power_of_2(C)
        TILE_M = max(1, cfg["rows_tile_elems"] // TILE_N)
        grid = (min(cfg["rows_grid_per_sm"] * num_sms, (N + TILE_M - 1) // TILE_M),)
        dwdb = torch.zeros((2, TILE_N), dtype=torch.float32, device=x.device)
        ct.launch(
            stream,
            grid,
            _layer_norm_bwd_rows_kernel,
            (
                dx_squashed.view(N, C),
                dy_squashed.view(N, C),
                x_squashed.view(N, C),
                w_flat,
                mean.view(N),
                rstd.view(N),
                dwdb[0],
                dwdb[1],
                C,
                weight_shift,
                TILE_M,
                TILE_N,
            ),
        )
    elif W == 1:
        # long rows: chunked dx kernel, then a separate dw/db kernel
        if cfg["long_dx_occupancy2"]:
            long_dx_kernel = _layer_norm_bwd_long_rows_dx_kernel_occ2
        else:
            long_dx_kernel = _layer_norm_bwd_long_rows_dx_kernel
        ct.launch(
            stream,
            (N,),
            long_dx_kernel,
            (
                dx_squashed.view(N, C),
                dy_squashed.view(N, C),
                x_squashed.view(N, C),
                w_flat,
                mean.view(N),
                rstd.view(N),
                C,
                weight_shift,
                cfg["long_dx_block_c"] if C <= 12288 else cfg["long_dx_block_c_wide"],
            ),
        )
        TILE_M, TILE_N = cfg["long_dwdb_tile"]
        num_c_tiles = (C + TILE_N - 1) // TILE_N
        dwdb = torch.zeros((2, num_c_tiles * TILE_N), dtype=torch.float32, device=x.device)
        if need_dwdb:
            num_row_tiles = (N + TILE_M - 1) // TILE_M
            num_splits = max(1, min(num_row_tiles, (cfg["long_dwdb_splits_per_sm"] * num_sms) // num_c_tiles))
            ct.launch(
                stream,
                (num_c_tiles, num_splits),
                _layer_norm_bwd_long_rows_dwdb_kernel,
                (
                    dy_squashed.view(N, C),
                    x_squashed.view(N, C),
                    mean.view(N),
                    rstd.view(N),
                    dwdb[0],
                    dwdb[1],
                    TILE_M,
                    TILE_N,
                ),
            )
    else:
        # general (N, C, W) layout
        BLOCK_SIZE_W = min(next_power_of_2(W), 128)
        BLOCK_SIZE_C = min(next_power_of_2(C), max(1, cfg["ncw_dx_tile_elems"] // BLOCK_SIZE_W))
        num_w_tiles = (W + BLOCK_SIZE_W - 1) // BLOCK_SIZE_W
        ct.launch(
            stream,
            (N * num_w_tiles,),
            _layer_norm_bwd_dx_kernel,
            (
                dx_squashed,
                dy_squashed,
                x_squashed,
                w_flat,
                mean,
                rstd,
                C,
                weight_shift,
                BLOCK_SIZE_C,
                BLOCK_SIZE_W,
            ),
        )

        BLOCK_SIZE_C = min(next_power_of_2(C), cfg["ncw_dwdb_block_c"])
        num_c_tiles = (C + BLOCK_SIZE_C - 1) // BLOCK_SIZE_C
        dwdb = torch.zeros((2, num_c_tiles * BLOCK_SIZE_C), dtype=torch.float32, device=x.device)
        if need_dwdb:
            num_splits = max(1, min(N * num_w_tiles, (cfg["ncw_dwdb_splits_per_sm"] * num_sms) // num_c_tiles))
            ct.launch(
                stream,
                (num_c_tiles, num_splits),
                _layer_norm_bwd_dwdb_kernel,
                (
                    dy_squashed,
                    x_squashed,
                    mean,
                    rstd,
                    dwdb[0],
                    dwdb[1],
                    BLOCK_SIZE_C,
                    BLOCK_SIZE_W,
                ),
            )

    # cast dw and db straight from the fp32 sums to their own dtypes
    dw = None
    db = None
    if need_dw and need_db and weight.dtype == bias.dtype:
        dwdb = dwdb[:, :C].to(weight.dtype)
        dw = dwdb[0].view(weight.shape)
        db = dwdb[1].view(bias.shape)
    else:
        if need_dw:
            dw = dwdb[0, :C].to(weight.dtype).view(weight.shape)
        if need_db:
            db = dwdb[1, :C].to(bias.dtype).view(bias.shape)
    return dx, dw, db


@register_impl("layer_norm", backend="cutile")
def layer_norm(x, start_dim, end_dim, weight, bias, eps, weight_shift=0.0, **kwargs):
    r"""
    Returns the LayerNorm of input. Normalization is performed starting from ``start_dim``
    and ending with ``end_dim`` (non inclusive).

    Args:
        input: Tensor of shape (\*, C1, ..., Ck, \*)
            where C1 is at start_dim and Ck is at end_dim-1
        start_dim: integer value indicating start of normalized dimension
        end_dim: integer value indicating end of normalized dimension
        weight: Tensor of shape (C1, ..., Ck)
        bias: Tensor of shape (C1, ..., Ck)
        eps: small scaler to be added to
            variance calculation prior to division.
        weight_shift: float value to be added to the weight
        **kwargs: Additional arguments for backend-specific configurations
    """
    return _LayerNorm.apply(x, start_dim, end_dim, weight, bias, eps, weight_shift)
