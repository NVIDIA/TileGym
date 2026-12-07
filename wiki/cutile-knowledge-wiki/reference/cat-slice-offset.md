---
id: cat-slice-offset
kind: reference
title: cat-slice-offset (code snapshot)
summary: Frozen code snapshot (2026-07); cited by: kernel-gather-scatter
used_by: [kernel-gather-scatter]
---

<!--- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. --->

<!--- SPDX-License-Identifier: MIT --->

Snapshot from a production cuTile codebase — illustrative evidence, not canonical source.

```python
    # Slice the output 2D tensor along axis=1 to isolate this tensor's region.
    # Array.slice supports runtime start/stop and enables TMA for ct.store.
    slice_start = dim_offset * dim_prod_post
    slice_stop = (dim_offset + dim_size_in) * dim_prod_post
    # SLICE_DIVISOR is 16 only when the host has proved both bounds are
    # divisible by 16; otherwise it is 1. This makes the alignment fact explicit
    # to cuTile without changing runtime scalar specialization.
    slice_start = (slice_start // SLICE_DIVISOR) * SLICE_DIVISOR
    slice_stop = (slice_stop // SLICE_DIVISOR) * SLICE_DIVISOR
    out_slice = out_2d.slice(1, slice_start, slice_stop)

    # 2D TMA store into the sliced output region.
    ct.store(out_slice, index=(bid_pre, bid_inner), tile=data.reshape((1, BLOCK_INNER)))
```
