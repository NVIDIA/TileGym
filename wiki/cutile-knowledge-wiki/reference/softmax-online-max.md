---
id: softmax-online-max
kind: reference
title: softmax-online-max (code snapshot)
summary: Frozen code snapshot (2026-11); cited by: kernel-softmax
used_by: [kernel-softmax]
---

<!--- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. --->

<!--- SPDX-License-Identifier: MIT --->

Snapshot from a production cuTile codebase — illustrative evidence, not canonical source.

```python
    for tile_idx in range(NUM_TILES):
        cols = offsets + tile_idx * TILE_SIZE
        chunk = ct.gather(input, (row_idx, cols), check_bounds=check_bounds, padding_value=-math.inf)
        chunk = ct.astype(chunk, ct.float32)
        new_max = ct.maximum(row_max, ct.max(chunk, 0, keepdims=True))
        denominator = denominator * ct.exp(row_max - new_max, rounding_mode=RMd.APPROX)
        denominator = denominator + ct.sum(ct.exp(chunk - new_max, rounding_mode=RMd.APPROX), 0, keepdims=True)
        row_max = new_max
```
