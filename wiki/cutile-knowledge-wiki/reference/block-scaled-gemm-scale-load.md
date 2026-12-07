---
id: block-scaled-gemm-scale-load
kind: reference
title: block-scaled-gemm-scale-load (code snapshot)
summary: Frozen code snapshot (2026-07); cited by: kernel-block-scaled-gemm
used_by: [kernel-block-scaled-gemm]
---

<!--- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. --->

<!--- SPDX-License-Identifier: MIT --->

Snapshot from a production cuTile codebase — illustrative evidence, not canonical source.

```python
            # ─── In-kernel scale unswizzle ───
            a_scale_5d = ct.load(
                a_scale_ptr,
                index=(0, pid_m, k, 0, 0),
                shape=(1, SCALE_REP_M, SCALE_REP_K, 2, 256),
                padding_mode=zero_pad,
            )
            a_scale_6d = ct.reshape(a_scale_5d, (1, SCALE_REP_M, SCALE_REP_K, 32, 4, 4))
            a_scale_perm = ct.permute(a_scale_6d, (0, 1, 4, 3, 2, 5))
            a_scale_block = ct.reshape(a_scale_perm, (BLOCK_M, SCALES_PER_BLOCK_K))
```
