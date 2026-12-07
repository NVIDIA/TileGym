---
id: fft-row-block-size
kind: reference
title: fft-row-block-size (code snapshot)
summary: Frozen code snapshot (2026-11); cited by: kernel-fft
used_by: [kernel-fft]
---

<!--- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. --->

<!--- SPDX-License-Identifier: MIT --->

Snapshot from a production cuTile codebase — illustrative evidence, not canonical source.

```python
    D = N * 2  # one tile per interleaved row
    grid = (math.ceil(batch / BS), 1, 1)
    kernel = _get_fft_kernel(occupancy)
```
