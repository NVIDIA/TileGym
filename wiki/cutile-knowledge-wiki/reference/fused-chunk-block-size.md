---
id: fused-chunk-block-size
kind: reference
title: fused-chunk-block-size (code snapshot)
summary: Frozen code snapshot (2026-11); cited by: kernel-scan-histogram
used_by: [kernel-scan-histogram]
---

<!--- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. --->

<!--- SPDX-License-Identifier: MIT --->

Snapshot from a production cuTile codebase — illustrative evidence, not canonical source.

```python
    BS = min(32, _next_power_of_2(S))
    BT = 32 if reverse and S == 64 else 128
```
