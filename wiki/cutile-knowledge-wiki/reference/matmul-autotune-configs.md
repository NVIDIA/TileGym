---
id: matmul-autotune-configs
kind: reference
title: matmul-autotune-configs (code snapshot)
summary: Frozen code snapshot (2026-11); cited by: tech-group-swizzle
used_by: [tech-group-swizzle]
---

<!--- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. --->

<!--- SPDX-License-Identifier: MIT --->

Snapshot from a production cuTile codebase — illustrative evidence, not canonical source.

```python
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
```
