---
id: fused-chunk-causal-mask
kind: reference
title: Chunk-carry scan with tail-padding mask (code snapshot)
summary: Frozen code snapshot (2026-11) — chunk-carry cumsum loop with tail-padding masking; cited by: kernel-scan-histogram
used_by: [kernel-scan-histogram]
---

<!--- SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved. --->

<!--- SPDX-License-Identifier: MIT --->

Snapshot from a production cuTile codebase — illustrative evidence, not canonical source.

```python
        # zero padded tail so it does not pollute the running sum / cumsum
        b_s = ct.where(m_t[:, None], b_s, 0.0)

        if REVERSE:
            b_c = b_z[None, :] + ct.cumsum(b_s, axis=0, reverse=True)
        else:
            b_c = b_z[None, :] + ct.cumsum(b_s, axis=0)
        if HAS_SCALE:
            b_c = b_c * scale
        ct.store(o_seg, index=(i_t, i_h, i_s), tile=ct.astype(b_c, o.dtype).reshape((BT, 1, BS)), allow_tma=False)
        b_z = b_z + ct.sum(b_s, axis=0)
```
