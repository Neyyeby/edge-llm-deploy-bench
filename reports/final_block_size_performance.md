# 最终 Block Size 性能摘要

来源为 Stage 5.7 Phase 4C 的 36 个有效 Jetson CUDA 进程（0.5B Q4_K_M、28 请求 Full Trace、每个 `B × Path` 三次独立 Repeat）。`Deployment` 是 Monolithic/Cached，`Same-plan` 是 Canonical/Cached；不能只以 Full Hit 推导部署收益。

| B | Cached p50 / p95 ms | Same-plan | Deployment | Canonical 开销 | Miss penalty ms |
|---:|---:|---:|---:|---:|---:|
| 16 | 55.626 / 166.743 | 1.820x | 0.734x | 72.778 ms / 2.479x | +0.513 |
| 32 | 35.573 / 125.972 | 1.696x | 0.960x | 37.695 ms / 1.767x | +0.478 |
| 64 | 26.425 / 85.861 | 1.713x | 1.315x | 14.880 ms / 1.303x | +0.349 |
| 128 | 26.760 / 92.361 | 1.336x | 1.200x | 5.576 ms / 1.114x | +0.625 |

B=64 是本设备、模型、Trace 与配置下的默认候选：它具有最低 Cached p95 与最高整体 Deployment Speedup。它不是跨设备最优；B=16/32 的负部署结果、B=128 缺少 Partial 样本以及 Miss 尾延迟均保留在结论中。完整机器可读表见 [block_size_comparison.csv](block_size_comparison.csv)。
