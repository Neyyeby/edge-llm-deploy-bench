# 常驻缓存稳定性与 Churn 摘要

Stage 5C 共选择 6 个有效正式 CUDA Case、1200 请求。Hotset 与 Churn 使用 1.5B Q4_K_M/2048，Boundary 使用 3B Q4_K_M/1024；全部 B=64、Greedy、独立进程。

| 场景 | 请求 × Repeat | Full/Partial/Miss | Reject/Evict | TTFT p50/p95/p99 ms | Leak |
|---|---:|---:|---:|---:|---|
| Hotset | 200 × 2 | 120/50/30 | 2/72 | 7.145/2141.783/2148.409；7.064/2141.584/2148.106 | 否 |
| Churn | 300 × 2 | 60/60/180 | 90/149 | 1568.420/1703.583/1704.750；1568.785/1704.561/1705.571 | 否 |
| 3B Boundary | 100 × 2 | 40/20/40 | 10/48 | 238.460/1499.504/1500.282；238.650/1499.521/1500.737 | 否 |

33/33 逐请求决策比较完全一致，Sequence ID、Entry/Token Budget 与 Worker Cleanup 均通过。Hotset RSS 稳定区间仅增加 0.435/0.516 MiB，虽保守标记为 drift，但远低于 256 MiB 与 5% 的联合泄漏阈值。详表见 [stress_scenario_summary.csv](stress_scenario_summary.csv)。
