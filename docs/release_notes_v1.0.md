# v1.0 Release Notes

v1.0 发布块对齐常驻前缀缓存（Block-Aligned Resident Prefix Cache）的工程实现、可审计汇总和 Jetson CUDA 证据。它通过逻辑 Block 前缀索引区分 Full、Partial 与 Miss，并在既有 `PrefixCacheManager` 的 LRU、Admission、Eviction、Promotion、Rollback 和 Token Budget 策略内工作。

本版本包含 Canonical Prefill、三层 Correctness Contract、0.5B/1.5B/3B 长前缀矩阵及 Hotset/Churn/3B Boundary 压力场景。B64 是记录的 Jetson Orin Nano、Qwen2.5 Q4_K_M、Greedy 和指定 Trace 下的默认候选，而不是跨设备最优值。

限制同样属于发布内容：Miss、Entry Build 和 Eviction 会影响 p95/p99；跨 Resident CUDA Layout 不承诺 Token/Logit 恒等；Legacy CUDA Exact mismatch、随机采样、并发、多租户、物理 KV Page Pool 与跨进程持久化不在 v1.0 范围。详见[结果](results.md)和[限制](known_limitations.md)。
