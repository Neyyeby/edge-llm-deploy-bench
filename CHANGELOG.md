# Changelog

## v1.0 — Block-Aligned Resident Prefix Cache

- 固定逻辑 Token Block 的 Full/Partial/Miss 常驻前缀复用，保留 LRU、Admission、Eviction、Promotion、Rollback 和 Token Budget 审计。
- 提供结构正确性、功能兼容性和数值兼容性 Contract；已知 Legacy CUDA mismatch 保持冻结。
- 在 Jetson CUDA 上完成 B64 Compatibility、0.5B/1.5B/3B 长前缀和 Hotset/Churn/Boundary 稳定性评测。
- 结果与限制以 `reports/`、`docs/results.md` 和 `docs/known_limitations.md` 为准；不声明跨设备最优或通用服务器级能力。
