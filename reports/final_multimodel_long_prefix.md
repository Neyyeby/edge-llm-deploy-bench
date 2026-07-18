# 多模型长前缀摘要

Stage 5B 对 Qwen2.5 0.5B、1.5B、3B Q4_K_M 在 512/1024/2048 Token、B=64 下完成 81 个有效 CUDA Case；全部为 Full Offload，未混入 CPU/Mixed fallback。

| 模型 | Deployment Speedup | Same-plan Speedup | Full Hit | Partial | 2048 Cached p95 ms |
|---|---:|---:|---:|---:|---:|
| 0.5B | 1.17–1.20x | 1.71–1.77x | 27.005–102.677x | 2.029–2.265x | 710.215 |
| 1.5B | 1.32–1.35x | 1.71–1.76x | 55.560–222.200x | 2.126–2.322x | 1699.776 |
| 3B | 1.41–1.43x | 1.75–1.78x | 60.115–229.478x | 2.160–2.353x | 3137.085 |

模型越大，Cache 管理开销的相对比例越低；Full Hit 收益非常高，但 Miss 与 Entry Build 会增加尾延迟。机器可读汇总见 [model_prefix_comparison.csv](model_prefix_comparison.csv) 和 [reuse_bucket_comparison.csv](reuse_bucket_comparison.csv)。
