# B=64 完整 Compatibility 摘要

Stage 5A 使用 0.5B Q4_K_M、28 请求、三次全新 CUDA 进程。每次均为 Orin CUDA、25/25 Full Offload、无 CPU fallback、结构通过且请求级决策完全可重复。

| 路径对 | First-token | Exact sequence | Common-prefix | Max / Mean logit diff |
|---|---:|---:|---:|---:|
| Clean / Resident | 0.892857 | 0.750000 | 0.848214 | 2.079790 / 0.146536 |
| Resident / Cached | 0.928571 | 0.857143 | 0.901786 | 1.855280 / 0.094462 |
| Clean / Cached | 0.964286 | 0.857143 | 0.937500 | 1.127700 / 0.111015 |

Full/Partial/Miss 为 7/9/12。结果表明 B=64 的结构正确性与同布局重复性通过，但不同 Resident CUDA 布局不承诺逐 Token 或逐 Logit 一致。资源：GR3D mean/max 为 63.028%/99%，RAM max 为 5401 MiB，最高温度 56.906°C。
