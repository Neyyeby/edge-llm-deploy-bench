# Release Evidence Manifest

生成日期：2026-07-18。以下文件均为小型、可审计的最终汇总；Raw 请求、RSS、tegrastats、模型、构建目录和本机 session 信息均未纳入 Release。

| Release 文件 | 来源阶段/文件 | 测试分支与提交 | 模型 / Backend | 请求与口径 | Source SHA256 |
|---|---|---|---|---|---|
| `block_size_comparison.csv`、`final_block_size_performance.md` | 5.7 Phase 4C `block_size_comparison.csv` | `stable/stage-5.7-block-cache` / `b5cd5e1` | 0.5B Q4_K_M / CUDA 25/25 | 36 valid runs；B16/32/64/128 三路径 | `b128b117b2733dfb901e899ee49e5dcb962ab7afa4c9f6c10612c2a48161374a` |
| `final_b64_compatibility.md` | 5A summary | Stage 5A 文档 / `a79c4c3` | 0.5B Q4_K_M / CUDA 25/25 | 28 × 3；Compatibility | `1bd64e062267d6e05bb767314cc076fb2f478ba820eb61ae48d395dfbff489f2` |
| `model_prefix_comparison.csv`、`reuse_bucket_comparison.csv`、`final_multimodel_long_prefix.md` | 5B summary | `test/stage-5.8-multimodel-long-prefix` / `b0bd136` | 0.5B/1.5B/3B Q4_K_M / Full CUDA | 81 formal cases；512/1024/2048 | `3cc642b7381e47ef0fe2e28f02742a70c572aff099769ebd8a84c6db1e4d3f57`；`a3d57988c0f347037655c0915800c333a2b82bd7cf20994b1bf6dd192c062649` |
| `stress_scenario_summary.csv`、`final_cache_stress.md` | 5C summary | `test/stage-5.9-cache-stress` / `3b8f2d1` | 1.5B/3B Q4_K_M / Full CUDA | 6 formal cases、1200 请求；稳定性/Churn | `ce938496e987d57726657b5234a03255972aebf33522c0c25cf46a893b1916c4`；摘要 `485ca2b24c048a153be37a2ef5a608878e840b32dd5797a25a89f16aae2a70fd` |

结论口径：报告只陈述记录模型、设备、量化、Trace、CUDA 配置和测量期内的结果；不构成跨设备、随机采样、并发服务或无限运行时间的承诺。
