# Edge LLM Deploy Bench

这是一个面向 Jetson 的 `llama.cpp` 块对齐前缀缓存（Block-Aligned Prefix Cache）评测与复现项目。它解决长公共前缀请求重复预填充的问题：将完整逻辑 Token 块索引为常驻缓存（Resident Cache）Entry，复用部分复制到 Worker Sequence，仅计算未命中的后缀。

## 核心能力

- B=64 的 Full Hit、Partial Hit、Miss、准入拒绝、驱逐、Promotion、Rollback 与 Token Budget 审计。
- Monolithic、规范化预填充（Canonical Prefill）与 Cached 三条隔离性能路径。
- 结构正确性、功能兼容性、数值兼容性三层 Contract；不把跨 Resident CUDA 布局的 Token/Logit 差异隐藏为成功。
- Qwen2.5 0.5B/1.5B/3B Q4_K_M 的 512/1024/2048 Token 长前缀矩阵，以及 Hotset、缓存抖动（Churn）和 3B Boundary 稳定性测试。

## 请求流程

```mermaid
flowchart LR
  A[请求与前缀 Token] --> B[完整 B=64 逻辑块索引]
  B --> C{Full / Partial / Miss}
  C -->|Full| D[复制常驻范围]
  C -->|Partial| D
  C -->|Miss| E[规范化预填充]
  D --> F[仅预填充未命中后缀]
  E --> G[准入、驱逐或拒绝]
  F --> G --> H[Greedy Decode 与 Worker 清理]
```

关键模块是 `PrefixCacheManager`、Block Hash/Longest Prefix Lookup、Canonical Prefill
Plan、Workload Runner 与 CSV/资源审计器。Block 是逻辑 Token 范围，不是物理 KV Page；
项目未实现 PagedAttention、物理 KV Block Pool、跨进程持久化或多租户调度。

## 快速构建与验证

需要 CUDA-enabled llama.cpp、CMake、C++ Toolchain、Python 3；模型路径由使用者提供且
不得提交。命令从仓库根目录执行：

```bash
cmake -S cpp -B build_release_verify -DCMAKE_BUILD_TYPE=Release
cmake --build build_release_verify --target block_prefix_components_test prefix_cache_manager_bench -j2
./build_release_verify/block_prefix_components_test
python3 -B scripts/test_stage_5_9_cache_stress.py
```

CUDA Smoke、模型配置、Full CUDA Offload 判定与常见错误见[复现指南](docs/reproduction.md)。
运行日志必须显示 CUDA 初始化、实际完整 Offload、无 CPU fallback、非零 GR3D 和
`structural_match=true`；请求的 `--ngl` 数值本身不是 CUDA 证据。

## 核心结果与默认候选

在 Jetson Orin Nano、Qwen2.5 Q4_K_M、固定 Full/Partial/Miss Trace 与当前
llama.cpp 配置内，B=64 是默认候选：0.5B Full Trace 的 Deployment Speedup 为约
1.315x、Same-plan 为约 1.713x；但 Cached p95 仍可能高于 Monolithic。多模型长前缀的
Deployment Speedup 分别约为 0.5B 1.17–1.20x、1.5B 1.32–1.35x、3B 1.41–1.43x。
Full Hit 收益显著，而 Miss、Entry Build、Eviction 会拉高 p95/p99。

Stage 5C 的 6/6 正式 CUDA Case、1200 请求均通过结构、预算、Sequence ID 与 Worker
Cleanup 审计；未发现 suspected memory leak。Hotset p50 很低，但其 p95 仍由 Miss 主导。
完整结果与负面结果见[结果](docs/results.md)和 [reports/](reports/)。这些数据不意味着
B=64 是跨设备通用最优，也不保证不同 Resident CUDA 布局的生成 Token 全部一致。

## Correctness Contract 与限制

结构正确性是硬门禁；功能和数值 Compatibility 是公开测量而非被掩盖的假设。已知 Legacy
CUDA Exact Direct/Cached mismatch 保持冻结，未在 v1.0 修复或归因于 Block Cache。
Greedy Decode 用于隔离 Cache 与 Backend 差异；随机采样未纳入范围。

详细限制、时钟/功耗边界、串行工作负载和未实现能力见[已知限制](docs/known_limitations.md)。

## 文档导航

- [架构](docs/architecture.md)、[实现](docs/implementation.md)、[基准方法](docs/benchmark_methodology.md)
- [最终设计](docs/block_aligned_prefix_cache_design.md)、[结果](docs/results.md)、[复现](docs/reproduction.md)
- [最终报告](reports/)、[历史工程档案](docs/archive/README.md)

历史 Phase 文档不在首页逐项展开；它们是诊断证据，不是当前用户入口。
