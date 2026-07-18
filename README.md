# Edge LLM Deploy Bench

Edge LLM Deploy Bench 是一个面向 Jetson 的 `llama.cpp` 常驻前缀复用评测项目。
当前工程方向是块对齐前缀缓存（Block-Aligned Prefix Cache）：索引并校验完整的
逻辑 Token 块，将可复用范围复制到 Worker Sequence，只对未命中的后缀执行预填充。

项目分别报告结构正确性（Structural Correctness）、功能兼容性（Functional
Compatibility）和数值兼容性（Numerical Compatibility）。缓存运行通过结构门禁，
不等于不同 CUDA 布局之间必然逐位一致或逐 Token 一致。

## 文档

- [架构](docs/architecture.md)
- [实现](docs/implementation.md)
- [基准方法](docs/benchmark_methodology.md)
- [结果](docs/results.md)
- [已知限制](docs/known_limitations.md)
- [复现](docs/reproduction.md)
- [Stage 5.7 详细设计](docs/block_aligned_prefix_cache_design.md)

## 当前范围

冻结的 Stage 5.7 基线包含常驻 Block Cache、Monolithic/Canonical/Cached 性能路径、
CUDA 验证、确定性组件测试和基准审计工具。Stage 5B 已在不修改核心的前提下，使用
三个本地 Qwen2.5 Q4_K_M 规模和经目标 tokenizer 校准的 512/1024/2048 Token
前缀评估 B=64。

以下项目级结论仍明确保留：

- `TODO_B64_FULL_COMPATIBILITY`
- `TODO_FINAL_RECOMMENDATION`

Stage 5B 完成了全部 81 个正式 CUDA Case：0.5B、1.5B、3B Q4_K_M × 三个
Prefix Target × 三条隔离路径 × 三次 Repeat。三个模型均实现 Full CUDA Offload，
最大稳定前缀均达到 2048 Token。矩阵采用确定性技术文档、实际复用比例分桶、隔离
性能进程和每模型 Compatibility Smoke。边界化结果见[结果](docs/results.md)。

Stage 5C 进一步完成 1.5B Hotset 200、Churn 300 和 3B Boundary 100 三种确定性
Trace，每种正式重复两次，共 1200 个请求。6/6 正式运行通过结构、CUDA、序列生命
周期、预算和逐请求重复性审计；未判定 `suspected_memory_leak`。结果见
[稳定性与生命周期评测](docs/results.md#稳定性与生命周期评测)。这些结果仍不构成
跨设备或跨模型系列的通用部署推荐。

## 仓库边界

模型、生成输出、构建目录、tegrastats 日志和阶段内部审阅记录只作为本地证据，
不进入提交。Legacy CUDA mismatch 调查、Sampler 扩展、diagnostics 探针和
third-party Runtime 修改均不属于当前收口范围。
