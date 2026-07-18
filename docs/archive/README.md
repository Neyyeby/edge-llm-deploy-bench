# 历史工程文档索引

本目录保存形成 v1.0 过程中产生的设计、诊断与审阅证据。它们用于解释决策路径、复查失败实验和技术面试讨论，不是最终用户的首选入口，也不替代主线文档中的当前结论。

## 目录范围

- `early_runtime_design/`：项目目标、初版 Runtime 设计、llama.cpp API 笔记、KV Sequence Cache、Prompt Cache、量化、Profiling 与旧运行命令。
- `stage_5_7/`：Block Cache 在 Phase 1、2、2B、2C、3、4A、4B、4C 的工程诊断历史。文中可能保留当时的失败结果、旧方案和原始命令。

## 建议阅读顺序

1. 先阅读项目 [README](../../README.md)、[架构](../architecture.md)、[结果](../results.md) 和[限制](../known_limitations.md)。
2. 需要理解当前语义时阅读[最终设计](../block_aligned_prefix_cache_design.md)。
3. 需要追溯严格一致性、CUDA 环境或性能矩阵的来由时，再按阶段阅读 `stage_5_7/`。
4. 复现实验时以[复现指南](../reproduction.md)和 `reports/` 为准，不依赖旧命令的本机路径。

历史失败实验不表示最终实现仍处于该状态；它们被保留是为了公开边界和避免重复同一条错误路线。原始 CLI、路径、日志字段、模型名、Token ID 与 commit hash 保持原样，叙述以中文为主。
