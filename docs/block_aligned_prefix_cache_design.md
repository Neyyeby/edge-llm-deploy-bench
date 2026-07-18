# 块对齐常驻前缀缓存最终设计

## 范围与数据平面

v1.0 采用 Fast Resident Block Cache：一个统一 KV 的 `llama_context`、多个常驻
Sequence Entry、链式 Block Lookup、Token 二次校验和按 Block 范围的 `seq_copy`。它
不引入 Radix Tree、PagedAttention、物理 KV Pool 或外部化 Sequence State Cache。

选择该方案是为了避免每个请求序列化/反序列化状态，同时公开 Resident CUDA 布局可能带来
的数值差异。早期严格重建 Prototype 的结论与失败路径保存在[工程档案](archive/README.md)。

## 逻辑 Block 与查找

对前缀长度 `N` 和 Block Size `B`，仅 `floor(N/B)` 个完整逻辑 Token 块参与索引；
remainder 会被计算，但不可复用。确定性 FNV-1a 哈希包含 namespace、B、parent hash、
Token ID 与 Token Count；哈希命中后一定进行 Token 比较，因此碰撞不会静默成为命中。

Canonical Prefill Plan 精确覆盖 `[0,N)` 一次：按完整 Block 顺序执行，最后至多执行一个
remainder。短于一个 Block 的前缀保持未命中并走无缓存路径，不插入 Cache Entry。

## 请求路径

```mermaid
flowchart TD
  R[请求前缀] --> L[Longest Block Prefix Lookup]
  L -->|Full Hit| C[复制完整可复用范围]
  L -->|Partial Hit| C
  L -->|Miss| P[规范化预填充]
  C --> S[预填充未命中后缀]
  P --> A[准入 / 驱逐 / 拒绝]
  S --> A --> D[Query Eval 与 Greedy Decode]
  D --> W[清理 Worker Sequence]
```

Full/Partial/Miss 分类、Block Alignment、`seq_copy` 范围、LRU、Admission、Eviction、
Promotion、Rollback、Token Budget 与 Worker 生命周期均是冻结语义。Partial 命中会保护
Source Sequence，预算不足时安全回退；每个请求结束后审计 Worker 清理、Entry/Token
占用、合法 Sequence ID 与结构结果。

## 三层 Correctness Contract

| 层次 | 硬性要求或测量内容 |
|---|---|
| 结构正确性 | Token/Block 校验、分类、范围、位置、Sequence ID、预算、Worker Cleanup、有限 Logit、运行时错误传播；是硬门禁。 |
| 功能兼容性 | First-token、Exact Sequence、长度、Common Prefix 与生成 Token ID；公开分布，不假定 100% 一致。 |
| 数值兼容性 | 首 Token Logit 的 max/mean 差异、Top-k、margin、overlap、翻转和 mismatch ID；不截断。 |

`compatibility`（默认）要求结构通过和同布局重复性通过；`strict` 是诊断合同，要求
Clean Canonical/Cached 精确生成序列和零首 Token Logit 差异。Legacy 保持其历史
`all_match` 行为，不被该策略改变。

## Resident Layout 边界

统一 KV allocator 中的创建、复制、Decode 与临时 Sequence 清理会改变物理执行布局。
即使逻辑 Token/Position 相同，Resident Direct、Cached 与 Clean Canonical 也可能产生
不同 Logit 或生成 Token。因此 v1.0 承诺可审计的结构与同布局重复性，不承诺跨布局
bitwise identity。B=64 完整 Compatibility 的 Clean/Cached sequence rate 为 0.857143，
其余差异见 [reports/final_b64_compatibility.md](../reports/final_b64_compatibility.md)。

## 性能与容量

性能必须在独立进程的 Monolithic、Canonical、Cached 路径测量。`Same-plan` 比较
Canonical/Cached，`Deployment` 比较 Monolithic/Cached；二者不可混用。Full Hit 可获得
高收益，但 Miss、Entry Build、Eviction 和 Canonicalization Overhead 会影响 p95/p99。

容量由 Context、模型/KV Buffer、Entry Count、Token Budget、Batch/Micro-batch Shape 和
Worker Safety Guard 共同决定。2048 Token Workload 使用有效 `ctx=7168` 和能接收实际
2049 Token 的 Batch；`ctx=4096` 仅能容纳 1889 个有效 Cache Token，属于配置边界而非
OOM。更多测量见[结果](results.md)和[最终报告](../reports/)。

## v1.0 冻结边界

不实现随机采样、Beam Search、Speculative Decoding、并发调度、多租户隔离、物理 KV
Block Pool、跨进程持久化或新 Block Size Sweep；不修改 Legacy CUDA mismatch、Greedy
Sampler、diagnostics 或 `third_party/llama.cpp`。历史诊断与 Phase 记录位于
`docs/archive/stage_5_7/`，不构成当前用户入口。
