# 实现说明

## 模块职责

| 区域 | 职责 |
|---|---|
| `cache/block_prefix_index.*` | 链式 Block Hash、Token 校验、最长完整块匹配 |
| `cache/prefix_cache_manager.*` | Entry 所有权、Sequence ID、LRU、Admission、Eviction、Token Budget 和统计 |
| `benchmark/canonical_prefill_plan.*` | 将 `[0,N)` 精确拆分为完整块和至多一个 Remainder |
| `benchmark/canonical_prefill_executor.*` | 以连续 Position 执行规范化 Segment |
| `benchmark/workload_runner.*` | Reference、Resident、Cached 和隔离性能路径 |
| `benchmark/capacity_planner.*` | Context、Batch、KV、Worker 与 Cache 容量检查 |
| `benchmark/metrics.*` | 请求级结构、功能、数值、耗时和 Cache Telemetry |
| `runtime/llama_runtime_adapter.*` | 模型/Context 所有权及 llama.cpp Runtime 操作 |
| `runtime/sampler.*` | 冻结的确定性 Greedy Decode |

## 规范化预填充

对于前缀长度 `N` 和块大小 `B`，规范化计划依次生成 `[0,B)`、`[B,2B)` 等完整
Segment；存在 Remainder 时再生成 `[floor(N/B)B,N)`。验证要求这些 Segment 有序、
无间隙、无重叠，并恰好覆盖一次 `[0,N)`。

无 Cache 的 Canonical Reference 和 Cached 路径的未命中部分共享该计划，从而将
Cache 收益与分块本身的成本分离。

## 请求处理

1. 清理并验证专用 Worker Sequence。
2. 执行最长已校验块前缀查找。
3. 分类为 Full Hit、Partial Hit 或 Miss。
4. 仅在请求含完整可缓存块时预留 Target。
5. 保护 Partial Hit Source，避免其被 Eviction。
6. 只复制 `[0, matched_blocks × block_size)`。
7. 使用规范化 Position 预填充未命中后缀。
8. 计算 Query 并执行冻结的 Greedy Decode。
9. 成功时 Promotion，失败时 Rollback。
10. 删除 Worker 并验证 Manager/KV 不变量。

## LRU、Admission 与 Eviction

LRU 以 Entry 为单位。Admission 在预留 Cache Sequence 前检查 Entry 容量和有效
Token Budget。Eviction 排除受保护 Source 和 In-flight Target。Eviction Metadata
记录 Identity、Token 数、Sequence ID 和顺序，以便跨 Repeat 审计。

B=64 短前缀修正属于 Contract Fix：没有完整块的前缀绕过 Reservation，始终保持
未缓存 Miss。该修正不改变 Block Hash、最长匹配、LRU、Token Budget 或 Eviction 策略。

## 正确性与失败处理

结构错误会直接向上传播，不会伪装成兼容性差异。Runtime 失败触发 Worker Cleanup
和 Target Rollback。功能 Token 差异与数值 Logit 差异继续作为 Compatibility Policy
下的显式指标。

实现明确不包含 Radix Tree、Physical Block Pool、PagedAttention、Externalized
State Cache、替代 Sampler，也不修改 `third_party/llama.cpp`。

## 评测工具

Stage 5B 只增加测试平面工具：离线 per-model tokenizer 校准器；确定性的 14-request
Full/25/50/75%-Partial/Miss/Eviction Trace；支持 tmux、Pilot、Compatibility、
Warmup、Performance、Thermal 和 Resume 的 Runner；以及动态 Layer、Reuse Bucket、
Repeat CV、资源和 OOM/Fallback 汇总器。

Stage 5C 在此基础上增加固定 Hotset/Churn/Boundary Trace、按 PID 管理的 RSS 采样、
请求级 Sequence/Budget/Worker Cleanup 字段和稳定区间趋势分析。新增字段只公开已有
运行状态，不改变 Cache 决策或 Performance Path。

模型专属 Prompt、绝对路径配置、Manifest、Raw CSV 和资源日志均位于 `outputs/`，
不属于实现提交。
