# 基准方法

## 三层正确性 Contract

正确性分为三层报告，不压缩为单一 Boolean。

```mermaid
flowchart TD
  Run[Benchmark 请求] --> S{结构正确性}
  S -- 失败 --> Stop[运行无效，不进入性能统计]
  S -- 通过 --> F[功能兼容性]
  F --> N[数值兼容性]
  N --> Report[发布三层结果]
  F --> Tokens[First Token、Exact Sequence、Common Prefix]
  N --> Logits[最大或平均 Logit 差、Top ID、Margin 与 Overlap]
  S --> Invariants[对齐、范围、预算、Seq 生命周期、有限 Logit]
```

- 结构正确性是硬门禁。
- 功能兼容性衡量生成 Token 的一致程度。
- 数值兼容性公开 Logit 差异，不对差异执行 Clamp。

`compatibility_run_pass` 要求结构正确且同布局可重复，不声明不同布局必然具有通用的
Token 一致性。

## 隔离性能路径

Compatibility 评测执行 Clean Canonical、Resident Direct 和 Cached 路径，用于归因
正确性。Performance 评测为每个进程只分配一条路径，避免跨路径 CUDA/Context 预热。

```mermaid
flowchart LR
  Trace[固定 Request Trace] --> Fork{新进程选择单一路径}
  Fork --> M[Monolithic<br/>部署无 Cache 基线]
  Fork --> C[Canonical<br/>分块计划但无 Cache]
  Fork --> K[Cached<br/>常驻块复用]
  M --> A[请求 CSV、Runtime Log、tegrastats]
  C --> A
  K --> A
  A --> Audit[CUDA、结构、温度有效性门禁]
  Audit --> Summary[Repeat 与请求聚合]
```

比较公式为：

```text
规范化开销       = canonical / monolithic
同计划加速比     = canonical / cached
部署加速比       = monolithic / cached
```

## CUDA 有效性门禁

每个选中运行必须证明 CUDA 初始化、Orin Compute Capability 8.7、目标模型全部 Layer
Offload、CUDA model/KV/compute buffer 存在、无 CPU Fallback、GR3D 非零、请求行完整、
数值有限并通过结构门禁。CPU Fallback 或 Thermal Invalid 的运行不会参与平均。

每个 Repeat 使用新 Benchmark 进程、空 Cache 和专用 tegrastats 进程。采集器以精确
PID 启动、检查、停止、`wait` 并独立审计。

## Repeatability

Repeat 比较 Request Order、分类、Matched Block/Token、Cache/Source/Target/Worker
Sequence ID、Eviction Identity/Order、三组生成 Token、Logit 指标、Mismatch ID 和结构
结果。性能波动报告 mean、median、standard deviation、CV、min、max、p50、p95；
Stress 额外报告 p99。

## Batch Shape 与常驻布局依赖

`n_batch`、`n_ubatch`、Segment Boundary 和 KV Layout 会改变 CUDA Kernel Shape 与
数值累积。常驻 Sequence 共享统一分配器，因此即使逻辑 Token 和 Position 相同，
Copy/Promotion 形成的物理布局仍可能不同于 Clean Context。

结果只适用于记录的模型、Trace、Batch Shape、设备状态和 Runtime Revision。跨设备或
跨模型推荐需要独立受控矩阵。

## 多模型与长前缀设计

模型从本地 GGUF Inventory 选择，每个目标规模优先 Qwen2.5 Q4_K_M。Quantization、
Layer、Native Context、Tokenizer、Loadability 和实际 Offload 分开记录；缺失规模不会
用其他模型系列替代。

目标长度为 512、1024、2048 Token。生成器使用目标模型自身 tokenizer，并拒绝超过
±5% 的长度。14-request Trace 包含 A Miss/Full、由 A 派生的 75/50/25% Partial、
A Promotion、独立 B/C/D、Eviction、驱逐后重访和两次短于一个块的请求。生成器比较
完整 A/Partial Token-ID Stream，防止拼接边界 Token Merge 静默减少一个 B=64 块。
Partial 实测验收区间为 0.17–0.33、0.42–0.58 和 0.67–0.83。

每个模型先执行 512 Token 的 Monolithic、Canonical、Cached Pilot。1024 Token
Compatibility Smoke 记录三层正确性。只有模型加载、CUDA Buffer、Offload、结构、
内存和温度门禁通过后才进入正式矩阵。Full CUDA 和 Mixed Offload 属于不同类别。
逻辑 Batch 至少提升到实际最大前缀并逐 Case 记录；Micro-batch 保持模型专属配置。
3B 必须先通过 2048 Token Capacity Pilot。

结果按 model、size、quantization、prefix target、actual tokens、path、hit type、
reuse bucket、repeat 和 offload class 分组。空 Bucket 为 N/A。核心组合计算 mean、
median、standard deviation、CV、min、max、p50、p95；只有核心 TTFT CV 超过 5% 的
组合才追加 Repeat 4/5。

## 稳定性与 Churn 设计

Stage 5C 固定 B=64、Greedy、CUDA 和 Cached Performance Path：

- Hotset：1.5B Q4_K_M、2048 Token、200 请求、6 个 Entry，目标 60% Full、25%
  Partial、15% Miss。
- Churn：同一主模型和前缀、300 请求、1 个 Entry，目标 20% Full、20% Partial、
  60% Miss；通过 Source Protection 产生真实 Admission Reject 和频繁 Eviction。
- Boundary：3B Q4_K_M、1024 Token、100 请求、2 个 Entry，混合命中并执行中等
  Eviction，但不刻意制造 OOM。

每场景执行两个新进程 Repeat，Cache 从空状态开始。正式运行前执行短 Warmup；主模型
压力前后执行相同 Compatibility Smoke，3B 在 Boundary 前执行一次 Smoke。Trace 顺序
和 seed 固定，Manifest 记录 Workload SHA256。

内存分析排除前 10% 样本，将剩余数据分为四个稳定区间，比较第一和最后区间的 System
RAM、Process RSS 与 Cache Occupancy，并计算整体及后半段线性趋势。只有 RSS 增加超过
256 MiB、增幅超过 5%、后半段持续正趋势且增长无法由 Occupancy 解释时，才标记
`suspected_memory_leak`；只满足部分条件时标记 `memory_drift_observed`。
