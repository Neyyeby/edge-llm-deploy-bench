# 已知限制

## 常驻布局依赖

逻辑 Token/Position 相等不能保证 CUDA KV Placement 或 Reduction Order 相同。因此
Resident Direct、Cached 和 Clean Canonical 即使满足全部结构不变量，也可能产生数值
差异或不同生成 Token。

## Compatibility 以测量为准

Compatibility Policy 接受结构正确且同布局可重复的运行，同时公开 First-token、
Exact-sequence、Common-prefix 和 Logit 差异。要求跨布局严格一致的应用需要采用不同的
Ownership Model，或独立评估可外部化的 State Representation。

CPU 与 CUDA 的功能兼容性分布也不必相同；本项目只公开实际测得的 First-token、
Sequence、Common-prefix 与 Logit 指标。Greedy Decode 用于隔离 Cache 与 Backend
差异，随机采样、Beam Search 和 Speculative Decoding 不在 v1.0 范围内。

## Legacy 路径

已知 Legacy CUDA Direct/Cached mismatch 保持冻结并继续披露。该问题不归因于 Block
Cache，项目收口不会修改、重跑或修复 Legacy 行为。

## 基准范围

- tegrastats 能耗为采样估计，不是硬件功率计结果。
- 未锁定时钟，温度与设备状态限制绝对数值的可比性。
- Batch 和 Micro-batch Shape 会影响规范化与 CUDA 执行。
- 当前矩阵只覆盖一个模型系列、一个 Q4_K_M Quantization 和一台 Jetson；多规模证据
  不等于通用推荐。
- 确定性 Hotset/Churn/Boundary Trace 不能替代更长生命周期、并发请求或真实线上负载。
- B=128 在特定 Trace 中可能没有 Partial 样本。
- 当前 Benchmark 为单进程、单请求、序列式执行；不代表并发调度、多租户隔离或在线
  排队行为。
- 未实现物理 KV Block Pool、PagedAttention 或跨进程 Cache 持久化；常驻 Entry 仅存在于
  当前 `llama_context` 生命周期。

Stage 5C 的两个 Repeat 和最多 300 请求/次只证明当前时长与预算边界内的稳定性。
Hotset 两个 Repeat 均被保守标记为微小 `memory_drift_observed`，但 RSS 增量仅为
0.435 MiB 和 0.516 MiB，远未达到泄漏双阈值。`suspected_memory_leak=false` 不等于
无限运行、其他模型、并发负载或其他设备无泄漏。Stress 评测没有授权修改 Sampler、
Prompt、Legacy Path、diagnostics 或 third-party Runtime。

## 模型可用性与容量

矩阵受设备上已有 GGUF 文件限制。缺失规模仍是缺失证据，不使用其他 Family 或
Quantization 冒充。Full CUDA 与 Mixed Offload 属于不同类别。

长前缀可行性受统一 KV 容量、Model Buffer、Entry Count、Token Budget、Batch Shape
和设备内存共同约束。已测试 2048 Token 矩阵需要有效 ctx 7168，并要求 Batch 能接收
校准后的最大 2049 Token；ctx 4096 仅暴露 1889 个有效 Cache Token，无法 Admission
目标前缀。这是配置边界而不是 OOM。实际 OOM 也只能作为容量边界报告，不能作为修改
Cache 语义或系统 Swap 的理由。

## 内存趋势判定

单个 RAM/RSS 峰值、Linux Page Cache 移动或 SWAP 波动不能单独证明泄漏。Stage 5C
使用排除前 10% 的稳定区间、Process RSS、System RAM、后半段趋势和 Cache Occupancy
联合判定。3B Boundary 只用于资源可行性，不作为主 Leak Trace。即使未发现
`suspected_memory_leak`，也不能外推到无限运行时间、其他模型或其他设备。

## 默认候选的边界

B=64 仅是 Jetson Orin Nano、Qwen2.5 Q4_K_M、当前 llama.cpp、Greedy 和所记录 Trace
下的默认候选，不是跨设备通用最优。0.5B 结果不能代表更大模型；3B 也不是服务器级
大模型。Canonical Prefill 的分段开销、Miss、Entry Build 和 Eviction 都可能提高
p95/p99，即使 Full Hit 非常快也不能省略这些成本。
