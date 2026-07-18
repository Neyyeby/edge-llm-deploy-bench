# 结果

本文档是项目级最终证据的稳定位置。阶段审阅记录和 Raw 输出只保留在本地，不进入提交。

## Stage 5.7 基线

冻结基线确认 Jetson CUDA 真实执行、结构正确、Cache 决策可重复、
Monolithic/Canonical/Cached 性能路径隔离，并显式报告功能与数值 Compatibility。
详细历史证据保留在 Stage 5.7 设计和本地审阅产物中。

## B=64 完整 Compatibility

Stage 5A 使用 Qwen2.5 0.5B Q4_K_M、B=64、28 请求、三次新 CUDA 进程。每次均为
Orin CUDA 25/25 Full Offload、无 CPU fallback、结构通过且请求级决策完全重复。

| 路径对 | First-token | Exact Sequence | Common-prefix | Max / Mean Logit Diff |
|---|---:|---:|---:|---:|
| Clean / Resident | 0.892857 | 0.750000 | 0.848214 | 2.079790 / 0.146536 |
| Resident / Cached | 0.928571 | 0.857143 | 0.901786 | 1.855280 / 0.094462 |
| Clean / Cached | 0.964286 | 0.857143 | 0.937500 | 1.127700 / 0.111015 |

Full/Partial/Miss 为 7/9/12；Clean/Cached mismatch request 为 `3;7;12;27`。这证明
结构正确性与同布局重复性，不证明不同 Resident CUDA 布局逐 Token 一致。GR3D mean/max
为 63.028%/99%，RAM max 为 5401 MiB，最高温度 56.906°C。

## Block Size 最终总表

Stage 5.7 Phase 4C 在 0.5B Q4_K_M 的 28-request Full Trace 上完成 B16/B32/B64/B128、
三路径、三 Repeat 的 36 个有效 CUDA 运行。Compatibility 为已知 Functional
Compatibility 测量，B64 的完整 28-request 结果见上一节。

| B | Monolithic p50/p95 | Canonical p50/p95 | Cached p50/p95 | Same-plan | Deployment | Functional Compatibility |
|---:|---:|---:|---:|---:|---:|---|
| 16 | 55.475 / 74.342 | 138.976 / 198.833 | 55.626 / 166.743 | 1.820x | 0.734x | Full：C/K sequence 0.821429 |
| 32 | 57.562 / 73.911 | 104.828 / 139.308 | 35.573 / 125.972 | 1.696x | 0.960x | Full：C/K sequence 0.857143 |
| 64 | 55.295 / 74.293 | 78.362 / 103.368 | 26.425 / 85.861 | 1.713x | 1.315x | Mini：C/K sequence 0.750000；完整 B64 见上表 |
| 128 | 55.283 / 73.717 | 64.297 / 91.571 | 26.760 / 92.361 | 1.336x | 1.200x | Mini：C/K sequence 0.875000 |

B64 的 p95 低于其余三种 B，并且在该 Trace 下取得最高 Deployment Speedup；但 p95 仍
可能高于 Monolithic，B16/B32 的 Deployment 分别为 0.734x/0.960x，不能只展示 Full Hit。

## 多模型矩阵

Stage 5B 在本地找到全部请求规模，并为每个规模选择 Q4_K_M 文件。全部 Pilot、
3B/2048 Capacity Pilot 和 81 个正式 Case 均通过结构与 CUDA 门禁。没有缺失模型，
也没有 Mixed/CPU Fallback 进入统计。

| 模型 | GGUF Bytes | Quant | Native ctx / tokenizer | CUDA Layer | Pilot | 2048 稳定 | Compatibility：结构 / First / Sequence / Common |
|---|---:|---|---|---:|---|---|---|
| Qwen2.5 0.5B | 491,400,032 | Q4_K_M | 32768 / gpt2 | 25/25 Full | 通过 | 是 | 通过 / 1.000 / 1.000 / 1.000 |
| Qwen2.5 1.5B | 1,117,320,736 | Q4_K_M | 32768 / gpt2 | 29/29 Full | 通过 | 是 | 通过 / 0.929 / 0.929 / 0.929 |
| Qwen2.5 3B | 2,104,932,768 | Q4_K_M | 32768 / gpt2 | 37/37 Full | 通过 | 是 | 通过 / 1.000 / 1.000 / 1.000 |

本地 Inventory 还包含 0.5B 和 1.5B Q8_0 文件；它们完成 Load/Offload 清点，但未与
选定的 Q4_K_M 结果混合比较。Compatibility Logit Difference 是测量证据，而不是
跨布局严格一致声明；三个模型的最大值分别为 1.045810、2.539420、2.208590。

## 长前缀评测

下表每行聚合确定性 14-request Trace 下每条隔离路径的三个 Repeat。
`Mono/Canon/Cached` 为 mean TTFT（ms），下一列为 Cached p50/p95。
`Same` 是 Canonical/Cached，`Deploy` 是 Monolithic/Cached，`Canon` 是
Canonical/Monolithic。Partial 加速比合并实际 25/50/75% 样本。

| 模型 | Target（实际） | Mono / Canon / Cached ms | Cached p50 / p95 ms | Same / Deploy / Canon | Full / Partial | Miss Delta ms |
|---|---:|---:|---:|---:|---:|---:|
| 0.5B | 512 (511–513) | 104.864 / 150.392 / 88.061 | 74.034 / 208.342 | 1.708x / 1.191x / 1.434x | 27.005x / 2.029x | -0.191 |
| 0.5B | 1024 (1023–1024) | 196.991 / 290.045 / 164.234 | 131.689 / 370.028 | 1.766x / 1.199x / 1.472x | 52.755x / 2.265x | -1.903 |
| 0.5B | 2048 (2048–2049) | 391.486 / 572.699 / 334.966 | 267.112 / 710.215 | 1.710x / 1.169x / 1.463x | 102.677x / 2.249x | 27.169 |
| 1.5B | 512 (511–513) | 264.866 / 342.849 / 197.059 | 163.801 / 445.425 | 1.740x / 1.344x / 1.294x | 55.560x / 2.126x | 3.007 |
| 1.5B | 1024 (1023–1024) | 514.247 / 670.839 / 381.254 | 302.079 / 828.681 | 1.760x / 1.349x / 1.305x | 111.587x / 2.322x | 14.162 |
| 1.5B | 2048 (2048–2049) | 1036.629 / 1348.007 / 786.348 | 621.695 / 1699.776 | 1.714x / 1.318x / 1.300x | 222.200x / 2.291x | 73.910 |
| 3B | 512 (511–513) | 525.694 / 650.907 / 370.519 | 307.899 / 813.558 | 1.757x / 1.419x / 1.238x | 60.115x / 2.160x | 2.733 |
| 3B | 1024 (1023–1024) | 1023.880 / 1271.424 / 715.889 | 567.624 / 1543.917 | 1.776x / 1.430x / 1.242x | 118.076x / 2.353x | 19.528 |
| 3B | 2048 (2048–2049) | 2052.173 / 2545.454 / 1456.608 | 1154.301 / 3137.085 | 1.748x / 1.409x / 1.240x | 229.478x / 2.334x | 98.378 |

Partial Reuse 均为 Block Aligned：512 和 2048 Target 产生约 0.25/0.50/0.75；
1024 Trace 中 0.25 与 0.50 请求在 `(0.25,0.50]` Bucket 聚合为 0.375，另有 0.75。
同计划收益随复用增长：单独的 25% Bucket 为 1.238–1.302x，50% 为
1.854–1.941x，75% 为 2.943–3.822x；Full Hit 为 27.005–229.478x。
Miss 大体中性或有成本，因此高命中 Trace 不能隐藏 Miss Penalty。

| 模型 | Prefix | RAM / SWAP Max MiB | GR3D Mean / Max | 温度 Max | 功耗 Mean / Max mW |
|---|---:|---:|---:|---:|---:|
| 0.5B | 512 | 3890 / 2280 | 60.8 / 99% | 55.9 C | 12368 / 15378 |
| 0.5B | 1024 | 3959 / 3115 | 68.8 / 99% | 55.6 C | 13433 / 16411 |
| 0.5B | 2048 | 3665 / 2802 | 78.9 / 99% | 57.2 C | 14554 / 17714 |
| 1.5B | 512 | 4747 / 2652 | 74.3 / 99% | 60.8 C | 14307 / 17010 |
| 1.5B | 1024 | 4752 / 2651 | 82.9 / 99% | 60.8 C | 15136 / 17127 |
| 1.5B | 2048 | 4752 / 2651 | 87.3 / 99% | 62.2 C | 15943 / 18192 |
| 3B | 512 | 5085 / 2663 | 80.5 / 99% | 63.1 C | 15542 / 17997 |
| 3B | 1024 | 5101 / 2663 | 88.0 / 99% | 63.1 C | 16064 / 18036 |
| 3B | 2048 | 5104 / 2661 | 91.5 / 99% | 65.0 C | 16548 / 18279 |

正式运行没有 OOM 或 CPU Fallback。审计保留六个早期失败尝试：三个 Reuse Trace
校准失败、两个 `n_batch` 拒绝、一个有效 Cache Capacity 不足。修正后的有效配置为
512/1024 使用 ctx 4096，2048 使用 ctx 7168，Batch 至少等于实际最大 Prefix。
所有核心 TTFT CV 均低于 5%，无需 Repeat 4/5。在已测试 Qwen2.5 Q4_K_M、Jetson 和
配置边界内，B=64 在 2048 Token 以内可行；这仍不是 Stress 结论。

## 稳定性与生命周期评测

Stage 5C 固定 B=64、Greedy、threads=4、Full CUDA Offload 和确定性 Trace。
Hotset 与 Churn 使用 Qwen2.5 1.5B Q4_K_M、2048 Token Target；Boundary 使用
Qwen2.5 3B Q4_K_M、1024 Token Target。每个场景先 Warmup，再执行两个独立正式
Repeat。6/6 正式运行有效，共 1200 个请求，没有 OOM、CPU Fallback、结构失败或
温度门禁失败。

| 场景 | 模型 | 请求 × Repeat | Cache entries / tokens | Full / Partial / Miss（每次） | Reject / Evict（每次） |
|---|---|---:|---:|---:|---:|
| Hotset | 1.5B Q4_K_M / 2048 | 200 × 2 | 6 / 12544 | 120 / 50 / 30 | 2 / 72 |
| Churn | 1.5B Q4_K_M / 2048 | 300 × 2 | 1 / 2304 | 60 / 60 / 180 | 90 / 149 |
| Boundary | 3B Q4_K_M / 1024 | 100 × 2 | 2 / 2304 | 40 / 20 / 40 | 10 / 48 |

Churn 的 90 次 Reject 包含受保护 Source 的安全回退和短前缀拒绝；这些均为预期
决策，不是运行失败。全部场景 Rollback 为 0。两个 Repeat 对 Lookup Result、Matched
Tokens、Eviction Identity、Admission、Promotion、Sequence ID 和 Structural Pass 等
11 个字段逐请求比较，33/33 组精确一致，Mismatch Count 为 0。

| 场景 | Repeat | TTFT p50 / p95 / p99 ms | Full p50 / p95 | Partial p50 / p95 | Miss p50 / p95 | 运行时间 s |
|---|---:|---:|---:|---:|---:|---:|
| Hotset | 1 | 7.145 / 2141.783 / 2148.409 | 6.939 / 7.226 | 1105.355 / 1594.583 | 2118.780 / 2151.601 | 145.301 |
| Hotset | 2 | 7.064 / 2141.584 / 2148.106 | 6.904 / 7.125 | 1105.690 / 1594.272 | 2118.965 / 2151.676 | 145.273 |
| Churn | 1 | 1568.420 / 1703.583 / 1704.750 | 6.954 / 7.051 | 1694.350 / 1704.751 | 1568.420 / 1579.514 | 374.925 |
| Churn | 2 | 1568.785 / 1704.561 / 1705.571 | 6.908 / 7.062 | 1695.865 / 1705.574 | 1568.785 / 1580.620 | 375.050 |
| Boundary | 1 | 238.460 / 1499.504 / 1500.282 | 9.411 / 9.518 | 571.536 / 757.838 | 1494.760 / 1499.692 | 78.580 |
| Boundary | 2 | 238.650 / 1499.521 / 1500.737 | 9.424 / 9.667 | 571.800 / 758.169 | 1494.630 / 1500.073 | 78.497 |

按每次完整混合分布计算的 TTFT CV：Hotset 为 1.368/1.368，Churn 为
0.644/0.644，Boundary 为 1.114/1.114。这里的高 CV 主要反映 Full/Partial/Miss 三类
路径本身的多峰分布；同一 Trace 的命中分布和决策序列在两个 Repeat 间精确一致。

序列生命周期审计覆盖 Hotset 400、Churn 600、Boundary 200 个请求：Seq ID 范围和
唯一性全部通过，Worker 全部清理；观察到的最大 Active Sequence 分别为 6、1、2。
Entry/Token Budget 全部通过，最大 Occupancy 分别为 6/12292、1/2049、2/2048。
主 1.5B Compatibility 在压力测试前后各 14 个请求，结构、First-token、Exact
Sequence 和 Common-prefix 均为 1.000，且固定布局签名前后完全一致；3B Boundary
前置 Compatibility 同样全部为 1.000。

| 场景 | Repeat | RAM / RSS Max MiB | RSS 稳定首 / 末 / 差值 MiB | Cache Token 稳定首 / 末 | GR3D Mean / Max | 温度 Max C | 功耗 Mean / Max mW |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hotset | 1 | 5098 / 381.9 | 381.359 / 381.794 / +0.435 | 12291.244 / 12291.289 | 96.3 / 99 | 65.2 | 17818 / 18630 |
| Hotset | 2 | 5105 / 383.2 | 382.645 / 383.160 / +0.516 | 12291.244 / 12291.289 | 95.6 / 99 | 66.7 | 17897 / 18786 |
| Churn | 1 | 4819 / 375.8 | 375.526 / 375.809 / +0.282 | 2048.806 / 2048.791 | 95.4 / 99 | 66.2 | 16907 / 17479 |
| Churn | 2 | 4838 / 374.5 | 374.198 / 374.492 / +0.295 | 2048.806 / 2048.791 | 95.8 / 99 | 66.7 | 16946 / 17646 |
| Boundary | 1 | 5079 / 419.8 | 419.557 / 419.569 / +0.011 | 2047.091 / 2047.091 | 94.7 / 99 | 64.8 | 17297 / 18396 |
| Boundary | 2 | 5088 / 419.0 | 418.891 / 399.527 / -19.363 | 2047.091 / 2047.091 | 94.0 / 99 | 65.5 | 17329 / 18318 |

泄漏判定排除前 10% RSS/系统 RAM 样本，并联合稳定区间首末差值、后半段斜率和
Cache Occupancy。Hotset 两个 Repeat 均因极小的正后半段斜率被保守标记为
`memory_drift_observed=true`，但 RSS 仅增加 0.435 MiB 和 0.516 MiB（远低于
256 MiB 和 5% 双阈值）；所有六次运行均为
`suspected_memory_leak=false`。这支持“在当前时长和边界内未发现泄漏”，不支持
“无限运行无泄漏”。3B Boundary 只作为容量与资源边界，不参与主泄漏外推。

正式 CUDA 运行完成后，自动汇总曾因 Compatibility CSV 字段映射错误返回非零；该
问题只位于汇总脚本，未影响任何 CUDA 运行或 Raw Evidence。随后短前缀补跑的首次
Warmup 又因 CUDA 日志交错导致最终摘要文本未被严格匹配，原始文件被保留；请求级
结构字段全部通过后，修正 Harness 门禁并以 `resume_retry1` Warmup 通过。两次正式
Hotset 没有覆盖旧结果，均使用新 SHA 的独立文件。Failure Report 保留该一条非正式
Warmup 尝试，最终统计只选择 6 个有效正式 Case。

## 最终推荐

### 结论与默认候选

核心算法在已测 Jetson CUDA 配置中有效：所有正式矩阵通过结构、预算、Sequence ID、
Worker Cleanup 与 CUDA 门禁；Stage 5C 未发现 suspected memory leak。模型越大、前缀越
长时，Cache 管理开销相对比例更低，Full Hit 的绝对节省更明显。

B=64 是 Jetson Orin Nano、Qwen2.5 Q4_K_M、当前 llama.cpp、Greedy 与既定
Full/Partial/Miss Trace 下的默认候选，而不是跨设备通用最优。0.5B Full Trace 的
Deployment/Same-plan 为约 1.315x/1.713x；长前缀矩阵中的 Deployment 为 0.5B
1.17–1.20x、1.5B 1.32–1.35x、3B 1.41–1.43x。

必须同时保留以下边界：Miss、Entry Build 与 Eviction 会拉高 p95/p99；Hotset p50 很低
但 p95 受 Miss 主导；Churn 用于验证稳定性而不是平均延迟优势；跨 Resident Layout 的
Functional/Numerical Compatibility 不是恒等式。完整可审计汇总位于 `reports/`。
