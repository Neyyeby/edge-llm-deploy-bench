# Stage 5.7 Phase 4C：Resident Block Prefix Cache Jetson CUDA 性能 Sweep

## 1. 阶段目标与边界

本阶段在 Jetson Orin 原生 CUDA 环境中，对 Resident Block Prefix Cache 进行隔离式性能测量。Legacy、Compatibility Contract、Block Hash/Lookup、seq_copy range、LRU、Admission、Eviction、Promotion/Rollback、Token Budget、Greedy Sampler、Prompt、diagnostics 和 `third_party/llama.cpp` 均冻结；本阶段不运行 Legacy，也不运行 diagnostics Probe。

Compatibility 模式会依次执行 Clean Canonical、Resident Direct 和 Cached 三条路径，前序路径会改变 CUDA/Context 热状态，因此其 timing 不能直接作为部署性能结论。Phase 4C 为每个进程选择唯一性能路径，避免三条路径互相预热或污染。

## 2. 三种隔离式 Path

```mermaid
flowchart LR
  Request --> M[Monolithic\nno cache]
  Request --> C[Canonical\nblock plan, no cache]
  Request --> K[Cached\nresident block cache]
  M --> CSV[Independent performance CSV]
  C --> CSV
  K --> CSV
```

- **Monolithic**：复用现有 Monolithic Reference，作为部署层面的 no-cache baseline，不创建 Cache Entry。
- **Canonical**：复用现有 Canonical Reference，按完整 Block 与 remainder 分段，作为同一 Prefill Plan 的 no-cache baseline。
- **Cached**：复用现有 Resident Block Cache path，保留 Full/Partial/Miss、range `seq_copy`、suffix Prefill、Promotion、Rollback、LRU、Admission 和 Eviction。

```mermaid
flowchart TD
  Gate[CUDA/backend gate] --> Warm[One warmup per B/path]
  Warm --> Pilot[B16 full-trace pilot]
  Pilot --> Matrix[B=16/32/64/128 x 3 paths x 3 repeats]
  Matrix --> Validate[Per-case CSV/log/tegrastats validation]
  Validate --> Summary[Aggregate CSV + Markdown + Pareto]
```

## 3. 环境、CUDA Gate 与设备状态

正式进程在 Jetson 原生环境运行，并记录 `uname -a`、`/etc/nv_tegra_release`、nvpmodel、jetson_clocks 和 thermal zones。每个 Case 必须证明 `cuda_initialized=true`、Orin compute capability 8.7、`backend_actual=CUDA`、25/25 layers offloaded、CUDA model/KV/compute buffers、无 CPU fallback，且 tegrastats 的 GR3D 非零。功耗使用 `tegrastats` 的 `VDD_IN`（如存在）估算：`mean_power_watts × runtime_seconds`；该值是 sampled energy estimate，不是功率计读数。未锁频时标记 `clocks_unlocked=true`，不作跨设备绝对性能结论。

## 4. Workload、顺序与重复

使用冻结的 Semantic Full Trace（28 requests：11 Full、7 Partial、10 Miss、15 Eviction），B=16/32/64/128 均使用完整 Trace。每组先 warmup；每个正式 Repeat 使用新进程、空 Cache，并独立启停 tegrastats。Block Size 和 Path 顺序按 Repeat 轮换并写入 Run Manifest；默认 3 repeats，核心 TTFT、GR3D mean 与 total runtime 的 CV 超过 5% 时只对受影响组合扩展到 Repeat 4/5。高温暂停规则为超过 75°C 时每 15 秒检查，降至 65°C 以下后继续。

## 5. Pilot 门禁

B=16 Full Trace 的 monolithic、canonical、cached 各运行一次。Pilot 必须有 28 行、结构性检查通过、CUDA Gate 通过；前两条路径不得产生 Cache Hit，cached 的命中序列须与 Phase 4B 一致；日志须显示 `extra_reference_runs=0`，并且 tegrastats 无残留。Pilot 失败则停止完整矩阵。

## 6. Per-request Timing Breakdown

```mermaid
flowchart LR
  L[lookup] --> S[seq_copy]
  S --> P[suffix prefill]
  P --> B[prefix build]
  B --> Q[query eval]
  Q --> D[greedy decode]
  D --> T[TTFT / total request]
```

Performance CSV 保留 path 不适用字段为空/N/A，并记录 lookup result、matched blocks/tokens、reuse ratio、cache before/after、admission/eviction、TTFT、prefix/query/decode timing、backend、GPU layers、GR3D、RAM、温度、功耗和 structural match。

## 7. 指标定义

```text
canonicalization_overhead_ratio = canonical_ttft_ms / monolithic_ttft_ms
canonicalization_overhead_ms    = canonical_ttft_ms - monolithic_ttft_ms
same_plan_speedup               = canonical_ttft_ms / cached_ttft_ms
same_plan_saved_ms              = canonical_ttft_ms - cached_ttft_ms
deployment_speedup              = monolithic_ttft_ms / cached_ttft_ms
deployment_saved_ms             = monolithic_ttft_ms - cached_ttft_ms
```

三种比较必须同时展示：canonical vs cached 说明 Cache 算法收益，monolithic vs cached 说明部署收益，monolithic vs canonical 说明分段成本。Miss penalty 单独报告 cached miss 与 canonical 的差值和比值。

## 8. Hit 分层、资源与统计

汇总按 Full Hit、Partial Hit、Miss、Admission Reject/Fallback、Eviction Request 和 Overall Mixed Trace 分层；Partial 再按 `(0,0.25]`、`(0.25,0.50]`、`(0.50,0.75]`、`(0.75,1.00]` 分桶，空桶输出 N/A。Run-level 统计包含 repeat_count、mean、median、stddev、CV、min、max、p50、p95，并分别报告 TTFT、cached-hit TTFT、GR3D mean、runtime、RAM、温度和 sampled energy。

## 9. Block Size Trade-off 与 Pareto

```mermaid
quadrantChart
  title Block Size trade-off
  x-axis Canonicalization overhead --> Low --> High
  y-axis Reuse / cache gain --> Low --> High
  quadrant-1 High reuse / high cost
  quadrant-2 Preferred frontier
  quadrant-3 Low reuse / low cost
  quadrant-4 High cost / low reuse
```

候选须同时满足 structural pass=1.0、same-layout repeatability、CUDA/25 layers、CV 可接受、无严重 RAM/温度异常、Miss penalty 可接受，并公开 Phase 4B Functional Compatibility Rate。只有一个候选在 p50/p95、Partial speedup、Miss penalty、Canonical overhead、RAM 和 Compatibility Rate 均明显占优时才给单一推荐；否则只给 Pareto frontier 及角色候选。

## 10. 正式结果

36 个正式进程（4 个 Block Size × 3 Path × 3 Repeat）全部完成。每个进程有 28 个请求，因此原始数据是 1008 行；跨 Repeat 按 `block_size × performance_path × request_id` 聚合后是 336 组。此前同为 336 行的 paired 文件实际按 `block_size × repeat_id × request_id` 横向连接三条 Path，两个 336 仅是维度乘积巧合，不能称作全部原始请求。CUDA/结构性审计错误为 0，核心 TTFT CV 均低于 5%，未追加 Repeat 4/5。所有有效 case 均为 Orin CUDA、compute capability 8.7、25/25 layers offloaded、无 CPU fallback、GR3D 非零且 `structural_all_pass=true`。

| B | Cached p50/p95 TTFT (ms) | Same-plan speedup | Deployment speedup | Canonical overhead | Miss penalty (ms) | Cached RAM max MiB | GR3D mean | Cached TTFT CV |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 16 | 55.626 / 166.743 | 1.820x | 0.734x | 72.778 ms / 2.479x | 0.513 | 6025 | 66.0% | 0.071% |
| 32 | 35.573 / 125.972 | 1.696x | 0.960x | 37.695 ms / 1.767x | 0.478 | 6058 | 65.4% | 0.034% |
| 64 | 26.425 / 85.861 | 1.713x | 1.315x | 14.880 ms / 1.303x | 0.349 | 6078 | 60.8% | 0.355% |
| 128 | 26.760 / 92.361 | 1.336x | 1.200x | 5.576 ms / 1.114x | 0.625 | 6113 | 62.7% | 0.114% |

Same-plan speedup and deployment speedup differ materially: B=16 has the highest same-plan ratio but deployment speedup below 1x because Canonicalization overhead is large. B=64 is the provisional low-p95/deployment candidate in this trace; all four sizes remain on the reported Pareto frontier, so this is not a final universal recommendation. Full/Partial/Miss strata, reuse buckets, prefix-length monolithic baseline, canonicalization table, resource summary, CV data and manifest audit are in `outputs/stage_5_7_block_gpu_performance/summary/`. The failed pre-fix B64 short-prefix warmup is retained in the manifest with its reason; the successful rerun is the valid case.

Phase 4B remains the compatibility reference: structural pass was 1.0; CUDA Clean/Cached sequence rates were 0.821429 (B=16 Full), 0.857143 (B=32 Full), 0.750000 (B=64 Mini), and 0.875000 (B=128 Mini). The preserved B16 Sensitive Compatibility Smoke reports `compatibility_run_pass=true` with the known mismatch (`mismatch_request_ids=2;3`); this is disclosed rather than converted into a performance failure.

### 10.1 数据完整性与有效性审计

| 口径 | 数量 | 定义 |
|---|---:|---|
| Raw runs | 36 | 4 Block Size × 3 Path × 3 Repeat；不含 warmup |
| Raw request rows | 1008 | 36 × 28；每个正式 CSV 的 request_id 完整且唯一 |
| Repeat-aggregated request groups | 336 | 4 × 3 Path × 28 request_id，跨 3 Repeat 聚合 |
| Run-level rows | 36 | 每个正式进程一行 |
| Block/path combinations | 12 | 4 × 3 Path |
| Valid / invalid CUDA runs | 36 / 0 | 无无效正式 Case |
| Warmup / additional CV / thermal reruns | 13 / 0 / 0 | 13 是成功 warmup，不含失败 attempt |

逐 CSV 审计确认 header、28 个连续且不重复的 request_id、正常 Summary 结束、有限数值、CUDA Gate 和结构性 Gate。Manifest 中 36 个正式键唯一且完整；中断或失败的 warmup attempt 未进入正式统计。`raw_request_records.csv` 保留全部 1008 行，`run_level_summary.csv` 保留 36 行，`repeat_aggregated_requests.csv` 保留 336 个真正的跨 Repeat 请求组；原来的横向 paired 语义另存为 `paired_request_comparison_by_repeat.csv`，避免口径混用。

### 10.2 Repeat、CV 与资源波动

| B | Path | Mean TTFT CV | p50 CV | p95 CV | Runtime CV | GR3D CV | 结论 |
|---:|---|---:|---:|---:|---:|---:|---|
| 16 | monolithic | 0.426% | 0.257% | 0.011% | 3.043% | 1.620% | stable |
| 16 | canonical | 0.135% | 0.315% | 0.439% | 0.415% | 1.899% | stable |
| 16 | cached | 0.071% | 0.224% | 0.183% | 0.449% | 2.572% | stable |
| 32 | monolithic | 0.268% | 1.878% | 0.236% | 2.980% | 2.656% | stable |
| 32 | canonical | 0.123% | 0.311% | 0.025% | 0.212% | 0.746% | stable |
| 32 | cached | 0.034% | 0.377% | 0.211% | 0.734% | 5.861% | resource-only unstable candidate |
| 64 | monolithic | 0.272% | 0.166% | 0.291% | 3.873% | 5.301% | resource-only unstable candidate |
| 64 | canonical | 0.060% | 0.042% | 0.144% | 0.561% | 3.133% | stable |
| 64 | cached | 0.355% | 0.445% | 0.825% | 0.670% | 3.277% | stable |
| 128 | monolithic | 0.192% | 0.209% | 0.182% | 3.717% | 16.824% | resource-only unstable candidate |
| 128 | canonical | 0.089% | 0.085% | 0.271% | 1.941% | 8.668% | resource-only unstable candidate |
| 128 | cached | 0.114% | 0.100% | 0.127% | 0.815% | 4.637% | stable |

12 个组合的核心 TTFT CV 全部低于 5%，所以按规则不追加 Repeat 4/5。四个组合只有 GR3D CV 超过 5%，如实标记为 resource-only unstable candidate，但这不是删除正常样本或追加 TTFT Repeat 的依据。

### 10.3 Thermal 与 tegrastats 生命周期

现有 tegrastats 日志的 post-hoc 审计覆盖每个正式 Case 的 CPU/GPU/全部温度传感器、GR3D、RAM、EMC（设备未提供时为 N/A）、VDD_IN 功耗与 sampled energy。正式运行最高温度为 55.656°C，超过 75°C 的 Case 为 0，thermal rerun 为 0，因此没有因旧脚本只做 Case 前检查而使正式数据失效。

加固后的 harness 为每个 attempt 记录 `tegrastats_pid`、start/stop timestamp、exit status、cleanup status 和 log path；启动后用该 PID 确认进程存活，异常由 trap 清理，结束时仅向该 PID 发送 TERM 并 `wait`，再确认同一 PID 不残留。脚本不使用 `killall` 或模糊的全局匹配。Case 后解析本次日志的最大温度；超过阈值即写入 `thermal_valid=false`，从 Summary 排除，降至恢复温度后只重跑该 Case，并累加 `thermal_retry_count`。旧 manifest schema 会安全拒绝续跑，避免把历史 PID 或旧字段误作当前 attempt。

### 10.4 B=64 短 Prefix Bug、时序与回归

触发条件是 Block Mode 中 `prefix_len < block_size`，即 `full_block_count=0`。这类 Prefix 没有任何可建立索引的完整 Block：lookup 正确返回 Miss，但旧路径仍预留并提交了一个不可索引 Entry；相同短 Prefix 再次到来时，管理器发现“已有 Prefix”并报 `reserve_entry called for an existing prefix`。这是 lookup/index contract 与写入路径不一致的实现 Bug，不是为了改变 B=64 性能而调整 Admission 策略。

修复在预留前显式检查是否至少有一个完整 Block。没有完整 Block 时保持 Miss，标记 Admission rejected/fallback，执行 uncached canonical prefill，清理 worker，且不增加 cache entries、cached tokens、peak tokens，不消耗或泄漏 cache sequence ID。重复请求仍是 uncached Miss；Full/Partial/Miss 的定义、Block Hash、Longest Match、seq_copy、LRU、Admission/Token Budget 算法及 Promotion/Rollback 均未改变。该规则对任何 `prefix_len < B` 都成立：当前 Trace 主要暴露 B=64，B=128 的短 Prefix也受同一防护；B=16/B=32 仅在 Prefix 同样短于各自 B 时才会进入该分支。

无模型组件测试覆盖 51-token/B64 重复请求：两次均为 Miss，不发生 Admission/insert，不改变 entry/token/peak 计数，worker/cache sequence ID 不泄漏；同时覆盖 63/64 的边界。测试总数由原 205 项增加到 226 项。

时间证据明确显示失败 warmup 位于 17:39，修复后 B64 Cached warmup 于 17:47 完成，而全部 B64 正式数据从 17:53 才开始。因此三条 Path × 三个 Repeat 的正式 B64 数据均在运行时修复之后生成，不需要重跑 B64 正式矩阵。三个正式 Cached CSV 中每次均有 11 个 `prefix_len < 64` 请求，全部为 Miss，entry/token occupancy 不增长；旧 CSV 的 Admission 文本字段仍沿用当时的 `admitted` 标签，这是 telemetry 标注缺陷，不代表发生插入，当前代码已改为显式 rejected/fallback。

Phase 4D 使用加固后的 harness 完成了一个短 warmup 和 B64 Cached CUDA Smoke ×2。三个 attempt 均为 Orin CUDA、cleanup success、`thermal_valid=true`，最高温度分别为 53.156°C、53.687°C、54.031°C。两次 Cached Smoke 均有 28 行且 structural pass；所有短 Prefix 均为 `Miss + rejected`、entry/token occupancy 不变，两次 Cache 决策逐请求一致，审计输出 `b64_smoke_repeatability=true`。当前 telemetry、PID 生命周期和 B64 修复均得到真实 CUDA 回归证据。

### 10.5 Full、Partial、Miss 与 Canonicalization

| B | Full n / same-plan / deployment | Partial n / same-plan / deployment | Miss n / penalty | Avg segments / canonical overhead |
|---:|---:|---:|---:|---:|
| 16 | 33 / 19.441x / 7.703x | 21 / 1.363x / 0.498x | 30 / +0.513 ms | 10.25 / +72.778 ms (2.479x) |
| 32 | 33 / 13.776x / 7.747x | 21 / 1.237x / 0.637x | 30 / +0.478 ms | 5.29 / +37.695 ms (1.767x) |
| 64 | 21 / 14.810x / 10.487x | 27 / 1.291x / 0.918x | 36 / +0.349 ms | 2.75 / +14.880 ms (1.303x) |
| 128 | 18 / 12.034x / 10.336x | 0 / N/A / N/A | 66 / +0.625 ms | 1.68 / +5.576 ms (1.114x) |

计数包含三个 Repeat。Full Hit 的 cached mean TTFT 约 5.93–6.02 ms；Partial 的收益随可复用比例变化，B=16/32/64 的 mean cached TTFT 分别为 130.132/101.547/66.448 ms，B=128 当前 Trace 没有 Partial 样本。Miss 的 same-plan speedup 均略低于 1，负收益和 lookup/build/admission 成本均保留。具体 matched tokens、reuse bucket、lookup、seq_copy、suffix prefill、query eval 和 prefix build 数据见 `hit_type_comparison.csv`；Canonical segment 数随 B 增大而下降，是 B=16 deployment speedup 低于 1 的主要原因。

### 10.6 Pareto 与阶段结论

四个 Block Size 在延迟、复用、canonical overhead、RAM 与 Phase 4B compatibility 间各有取舍，因此全部保留在 Pareto frontier。B=64 在当前 Jetson Orin Nano 28-request performance trace 上有最低 cached p95（85.861 ms）、最高 overall deployment speedup（1.315x）、低 Miss penalty（0.349 ms）且核心 TTFT CV 稳定；但 Phase 4B 对 B64 只有 8-request Mini Functional Validation，sequence compatibility rate 为 0.750000，不是 28-request Full Compatibility Evaluation。

因此唯一允许的结论是：**B=64 is the provisional low-latency candidate under the current Jetson Orin Nano performance trace, pending full B64 compatibility evaluation.** 它不是最终最佳、通用最佳或跨设备最佳 Block Size。最终 B16 Sensitive CUDA Smoke 同样通过：6 个请求、`structural_all_pass=true`、`compatibility_run_pass=true`，并如实保留 `mismatch_request_ids=2;3`。Stage 5.7 的实现、数据审计、harness/summary 加固、定向 CUDA 回归和文档均已满足本阶段收口门禁。

## 11. 已知限制与下一阶段建议

本阶段 timing 受 Jetson 时钟、温度、CUDA Graph 和 `tegrastats` 采样影响；没有硬件功率计时不能声称精确能耗。Resident Cache 已知存在 Functional/Numerical Compatibility 差异，Structural pass 不等于数值等价；Compatibility 结果只从 Phase 4B 引用，不在本阶段重跑三路对比。Stage 5.7 收口后，下一阶段应优先完成 B64 Full Compatibility Evaluation；若产品要求更严格的跨布局数值一致性，再独立评估可外置 Prefix State 的 Context 路径，并继续公开 CPU/CUDA 差异。

## 12. Benchmark Data Flow

```mermaid
flowchart LR
  Trace[28-request trace] --> Runner[one-path process]
  Runner --> PerfCSV[Performance CSV]
  Runner --> Log[backend/runtime log]
  Runner --> TG[tegrastats]
  PerfCSV --> Agg[request/run/block/hit/resource aggregates]
  Log --> Agg
  TG --> Agg
  Phase4B[Phase 4B summary] --> Agg
  Agg --> Report[Markdown + Pareto + provisional candidates]
```
