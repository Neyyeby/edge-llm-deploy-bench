# Stage 5.7-B0 Block Sharing Diagnosis

## 1. 背景与结论

Phase 2 在 B=16 的生产 Request 2、3 上停止，因为 Canonical Uncached 与 Canonical Cached 的 first-token logits 不再 bitwise 相等。B0 Probe 复现了 Request 2 的精确差值 `max=0.409282342`、`mean=0.0732321355`。

结论：没有发现 Position、Segment、Token Slice、Query 起点、seq_id 或 Snapshot 时机等普通实现错误。差异来自 llama.cpp unified KV 中 **完整 Source 的 suffix 仍驻留时，另一 sequence 的执行/共享布局不再 bitwise invariant**。删除 Source 全标签或只删除 `[80,135)` suffix 都会恢复 bitwise 一致。Promotion 到 Worker 完整继承差异，但不是根因。

## 2. 为什么旧 Probe 不足

旧 `llama_cpp_seq_share_probe` 使用 81-token split 和不同 prefill shape，未覆盖 B=16 的五个完全相同 `[0,16)...[64,80)` segment，也没有分别隔离“仅 Resident Source”“只构建 80”“完整 Source 后 share”“删除 Source suffix”和“Target→Worker Promotion”。B0 为每条路径创建全新 context，固定 LCP=81、共享 80、B=16。

## 3. 路径定义与调用顺序

```mermaid
flowchart TD
  R0[R0 non-unified direct target]
  R1[R1 unified empty direct target]
  R2[R2 full source resident + direct target]
  R3[R3 source 80 only + copy + target suffix]
  R4[R4 full source + copy + target suffix]
  R5[R5 R4 then remove whole source]
  R6[R6 R4 then remove source suffix]
  R7[R7 copy at 80, append source suffix, append target suffix]
  R8[R8 R4 target promoted to worker]
  R0 --> R1 --> R2
  R1 --> R3 --> R4
  R4 --> R5
  R4 --> R6
  R3 --> R7
  R4 --> R8
```

- R0：non-unified、n_seq=1，Target 完整 canonical；
- R1：unified、n_seq=3、空 context，Target 完整 canonical；
- R2：完整 Source resident，不 copy，Target 直接完整 canonical；
- R3：Source 只构建 `[0,80)`，copy 后 Target 从 80 继续；
- R4：Source 完整 `[0,135)`，copy `[0,80)` 后 Target 继续；
- R5：R4 copy 后删除 Source 全标签，再构建 Target suffix；
- R6：R4 copy 后只删除 Source `[80,135)`，再构建 Target suffix；
- R7：Source 到 80 时先 copy，再追加 Source suffix，然后追加 Target suffix；
- R8：R4 完整 Target 再 copy 到 Worker，由 Worker query/decode。

## 4. Cell 标签关系

```mermaid
flowchart LR
  subgraph R3
    A0[0..80 Source+Target]
    A1[80..241 Target]
  end
  subgraph R4
    B0[0..80 Source+Target]
    B1[80..135 Source]
    B2[80..241 Target]
  end
  subgraph R6
    C0[0..80 Source+Target]
    C1[80..241 Target]
  end
  A0 -->|bitwise reference| A1
  B1 -->|resident suffix triggers layout difference| B2
  B1 -->|seq_remove 80..end| C1
```

## 5. 输入与不变量

- Source tokens=135；Target tokens=241；Query tokens=16；
- 实际 LCP=81，shared_tokens=80，`80 % 16 == 0`；
- 所有 Prefix 使用独立 16-token decode，remainder 独立 decode；
- Query start position 均为 241；
- R0/R1 Target pos=`0..240`；R2 Source=`0..134`、Target=`0..240`；
- R3 Source=`0..79`、Target=`0..240`；
- R4 Source=`0..134`、Target=`0..240`；
- R5 删除 Source 返回 true；R6 局部删除返回 true；
- R8 Worker pos=`0..240`；
- 每条路径使用全新 context，模型只加载一次。

## 6. 后端与重复性

`--ngl 99` 连续运行三次，分类和所有数值逐位相同。但设备环境报告 CUDA 初始化失败并回退 CPU，因此这是“三次默认 GPU 配置请求”的稳定结果，不是实际 GPU kernel 结果。`--ngl 0` CPU-only 对照与三次默认配置完全相同。

## 7. Logits 对比矩阵

下表四次运行数值一致：

| 比较 | Generated/First | Max abs | Mean abs | Top1/Top2 变化 |
|---|---:|---:|---:|---|
| R0 vs R1 | true/true | 0 | 0 | 无，16/18493 |
| R1 vs R2 | true/true | 0.474395752 | 0.0714275836 | 无，16/18493；margin 变小 |
| R1 vs R3 | true/true | 0 | 0 | 无，16/18493 |
| R2 vs R4 | false/false | 0.409282342 | 0.0732321355 | 16/18493 → 18493/16 |
| R3 vs R4 | false/false | 0.514691830 | 0.0735882014 | 16/18493 → 18493/16 |
| R1 vs R5 | true/true | 0 | 0 | 恢复 16/18493 |
| R1 vs R6 | true/true | 0 | 0 | 恢复 16/18493 |
| R3 vs R7 | false/false | 0.514691830 | 0.0735882014 | 16/18493 → 18493/16 |
| R4 vs R7 | true/true | 0 | 0 | 无，18493/16 |
| R4 vs R8 | true/true | 0 | 0 | 无，18493/16 |

R2 vs R4 精确对应生产 Canonical Reference（已有完整 Source resident）与 Cached Partial Build，数值与 Phase 2 Request 2 一致。

## 8. Generated Token 矩阵

| 路径 | Top1 / Top2 | 8 个 Generated Token IDs |
|---|---|---|
| R0 | 16 / 18493 | `16;13;220;57553;18158;101044;44091;198` |
| R1 | 16 / 18493 | 同 R0 |
| R2 | 16 / 18493 | 同 R0 |
| R3 | 16 / 18493 | 同 R0 |
| R4 | 18493 / 16 | `18493;102111;81705;15946;3837;50511;103944;102011` |
| R5 | 16 / 18493 | 同 R0 |
| R6 | 16 / 18493 | 同 R0 |
| R7 | 18493 / 16 | 同 R4 |
| R8 | 18493 / 16 | 同 R4 |

## 9. 生产代码只读审查

- `execute_canonical_prefill()` 对 Reference 与 Cached 使用同一 `CanonicalPrefillPlan`；
- Partial suffix 传入完整 Target token vector，从 `matched_tokens=80` 开始，没有错误 slice；
- Reference/Cached 的 Prefix 和 Query 对象相同；
- Query start position 都是完整 prefix length 241；
- 两者都在 query eval 后立即 `snapshot_logits()`，sample 前没有额外 decode；
- 两者使用同一个 unified cached context 和 worker query sequence；
- Reference 运行时完整 Source entry resident，对应 R2；
- Cached 在完整 Source resident 时 range-copy 并追加 suffix，对应 R4；
- Request 3 Full Hit 直接使用 Request 2 promoted entry，对应 R8，因此只继承 Request 2 状态。

未发现普通编程错误；差异由 Probe 在不依赖 Manager/Runner 的情况下独立复现。

## 10. 变量隔离决策树

```mermaid
flowchart TD
  A{R0 = R1?} -->|yes| B[Unified empty context 本身无影响]
  B --> C{R1 = R3?}
  C -->|yes| D[80-only same-shape seq_copy 正确]
  D --> E{R1 = R2?}
  E -->|no| F[Resident full source 已改变 direct target logits]
  F --> G{R5/R6 = R1?}
  G -->|both yes| H[Source suffix residency / multi-sequence layout 是触发条件]
  H --> I{R4 = R8?}
  I -->|yes| J[Promotion 仅继承差异]
```

## 11. 自动 Diagnosis 标签

四次均输出：

- `resident_source_sequence_changes_direct_target_output`
- `source_suffix_or_source_residency_changes_shared_prefix_output`
- `source_sequence_co_residency_is_the_trigger`
- `source_suffix_residency_is_the_trigger`
- `promotion_worker_share_is_not_root_cause`

没有输出 `block16_same_shape_seq_copy_changes_output`：R3 证明纯 80-token same-shape sharing 是 bitwise 正确的。

## 12. Copy Timing

R7 在 80 时先 copy，但随后 Source suffix 仍先于 Target suffix 建立，最终 R7=R4、R7≠R3。因此仅提前 copy 不足以恢复；决定因素是 Target suffix/query 执行时 Source suffix 是否仍 resident，而非 copy API 调用发生在 Source suffix 之前或之后。

## 13. 对 Stage 5.7 的影响

当前“保留完整 Source Entry，同时 range-copy 其逻辑 Block 并 append Target”的 sequence-backed 数据面无法满足 bitwise strict contract。Hash、Block Plan 和 Promotion 本身仍成立，但数据面需要调整 ownership/lifetime，才能进入 B=16/32/64 回归和 Sweep。

## 14. 后续候选决策

1. 修复普通实现错误：本轮没有证据支持此路径。
2. 调整 Cache 数据面设计：优先研究在 Target suffix build 前移除/隔离 Source suffix，同时保持可用 Cache 语义；需要新的 ownership 与恢复方案，不能直接删除活跃 entry。
3. 接受非 bitwise invariant 并重定义 Correctness：这会放宽当前硬合同，本轮明确禁止，不建议在没有产品决策时采用。

推荐下一步选择第 2 条，先设计不依赖共享 Source suffix residency 的 sequence ownership 方案；不要继续 Block Size Sweep。
