# Stage 5.7 第二阶段 Block Path Integration 过程记录

## 1. 状态

本阶段目标是把第一阶段的 `BlockHashChain` 与 `CanonicalPrefillPlan` 接入真实 llama.cpp sequence-backed KV 路径，并以 Canonical Uncached 为严格参考。

当前状态：**停止于 B=16 strict same-plan 动态门槛失败，未创建代码提交。** 工作区按失败处理要求完整保留。

## 2. 修改文件

已修改：

- `cpp/CMakeLists.txt`
- `cpp/prefix_cache_manager_bench/common/config.h/.cpp`
- `cpp/prefix_cache_manager_bench/common/types.h`
- `cpp/prefix_cache_manager_bench/runtime/llama_runtime_adapter.h/.cpp`
- `cpp/prefix_cache_manager_bench/cache/prefix_cache_manager.h`
- `cpp/prefix_cache_manager_bench/benchmark/workload_runner.cpp`
- `cpp/prefix_cache_manager_bench/benchmark/metrics.cpp`
- `cpp/prefix_cache_manager_bench/benchmark/capacity_planner.cpp`

已新增但未跟踪：

- `cpp/prefix_cache_manager_bench/benchmark/canonical_prefill_executor.h`
- `cpp/prefix_cache_manager_bench/benchmark/canonical_prefill_executor.cpp`
- 本文档

`phase_1_static_audit.md` 未修改。受保护的 prompts、diagnostics 和 third_party 未修改。

## 3. 新增 CLI

- `--prefix-cache-mode legacy|block`，默认 `legacy`；
- `--block-size <positive integer>`，默认 32；
- 非法 mode 或非正 block size 在解析阶段失败。

## 4. Block Entry 元数据

`PrefixCacheEntry` 增加了 `has_block_metadata`、`block_size`、`cache_namespace` 和 `BlockHashChain`。`PrefixCacheManager::set_block_metadata()` 只允许对 ready entry 写入完整元数据；legacy lookup 不读取这些字段。

## 5. Cache Namespace

当前由 `block_cache_namespace()` 构造：

```text
block-cache-v1|model=<model_path>|block_size=<B>|add_special=false|parse_special=true
```

它覆盖格式版本、模型路径、Block Size 和当前 tokenizer special-token 策略。若未来跨进程持久化，仍需升级为模型和 tokenizer 的强 fingerprint。

## 6. Block Lookup 调用链

```mermaid
flowchart LR
    W[run_cached_request] --> N[block_cache_namespace]
    W --> L[PrefixCacheManager::find_longest_block_match]
    L --> H[build_block_hash_chain]
    L --> E[scan ready block entries]
    E --> C[longest_common_block_prefix]
    C --> T[hash plus token verification]
    T --> S[longest match, LRU then seq-id tie break]
```

Full Hit 要求 entry 的完整 tokens 与请求完全相等；Partial 只返回连续完整 Block；remainder 不参与跨 entry partial match。

## 7. Canonical Prefill Executor

新增 `execute_canonical_prefill(context, tokens, block_size, start_token, seq_id)`：

- 构建并校验 `CanonicalPrefillPlan`；
- 每个完整 Block 单独 `eval_tokens()`；
- remainder 单独 `eval_tokens()`；
- start 必须位于 block/segment 边界；
- 不负责 lookup、LRU、query 或 sampling。

## 8. 三路径

```mermaid
flowchart TD
    R[Request] --> M[Monolithic Reference, isolated context]
    R --> U[Canonical Uncached, cached context worker seq]
    U --> X[clear worker]
    X --> C[Canonical Cached]
    M --> O[Compatibility observation]
    U --> Q[Strict comparison]
    C --> Q
```

Monolithic 沿用 `run_split_seq_baseline()`；Canonical Reference 在现有 worker sequence 上执行后清理；Cached 随后使用同一 worker，不增加 sequence 数。

## 9. Full Hit

完整 entry（包括 remainder）复制到 worker，再执行 query 和 greedy decode。Block 对齐统计只计完整 Block，但完整 prefix KV 可被 Full Hit 共享。

## 10. Partial Block Hit

```mermaid
sequenceDiagram
    participant L as Block Lookup
    participant S as Source Entry
    participant T as Target Entry
    participant E as Canonical Executor
    participant W as Worker
    L->>S: select matched_blocks
    S->>T: seq_copy [0, matched_tokens)
    E->>T: prefill remaining canonical segments
    T->>T: commit block metadata
    T->>W: copy complete prefix
    W->>W: query + greedy decode
```

## 11. Miss

Reservation 成功后，Canonical executor 在 target cache sequence 上从 0 构建完整 prefix，commit 后复制给 worker。Admission Reject 时在 worker 上执行 Canonical fallback。

## 12. Promotion 与 Rollback

Partial target 仍复用现有 source protection、reservation、entry-level eviction 和异常 rollback。Block 元数据在 ready commit 后写入，因此失败的未 ready entry 不会留下半完成 Block chain。

```mermaid
stateDiagram-v2
    [*] --> Reserved
    Reserved --> Ready: build + update + block metadata
    Reserved --> RolledBack: exception
    Ready --> Hit: lookup
    Hit --> Ready: LRU update
    Ready --> Evicted: entry-level eviction
    RolledBack --> [*]
    Evicted --> [*]
```

## 13. 双层 Correctness

`snapshot_logits()` 在 query eval 后、首次 sample 前复制完整 logits vector。

```mermaid
flowchart LR
    M[Monolithic] -->|generated tokens + logits| C[Compatibility]
    U[Canonical Uncached] --> C
    U -->|exact generated tokens + max logit diff = 0| S[Strict Same-plan]
    K[Canonical Cached] --> S
```

- Strict：Canonical Uncached 与 Cached 的 generated token IDs 相等，且 first-token logits 最大绝对差为 0；
- Compatibility：Monolithic 与 Canonical Uncached，只观察，不作硬门槛。

## 14. Metrics 与 CSV

旧列顺序保持，末尾已追加 mode、block size、请求 Block/remainder、matched blocks/tokens、canonical TTFT、strict/compatibility match 与 logit diff 字段。Summary 已增加累计 matched blocks 与 block-aligned tokens。由于硬门槛失败，这部分尚未做最终字段级回归。

## 15. Capacity Planner

未增加 sequence：仍为 `max_cache_entries + 1`。Monolithic 使用原独立 baseline context；Canonical Uncached 和 Cached 顺序复用 cached context 的 worker sequence。Token budget 仍按完整 prefix tokens 计算，没有把逻辑 Block 当成物理容量。

## 16. 已执行测试

第一阶段动态门禁：

```bash
cmake -S cpp -B build_runtime
cmake --build build_runtime --target block_prefix_components_test -j2
./build_runtime/block_prefix_components_test
cmake --build build_runtime --target prefix_cache_manager_bench -j2
```

结果：205 项 deterministic checks 全部通过，benchmark 构建成功。

修改前 legacy：

- Exact：6 请求，Full/Partial/Miss=3/2/1，eviction=1，`all_match=true`；
- Partial：6 请求，2/3/1，eviction=2，match=`true,false,false,true,true,true`，`all_match=false`，step 2=`18493→16`，step 3=`86119→16`。

接入后重新 configure/build 成功。

## 17. B=16 真实结果与失败点

运行 semantic Partial Smoke Trace，程序退出码 2：

- 请求 1：strict max/mean diff = 0/0；
- 请求 2（tool partial，matched_tokens=80）：max=`0.409282`，mean=`0.0732321`；
- 请求 3（tool full）：max=`0.687474`，mean=`0.102563`；
- 请求 4、5、6：strict max/mean diff = 0/0；
- 最终 `strict_same_plan_all_match=false`；
- Full/Partial/Miss=2/3/1，eviction=2；
- B=16 的两个 LCP=80 partial 请求均对齐到 80。

日志：`/tmp/stage57_block16.log`；CSV：`/tmp/stage57_block16.csv`（均未纳入 Git）。

## 18. 已知限制和根因判断

失败集中在由 `system_general` 的前 80 tokens range-copy 构建 `tool_device_ops` 后，以及该 promoted entry 的后续 Full Hit。相同代码对 `tool_device_ops` 到 `rag_llama_kv` 的 80-token copy 得到零差异。这说明逻辑 lookup 和 Block 对齐成立，但当前 sequence-backed KV range-copy/promotion 尚未对所有 source/target 状态实现严格等价。

初步根因范围是 llama.cpp shared sequence KV 在特定 source history / range-copy / suffix append 组合下的数值状态差异，而不是 Hash 碰撞：lookup 有实际 Token 二次验证，matched_tokens 也严格为 16 的整数倍。需要进一步用受控 runtime probe 隔离“copy 后立即 logits”“suffix 逐 segment append”“promoted full copy”三个边界。按 prompt 的硬停止规则，本轮没有继续试验或修改 third_party。

B=32、B=64、Admission/Eviction/Fallback 完整回归、Probe 和最终 legacy 回归均未执行；没有创建本地代码提交。

## 19. 下一阶段建议

先建立不修改正式 prompts 的最小 sequence-sharing runtime 测试，固定 tool/system 的前 80 tokens，分别比较：直接 canonical build、range-copy 后 suffix build、完整 promoted copy。只有 first-token logits 逐元素相等后，才恢复 B=16/32/64 门禁。若 llama.cpp 当前 API 无法保证该组合下严格等价，应停止本设计接入并重新评估 sequence ownership，而不是放宽 strict contract。
