# KV Sequence Prefix Cache 分析报告

## 1. 实验背景

本实验用于评估在 Jetson Orin Nano 上基于 llama.cpp C++ API 实现的 **KV Sequence Prefix Cache**。

在大模型推理中，如果多个请求共享相同的长前缀，例如系统提示词、工具 schema、RAG 检索文档、固定任务模板等，那么每次请求都重新计算这部分 prefix 会显著增加 TTFT。Prefix Cache 的目标就是：

```text
固定 prefix 只计算一次；
后续 query 命中 cache 时直接复用 prefix 对应的 KV Cache；
只继续计算 query suffix；
从而降低 Time To First Token。
```

本项目之前已经完成过一种基于 `llama_state_get_data / llama_state_set_data` 的 **State Snapshot Prompt Cache**。该方案能够证明 prefix cache 的可行性，但它需要序列化和恢复完整 llama context state，开销较重，更适合作为可行性验证。

本阶段实现的是更接近生产系统的 **KV Sequence Prefix Cache**：

```text
通过 llama.cpp 的 sequence-level KV memory API，
把固定 prefix 的 KV 写入 cache_seq；
每次 query 到来时，把 cache_seq 复制到 worker_seq；
然后只 eval suffix 并正常 decode。
```

---

## 2. 实验目标

本实验主要验证三个问题：

1. **正确性**  
   KV cached path 与 split baseline 是否生成完全一致的 token 序列。

2. **性能收益**  
   KV Sequence Prefix Cache 是否能够降低 TTFT。

3. **工程可行性**  
   `cache_seq -> worker_seq` 的 KV 复制、worker sequence 清理、position 管理是否可靠。

---

## 3. 核心方法

本实验对比两条执行路径：

```text
Split Sequence Baseline
KV Sequence Cached Path
```

---

### 3.1 Split Sequence Baseline

Split baseline 不使用 prefix cache，而是在同一个 `worker_seq` 上分两次 eval：

```text
worker_seq:
  eval prefix at positions [0, prefix_len)
  eval suffix at positions [prefix_len, prefix_len + suffix_len)
  decode generated tokens
```

这条路径作为正确性基准。

之所以不用 “prefix + suffix 一次性拼接 eval” 作为 baseline，是因为 KV cached path 的实际执行方式也是：

```text
已有 prefix KV；
继续 eval suffix；
然后 decode。
```

因此，split baseline 与 cached path 的执行结构更接近，作为 correctness reference 更公平。

---

### 3.2 KV Sequence Cached Path

KV Sequence Cache 分成两个 sequence：

```text
cache_seq_id  = 0
worker_seq_id = 1
```

其中：

```text
cache_seq:
  长期保存固定 prefix 的 KV Cache。

worker_seq:
  当前 query 的临时执行 sequence。
```

执行流程如下：

```text
Step 1: 构建 prefix cache

cache_seq:
  eval prefix at positions [0, prefix_len)
```

每次 query 命中 cache 时：

```text
Step 2: 复制 prefix KV

worker_seq:
  copy cache_seq -> worker_seq
```

然后继续执行：

```text
Step 3: 计算 suffix

worker_seq:
  eval suffix at positions [prefix_len, prefix_len + suffix_len)
```

最后正常 decode：

```text
Step 4: 自回归生成

worker_seq:
  decode generated tokens
```

query 结束后清理：

```text
Step 5: 清理 worker sequence

remove worker_seq
保留 cache_seq
```

---

## 4. 关键实现点

### 4.1 Context 必须支持多个 sequence

由于本实验使用了两个 sequence：

```text
seq 0: cache_seq
seq 1: worker_seq
```

因此创建 llama context 时必须设置：

```cpp
ctx_params.n_seq_max = 2;
```

否则默认 context 可能只允许一个 sequence，即只允许 `seq_id = 0`，当代码使用 `seq_id = 1` 时会报错：

```text
invalid seq_id = 1 >= 1
```

---

### 4.2 Token 写入 sequence 的核心字段

在 `eval_tokens()` 中，每个 token 都需要写入以下信息：

```cpp
batch.token[i] = tokens[i];
batch.pos[i] = start_pos + i;
batch.n_seq_id[i] = 1;
batch.seq_id[i][0] = seq_id;
batch.logits[i] = 0 or 1;
```

其中最关键的是：

| 字段 | 含义 |
|---|---|
| `batch.token[i]` | 当前输入 token id |
| `batch.pos[i]` | 当前 token 在 sequence 中的绝对位置 |
| `batch.seq_id[i][0]` | 当前 token 写入哪个 sequence |
| `batch.logits[i]` | 是否需要该位置输出 logits |

对于 prefix：

```text
pos = 0, 1, 2, ..., prefix_len - 1
seq_id = cache_seq_id
logits_last = false
```

对于 suffix：

```text
pos = prefix_len, prefix_len + 1, ...
seq_id = worker_seq_id
logits_last = true
```

对于 decode 阶段生成的新 token：

```text
pos = prefix_len + suffix_len + generated_index
seq_id = worker_seq_id
logits_last = true
```

---

### 4.3 KV Sequence Copy

Prefix Cache 的核心 API 是：

```cpp
llama_memory_seq_cp(
    mem,
    cache.cache_seq_id,
    cache.worker_seq_id,
    -1,
    -1
);
```

其含义是：

```text
把 cache_seq 上保存的 prefix KV Cache 复制到 worker_seq。
```

复制前：

```text
cache_seq:
  prefix KV

worker_seq:
  empty
```

复制后：

```text
cache_seq:
  prefix KV

worker_seq:
  prefix KV
```

这样 worker_seq 就像已经重新 eval 过 prefix 一样，但实际上避免了 prefix prefill 计算。

---

### 4.4 Worker Sequence 清理

每个 query 执行结束后必须清理 `worker_seq`：

```cpp
llama_memory_seq_rm(mem, cache.worker_seq_id, -1, -1);
```

原因是 worker sequence 是临时执行上下文，里面包含：

```text
copied prefix KV
suffix KV
generated token KV
```

如果不清理，下一次 query 可能受到上一次 query 的 KV 污染。

注意：

```text
只清理 worker_seq；
不要清理 cache_seq。
```

因为 `cache_seq` 保存的是可复用的 prefix KV。

---

## 5. Benchmark 配置

| 项目 | 配置 |
|---|---|
| 设备 | Jetson Orin Nano 8GB |
| Runtime | llama.cpp C++ API |
| Context length | 4096 |
| GPU layers | 99 |
| CPU threads | 4 |
| 生成 token 数 | 32 |
| Prefix 长度 | 128 / 512 / 1024 |
| Repeat 次数 | 3 |
| 模型 1 | Qwen2.5-0.5B-Instruct Q4_K_M |
| 模型 2 | Qwen2.5-1.5B-Instruct Q4_K_M |

原始 benchmark 输出路径：

```text
outputs/kv_sequence_cache/runs/<timestamp>/kv_sequence_cache_benchmark.csv
```

自动汇总结果路径：

```text
outputs/kv_sequence_cache/summary/
```

这些输出文件均属于实验生成物，已通过 `.gitignore` 忽略，不提交到 Git。

---

## 6. 正确性结果

所有 benchmark group 均通过正确性检查。

| 模型 | Prefix Tokens | Repeats | Token Match | Worker Seq Cleanup | cache_pos_max | worker_pos_max_after_copy |
|---|---:|---:|---:|---:|---:|---:|
| qwen05b_q4 | 128 | 3 | pass | pass | 127 | 127 |
| qwen05b_q4 | 512 | 3 | pass | pass | 511 | 511 |
| qwen05b_q4 | 1024 | 3 | pass | pass | 1023 | 1023 |
| qwen15b_q4 | 128 | 3 | pass | pass | 127 | 127 |
| qwen15b_q4 | 512 | 3 | pass | pass | 511 | 511 |
| qwen15b_q4 | 1024 | 3 | pass | pass | 1023 | 1023 |

其中：

```text
Token Match = pass
```

表示：

```text
split baseline 和 KV cached path 生成 token 序列完全一致。
```

`cache_pos_max` 和 `worker_pos_max_after_copy` 的结果也符合预期。

对于 prefix 长度为 `N` 的实验：

```text
expected_pos_max = N - 1
```

例如：

```text
prefix_tokens = 128  -> expected_pos_max = 127
prefix_tokens = 512  -> expected_pos_max = 511
prefix_tokens = 1024 -> expected_pos_max = 1023
```

这说明：

```text
prefix KV 正确写入 cache_seq；
cache_seq 成功复制到 worker_seq；
worker_seq 中的 position 范围正确。
```

---

## 7. 延迟结果

### 7.1 汇总表

| 模型 | Prefix Tokens | Split TTFT ms | KV Cached TTFT ms | TTFT Speedup | Split Eval ms | KV Effective Prefill ms | Eval Speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| qwen05b_q4 | 128 | 85.775567 | 48.555767 | 1.766580 | 82.869833 | 36.522200 | 2.269253 |
| qwen05b_q4 | 512 | 152.890667 | 120.077333 | 1.273270 | 149.930000 | 107.776000 | 1.391130 |
| qwen05b_q4 | 1024 | 262.273000 | 123.393667 | 2.125497 | 259.370667 | 110.777667 | 2.341367 |
| qwen15b_q4 | 128 | 168.762000 | 117.201000 | 1.439787 | 162.299000 | 85.430567 | 1.899543 |
| qwen15b_q4 | 512 | 355.703667 | 321.977333 | 1.104743 | 349.211333 | 289.801667 | 1.204997 |
| qwen15b_q4 | 1024 | 650.792333 | 330.167333 | 1.971103 | 644.353333 | 297.444333 | 2.166300 |

---

### 7.2 指标解释

#### Split TTFT

```text
split_ttft_ms = prefix_eval_ms + suffix_eval_ms + first_sample_ms
```

这是 reference path 的首 token 延迟。

#### KV Cached TTFT

```text
kv_cached_ttft_ms = seq_copy_ms + suffix_eval_ms + first_sample_ms
```

这是 cache-hit path 的首 token 延迟。

#### TTFT Speedup

```text
ttft_speedup = split_ttft_ms / kv_cached_ttft_ms
```

当：

```text
ttft_speedup > 1
```

说明 KV Sequence Cache 降低了 TTFT。

#### KV Effective Prefill

```text
kv_effective_prefill_ms = seq_copy_ms + cached_suffix_eval_ms
```

表示 cache-hit 场景下，从复用 prefix KV 到得到 suffix logits 的有效 prefill 开销。

---

## 8. 结果分析

### 8.1 KV Sequence Cache 能稳定降低 TTFT

所有测试组的 `TTFT Speedup` 都大于 1：

| 模型 | Prefix Tokens | TTFT Speedup |
|---|---:|---:|
| qwen05b_q4 | 128 | 1.766580 |
| qwen05b_q4 | 512 | 1.273270 |
| qwen05b_q4 | 1024 | 2.125497 |
| qwen15b_q4 | 128 | 1.439787 |
| qwen15b_q4 | 512 | 1.104743 |
| qwen15b_q4 | 1024 | 1.971103 |

这说明：

```text
KV Sequence Prefix Cache 在 cache-hit 场景下能够稳定减少首 token 延迟。
```

---

### 8.2 长 prefix 场景收益更明显

对于 0.5B 模型：

```text
prefix = 1024
split_ttft_ms = 262.273 ms
kv_cached_ttft_ms = 123.394 ms
ttft_speedup = 2.13x
```

对于 1.5B 模型：

```text
prefix = 1024
split_ttft_ms = 650.792 ms
kv_cached_ttft_ms = 330.167 ms
ttft_speedup = 1.97x
```

说明在长 prefix 场景下，避免重复 prefill prefix 可以明显降低 TTFT。

---

### 8.3 Decode 阶段 TPOT 变化不大

KV Prefix Cache 主要优化的是：

```text
prefill / TTFT 阶段
```

而 decode 阶段仍然是逐 token 自回归生成：

```text
sample token -> eval token -> sample next token -> eval next token
```

因此，Prefix Cache 不会从根本上改变 TPOT。

这与实验现象一致：

```text
split_tpot_ms 和 kv_cached_tpot_ms 基本处于同一量级。
```

---

### 8.4 Speedup 不严格单调是正常现象

实验中可以看到，prefix 从 128 增加到 512 时，speedup 并不一定单调增加。例如：

```text
qwen05b_q4:
prefix=128  -> speedup=1.77x
prefix=512  -> speedup=1.27x
prefix=1024 -> speedup=2.13x
```

这不是正确性问题，而是小规模端侧 benchmark 中常见的现象。

可能原因包括：

```text
CUDA graph 初始化和复用状态
GPU 调度波动
Jetson 动态频率变化
CPU sampling 开销
内存分配和 KV slot 管理开销
温度和功耗状态变化
repeat 次数较少
```

因此，本阶段更关注两个结论：

```text
1. 所有组 correctness 均通过；
2. 所有组 TTFT speedup 均大于 1。
```

---

## 9. 工程意义

本实验验证了一个更接近生产系统的 Prefix Cache 实现方式。

相比 State Snapshot Prompt Cache：

| 维度 | State Snapshot Cache | KV Sequence Cache |
|---|---|---|
| 核心机制 | 保存 / 恢复完整 context state | 复制 sequence-level KV |
| Cache hit 开销 | state restore + suffix eval | seq copy + suffix eval |
| 生产接近度 | 中等 | 更高 |
| 适合用途 | 验证 prefix cache 可行性 | 构建 Prefix Cache Manager |
| 后续扩展 | 较重 | 更自然支持多 prefix / LRU / hit-miss 管理 |

KV Sequence Cache 的生产级执行逻辑可以概括为：

```text
Build prefix KV once.
Copy prefix KV to worker sequence on cache hit.
Evaluate only the suffix.
Decode normally.
Clean up worker sequence after query.
Keep cache sequence for future reuse.
```

对应到本项目：

```text
cache_seq:
  保存可复用 prefix KV

worker_seq:
  服务当前 query，query 结束后清理
```

---

## 10. 当前限制

当前实验仍然是一个受控 benchmark，尚未覆盖完整生产场景。

主要限制包括：

```text
1. 只使用一个 query 文件；
2. 只测试 greedy decoding；
3. 还没有实现多 prefix 的 PrefixCacheManager；
4. 还没有 LRU eviction；
5. 还没有 cache hit / miss 统计；
6. 还没有并发请求；
7. 还没有长时间运行稳定性测试；
8. 还没有把该 benchmark 与 tegrastats profiling 结合。
```

因此，当前阶段的定位是：

```text
验证 KV Sequence Prefix Cache 的正确性和性能收益。
```

不是最终完整的服务化 Prefix Cache 系统。

---

## 11. 后续计划

下一阶段建议进入：

```text
Stage 5.3: PrefixCacheManager
```

核心目标是从当前的单 prefix cache，升级为可管理的多 prefix cache。

计划实现模块包括：

```text
PrefixCacheEntry
PrefixCacheManager
prefix hash
lookup()
insert()
evict_lru()
cache hit / miss stats
max_cache_entries
max_cached_tokens
worker_seq lifecycle management
```

目标系统行为：

```text
1. 新 prefix 到来时，计算 prefix_hash；
2. 如果 cache hit，复制对应 cache_seq 到 worker_seq；
3. 如果 cache miss，构建新的 prefix cache；
4. 如果 cache 容量超过限制，按 LRU 淘汰；
5. 每次 query 结束后清理 worker_seq；
6. 记录 hit rate、TTFT、TPOT 和 cache memory 状态。
```

这一步完成后，项目将从：

```text
单点 KV Sequence Cache smoke / benchmark
```

升级为：

```text
具有生产系统雏形的 Prefix Cache Runtime 模块。
```

---

## 12. 结论

本阶段完成了基于 llama.cpp sequence-level KV memory API 的 KV Sequence Prefix Cache 实验。

实验结果表明：

```text
1. KV cached path 与 split baseline 生成 token 完全一致；
2. cache_seq 和 worker_seq 的 position 检查全部通过；
3. worker_seq 能在 query 结束后成功清理；
4. 0.5B 和 1.5B 模型在所有 prefix 长度下均获得 TTFT 加速；
5. 长 prefix 场景下 TTFT 收益更明显。
```

因此，可以认为：

```text
KV Sequence Prefix Cache 在本项目中已经完成正确性验证和初步性能验证。
```

该模块为后续实现生产级 `PrefixCacheManager` 奠定了基础。