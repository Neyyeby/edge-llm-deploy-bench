# EdgeLLM RuntimeLab State Snapshot Prompt Cache Analysis

## 1. 实验目的

本阶段目标是验证 EdgeLLM RuntimeLab 中的 **State Snapshot Prompt Cache** 是否能够在共享长 prefix 的端侧 LLM 场景下有效降低 TTFT。

在普通 LLM 推理流程中，每一次用户请求都会重新计算完整 prompt：

```text
full prompt = prefix + user query
```

其中 prefix 可能包含：

- system prompt；
- 角色设定；
- 工具描述；
- 安全规则；
- RAG 文档上下文；
- 多轮对话历史；
- 固定业务模板。

如果这些 prefix 在多次请求之间保持稳定，重复 prefill 会浪费大量计算，并直接增加首 token 延迟。

State Snapshot Prompt Cache 的核心思想是：

```text
先计算 prefix
保存 prefix prefill 后的 context state
后续请求命中 cache 时，恢复 prefix state
只计算 user query suffix
然后开始 decode
```

本实验重点分析：

- State Snapshot 的 correctness；
- full batch prefill 与 split prefill 的差异；
- cache hit 后 TTFT 是否降低；
- prefix 长度对收益的影响；
-模型规模对收益的影响；
- State Snapshot 的保存/恢复开销；
- Prompt Cache 对 TPOT 是否有影响。

---

## 2. 实验环境

| 项目 | 配置 |
|---|---|
| 设备 | Jetson Orin Nano 8GB |
| Runtime backend | llama.cpp |
| Runtime implementation | C++ |
| 模型格式 | GGUF |
| 解码方式 | greedy |
| Context length | 2048 |
| GPU offload | `ngl=999` |
| CPU threads | 4 |
| Benchmark repeats | 3 |
| Query file | `prompts/cache/query_1.txt` |
| Prefix corpus | `prompts/cache/prefix_corpus_long.txt` |

---

## 3. 实验模型

本阶段选择两个 Qwen2.5 Q4_K_M 模型：

| model_name | model_size | quant | 作用 |
|---|---:|---|---|
| `qwen05b_q4_k_m` | 0.5B | Q4_K_M | 低延迟 baseline |
| `qwen15b_q4_k_m` | 1.5B | Q4_K_M | 更大模型规模下的 Prompt Cache 收益验证 |

本实验暂时不引入 Q8_0，原因是本阶段重点不是量化 Pareto，而是验证 Prompt Cache 机制本身。

---

## 4. Benchmark 配置

| 参数 | 取值 |
|---|---|
| prefix_tokens | 128 / 512 / 1024 |
| n_predict | 32 / 64 |
| repeats | 3 |
| sampler | greedy |
| ctx | 2048 |
| ngl | 999 |
| threads | 4 |

其中 query 的 token 数固定为 21 tokens。

因此不同 prefix 长度下的 full prompt token 数为：

| prefix_tokens | suffix_tokens | full_tokens |
|---:|---:|---:|
| 128 | 21 | 149 |
| 512 | 21 | 533 |
| 1024 | 21 | 1045 |

---

## 5. 三种推理路径

本实验不是简单比较 full baseline 与 cached，而是设计了三条推理路径。

### 5.1 Full Batch Baseline

```text
eval(prefix + suffix)
decode
```

这是普通无 cache 请求路径。

特点：

- 一次性计算完整 prompt；
- 能代表用户无缓存时的端到端 prefill 成本；
- 但它和 Prompt Cache 的 split prefill 路径不一定 bitwise identical。

### 5.2 Split No-cache Baseline

```text
eval(prefix)
eval(suffix)
decode
```

这是分段 prefill，但不使用 state save/restore。

它的作用是作为 State Snapshot correctness 的 reference。

原因是 Prompt Cache 天然是分段路径：

```text
prefix 先计算
suffix 后计算
```

所以判断 State Snapshot 是否正确时，应该比较：

```text
split no-cache baseline
vs
state snapshot cached
```

而不是只比较：

```text
full batch baseline
vs
state snapshot cached
```

### 5.3 State Snapshot Cached

```text
eval(prefix)
llama_state_get_data 保存 prefix state

cache hit:
llama_state_set_data 恢复 prefix state
eval(suffix)
decode
```

这里的 cached TTFT 表示 **cache hit path** 下的用户感知首 token 延迟。

它包含：

```text
state_restore_ms
+ cached_suffix_eval_ms
+ first token sample
```

它不包含：

```text
prefix_prefill_ms
state_save_ms
```

因为 prefix prefill 和 state save 属于 cache build 阶段，可以在用户真正输入 query 之前提前完成。

---

## 6. Correctness 设计

### 6.1 为什么不用 full_vs_cached 作为唯一 correctness 标准

实验发现：

```text
full_vs_split_match = false
full_vs_cached_match = false
split_vs_cached_match = true
```

这说明 llama.cpp 中：

```text
一次性 full-batch prefill
```

和：

```text
prefix / suffix 分段 prefill
```

不保证生成 token 序列完全一致。

这并不代表 State Snapshot 错误。

真正应该判断的是：

```text
split_vs_cached_match
```

因为 split baseline 和 cached 路径的唯一区别是：

```text
是否经过 llama_state_get_data / llama_state_set_data
```

因此，本实验定义：

```text
state_snapshot_correct = split_vs_cached_match
```

### 6.2 Correctness 结果

所有实验 case 中：

```text
split_vs_cached_match_rate = 1.0000
state_snapshot_correct_rate = 1.0000
```

这说明：

```text
State Snapshot 保存和恢复 prefix state 的链路是正确的。
```

同时，full_vs_split_match 和 full_vs_cached_match 不作为 State Snapshot correctness 的失败依据。

---

## 7. 关键指标定义

| 指标 | 含义 |
|---|---|
| `prefix_prefill_ms` | 构建 prefix cache 时，prefix prefill 的耗时 |
| `state_size_mb` | 保存下来的 context state 大小 |
| `state_save_ms` | 调用 `llama_state_get_data` 保存 state 的耗时 |
| `state_restore_ms` | 调用 `llama_state_set_data` 恢复 state 的耗时 |
| `cached_suffix_eval_ms` | cache hit 后只计算 query suffix 的耗时 |
| `cached_restore_plus_suffix_ms` | `state_restore_ms + cached_suffix_eval_ms` |
| `full_batch_prompt_eval_ms` | 无缓存时完整 prompt prefill 耗时 |
| `full_batch_ttft_ms` | 无缓存时首 token 延迟 |
| `cached_ttft_ms` | cache hit 后首 token 延迟 |
| `full_to_cached_ttft_speedup` | full baseline TTFT / cached TTFT |
| `cached_tpot_ms` | cache hit 后 decode 阶段每 token 平均耗时 |

---

## 8. 0.5B 模型结果分析

### 8.1 n_predict = 32

| prefix_tokens | full TTFT / ms | cached TTFT / ms | TTFT speedup | full prefill / ms | suffix eval / ms | state size / MB |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 78.7488 | 20.1277 | 3.9124x | 75.8707 | 5.7643 | 1.5020 |
| 512 | 158.1200 | 21.0447 | 7.5135x | 155.2683 | 6.2640 | 6.0064 |
| 1024 | 265.9563 | 22.4687 | 11.8368x | 263.1200 | 6.2530 | 12.0123 |

可以看到，随着 prefix 从 128 增加到 1024：

```text
full TTFT 明显增加；
cached TTFT 基本保持在 20~22 ms；
TTFT speedup 从约 3.9x 增加到约 11.8x。
```

原因是 full baseline 每次都要重新计算完整 prefix，而 cached 路径只需要恢复 state 并计算 21 个 query suffix tokens。

### 8.2 n_predict = 64

| prefix_tokens | full TTFT / ms | cached TTFT / ms | TTFT speedup | full prefill / ms | suffix eval / ms | state size / MB |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 77.2955 | 20.1020 | 3.8452x | 74.4631 | 5.5752 | 1.5020 |
| 512 | 158.1940 | 21.4108 | 7.3917x | 155.3267 | 6.4305 | 6.0064 |
| 1024 | 265.1547 | 22.5798 | 11.7429x | 262.3037 | 6.3606 | 12.0123 |

n_predict 从 32 增加到 64 后，TTFT 基本不变。

这符合预期，因为 TTFT 主要由 prefill 和 first token sample 决定，而不是由后续 decode token 数决定。

---

## 9. 1.5B 模型结果分析

### 9.1 n_predict = 32

| prefix_tokens | full TTFT / ms | cached TTFT / ms | TTFT speedup | full prefill / ms | suffix eval / ms | state size / MB |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 163.1083 | 41.6541 | 3.9210x | 156.8210 | 6.7610 | 3.5021 |
| 512 | 357.6917 | 43.2932 | 8.2621x | 351.3340 | 6.9908 | 14.0065 |
| 1024 | 652.0337 | 46.6215 | 13.9857x | 645.6330 | 7.1259 | 28.0124 |

在 1.5B 模型上，Prompt Cache 的收益更加明显。

prefix=1024 时：

```text
full_batch_ttft_ms ≈ 652.03 ms
cached_ttft_ms ≈ 46.62 ms
TTFT speedup ≈ 13.99x
```

这说明模型越大，重复 prefix prefill 的代价越高，Prompt Cache 的绝对收益越明显。

### 9.2 n_predict = 64

| prefix_tokens | full TTFT / ms | cached TTFT / ms | TTFT speedup | full prefill / ms | suffix eval / ms | state size / MB |
|---:|---:|---:|---:|---:|---:|---:|
| 128 | 139.5403 | 41.6056 | 3.3539x | 133.1827 | 6.5786 | 3.5021 |
| 512 | 357.2323 | 43.1468 | 8.2795x | 350.8677 | 6.6478 | 14.0065 |
| 1024 | 652.5407 | 46.3221 | 14.0870x | 646.1240 | 6.8208 | 28.0124 |

n_predict=64 下趋势与 n_predict=32 一致：

```text
prefix 越长，TTFT speedup 越高；
cached TTFT 主要由 restore + suffix eval 决定；
decode token 数增加不会明显影响 TTFT。
```

---

## 10. Prefix 长度影响

本实验最重要的趋势是：

```text
prefix 越长，Prompt Cache 收益越明显。
```

以 n_predict=32 为例：

| model | prefix=128 speedup | prefix=512 speedup | prefix=1024 speedup |
|---|---:|---:|---:|
| qwen05b_q4_k_m | 3.91x | 7.51x | 11.84x |
| qwen15b_q4_k_m | 3.92x | 8.26x | 13.99x |

原因是：

```text
full baseline 的 prefill 成本随 prefix 长度增加；
cached 路径只计算固定长度的 query suffix；
因此 prefix 越长，二者差距越大。
```

---

## 11. 模型规模影响

Prompt Cache 在更大模型上收益更明显。

以 prefix=1024、n_predict=32 为例：

| model | full TTFT / ms | cached TTFT / ms | TTFT speedup |
|---|---:|---:|---:|
| qwen05b_q4_k_m | 265.9563 | 22.4687 | 11.8368x |
| qwen15b_q4_k_m | 652.0337 | 46.6215 | 13.9857x |

1.5B 模型的 full TTFT 远高于 0.5B，因为 prefill 计算成本更高。

但 cache hit 后，cached TTFT 仍然保持在几十毫秒量级。

这说明：

```text
模型越大，重复 prefix prefill 越昂贵；
Prompt Cache 对更大模型的绝对收益更明显。
```

---

## 12. State size 与保存开销

State Snapshot 的 state size 随 prefix 长度和模型规模增加。

| model | prefix=128 | prefix=512 | prefix=1024 |
|---|---:|---:|---:|
| qwen05b_q4_k_m | 1.5020 MB | 6.0064 MB | 12.0123 MB |
| qwen15b_q4_k_m | 3.5021 MB | 14.0065 MB | 28.0124 MB |

State size 基本随 prefix tokens 线性增长。

### 12.1 State save 开销

State Snapshot 的一个明显问题是 `state_save_ms` 较高。

例如：

| model | prefix_tokens | state_save_ms |
|---|---:|---:|
| qwen05b_q4_k_m | 1024 | 约 104 ms |
| qwen15b_q4_k_m | 1024 | 约 286~292 ms |

这说明 State Snapshot 作为生产方案存在明显开销：

```text
保存整个 context state 需要较重的内存复制；
prefix 越长，state 越大，保存成本越高；
模型越大，state 越大，保存成本越高。
```

因此 State Snapshot 更适合作为：

```text
Level 1 可行性验证
```

而不是最终生产级 Prefix Cache 实现。

后续应继续推进：

```text
Level 2: KV Sequence Prefix Cache
```

通过更细粒度的 KV sequence 管理减少完整 state 序列化开销。

---

## 13. State restore 开销

相比 state save，state restore 开销较小。

例如：

| model | prefix_tokens | state_restore_ms |
|---|---:|---:|
| qwen05b_q4_k_m | 128 | 约 2.0 ms |
| qwen05b_q4_k_m | 1024 | 约 4.1 ms |
| qwen15b_q4_k_m | 128 | 约 2.9 ms |
| qwen15b_q4_k_m | 1024 | 约 7.5 ms |

cache hit path 中真正影响用户感知 TTFT 的是：

```text
state_restore_ms + cached_suffix_eval_ms + first_sample_ms
```

而不是 state_save_ms。

因此，如果 cache 在用户请求前已经构建好，用户感知延迟可以明显降低。

---

## 14. TPOT 分析

实验结果显示，Prompt Cache 对 TPOT 没有根本影响。

0.5B 模型 TPOT 大致保持在：

```text
9.5~10 ms/token
```

1.5B 模型 TPOT 大致保持在：

```text
24~25 ms/token
```

这符合预期。

原因是 Prompt Cache 优化的是：

```text
prefill
TTFT
```

而 TPOT 主要由 decode 阶段逐 token forward 决定。

因此，报告中应明确区分：

```text
Prompt Cache 显著降低 TTFT；
Prompt Cache 不直接降低 TPOT。
```

---

## 15. Prompt Cache 的实际应用意义

Prompt Cache 的实际意义不在于提前预测用户具体会问什么，而在于提前缓存**业务上稳定不变的上下文**。

典型场景如下。

### 15.1 固定 system prompt

```text
prefix = system prompt + role instruction + safety rule
suffix = user query
```

应用启动后可以提前构建 prefix cache。用户输入问题时，只需要计算 suffix。

### 15.2 工具调用 / function calling

工具 schema 通常很长，而且多个请求共享相同工具定义。

```text
prefix = system prompt + tool schema + output format rule
suffix = user query
```

这类场景非常适合 Prompt Cache。

### 15.3 RAG / 文档问答

用户打开文档后，文档内容或文档摘要可以作为 prefix：

```text
prefix = document context
suffix = user question
```

用户连续问多个问题时，prefix 可以复用。

### 15.4 多轮对话

历史对话可以看作 prefix：

```text
prefix = system prompt + previous turns
suffix = current user input
```

不过多轮对话更适合后续 KV Sequence Prefix Cache 或持续 KV Cache 管理，而不是每轮都用完整 State Snapshot。

---

## 16. 如何设计可缓存 prefix

实际系统中，不是提前预测用户输入，而是将 prompt 拆成稳定部分和动态部分。

推荐结构：

```text
GLOBAL_SYSTEM_PROMPT
TOOL_SCHEMA
DOMAIN_INSTRUCTION
DOCUMENT_CONTEXT
USER_QUERY
```

其中：

```text
prefix = GLOBAL_SYSTEM_PROMPT + TOOL_SCHEMA + DOMAIN_INSTRUCTION + DOCUMENT_CONTEXT
suffix = USER_QUERY
```

缓存 key 不应该只依赖原始字符串，而应该至少包含：

```text
model_name
quant
n_ctx
prefix_token_ids hash
```

建议：

```text
prefix_hash = hash(model_name, quant, n_ctx, prefix_token_ids)
```

只有当 prefix token 序列完全一致时，才能安全复用 cache。

---

## 17. 当前实验局限

### 17.1 State Snapshot 不是最终生产方案

State Snapshot 保存的是整个 context state，开销较大。

尤其在 prefix 较长、模型较大时：

```text
state_size_mb 增大；
state_save_ms 增大；
cache build path 较重。
```

因此它适合验证 Prompt Cache 的收益上限，但后续需要实现 KV Sequence Prefix Cache。

### 17.2 当前只测试 exact prefix match

本阶段只验证完全相同 prefix 的复用。

尚未支持：

- longest prefix match；
- partial prefix reuse；
- LRU cache manager；
- 多 session 管理；
- cache eviction；
- 持久化；
- 并发请求调度。

### 17.3 当前未引入硬件 profiling

本阶段主要聚焦 Runtime latency。

后续可以结合 tegrastats 分析：

- GPU 利用率；
- RAM 占用；
- 功耗；
- 温度；
- cache hit path 与 full path 的硬件差异。

---

## 18. 阶段性结论

本阶段完成了 State Snapshot Prompt Cache Benchmark，并验证了以下结论：

1. State Snapshot save/restore correctness 通过，所有 case 中 `split_vs_cached_match_rate=1.0`；
2. full-batch prefill 和 split-batch prefill 在 llama.cpp 中不保证 bitwise identical，因此 State Snapshot correctness 应以 split baseline 为 reference；
3. Prompt Cache 显著降低 cache-hit TTFT；
4. prefix 越长，TTFT speedup 越明显；
5. 模型越大，重复 prefix prefill 成本越高，Prompt Cache 的绝对收益越明显；
6. Prompt Cache 主要优化 prefill 和 TTFT，不直接优化 TPOT；
7. State Snapshot 的 state save 开销较大，不适合作为最终生产级 Prefix Cache；
8. 后续应进入 KV Sequence Prefix Cache，实现更细粒度、更接近生产系统的 prefix KV 复用。

---

## 19. 可用于 README / 简历的表述

可以在 README 或简历中使用如下描述：

> 实现 Jetson Orin Nano 端侧 LLM State Snapshot Prompt Cache Benchmark，基于 llama.cpp `llama_state_get_data` / `llama_state_set_data` 验证 prefix state 保存与恢复。设计 full-batch、split no-cache、state snapshot cached 三路对照，发现 llama.cpp 中 full-batch 与 split-batch prefill 不保证 bitwise identical，因此以 split no-cache baseline 作为 State Snapshot correctness reference。实验显示在 Qwen2.5-1.5B Q4_K_M、prefix=1024 场景下，cache-hit TTFT 从约 652 ms 降至约 46.6 ms，约 14x 加速；同时验证 Prompt Cache 主要优化 prefill / TTFT，对 TPOT 影响较小。后续扩展 KV Sequence Prefix Cache 以降低完整 context state 序列化开销。
