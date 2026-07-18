# EdgeLLM RuntimeLab 提示词缓存设计

## 1. 目标

本阶段针对 Jetson Orin Nano 上的端侧大语言模型推理，设计并评估提示词缓存（Prompt Cache）/ 前缀缓存（Prefix Cache）。

目标优化点是**重复长前缀预填充**。许多端侧大语言模型应用会复用固定的前缀，例如系统提示词、RAG 文档上下文、工具描述、安全指令或对话历史。为每个请求重复计算前缀会增加首 token 时间（TTFT）并浪费算力。

目标是量化前缀复用能够减少多少：

- 提示词预填充延迟；
- 首 token 时间（TTFT）；
- 端到端延迟；
- 重复请求时的冗余 GPU 负载；
- 重复请求时的功耗。

本阶段不主要优化每 token 时间（TPOT），因为 TPOT 由解码阶段逐 token 的前向传播主导。

---

## 2. 实现层级

### 层级 1：状态快照提示词缓存

使用 llama.cpp 上下文状态 API：

- llama_state_get_size
- llama_state_get_data
- llama_state_set_data

工作流程：

1. 一次性预填充前缀。
2. 将上下文状态保存到内存中。
3. 对于每个查询：
   - 恢复前缀状态；
   - 仅计算查询后缀；
   - 解码输出 token；
   - 记录指标。

本层级用于验证前缀复用的**上限收益**。

关键指标：

- prefix_prefill_ms（前缀预填充耗时）；
- state_size_mb（状态大小）；
- state_save_ms（状态保存耗时）；
- state_restore_ms（状态恢复耗时）；
- query_eval_ms（查询计算耗时）；
- cached_ttft_ms（缓存后首 token 时间）；
- baseline_ttft_ms（基线首 token 时间）；
- TTFT 加速比。

---

### 层级 2：KV 序列前缀缓存

使用 llama.cpp 内存序列 API：

- llama_get_memory
- llama_memory_seq_cp
- llama_memory_seq_rm
- llama_memory_seq_keep
- llama_memory_seq_pos_max

工作流程：

1. 将前缀预填充到缓存序列中。
2. 对于每个查询：
   - 将前缀序列复制到工作序列；
   - 在工作序列下计算查询后缀；
   - 解码输出 token；
   - 移除工作序列；
   - 保留前缀序列存活。

这比完整状态快照更接近生产级前缀缓存。

关键指标：

- prefix_build_ms（前缀构建耗时）；
- seq_copy_ms（序列复制耗时）；
- seq_remove_ms（序列移除耗时）；
- query_eval_ms（查询计算耗时）；
- cached_ttft_ms（缓存后首 token 时间）；
- memory stability（内存稳定性）；
- cache hit/miss behavior（缓存命中/未命中行为）。

---

### 层级 3：前缀缓存管理器

在 KV 序列缓存之上构建缓存管理器。

核心字段：

- prefix_hash（前缀哈希）；
- prefix_tokens（前缀 token）；
- seq_id（序列 ID）；
- token_count（token 数量）；
- last_used_timestamp（最后使用时间戳）；
- hit_count（命中次数）；
- estimated_memory_bytes（预估内存字节数）。

初始策略：

- 精确前缀匹配；
- 固定最大缓存条目数；
- 固定最大缓存 token 预算；
- LRU 淘汰。

未来扩展：

- 最长前缀匹配；
- 部分前缀复用；
- 持久化缓存；
- 多会话调度。

---

## 3. 正确性要求

### 3.1 Token 边界正确性

基线提示词为：

    full_prompt = prefix_text + query_text

缓存模式不能以一种改变 token 边界的方式独立地对前缀和查询进行分词。

正确做法：

1. 对 full_prompt 进行分词。
2. 对 prefix_text 进行分词。
3. 验证 full_tokens 以 prefix_tokens 开头。
4. 推导出 query_suffix_tokens 为：

    full_tokens[prefix_tokens.size():]

这确保了基线模式和缓存模式计算的是相同的 token 序列。

### 3.2 位置正确性

缓存的查询后缀必须在正确的位置上进行计算。

如果前缀有 N 个 token，查询后缀 token 必须从位置 N 开始。

因此，基准测试不应盲目依赖将 token 位置重置为零的辅助函数。它应该手动构造 llama_batch 并设置：

- token[i]
- pos[i]
- seq_id[i]
- logits[i]

### 3.3 贪心确定性

首先使用贪心解码。对于相同的完整 token 序列和模型状态，基线模式和缓存模式应产生相同的输出 token。

如果输出不同，基准测试必须报告正确性不匹配。

---

## 4. 基准测试模式

### 4.1 基线全量预填充

对于每个查询：

1. 清除或重新创建上下文。
2. 计算完整提示词 token。
3. 解码 N 个 token。
4. 记录 TTFT 和 TPOT。

### 4.2 状态快照缓存

1. 一次性计算前缀。
2. 保存状态。
3. 对于每个查询：
   - 恢复状态；
   - 计算后缀 token；
   - 解码 N 个 token；
   - 记录恢复开销、query_eval_ms、TTFT 和 TPOT。

### 4.3 KV 序列缓存

1. 将前缀计算到缓存序列中。
2. 对于每个查询：
   - 将缓存序列复制到工作序列；
   - 在正确位置计算后缀 token；
   - 解码 N 个 token；
   - 清理工作序列；
   - 记录序列复制开销、query_eval_ms、TTFT 和 TPOT。

---

## 5. 实验矩阵

初始矩阵：

| 变量 | 取值 |
|---|---|
| 模型 | qwen05b_q4_k_m, qwen15b_q4_k_m |
| prefix_tokens | 128, 512, 1024 |
| n_predict | 32, 64 |
| 重复次数 | 3 |
| 采样器 | greedy |

后续扩展：

| 变量 | 取值 |
|---|---|
| 量化方式 | q4_k_m, q8_0 |
| 模型大小 | 0.5B, 1.5B, 3B |
| prefix_tokens | 128, 512, 1024, 2048 |
| 缓存模式 | baseline, state_snapshot, kv_sequence |

---

## 6. 预期发现

预期行为：

1. 提示词缓存主要减少 prompt_eval_ms 和 TTFT。
2. 基线模式和缓存模式的 TPOT 应保持相似。
3. 前缀越长，加速比越大。
4. 模型越大，TTFT 绝对减少量越大。
5. 状态快照可能有不可忽视的恢复开销。
6. KV 序列缓存应更适合生产级前缀复用。

---

## 7. 风险

潜在问题：

1. 前缀与查询之间的 token 边界不匹配。
2. 状态恢复后 token 位置不正确。
3. 序列 ID 管理错误。
4. 对于短前缀，上下文状态恢复开销抵消收益。
5. 大状态快照带来的内存压力。
6. 由于 KV 状态处理不当导致的输出不匹配。

---

## 8. 成功标准

最低成功标准：

1. 状态快照缓存产生的贪心输出与基线一致。
2. 缓存模式减少长前缀工作负载的 TTFT。
3. 基准测试报告 state_save_ms 和 state_restore_ms。
4. 结果按前缀长度和模型大小进行聚合。

强成功标准：

1. KV 序列缓存也能正确工作。
2. KV 序列缓存的开销低于状态快照。
3. 前缀缓存管理器支持精确匹配、命中/未命中统计和 LRU 淘汰。
4. 最终报告包含 TTFT 加速曲线和资源分析。
