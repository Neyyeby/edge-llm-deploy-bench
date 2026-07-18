# Stage 5.7-B1 Strict Block Cache 数据面可行性

## 1. 结论

CPU-only 实验表明：当前 llama.cpp unified KV 下，不仅 full suffix resident 会破坏 bitwise strict invariance，**独立的纯 80-token Prefix Node resident 也会改变另一个 sequence 的 logits**。因此单 Context 多独立 Cache Entry 无法满足当前 max-logit-diff=0 合同。

公开 single-sequence state API 可把一个 80-token Prefix Node 导出到 host，并在全新、同模型同配置 Context 中恢复。S0 跨 Context 恢复与 R1 bitwise 相同。因此推荐数据面为：

> Externalized Prefix State Cache + Clean Execution Context

Destructive promotion 在单一共享 lineage 中可行，但不能安全保留任意 unrelated entries，适合作为受限方案而不是通用多 Entry Cache。

## 2. 本地 API 审查

本地 llama.cpp commit：`a121232`。所有下列接口均声明在公开头文件 `include/llama.h`。

| API | 范围 | 包含 KV | 单 sequence | 跨 Context | 位置区间 |
|---|---|---:|---:|---:|---:|
| `llama_state_get_size/get_data/set_data` | 整个 Context：logits、embedding、memory | 是 | 否 | 同配置可恢复 | 否 |
| `llama_state_seq_get_size/get_data/set_data` | 指定 seq_id 的 memory state | 是 | 是 | S0 证明同配置可恢复 | 否 |
| `*_seq_*_ext` | 同上，可选 partial/on-device flags | 是 | 是 | 取决于相容配置/存储 | 否 |
| `llama_state_seq_save/load_file` | 单 sequence 文件封装，另带 token list | 是 | 是 | 设计上可加载 | 否 |
| `llama_memory_seq_cp` | 同 Context 标签复制 | 不序列化 | 是 | 否 | 支持 `[p0,p1)` |
| `llama_memory_seq_rm` | 同 Context 标签/范围删除 | 不序列化 | 是 | 否 | 支持 `[p0,p1)` |

`llama_context::state_seq_write_data()` 调用 memory module 的 `state_write(seq_id)`；`llama_kv_cache::state_write()` 选择所有带该 seq_id 的 cells，写入 position、seq metadata 以及逐层 K/V tensor 数据。导入由 `state_read()` 恢复到指定 destination seq_id。

### 限制

- sequence-state API 没有 `p0/p1`，只能导出该 seq_id 当时的完整 state；
- 要导出 80-token node，必须先让该 sequence 本身只包含 `[0,80)`；
- 不能从完整 135-token Source blob 中选择性恢复 `[0,80)`；S1 因此不支持；
- sequence blob 本身不记录强 model fingerprint；sequence path 也不写完整 model identity；
- `state_read()` 会检查 memory stream 数、tensor 类型/row size、容量等内部兼容性；调用方仍必须保证相同模型、KV 类型、Context/stream 配置和 tokenizer 语义；
- `ON_DEVICE` state 与 context 内部 device buffer/storage 绑定，不适合作为一般跨 Context 持久 Cache；本轮 S0 使用 host buffer；
- whole-context snapshot 会包含无关 Context 状态，不适合作为单 Prefix Cache。

当前 API 适合构建进程内 externalized prefix-state cache 原型，但生产化需要显式 namespace/fingerprint、内存预算、state 格式版本、失败回退和恢复延迟度量。

## 3. B1 路径

- R9：独立 Source `[0,80)` resident，Target 直接构建；
- R10：unrelated `rag_llama_kv` full resident，Target 直接构建；
- R11：两个独立 Prefix Nodes resident，Target 直接构建；
- R12：完整 Source share 后截断 Source suffix，Source metadata 降级为 node；
- R13：另有 unrelated full entry 时执行 R12；
- R14：system→tool→rag 两次 destructive promotion；
- S0：Context A 导出 80-token node，Context B 导入并构建 Target suffix；
- S1：尝试从 full Source state 选择性恢复 range，API 不支持。

```mermaid
sequenceDiagram
  participant Cache as External State Cache
  participant A as Build Context A
  participant B as Clean Execution Context B
  A->>A: Canonical prefill [0,80)
  A->>Cache: llama_state_seq_get_data
  A-->>A: destroy/clear context
  Cache->>B: llama_state_seq_set_data
  B->>B: Canonical target suffix [80,end)
  B->>B: Query + Snapshot + Decode
```

## 4. CPU 结果矩阵

`ngl=99` 请求和显式 `ngl=0` 得到完全相同数值；前者因 CUDA 初始化失败也实际运行在 CPU。

| 比较 | Generated/First | Max abs | Mean abs | Strict |
|---|---:|---:|---:|---:|
| R1 vs R9 | false/false | 0.429042935 | 0.0742996039 | false |
| R1 vs R10 | true/true | 0.400864601 | 0.0635252123 | false |
| R1 vs R11 | true/true | 0.427327275 | 0.0699672313 | false |
| R1 vs R12 | true/true | 0 | 0 | true |
| R1 vs R13 | true/true | 0.400864601 | 0.0635252123 | false |
| R12 vs R13 | true/true | 0.400864601 | 0.0635252123 | false |
| Direct Rag vs R14 | true/true | 0 | 0 | true |
| R1 vs S0 | true/true | 0 | 0 | true |

R9 的 Top1 从 16 翻转为 18493。R10/R11/R13 尚未翻转 generated tokens，但 strict 合同要求 logits diff=0，因此仍失败。

## 5. Sequence/Position 不变量

- R12 的 source suffix remove 返回 true，降级后 Source pos=`[0,79]`；Target 完整构建成功；
- R13 的当前 Source suffix remove 返回 true，但 unrelated full entry 保留，strict 失败；
- R14 两次 suffix remove 均返回 true；最终 system node max=79、tool node max=79；
- tool/rag 实际 LCP=80，第二次 promotion 使用合法 Block 边界；
- R14 与干净 Context 中 direct Rag reference bitwise 相同；
- S0 导出/导入均为 984600 bytes，导入后 position=`[0,79]`。

## 6. 两个架构问题的回答

### 是否只需截断当前 Source？

不够。R12 证明在没有 unrelated resident entry 时截断当前 Source 可以恢复；R13 证明另一个 unrelated full entry 仍会导致非零 diff。更进一步，R9/R11 证明独立 prefix-only nodes 也会影响 strict 结果。

### 是否必须清除所有 full entries？

仅清除 full entries 仍不够；严格来说，Target 执行时必须避免所有独立 resident sequence 布局。共享同一 cell lineage 的 destructive chain（R14）可以成立，但任意多 Entry 并存不可行。

## 7. 数据面方案比较

| 方案 | Strict | 内存 | 性能 | 复杂度/限制 |
|---|---|---|---|---|
| 当前 single-context multi-entry | 否 | KV 常驻，较省 copy | lookup/copy 快 | 执行布局不 invariant |
| Exclusive destructive lineage | R12/R14 通过 | 只保留单 lineage | 无 host restore，但会破坏旧 full entry | 无法支持任意多独立 entry；复杂 rollback |
| Externalized state + clean context | S0 通过 | 80 tokens 本次约 984600 bytes host state | 每次需 serialize/restore；应 benchmark | namespace、版本、预算和恢复失败处理 |
| 放宽 logits strict | 可人为接受 | 不变 | 不变 | 违反当前合同，本阶段禁止 |

## 8. CUDA 状态与原生验证命令

日志明确显示：

```text
ggml_cuda_init: failed to initialize CUDA: unknown error
layer 0..24 assigned to device CPU
```

所以本报告所有动态结论均为 CPU-only，未声称 CUDA 验证完成。Jetson 原生终端命令：

```bash
cd /home/seeed/workspaces/edge-llm-deploy-bench
LOG_FILE=/tmp/stage57_b1_cuda.log NGL=99 \
  diagnostics/llama_cpp_block_share_probe/run.sh
grep -E 'ggml_cuda_init|assigned to device CUDA|\[B1 SUMMARY\]|S1_' \
  /tmp/stage57_b1_cuda.log
```

只有 CUDA 初始化成功且层实际分配至 CUDA，才算完成 CUDA 门禁。

## 9. 最终推荐

优先推进 **Externalized Prefix State Cache + Clean Execution Context** 的小型原型：

1. Cache 中保存 host sequence-state blob、tokens、namespace 和长度；
2. 每次请求使用无其他 resident sequence 的 clean execution context；
3. 导入完整 Block-boundary Prefix Node state，再 canonical prefill suffix；
4. 保持 strict logits=0 门禁；
5. 测量 state 大小、导出/导入延迟和 host memory budget；
6. 在 Jetson 原生 CUDA 环境复验后再决定是否进入生产实现。

不要继续当前 single-context multi-entry 数据面，也不要放宽 Correctness。Destructive promotion 可保留为对照或单 lineage fallback，但不推荐作为通用 Prefix Cache。
