# Prefix Cache Benchmark 重构基线

## Git 与构建

- 基线分支：`feature/materialized-prefix-node`
- 诊断检查点：`55155e0925d4e3dd642e837c0aaadc5db994a638` (`wip: isolate partial KV prefill shape behavior`)
- 重构分支：`refactor/prefix-cache-bench-modularization`，直接从上述检查点创建。
- 重构前仅有未跟踪诊断输出 `diagnostics/llama_cpp_seq_share_probe/outputs/canonical_node_80/`；未纳入提交。

重构前和重构后均执行：

```bash
cmake -S cpp -B build_runtime
cmake --build build_runtime --target prefix_cache_manager_bench -j2
./build_runtime/prefix_cache_manager_bench --help
```

构建均成功。沙箱中 CUDA 初始化报告不可用，llama.cpp 自动回退 CPU；离散行为比较使用同一环境和命令。

## Exact Cache Smoke

```bash
./build_runtime/prefix_cache_manager_bench \
  --model /home/seeed/models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --ctx 4096 --batch 1024 --ubatch 512 --ngl 99 --threads 4 \
  --max-cache-entries 2 --max-cache-tokens 2048 \
  --worker-safety-tokens 128 --n-predict 4 \
  --workload-mode smoke \
  --csv-out /tmp/prefix_cache_exact_before.csv \
  --case-name refactor_exact_baseline --repeat-id 0
```

- CSV/log：`/tmp/prefix_cache_exact_before.csv`（重构前）、`/tmp/prefix_cache_exact_after.csv` 和 `/tmp/prefix_cache_exact_after.log`（重构后）。
- 请求数/CSV 数据行：6/6。
- 请求顺序：`prefix_A, prefix_B, prefix_A, prefix_C, prefix_B, prefix_A`。
- lookup：`miss, partial_hit, full_hit, partial_hit, full_hit, full_hit`。
- eviction count per request：`0,0,0,1,0,0`；总计 1。
- prompt/query token 数、matched/unmatched token 数及生成 token 数在前后 CSV 中一致；每条 baseline/cached 均生成 4 token。
- 每请求 match 均为 1；`all_match=true`。

## Partial KV Smoke

```bash
./build_runtime/prefix_cache_manager_bench \
  --model /home/seeed/models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --ctx 4096 --batch 1024 --ubatch 512 --ngl 99 --threads 4 \
  --max-cache-entries 2 --max-cache-tokens 2048 \
  --worker-safety-tokens 128 --n-predict 4 \
  --workload-mode semantic \
  --semantic-prefix-manifest prompts/semantic_cache/prefix_manifest.tsv \
  --semantic-query-manifest prompts/semantic_cache/query_manifest.tsv \
  --semantic-request-trace prompts/semantic_cache/request_trace_partial_kv_smoke.tsv \
  --csv-out /tmp/prefix_cache_partial_before.csv \
  --case-name refactor_partial_baseline --repeat-id 0
```

- CSV/log：`/tmp/prefix_cache_partial_before.csv`、`/tmp/prefix_cache_partial_before.log`、`/tmp/prefix_cache_partial_after.csv`、`/tmp/prefix_cache_partial_after.log`。
- 退出码：2（预期已知 mismatch）。
- 请求数/CSV 数据行：6/6。
- 请求顺序：`system_general/query_summary, tool_device_ops/query_tool_plan, tool_device_ops/query_debug, rag_llama_kv/query_rag, rag_llama_kv/query_summary, system_general/query_debug`。
- lookup：`miss, partial_hit, full_hit, partial_hit, full_hit, partial_hit`。
- eviction count per request：`0,0,0,1,0,1`；总计 2。
- match：`1,0,0,1,1,1`；`all_match=false`。
- 代表性 mismatch token ID 前后保持：step 2 首 token `baseline=18493, cached=16`；step 3 首 token `baseline=86119, cached=16`。

## CSV/CLI 冻结结果

CSV header（重构前后逐字节一致）：

```text
case_name,repeat_id,step,workload_mode,workload_seed,n_ctx,n_batch,n_ubatch,max_cache_entries,requested_max_cache_tokens,effective_max_cache_tokens,worker_headroom_tokens,prefix_name,prefix_type,prefix_source,prefix_len,query_tokens,query_name,query_source,n_predict,hit,miss,any_reuse,full_hit,partial_hit,complete_miss,lookup_match_type,applied_match_type,partial_reuse_applied,partial_promoted,admitted,admission_rejected,fallback_to_uncached,evicted,evicted_count,evicted_tokens,evicted_hash,first_evicted_seq_id,cache_seq_id,worker_seq_id,source_cache_seq_id,target_cache_seq_id,matched_prefix_tokens,unmatched_prefix_tokens,prefix_reuse_ratio,prefix_build_ms,fallback_prefix_eval_ms,partial_source_copy_ms,unmatched_prefix_eval_ms,seq_copy_ms,query_eval_ms,effective_prefill_ms,request_prefill_ms,worker_remove_ms,baseline_prompt_eval_ms,baseline_ttft_ms,baseline_tpot_ms,cached_ttft_ms,cached_tpot_ms,ttft_speedup,effective_prefill_speedup,request_prefill_speedup,cached_tokens_before,cached_tokens_after,peak_cached_tokens,cache_budget_utilization,worker_remove_ok,worker_pos_max_after_copy,cache_pos_max_after_worker_remove,match,common_prefix_tokens,baseline_generated_tokens,cached_generated_tokens
```

`--help` 的 Usage、参数名称、顺序和说明保持不变。CSV header 使用 `cmp`，其余离散 CSV 列使用 `diff` 比较；差异仅允许且仅观察到计时字段的设备噪声。

## 独立 Probe

为避免覆盖已跟踪诊断日志，使用脚本已有环境接口将日志定向到 `/tmp`，并复用仓库中现有诊断 build 做增量构建：

```bash
BUILD_DIR=/home/seeed/workspaces/edge-llm-deploy-bench/diagnostics/llama_cpp_seq_share_probe/build \
LOG_FILE=/tmp/llama_cpp_seq_share_probe_after.log \
bash diagnostics/llama_cpp_seq_share_probe/run.sh
bash diagnostics/llama_cpp_seq_share_probe/extract_summary.sh \
  /tmp/llama_cpp_seq_share_probe_after.log
```

Probe 原始退出码为 2（诊断脚本按设计归一为 0），结果继续复现 `source_prefix_batch_shape_changes_shared_kv_output`。要求的检查均成立：

```text
R1_vs_R2A_tokens_match  = true
R2_vs_R3_tokens_match   = true
```

## 第二批 Runtime/Sampler 抽取回归

第二批重构前 HEAD 为 `cd283ee`。重构前后再次执行本文相同的 configure、build、`--help`、Exact Smoke 和 Partial KV Smoke 命令，产物分别记录在 `/tmp/prefix_cache_{exact,partial}_batch2_{before,after}.{csv,log}`。

比较结果：

- `--help` 使用 `cmp` 比较完全一致；CSV header 逐字节一致。
- Exact/Partial 均为 6 个请求和 6 个 CSV 数据行。
- Exact lookup、eviction、match 和 `all_match=true` 与第一批一致。
- Partial match 仍为 `true,false,false,true,true,true`，`all_match=false`。
- Partial step 2/3 首 token mismatch 仍为 `18493→16` 和 `86119→16`。
- CSV 中 workload 顺序、prefix/query token 数、match 类型、cache/worker/source/target sequence ID、matched/unmatched token 数、`worker_pos_max_after_copy`、`cache_pos_max_after_worker_remove`、生成 token 数全部一致。
- Context 输出中的 `actual_n_ctx=4096`、`actual_n_ctx_seq=4096`、`actual_n_seq_max=3`、required capacity 和 `require_unified=1` 全部一致。
- 差异仅为模型加载、prefill、copy、decode 等计时噪声。

## 第三批 PrefixCacheManager 抽取回归

- 重构前 HEAD：`83289cd`；本批提交标题：`refactor: extract prefix cache manager`。
- 构建命令保持为 `cmake -S cpp -B build_runtime` 和 `cmake --build build_runtime --target prefix_cache_manager_bench -j2`。
- 重构前后使用同一 Exact/Partial 命令，产物为 `/tmp/prefix_cache_{exact,partial}_batch3_{before,after}.{csv,log}`。
- `--help`、CSV header 均字节级一致；两组均为 6 个请求和 6 个 CSV 数据行。
- Exact 仍为 Full/Partial/Miss=`3/2/1`、eviction=1、全部 match、`all_match=true`。
- Partial 仍为 Full/Partial/Miss=`2/3/1`、eviction=2、match=`true,false,false,true,true,true`、`all_match=false`，mismatch ID 保持 `18493→16` 和 `86119→16`。
- Cache sequence ID、eviction hash/order、cached/peak token、admission/fallback、matched/unmatched token、Context/position 和生成 token 数全部一致；仅计时字段波动。
- 每个请求完成后运行轻量 Cache 不变量检查，entry/token 上限、occupancy 求和、active/free sequence ID 唯一性与池完整性均通过；source protection、rollback 和 LRU/eviction 逻辑为原样移动，并由离散回归确认顺序未变。
- `main.cpp` 从 2411 行缩短到 1724 行。

## 第四批 Workload/Planner/Runner 抽取回归

- 重构前 HEAD：`d1a0145`；本批提交标题：`refactor: extract workload runner and slim benchmark entrypoint`。
- `main.cpp` 从 1724 行缩短到 65 行，只保留解析、对象组装、启动和错误出口。
- configure/build、`--help`、Exact、Partial 使用既有命令；`--help` 和 CSV header 字节级一致。
- Exact 仍为 6 请求、Full/Partial/Miss=`3/2/1`、eviction=1、全 match、`all_match=true`。
- Partial 仍为 6 请求、Full/Partial/Miss=`2/3/1`、eviction=2、match=`true,false,false,true,true,true`、`all_match=false`，ID 保持 `18493→16`、`86119→16`。
- Request 顺序、sequence ID、cached/peak token、admission/fallback/promotion、Context capacity、prompt/query/matched/unmatched token 和生成 token 数全部一致，仅计时字段波动。
- Semantic 最小回归通过：用进程替换提供 `system_general/query_summary` 单请求 trace，CSV 1 行且 `all_match=true`，未修改正式 prompts。
- 错误路径均在请求执行前以退出码 1 失败且不崩溃：缺失 manifest、缺失 trace、未知 prefix 引用、`max_cache_entries=0`、`max_cache_tokens=-1`、`n_ctx=256` 容量不足；错误字符串分别保持现有语义。
- 独立 Probe 继续得到 `R1_vs_R2A_tokens_match=true`、`R2_vs_R3_tokens_match=true`、`all_expected_matches=false`，诊断仍为 `source_prefix_batch_shape_changes_shared_kv_output`。
