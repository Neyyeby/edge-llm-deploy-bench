# Prefix Cache Benchmark 模块清点

## 构建与入口

- CMake 根：`cpp/CMakeLists.txt`，C++17。
- Target / 可执行文件：`prefix_cache_manager_bench` / `build_runtime/prefix_cache_manager_bench`。
- 构建：`cmake -S cpp -B build_runtime`，然后 `cmake --build build_runtime --target prefix_cache_manager_bench -j2`。
- 批量运行入口：`scripts/run_prefix_cache_manager_benchmark.sh`（smoke/synthetic）和 `scripts/run_semantic_prefix_cache_benchmark.sh`（semantic）。

## 重构前 main.cpp 清点

`main.cpp` 重构前为 3730 行。主要类型及职责如下：

- `Config`：CLI 默认值、路径、Context、Cache 和 Workload 配置；本轮移至 `common/config.h`。
- `EvalStats`、`DecodeResult`、`RunResult`：prefill/decode 结果；本轮移至 `common/types.h`。
- `PrefixType`、`PrefixWorkloadItem`、`QueryWorkloadItem`、`RequestWorkloadItem`、`SemanticWorkload`：工作负载数据；本轮移至 `common/types.h`。
- `CacheBudgetPlan`：token budget 计算结果；本轮移至 `common/types.h`，计算算法仍留在 main。
- `ContextCapacityPlan`：Context 容量规划数据；第二批移至 `common/types.h`，规划算法仍留在 main。
- `PrefixCacheEntry`、`EvictedCacheRecord`、`PrefixMatchResult`、`PrefixInsertReservation`：Cache 算法内部数据；当前留在 main，未来属于 PrefixCacheManager。
- `PrefixCacheStats`、`PrefixMatchType`、`CachedRequestResult`：Cache/请求结果的跨模块数据；本轮移至 `common/types.h`。
- `PrefixCacheManager`：lookup、LRU、admission、token budget、promotion、eviction 和 KV sequence 生命周期；本轮不改，未来独立为 PrefixCacheManager 模块。

主要函数及建议归属：

- `print_help`、`parse_args`：CLI 输出、解析与校验；已移至 `common/config.cpp`。
- `read_text_file`、`trim_copy`、`read_tsv_rows`：输入读取；未来属于 WorkloadLoader。
- `tokenize`、`token_to_piece`、`eval_tokens`、Context/Model/Backend 生命周期与 KV sequence 原语：第二批已移至 `runtime/llama_runtime_adapter.{h,cpp}`。
- `hash_tokens`、`slice_prefix`、`slice_token_suffix`、`make_prefix_item`：工作负载 token 构造；未来属于 WorkloadLoader。
- `load_semantic_workload`、`build_*_workload`、`build_*_request_sequence`、`wrap_prefix_sequence_as_requests`：工作负载构造；未来属于 WorkloadRunner/Loader。
- `decode_greedy`：decode loop 和 EOG/计时业务语义仍在 main；greedy sampler 生命周期、sample、accept 已移至 `runtime/sampler.{h,cpp}`。
- `make_cache_budget_plan`、`validate_workload_batch_capacity`、`make_context_capacity_plan`：容量规划仍在 main；读取真实 Context 容量、校验与原格式输出已移至 Runtime Adapter。
- `common_prefix_length`、`run_cached_request` 以及 `PrefixCacheManager` 方法：Prefix 查找、KV 复用、promotion、admission/eviction；未来属于 PrefixCacheManager，本轮保持算法原样。
- `run_split_seq_baseline`：每请求基线 Context 路径；未来属于 WorkloadRunner/Runtime。
- `tokens_equal`、`print_token_mismatch`：正确性诊断；当前保留 main，未来可归 WorkloadRunner diagnostics。
- `Timer`、`prefix_type_to_string`、`prefix_match_type_to_string`、`common_prefix_len`、`safe_div`、`csv_escape`、`print_workload_summary`、`print_request_result`、`append_csv_request`、最终汇总输出：已移至 `benchmark/metrics.cpp`。

## 核心调用链

1. `parse_args` 解析并校验参数。
2. `llama_backend_init`、加载 model/vocab，按配置构造 workload。
3. 打印 workload，计算 token/context capacity，并创建 unified cached Context。
4. 每个 request 先运行 `run_split_seq_baseline`。
5. `run_cached_request` 调用 Cache lookup，分为 complete miss、partial hit 或 full hit。
6. Miss 构建 Prefix；Partial 复制共享 KV 并 prefill suffix，再 promotion；Full hit 直接复制缓存 Prefix 到 worker。
7. 对 worker 计算 query，并用现有 greedy decode；清理 worker sequence。
8. 比较 baseline/cached token，打印请求指标并追加 CSV。
9. 输出 Cache/Metrics summary 和最终 `all_match`。

## `cpp/llama_runtime` 复用判断

可复用方向仍是 RAII、tokenize、token-to-piece、EOG 和基础 eval/decode 的概念与接口形状，但不能直接链接其实现：已有 Runtime 使用单 sequence、`n_batch=n_ctx`、基于 Context 状态决定 `add_special`，且包含 top-k/top-p/temperature 分支；本 benchmark 必须保持显式 `add_special`、独立 `n_batch/n_ubatch`、unified multi-sequence KV 和现有日志。第二批因此建立了小型 Benchmark Adapter，没有修改或复制已有大型 Runtime。

## 本轮实际修改文件

- `cpp/CMakeLists.txt`
- `cpp/prefix_cache_manager_bench/main.cpp`
- `cpp/prefix_cache_manager_bench/common/config.h`
- `cpp/prefix_cache_manager_bench/common/config.cpp`
- `cpp/prefix_cache_manager_bench/common/types.h`
- `cpp/prefix_cache_manager_bench/benchmark/metrics.h`
- `cpp/prefix_cache_manager_bench/benchmark/metrics.cpp`
- `cpp/prefix_cache_manager_bench/runtime/llama_runtime_adapter.h`
- `cpp/prefix_cache_manager_bench/runtime/llama_runtime_adapter.cpp`
- `cpp/prefix_cache_manager_bench/runtime/sampler.h`
- `cpp/prefix_cache_manager_bench/runtime/sampler.cpp`
- `cpp/prefix_cache_manager_bench/cache/prefix_cache_manager.h`
- `cpp/prefix_cache_manager_bench/cache/prefix_cache_manager.cpp`
- `docs/refactor/prefix_cache_bench_inventory.md`
- `docs/refactor/refactor_baseline.md`

## 第三批 Cache 模块边界

`cache/prefix_cache_manager.{h,cpp}` 现在集中定义 `PrefixCacheEntry`、eviction/reservation/match 数据、LCP helper 和 `PrefixCacheManager`。Manager 对外接口覆盖：`find_longest_match`、`begin_request`、hit/miss 统计、`reserve_entry`、`update_after_build`、`rollback_insert`、容量/统计查询、debug dump 和每请求不变量校验。

当前 Cache 调用链保持为：main 调用 lookup → Manager 依据 entry/token budget 和 source protection 规划并提交 eviction → reservation 分配原 sequence ID → main 通过 Runtime Adapter 清理/复制 KV 并构建 prefix → 成功时 `update_after_build` commit/promotion，异常时 main 清理目标 sequence 后调用 `rollback_insert`。Cache 只持有元数据与策略，不创建或销毁 Backend、Model、Context，也不绕过 Runtime Adapter 调用 llama.cpp。

第三批结束时仍保留在 main 的上述 workload、capacity 和请求编排职责，已在第四批分别移入最终 benchmark 模块。

## 第四批最终模块结构

- `common/`：Config 和跨模块纯数据类型。
- `runtime/`：llama.cpp 生命周期、Context、tokenize/batch/KV API 和 greedy sampler。
- `cache/`：PrefixCacheManager、LCP/LRU、budget、admission、eviction、promotion/rollback 元数据策略。
- `benchmark/workload_loader.*`：文件/TSV、manifest/trace 校验、smoke/synthetic/semantic workload 构建；tokenizer 由入口以回调注入，Loader 不依赖 Runtime 或持有 Model。
- `benchmark/capacity_planner.*`：原 worker/cache token 公式、batch 校验、capacity plan 和原格式报告。
- `benchmark/workload_runner.*`：Baseline/Cached、Miss/Partial/Full、KV build/query/decode、正确性、CSV 和最终 summary 编排。
- `benchmark/metrics.*`：Timer、请求/CSV/Summary 输出。
- `main.cpp`：Config、Runtime、Workload、Capacity Plan、Cache 和 Runner 的对象组装及状态码出口。

最终调用链为：`main → Config → WorkloadLoader → CapacityPlanner → Runtime → PrefixCacheManager → WorkloadRunner → Metrics`。Runner 只通过 PrefixCacheManager 获取策略决策，并只通过 Runtime Adapter 执行 llama.cpp 操作；Metrics 不依赖 Runner，Loader/Planner 不依赖 Cache。
