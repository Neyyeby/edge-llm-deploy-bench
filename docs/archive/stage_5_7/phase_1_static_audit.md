# Stage 5.7 第一阶段静态审阅报告

## 1. 审阅结论

审阅对象为 Stage 5.7 第一批开发 prompt，以及当前分支 `feature/block-aligned-prefix-cache` 在提交 `112393b`（`feat: add block prefix index and canonical prefill plan`）上的代码。

结论：**Stage 5.7 的代码、测试定义、设计文档、CMake 注册、变更范围和本地提交要求，从静态证据看均已完成；本次没有发现阻断性或功能性缺陷。** 两个新增组件目前没有接入真实请求执行路径，符合本阶段边界，并且现有 Exact/Partial KV 生产代码相对指定基线 `2b380ab` 没有变化。

但本次审阅遵循“不要执行任何代码操作”的限制，没有运行配置、构建、单元测试、`--help`、Exact Smoke 或 Partial Smoke。因此，prompt 中的构建与动态回归结果只能记为 **本次未复验**。仅凭当前仓库内容，无法独立证明这些命令在开发时确实成功执行过。

综合判定：

- 静态实现完成度：通过。
- 变更范围与模块边界：通过。
- Git 分支、基线历史与提交状态：通过。
- 动态构建和回归：本次未执行，不能给出新的通过证明。
- 是否可以进入下一阶段：代码层面可以；若流程要求完整验收，应先在允许执行代码时补一次动态复验。

## 2. 审阅范围与方法

本次只进行了只读源码和 Git 元数据检查，并新增本报告；未运行任何项目二进制、脚本、CMake 配置、编译或测试命令。

检查范围包括：

- Stage 5.7 原始 prompt 的全部功能、禁止项、测试、文档、CMake 和 Git 要求；
- Block Prefix Index 的头文件与实现；
- Canonical Prefill Plan 的头文件与实现；
- `block_prefix_components_test` 的测试源码；
- `cpp/CMakeLists.txt`；
- `docs/block_aligned_prefix_cache_design.md`；
- 从基线 `2b380ab` 到当前 `HEAD` 的文件级差异；
- 当前分支、提交历史和工作区状态。

## 3. Git 与前置状态

| 检查项 | 当前证据 | 判定 |
|---|---|---|
| 当前分支 | `feature/block-aligned-prefix-cache` | 通过 |
| 指定基线 | `2b380ab` 位于当前分支历史 | 通过 |
| `.gitignore` 独立提交 | `ed1b75f chore: ignore sequence sharing probe outputs` | 通过 |
| Stage 5.7 本地提交 | `112393b feat: add block prefix index and canonical prefill plan` | 通过 |
| Stage 提交内容 | CMake、两个组件、单测、设计文档，共 7 个文件 | 通过 |
| 审阅开始时工作区 | 干净 | 通过 |

从 `2b380ab` 到 `HEAD` 的差异只包含 `.gitignore`、CMake、两个新增组件、测试和设计文档。未发现 prompts、diagnostics、third_party 或生产执行代码被修改。

## 4. Block Prefix Index 核对

实现位置：

- `cpp/prefix_cache_manager_bench/cache/block_prefix_index.h`
- `cpp/prefix_cache_manager_bench/cache/block_prefix_index.cpp`

逐项结果：

| Prompt 要求 | 静态证据 | 判定 |
|---|---|---|
| 固定 Block Size 划分 | 使用 `tokens.size() / block_size` 和 `% block_size` | 通过 |
| 仅索引完整 Block | 循环上限为 `full_block_count`，remainder 不生成 descriptor | 通过 |
| 确定性 64-bit Hash | 自实现 FNV-1a 64-bit，未使用 `std::hash` 或第三方库 | 通过 |
| 固定 root parent hash | Block 0 从常量 `kRootParentHash` 开始 | 通过 |
| 链式父 Hash | 后续 Block 使用前一 Block 的 `block_hash` | 通过 |
| Namespace 纳入 Hash | 先编码字符串长度和字节 | 通过 |
| Block Size 纳入 Hash | 以显式 32-bit 小端字节序编码 | 通过 |
| Token 和数量纳入 Hash | 每个 token 以及 block token count 均参与 Hash | 通过 |
| 跨进程稳定性设计 | 固定宽度整数、显式字节顺序、固定算法与常量 | 通过（静态） |
| 最长连续完整 Block 匹配 | 从 Block 0 顺序比较，首个不一致即停止 | 通过 |
| Hash 命中后二次 Token 校验 | `block_tokens_equal` 逐 Token 比较 | 通过 |
| Namespace/Block Size 不同返回 0 | 函数入口直接返回空 match | 通过 |
| 空输入/不足一个 Block 返回 0 | 可比较 Block 数为 0 | 通过 |
| 输出 blocks/tokens | `matched_tokens = matched_blocks * block_size` | 通过 |
| 不匹配 remainder、不做 Token LCP 补偿 | 匹配只遍历完整 Block descriptors | 通过 |
| 不操作 KV、seq_id、LRU 等 | 新增实现中无相关依赖或调用 | 通过 |

额外观察：`block_size <= 0` 会抛出异常；Token 范围二次比较前也检查了非空、起点和终点边界。这些防御不会扩大生产行为范围。

## 5. Canonical Prefill Plan 核对

实现位置：

- `cpp/prefix_cache_manager_bench/benchmark/canonical_prefill_plan.h`
- `cpp/prefix_cache_manager_bench/benchmark/canonical_prefill_plan.cpp`

逐项结果：

| Prompt 要求 | 静态证据 | 判定 |
|---|---|---|
| 每个完整 Block 独立 Segment | 每个 `block_index` 创建一个长度为 `block_size` 的 segment | 通过 |
| remainder 独立 Segment | 仅在余数大于 0 时追加最后一个 segment | 通过 |
| 完整 Block 标记 | `is_full_block=true`、`cacheable=true`、有效 block index | 通过 |
| remainder 标记 | `false`、`false`、`block_index=-1` | 通过 |
| `prefix_tokens=0` | 生成合法空计划 | 通过 |
| 非法 Block Size | `block_size <= 0` 抛出异常 | 通过 |
| 非法 Prefix 长度 | 额外拒绝负数 | 通过 |
| 连续、无重叠、无遗漏 | 独立 validator 检查 expected begin 和最终覆盖终点 | 通过 |
| 无空 Segment | validator 要求 `token_end > token_begin` | 通过 |
| 元数据与标记一致 | validator 检查计数、长度、索引和 cacheable/full 标记 | 通过 |
| 仅规划、不执行 KV/Decode | 实现只处理整数范围和 vector | 通过 |

## 6. 单元测试覆盖核对

测试位置：`cpp/prefix_cache_manager_bench/tests/block_prefix_components_test.cpp`。

测试不使用 GTest，不加载 GGUF，不初始化 llama runtime 或 CUDA，失败时通过异常进入非零退出路径，成功时输出累计 deterministic checks 摘要。

静态可见的覆盖包括：

- 空 Token、短 Prefix、恰好一个 Block、整数倍、含 remainder；
- 相同输入 Hash 一致；Namespace 和 Block Size 改变 Hash；
- 第一 Block 变化向后传播；后续 Block 变化不影响前面 Hash；
- 人工伪造相同 Hash 后仍由 Token 二次校验拒绝；
- 第一个不同 Block 停止匹配；
- 实际 LCP=80 在 B=16/32/64/128 下分别得到 80/64/64/0；
- Namespace、Block Size、第一个 Block、第三个 Block和 remainder 差异；
- Canonical Plan 的 N=0、16、32、64、80、135、241；
- B=0、B<0、负 prefix，以及 coverage validator 失败路径；
- Segment 连续性、覆盖、非空、完整 Block 长度和 cacheable 标记。

结论：prompt 明列的测试场景均有对应源码覆盖。**测试是否实际编译并通过，本次未执行，未复验。**

## 7. CMake 与生产路径隔离

`cpp/CMakeLists.txt` 使用项目既有 C++17 标准：

- 两个生产源文件已加入原有 `prefix_cache_manager_bench` target；
- 新增 `block_prefix_components_test` target；
- 测试 target 只编译测试及两个纯组件源码；
- 测试 target 仅添加 llama/ggml 头文件目录，没有链接 llama、ggml 或 CUDA 库；
- 未新增第二套 CMake 工程，未启用 `-Werror`，未更改原 benchmark target 名称。

生产路径搜索显示，新类型和函数除自身实现外只被测试引用；`PrefixCacheManager`、`WorkloadRunner` 和 `main.cpp` 没有调用它们。因此“编入以供后续接入”与“本轮不接入真实请求执行”同时成立。

## 8. 设计文档核对

已有 `docs/block_aligned_prefix_cache_design.md`，包含 prompt 要求的十类内容：

1. 不延续固定 80-token Node 的原因；
2. llama.cpp API 能力边界；
3. 逻辑 Block Index 与 sequence-backed KV 的定位；
4. 与 vLLM Physical Block Pool 的区别；
5. Block Hash Chain 的输入和序列化规则；
6. 完整 Block 与 remainder 规则；
7. Canonical Prefill Plan；
8. Hash 后 Token 二次校验；
9. 当前尚未接入真实 KV 复用；
10. 后续五步接入顺序。

判定：通过。

## 9. 禁止项与变更范围核对

以 `2b380ab` 为基线进行文件级比较，以下路径没有差异：

- `diagnostics/`
- `prompts/`
- `third_party/`
- `cpp/prefix_cache_manager_bench/main.cpp`
- `cpp/prefix_cache_manager_bench/cache/prefix_cache_manager.*`
- `cpp/prefix_cache_manager_bench/benchmark/workload_runner.*`
- `cpp/prefix_cache_manager_bench/runtime/`
- `cpp/prefix_cache_manager_bench/common/`

新增组件中也没有 `llama_decode`、`llama_memory_seq_cp`、seq_id、KV、CSV、LRU、Admission 或 Eviction 操作。没有新增 CLI、Radix Tree、PagedAttention、物理 KV Block Pool 或第三方 Hash 依赖。

判定：变更范围符合 prompt，现有 Exact/Partial KV 路径在源码级保持不变。

## 10. 动态验收缺口

下列 prompt 命令在本次审阅中均未执行：

- CMake configure；
- `block_prefix_components_test` 构建与运行；
- `prefix_cache_manager_bench` 构建与 `--help`；
- Exact Smoke；
- Partial Smoke。

因此，本报告不新增以下动态声明：

- 当前环境构建成功；
- 单元测试运行通过；
- Exact 统计仍为 Full/Partial/Miss=`3/2/1`、eviction=1、`all_match=true`；
- Partial 统计仍为 `2/3/1`、eviction=2、指定 match 序列和 mismatch token；
- CLI、CSV Header、Context、Sequence ID、Generated Token 的运行结果完全不变。

已有 `docs/refactor/refactor_baseline.md` 记录了基线结果，但它不是对当前 `112393b` 的本次动态复验。静态上，相关生产源文件完全未变，所以出现行为变化的直接代码风险很低；这属于静态推断，不替代运行证据。

## 11. 风险与建议

未发现需要立即修改代码的问题。当前仅有一个流程性风险：完整 prompt 包含构建和回归验收，而本次受限于“不执行任何代码”，无法独立闭环该部分证据。

建议在后续获得执行许可后，按 prompt 原顺序补做一次：单测 target、benchmark target、`--help`、Exact Smoke、Partial Smoke，并将结果另存为第二阶段动态验收文档。在此之前，不需要改动当前 Stage 5.7 实现。

## 12. 最终判定

**当前项目已经完成 prompt 要求的 Stage 5.7 第一批开发内容，静态审阅通过；动态构建与回归状态在本次审阅中未复验。**

本报告所在文件夹应保持 Git 未跟踪状态，不纳入提交。
