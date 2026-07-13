#!/usr/bin/env python3

from pathlib import Path
from textwrap import dedent
import random


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = PROJECT_ROOT / "prompts" / "semantic_cache"

PREFIX_DIR = OUTPUT_ROOT / "prefixes"
QUERY_DIR = OUTPUT_ROOT / "queries"

PREFIX_MANIFEST = OUTPUT_ROOT / "prefix_manifest.tsv"
QUERY_MANIFEST = OUTPUT_ROOT / "query_manifest.tsv"
REQUEST_TRACE = OUTPUT_ROOT / "request_trace.tsv"

TRACE_SEED = 20260713


COMMON_SYSTEM = dedent(
    """
    你是部署在资源受限边缘设备上的本地人工智能助手。
    回答必须基于所提供的上下文，不得虚构不存在的运行结果。
    涉及性能、内存和正确性时，需要明确区分事实、推断和建议。
    输出应优先给出问题根因、关键数据、可执行步骤和验收标准。
    当前设备为 Jetson Orin Nano，推理后端为 llama.cpp CUDA。
    """
).strip()


PREFIXES = {
    "system_general": (
        "system_prompt",
        COMMON_SYSTEM
        + "\n\n"
        + dedent(
            """
            当前任务是通用端侧推理咨询。需要关注统一内存、模型量化、
            Prefill 延迟、Decode 延迟、TTFT、TPOT、功耗和温度。
            对于尚未实际运行的实验，不得提前声明性能提升。
            """
        ).strip(),
    ),

    "tool_device_ops": (
        "tool_schema",
        COMMON_SYSTEM
        + "\n\n"
        + dedent(
            """
            当前助手允许调用以下本地设备工具：

            tool: read_device_stats
            input:
              interval_ms: integer
              duration_s: integer
            output:
              gpu_utilization
              memory_used_mb
              power_mw
              temperature_c

            tool: run_runtime_benchmark
            input:
              model_path: string
              context_size: integer
              n_predict: integer
              gpu_layers: integer
            output:
              prompt_eval_ms
              ttft_ms
              tpot_ms
              generated_tokens

            tool: clear_runtime_cache
            input:
              cache_type: prefix_cache | model_cache
            output:
              success
              released_tokens

            工具调用前必须检查参数范围。设备状态读取失败时不能继续假设
            GPU、内存和功耗处于正常状态。
            """
        ).strip(),
    ),

    "fewshot_runtime_debug": (
        "fewshot_examples",
        COMMON_SYSTEM
        + "\n\n"
        + dedent(
            """
            以下是端侧 Runtime 故障分析示例。

            示例一：
            输入日志：
            decode: failed to find a memory slot
            actual_n_ctx_seq=256
            required_worker_seq=848

            标准分析：
            该错误属于单 sequence 上下文容量不足，不是普通 cache miss。
            应增大总 context、减少 n_seq_max，或缩短最大请求长度。
            LRU 淘汰无法扩大单 sequence 容量。

            示例二：
            输入结果：
            baseline_ttft=90ms
            cached_ttft=94ms
            hit_rate=0.08

            标准分析：
            低命中率导致 prefix build、KV copy 和 eviction 开销超过命中收益，
            属于 cache thrashing。不能仅引用 hit-only speedup 判断整体收益。

            示例三：
            输入结果：
            all_match=false

            标准分析：
            性能数据无效。必须先定位 token position、seq copy 范围、
            worker cleanup 或 sampler 状态差异，再继续性能对比。
            """
        ).strip(),
    ),

    "rag_llama_kv": (
        "rag_document",
        COMMON_SYSTEM
        + "\n\n"
        + dedent(
            """
            检索文档：llama.cpp KV Sequence Memory

            llama.cpp 通过 sequence id 区分同一 context 中的不同逻辑序列。
            一个 token position 可以关联一个或多个 sequence id。
            llama_memory_seq_cp 可以将源 sequence 在指定位置区间的状态
            复制或共享到目标 sequence，随后目标 sequence 可以从 prefix
            末尾继续写入 query 和生成 token。

            cache sequence 只保存可复用 prefix。worker sequence 服务单次请求。
            请求开始前清理 worker，将 cache sequence 复制到 worker，
            在 prefix_len 位置继续 Prefill query，完成 Decode 后只清理 worker。
            淘汰 cache entry 时必须同时删除逻辑 metadata 和真实 KV 状态。

            正确性验证不应只比较最终文本，而应比较完整 generated token sequence。
            """
        ).strip(),
    ),

    "rag_jetson_capacity": (
        "rag_document",
        COMMON_SYSTEM
        + "\n\n"
        + dedent(
            """
            检索文档：Jetson 端侧 KV 容量规划

            Jetson Orin Nano 使用统一内存。模型权重、CUDA buffer、KV cache、
            CUDA graph 和操作系统共同占用有限内存。多个 sequence 会共享同一个
            llama context 的 KV memory pool。

            容量管理至少需要考虑两个维度：

            第一，单 sequence 容量必须能够容纳最长完整请求：
            prefix tokens + query tokens + generated tokens + safety margin。

            第二，多个常驻 cache entry 的 token 总量不能超过缓存预算。
            因此 max_cache_entries 不能替代 max_cache_tokens。

            admission control 用于拒绝超过单 entry 缓存预算的超长 prefix；
            token-aware LRU 用于在多个合法 entry 之间释放总 token 容量。
            """
        ).strip(),
    ),

    "conversation_runtime_history": (
        "conversation_history",
        COMMON_SYSTEM
        + "\n\n"
        + dedent(
            """
            历史对话：

            用户：为什么缓存条目增加后出现 memory slot 错误？
            助手：因为多个 sequence 共享 KV pool，同时单 sequence 容量也会受到
            n_ctx 和 n_seq_max 的影响。

            用户：把 context 从 4096 提高到 16384 后为什么能运行？
            助手：更大的总 context 提高了每个 sequence 的有效容量，也提供了更多
            全局 KV slot，但这并不能替代 token-aware cache budget。

            用户：端侧默认保留多少 cache entry 合适？
            助手：应根据热点集合、prefix 长度和可用 context 实测。3～4 个 entry
            可以作为低资源默认值，8 个 entry 可作为性能配置，但不能硬编码为
            所有场景的普遍结论。
            """
        ).strip(),
    ),

    "code_prefix_cache_manager": (
        "code_context",
        COMMON_SYSTEM
        + "\n\n"
        + dedent(
            """
            代码上下文：PrefixCacheManager

            class PrefixCacheManager {
            public:
                PrefixAccessResult access_or_insert(
                    const std::string & prefix_hash,
                    int prefix_len
                );

                void update_after_build(
                    const std::string & prefix_hash,
                    double build_ms,
                    llama_pos cache_pos_max
                );

                void rollback_insert(
                    const std::string & prefix_hash
                );

            private:
                EvictedCacheRecord evict_lru();

                int max_cache_entries_;
                int64_t max_cache_tokens_;
                int64_t cached_tokens_;

                std::unordered_map<
                    std::string,
                    PrefixCacheEntry
                > entries_;

                std::vector<llama_seq_id>
                    free_cache_seq_ids_;
            };

            access_or_insert 需要同时检查 entry 数量和 token 总量。
            prefix KV 成功构建后才能把 entry 标记为 ready。
            构建失败时必须回滚 metadata、token accounting 和 seq id。
            """
        ).strip(),
    ),

    "code_benchmark_summary": (
        "code_context",
        COMMON_SYSTEM
        + "\n\n"
        + dedent(
            """
            代码上下文：Benchmark Summary

            workload_ttft_speedup =
                sum(baseline_ttft_ms)
                /
                sum(cached_ttft_ms)

            hit_ttft_speedup 只统计 cache hit 请求。
            miss_overhead_pct 用于衡量 miss 路径相对 baseline 的额外开销。
            fallback_overhead_pct 用于衡量 admission reject 后 uncached fallback
            相对 baseline 的额外开销。

            mean(baseline_i / cached_i) 不能直接作为 workload 级整体 speedup，
            因为少量高倍率 hit 会放大算术平均值。
            """
        ).strip(),
    ),
}


QUERIES = {
    "query_summary": dedent(
        """
        请总结当前上下文中的核心约束，并给出三条最重要的执行建议。
        """
    ).strip(),

    "query_tool_plan": dedent(
        """
        请给出一次安全的设备性能测试步骤，并说明应采集哪些指标。
        """
    ).strip(),

    "query_debug": dedent(
        """
        请判断当前问题最可能属于容量、正确性还是性能问题，并给出排查顺序。
        """
    ).strip(),

    "query_rag": dedent(
        """
        请依据检索文档解释这一机制的工作原理、限制和工程意义。
        """
    ).strip(),

    "query_next_action": dedent(
        """
        请根据历史对话判断下一步最合理的开发任务，并说明为什么。
        """
    ).strip(),

    "query_code_review": dedent(
        """
        请审查这段代码设计，指出关键不变量、潜在故障路径和测试重点。
        """
    ).strip(),
}


# 总计 48 个请求。
TRACE_COUNTS = {
    "system_general": 12,
    "tool_device_ops": 10,
    "rag_llama_kv": 8,
    "rag_jetson_capacity": 6,
    "fewshot_runtime_debug": 4,
    "code_prefix_cache_manager": 4,
    "code_benchmark_summary": 2,
    "conversation_runtime_history": 2,
}


PREFIX_QUERY_CHOICES = {
    "system_general": [
        "query_summary",
        "query_debug",
        "query_next_action",
    ],

    "tool_device_ops": [
        "query_tool_plan",
        "query_debug",
        "query_summary",
    ],

    "fewshot_runtime_debug": [
        "query_debug",
        "query_summary",
    ],

    "rag_llama_kv": [
        "query_rag",
        "query_summary",
        "query_debug",
    ],

    "rag_jetson_capacity": [
        "query_rag",
        "query_summary",
        "query_next_action",
    ],

    "conversation_runtime_history": [
        "query_next_action",
        "query_summary",
    ],

    "code_prefix_cache_manager": [
        "query_code_review",
        "query_debug",
        "query_next_action",
    ],

    "code_benchmark_summary": [
        "query_code_review",
        "query_summary",
    ],
}


def write_text(path: Path, content: str) -> None:
    path.write_text(content.rstrip() + "\n", encoding="utf-8")


def main() -> None:
    PREFIX_DIR.mkdir(parents=True, exist_ok=True)
    QUERY_DIR.mkdir(parents=True, exist_ok=True)

    prefix_manifest_lines = [
        "# prefix_id\tprefix_type\tsource_file"
    ]

    for prefix_id, (prefix_type, content) in PREFIXES.items():
        relative_path = (
            Path("prompts")
            / "semantic_cache"
            / "prefixes"
            / f"{prefix_id}.txt"
        )

        write_text(
            PROJECT_ROOT / relative_path,
            content,
        )

        prefix_manifest_lines.append(
            f"{prefix_id}\t{prefix_type}\t{relative_path.as_posix()}"
        )

    query_manifest_lines = [
        "# query_id\tsource_file"
    ]

    for query_id, content in QUERIES.items():
        relative_path = (
            Path("prompts")
            / "semantic_cache"
            / "queries"
            / f"{query_id}.txt"
        )

        write_text(
            PROJECT_ROOT / relative_path,
            content,
        )

        query_manifest_lines.append(
            f"{query_id}\t{relative_path.as_posix()}"
        )

    trace = []

    for prefix_id, count in TRACE_COUNTS.items():
        query_choices = PREFIX_QUERY_CHOICES[prefix_id]

        for request_index in range(count):
            query_id = query_choices[
                request_index % len(query_choices)
            ]

            trace.append(
                (prefix_id, query_id)
            )

    rng = random.Random(TRACE_SEED)
    rng.shuffle(trace)

    trace_lines = [
        "# prefix_id\tquery_id"
    ]

    for prefix_id, query_id in trace:
        trace_lines.append(
            f"{prefix_id}\t{query_id}"
        )

    write_text(
        PREFIX_MANIFEST,
        "\n".join(prefix_manifest_lines),
    )

    write_text(
        QUERY_MANIFEST,
        "\n".join(query_manifest_lines),
    )

    write_text(
        REQUEST_TRACE,
        "\n".join(trace_lines),
    )

    print(f"[ok] output_root     = {OUTPUT_ROOT}")
    print(f"[ok] prefixes       = {len(PREFIXES)}")
    print(f"[ok] queries        = {len(QUERIES)}")
    print(f"[ok] requests       = {len(trace)}")
    print(f"[ok] prefix_manifest= {PREFIX_MANIFEST}")
    print(f"[ok] query_manifest = {QUERY_MANIFEST}")
    print(f"[ok] request_trace  = {REQUEST_TRACE}")


if __name__ == "__main__":
    main()