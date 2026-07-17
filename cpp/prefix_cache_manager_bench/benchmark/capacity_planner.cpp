#include "capacity_planner.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

CacheBudgetPlan make_cache_budget_plan(
    const Config& cfg,
    const std::vector<PrefixWorkloadItem>& prefixes,
    const std::vector<QueryWorkloadItem>& queries
) {
    if (prefixes.empty()) {
        throw std::runtime_error(
            "cannot build cache budget from empty prefixes"
        );
    }

    if (queries.empty()) {
        throw std::runtime_error(
            "cannot build cache budget from empty queries"
        );
    }

    CacheBudgetPlan plan;

    int max_query_tokens = 0;

    for (const auto& prefix : prefixes) {
        plan.max_request_prefix_tokens =
            std::max(
                plan.max_request_prefix_tokens,
                static_cast<int>(prefix.prefix_tokens.size())
            );
    }

    for (const auto& query : queries) {
        max_query_tokens =
            std::max(
                max_query_tokens,
                static_cast<int>(query.query_tokens.size())
            );
    }

    const int64_t headroom =
        static_cast<int64_t>(plan.max_request_prefix_tokens) +
        static_cast<int64_t>(max_query_tokens) +
        static_cast<int64_t>(cfg.n_predict) +
        static_cast<int64_t>(cfg.worker_safety_tokens);

    if (headroom >= cfg.n_ctx) {
        throw std::runtime_error(
            "worker headroom exceeds context capacity"
        );
    }

    plan.worker_headroom_tokens = static_cast<int>(headroom);

    plan.auto_max_cache_tokens =
        cfg.n_ctx - plan.worker_headroom_tokens;

    if (cfg.max_cache_tokens == 0) {
        plan.effective_max_cache_tokens = plan.auto_max_cache_tokens;
    } else {
        plan.effective_max_cache_tokens =
            std::min(
                cfg.max_cache_tokens,
                plan.auto_max_cache_tokens
            );
    }

    if (plan.effective_max_cache_tokens <= 0) {
        throw std::runtime_error(
            "effective cache token budget must be positive"
        );
    }

    return plan;
}

void print_cache_budget_plan(
    const Config& cfg,
    const CacheBudgetPlan& plan
) {
    std::cout << "============================================================\n";
    std::cout << " Prefix Cache Token Budget\n";
    std::cout << "============================================================\n";
    std::cout
        << "n_ctx                       = "
        << cfg.n_ctx << "\n";
    std::cout << "prefix_cache_mode           = "
              << prefix_cache_mode_name(cfg.prefix_cache_mode) << "\n";
    if (cfg.prefix_cache_mode == PrefixCacheMode::Block) {
        std::cout << "block_size                  = " << cfg.block_size << "\n";
    }

    std::cout
        << "max_request_prefix_tokens   = "
        << plan.max_request_prefix_tokens << "\n";

    std::cout
        << "worker_safety_tokens        = "
        << cfg.worker_safety_tokens << "\n";

    std::cout
        << "worker_headroom_tokens      = "
        << plan.worker_headroom_tokens << "\n";

    std::cout
        << "requested_max_cache_tokens  = "
        << cfg.max_cache_tokens << "\n";

    std::cout
        << "auto_max_cache_tokens       = "
        << plan.auto_max_cache_tokens << "\n";

    std::cout
        << "effective_max_cache_tokens  = "
        << plan.effective_max_cache_tokens << "\n";

    std::cout << "============================================================\n";
}

// ============================================================
// Context Capacity Plan & Validation
// ============================================================

void validate_workload_batch_capacity(
    const Config& cfg,
    const std::vector<PrefixWorkloadItem>& prefixes,
    const std::vector<QueryWorkloadItem>& queries
) {
    for (const auto& prefix : prefixes) {
        const int prefix_tokens =
            static_cast<int>(prefix.prefix_tokens.size());

        if (prefix_tokens > cfg.n_batch) {
            throw std::runtime_error(
                "prefix exceeds n_batch: prefix="
                + prefix.prefix_name
                + ", prefix_tokens="
                + std::to_string(prefix_tokens)
                + ", n_batch="
                + std::to_string(cfg.n_batch)
                + ". Increase --batch or implement chunked prefill."
            );
        }
    }

    for (const auto& query : queries) {
        const int query_tokens =
            static_cast<int>(query.query_tokens.size());

        if (query_tokens > cfg.n_batch) {
            throw std::runtime_error(
                "query exceeds n_batch: query="
                + query.query_name
                + ", query_tokens="
                + std::to_string(query_tokens)
                + ", n_batch="
                + std::to_string(cfg.n_batch)
                + ". Increase --batch or implement chunked prefill."
            );
        }
    }
}

ContextCapacityPlan make_context_capacity_plan(
    const Config& cfg,
    const std::vector<PrefixWorkloadItem>& prefixes,
    const std::vector<QueryWorkloadItem>& queries,
    const CacheBudgetPlan& budget_plan
) {
    if (prefixes.empty() || queries.empty()) {
        throw std::runtime_error(
            "cannot build context plan from empty workload"
        );
    }

    ContextCapacityPlan plan;

    for (const auto& prefix : prefixes) {
        plan.max_prefix_tokens =
            std::max(
                plan.max_prefix_tokens,
                static_cast<int>(prefix.prefix_tokens.size())
            );
    }

    for (const auto& query : queries) {
        plan.query_tokens =
            std::max(
                plan.query_tokens,
                static_cast<int>(query.query_tokens.size())
            );
    }

    plan.n_predict = cfg.n_predict;

    plan.safety_tokens = cfg.worker_safety_tokens;

    plan.required_cache_seq_tokens = plan.max_prefix_tokens;

    plan.required_worker_seq_tokens =
        plan.max_prefix_tokens
        + plan.query_tokens
        + plan.n_predict
        + plan.safety_tokens;

    plan.required_cache_budget_tokens =
        static_cast<int64_t>(budget_plan.effective_max_cache_tokens);

    plan.required_total_ctx_tokens =
        plan.required_cache_budget_tokens
        + static_cast<int64_t>(plan.required_worker_seq_tokens);

    plan.cached_n_seq_max =
        static_cast<uint32_t>(cfg.max_cache_entries + 1);

    if (cfg.block_run_mode == BlockRunMode::Performance
        && cfg.performance_path != PerformancePath::Cached) {
        plan.required_cache_budget_tokens = 0;
        plan.required_total_ctx_tokens = plan.required_worker_seq_tokens;
        plan.cached_n_seq_max = 1;
    }

    plan.estimated_min_cached_ctx =
        plan.required_total_ctx_tokens;

    return plan;
}

// ============================================================
// Validate Context Capacity
// ============================================================
