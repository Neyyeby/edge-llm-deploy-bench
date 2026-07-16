#pragma once

#include "config.h"
#include "types.h"

#include <vector>

CacheBudgetPlan make_cache_budget_plan(
    const Config& cfg,
    const std::vector<PrefixWorkloadItem>& prefixes,
    const std::vector<QueryWorkloadItem>& queries
);
void print_cache_budget_plan(const Config& cfg, const CacheBudgetPlan& plan);
void validate_workload_batch_capacity(
    const Config& cfg,
    const std::vector<PrefixWorkloadItem>& prefixes,
    const std::vector<QueryWorkloadItem>& queries
);
ContextCapacityPlan make_context_capacity_plan(
    const Config& cfg,
    const std::vector<PrefixWorkloadItem>& prefixes,
    const std::vector<QueryWorkloadItem>& queries,
    const CacheBudgetPlan& budget_plan
);
