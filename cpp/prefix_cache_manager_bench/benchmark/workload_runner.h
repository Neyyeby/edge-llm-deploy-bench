#pragma once

#include "config.h"
#include "types.h"
#include "llama_runtime_adapter.h"
#include "prefix_cache_manager.h"

class WorkloadRunner {
public:
    WorkloadRunner(
        const Config& cfg,
        LlamaRuntimeAdapter& runtime,
        const SemanticWorkload& workload,
        PrefixCacheManager& manager,
        const CacheBudgetPlan& budget_plan,
        const ContextCapacityPlan& context_plan,
        double model_load_ms
    );
    int run();

private:
    int run_performance();
    const Config& cfg_;
    LlamaRuntimeAdapter& runtime_;
    const SemanticWorkload& workload_;
    PrefixCacheManager& manager_;
    const CacheBudgetPlan& budget_plan_;
    const ContextCapacityPlan& context_plan_;
    double model_load_ms_ = 0.0;
};
