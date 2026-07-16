#include "capacity_planner.h"
#include "config.h"
#include "llama_runtime_adapter.h"
#include "metrics.h"
#include "prefix_cache_manager.h"
#include "workload_loader.h"
#include "workload_runner.h"

#include <exception>
#include <iostream>

int main(int argc, char** argv) {
    try {
        const Config cfg = parse_args(argc, argv);

        LlamaRuntimeAdapter runtime;

        Timer load_timer;
        runtime.load_model(cfg.model_path, cfg.n_gpu_layers);
        const double model_load_ms = load_timer.elapsed_ms();

        const SemanticWorkload workload =
            load_workload(
                cfg,
                [&](const std::string& text, bool add_special) {
                    return tokenize(runtime.vocab(), text, add_special);
                }
            );

        const CacheBudgetPlan budget_plan =
            make_cache_budget_plan(
                cfg,
                workload.prefixes,
                workload.queries
            );

        const ContextCapacityPlan context_plan =
            make_context_capacity_plan(
                cfg,
                workload.prefixes,
                workload.queries,
                budget_plan
            );

        PrefixCacheManager manager(
            cfg.max_cache_entries,
            budget_plan.effective_max_cache_tokens
        );

        WorkloadRunner runner(
            cfg,
            runtime,
            workload,
            manager,
            budget_plan,
            context_plan,
            model_load_ms
        );

        return runner.run();
    } catch (const std::exception& e) {
        std::cerr << "[error] " << e.what() << "\n";
        return 1;
    }
}
