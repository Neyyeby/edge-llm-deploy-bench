#include "config.h"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

const char* prefix_cache_mode_name(PrefixCacheMode mode) {
    return mode == PrefixCacheMode::Block ? "block" : "legacy";
}
const char* block_validation_policy_name(BlockValidationPolicy policy) {
    return policy == BlockValidationPolicy::Strict ? "strict" : "compatibility";
}
const char* block_run_mode_name(BlockRunMode mode) {
    return mode == BlockRunMode::Performance ? "performance" : "compatibility";
}
const char* performance_path_name(PerformancePath path) {
    switch (path) {
        case PerformancePath::Monolithic: return "monolithic";
        case PerformancePath::Canonical: return "canonical";
        case PerformancePath::Cached: return "cached";
    }
    return "unknown";
}

void print_help(const char* prog) {
    std::cout
        << "Usage: " << prog << " --model <path> [options]\n\n"
        << "Options:\n"
        << "  --model <path>            GGUF model path\n"
        << "  --prefix-cache-mode <mode> legacy or block (default: legacy)\n"
        << "  --block-size <int>         Logical block size (default: 32)\n"
        << "  --block-validation <mode>  compatibility (performance-first resident-cache evaluation) or strict (numerical invariance diagnostic)\n"
        << "  --block-run-mode <mode>    compatibility or performance (default: compatibility)\n"
        << "  --performance-path <path>  monolithic, canonical or cached; block performance mode only\n"
        << "  --prefix-file <path>      Prefix corpus text file\n"
        << "  --query-file <path>       Query text file\n"
        << "  --ctx <int>               Context length\n"
        << "  --ngl <int>               Number of GPU layers\n"
        << "  --threads <int>           CPU threads\n"
        << "  --max-cache-entries <int> Max number of cached prefixes\n"
        << "  --n-predict <int>         Number of generated tokens\n"
        << "  --csv-out <path>        Append per-request benchmark result to CSV\n"
        << "  --case-name <name>      Case name written to CSV\n"
        << "  --repeat-id <int>       Repeat id written to CSV\n"
        << "  --run-order <int>       Process order written to Performance CSV\n"
        << "  --workload-mode <mode>   smoke, synthetic or semantic\n"
        << "  --num-prefixes <int>     Number of synthetic prefixes\n"
        << "  --prefix-min-len <int>   Minimum synthetic prefix length\n"
        << "  --prefix-max-len <int>   Maximum synthetic prefix length\n"
        << "  --num-requests <int>     Number of synthetic requests\n"
        << "  --hot-prefix-count <int> Number of hot prefixes\n"
        << "  --hot-prefix-ratio <float> Probability of choosing hot prefix\n"
        << "  --workload-seed <int>    Synthetic workload random seed\n"
        << "  --batch <int>             Logical batch size\n"
        << "  --ubatch <int>            Physical micro-batch size\n"
        << "  --max-cache-tokens <int>  Maximum cached prefix tokens; 0 means auto\n"
        << "  --worker-safety-tokens <int> Extra worker KV safety margin\n"
        << "  --semantic-prefix-manifest <path> Semantic prefix manifest TSV\n"
        << "  --semantic-query-manifest <path>  Semantic query manifest TSV\n"
        << "  --semantic-request-trace <path>   Semantic request trace TSV\n"
        << "  --help                    Show help\n";
}

Config parse_args(int argc, char** argv) {
    Config cfg;
    bool performance_path_set = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];

        auto require_value = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("missing value for argument: " + name);
            }
            return argv[++i];
        };

        if (arg == "--model") {
            cfg.model_path = require_value(arg);
        } else if (arg == "--prefix-cache-mode") {
            const std::string value = require_value(arg);
            if (value == "legacy") cfg.prefix_cache_mode = PrefixCacheMode::Legacy;
            else if (value == "block") cfg.prefix_cache_mode = PrefixCacheMode::Block;
            else throw std::runtime_error("--prefix-cache-mode must be legacy or block");
        } else if (arg == "--block-size") {
            cfg.block_size = std::stoi(require_value(arg));
        } else if (arg == "--block-validation") {
            const std::string value = require_value(arg);
            if (value == "compatibility") cfg.block_validation_policy = BlockValidationPolicy::Compatibility;
            else if (value == "strict") cfg.block_validation_policy = BlockValidationPolicy::Strict;
            else throw std::runtime_error("--block-validation must be compatibility or strict");
        } else if (arg == "--block-run-mode") {
            const std::string value = require_value(arg);
            if (value == "compatibility") cfg.block_run_mode = BlockRunMode::Compatibility;
            else if (value == "performance") cfg.block_run_mode = BlockRunMode::Performance;
            else throw std::runtime_error("--block-run-mode must be compatibility or performance");
        } else if (arg == "--performance-path") {
            const std::string value = require_value(arg);
            performance_path_set = true;
            if (value == "monolithic") cfg.performance_path = PerformancePath::Monolithic;
            else if (value == "canonical") cfg.performance_path = PerformancePath::Canonical;
            else if (value == "cached") cfg.performance_path = PerformancePath::Cached;
            else throw std::runtime_error("--performance-path must be monolithic, canonical or cached");
        } else if (arg == "--prefix-file") {
            cfg.prefix_file = require_value(arg);
        } else if (arg == "--query-file") {
            cfg.query_file = require_value(arg);
        } else if (arg == "--ctx") {
            cfg.n_ctx = std::stoi(require_value(arg));
        } else if (arg == "--ngl") {
            cfg.n_gpu_layers = std::stoi(require_value(arg));
        } else if (arg == "--threads") {
            cfg.n_threads = std::stoi(require_value(arg));
        } else if (arg == "--max-cache-entries") {
            cfg.max_cache_entries = std::stoi(require_value(arg));
        } else if (arg == "--n-predict") {
            cfg.n_predict = std::stoi(require_value(arg));
        } else if (arg == "--csv-out") {
            cfg.csv_out = require_value(arg);
        } else if (arg == "--case-name") {
            cfg.case_name = require_value(arg);
        } else if (arg == "--repeat-id") {
            cfg.repeat_id = std::stoi(require_value(arg));
        } else if (arg == "--run-order") {
            cfg.run_order = std::stoi(require_value(arg));
        } else if (arg == "--workload-mode") {
            cfg.workload_mode = require_value(arg);
        } else if (arg == "--num-prefixes") {
            cfg.num_prefixes = std::stoi(require_value(arg));
        } else if (arg == "--prefix-min-len") {
            cfg.prefix_min_len = std::stoi(require_value(arg));
        } else if (arg == "--prefix-max-len") {
            cfg.prefix_max_len = std::stoi(require_value(arg));
        } else if (arg == "--num-requests") {
            cfg.num_requests = std::stoi(require_value(arg));
        } else if (arg == "--hot-prefix-count") {
            cfg.hot_prefix_count = std::stoi(require_value(arg));
        } else if (arg == "--hot-prefix-ratio") {
            cfg.hot_prefix_ratio = std::stod(require_value(arg));
        } else if (arg == "--workload-seed") {
            cfg.workload_seed = std::stoi(require_value(arg));
        } else if (arg == "--batch") {
            cfg.n_batch = std::stoi(require_value(arg));
        } else if (arg == "--ubatch") {
            cfg.n_ubatch = std::stoi(require_value(arg));
        } else if (arg == "--max-cache-tokens") {
            cfg.max_cache_tokens = std::stoi(require_value(arg));
        } else if (arg == "--worker-safety-tokens") {
            cfg.worker_safety_tokens = std::stoi(require_value(arg));
        } else if (arg == "--semantic-prefix-manifest") {
            cfg.semantic_prefix_manifest = require_value(arg);
        } else if (arg == "--semantic-query-manifest") {
            cfg.semantic_query_manifest = require_value(arg);
        } else if (arg == "--semantic-request-trace") {
            cfg.semantic_request_trace = require_value(arg);
        } else if (arg == "--help" || arg == "-h") {
            print_help(argv[0]);
            std::exit(0);
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }

    if (cfg.model_path.empty()) {
        throw std::runtime_error("--model is required");
    }
    if (cfg.block_size <= 0) {
        throw std::runtime_error("--block-size must be positive");
    }
    if (cfg.max_cache_entries <= 0) {
        throw std::runtime_error("--max-cache-entries must be positive");
    }
    if (cfg.n_predict <= 0) {
        throw std::runtime_error("--n-predict must be positive");
    }
    if (cfg.workload_mode != "smoke"
        && cfg.workload_mode != "synthetic"
        && cfg.workload_mode != "semantic") {
        throw std::runtime_error("--workload-mode must be smoke, synthetic or semantic");
    }
    if (cfg.workload_mode == "synthetic") {
        if (cfg.num_prefixes <= 0) {
            throw std::runtime_error("--num-prefixes must be positive");
        }
        if (cfg.prefix_min_len <= 0 || cfg.prefix_max_len <= 0) {
            throw std::runtime_error("prefix lengths must be positive");
        }
        if (cfg.prefix_min_len > cfg.prefix_max_len) {
            throw std::runtime_error("--prefix-min-len must be <= --prefix-max-len");
        }
        if (cfg.num_requests <= 0) {
            throw std::runtime_error("--num-requests must be positive");
        }
        if (cfg.hot_prefix_count <= 0 || cfg.hot_prefix_count > cfg.num_prefixes) {
            throw std::runtime_error("--hot-prefix-count must be in [1, num_prefixes]");
        }
        if (cfg.hot_prefix_ratio < 0.0 || cfg.hot_prefix_ratio > 1.0) {
            throw std::runtime_error("--hot-prefix-ratio must be in [0, 1]");
        }
    }
    if (cfg.workload_mode == "semantic") {
        if (cfg.semantic_prefix_manifest.empty()) {
            throw std::runtime_error("--semantic-prefix-manifest must not be empty");
        }
        if (cfg.semantic_query_manifest.empty()) {
            throw std::runtime_error("--semantic-query-manifest must not be empty");
        }
        if (cfg.semantic_request_trace.empty()) {
            throw std::runtime_error("--semantic-request-trace must not be empty");
        }
    }
    if (cfg.n_batch <= 0) {
        throw std::runtime_error("--batch must be positive");
    }
    if (cfg.n_ubatch <= 0) {
        throw std::runtime_error("--ubatch must be positive");
    }
    if (cfg.n_ubatch > cfg.n_batch) {
        throw std::runtime_error("--ubatch must be <= --batch");
    }
    if (cfg.n_batch > cfg.n_ctx) {
        throw std::runtime_error("--batch must be <= --ctx");
    }
    if (cfg.max_cache_tokens < 0) {
        throw std::runtime_error("--max-cache-tokens must be >= 0");
    }
    if (cfg.worker_safety_tokens < 0) {
        throw std::runtime_error("--worker-safety-tokens must be >= 0");
    }
    if (cfg.n_ctx <= 0) {
        throw std::runtime_error("--ctx must be positive");
    }
    if (cfg.n_threads <= 0) {
        throw std::runtime_error("--threads must be positive");
    }
    if (cfg.repeat_id < 0) {
        throw std::runtime_error("--repeat-id must be non-negative");
    }
    if (cfg.run_order < 0) {
        throw std::runtime_error("--run-order must be non-negative");
    }
    if (cfg.block_run_mode == BlockRunMode::Performance
        && cfg.prefix_cache_mode != PrefixCacheMode::Block) {
        throw std::runtime_error("--block-run-mode performance requires --prefix-cache-mode block");
    }
    if (performance_path_set && cfg.block_run_mode != BlockRunMode::Performance) {
        throw std::runtime_error("--performance-path requires --block-run-mode performance");
    }
    return cfg;
}
