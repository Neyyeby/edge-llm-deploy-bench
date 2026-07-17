#pragma once

#include <string>

enum class PrefixCacheMode { Legacy, Block };
enum class BlockValidationPolicy { Compatibility, Strict };
enum class BlockRunMode { Compatibility, Performance };
enum class PerformancePath { Monolithic, Canonical, Cached };

const char* prefix_cache_mode_name(PrefixCacheMode mode);
const char* block_validation_policy_name(BlockValidationPolicy policy);
const char* block_run_mode_name(BlockRunMode mode);
const char* performance_path_name(PerformancePath path);

struct Config {
    PrefixCacheMode prefix_cache_mode = PrefixCacheMode::Legacy;
    int block_size = 32;
    BlockValidationPolicy block_validation_policy = BlockValidationPolicy::Compatibility;
    BlockRunMode block_run_mode = BlockRunMode::Compatibility;
    PerformancePath performance_path = PerformancePath::Monolithic;
    std::string model_path;
    std::string prefix_file = "prompts/cache/prefix_corpus_long.txt";
    std::string query_file = "prompts/cache/query_1.txt";

    int n_ctx = 4096;
    int n_gpu_layers = 99;
    int n_threads = 4;

    int max_cache_entries = 2;
    int n_predict = 32;

    std::string csv_out;
    std::string case_name = "prefix_cache_manager";
    int repeat_id = 0;
    int run_order = 0;

    std::string workload_mode = "smoke";
    int num_prefixes = 16;
    int prefix_min_len = 128;
    int prefix_max_len = 1024;
    int num_requests = 48;
    int hot_prefix_count = 4;
    double hot_prefix_ratio = 0.8;
    int workload_seed = 12345;

    int n_batch = 1024;
    int n_ubatch = 512;

    // 0 表示根据 n_ctx 和 worker headroom 自动计算。
    int max_cache_tokens = 0;
    int worker_safety_tokens = 128;

    std::string semantic_prefix_manifest =
        "prompts/semantic_cache/prefix_manifest.tsv";
    std::string semantic_query_manifest =
        "prompts/semantic_cache/query_manifest.tsv";
    std::string semantic_request_trace =
        "prompts/semantic_cache/request_trace.tsv";
};

void print_help(const char* prog);
Config parse_args(int argc, char** argv);
