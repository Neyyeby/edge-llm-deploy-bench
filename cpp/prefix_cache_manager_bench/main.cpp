#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <random>

namespace {

// ============================================================
// Timer
// ============================================================

class Timer {
public:
    Timer() : start_(std::chrono::steady_clock::now()) {}

    double elapsed_ms() const {
        const auto end = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(end - start_).count();
    }

private:
    std::chrono::steady_clock::time_point start_;
};

// ============================================================
// Basic Types
// ============================================================

struct EvalStats {
    double eval_ms = 0.0;
    int n_tokens = 0;
};

struct DecodeResult {
    std::vector<llama_token> generated_tokens;
    std::string text;

    double first_sample_ms = 0.0;
    double ttft_ms = 0.0;
    double total_decode_ms = 0.0;
    double tpot_ms = 0.0;
};

struct RunResult {
    EvalStats prompt_eval;
    DecodeResult decode;
    std::string output_text;
};

struct PrefixWorkloadItem {
    std::string prefix_name;
    int prefix_len = 0;

    std::vector<llama_token> prefix_tokens;
    std::string prefix_hash;
};

struct QueryWorkloadItem {
    std::string query_name;
    std::vector<llama_token> query_tokens;
};

// ============================================================
// Config / Args
// ============================================================

struct Config {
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

    std::string workload_mode = "smoke";
    int num_prefixes = 16;
    int prefix_min_len = 128;
    int prefix_max_len = 1024;
    int num_requests = 48;
    int hot_prefix_count = 4;
    double hot_prefix_ratio = 0.8;
    int workload_seed = 12345;
};

void print_help(const char* prog) {
    std::cout
        << "Usage: " << prog << " --model <path> [options]\n\n"
        << "Options:\n"
        << "  --model <path>            GGUF model path\n"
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
        << "  --workload-mode <mode>   smoke or synthetic\n"
        << "  --num-prefixes <int>     Number of synthetic prefixes\n"
        << "  --prefix-min-len <int>   Minimum synthetic prefix length\n"
        << "  --prefix-max-len <int>   Maximum synthetic prefix length\n"
        << "  --num-requests <int>     Number of synthetic requests\n"
        << "  --hot-prefix-count <int> Number of hot prefixes\n"
        << "  --hot-prefix-ratio <float> Probability of choosing hot prefix\n"
        << "  --workload-seed <int>    Synthetic workload random seed\n"
        << "  --help                    Show help\n";
}

Config parse_args(int argc, char** argv) {
    Config cfg;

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
    if (cfg.max_cache_entries <= 0) {
        throw std::runtime_error("--max-cache-entries must be positive");
    }
    if (cfg.n_predict <= 0) {
        throw std::runtime_error("--n-predict must be positive");
    }

    if (cfg.workload_mode != "smoke" && cfg.workload_mode != "synthetic") {
        throw std::runtime_error("--workload-mode must be smoke or synthetic");
    }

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

    return cfg;
}

// ============================================================
// File / Token Helpers
// ============================================================

std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("failed to open file: " + path);
    }

    return std::string(
        (std::istreambuf_iterator<char>(ifs)),
        std::istreambuf_iterator<char>()
    );
}

std::vector<llama_token> tokenize(
    const llama_vocab* vocab,
    const std::string& text,
    bool add_special
) {
    const int32_t text_len = static_cast<int32_t>(text.size());

    int32_t n = llama_tokenize(
        vocab,
        text.c_str(),
        text_len,
        nullptr,
        0,
        add_special,
        true
    );

    if (n < 0) {
        n = -n;
    }

    if (n <= 0) {
        throw std::runtime_error("unexpected token count in tokenizer sizing call");
    }

    std::vector<llama_token> tokens(static_cast<size_t>(n));

    const int32_t n_actual = llama_tokenize(
        vocab,
        text.c_str(),
        text_len,
        tokens.data(),
        static_cast<int32_t>(tokens.size()),
        add_special,
        true
    );

    if (n_actual <= 0) {
        throw std::runtime_error("llama_tokenize failed");
    }

    tokens.resize(static_cast<size_t>(n_actual));
    return tokens;
}

std::string token_to_piece(const llama_vocab* vocab, llama_token token) {
    std::vector<char> buf(128);

    while (true) {
        const int n = llama_token_to_piece(
            vocab,
            token,
            buf.data(),
            static_cast<int32_t>(buf.size()),
            0,
            true
        );

        if (n < 0) {
            buf.resize(buf.size() * 2);
            continue;
        }

        return std::string(buf.data(), static_cast<size_t>(n));
    }
}

std::string hash_tokens(const std::vector<llama_token>& tokens) {
    // 64-bit FNV-1a over token ids.
    uint64_t h = 1469598103934665603ull;
    
    for (llama_token token : tokens) {
        uint32_t x = static_cast<uint32_t>(token);

        for(int i = 0; i < 4; ++i) {
            const uint8_t byte = static_cast<uint8_t>((x >> (i * 8)) & 0xffu);
            h ^= byte;
            h *= 1099511628211ull;
        }
    }

    std::ostringstream oss;
    oss << std::hex << std::setw(16) << std::setfill('0') << h;
    return oss.str();
}

std::vector<llama_token> slice_prefix (
    const std::vector<llama_token>& all_tokens,
    int prefix_len
) {
    if (prefix_len <= 0) {
        throw std::runtime_error("prefix_len must be positive");
    }

    if(static_cast<int>(all_tokens.size()) < prefix_len) {
        throw std::runtime_error(
            "prefix corpus does not have enough tokens. available=" + 
            std::to_string(all_tokens.size()) +
            ", request=" +
            std::to_string(prefix_len)
        );
    }

    return std::vector<llama_token>(
        all_tokens.begin(),
        all_tokens.begin() + prefix_len
    );
}

PrefixWorkloadItem make_prefix_item(
    const std::string& name,
    const std::vector<llama_token>& tokens
) {
    PrefixWorkloadItem item;
    item.prefix_name = name;
    item.prefix_len = static_cast<int>(tokens.size());
    item.prefix_tokens = tokens;
    item.prefix_hash = hash_tokens(tokens);
    return item;
}

std::vector<PrefixWorkloadItem> build_smoke_prefix_workload(
    const std::vector<llama_token>& prefix_all
) {
    std::vector<PrefixWorkloadItem> prefixes;

    const std::vector<std::pair<std::string, int>> specs = {
        {"prefix_A", 128},
        {"prefix_B", 256},
        {"prefix_C", 512},
    };

    for (const auto& spec : specs) {
        prefixes.push_back(
            make_prefix_item(
                spec.first,
                slice_prefix(prefix_all, spec.second)
            )
        );
    }

    return prefixes;
}

std::vector<PrefixWorkloadItem> build_synthetic_prefix_workload(
    const Config& cfg,
    const std::vector<llama_token>& prefix_all
) {
    if (static_cast<int>(prefix_all.size()) < cfg.prefix_max_len) {
        throw std::runtime_error(
            "prefix corpus does not have enough tokens for prefix_max_len"
        );
    }

    std::vector<PrefixWorkloadItem> prefixes;
    prefixes.reserve(static_cast<size_t>(cfg.num_prefixes));

    const int available = static_cast<int>(prefix_all.size());
    const int len_span = cfg.prefix_max_len - cfg.prefix_min_len + 1;

    const int stride = std::max(
        1,
        (available - cfg.prefix_max_len) / std::max(1, cfg.num_prefixes - 1)
    );

    for (int i = 0; i < cfg.num_prefixes; ++i) {
        //i * 37：用质数 37 作为乘子，把线性递增的 i 打散
        //最终长度落在 [prefix_min_len, prefix_max_len] 区间内
        const int prefix_len =
            cfg.prefix_min_len + ((i * 37) % len_span);

        const int max_start = available - prefix_len;
        //start：i * stride 在 [0, max_start] 范围内循环取模
        const int start = (i * stride) % (max_start + 1);
        std::vector<llama_token> tokens(
            prefix_all.begin() + start,
            prefix_all.begin() + start + prefix_len
        );

        std::ostringstream name;
        name << "prefix_" << std::setw(2) << std::setfill('0') << i;

        prefixes.push_back(
            make_prefix_item(name.str(), tokens)
        );
    }

    return prefixes;
}

std::vector<PrefixWorkloadItem> build_prefix_workload(
    const Config& cfg,
    const std::vector<llama_token>& prefix_all
) {
    if (cfg.workload_mode == "smoke") {
        return build_smoke_prefix_workload(prefix_all);
    }

    return build_synthetic_prefix_workload(cfg, prefix_all);
}

std::vector<int> build_smoke_request_sequence() {
    return {0, 1, 0, 2, 1, 0};
}

std::vector<int> build_synthetic_request_sequence(
    const Config& cfg,
    int num_prefixes
) {
    if (num_prefixes <= 0) {
        throw std::runtime_error("num_prefixes must be positive");
    }

    std::vector<int> sequence;
    sequence.reserve(static_cast<size_t>(cfg.num_requests));

    std::mt19937 rng(static_cast<uint32_t>(cfg.workload_seed));
    std::bernoulli_distribution choose_hot(cfg.hot_prefix_ratio);

    const int hot_count = std::min(cfg.hot_prefix_count, num_prefixes);

    std::uniform_int_distribution<int> hot_dist(0, hot_count - 1);
    std::uniform_int_distribution<int> cold_dist(
        hot_count,
        std::max(hot_count, num_prefixes - 1)
    );

    for (int i = 0; i < cfg.num_requests; ++i) {
        const bool no_cold_prefix = hot_count >= num_prefixes;
        const bool use_hot = no_cold_prefix || choose_hot(rng);

        if (use_hot) {
            sequence.push_back(hot_dist(rng));
        } else {
            sequence.push_back(cold_dist(rng));
        }
    }

    return sequence;
}

std::vector<int> build_request_sequence(
    const Config& cfg,
    int num_prefixes
) {
    if (cfg.workload_mode == "smoke") {
        return build_smoke_request_sequence();
    }

    return build_synthetic_request_sequence(cfg, num_prefixes);
}


// ============================================================
// llama.cpp Runtime Helpers
// ============================================================

llama_context* create_context(
    llama_model* model,
    const Config& cfg
) {
    llama_context_params ctx_params = llama_context_default_params();
    
    ctx_params.n_ctx = static_cast<uint32_t>(cfg.n_ctx);
    ctx_params.n_batch = 1024;
    ctx_params.n_ubatch = 512;

    // cache seq ids: 0...(max_cache_entries - 1)
    // worker seq id: max_cache_entries
    ctx_params.n_seq_max = static_cast<uint32_t>(cfg.max_cache_entries + 1);

    ctx_params.n_threads = cfg.n_threads;
    ctx_params.n_threads_batch = cfg.n_threads;
    ctx_params.no_perf = false;

    llama_context* ctx = llama_init_from_model(model, ctx_params);
    if(!ctx) {
        throw std::runtime_error("failed to create llama context");
    }

    return ctx;

}

void clear_seq(llama_context* ctx, llama_seq_id seq_id) {
    llama_memory_t mem = llama_get_memory(ctx);

    llama_memory_seq_rm(mem, seq_id, -1, -1);
}

EvalStats eval_tokens(
    llama_context* ctx,
    const std::vector<llama_token>& tokens,
    int start_pos,
    llama_seq_id seq_id,
    bool logits_last
) {
    if (tokens.empty()) {
        return {};
    }

    llama_batch batch = llama_batch_init(
        static_cast<int32_t>(tokens.size()),
        0,
        1
    );

    batch.n_tokens = static_cast<int32_t>(tokens.size());

    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        batch.token[i] = tokens[static_cast<size_t>(i)];
        batch.pos[i] = static_cast<llama_pos>(start_pos + i);

        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = seq_id;

        batch.logits[i] = 0;
    }

    if (logits_last) {
        batch.logits[batch.n_tokens - 1] = 1;
    }

    Timer timer;
    const int ret = llama_decode(ctx, batch);
    const double eval_ms = timer.elapsed_ms();

    llama_batch_free(batch);

    if (ret != 0) {
        throw std::runtime_error(
            "llama_decode failed during eval_tokens, ret=" + std::to_string(ret)
        );
    }

    EvalStats stats;
    stats.eval_ms = eval_ms;
    stats.n_tokens = static_cast<int>(tokens.size());
    return stats;
}

DecodeResult decode_greedy(
    llama_context* ctx,
    const llama_vocab* vocab,
    int start_pos,
    int n_predict,
    double prefix_to_logits_ms,
    llama_seq_id seq_id
) {
    DecodeResult result;

    llama_sampler* sampler = llama_sampler_init_greedy();
    if (!sampler) {
        throw std::runtime_error("failed to create greedy sampler");
    }

    Timer total_decode_timer;

    for (int i = 0; i < n_predict; ++i) {
        Timer sample_timer;
        llama_token token = llama_sampler_sample(sampler, ctx, -1);
        const double sample_ms = sample_timer.elapsed_ms();

        if (i == 0) {
            result.first_sample_ms = sample_ms;
            result.ttft_ms = prefix_to_logits_ms + sample_ms;
        }

        llama_sampler_accept(sampler, token);

        if (llama_vocab_is_eog(vocab, token)) {
            break;
        }

        result.generated_tokens.push_back(token);
        result.text += token_to_piece(vocab, token);

        if (i + 1 < n_predict) {
            std::vector<llama_token> one = {token};

            eval_tokens(
                ctx,
                one,
                start_pos + i,
                seq_id,
                true
            );
        }
    }

    result.total_decode_ms = total_decode_timer.elapsed_ms();

    if (result.generated_tokens.size() > 1) {
        result.tpot_ms =
            (result.total_decode_ms - result.first_sample_ms) /
            static_cast<double>(result.generated_tokens.size() - 1);
    } else {
        result.tpot_ms = 0.0;
    }

    llama_sampler_free(sampler);
    return result;
}

// ============================================================
// Prefix Cache Types
// ============================================================

struct PrefixCacheEntry {
    std::string  prefix_hash;

    llama_seq_id cache_seq_id = -1;

    int prefix_len = 0;
    llama_pos cache_pos_max = -1;

    int hit_count = 0;
    int64_t last_used_step = 0;

    double build_ms = 0.0;
};

struct PrefixCacheStats {
    int requests = 0;
    int hits = 0;
    int misses = 0;
    int inserts = 0;
    int evictions = 0;
};

struct PrefixAccessResult {
    bool hit = false;
    bool evicted = false;

    std::string prefix_hash;
    std::string evicted_hash;

    llama_seq_id cache_seq_id = -1;
    llama_seq_id evicted_seq_id = -1;
};


// ============================================================
// PrefixCacheManager
// ============================================================

class PrefixCacheManager {
public:
    explicit PrefixCacheManager(int max_cache_entries)
        : max_cache_entries_(max_cache_entries) {
            if (max_cache_entries_ <= 0) {
                throw std::runtime_error("max_cache_entries must be positive");
            }

            for (int i = 0; i < max_cache_entries_; ++i) {
                free_cache_seq_ids_.push_back(static_cast<llama_seq_id>(i));
            }

            worker_seq_id_ = static_cast<llama_seq_id>(max_cache_entries_);
    }

    llama_seq_id worker_seq_id() const {
        return worker_seq_id_;
    }

    const PrefixCacheStats& stats() const {
        return stats_;
    }

    PrefixAccessResult access_or_insert(
        const std::string& prefix_hash,
        int prefix_len
    ) {
        ++global_step_;
        ++stats_.requests;

        PrefixAccessResult result;
        result.prefix_hash = prefix_hash;

        auto it = entries_.find(prefix_hash);
        if (it != entries_.end()) {
            ++stats_.hits;

            PrefixCacheEntry& entry = it->second;
            ++entry.hit_count;
            entry.last_used_step = global_step_;

            result.hit = true;
            result.cache_seq_id = entry.cache_seq_id;
            return result;
        }

        ++stats_.misses;

        if (static_cast<int>(entries_.size()) >= max_cache_entries_) {
            result.evicted = true;
            evict_lru(result.evicted_hash, result.evicted_seq_id);
        }

        const llama_seq_id seq_id = allocate_cache_seq_id();

        PrefixCacheEntry entry;
        entry.prefix_hash = prefix_hash;
        entry.cache_seq_id = seq_id;
        entry.prefix_len = prefix_len;
        entry.cache_pos_max = static_cast<llama_pos>(prefix_len - 1);
        entry.hit_count = 0;
        entry.last_used_step = global_step_;
        entry.build_ms = 0.0;

        entries_[prefix_hash] = entry;
        ++stats_.inserts;

        result.hit = false;
        result.cache_seq_id = seq_id;
        return result;
    }

    void update_after_build(
        const std::string& prefix_hash,
        double build_ms,
        llama_pos cache_pos_max
    ) {
        auto it = entries_.find(prefix_hash);
        if (it == entries_.end()) {
            throw std::runtime_error("update_after_build found no entry");
        }

        it->second.build_ms = build_ms;
        it->second.cache_pos_max = cache_pos_max;
    }

    void dump_entries() const {
        std::vector<PrefixCacheEntry> entries;
        entries.reserve(entries_.size());

        for (const auto& kv : entries_) {
            entries.push_back(kv.second);
        }

        std::sort(
            entries.begin(),
            entries.end(),
            [](const PrefixCacheEntry& a, const PrefixCacheEntry& b) {
                return a.cache_seq_id < b.cache_seq_id;
            }
        );

        std::cout << "[cache entries]\n";

        if (entries.empty()) {
            std::cout << "  <empty>\n";
            return;
        }

        for (const auto& e : entries) {
            std::cout
                << "  hash=" << e.prefix_hash
                << " seq=" << e.cache_seq_id
                << " prefix_len=" << e.prefix_len
                << " pos_max=" << e.cache_pos_max
                << " hit_count=" << e.hit_count
                << " last_used_step=" << e.last_used_step
                << " build_ms=" << e.build_ms
                << "\n";
        }
    }

private:
    llama_seq_id allocate_cache_seq_id() {
        if (free_cache_seq_ids_.empty()) {
            throw std::runtime_error("no free cache seq id available");
        }

        std::sort(free_cache_seq_ids_.begin(), free_cache_seq_ids_.end());

        const llama_seq_id seq_id = free_cache_seq_ids_.front();
        free_cache_seq_ids_.erase(free_cache_seq_ids_.begin());

        return seq_id;
    }

    void release_cache_seq_id(llama_seq_id seq_id) {
        free_cache_seq_ids_.push_back(seq_id);
    }

    void evict_lru(std::string& evicted_hash, llama_seq_id& evicted_seq_id) {
        if (entries_.empty()) {
            throw std::runtime_error("cannot evict from empty cache");
        }

        auto victim_it = entries_.begin();

        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->second.last_used_step < victim_it->second.last_used_step) {
                victim_it = it;
            }
        }

        evicted_hash = victim_it->first;
        evicted_seq_id = victim_it->second.cache_seq_id;

        release_cache_seq_id(evicted_seq_id);
        entries_.erase(victim_it);

        ++stats_.evictions;
    }

private:
    int max_cache_entries_ = 0;
    llama_seq_id worker_seq_id_ = -1;

    int64_t global_step_ = 0;

    std::unordered_map<std::string, PrefixCacheEntry> entries_;
    std::vector<llama_seq_id> free_cache_seq_ids_;

    PrefixCacheStats stats_;
};

// ============================================================
// Baseline Request
// ============================================================

RunResult run_split_seq_baseline(
    llama_model* model,
    const llama_vocab* vocab,
    const Config& cfg,
    const std::vector<llama_token>& prefix_tokens,
    const std::vector<llama_token>& query_tokens,
    llama_seq_id worker_seq_id
) {
    llama_context* ctx = create_context(model, cfg);

    RunResult result;

    EvalStats prefix_eval = eval_tokens(
        ctx,
        prefix_tokens,
        0,
        worker_seq_id,
        false        
    );

    EvalStats query_eval = eval_tokens(
        ctx,
        query_tokens,
        static_cast<int>(prefix_tokens.size()),
        worker_seq_id,
        true
    );

    result.prompt_eval.eval_ms = prefix_eval.eval_ms + query_eval.eval_ms;
    result.prompt_eval.n_tokens = static_cast<int>(prefix_tokens.size() + query_tokens.size());

    result.decode = decode_greedy(
        ctx,
        vocab,
        static_cast<int>(prefix_tokens.size() + query_tokens.size()),
        cfg.n_predict,
        result.prompt_eval.eval_ms,
        worker_seq_id
    );

    result.output_text = result.decode.text;
    
    llama_free(ctx);
    return result;
}

// ============================================================
// Cached Request
// ============================================================

struct CachedRequestResult {
    bool hit = false;
    bool evicted = false;

    std::string prefix_name;
    std::string prefix_hash;
    std::string evicted_hash;

    llama_seq_id cache_seq_id = -1;
    llama_seq_id worker_seq_id = -1;
    llama_seq_id evicted_seq_id = -1;

    double prefix_build_ms = 0.0;
    double seq_copy_ms = 0.0;
    double query_eval_ms = 0.0;
    double effective_prefill_ms = 0.0;
    double request_prefill_ms = 0.0;
    double worker_remove_ms = 0.0;

    llama_pos cache_pos_max = -1;
    llama_pos worker_pos_max_after_copy = -1;
    llama_pos cache_pos_max_after_worker_remove = -1;

    bool worker_remove_ok = false;

    DecodeResult decode;
    std::string output_text;
};

CachedRequestResult run_cached_request(
    llama_context* ctx,
    const llama_vocab* vocab,
    const Config& cfg,
    PrefixCacheManager& manager,
    const PrefixWorkloadItem& prefix,
    const QueryWorkloadItem& query
) {
    llama_memory_t mem = llama_get_memory(ctx);

    CachedRequestResult result;
    result.prefix_name = prefix.prefix_name;
    result.prefix_hash = prefix.prefix_hash;
    result.worker_seq_id = manager.worker_seq_id();

    clear_seq(ctx, result.worker_seq_id);

    PrefixAccessResult access = manager.access_or_insert(
        prefix.prefix_hash,
        static_cast<int>(prefix.prefix_tokens.size())
    );

    result.hit = access.hit;
    result.evicted = access.evicted;
    result.evicted_hash = access.evicted_hash;
    result.evicted_seq_id = access.evicted_seq_id;
    result.cache_seq_id = access.cache_seq_id;

    if (result.evicted) {
        clear_seq(ctx, result.evicted_seq_id);
    }


    if (!result.hit) {
        clear_seq(ctx, result.cache_seq_id);

        EvalStats prefix_eval = eval_tokens(
            ctx,
            prefix.prefix_tokens,
            0,
            result.cache_seq_id,
            false
        );


        result.prefix_build_ms = prefix_eval.eval_ms;
        result.cache_pos_max = llama_memory_seq_pos_max(mem, result.cache_seq_id);

        const llama_pos expected_pos_max =
            static_cast<llama_pos>(prefix.prefix_tokens.size() - 1);

        if (result.cache_pos_max != expected_pos_max) {
            throw std::runtime_error(
                "unexpected cache pos max: got=" +
                std::to_string(result.cache_pos_max) +
                ", expected=" +
                std::to_string(expected_pos_max)
            );
        }

        manager.update_after_build(
            prefix.prefix_hash,
            result.prefix_build_ms,
            result.cache_pos_max
        );
    } else {
        result.cache_pos_max = llama_memory_seq_pos_max(mem, result.cache_seq_id);
    }

    Timer copy_timer;
    llama_memory_seq_cp(
        mem,
        result.cache_seq_id,
        result.worker_seq_id,
        -1,
        -1
    );
    result.seq_copy_ms = copy_timer.elapsed_ms();

    result.worker_pos_max_after_copy =
        llama_memory_seq_pos_max(mem, result.worker_seq_id);

    const llama_pos expected_worker_pos_max =
        static_cast<llama_pos>(prefix.prefix_tokens.size() - 1);

    if (result.worker_pos_max_after_copy != expected_worker_pos_max) {
        throw std::runtime_error(
            "unexpected worker pos max after copy: got=" +
            std::to_string(result.worker_pos_max_after_copy) +
            ", expected=" +
            std::to_string(expected_worker_pos_max)
        );
    }

    EvalStats query_eval = eval_tokens(
        ctx,
        query.query_tokens,
        static_cast<int>(prefix.prefix_tokens.size()),
        result.worker_seq_id,
        true
    );

    result.query_eval_ms = query_eval.eval_ms;
    result.effective_prefill_ms = result.seq_copy_ms + result.query_eval_ms;

    // Miss request pays prefix build cost. Hit request does not.
    result.request_prefill_ms =
        (result.hit ? 0.0 : result.prefix_build_ms) +
        result.seq_copy_ms +
        result.query_eval_ms;

    result.decode = decode_greedy(
        ctx,
        vocab,
        static_cast<int>(prefix.prefix_tokens.size() + query.query_tokens.size()),
        cfg.n_predict,
        result.request_prefill_ms,
        result.worker_seq_id
    );

    result.output_text = result.decode.text;

    Timer remove_timer;
    result.worker_remove_ok =
        llama_memory_seq_rm(mem, result.worker_seq_id, -1, -1);
    result.worker_remove_ms = remove_timer.elapsed_ms();

    result.cache_pos_max_after_worker_remove =
        llama_memory_seq_pos_max(mem, result.cache_seq_id);

    return result;
}
// ============================================================
// Correctness / Printing
// ============================================================

bool tokens_equal(
    const std::vector<llama_token>& a,
    const std::vector<llama_token>& b
) {
    if (a.size() != b.size()) {
        return false;
    }

    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            return false;
        }
    }

    return true;
}

size_t common_prefix_len(
    const std::vector<llama_token>& a,
    const std::vector<llama_token>& b
) {
    const size_t n = std::min(a.size(), b.size());

    size_t i = 0;
    for (; i < n; ++i) {
        if (a[i] != b[i]) {
            break;
        }
    }

    return i;
}

void print_token_mismatch(
    const llama_vocab* vocab,
    const std::vector<llama_token>& baseline,
    const std::vector<llama_token>& cached
) {
    const size_t n = std::min(baseline.size(), cached.size());

    for (size_t i = 0; i < n; ++i) {
        if (baseline[i] != cached[i]) {
            std::cout << "[mismatch]\n";
            std::cout << "index          = " << i << "\n";
            std::cout << "baseline_id    = " << baseline[i] << "\n";
            std::cout << "cached_id      = " << cached[i] << "\n";
            std::cout << "baseline_piece = [" << token_to_piece(vocab, baseline[i]) << "]\n";
            std::cout << "cached_piece   = [" << token_to_piece(vocab, cached[i]) << "]\n";
            return;
        }
    }

    if (baseline.size() != cached.size()) {
        std::cout << "[length mismatch]\n";
        std::cout << "baseline_size = " << baseline.size() << "\n";
        std::cout << "cached_size   = " << cached.size() << "\n";
    }
}

void print_workload_summary(
    const Config& cfg,
    const std::vector<PrefixWorkloadItem>& prefixes,
    const QueryWorkloadItem& query,
    const std::vector<int>& request_sequence
) {
    std::cout << "============================================================\n";
    std::cout << " PrefixCacheManager Real KV Workload\n";
    std::cout << "============================================================\n";
    std::cout << "model_path        = " << cfg.model_path << "\n";
    std::cout << "prefix_file       = " << cfg.prefix_file << "\n";
    std::cout << "query_file        = " << cfg.query_file << "\n";
    std::cout << "ctx               = " << cfg.n_ctx << "\n";
    std::cout << "ngl               = " << cfg.n_gpu_layers << "\n";
    std::cout << "threads           = " << cfg.n_threads << "\n";
    std::cout << "max_cache_entries = " << cfg.max_cache_entries << "\n";
    std::cout << "n_predict         = " << cfg.n_predict << "\n";
    std::cout << "workload_mode     = " << cfg.workload_mode << "\n";
    std::cout << "num_prefixes      = " << cfg.num_prefixes << "\n";
    std::cout << "num_requests      = " << cfg.num_requests << "\n";
    std::cout << "hot_prefix_count  = " << cfg.hot_prefix_count << "\n";
    std::cout << "hot_prefix_ratio  = " << cfg.hot_prefix_ratio << "\n";
    std::cout << "------------------------------------------------------------\n";

    std::cout << "[prefixes]\n";
    for (const auto& p : prefixes) {
        std::cout
            << "name=" << p.prefix_name
            << " len=" << p.prefix_len
            << " tokens=" << p.prefix_tokens.size()
            << " hash=" << p.prefix_hash
            << "\n";
    }

    std::cout << "------------------------------------------------------------\n";
    std::cout << "[query]\n";
    std::cout << "name=" << query.query_name
              << " tokens=" << query.query_tokens.size()
              << "\n";

    std::cout << "------------------------------------------------------------\n";
    std::cout << "[planned request sequence]\n";

    const size_t preview_count = std::min<size_t>(request_sequence.size(), 30);

    for (size_t i = 0; i < preview_count; ++i) {
        const int prefix_index = request_sequence[i];
        std::cout
            << (i + 1) << ". "
            << prefixes.at(static_cast<size_t>(prefix_index)).prefix_name
            << " + " << query.query_name
            << "\n";
    }

    if (request_sequence.size() > preview_count) {
        std::cout << "... total_requests=" << request_sequence.size() << "\n";
    }
    std::cout << "============================================================\n";
}

void print_request_result(
    int step,
    const PrefixWorkloadItem& prefix,
    const RunResult& baseline,
    const CachedRequestResult& cached,
    bool match
) {
    std::cout << "------------------------------------------------------------\n";
    std::cout << "[request] step=" << step
              << " prefix=" << prefix.prefix_name
              << " prefix_len=" << prefix.prefix_tokens.size()
              << "\n";

    std::cout << "[cache]   "
              << (cached.hit ? "HIT" : "MISS")
              << " cache_seq_id=" << cached.cache_seq_id
              << " worker_seq_id=" << cached.worker_seq_id;

    if (cached.evicted) {
        std::cout << " evicted_hash=" << cached.evicted_hash
                  << " evicted_seq_id=" << cached.evicted_seq_id;
    }

    std::cout << "\n";

    std::cout << "[timing]  "
              << "prefix_build_ms=" << cached.prefix_build_ms
              << " seq_copy_ms=" << cached.seq_copy_ms
              << " query_eval_ms=" << cached.query_eval_ms
              << " request_prefill_ms=" << cached.request_prefill_ms
              << " cached_ttft_ms=" << cached.decode.ttft_ms
              << " cached_tpot_ms=" << cached.decode.tpot_ms
              << "\n";

    std::cout << "[baseline] "
              << "prompt_eval_ms=" << baseline.prompt_eval.eval_ms
              << " ttft_ms=" << baseline.decode.ttft_ms
              << " tpot_ms=" << baseline.decode.tpot_ms
              << "\n";

    std::cout << "[correctness] "
              << "match=" << (match ? "true" : "false")
              << " common_prefix_tokens="
              << common_prefix_len(
                     baseline.decode.generated_tokens,
                     cached.decode.generated_tokens
                 )
              << " baseline_generated=" << baseline.decode.generated_tokens.size()
              << " cached_generated=" << cached.decode.generated_tokens.size()
              << "\n";
}

double safe_div(double a, double b) {
    return b > 0.0 ? a / b : 0.0;
}

std::string csv_escape(const std::string& s) {
    bool need_quote = false;

    for (char c : s) {
        if (c == ',' || c == '"' || c == '\n' || c == '\r') {
            need_quote = true;
            break;
        }
    }

    if (!need_quote) {
        return s;
    }

    std::string out;
    out.push_back('"');

    for (char c : s) {
        if (c == '"') {
            out += "\"\"";
        } else {
            out.push_back(c);
        }
    }

    out.push_back('"');
    return out;
}

void append_csv_request(
    const Config& cfg,
    int step,
    const PrefixWorkloadItem& prefix,
    const QueryWorkloadItem& query,
    const RunResult& baseline,
    const CachedRequestResult& cached,
    bool match
) {
    if (cfg.csv_out.empty()) {
        return;
    }

    bool need_header = true;
    {
        std::ifstream check(cfg.csv_out);
        if (check.good() && check.peek() != std::ifstream::traits_type::eof()) {
            need_header = false;
        }
    }

    std::ofstream ofs(cfg.csv_out, std::ios::app);
    if (!ofs) {
        throw std::runtime_error("failed to open csv_out: " + cfg.csv_out);
    }

    const double ttft_speedup =
        safe_div(baseline.decode.ttft_ms, cached.decode.ttft_ms);

    const double effective_prefill_speedup =
        safe_div(baseline.prompt_eval.eval_ms, cached.effective_prefill_ms);

    const double request_prefill_speedup =
        safe_div(baseline.prompt_eval.eval_ms, cached.request_prefill_ms);

    if (need_header) {
        ofs
            << "case_name,repeat_id,step,"
            << "max_cache_entries,prefix_name,prefix_len,query_tokens,n_predict,"
            << "hit,miss,evicted,cache_seq_id,worker_seq_id,evicted_seq_id,"
            << "prefix_build_ms,seq_copy_ms,query_eval_ms,"
            << "effective_prefill_ms,request_prefill_ms,"
            << "baseline_prompt_eval_ms,baseline_ttft_ms,baseline_tpot_ms,"
            << "cached_ttft_ms,cached_tpot_ms,"
            << "ttft_speedup,effective_prefill_speedup,request_prefill_speedup,"
            << "match,common_prefix_tokens,baseline_generated_tokens,cached_generated_tokens"
            << "\n";
    }

    ofs
        << csv_escape(cfg.case_name) << ","
        << cfg.repeat_id << ","
        << step << ","
        << cfg.max_cache_entries << ","
        << csv_escape(prefix.prefix_name) << ","
        << prefix.prefix_tokens.size() << ","
        << query.query_tokens.size() << ","
        << cfg.n_predict << ","
        << (cached.hit ? 1 : 0) << ","
        << (cached.hit ? 0 : 1) << ","
        << (cached.evicted ? 1 : 0) << ","
        << cached.cache_seq_id << ","
        << cached.worker_seq_id << ","
        << cached.evicted_seq_id << ","
        << cached.prefix_build_ms << ","
        << cached.seq_copy_ms << ","
        << cached.query_eval_ms << ","
        << cached.effective_prefill_ms << ","
        << cached.request_prefill_ms << ","
        << baseline.prompt_eval.eval_ms << ","
        << baseline.decode.ttft_ms << ","
        << baseline.decode.tpot_ms << ","
        << cached.decode.ttft_ms << ","
        << cached.decode.tpot_ms << ","
        << ttft_speedup << ","
        << effective_prefill_speedup << ","
        << request_prefill_speedup << ","
        << (match ? 1 : 0) << ","
        << common_prefix_len(
               baseline.decode.generated_tokens,
               cached.decode.generated_tokens
           ) << ","
        << baseline.decode.generated_tokens.size() << ","
        << cached.decode.generated_tokens.size()
        << "\n";
}

void print_final_summary(const PrefixCacheManager& manager) {
    const PrefixCacheStats& s = manager.stats();

    const double hit_rate =
        s.requests > 0 ? static_cast<double>(s.hits) / static_cast<double>(s.requests) : 0.0;

    std::cout << "============================================================\n";
    std::cout << " PrefixCacheManager Real KV Summary\n";
    std::cout << "============================================================\n";
    std::cout << "requests  = " << s.requests << "\n";
    std::cout << "hits      = " << s.hits << "\n";
    std::cout << "misses    = " << s.misses << "\n";
    std::cout << "inserts   = " << s.inserts << "\n";
    std::cout << "evictions = " << s.evictions << "\n";
    std::cout << "hit_rate  = " << hit_rate << "\n";
    std::cout << "------------------------------------------------------------\n";
    manager.dump_entries();
    std::cout << "============================================================\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Config cfg = parse_args(argc, argv);

        llama_backend_init();

        llama_model_params model_params = llama_model_default_params();
        model_params.n_gpu_layers = cfg.n_gpu_layers;

        Timer load_timer;
        llama_model* model = llama_model_load_from_file(
            cfg.model_path.c_str(),
            model_params
        );
        const double model_load_ms = load_timer.elapsed_ms();

        if (!model) {
            throw std::runtime_error("failed to load model: " + cfg.model_path);
        }

        const llama_vocab* vocab = llama_model_get_vocab(model);

        const std::string prefix_text = read_text_file(cfg.prefix_file);
        const std::string query_text = read_text_file(cfg.query_file);

        const std::vector<llama_token> prefix_all =
            tokenize(vocab, prefix_text, true);

        QueryWorkloadItem query;
        query.query_name = "query_1";
        query.query_tokens = tokenize(vocab, query_text, false);

        const std::vector<PrefixWorkloadItem> prefixes =
            build_prefix_workload(cfg, prefix_all);

        const std::vector<int> request_sequence =
            build_request_sequence(cfg, static_cast<int>(prefixes.size()));

        for (const auto& p : prefixes) {
            const int full_tokens =
                static_cast<int>(p.prefix_tokens.size() + query.query_tokens.size());

            if (full_tokens + cfg.n_predict > cfg.n_ctx) {
                throw std::runtime_error(
                    "ctx too small for prefix: " + p.prefix_name
                );
            }
        }

        std::cout << "[info] model_load_ms = " << model_load_ms << "\n";
        std::cout << "[info] prefix_all_tokens = " << prefix_all.size() << "\n";

        print_workload_summary(cfg, prefixes, query, request_sequence);

        llama_context* cached_ctx = create_context(model, cfg);
        PrefixCacheManager manager(cfg.max_cache_entries);


        bool all_match = true;

        for (size_t i = 0; i < request_sequence.size(); ++i) {
            const int prefix_index = request_sequence[i];
            const PrefixWorkloadItem& prefix = prefixes.at(static_cast<size_t>(prefix_index));

            RunResult baseline = run_split_seq_baseline(
                model,
                vocab,
                cfg,
                prefix.prefix_tokens,
                query.query_tokens,
                manager.worker_seq_id()
            );

            CachedRequestResult cached = run_cached_request(
                cached_ctx,
                vocab,
                cfg,
                manager,
                prefix,
                query
            );

            const bool match = tokens_equal(
                baseline.decode.generated_tokens,
                cached.decode.generated_tokens
            );

            all_match = all_match && match;

            print_request_result(
                static_cast<int>(i + 1),
                prefix,
                baseline,
                cached,
                match
            );

            append_csv_request(
                cfg,
                static_cast<int>(i + 1),
                prefix,
                query,
                baseline,
                cached,
                match
            );

            if (!match) {
                print_token_mismatch(
                    vocab,
                    baseline.decode.generated_tokens,
                    cached.decode.generated_tokens
                );
            }

            manager.dump_entries();
        }

        print_final_summary(manager);

        std::cout << "[final correctness] all_match="
                  << (all_match ? "true" : "false") << "\n";

        llama_free(cached_ctx);
        llama_model_free(model);
        llama_backend_free();

        return all_match ? 0 : 2;

    } catch (const std::exception& e) {
        std::cerr << "[error] " << e.what() << "\n";
        return 1;
    }
}