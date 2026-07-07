#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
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

    struct Config {
        std::string model_path;
        std::string prefix_file = "prompts/cache/prefix_corpus_long.txt";
        std::string query_file  = "prompts/cache/query_1.txt";

        std::string csv_out;
        std::string case_name = "kv_seq_cache";
        int repeat_id = 0;

        int n_gpu_layers = 999;
        int n_ctx = 2048;
        int n_threads = 4;
        int prefix_tokens = 128;
        int n_predict = 32;
    };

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

    struct KvSeqCache {
        llama_seq_id cache_seq_id = 0;
        llama_seq_id worker_seq_id = 1;

        int prefix_len = 0;
        double prefix_build_ms = 0.0;
        llama_pos cache_pos_max = -1;
    };

    struct KvCachedResult {
        RunResult run;

        double seq_copy_ms = 0.0;
        double seq_remove_ms = 0.0;

        llama_pos worker_pos_max_after_copy = -1;
        llama_pos cache_pos_max_after_worker_remove = -1;
        bool worker_remove_ok = false;
    };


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

    void print_help(const char* prog) {
        std::cout
            << "Usage: " << prog << " --model <path> [options]\n\n"
            << "Options:\n"
            << "  --model <path>          GGUF model path\n"
            << "  --prefix-file <path>    Prefix corpus text file\n"
            << "  --query-file <path>     Query text file\n"
            << "  --prefix-tokens <int>   Number of prefix tokens to keep\n"
            << "  --n-predict <int>       Number of tokens to generate\n"
            << "  --ctx <int>             Context length\n"
            << "  --ngl <int>             Number of GPU layers\n"
            << "  --threads <int>         CPU threads\n"
            << "  --csv-out <path>        Append benchmark result to CSV\n"
            << "  --case-name <name>      Case name written to CSV\n"
            << "  --repeat-id <int>       Repeat id written to CSV\n"
            << "  --help                  Show help\n";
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
            } else if (arg == "--prefix-tokens") {
                cfg.prefix_tokens = std::stoi(require_value(arg));
            } else if (arg == "--n-predict") {
                cfg.n_predict = std::stoi(require_value(arg));
            } else if (arg == "--ctx") {
                cfg.n_ctx = std::stoi(require_value(arg));
            } else if (arg == "--ngl") {
                cfg.n_gpu_layers = std::stoi(require_value(arg));
            } else if (arg == "--threads") {
                cfg.n_threads = std::stoi(require_value(arg));
            } else if (arg == "--csv-out") {
                cfg.csv_out = require_value(arg);
            } else if (arg == "--case-name") {
                cfg.case_name = require_value(arg);
            } else if (arg == "--repeat-id") {
                cfg.repeat_id = std::stoi(require_value(arg));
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

        if (cfg.prefix_tokens <= 0) {
            throw std::runtime_error("--prefix-tokens must be positive");
        }

        if (cfg.n_predict <= 0) {
            throw std::runtime_error("--n-predict must be positive");
        }

        return cfg;
    }

    std::vector<llama_token> tokenize(
        const llama_vocab* vocab,
        const std::string& text,
        bool add_special
    ) {
        const int32_t text_len = static_cast<int32_t>(text.size());

        int32_t n = - llama_tokenize(
            vocab,
            text.c_str(),
            text_len,
            nullptr,
            0,
            add_special,
            true
        );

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

        if(n_actual <=0) {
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

    bool is_eog(const llama_vocab* vocab, llama_token token) {
        return llama_vocab_is_eog(vocab, token);
    }

    llama_context* create_context(llama_model* model, const Config& cfg) {
        llama_context_params ctx_params = llama_context_default_params();

        ctx_params.n_ctx = static_cast<uint32_t>(cfg.n_ctx);
        ctx_params.n_batch = static_cast<uint32_t>(cfg.n_ctx);
        ctx_params.n_seq_max = 2;
        ctx_params.n_threads = cfg.n_threads;
        ctx_params.n_threads_batch = cfg.n_threads;
        ctx_params.no_perf = false;

        llama_context* ctx = llama_init_from_model(model, ctx_params);

        if(!ctx) {
            throw std::runtime_error("failed to create llama context");
        }

        return ctx;
    }

    EvalStats eval_tokens(
        llama_context* ctx,
        const std::vector<llama_token>& tokens,
        int start_pos,
        llama_seq_id seq_id,
        bool logits_last
    ) {
        if(tokens.empty()) {
            return {};
        }

        llama_batch batch = llama_batch_init(
            static_cast<int32_t>(tokens.size()),
            0,
            1
        );

        batch.n_tokens = static_cast<int32_t>(tokens.size());

        for(int32_t i = 0; i < batch.n_tokens; ++i) {
            batch.token[i] = tokens[static_cast<size_t>(i)];
            batch.pos[i] = static_cast<llama_pos>(start_pos + i);
            
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = seq_id;

            batch.logits[i] = 0;
        }

        if(logits_last) {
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
        if(!sampler) {
            throw std::runtime_error("failed to create greedy sampler");
        }

        Timer total_decode_timer;

        for(int i = 0; i < n_predict; ++i) {
            Timer sample_timer;
            llama_token token = llama_sampler_sample(sampler, ctx, -1);
            const double sample_ms = sample_timer.elapsed_ms();

            if(i == 0) {
                result.first_sample_ms = sample_ms;
                result.ttft_ms = prefix_to_logits_ms + sample_ms;
            }

            if(is_eog(vocab, token)) {
                break;
            }

            result.generated_tokens.push_back(token);
            result.text += token_to_piece(vocab, token);

            if(i + 1 < n_predict) {
                std::vector<llama_token> one = { token };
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

        if(result.generated_tokens.size() > 1) {
            result.tpot_ms = 
                (result.total_decode_ms - result.first_sample_ms)/    
                static_cast<double>(result.generated_tokens.size() - 1);
        } else {
            result.tpot_ms = 0.0;
        }

        llama_sampler_free(sampler);
        return result;  
    }

    RunResult run_split_seq_baseline(
        llama_model* model,
        const llama_vocab* vocab,
        const Config& cfg,
        const std::vector<llama_token>& prefix_tokens,
        const std::vector<llama_token>& suffix_tokens,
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

        EvalStats suffix_eval = eval_tokens(
            ctx,
            suffix_tokens,
            static_cast<int32_t>(prefix_tokens.size()),
            worker_seq_id,
            true
        );

        result.prompt_eval.eval_ms = prefix_eval.eval_ms + suffix_eval.eval_ms;
        result.prompt_eval.n_tokens = 
            static_cast<int>(prefix_tokens.size() + suffix_tokens.size());
        
        result.decode = decode_greedy(
            ctx,
            vocab,
            static_cast<int>(prefix_tokens.size() + suffix_tokens.size()),
            cfg.n_predict,
            result.prompt_eval.eval_ms,
            worker_seq_id
        );

        result.output_text = result.decode.text;

        llama_free(ctx);
        return result;
    }

    KvSeqCache build_prefix_seq_cache(
        llama_context* ctx,
        const std::vector<llama_token>& prefix_tokens,
        llama_seq_id cache_seq_id,
        llama_seq_id worker_seq_id
    ) {
        llama_memory_t mem = llama_get_memory(ctx);

        llama_memory_seq_rm(mem, cache_seq_id, -1, -1);
        llama_memory_seq_rm(mem, worker_seq_id, -1, -1);

        KvSeqCache cache;
        cache.cache_seq_id = cache_seq_id;
        cache.worker_seq_id = worker_seq_id;
        cache.prefix_len = static_cast<int>(prefix_tokens.size());

        EvalStats prefix_eval = eval_tokens(
            ctx,
            prefix_tokens,
            0,
            cache_seq_id,
            false
        );

        cache.prefix_build_ms = prefix_eval.eval_ms;
        cache.cache_pos_max = llama_memory_seq_pos_max(mem,cache_seq_id);

        const llama_pos expected_pos_max = 
            static_cast<llama_pos>(cache.prefix_len - 1);

        if(cache.cache_pos_max != expected_pos_max) {
            throw std::runtime_error(
                "unexpected cache seq pos max: got=" +
                std::to_string(cache.cache_pos_max) +
                ", expected=" +
                std::to_string(expected_pos_max)
            );
        }
        return cache;
    }

    KvCachedResult run_kv_sequence_cached(
        llama_context* ctx,
        const llama_vocab* vocab,
        const Config& cfg,
        const KvSeqCache& cache,
        const std::vector<llama_token>& suffix_tokens
    ) {
        llama_memory_t mem = llama_get_memory(ctx);

        KvCachedResult result;

        llama_memory_seq_rm(mem, cache.worker_seq_id, -1, -1);

        Timer copy_timer;
        llama_memory_seq_cp(
            mem,
            cache.cache_seq_id,
            cache.worker_seq_id,
            -1,
            -1
        );
        result.seq_copy_ms = copy_timer.elapsed_ms();

        result.worker_pos_max_after_copy = 
            llama_memory_seq_pos_max(mem, cache.worker_seq_id);

        const llama_pos expected_worker_pos_max =
            static_cast<llama_pos>(cache.prefix_len - 1);
            
        if(result.worker_pos_max_after_copy != expected_worker_pos_max) {
            throw std::runtime_error(
                "unexpected cache seq pos max: got=" +
                std::to_string(result.worker_pos_max_after_copy) +
                ", expected=" +
                std::to_string(expected_worker_pos_max)
            );
        }

        EvalStats suffix_eval = eval_tokens(
            ctx,
            suffix_tokens,
            cache.prefix_len,
            cache.worker_seq_id,
            true
        );

        result.run.prompt_eval = suffix_eval;

        const double cached_to_logits_ms = 
            result.seq_copy_ms + suffix_eval.eval_ms;
        
        result.run.decode = decode_greedy(
            ctx,
            vocab,
            cache.prefix_len + static_cast<int>(suffix_tokens.size()),
            cfg.n_predict,
            cached_to_logits_ms,
            cache.worker_seq_id
        );

        result.run.output_text = result.run.decode.text;

        Timer remove_timer;
        result.worker_remove_ok = 
            llama_memory_seq_rm(mem, cache.worker_seq_id, -1, -1);
        result.seq_remove_ms = remove_timer.elapsed_ms();

        result.cache_pos_max_after_worker_remove =
            llama_memory_seq_pos_max(mem, cache.cache_seq_id);

        return result;  
    }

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
        const std::string& lhs_name,
        const std::vector<llama_token>& lhs,
        const std::string& rhs_name,
        const std::vector<llama_token>& rhs
    ) {
        const size_t n = std::min(lhs.size(), rhs.size());

        for (size_t i = 0; i < n; ++i) {
            if (lhs[i] != rhs[i]) {
                std::cout << "\n[token mismatch: " << lhs_name << " vs " << rhs_name << "]\n";
                std::cout << "index          = " << i << "\n";
                std::cout << lhs_name << "_id    = " << lhs[i] << "\n";
                std::cout << rhs_name << "_id    = " << rhs[i] << "\n";
                std::cout << lhs_name << "_piece = [" << token_to_piece(vocab, lhs[i]) << "]\n";
                std::cout << rhs_name << "_piece = [" << token_to_piece(vocab, rhs[i]) << "]\n";
                return;
            }
        }

        if (lhs.size() != rhs.size()) {
            std::cout << "\n[token length mismatch: " << lhs_name << " vs " << rhs_name << "]\n";
            std::cout << lhs_name << "_size = " << lhs.size() << "\n";
            std::cout << rhs_name << "_size = " << rhs.size() << "\n";
        }
    }

    double safe_div(double a, double b) {
        if (b <= 0.0) {
            return 0.0;
        }
        return a / b;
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
        out.reserve(s.size() + 2);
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

    void append_csv_result(
        const Config& cfg,
        const KvSeqCache& cache,
        const RunResult& split_ref,
        const KvCachedResult& kv_cached,
        bool split_vs_kv_match,
        int prefix_tokens,
        int suffix_tokens,
        int full_tokens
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

        const double kv_effective_prefill_ms =
            kv_cached.seq_copy_ms + kv_cached.run.prompt_eval.eval_ms;

        const double split_to_kv_ttft_speedup =
            safe_div(split_ref.decode.ttft_ms, kv_cached.run.decode.ttft_ms);

        const double split_to_kv_eval_speedup =
            safe_div(split_ref.prompt_eval.eval_ms, kv_effective_prefill_ms);

        if (need_header) {
            ofs
                << "case_name,"
                << "repeat_id,"
                << "model_path,"
                << "prefix_file,"
                << "query_file,"
                << "ctx,"
                << "ngl,"
                << "threads,"
                << "prefix_tokens,"
                << "suffix_tokens,"
                << "full_tokens,"
                << "n_predict,"
                << "cache_seq_id,"
                << "worker_seq_id,"
                << "cache_pos_max,"
                << "worker_pos_max_after_copy,"
                << "prefix_build_ms,"
                << "seq_copy_ms,"
                << "cached_suffix_eval_ms,"
                << "kv_effective_prefill_ms,"
                << "seq_remove_ms,"
                << "worker_remove_ok,"
                << "split_prompt_eval_ms,"
                << "split_ttft_ms,"
                << "split_tpot_ms,"
                << "kv_cached_ttft_ms,"
                << "kv_cached_tpot_ms,"
                << "split_to_kv_ttft_speedup,"
                << "split_to_kv_eval_speedup,"
                << "split_vs_kv_match,"
                << "split_vs_kv_common_prefix_tokens,"
                << "split_generated_tokens,"
                << "kv_cached_generated_tokens"
                << "\n";
        }

        ofs
            << csv_escape(cfg.case_name) << ","
            << cfg.repeat_id << ","
            << csv_escape(cfg.model_path) << ","
            << csv_escape(cfg.prefix_file) << ","
            << csv_escape(cfg.query_file) << ","
            << cfg.n_ctx << ","
            << cfg.n_gpu_layers << ","
            << cfg.n_threads << ","
            << prefix_tokens << ","
            << suffix_tokens << ","
            << full_tokens << ","
            << cfg.n_predict << ","
            << cache.cache_seq_id << ","
            << cache.worker_seq_id << ","
            << cache.cache_pos_max << ","
            << kv_cached.worker_pos_max_after_copy << ","
            << cache.prefix_build_ms << ","
            << kv_cached.seq_copy_ms << ","
            << kv_cached.run.prompt_eval.eval_ms << ","
            << kv_effective_prefill_ms << ","
            << kv_cached.seq_remove_ms << ","
            << (kv_cached.worker_remove_ok ? 1 : 0) << ","
            << split_ref.prompt_eval.eval_ms << ","
            << split_ref.decode.ttft_ms << ","
            << split_ref.decode.tpot_ms << ","
            << kv_cached.run.decode.ttft_ms << ","
            << kv_cached.run.decode.tpot_ms << ","
            << split_to_kv_ttft_speedup << ","
            << split_to_kv_eval_speedup << ","
            << (split_vs_kv_match ? 1 : 0) << ","
            << common_prefix_len(split_ref.decode.generated_tokens, kv_cached.run.decode.generated_tokens) << ","
            << split_ref.decode.generated_tokens.size() << ","
            << kv_cached.run.decode.generated_tokens.size()
            << "\n";
    }

    void print_summary(
        const Config& cfg,
        const KvSeqCache& cache,
        const RunResult& split_ref,
        const KvCachedResult& kv_cached,
        bool split_vs_kv_match,
        int prefix_tokens,
        int suffix_tokens,
        int full_tokens
    ) {
        const double kv_effective_prefill_ms =
            kv_cached.seq_copy_ms + kv_cached.run.prompt_eval.eval_ms;

        const double split_to_kv_ttft_speedup =
            safe_div(split_ref.decode.ttft_ms, kv_cached.run.decode.ttft_ms);

        const double split_to_kv_eval_speedup =
            safe_div(split_ref.prompt_eval.eval_ms, kv_effective_prefill_ms);

        std::cout << "\n";
        std::cout << "============================================================\n";
        std::cout << " KV Sequence Prefix Cache Smoke Test Summary\n";
        std::cout << "============================================================\n";
        std::cout << "model_path                         = " << cfg.model_path << "\n";
        std::cout << "prefix_file                        = " << cfg.prefix_file << "\n";
        std::cout << "query_file                         = " << cfg.query_file << "\n";
        std::cout << "ctx                                = " << cfg.n_ctx << "\n";
        std::cout << "ngl                                = " << cfg.n_gpu_layers << "\n";
        std::cout << "threads                            = " << cfg.n_threads << "\n";
        std::cout << "prefix_tokens                      = " << prefix_tokens << "\n";
        std::cout << "suffix_tokens                      = " << suffix_tokens << "\n";
        std::cout << "full_tokens                        = " << full_tokens << "\n";
        std::cout << "n_predict                          = " << cfg.n_predict << "\n";

        std::cout << "------------------------------------------------------------\n";
        std::cout << "[sequence ids]\n";
        std::cout << "cache_seq_id                       = " << cache.cache_seq_id << "\n";
        std::cout << "worker_seq_id                      = " << cache.worker_seq_id << "\n";
        std::cout << "cache_pos_max                      = " << cache.cache_pos_max << "\n";
        std::cout << "worker_pos_max_after_copy          = " << kv_cached.worker_pos_max_after_copy << "\n";

        std::cout << "------------------------------------------------------------\n";
        std::cout << "[kv sequence cache]\n";
        std::cout << "prefix_build_ms                    = " << cache.prefix_build_ms << "\n";
        std::cout << "seq_copy_ms                        = " << kv_cached.seq_copy_ms << "\n";
        std::cout << "cached_suffix_eval_ms              = " << kv_cached.run.prompt_eval.eval_ms << "\n";
        std::cout << "kv_effective_prefill_ms            = " << kv_effective_prefill_ms << "\n";
        std::cout << "seq_remove_ms                      = " << kv_cached.seq_remove_ms << "\n";
        std::cout << "worker_remove_ok                   = " << (kv_cached.worker_remove_ok ? "true" : "false") << "\n";
        std::cout << "cache_pos_max_after_worker_remove  = " << kv_cached.cache_pos_max_after_worker_remove << "\n";

        std::cout << "------------------------------------------------------------\n";
        std::cout << "[reference split baseline]\n";
        std::cout << "split_prompt_eval_ms               = " << split_ref.prompt_eval.eval_ms << "\n";
        std::cout << "split_ttft_ms                      = " << split_ref.decode.ttft_ms << "\n";
        std::cout << "split_tpot_ms                      = " << split_ref.decode.tpot_ms << "\n";

        std::cout << "------------------------------------------------------------\n";
        std::cout << "[kv cached]\n";
        std::cout << "kv_cached_ttft_ms                  = " << kv_cached.run.decode.ttft_ms << "\n";
        std::cout << "kv_cached_tpot_ms                  = " << kv_cached.run.decode.tpot_ms << "\n";
        std::cout << "split_to_kv_ttft_speedup           = " << split_to_kv_ttft_speedup << "\n";
        std::cout << "split_to_kv_eval_speedup           = " << split_to_kv_eval_speedup << "\n";

        std::cout << "------------------------------------------------------------\n";
        std::cout << "[correctness]\n";
        std::cout << "split_vs_kv_match                  = " << (split_vs_kv_match ? "true" : "false") << "\n";
        std::cout << "split_vs_kv_common_prefix_tokens   = "
                << common_prefix_len(split_ref.decode.generated_tokens, kv_cached.run.decode.generated_tokens) << "\n";
        std::cout << "split_generated_tokens             = " << split_ref.decode.generated_tokens.size() << "\n";
        std::cout << "kv_cached_generated_tokens         = " << kv_cached.run.decode.generated_tokens.size() << "\n";
        std::cout << "============================================================\n";

        std::cout << "\n[split seq baseline output]\n";
        std::cout << split_ref.output_text << "\n";

        std::cout << "\n[kv sequence cached output]\n";
        std::cout << kv_cached.run.output_text << "\n";
    }

}  // namespace

int main(int argc, char** argv) {
    try {
        Config cfg = parse_args(argc, argv);

        llama_backend_init();

        llama_model_params model_params = llama_model_default_params();
        model_params.n_gpu_layers = cfg.n_gpu_layers;

        llama_model* model = llama_model_load_from_file(
            cfg.model_path.c_str(),
            model_params
        );

        if(!model) {
            throw std::runtime_error("failed to load model: " + cfg.model_path);
        }

        const llama_vocab* vocab = llama_model_get_vocab(model);

        const std::string prefix_text = read_text_file(cfg.prefix_file);
        const std::string query_text = read_text_file(cfg.query_file);

        std::vector<llama_token> prefix_all = tokenize(vocab, prefix_text, true);

        if(static_cast<int>(prefix_all.size()) < cfg.prefix_tokens) {
            throw std::runtime_error(
                "prefix corpus does not have enough tokens. available=" +
                std::to_string(prefix_all.size()) +
                ", required=" +
                std::to_string(cfg.prefix_tokens)
            );
        }

        std::vector<llama_token> prefix_tokens(
            prefix_all.begin(),
            prefix_all.begin() + cfg.prefix_tokens
        );

        std::vector<llama_token> suffix_tokens = tokenize(vocab, query_text, false);

        const int full_tokens = 
            static_cast<int>(prefix_tokens.size() + suffix_tokens.size());

        if(full_tokens + cfg.n_predict > cfg.n_ctx) {
            throw std::runtime_error("ctx too small: full_tokens + n_predict exceeds n_ctx");
        }

        const llama_seq_id cache_seq_id = 0;
        const llama_seq_id worker_seq_id = 1;

        std::cout << "[info] loaded model\n";
        std::cout << "[info] prefix_all_tokens = " << prefix_all.size() << "\n";
        std::cout << "[info] prefix_tokens     = " << prefix_tokens.size() << "\n";
        std::cout << "[info] suffix_tokens     = " << suffix_tokens.size() << "\n";
        std::cout << "[info] full_tokens       = " << full_tokens << "\n";

        //run reference baseline
        RunResult split_ref = run_split_seq_baseline(
            model,
            vocab,
            cfg,
            prefix_tokens,
            suffix_tokens,
            worker_seq_id
        );

        //run cached baseline
        llama_context* kv_ctx = create_context(model, cfg);

        KvSeqCache cache = build_prefix_seq_cache(
            kv_ctx,
            prefix_tokens,
            cache_seq_id,
            worker_seq_id
        );

        KvCachedResult kv_cached = run_kv_sequence_cached(
            kv_ctx,
            vocab,
            cfg,
            cache,
            suffix_tokens
        );

        const bool split_vs_kv_match = tokens_equal(
            split_ref.decode.generated_tokens,
            kv_cached.run.decode.generated_tokens
        );

        if(!split_vs_kv_match) {
            print_token_mismatch(
                vocab,
                "split",
                split_ref.decode.generated_tokens,
                "kv",
                kv_cached.run.decode.generated_tokens
            );
        }

        print_summary(
            cfg,
            cache,
            split_ref,
            kv_cached,
            split_vs_kv_match,
            static_cast<int>(prefix_tokens.size()),
            static_cast<int>(suffix_tokens.size()),
            full_tokens
        );

        append_csv_result(
            cfg,
            cache,
            split_ref,
            kv_cached,
            split_vs_kv_match,
            static_cast<int>(prefix_tokens.size()),
            static_cast<int>(suffix_tokens.size()),
            full_tokens
        );

        llama_free(kv_ctx);
        llama_model_free(model);
        llama_backend_free();

        return split_vs_kv_match ? 0 : 2;

    } catch (const std::exception& e) {
        std::cerr << "[error] " << e.what() << "\n";
        return 1;
    }

}