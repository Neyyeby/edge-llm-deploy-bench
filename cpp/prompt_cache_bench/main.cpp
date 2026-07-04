#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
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

    void reset() {
        start_ = std::chrono::steady_clock::now();
    }

    double elapsed_ms() const {
        const auto end = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(end - start_).count();
    }

private:
    std::chrono::steady_clock::time_point start_;
};

struct Config {
    std::string model_path;
    std::string prefix_file = "prompts/cache/prefix_corpus.txt";
    std::string query_file  = "prompts/cache/query_1.txt";

    std::string case_name = "prompt_cache_case";
    std::string model_name = "unknown_model";
    std::string model_size = "unknown_size";
    std::string quant = "unknown_quant";
    std::string csv_output;

    int n_gpu_layers = 999;
    int n_ctx = 2048;
    int n_threads = 4;
    int prefix_tokens = 512;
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

struct PrefixState {
    std::vector<uint8_t> data;
    double prefix_prefill_ms = 0.0;
    double state_save_ms = 0.0;
    double state_size_mb = 0.0;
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
        << "  --help                  Show help\n"
        << "  --case-name <name>      Benchmark case name\n"
        << "  --model-name <name>     Short model name\n"
        << "  --model-size <size>     Model size label\n"
        << "  --quant <quant>         Quantization label\n"
        << "  --csv-output <path>     Append one summary row to CSV\n";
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
        } else if (arg == "--case-name") {
            cfg.case_name = require_value(arg);
        } else if (arg == "--model-name") {
            cfg.model_name = require_value(arg);
        } else if (arg == "--model-size") {
            cfg.model_size = require_value(arg);
        } else if (arg == "--quant") {
            cfg.quant = require_value(arg);
        } else if (arg == "--csv-output") {
            cfg.csv_output = require_value(arg);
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

    if (cfg.n_ctx <= 0) {
        throw std::runtime_error("--ctx must be positive");
    }

    return cfg;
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

bool is_eog(const llama_vocab* vocab, llama_token token) {
    return llama_vocab_is_eog(vocab, token);
}

llama_context* create_context(llama_model* model, const Config& cfg) {
    llama_context_params ctx_params = llama_context_default_params();

    ctx_params.n_ctx = static_cast<uint32_t>(cfg.n_ctx);
    ctx_params.n_batch = static_cast<uint32_t>(cfg.n_ctx);
    ctx_params.n_threads = cfg.n_threads;
    ctx_params.n_threads_batch = cfg.n_threads;
    ctx_params.no_perf = false;

    llama_context* ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) {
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

        if (is_eog(vocab, token)) {
            break;
        }

        result.generated_tokens.push_back(token);
        result.text += token_to_piece(vocab, token);

        if (i + 1 < n_predict) {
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

RunResult run_baseline_full_prefill(
    llama_model* model,
    const llama_vocab* vocab,
    const Config& cfg,
    const std::vector<llama_token>& full_tokens
) {
    llama_context* ctx = create_context(model, cfg);

    RunResult result;

    result.prompt_eval = eval_tokens(
        ctx,
        full_tokens,
        0,
        0,
        true
    );

    result.decode = decode_greedy(
        ctx,
        vocab,
        static_cast<int>(full_tokens.size()),
        cfg.n_predict,
        result.prompt_eval.eval_ms,
        0
    );

    result.output_text = result.decode.text;

    llama_free(ctx);
    return result;
}

RunResult run_split_no_cache_baseline(
    llama_model* model,
    const llama_vocab* vocab,
    const Config& cfg,
    const std::vector<llama_token>& prefix_tokens,
    const std::vector<llama_token>& suffix_tokens
) {
    llama_context* ctx = create_context(model, cfg);

    RunResult result;

    EvalStats prefix_eval = eval_tokens(
        ctx,
        prefix_tokens,
        0,
        0,
        true
    );

    EvalStats suffix_eval = eval_tokens(
        ctx,
        suffix_tokens,
        static_cast<int>(prefix_tokens.size()),
        0,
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
        0
    );

    result.output_text = result.decode.text;

    llama_free(ctx);
    return result;
}

PrefixState build_prefix_state(
    llama_context* ctx,
    const std::vector<llama_token>& prefix_tokens
) {
    PrefixState state;

    EvalStats prefix_eval = eval_tokens(
        ctx,
        prefix_tokens,
        0,
        0,
        true
    );

    state.prefix_prefill_ms = prefix_eval.eval_ms;

    const size_t state_size = llama_state_get_size(ctx);
    state.data.resize(state_size);

    Timer save_timer;
    const size_t copied = llama_state_get_data(
        ctx,
        state.data.data(),
        state.data.size()
    );
    state.state_save_ms = save_timer.elapsed_ms();

    if (copied != state_size) {
        throw std::runtime_error(
            "llama_state_get_data size mismatch: copied=" +
            std::to_string(copied) +
            ", expected=" +
            std::to_string(state_size)
        );
    }

    state.data.resize(copied);
    state.state_size_mb =
        static_cast<double>(copied) / 1024.0 / 1024.0;

    return state;
}

RunResult run_cached_from_state(
    llama_context* ctx,
    const llama_vocab* vocab,
    const Config& cfg,
    const PrefixState& state,
    const std::vector<llama_token>& suffix_tokens,
    int prefix_len,
    double& state_restore_ms
) {
    Timer restore_timer;

    const size_t read = llama_state_set_data(
        ctx,
        state.data.data(),
        state.data.size()
    );

    state_restore_ms = restore_timer.elapsed_ms();

    if (read != state.data.size()) {
        throw std::runtime_error(
            "llama_state_set_data incomplete: read=" +
            std::to_string(read) +
            ", expected=" +
            std::to_string(state.data.size())
        );
    }

    RunResult result;

    result.prompt_eval = eval_tokens(
        ctx,
        suffix_tokens,
        prefix_len,
        0,
        true
    );

    const double cached_to_logits_ms =
        state_restore_ms + result.prompt_eval.eval_ms;

    result.decode = decode_greedy(
        ctx,
        vocab,
        prefix_len + static_cast<int>(suffix_tokens.size()),
        cfg.n_predict,
        cached_to_logits_ms,
        0
    );

    result.output_text = result.decode.text;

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


std::string bool_str(bool value) {
    return value ? "true" : "false";
}

std::string csv_escape(const std::string& value) {
    bool need_quote = false;

    for (char c : value) {
        if (c == ',' || c == '"' || c == '\n' || c == '\r') {
            need_quote = true;
            break;
        }
    }

    if (!need_quote) {
        return value;
    }

    std::string out = "\"";

    for (char c : value) {
        if (c == '"') {
            out += "\"\"";
        } else {
            out += c;
        }
    }

    out += "\"";
    return out;
}

bool file_exists(const std::string& path) {
    std::ifstream ifs(path);
    return ifs.good();
}

void write_csv_summary(
    const Config& cfg,
    const PrefixState& prefix_state,
    const RunResult& full_baseline,
    const RunResult& split_baseline,
    const RunResult& cached,
    double cached_restore_ms,
    bool full_vs_split_match,
    bool split_vs_cached_match,
    bool full_vs_cached_match,
    int full_tokens,
    int prefix_tokens,
    int suffix_tokens
) {
    if (cfg.csv_output.empty()) {
        return;
    }

    const bool write_header = !file_exists(cfg.csv_output);

    std::ofstream ofs(cfg.csv_output, std::ios::app);
    if (!ofs) {
        throw std::runtime_error("failed to open csv output: " + cfg.csv_output);
    }

    const bool state_snapshot_correct = split_vs_cached_match;

    const double cached_restore_plus_suffix_ms =
        cached_restore_ms + cached.prompt_eval.eval_ms;

    const double full_to_cached_suffix_prefill_speedup =
        safe_div(full_baseline.prompt_eval.eval_ms, cached.prompt_eval.eval_ms);

    const double full_to_cached_effective_prefill_speedup =
        safe_div(full_baseline.prompt_eval.eval_ms, cached_restore_plus_suffix_ms);

    const double full_to_cached_ttft_speedup =
        safe_div(full_baseline.decode.ttft_ms, cached.decode.ttft_ms);

    const double split_to_cached_ttft_speedup =
        safe_div(split_baseline.decode.ttft_ms, cached.decode.ttft_ms);

    if (write_header) {
        ofs
            << "case_name,"
            << "model_name,model_size,quant,model_path,"
            << "prefix_file,query_file,"
            << "ctx,ngl,threads,prefix_tokens_requested,prefix_tokens_used,suffix_tokens,full_tokens,n_predict,"
            << "prefix_prefill_ms,state_size_mb,state_save_ms,state_restore_ms,cached_restore_plus_suffix_ms,"
            << "full_batch_prompt_eval_ms,split_prompt_eval_ms,cached_suffix_eval_ms,"
            << "full_to_cached_suffix_prefill_speedup,full_to_cached_effective_prefill_speedup,"
            << "full_batch_ttft_ms,split_ttft_ms,cached_ttft_ms,"
            << "full_to_cached_ttft_speedup,split_to_cached_ttft_speedup,"
            << "full_batch_tpot_ms,split_tpot_ms,cached_tpot_ms,"
            << "full_batch_generated_tokens,split_generated_tokens,cached_generated_tokens,"
            << "full_vs_split_match,split_vs_cached_match,full_vs_cached_match,state_snapshot_correct,"
            << "full_vs_split_common_prefix_tokens,split_vs_cached_common_prefix_tokens,full_vs_cached_common_prefix_tokens"
            << "\n";
    }

    ofs
        << csv_escape(cfg.case_name) << ","
        << csv_escape(cfg.model_name) << ","
        << csv_escape(cfg.model_size) << ","
        << csv_escape(cfg.quant) << ","
        << csv_escape(cfg.model_path) << ","
        << csv_escape(cfg.prefix_file) << ","
        << csv_escape(cfg.query_file) << ","
        << cfg.n_ctx << ","
        << cfg.n_gpu_layers << ","
        << cfg.n_threads << ","
        << cfg.prefix_tokens << ","
        << prefix_tokens << ","
        << suffix_tokens << ","
        << full_tokens << ","
        << cfg.n_predict << ","
        << prefix_state.prefix_prefill_ms << ","
        << prefix_state.state_size_mb << ","
        << prefix_state.state_save_ms << ","
        << cached_restore_ms << ","
        << cached_restore_plus_suffix_ms << ","
        << full_baseline.prompt_eval.eval_ms << ","
        << split_baseline.prompt_eval.eval_ms << ","
        << cached.prompt_eval.eval_ms << ","
        << full_to_cached_suffix_prefill_speedup << ","
        << full_to_cached_effective_prefill_speedup << ","
        << full_baseline.decode.ttft_ms << ","
        << split_baseline.decode.ttft_ms << ","
        << cached.decode.ttft_ms << ","
        << full_to_cached_ttft_speedup << ","
        << split_to_cached_ttft_speedup << ","
        << full_baseline.decode.tpot_ms << ","
        << split_baseline.decode.tpot_ms << ","
        << cached.decode.tpot_ms << ","
        << full_baseline.decode.generated_tokens.size() << ","
        << split_baseline.decode.generated_tokens.size() << ","
        << cached.decode.generated_tokens.size() << ","
        << bool_str(full_vs_split_match) << ","
        << bool_str(split_vs_cached_match) << ","
        << bool_str(full_vs_cached_match) << ","
        << bool_str(state_snapshot_correct) << ","
        << common_prefix_len(full_baseline.decode.generated_tokens, split_baseline.decode.generated_tokens) << ","
        << common_prefix_len(split_baseline.decode.generated_tokens, cached.decode.generated_tokens) << ","
        << common_prefix_len(full_baseline.decode.generated_tokens, cached.decode.generated_tokens)
        << "\n";
}

void print_result_summary(
    const Config& cfg,
    const PrefixState& prefix_state,
    const RunResult& full_baseline,
    const RunResult& split_baseline,
    const RunResult& cached,
    double cached_restore_ms,
    bool full_vs_split_match,
    bool split_vs_cached_match,
    bool full_vs_cached_match,
    int full_tokens,
    int prefix_tokens,
    int suffix_tokens
) {
    const bool state_snapshot_correct = split_vs_cached_match;

    const double cached_restore_plus_suffix_ms =
        cached_restore_ms + cached.prompt_eval.eval_ms;

    const double full_to_cached_suffix_prefill_speedup =
        safe_div(full_baseline.prompt_eval.eval_ms, cached.prompt_eval.eval_ms);

    const double full_to_cached_effective_prefill_speedup =
        safe_div(full_baseline.prompt_eval.eval_ms, cached_restore_plus_suffix_ms);

    const double full_to_cached_ttft_speedup =
        safe_div(full_baseline.decode.ttft_ms, cached.decode.ttft_ms);

    const double split_to_cached_ttft_speedup =
        safe_div(split_baseline.decode.ttft_ms, cached.decode.ttft_ms);

    std::cout << "\n";
    std::cout << "============================================================\n";
    std::cout << " Prompt Cache State Snapshot Smoke Test Summary\n";
    std::cout << "============================================================\n";

    std::cout << "model_path                              = " << cfg.model_path << "\n";
    std::cout << "prefix_file                             = " << cfg.prefix_file << "\n";
    std::cout << "query_file                              = " << cfg.query_file << "\n";
    std::cout << "ctx                                     = " << cfg.n_ctx << "\n";
    std::cout << "ngl                                     = " << cfg.n_gpu_layers << "\n";
    std::cout << "threads                                 = " << cfg.n_threads << "\n";
    std::cout << "prefix_tokens_requested                 = " << cfg.prefix_tokens << "\n";
    std::cout << "prefix_tokens_used                      = " << prefix_tokens << "\n";
    std::cout << "suffix_tokens                           = " << suffix_tokens << "\n";
    std::cout << "full_tokens                             = " << full_tokens << "\n";
    std::cout << "n_predict                               = " << cfg.n_predict << "\n";

    std::cout << "------------------------------------------------------------\n";
    std::cout << "[state snapshot]\n";
    std::cout << "prefix_prefill_ms                       = " << prefix_state.prefix_prefill_ms << "\n";
    std::cout << "state_size_mb                           = " << prefix_state.state_size_mb << "\n";
    std::cout << "state_save_ms                           = " << prefix_state.state_save_ms << "\n";
    std::cout << "state_restore_ms                        = " << cached_restore_ms << "\n";
    std::cout << "cached_restore_plus_suffix_ms           = " << cached_restore_plus_suffix_ms << "\n";

    std::cout << "------------------------------------------------------------\n";
    std::cout << "[prefill / query eval]\n";
    std::cout << "full_batch_prompt_eval_ms               = " << full_baseline.prompt_eval.eval_ms << "\n";
    std::cout << "split_prompt_eval_ms                    = " << split_baseline.prompt_eval.eval_ms << "\n";
    std::cout << "cached_suffix_eval_ms                   = " << cached.prompt_eval.eval_ms << "\n";
    std::cout << "full_to_cached_suffix_prefill_speedup   = " << full_to_cached_suffix_prefill_speedup << "\n";
    std::cout << "full_to_cached_effective_prefill_speedup= " << full_to_cached_effective_prefill_speedup << "\n";

    std::cout << "------------------------------------------------------------\n";
    std::cout << "[TTFT]\n";
    std::cout << "full_batch_ttft_ms                      = " << full_baseline.decode.ttft_ms << "\n";
    std::cout << "split_ttft_ms                           = " << split_baseline.decode.ttft_ms << "\n";
    std::cout << "cached_ttft_ms                          = " << cached.decode.ttft_ms << "\n";
    std::cout << "full_to_cached_ttft_speedup             = " << full_to_cached_ttft_speedup << "\n";
    std::cout << "split_to_cached_ttft_speedup            = " << split_to_cached_ttft_speedup << "\n";

    std::cout << "------------------------------------------------------------\n";
    std::cout << "[TPOT / generated tokens]\n";
    std::cout << "full_batch_tpot_ms                      = " << full_baseline.decode.tpot_ms << "\n";
    std::cout << "split_tpot_ms                           = " << split_baseline.decode.tpot_ms << "\n";
    std::cout << "cached_tpot_ms                          = " << cached.decode.tpot_ms << "\n";
    std::cout << "full_batch_generated_tokens             = " << full_baseline.decode.generated_tokens.size() << "\n";
    std::cout << "split_generated_tokens                  = " << split_baseline.decode.generated_tokens.size() << "\n";
    std::cout << "cached_generated_tokens                 = " << cached.decode.generated_tokens.size() << "\n";

    std::cout << "------------------------------------------------------------\n";
    std::cout << "[correctness]\n";
    std::cout << "full_vs_split_match                     = " << (full_vs_split_match ? "true" : "false") << "\n";
    std::cout << "split_vs_cached_match                   = " << (split_vs_cached_match ? "true" : "false") << "\n";
    std::cout << "full_vs_cached_match                    = " << (full_vs_cached_match ? "true" : "false") << "\n";
    std::cout << "state_snapshot_correct                  = " << (state_snapshot_correct ? "true" : "false") << "\n";
    std::cout << "full_vs_split_common_prefix_tokens      = "
              << common_prefix_len(full_baseline.decode.generated_tokens, split_baseline.decode.generated_tokens) << "\n";
    std::cout << "split_vs_cached_common_prefix_tokens    = "
              << common_prefix_len(split_baseline.decode.generated_tokens, cached.decode.generated_tokens) << "\n";
    std::cout << "full_vs_cached_common_prefix_tokens     = "
              << common_prefix_len(full_baseline.decode.generated_tokens, cached.decode.generated_tokens) << "\n";

    std::cout << "============================================================\n";

    std::cout << "\n[full batch baseline output]\n";
    std::cout << full_baseline.output_text << "\n";

    std::cout << "\n[split no-cache baseline output]\n";
    std::cout << split_baseline.output_text << "\n";

    std::cout << "\n[state snapshot cached output]\n";
    std::cout << cached.output_text << "\n";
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

        if (!model) {
            throw std::runtime_error("failed to load model: " + cfg.model_path);
        }

        const llama_vocab* vocab = llama_model_get_vocab(model);

        const std::string prefix_text = read_text_file(cfg.prefix_file);
        const std::string query_text = read_text_file(cfg.query_file);

        std::vector<llama_token> prefix_all = tokenize(vocab, prefix_text, true);

        if (static_cast<int>(prefix_all.size()) < cfg.prefix_tokens) {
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

        std::vector<llama_token> full_tokens = prefix_tokens;
        full_tokens.insert(
            full_tokens.end(),
            suffix_tokens.begin(),
            suffix_tokens.end()
        );

        if (static_cast<int>(full_tokens.size()) + cfg.n_predict > cfg.n_ctx) {
            throw std::runtime_error(
                "ctx too small: full_tokens + n_predict exceeds n_ctx"
            );
        }

        std::cout << "[info] loaded model\n";
        std::cout << "[info] prefix_all_tokens = " << prefix_all.size() << "\n";
        std::cout << "[info] prefix_tokens     = " << prefix_tokens.size() << "\n";
        std::cout << "[info] suffix_tokens     = " << suffix_tokens.size() << "\n";
        std::cout << "[info] full_tokens       = " << full_tokens.size() << "\n";

        RunResult full_baseline = run_baseline_full_prefill(
            model,
            vocab,
            cfg,
            full_tokens
        );

        RunResult split_baseline = run_split_no_cache_baseline(
            model,
            vocab,
            cfg,
            prefix_tokens,
            suffix_tokens
        );

        llama_context* prefix_ctx = create_context(model, cfg);

        PrefixState prefix_state = build_prefix_state(
            prefix_ctx,
            prefix_tokens
        );

        llama_free(prefix_ctx);

        llama_context* cached_ctx = create_context(model, cfg);

        double state_restore_ms = 0.0;

        RunResult cached = run_cached_from_state(
            cached_ctx,
            vocab,
            cfg,
            prefix_state,
            suffix_tokens,
            static_cast<int>(prefix_tokens.size()),
            state_restore_ms
        );

        const bool full_vs_split_match = tokens_equal(
            full_baseline.decode.generated_tokens,
            split_baseline.decode.generated_tokens
        );

        const bool split_vs_cached_match = tokens_equal(
            split_baseline.decode.generated_tokens,
            cached.decode.generated_tokens
        );

        const bool full_vs_cached_match = tokens_equal(
            full_baseline.decode.generated_tokens,
            cached.decode.generated_tokens
        );

        if (!full_vs_split_match) {
            print_token_mismatch(
                vocab,
                "full",
                full_baseline.decode.generated_tokens,
                "split",
                split_baseline.decode.generated_tokens
            );
        }

        if (!split_vs_cached_match) {
            print_token_mismatch(
                vocab,
                "split",
                split_baseline.decode.generated_tokens,
                "cached",
                cached.decode.generated_tokens
            );
        }

        if (!full_vs_cached_match) {
            print_token_mismatch(
                vocab,
                "full",
                full_baseline.decode.generated_tokens,
                "cached",
                cached.decode.generated_tokens
            );
        }

        print_result_summary(
            cfg,
            prefix_state,
            full_baseline,
            split_baseline,
            cached,
            state_restore_ms,
            full_vs_split_match,
            split_vs_cached_match,
            full_vs_cached_match,
            static_cast<int>(full_tokens.size()),
            static_cast<int>(prefix_tokens.size()),
            static_cast<int>(suffix_tokens.size())
        );

        write_csv_summary(
            cfg,
            prefix_state,
            full_baseline,
            split_baseline,
            cached,
            state_restore_ms,
            full_vs_split_match,
            split_vs_cached_match,
            full_vs_cached_match,
            static_cast<int>(full_tokens.size()),
            static_cast<int>(prefix_tokens.size()),
            static_cast<int>(suffix_tokens.size())
        );

        llama_free(cached_ctx);
        llama_model_free(model);
        llama_backend_free();

        return split_vs_cached_match ? 0 : 2;

    } catch (const std::exception& e) {
        std::cerr << "[error] " << e.what() << "\n";
        return 1;
    }
}
