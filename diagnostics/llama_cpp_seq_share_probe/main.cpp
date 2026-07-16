#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

// ============================================================
// Configuration
// ============================================================

struct Config {
    std::string model_path;

    std::string source_file =
        "prompts/semantic_cache/prefixes/system_general.txt";

    std::string target_file =
        "prompts/semantic_cache/prefixes/tool_device_ops.txt";

    std::string query_file =
        "prompts/semantic_cache/queries/query_tool_plan.txt";

    int split_pos = 81;

    int n_ctx = 8192;
    int n_batch = 1024;
    int n_ubatch = 512;

    int n_gpu_layers = 99;
    int n_threads = 4;
    int n_predict = 8;
};

void print_help(const char * program) {
    std::cout
        << "Usage:\n"
        << "  " << program << " --model <gguf-path> [options]\n\n"
        << "Options:\n"
        << "  --model <path>         GGUF model path\n"
        << "  --source-file <path>   Source prefix text file\n"
        << "  --target-file <path>   Target prefix text file\n"
        << "  --query-file <path>    Query text file\n"
        << "  --split-pos <int>      Shared prefix token count\n"
        << "  --ctx <int>            Context length\n"
        << "  --batch <int>          Logical batch size\n"
        << "  --ubatch <int>         Physical micro-batch size\n"
        << "  --ngl <int>            GPU offload layer count\n"
        << "  --threads <int>        CPU thread count\n"
        << "  --n-predict <int>      Generated token count\n"
        << "  --help                 Show help\n";
}

Config parse_args(int argc, char ** argv) {
    Config cfg;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];

        auto require_value =
            [&](const std::string & name) -> std::string {
                if (i + 1 >= argc) {
                    throw std::runtime_error(
                        "missing value for argument: " + name
                    );
                }

                return argv[++i];
            };

        if (arg == "--model") {
            cfg.model_path = require_value(arg);
        } else if (arg == "--source-file") {
            cfg.source_file = require_value(arg);
        } else if (arg == "--target-file") {
            cfg.target_file = require_value(arg);
        } else if (arg == "--query-file") {
            cfg.query_file = require_value(arg);
        } else if (arg == "--split-pos") {
            cfg.split_pos = std::stoi(require_value(arg));
        } else if (arg == "--ctx") {
            cfg.n_ctx = std::stoi(require_value(arg));
        } else if (arg == "--batch") {
            cfg.n_batch = std::stoi(require_value(arg));
        } else if (arg == "--ubatch") {
            cfg.n_ubatch = std::stoi(require_value(arg));
        } else if (arg == "--ngl") {
            cfg.n_gpu_layers = std::stoi(require_value(arg));
        } else if (arg == "--threads") {
            cfg.n_threads = std::stoi(require_value(arg));
        } else if (arg == "--n-predict") {
            cfg.n_predict = std::stoi(require_value(arg));
        } else if (arg == "--help" || arg == "-h") {
            print_help(argv[0]);
            std::exit(0);
        } else {
            throw std::runtime_error(
                "unknown argument: " + arg
            );
        }
    }

    if (cfg.model_path.empty()) {
        throw std::runtime_error(
            "--model is required"
        );
    }

    if (cfg.split_pos <= 0) {
        throw std::runtime_error(
            "--split-pos must be positive"
        );
    }

    if (cfg.n_ctx <= 0) {
        throw std::runtime_error(
            "--ctx must be positive"
        );
    }

    if (cfg.n_batch <= 0) {
        throw std::runtime_error(
            "--batch must be positive"
        );
    }

    if (
        cfg.n_ubatch <= 0
        || cfg.n_ubatch > cfg.n_batch
    ) {
        throw std::runtime_error(
            "--ubatch must be in [1, batch]"
        );
    }

    if (cfg.n_threads <= 0) {
        throw std::runtime_error(
            "--threads must be positive"
        );
    }

    if (cfg.n_predict <= 0) {
        throw std::runtime_error(
            "--n-predict must be positive"
        );
    }

    return cfg;
}

// ============================================================
// RAII
// ============================================================

using ModelPtr = std::unique_ptr<
    llama_model,
    decltype(&llama_model_free)
>;

using ContextPtr = std::unique_ptr<
    llama_context,
    decltype(&llama_free)
>;

// ============================================================
// File / Token helpers
// ============================================================

std::string read_text_file(
    const std::string & path
) {
    std::ifstream ifs(path);

    if (!ifs) {
        throw std::runtime_error(
            "failed to open file: " + path
        );
    }

    return std::string(
        std::istreambuf_iterator<char>(ifs),
        std::istreambuf_iterator<char>()
    );
}

std::vector<llama_token> tokenize(
    const llama_vocab * vocab,
    const std::string & text,
    bool add_special
) {
    const int32_t text_size =
        static_cast<int32_t>(text.size());

    int32_t required = llama_tokenize(
        vocab,
        text.c_str(),
        text_size,
        nullptr,
        0,
        add_special,
        true
    );

    if (required < 0) {
        required = -required;
    }

    if (required <= 0) {
        throw std::runtime_error(
            "invalid tokenizer sizing result"
        );
    }

    std::vector<llama_token> tokens(
        static_cast<size_t>(required)
    );

    const int32_t actual = llama_tokenize(
        vocab,
        text.c_str(),
        text_size,
        tokens.data(),
        static_cast<int32_t>(tokens.size()),
        add_special,
        true
    );

    if (actual <= 0) {
        throw std::runtime_error(
            "llama_tokenize failed"
        );
    }

    tokens.resize(static_cast<size_t>(actual));
    return tokens;
}

std::string token_to_piece(
    const llama_vocab * vocab,
    llama_token token
) {
    if (token < 0) {
        return "<invalid>";
    }

    std::vector<char> buffer(128);

    while (true) {
        const int count = llama_token_to_piece(
            vocab,
            token,
            buffer.data(),
            static_cast<int32_t>(buffer.size()),
            0,
            true
        );

        if (count < 0) {
            buffer.resize(buffer.size() * 2);
            continue;
        }

        return std::string(
            buffer.data(),
            static_cast<size_t>(count)
        );
    }
}

std::vector<llama_token> token_slice(
    const std::vector<llama_token> & tokens,
    int begin,
    int end
) {
    if (
        begin < 0
        || end < begin
        || end > static_cast<int>(tokens.size())
    ) {
        throw std::runtime_error(
            "invalid token slice: begin="
            + std::to_string(begin)
            + ", end="
            + std::to_string(end)
            + ", size="
            + std::to_string(tokens.size())
        );
    }

    return std::vector<llama_token>(
        tokens.begin() + begin,
        tokens.begin() + end
    );
}

int common_prefix_length(
    const std::vector<llama_token> & lhs,
    const std::vector<llama_token> & rhs
) {
    const size_t limit =
        std::min(lhs.size(), rhs.size());

    size_t matched = 0;

    while (
        matched < limit
        && lhs[matched] == rhs[matched]
    ) {
        ++matched;
    }

    return static_cast<int>(matched);
}

bool tokens_equal(
    const std::vector<llama_token> & lhs,
    const std::vector<llama_token> & rhs
) {
    return lhs == rhs;
}

// ============================================================
// Context helpers
// ============================================================

ContextPtr create_context(
    llama_model * model,
    const Config & cfg,
    uint32_t n_seq_max,
    bool kv_unified,
    const std::string & label
) {
    llama_context_params params =
        llama_context_default_params();

    params.n_ctx =
        static_cast<uint32_t>(cfg.n_ctx);

    params.n_batch =
        static_cast<uint32_t>(cfg.n_batch);

    params.n_ubatch =
        static_cast<uint32_t>(cfg.n_ubatch);

    params.n_seq_max = n_seq_max;
    params.kv_unified = kv_unified;

    params.n_threads = cfg.n_threads;
    params.n_threads_batch = cfg.n_threads;
    params.no_perf = false;

    llama_context * raw_ctx =
        llama_init_from_model(
            model,
            params
        );

    if (raw_ctx == nullptr) {
        throw std::runtime_error(
            label + ": failed to create context"
        );
    }

    ContextPtr ctx(
        raw_ctx,
        llama_free
    );

    const uint32_t actual_n_ctx =
        llama_n_ctx(ctx.get());

    const uint32_t actual_n_ctx_seq =
        llama_n_ctx_seq(ctx.get());

    const uint32_t actual_n_seq_max =
        llama_n_seq_max(ctx.get());

    std::cout
        << "[context]"
        << " label=" << label
        << " kv_unified="
        << (kv_unified ? 1 : 0)
        << " actual_n_ctx="
        << actual_n_ctx
        << " actual_n_ctx_seq="
        << actual_n_ctx_seq
        << " actual_n_seq_max="
        << actual_n_seq_max
        << "\n";

    if (
        kv_unified
        && actual_n_ctx_seq != actual_n_ctx
    ) {
        throw std::runtime_error(
            label
            + ": unified KV validation failed: "
            + "actual_n_ctx="
            + std::to_string(actual_n_ctx)
            + ", actual_n_ctx_seq="
            + std::to_string(actual_n_ctx_seq)
        );
    }

    if (actual_n_seq_max < n_seq_max) {
        throw std::runtime_error(
            label
            + ": actual_n_seq_max is too small"
        );
    }

    return ctx;
}

void validate_exact_sequence_range(
    llama_context * ctx,
    llama_seq_id seq_id,
    int expected_tokens,
    const std::string & label
) {
    if (expected_tokens <= 0) {
        throw std::runtime_error(
            label + ": expected_tokens must be positive"
        );
    }

    llama_memory_t memory =
        llama_get_memory(ctx);

    const llama_pos pos_min =
        llama_memory_seq_pos_min(
            memory,
            seq_id
        );

    const llama_pos pos_max =
        llama_memory_seq_pos_max(
            memory,
            seq_id
        );

    const llama_pos expected_max =
        static_cast<llama_pos>(
            expected_tokens - 1
        );

    if (
        pos_min != 0
        || pos_max != expected_max
    ) {
        throw std::runtime_error(
            label
            + ": unexpected sequence range: "
            + "seq="
            + std::to_string(seq_id)
            + ", pos_min="
            + std::to_string(pos_min)
            + ", pos_max="
            + std::to_string(pos_max)
            + ", expected_pos_max="
            + std::to_string(expected_max)
        );
    }
}

void eval_tokens(
    llama_context * ctx,
    const std::vector<llama_token> & tokens,
    int start_pos,
    llama_seq_id seq_id,
    bool logits_last
) {
    if (tokens.empty()) {
        throw std::runtime_error(
            "eval_tokens received empty tokens"
        );
    }

    llama_batch batch = llama_batch_init(
        static_cast<int32_t>(tokens.size()),
        0,
        1
    );

    batch.n_tokens =
        static_cast<int32_t>(tokens.size());

    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        batch.token[i] =
            tokens[static_cast<size_t>(i)];

        batch.pos[i] =
            static_cast<llama_pos>(
                start_pos + i
            );

        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = seq_id;

        batch.logits[i] = 0;
    }

    if (logits_last) {
        batch.logits[batch.n_tokens - 1] = 1;
    }

    llama_synchronize(ctx);

    const int result =
        llama_decode(
            ctx,
            batch
        );

    llama_synchronize(ctx);

    llama_batch_free(batch);

    if (result != 0) {
        throw std::runtime_error(
            "llama_decode failed: ret="
            + std::to_string(result)
        );
    }
}

// ============================================================
// Logits and results
// ============================================================

struct LogitsSnapshot {
    std::vector<float> logits;

    llama_token top1_token = -1;
    float top1_logit =
        -std::numeric_limits<float>::infinity();

    llama_token top2_token = -1;
    float top2_logit =
        -std::numeric_limits<float>::infinity();

    float top1_top2_margin = 0.0f;
};

struct ProbeResult {
    std::string path_name;

    bool kv_unified = false;
    llama_seq_id serving_seq_id = -1;

    llama_pos prefix_pos_min = -1;
    llama_pos prefix_pos_max = -1;

    LogitsSnapshot first_token_logits;

    std::vector<llama_token> generated_tokens;
    std::string generated_text;
};

struct LogitsDiff {
    double max_abs_diff = 0.0;
    double mean_abs_diff = 0.0;
    llama_token max_diff_token = -1;
};

LogitsSnapshot capture_logits(
    llama_context * ctx,
    const llama_vocab * vocab
) {
    llama_synchronize(ctx);

    const float * logits =
        llama_get_logits_ith(
            ctx,
            -1
        );

    if (logits == nullptr) {
        throw std::runtime_error(
            "llama_get_logits_ith returned nullptr"
        );
    }

    const int32_t vocabulary_size =
        llama_vocab_n_tokens(vocab);

    if (vocabulary_size <= 0) {
        throw std::runtime_error(
            "invalid vocabulary size"
        );
    }

    LogitsSnapshot snapshot;

    snapshot.logits.assign(
        logits,
        logits + vocabulary_size
    );

    for (
        int32_t token_id = 0;
        token_id < vocabulary_size;
        ++token_id
    ) {
        const float value =
            snapshot.logits[
                static_cast<size_t>(token_id)
            ];

        if (!std::isfinite(value)) {
            continue;
        }

        if (value > snapshot.top1_logit) {
            snapshot.top2_logit =
                snapshot.top1_logit;

            snapshot.top2_token =
                snapshot.top1_token;

            snapshot.top1_logit = value;

            snapshot.top1_token =
                static_cast<llama_token>(
                    token_id
                );
        } else if (value > snapshot.top2_logit) {
            snapshot.top2_logit = value;

            snapshot.top2_token =
                static_cast<llama_token>(
                    token_id
                );
        }
    }

    if (
        snapshot.top1_token < 0
        || snapshot.top2_token < 0
    ) {
        throw std::runtime_error(
            "failed to determine top logits"
        );
    }

    snapshot.top1_top2_margin =
        snapshot.top1_logit
        - snapshot.top2_logit;

    return snapshot;
}

std::vector<llama_token> decode_greedy(
    llama_context * ctx,
    const llama_vocab * vocab,
    llama_seq_id seq_id,
    int start_pos,
    int n_predict,
    std::string & generated_text
) {
    llama_sampler * sampler =
        llama_sampler_init_greedy();

    if (sampler == nullptr) {
        throw std::runtime_error(
            "failed to create greedy sampler"
        );
    }

    std::vector<llama_token> generated_tokens;

    try {
        for (int i = 0; i < n_predict; ++i) {
            llama_synchronize(ctx);

            const llama_token token =
                llama_sampler_sample(
                    sampler,
                    ctx,
                    -1
                );

            llama_sampler_accept(
                sampler,
                token
            );

            if (llama_vocab_is_eog(vocab, token)) {
                break;
            }

            generated_tokens.push_back(token);

            generated_text += token_to_piece(
                vocab,
                token
            );

            if (i + 1 < n_predict) {
                eval_tokens(
                    ctx,
                    std::vector<llama_token>{token},
                    start_pos + i,
                    seq_id,
                    true
                );
            }
        }
    } catch (...) {
        llama_sampler_free(sampler);
        throw;
    }

    llama_sampler_free(sampler);
    return generated_tokens;
}

ProbeResult run_query_and_decode(
    llama_context * ctx,
    const llama_vocab * vocab,
    const Config & cfg,
    const std::string & path_name,
    bool kv_unified,
    llama_seq_id serving_seq_id,
    int prefix_tokens,
    const std::vector<llama_token> & query_tokens
) {
    validate_exact_sequence_range(
        ctx,
        serving_seq_id,
        prefix_tokens,
        path_name + " prefix validation"
    );

    llama_memory_t memory =
        llama_get_memory(ctx);

    ProbeResult result;

    result.path_name = path_name;
    result.kv_unified = kv_unified;
    result.serving_seq_id = serving_seq_id;

    result.prefix_pos_min =
        llama_memory_seq_pos_min(
            memory,
            serving_seq_id
        );

    result.prefix_pos_max =
        llama_memory_seq_pos_max(
            memory,
            serving_seq_id
        );

    eval_tokens(
        ctx,
        query_tokens,
        prefix_tokens,
        serving_seq_id,
        true
    );

    result.first_token_logits =
        capture_logits(
            ctx,
            vocab
        );

    result.generated_tokens =
        decode_greedy(
            ctx,
            vocab,
            serving_seq_id,
            prefix_tokens
                + static_cast<int>(
                    query_tokens.size()
                ),
            cfg.n_predict,
            result.generated_text
        );

    return result;
}

// ============================================================
// Probe path constants
// ============================================================

constexpr llama_seq_id kSingleSeq = 0;

constexpr llama_seq_id kSourceSeq = 0;
constexpr llama_seq_id kTargetSeq = 1;
constexpr llama_seq_id kWorkerSeq = 2;

// ============================================================
// U0: non-unified full prefill
// ============================================================

ProbeResult run_non_unified_full(
    llama_model * model,
    const llama_vocab * vocab,
    const Config & cfg,
    const std::vector<llama_token> & target_prefix,
    const std::vector<llama_token> & query_tokens
) {
    ContextPtr ctx = create_context(
        model,
        cfg,
        1,
        false,
        "U0_non_unified_full"
    );

    eval_tokens(
        ctx.get(),
        target_prefix,
        0,
        kSingleSeq,
        false
    );

    return run_query_and_decode(
        ctx.get(),
        vocab,
        cfg,
        "U0_non_unified_full",
        false,
        kSingleSeq,
        static_cast<int>(
            target_prefix.size()
        ),
        query_tokens
    );
}

// ============================================================
// U1: non-unified split prefill
// ============================================================

ProbeResult run_non_unified_split(
    llama_model * model,
    const llama_vocab * vocab,
    const Config & cfg,
    const std::vector<llama_token> & target_prefix,
    const std::vector<llama_token> & query_tokens
) {
    ContextPtr ctx = create_context(
        model,
        cfg,
        1,
        false,
        "U1_non_unified_split"
    );

    const std::vector<llama_token> first_part =
        token_slice(
            target_prefix,
            0,
            cfg.split_pos
        );

    const std::vector<llama_token> second_part =
        token_slice(
            target_prefix,
            cfg.split_pos,
            static_cast<int>(
                target_prefix.size()
            )
        );

    eval_tokens(
        ctx.get(),
        first_part,
        0,
        kSingleSeq,
        false
    );

    validate_exact_sequence_range(
        ctx.get(),
        kSingleSeq,
        cfg.split_pos,
        "U1 first part"
    );

    eval_tokens(
        ctx.get(),
        second_part,
        cfg.split_pos,
        kSingleSeq,
        false
    );

    return run_query_and_decode(
        ctx.get(),
        vocab,
        cfg,
        "U1_non_unified_split",
        false,
        kSingleSeq,
        static_cast<int>(
            target_prefix.size()
        ),
        query_tokens
    );
}

// ============================================================
// R0: unified full prefill
// ============================================================

ProbeResult run_unified_full(
    llama_model * model,
    const llama_vocab * vocab,
    const Config & cfg,
    const std::vector<llama_token> & target_prefix,
    const std::vector<llama_token> & query_tokens
) {
    ContextPtr ctx = create_context(
        model,
        cfg,
        3,
        true,
        "R0_unified_full"
    );

    eval_tokens(
        ctx.get(),
        target_prefix,
        0,
        kTargetSeq,
        false
    );

    return run_query_and_decode(
        ctx.get(),
        vocab,
        cfg,
        "R0_unified_full",
        true,
        kTargetSeq,
        static_cast<int>(
            target_prefix.size()
        ),
        query_tokens
    );
}

// ============================================================
// R1: unified split prefill
// ============================================================

ProbeResult run_unified_split(
    llama_model * model,
    const llama_vocab * vocab,
    const Config & cfg,
    const std::vector<llama_token> & target_prefix,
    const std::vector<llama_token> & query_tokens
) {
    ContextPtr ctx = create_context(
        model,
        cfg,
        3,
        true,
        "R1_unified_split"
    );

    const std::vector<llama_token> first_part =
        token_slice(
            target_prefix,
            0,
            cfg.split_pos
        );

    const std::vector<llama_token> second_part =
        token_slice(
            target_prefix,
            cfg.split_pos,
            static_cast<int>(
                target_prefix.size()
            )
        );

    eval_tokens(
        ctx.get(),
        first_part,
        0,
        kTargetSeq,
        false
    );

    validate_exact_sequence_range(
        ctx.get(),
        kTargetSeq,
        cfg.split_pos,
        "R1 first part"
    );

    eval_tokens(
        ctx.get(),
        second_part,
        cfg.split_pos,
        kTargetSeq,
        false
    );

    return run_query_and_decode(
        ctx.get(),
        vocab,
        cfg,
        "R1_unified_split",
        true,
        kTargetSeq,
        static_cast<int>(
            target_prefix.size()
        ),
        query_tokens
    );
}

// ============================================================
// R2A:
// same-shape 81-token source build
// source [0, split) -> target
// ============================================================

ProbeResult run_same_shape_partial_share(
    llama_model * model,
    const llama_vocab * vocab,
    const Config & cfg,
    const std::vector<llama_token> & target_prefix,
    const std::vector<llama_token> & query_tokens
) {
    ContextPtr ctx = create_context(
        model,
        cfg,
        3,
        true,
        "R2A_same_shape_partial_share"
    );

    const std::vector<llama_token> common_part =
        token_slice(
            target_prefix,
            0,
            cfg.split_pos
        );

    const std::vector<llama_token> suffix =
        token_slice(
            target_prefix,
            cfg.split_pos,
            static_cast<int>(
                target_prefix.size()
            )
        );

    eval_tokens(
        ctx.get(),
        common_part,
        0,
        kSourceSeq,
        false
    );

    validate_exact_sequence_range(
        ctx.get(),
        kSourceSeq,
        cfg.split_pos,
        "R2A source common part"
    );

    llama_memory_t memory =
        llama_get_memory(
            ctx.get()
        );

    llama_memory_seq_cp(
        memory,
        kSourceSeq,
        kTargetSeq,
        0,
        static_cast<llama_pos>(
            cfg.split_pos
        )
    );

    validate_exact_sequence_range(
        ctx.get(),
        kTargetSeq,
        cfg.split_pos,
        "R2A target after share"
    );

    eval_tokens(
        ctx.get(),
        suffix,
        cfg.split_pos,
        kTargetSeq,
        false
    );

    return run_query_and_decode(
        ctx.get(),
        vocab,
        cfg,
        "R2A_same_shape_partial_share",
        true,
        kTargetSeq,
        static_cast<int>(
            target_prefix.size()
        ),
        query_tokens
    );
}

// ============================================================
// R2:
// full source prefix build, then share [0, split)
// ============================================================

ProbeResult run_full_source_partial_share(
    llama_model * model,
    const llama_vocab * vocab,
    const Config & cfg,
    const std::vector<llama_token> & source_prefix,
    const std::vector<llama_token> & target_prefix,
    const std::vector<llama_token> & query_tokens
) {
    ContextPtr ctx = create_context(
        model,
        cfg,
        3,
        true,
        "R2_full_source_partial_share"
    );

    eval_tokens(
        ctx.get(),
        source_prefix,
        0,
        kSourceSeq,
        false
    );

    validate_exact_sequence_range(
        ctx.get(),
        kSourceSeq,
        static_cast<int>(
            source_prefix.size()
        ),
        "R2 full source"
    );

    llama_memory_t memory =
        llama_get_memory(
            ctx.get()
        );

    llama_memory_seq_cp(
        memory,
        kSourceSeq,
        kTargetSeq,
        0,
        static_cast<llama_pos>(
            cfg.split_pos
        )
    );

    validate_exact_sequence_range(
        ctx.get(),
        kTargetSeq,
        cfg.split_pos,
        "R2 target after share"
    );

    const std::vector<llama_token> suffix =
        token_slice(
            target_prefix,
            cfg.split_pos,
            static_cast<int>(
                target_prefix.size()
            )
        );

    eval_tokens(
        ctx.get(),
        suffix,
        cfg.split_pos,
        kTargetSeq,
        false
    );

    return run_query_and_decode(
        ctx.get(),
        vocab,
        cfg,
        "R2_full_source_partial_share",
        true,
        kTargetSeq,
        static_cast<int>(
            target_prefix.size()
        ),
        query_tokens
    );
}

// ============================================================
// R3:
// full source -> target partial share -> worker full share
// ============================================================

ProbeResult run_partial_via_worker(
    llama_model * model,
    const llama_vocab * vocab,
    const Config & cfg,
    const std::vector<llama_token> & source_prefix,
    const std::vector<llama_token> & target_prefix,
    const std::vector<llama_token> & query_tokens
) {
    ContextPtr ctx = create_context(
        model,
        cfg,
        3,
        true,
        "R3_partial_via_worker"
    );

    eval_tokens(
        ctx.get(),
        source_prefix,
        0,
        kSourceSeq,
        false
    );

    validate_exact_sequence_range(
        ctx.get(),
        kSourceSeq,
        static_cast<int>(
            source_prefix.size()
        ),
        "R3 full source"
    );

    llama_memory_t memory =
        llama_get_memory(
            ctx.get()
        );

    llama_memory_seq_cp(
        memory,
        kSourceSeq,
        kTargetSeq,
        0,
        static_cast<llama_pos>(
            cfg.split_pos
        )
    );

    validate_exact_sequence_range(
        ctx.get(),
        kTargetSeq,
        cfg.split_pos,
        "R3 target after partial share"
    );

    const std::vector<llama_token> suffix =
        token_slice(
            target_prefix,
            cfg.split_pos,
            static_cast<int>(
                target_prefix.size()
            )
        );

    eval_tokens(
        ctx.get(),
        suffix,
        cfg.split_pos,
        kTargetSeq,
        false
    );

    validate_exact_sequence_range(
        ctx.get(),
        kTargetSeq,
        static_cast<int>(
            target_prefix.size()
        ),
        "R3 completed target"
    );

    llama_memory_seq_cp(
        memory,
        kTargetSeq,
        kWorkerSeq,
        0,
        static_cast<llama_pos>(
            target_prefix.size()
        )
    );

    validate_exact_sequence_range(
        ctx.get(),
        kWorkerSeq,
        static_cast<int>(
            target_prefix.size()
        ),
        "R3 worker after full share"
    );

    return run_query_and_decode(
        ctx.get(),
        vocab,
        cfg,
        "R3_partial_via_worker",
        true,
        kWorkerSeq,
        static_cast<int>(
            target_prefix.size()
        ),
        query_tokens
    );
}

// ============================================================
// Comparison / Printing
// ============================================================

LogitsDiff compare_logits(
    const LogitsSnapshot & lhs,
    const LogitsSnapshot & rhs
) {
    if (lhs.logits.size() != rhs.logits.size()) {
        throw std::runtime_error(
            "logit vector sizes do not match"
        );
    }

    LogitsDiff result;

    double sum_abs_diff = 0.0;
    size_t valid_count = 0;

    for (size_t i = 0; i < lhs.logits.size(); ++i) {
        const float lhs_value = lhs.logits[i];
        const float rhs_value = rhs.logits[i];

        if (
            !std::isfinite(lhs_value)
            || !std::isfinite(rhs_value)
        ) {
            continue;
        }

        const double abs_diff =
            std::abs(
                static_cast<double>(lhs_value)
                - static_cast<double>(rhs_value)
            );

        sum_abs_diff += abs_diff;
        ++valid_count;

        if (abs_diff > result.max_abs_diff) {
            result.max_abs_diff = abs_diff;

            result.max_diff_token =
                static_cast<llama_token>(i);
        }
    }

    if (valid_count > 0) {
        result.mean_abs_diff =
            sum_abs_diff
            / static_cast<double>(
                valid_count
            );
    }

    return result;
}

void print_token_ids(
    const std::vector<llama_token> & tokens
) {
    std::cout << "[";

    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i > 0) {
            std::cout << ", ";
        }

        std::cout << tokens[i];
    }

    std::cout << "]";
}

void print_probe_result(
    const llama_vocab * vocab,
    const ProbeResult & result
) {
    const llama_token first_generated =
        result.generated_tokens.empty()
        ? -1
        : result.generated_tokens.front();

    std::cout
        << "------------------------------------------------------------\n"
        << "[" << result.path_name << "]\n"
        << "kv_unified           = "
        << (result.kv_unified ? 1 : 0)
        << "\n"
        << "serving_seq_id       = "
        << result.serving_seq_id
        << "\n"
        << "prefix_pos_min       = "
        << result.prefix_pos_min
        << "\n"
        << "prefix_pos_max       = "
        << result.prefix_pos_max
        << "\n"
        << "top1_token_id        = "
        << result.first_token_logits.top1_token
        << "\n"
        << "top1_token_piece     = ["
        << token_to_piece(
               vocab,
               result.first_token_logits.top1_token
           )
        << "]\n"
        << "top1_logit           = "
        << result.first_token_logits.top1_logit
        << "\n"
        << "top2_token_id        = "
        << result.first_token_logits.top2_token
        << "\n"
        << "top2_token_piece     = ["
        << token_to_piece(
               vocab,
               result.first_token_logits.top2_token
           )
        << "]\n"
        << "top2_logit           = "
        << result.first_token_logits.top2_logit
        << "\n"
        << "top1_top2_margin     = "
        << result.first_token_logits.top1_top2_margin
        << "\n"
        << "first_generated_id   = "
        << first_generated
        << "\n"
        << "first_generated_piece= ["
        << token_to_piece(
               vocab,
               first_generated
           )
        << "]\n"
        << "generated_count      = "
        << result.generated_tokens.size()
        << "\n"
        << "generated_token_ids  = ";

    print_token_ids(
        result.generated_tokens
    );

    std::cout
        << "\n"
        << "generated_text       = ["
        << result.generated_text
        << "]\n";
}

void print_comparison(
    const llama_vocab * vocab,
    const ProbeResult & lhs,
    const ProbeResult & rhs
) {
    const bool token_match =
        tokens_equal(
            lhs.generated_tokens,
            rhs.generated_tokens
        );

    const LogitsDiff logits_diff =
        compare_logits(
            lhs.first_token_logits,
            rhs.first_token_logits
        );

    std::cout
        << "------------------------------------------------------------\n"
        << "[comparison "
        << lhs.path_name
        << " vs "
        << rhs.path_name
        << "]\n"
        << "tokens_match         = "
        << (token_match ? "true" : "false")
        << "\n"
        << "lhs_top1_token       = "
        << lhs.first_token_logits.top1_token
        << " ["
        << token_to_piece(
               vocab,
               lhs.first_token_logits.top1_token
           )
        << "]\n"
        << "rhs_top1_token       = "
        << rhs.first_token_logits.top1_token
        << " ["
        << token_to_piece(
               vocab,
               rhs.first_token_logits.top1_token
           )
        << "]\n"
        << "max_abs_logit_diff   = "
        << logits_diff.max_abs_diff
        << "\n"
        << "mean_abs_logit_diff  = "
        << logits_diff.mean_abs_diff
        << "\n"
        << "max_diff_token       = "
        << logits_diff.max_diff_token;

    if (logits_diff.max_diff_token >= 0) {
        std::cout
            << " ["
            << token_to_piece(
                   vocab,
                   logits_diff.max_diff_token
               )
            << "]";
    }

    std::cout << "\n";
}

std::string build_diagnosis(
    bool u0_u1_match,
    bool r0_r1_match,
    bool r1_r2a_match,
    bool r2a_r2_match,
    bool r2_r3_match
) {
    std::vector<std::string> issues;

    if (!u0_u1_match) {
        issues.push_back(
            "non_unified_split_prefill_changes_output"
        );
    }

    if (!r0_r1_match) {
        issues.push_back(
            "unified_split_prefill_changes_output"
        );
    }

    if (!r1_r2a_match) {
        issues.push_back(
            "same_shape_source_to_target_seq_share_changes_output"
        );
    }

    if (!r2a_r2_match) {
        issues.push_back(
            "source_prefix_batch_shape_changes_shared_kv_output"
        );
    }

    if (!r2_r3_match) {
        issues.push_back(
            "target_to_worker_seq_share_changes_output"
        );
    }

    if (issues.empty()) {
        return "all_isolated_paths_match";
    }

    std::ostringstream oss;

    for (size_t i = 0; i < issues.size(); ++i) {
        if (i > 0) {
            oss << ";";
        }

        oss << issues[i];
    }

    return oss.str();
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        const Config cfg =
            parse_args(
                argc,
                argv
            );

        llama_backend_init();

        llama_model_params model_params =
            llama_model_default_params();

        model_params.n_gpu_layers =
            cfg.n_gpu_layers;

        ModelPtr model(
            llama_model_load_from_file(
                cfg.model_path.c_str(),
                model_params
            ),
            llama_model_free
        );

        if (!model) {
            throw std::runtime_error(
                "failed to load model: "
                + cfg.model_path
            );
        }

        const llama_vocab * vocab =
            llama_model_get_vocab(
                model.get()
            );

        if (vocab == nullptr) {
            throw std::runtime_error(
                "failed to obtain vocabulary"
            );
        }

        const std::vector<llama_token> source_prefix =
            tokenize(
                vocab,
                read_text_file(cfg.source_file),
                true
            );

        const std::vector<llama_token> target_prefix =
            tokenize(
                vocab,
                read_text_file(cfg.target_file),
                true
            );

        const std::vector<llama_token> query_tokens =
            tokenize(
                vocab,
                read_text_file(cfg.query_file),
                false
            );

        if (
            cfg.split_pos
            >= static_cast<int>(
                source_prefix.size()
            )
        ) {
            throw std::runtime_error(
                "split_pos must be smaller than source prefix length"
            );
        }

        if (
            cfg.split_pos
            >= static_cast<int>(
                target_prefix.size()
            )
        ) {
            throw std::runtime_error(
                "split_pos must be smaller than target prefix length"
            );
        }

        const int actual_common_prefix =
            common_prefix_length(
                source_prefix,
                target_prefix
            );

        if (actual_common_prefix < cfg.split_pos) {
            throw std::runtime_error(
                "source/target common prefix is shorter than split_pos: "
                + std::to_string(actual_common_prefix)
            );
        }

        if (
            static_cast<int>(
                target_prefix.size()
            ) > cfg.n_batch
        ) {
            throw std::runtime_error(
                "target prefix exceeds n_batch"
            );
        }

        std::cout
            << std::fixed
            << std::setprecision(8)
            << "============================================================\n"
            << " llama.cpp Sequence Sharing Correctness Probe v2\n"
            << "============================================================\n"
            << "model_path                = "
            << cfg.model_path << "\n"
            << "source_file               = "
            << cfg.source_file << "\n"
            << "target_file               = "
            << cfg.target_file << "\n"
            << "query_file                = "
            << cfg.query_file << "\n"
            << "source_prefix_tokens      = "
            << source_prefix.size() << "\n"
            << "target_prefix_tokens      = "
            << target_prefix.size() << "\n"
            << "query_tokens              = "
            << query_tokens.size() << "\n"
            << "actual_common_prefix      = "
            << actual_common_prefix << "\n"
            << "split_pos                 = "
            << cfg.split_pos << "\n"
            << "n_ctx                     = "
            << cfg.n_ctx << "\n"
            << "n_batch                   = "
            << cfg.n_batch << "\n"
            << "n_ubatch                  = "
            << cfg.n_ubatch << "\n"
            << "n_gpu_layers              = "
            << cfg.n_gpu_layers << "\n"
            << "n_predict                 = "
            << cfg.n_predict << "\n"
            << "============================================================\n";

        const ProbeResult u0 =
            run_non_unified_full(
                model.get(),
                vocab,
                cfg,
                target_prefix,
                query_tokens
            );

        const ProbeResult u1 =
            run_non_unified_split(
                model.get(),
                vocab,
                cfg,
                target_prefix,
                query_tokens
            );

        const ProbeResult r0 =
            run_unified_full(
                model.get(),
                vocab,
                cfg,
                target_prefix,
                query_tokens
            );

        const ProbeResult r1 =
            run_unified_split(
                model.get(),
                vocab,
                cfg,
                target_prefix,
                query_tokens
            );

        const ProbeResult r2a =
            run_same_shape_partial_share(
                model.get(),
                vocab,
                cfg,
                target_prefix,
                query_tokens
            );

        const ProbeResult r2 =
            run_full_source_partial_share(
                model.get(),
                vocab,
                cfg,
                source_prefix,
                target_prefix,
                query_tokens
            );

        const ProbeResult r3 =
            run_partial_via_worker(
                model.get(),
                vocab,
                cfg,
                source_prefix,
                target_prefix,
                query_tokens
            );

        print_probe_result(vocab, u0);
        print_probe_result(vocab, u1);

        print_probe_result(vocab, r0);
        print_probe_result(vocab, r1);
        print_probe_result(vocab, r2a);
        print_probe_result(vocab, r2);
        print_probe_result(vocab, r3);

        print_comparison(vocab, u0, u1);
        print_comparison(vocab, r0, r1);
        print_comparison(vocab, r1, r2a);
        print_comparison(vocab, r2a, r2);
        print_comparison(vocab, r2, r3);

        print_comparison(vocab, u0, r0);
        print_comparison(vocab, u1, r1);

        const bool u0_u1_match =
            tokens_equal(
                u0.generated_tokens,
                u1.generated_tokens
            );

        const bool r0_r1_match =
            tokens_equal(
                r0.generated_tokens,
                r1.generated_tokens
            );

        const bool r1_r2a_match =
            tokens_equal(
                r1.generated_tokens,
                r2a.generated_tokens
            );

        const bool r2a_r2_match =
            tokens_equal(
                r2a.generated_tokens,
                r2.generated_tokens
            );

        const bool r2_r3_match =
            tokens_equal(
                r2.generated_tokens,
                r3.generated_tokens
            );

        const bool all_expected_matches =
            u0_u1_match
            && r0_r1_match
            && r1_r2a_match
            && r2a_r2_match
            && r2_r3_match;

        std::cout
            << "============================================================\n"
            << " Final Probe Diagnosis v2\n"
            << "============================================================\n"
            << "U0_vs_U1_tokens_match   = "
            << (u0_u1_match ? "true" : "false")
            << "\n"
            << "R0_vs_R1_tokens_match   = "
            << (r0_r1_match ? "true" : "false")
            << "\n"
            << "R1_vs_R2A_tokens_match  = "
            << (r1_r2a_match ? "true" : "false")
            << "\n"
            << "R2A_vs_R2_tokens_match  = "
            << (r2a_r2_match ? "true" : "false")
            << "\n"
            << "R2_vs_R3_tokens_match   = "
            << (r2_r3_match ? "true" : "false")
            << "\n"
            << "all_expected_matches    = "
            << (
                   all_expected_matches
                   ? "true"
                   : "false"
               )
            << "\n"
            << "diagnosis               = "
            << build_diagnosis(
                   u0_u1_match,
                   r0_r1_match,
                   r1_r2a_match,
                   r2a_r2_match,
                   r2_r3_match
               )
            << "\n"
            << "============================================================\n";

        model.reset();
        llama_backend_free();

        return all_expected_matches ? 0 : 2;

    } catch (const std::exception & error) {
        std::cerr
            << "[error] "
            << error.what()
            << "\n";

        llama_backend_free();
        return 1;
    }
}
