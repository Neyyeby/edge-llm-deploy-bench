#include "llama_runtime_adapter.h"

#include <chrono>
#include <iostream>
#include <stdexcept>
#include <utility>

LlamaContextHandle::LlamaContextHandle(llama_context* context)
    : context_(context) {}

LlamaContextHandle::~LlamaContextHandle() {
    if (context_) {
        llama_free(context_);
    }
}

LlamaContextHandle::LlamaContextHandle(LlamaContextHandle&& other) noexcept
    : context_(other.context_) {
    other.context_ = nullptr;
}

LlamaContextHandle& LlamaContextHandle::operator=(
    LlamaContextHandle&& other
) noexcept {
    if (this != &other) {
        if (context_) {
            llama_free(context_);
        }
        context_ = other.context_;
        other.context_ = nullptr;
    }
    return *this;
}

llama_context* LlamaContextHandle::get() const {
    return context_;
}

llama_memory_t LlamaContextHandle::memory() const {
    return context_memory(context_);
}

LlamaRuntimeAdapter::LlamaRuntimeAdapter() {
    llama_backend_init();
    backend_initialized_ = true;
}

LlamaRuntimeAdapter::~LlamaRuntimeAdapter() {
    if (model_) {
        llama_model_free(model_);
    }
    if (backend_initialized_) {
        llama_backend_free();
    }
}

void LlamaRuntimeAdapter::load_model(
    const std::string& model_path,
    int n_gpu_layers
) {
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = n_gpu_layers;

    model_ = llama_model_load_from_file(model_path.c_str(), model_params);
    if (!model_) {
        throw std::runtime_error("failed to load model: " + model_path);
    }
}

llama_model* LlamaRuntimeAdapter::model() const {
    return model_;
}

const llama_vocab* LlamaRuntimeAdapter::vocab() const {
    return llama_model_get_vocab(model_);
}

LlamaContextHandle LlamaRuntimeAdapter::create_context(
    const Config& cfg,
    uint32_t n_seq_max,
    bool kv_unified
) const {
    if (n_seq_max == 0) {
        throw std::runtime_error("n_seq_max must be positive");
    }

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = static_cast<uint32_t>(cfg.n_ctx);
    ctx_params.n_batch = static_cast<uint32_t>(cfg.n_batch);
    ctx_params.n_ubatch = static_cast<uint32_t>(cfg.n_ubatch);
    ctx_params.n_seq_max = n_seq_max;
    ctx_params.kv_unified = kv_unified;
    ctx_params.n_threads = cfg.n_threads;
    ctx_params.n_threads_batch = cfg.n_threads;
    ctx_params.no_perf = false;

    llama_context* context = llama_init_from_model(model_, ctx_params);
    if (!context) {
        throw std::runtime_error("failed to create llama context");
    }
    return LlamaContextHandle(context);
}

std::vector<llama_token> tokenize(
    const llama_vocab* vocab,
    const std::string& text,
    bool add_special
) {
    const int32_t text_len = static_cast<int32_t>(text.size());
    int32_t n = llama_tokenize(
        vocab, text.c_str(), text_len, nullptr, 0, add_special, true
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
    std::vector<char> buffer(128);
    while (true) {
        const int n = llama_token_to_piece(
            vocab,
            token,
            buffer.data(),
            static_cast<int32_t>(buffer.size()),
            0,
            true
        );
        if (n < 0) {
            buffer.resize(buffer.size() * 2);
            continue;
        }
        return std::string(buffer.data(), static_cast<size_t>(n));
    }
}

bool is_eog_token(const llama_vocab* vocab, llama_token token) {
    return llama_vocab_is_eog(vocab, token);
}

EvalStats eval_tokens(
    llama_context* context,
    const std::vector<llama_token>& tokens,
    int start_pos,
    llama_seq_id seq_id,
    bool logits_last
) {
    if (tokens.empty()) {
        return {};
    }

    llama_batch batch = llama_batch_init(
        static_cast<int32_t>(tokens.size()), 0, 1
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

    const auto begin = std::chrono::steady_clock::now();
    const int ret = llama_decode(context, batch);
    const auto end = std::chrono::steady_clock::now();
    const double eval_ms =
        std::chrono::duration<double, std::milli>(end - begin).count();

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

llama_memory_t context_memory(llama_context* context) {
    return llama_get_memory(context);
}

uint32_t context_size(const llama_context* context) {
    return llama_n_ctx(context);
}

uint32_t context_sequence_size(const llama_context* context) {
    return llama_n_ctx_seq(context);
}

uint32_t context_max_sequences(const llama_context* context) {
    return llama_n_seq_max(context);
}

void synchronize(llama_context* context) {
    llama_synchronize(context);
}

std::vector<float> snapshot_logits(llama_context* context, const llama_vocab* vocab) {
    synchronize(context);
    const int n = llama_vocab_n_tokens(vocab);
    const float* logits = llama_get_logits_ith(context, -1);
    if (!logits || n <= 0) throw std::runtime_error("logits snapshot unavailable");
    return std::vector<float>(logits, logits + n);
}

void seq_copy(
    llama_memory_t memory,
    llama_seq_id source,
    llama_seq_id target,
    llama_pos begin,
    llama_pos end
) {
    llama_memory_seq_cp(memory, source, target, begin, end);
}

bool seq_remove(
    llama_memory_t memory,
    llama_seq_id sequence,
    llama_pos begin,
    llama_pos end
) {
    return llama_memory_seq_rm(memory, sequence, begin, end);
}

void seq_keep(llama_memory_t memory, llama_seq_id sequence) {
    llama_memory_seq_keep(memory, sequence);
}

llama_pos seq_pos_min(llama_memory_t memory, llama_seq_id sequence) {
    return llama_memory_seq_pos_min(memory, sequence);
}

llama_pos seq_pos_max(llama_memory_t memory, llama_seq_id sequence) {
    return llama_memory_seq_pos_max(memory, sequence);
}

void validate_context_capacity(
    const llama_context* context,
    const ContextCapacityPlan& plan,
    const std::string& context_name,
    bool require_unified
) {
    const uint32_t actual_n_ctx = context_size(context);
    const uint32_t actual_n_ctx_seq = context_sequence_size(context);
    const uint32_t actual_n_seq_max = context_max_sequences(context);

    std::cout
        << "============================================================\n"
        << " Context Capacity: " << context_name << "\n"
        << "============================================================\n"
        << "actual_n_ctx                 = " << actual_n_ctx << "\n"
        << "actual_n_ctx_seq             = " << actual_n_ctx_seq << "\n"
        << "actual_n_seq_max             = " << actual_n_seq_max << "\n"
        << "required_cache_seq           = " << plan.required_cache_seq_tokens << "\n"
        << "required_worker_seq          = " << plan.required_worker_seq_tokens << "\n"
        << "required_cache_budget        = " << plan.required_cache_budget_tokens << "\n"
        << "required_total_ctx           = " << plan.required_total_ctx_tokens << "\n"
        << "required_n_seq_max           = " << plan.cached_n_seq_max << "\n"
        << "require_unified              = " << (require_unified ? 1 : 0) << "\n"
        << "estimated_min_cached_ctx     = " << plan.estimated_min_cached_ctx << "\n"
        << "============================================================\n";

    if (actual_n_seq_max < plan.cached_n_seq_max) {
        throw std::runtime_error(
            context_name + " n_seq_max is too small: actual="
            + std::to_string(actual_n_seq_max) + ", required="
            + std::to_string(plan.cached_n_seq_max)
        );
    }
    if (require_unified && actual_n_ctx_seq != actual_n_ctx) {
        throw std::runtime_error(
            context_name + " is not using unified KV cache: actual_n_ctx="
            + std::to_string(actual_n_ctx) + ", actual_n_ctx_seq="
            + std::to_string(actual_n_ctx_seq)
            + ". Set ctx_params.kv_unified=true for the cached context."
        );
    }
    if (static_cast<int64_t>(actual_n_ctx) < plan.required_total_ctx_tokens) {
        throw std::runtime_error(
            context_name + " total KV capacity is too small: actual_n_ctx="
            + std::to_string(actual_n_ctx) + ", required_total_ctx_tokens="
            + std::to_string(plan.required_total_ctx_tokens)
            + ". Increase --ctx or reduce --max-cache-tokens, "
              "prefix length, n_predict, or worker safety tokens."
        );
    }
    if (static_cast<int>(actual_n_ctx_seq) < plan.required_worker_seq_tokens) {
        throw std::runtime_error(
            context_name + " per-sequence context is too small: actual_n_ctx_seq="
            + std::to_string(actual_n_ctx_seq) + ", required_worker_seq_tokens="
            + std::to_string(plan.required_worker_seq_tokens)
        );
    }
}
