#pragma once

#include "config.h"
#include "types.h"

#include "llama.h"

#include <cstdint>
#include <string>
#include <vector>

class LlamaContextHandle {
public:
    LlamaContextHandle() = default;
    explicit LlamaContextHandle(llama_context* context);
    ~LlamaContextHandle();

    LlamaContextHandle(const LlamaContextHandle&) = delete;
    LlamaContextHandle& operator=(const LlamaContextHandle&) = delete;
    LlamaContextHandle(LlamaContextHandle&& other) noexcept;
    LlamaContextHandle& operator=(LlamaContextHandle&& other) noexcept;

    llama_context* get() const;
    llama_memory_t memory() const;

private:
    llama_context* context_ = nullptr;
};

class LlamaRuntimeAdapter {
public:
    LlamaRuntimeAdapter();
    ~LlamaRuntimeAdapter();

    LlamaRuntimeAdapter(const LlamaRuntimeAdapter&) = delete;
    LlamaRuntimeAdapter& operator=(const LlamaRuntimeAdapter&) = delete;

    void load_model(const std::string& model_path, int n_gpu_layers);
    llama_model* model() const;
    const llama_vocab* vocab() const;

    LlamaContextHandle create_context(
        const Config& cfg,
        uint32_t n_seq_max,
        bool kv_unified
    ) const;

private:
    bool backend_initialized_ = false;
    llama_model* model_ = nullptr;
};

std::vector<llama_token> tokenize(
    const llama_vocab* vocab,
    const std::string& text,
    bool add_special
);

std::string token_to_piece(const llama_vocab* vocab, llama_token token);
bool is_eog_token(const llama_vocab* vocab, llama_token token);

EvalStats eval_tokens(
    llama_context* context,
    const std::vector<llama_token>& tokens,
    int start_pos,
    llama_seq_id seq_id,
    bool logits_last
);

llama_memory_t context_memory(llama_context* context);
uint32_t context_size(const llama_context* context);
uint32_t context_sequence_size(const llama_context* context);
uint32_t context_max_sequences(const llama_context* context);

void synchronize(llama_context* context);
std::vector<float> snapshot_logits(llama_context* context, const llama_vocab* vocab);
void seq_copy(llama_memory_t memory, llama_seq_id source, llama_seq_id target,
              llama_pos begin, llama_pos end);
bool seq_remove(llama_memory_t memory, llama_seq_id sequence,
                llama_pos begin, llama_pos end);
void seq_keep(llama_memory_t memory, llama_seq_id sequence);
llama_pos seq_pos_min(llama_memory_t memory, llama_seq_id sequence);
llama_pos seq_pos_max(llama_memory_t memory, llama_seq_id sequence);

void validate_context_capacity(
    const llama_context* context,
    const ContextCapacityPlan& plan,
    const std::string& context_name,
    bool require_unified
);
