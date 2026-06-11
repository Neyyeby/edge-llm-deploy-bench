#pragma once

#include "llama.h"
#include "BenchmarkTypes.h"

#include <string>
#include <vector>

class LlamaRuntime {
public:
    LlamaRuntime() = default;
    ~LlamaRuntime();
    
    LlamaRuntime(const LlamaRuntime&) = delete;
    LlamaRuntime& operator=(const LlamaRuntime&) = delete;
    LlamaRuntime(LlamaRuntime&&) = delete;
    LlamaRuntime& operator=(LlamaRuntime&&) = delete;

    bool load(const RuntimeConfig& config);
    GenerationResult generate(const std::string& prompt);

private:
    RuntimeConfig config_;
    bool loaded_ = false;

    llama_model* model_ = nullptr;
    llama_context* context_ = nullptr;
    bool backend_initialized_ = false; 

    std::vector<llama_token> tokenize_prompt(const std::string& prompt) const;
    bool eval_prompt(const std::vector<llama_token>& tokens, double& prompt_eval_ms);

    std::string token_to_piece(llama_token token) const;
    bool is_eog_token(llama_token token) const;

    static int estimate_prompt_tokens(const std::string& prompt);
};
