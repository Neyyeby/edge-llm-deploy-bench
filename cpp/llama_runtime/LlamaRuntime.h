#pragma once

#include "llama.h"
#include "BenchmarkTypes.h"

#include <string>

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

    static int estimate_prompt_tokens(const std::string& prompt);
};
