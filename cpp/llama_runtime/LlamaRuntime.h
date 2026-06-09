#pragma once

#include "BenchmarkTypes.h"

#include <string>

class LlamaRuntime {
public:
    LlamaRuntime() = default;
    ~LlamaRuntime() = default;

    bool load(const RuntimeConfig& config);
    GenerationResult generate(const std::string& prompt);

private:
    RuntimeConfig config_;
    bool loaded_ = false;

    static int estimate_prompt_tokens(const std::string& prompt);
};
