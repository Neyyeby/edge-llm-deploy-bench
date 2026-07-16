#pragma once

#include "llama.h"

enum class SamplerType {
    Greedy,
};

struct SamplerConfig {
    SamplerType type = SamplerType::Greedy;
};

class GreedySampler {
public:
    explicit GreedySampler(const SamplerConfig& config = {});
    ~GreedySampler();

    GreedySampler(const GreedySampler&) = delete;
    GreedySampler& operator=(const GreedySampler&) = delete;

    llama_token sample(llama_context* context, int32_t index = -1);
    void accept(llama_token token);

private:
    llama_sampler* sampler_ = nullptr;
};
