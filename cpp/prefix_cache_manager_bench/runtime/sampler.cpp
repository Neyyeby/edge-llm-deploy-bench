#include "sampler.h"

#include <stdexcept>

GreedySampler::GreedySampler(const SamplerConfig& config) {
    if (config.type != SamplerType::Greedy) {
        throw std::runtime_error("unsupported sampler type");
    }

    sampler_ = llama_sampler_init_greedy();
    if (!sampler_) {
        throw std::runtime_error("failed to create greedy sampler");
    }
}

GreedySampler::~GreedySampler() {
    if (sampler_) {
        llama_sampler_free(sampler_);
    }
}

llama_token GreedySampler::sample(llama_context* context, int32_t index) {
    return llama_sampler_sample(sampler_, context, index);
}

void GreedySampler::accept(llama_token token) {
    llama_sampler_accept(sampler_, token);
}
