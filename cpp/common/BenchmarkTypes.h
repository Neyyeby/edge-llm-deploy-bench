#pragma once

#include "llama.h"

#include <string>
#include <vector>
#include <cstdint>

struct RuntimeConfig {
    std::string model_path;
    int n_ctx = 2048;
    int n_gpu_layers = 999;
    int n_threads = 4;
    int n_predict = 128;
    float temperature = 0.8f;
    int top_k = 40;
    float top_p = 0.95f;
    uint32_t seed = 42;
    bool greedy = true;
};

struct TokenRecord {
    int index = 0;
    llama_token token_id = 0;
    std::string token_text;
    double timestamp_ms = 0.0;
    double latency_from_prev_ms = 0.0;
};

struct GenerationResult {
    std::string model_path;
    std::string prompt;
    std::string output_text;

    double tokenize_ms = 0.0;
    double prompt_eval_ms = 0.0;
    double first_token_sample_ms = 0.0;
    double ttft_ms = 0.0;
    double total_decode_ms = 0.0;
    double total_ms = 0.0;
    double tpot_ms = 0.0;

    int prompt_tokens = 0;
    int generated_tokens = 0;

    std::vector<TokenRecord> token_records;
};
