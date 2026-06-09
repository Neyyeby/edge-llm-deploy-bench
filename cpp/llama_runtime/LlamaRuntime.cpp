#include "LlamaRuntime.h"
#include "Timer.h"

#include <algorithm>
#include <chrono>
#include <sstream>
#include <stdexcept>
#include <thread>

bool LlamaRuntime::load(const RuntimeConfig& config) {
    config_ = config;

    // Version 1 is a fake backend.
    // Later we will replace this with real llama.cpp C API calls:
    // llama_backend_init()
    // llama_model_load_from_file()
    // llama_new_context_with_model()
    loaded_ = true;
    return true;
}

GenerationResult LlamaRuntime::generate(const std::string& prompt) {
    if (!loaded_) {
        throw std::runtime_error("LlamaRuntime::generate called before load().");
    }

    GenerationResult result;
    result.model_path = config_.model_path;
    result.prompt = prompt;
    result.prompt_tokens = estimate_prompt_tokens(prompt);

    Timer total_timer;

    // Fake prompt evaluation.
    // This simulates prefill latency so the logging pipeline can be tested.
    Timer prompt_timer;
    const int fake_prefill_sleep_ms = std::min(200, std::max(20, result.prompt_tokens / 2));
    std::this_thread::sleep_for(std::chrono::milliseconds(fake_prefill_sleep_ms));
    result.prompt_eval_ms = prompt_timer.elapsed_ms();

    Timer decode_timer;
    double prev_timestamp_ms = result.prompt_eval_ms;

    std::ostringstream output;
    const int n_predict = std::max(1, config_.n_predict);

    for (int i = 0; i < n_predict; ++i) {
        Timer token_timer;

        // Fake per-token latency.
        // Real version will call llama_decode() and sampler here.
        std::this_thread::sleep_for(std::chrono::milliseconds(8));

        const double token_latency_ms = token_timer.elapsed_ms();
        const double current_timestamp_ms = result.prompt_eval_ms + decode_timer.elapsed_ms();

        TokenRecord record;
        record.index = i;
        record.token_id = 1000 + i;
        record.token_text = "T" + std::to_string(i);
        record.timestamp_ms = current_timestamp_ms;
        record.latency_from_prev_ms = current_timestamp_ms - prev_timestamp_ms;

        prev_timestamp_ms = current_timestamp_ms;

        result.token_records.push_back(record);
        output << record.token_text << " ";
    }

    result.generated_tokens = static_cast<int>(result.token_records.size());
    result.output_text = output.str();
    result.total_decode_ms = decode_timer.elapsed_ms();
    result.total_ms = total_timer.elapsed_ms();

    if (!result.token_records.empty()) {
        result.ttft_ms = result.token_records.front().timestamp_ms;
    }

    if (result.generated_tokens > 1) {
        result.tpot_ms = result.total_decode_ms / static_cast<double>(result.generated_tokens);
    } else {
        result.tpot_ms = result.total_decode_ms;
    }

    return result;
}

int LlamaRuntime::estimate_prompt_tokens(const std::string& prompt) {
    if (prompt.empty()) {
        return 0;
    }

    std::istringstream iss(prompt);
    int count = 0;
    std::string word;
    while (iss >> word) {
        ++count;
    }

    // Very rough approximation:
    // English/Chinese mixed prompts are not accurately counted by whitespace.
    // This is only for fake backend smoke testing.
    return std::max(1, count);
}
