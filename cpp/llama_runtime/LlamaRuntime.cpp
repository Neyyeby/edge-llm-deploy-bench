#include "LlamaRuntime.h"
#include "Timer.h"

#include <algorithm>
#include <chrono>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <iostream>

LlamaRuntime::~LlamaRuntime() {
    if (context_ !=nullptr) {
        llama_free(context_);
        context_=nullptr;
    }

    if (model_ !=nullptr) {
        llama_model_free(model_);
        model_=nullptr;
    }

    if(backend_initialized_) {
        llama_backend_free();
        backend_initialized_ = false;  
    }
}


bool LlamaRuntime::load(const RuntimeConfig& config) {
    config_ = config;

    if (config.model_path.empty()) {
        std::cerr << "[llama] model_path is empty\n";
        return false;
    }

    std::cerr << "[llama] initializing backend...\n";
    llama_backend_init();
    backend_initialized_ = true;
    
    std::cerr << "[llama] loading model: " << config_.model_path << "\n";

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = config_.n_gpu_layers;

    model_ = llama_model_load_from_file(config_.model_path.c_str(), model_params);
    if (model_==nullptr) {
        std::cerr <<"[llama] failed to load model\n";
        return false;
    }

    std::cerr << "[llama] creating context...\n";

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx = config_.n_ctx;
    ctx_params.n_threads = config_.n_threads;
    ctx_params.n_threads_batch = config_.n_threads;
    ctx_params.n_batch = config_.n_ctx;
    ctx_params.no_perf = false;

    context_ = llama_init_from_model(model_, ctx_params);
    if (context_ == nullptr) {
        std::cerr << "[llama] failed to create context\n";
        return false;
    }

    loaded_ = true;
    std::cerr << "[llama] model loaded successfully\n";
    std::cerr << "[llama] n_ctx         = " << config_.n_ctx << "\n";
    std::cerr << "[llama] n_gpu_layers  = " << config_.n_gpu_layers << "\n";
    std::cerr << "[llama] n_threads     = " << config_.n_threads << "\n";

    return true;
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


std::vector<llama_token> LlamaRuntime::tokenize_prompt(const std::string& prompt) const{
    if (model_ == nullptr){
        throw std::runtime_error("tokenize_prompt called before model is loaded.");
    }

    const llama_vocab* vocab =llama_model_get_vocab(model_);
    if (vocab == nullptr){
        throw std::runtime_error("failed to get llama vocab from model.");
    }

    const bool is_first = (llama_memory_seq_pos_max(llama_get_memory(context_), 0) == 0);

    const int n_prompt = -llama_tokenize(vocab,prompt.c_str(),static_cast<int32_t>(prompt.size()),NULL,0,is_first,true);
    if(n_prompt <= 0) {
        throw std::runtime_error("failed to estimate prompt token count");
    }

    std::vector<llama_token>tokens(n_prompt);
    const int n_tokens = llama_tokenize(
        vocab,
        prompt.c_str(),
        static_cast<int32_t>(prompt.size()),
        tokens.data(),
        static_cast<int32_t>(tokens.size()),
        is_first,
        true
    );

    if (n_tokens <= 0) {
        throw std::runtime_error("failed to tokenize prompt");
    }

    tokens.resize(n_tokens);
    return tokens;
}

bool LlamaRuntime::eval_prompt(const std::vector<llama_token>& tokens, double& prompt_eval_ms){
    if (context_ == nullptr) {
        std::cerr << "[runtime] eval_prompt called before context is created.\n";
        return false;
    }

    if (tokens.empty()) {
        std::cerr << "[runtime] prompt token list is empty.\n";
        return false;
    }

    if (static_cast<int>(tokens.size()) > config_.n_ctx) {
        std::cerr << "[runtime] prompt tokens exceed context: "
                  << tokens.size() << " > " << config_.n_ctx << "\n";
        return false;
    }

    llama_batch batch = llama_batch_get_one(
        const_cast<llama_token*>(tokens.data()),
        static_cast<int32_t>(tokens.size())
    );

    Timer timer;
    const int ret = llama_decode(context_,batch);
    prompt_eval_ms = timer.elapsed_ms();

    if (ret != 0) {
        std::cerr << "[runtime] llama_decode failed during prompt_eval, ret = "
                  << ret << "\n";
        return false;
    }

    std::cerr << "[runtime] prompt eval finished\n";
    std::cerr << "[runtime] prompt_tokens = " << tokens.size() << "\n";
    std::cerr << "[runtime] prompt_eval_ms = " << prompt_eval_ms << "\n";
    
    return true;
}


GenerationResult LlamaRuntime::generate(const std::string& prompt) {
    if (!loaded_) {
        throw std::runtime_error("LlamaRuntime::generate called before load().");
    }

    GenerationResult result;
    result.model_path = config_.model_path;
    result.prompt = prompt;

    Timer total_timer;

    //Step1 : tokenize
    const auto prompt_tokens = tokenize_prompt(prompt);
    result.prompt_tokens=static_cast<int>(prompt_tokens.size());

    //Step2 : prompt prefill
    double prompt_eval_ms =0.0;
    if (!eval_prompt(prompt_tokens,prompt_eval_ms)) {
        throw std::runtime_error("failed to evaluate prompt.");
    }
    result.prompt_eval_ms = prompt_eval_ms;

    //Step3 : fake 
    Timer decode_timer;
    double prev_timestamp_ms = result.prompt_eval_ms;

    std::ostringstream output;
    const int n_predict = std::max(1, config_.n_predict);

    for (int i = 0; i < n_predict; ++i) {
        Timer token_timer;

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

    if (result.generated_tokens > 0) {
        result.tpot_ms = result.total_decode_ms / static_cast<double>(result.generated_tokens);
    }

    return result;
}