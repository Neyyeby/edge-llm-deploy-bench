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



std::string LlamaRuntime::token_to_piece(llama_token token) const {
    const llama_vocab* vocab = llama_model_get_vocab(model_);
    if (vocab == nullptr) {
        throw std::runtime_error("failed to get vocab.");
    }

    char buf[256];

    const int n = llama_token_to_piece(
        vocab,
        token,
        buf,
        sizeof(buf),
        0,
        true
    );
    
    if (n < 0) {
        throw std::runtime_error("failed to convert token to piece.");
    }

    return std::string(buf,n);
}

bool LlamaRuntime::is_eog_token(llama_token token) const {
    const llama_vocab* vocab = llama_model_get_vocab(model_);
    if (vocab == nullptr) {
        throw std::runtime_error("failed to get vocab.");
    }

    return llama_vocab_is_eog(vocab,token);
}


llama_sampler* LlamaRuntime::create_sampler() const {
    auto sparams = llama_sampler_chain_default_params();
    sparams.no_perf = false;

    llama_sampler* sampler = llama_sampler_chain_init(sparams);
    if (sampler == nullptr) {
        throw std::runtime_error("failed to create llama sampler chain.");
    }

    if (config_.greedy) {
        llama_sampler_chain_add(sampler,llama_sampler_init_greedy());
        return sampler;
    }

    llama_sampler_chain_add(sampler, llama_sampler_init_top_k(config_.top_k));
    llama_sampler_chain_add(sampler, llama_sampler_init_top_p(config_.top_p, 1));
    llama_sampler_chain_add(sampler, llama_sampler_init_temp(config_.temperature));
    llama_sampler_chain_add(sampler, llama_sampler_init_dist(config_.seed));

    return sampler;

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
    Timer tokenize_timer;
    const auto prompt_tokens = tokenize_prompt(prompt);
    result.tokenize_ms = tokenize_timer.elapsed_ms();
    result.prompt_tokens=static_cast<int>(prompt_tokens.size());

    //Step2 : prompt prefill
    double prompt_eval_ms =0.0;
    if (!eval_prompt(prompt_tokens,prompt_eval_ms)) {
        throw std::runtime_error("failed to evaluate prompt.");
    }
    result.prompt_eval_ms = prompt_eval_ms;

    //Step3 : greedy sampler + docode loop
    llama_sampler* sampler = create_sampler();
    
    Timer decode_timer;
    double prev_timestamp_ms = result.tokenize_ms + result.prompt_eval_ms;

    std::ostringstream output;
    const int n_predict = std::max(1,config_.n_predict);

    for (int i = 0; i < n_predict; ++i) {
        //1.sample from current logits
        llama_token new_token_id = llama_sampler_sample(sampler,context_,-1);

        //2.stop if EOG
        if (is_eog_token(new_token_id)) {
            std::cerr << "[runtime] EOG token reached at index : " << i << "\n";
            break;
        }

        //3.token_id -> text
        std::string piece = token_to_piece(new_token_id);

        //4.record token-level timing
        const double current_timestamp_ms = total_timer.elapsed_ms();

        TokenRecord record;
        record.index = i;
        record.token_id = new_token_id;
        record.token_text = piece;
        record.timestamp_ms = current_timestamp_ms;
        record.latency_from_prev_ms = current_timestamp_ms - prev_timestamp_ms;

        prev_timestamp_ms = current_timestamp_ms;

        result.token_records.push_back(record);
        output << piece;

        //5.decode this token to prepare logits for next token
        if (i+1 < n_predict) {
            llama_batch batch = llama_batch_get_one(&new_token_id,1);
            const int ret = llama_decode(context_,batch);
            
            if (ret != 0) {
                llama_sampler_free(sampler);
                throw std::runtime_error("llama_decode failed during token decode.");
            } 
        }
    }
    llama_sampler_free(sampler);

    result.generated_tokens = static_cast<int>(result.token_records.size());
    result.output_text = output.str();
    result.total_decode_ms = decode_timer.elapsed_ms();
    result.total_ms = total_timer.elapsed_ms();

    if (!result.token_records.empty()) {
        result.ttft_ms = result.token_records.front().timestamp_ms;
        result.first_token_sample_ms = result.token_records.front().latency_from_prev_ms;
    } else {
        result.ttft_ms = 0.0;
        result.first_token_sample_ms = 0.0;
    }

    if (result.generated_tokens > 1) {
        double sum_inter_token_ms = 0.0;

        for (int i = 1; i < result.generated_tokens; ++i) {
            sum_inter_token_ms += result.token_records[i].latency_from_prev_ms;
        }

        result.tpot_ms = sum_inter_token_ms / static_cast<double>(result.generated_tokens-1);
    } else {
        result.tpot_ms = 0.0;
    }

    return result;
}
