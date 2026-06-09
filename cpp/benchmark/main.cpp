#include "JsonLogger.h"
#include "LlamaRuntime.h"

#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

void print_help() {
    std::cout
        << "edge_llm_runtime\n"
        << "\n"
        << "Usage:\n"
        << "  edge_llm_runtime --model <path> [--prompt <text> | --prompt-file <file>] [options]\n"
        << "\n"
        << "Options:\n"
        << "  --model <path>        Model path. In fake backend, this is only recorded.\n"
        << "  --prompt <text>       Prompt text.\n"
        << "  --prompt-file <file>  Read prompt from file.\n"
        << "  --n-predict <int>     Number of tokens to generate. Default: 32\n"
        << "  --ctx <int>           Context length. Default: 2048\n"
        << "  --ngl <int>           GPU layers. Default: 999\n"
        << "  --threads <int>       CPU threads. Default: 4\n"
        << "  --output <file>       JSONL output path. Default: outputs/benchmark/fake_cpp_runtime.jsonl\n"
        << "  --help                Show this help.\n";
}

std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) {
        throw std::runtime_error("Failed to open prompt file: " + path);
    }

    std::string content;
    std::string line;
    while (std::getline(ifs, line)) {
        content += line;
        content += "\n";
    }
    return content;
}

} // namespace

int main(int argc, char** argv) {
    RuntimeConfig config;
    config.n_predict = 32;

    std::string prompt = "You are a helpful edge LLM runtime benchmark assistant.";
    std::string prompt_file;
    std::string output_path = "outputs/benchmark/fake_cpp_runtime.jsonl";

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];

        auto require_value = [&](const std::string& name) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error("Missing value for argument: " + name);
            }
            return argv[++i];
        };

        if (arg == "--help" || arg == "-h") {
            print_help();
            return 0;
        } else if (arg == "--model") {
            config.model_path = require_value(arg);
        } else if (arg == "--prompt") {
            prompt = require_value(arg);
        } else if (arg == "--prompt-file") {
            prompt_file = require_value(arg);
        } else if (arg == "--n-predict") {
            config.n_predict = std::stoi(require_value(arg));
        } else if (arg == "--ctx") {
            config.n_ctx = std::stoi(require_value(arg));
        } else if (arg == "--ngl") {
            config.n_gpu_layers = std::stoi(require_value(arg));
        } else if (arg == "--threads") {
            config.n_threads = std::stoi(require_value(arg));
        } else if (arg == "--output") {
            output_path = require_value(arg);
        } else {
            throw std::runtime_error("Unknown argument: " + arg);
        }
    }

    if (!prompt_file.empty()) {
        prompt = read_text_file(prompt_file);
    }

    if (config.model_path.empty()) {
        config.model_path = "FAKE_MODEL_PATH";
    }

    try {
        LlamaRuntime runtime;
        if (!runtime.load(config)) {
            std::cerr << "[error] Failed to load runtime.\n";
            return 1;
        }

        const GenerationResult result = runtime.generate(prompt);

        JsonLogger logger(output_path);
        logger.write_summary(result);
        logger.write_token_records(result);
        logger.close();

        std::cout << "[ok] Runtime smoke test finished.\n";
        std::cout << "[info] output_path       = " << output_path << "\n";
        std::cout << "[info] prompt_tokens     = " << result.prompt_tokens << "\n";
        std::cout << "[info] generated_tokens  = " << result.generated_tokens << "\n";
        std::cout << "[info] ttft_ms           = " << result.ttft_ms << "\n";
        std::cout << "[info] tpot_ms           = " << result.tpot_ms << "\n";
        std::cout << "[info] total_ms          = " << result.total_ms << "\n";

    } catch (const std::exception& e) {
        std::cerr << "[error] " << e.what() << "\n";
        return 1;
    }

    return 0;
}
