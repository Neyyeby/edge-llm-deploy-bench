#pragma once

#include "BenchmarkTypes.h"

#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <string>

class JsonLogger {
public:
    JsonLogger() = default;

    explicit JsonLogger(const std::string& output_path) {
        open(output_path);
    }

    void open(const std::string& output_path) {
        output_path_ = output_path;
        ofs_.open(output_path, std::ios::out | std::ios::trunc);
        if (!ofs_.is_open()) {
            throw std::runtime_error("Failed to open JSONL output file: " + output_path);
        }
    }

    bool is_open() const {
        return ofs_.is_open();
    }

    void write_summary(const GenerationResult& result) {
        ensure_open();

        ofs_
            << "{"
            << "\"event\":\"summary\","
            << "\"model_path\":\"" << escape(result.model_path) << "\","
            << "\"prompt_tokens\":" << result.prompt_tokens << ","
            << "\"generated_tokens\":" << result.generated_tokens << ","
            << "\"tokenize_ms\":" << fixed3(result.tokenize_ms) << ","
            << "\"prompt_eval_ms\":" << fixed3(result.prompt_eval_ms) << ","
            << "\"first_token_sample_ms\":" << fixed3(result.first_token_sample_ms) << ","
            << "\"ttft_ms\":" << fixed3(result.ttft_ms) << ","
            << "\"tpot_ms\":" << fixed3(result.tpot_ms) << ","
            << "\"total_decode_ms\":" << fixed3(result.total_decode_ms) << ","
            << "\"total_ms\":" << fixed3(result.total_ms) << ","
            << "\"output_text\":\"" << escape(result.output_text) << "\""
            << "}\n";
    }

    void write_token_records(const GenerationResult& result) {
        ensure_open();

        for (const auto& token : result.token_records) {
            ofs_
                << "{"
                << "\"event\":\"token\","
                << "\"index\":" << token.index << ","
                << "\"token_id\":" << token.token_id << ","
                << "\"token_text\":\"" << escape(token.token_text) << "\","
                << "\"timestamp_ms\":" << fixed3(token.timestamp_ms) << ","
                << "\"latency_from_prev_ms\":" << fixed3(token.latency_from_prev_ms)
                << "}\n";
        }
    }

    void close() {
        if (ofs_.is_open()) {
            ofs_.flush();
            ofs_.close();
        }
    }

private:
    std::ofstream ofs_;
    std::string output_path_;

    void ensure_open() const {
        if (!ofs_.is_open()) {
            throw std::runtime_error("JsonLogger is not open.");
        }
    }

    static std::string escape(const std::string& input) {
        std::ostringstream oss;
        for (const char c : input) {
            switch (c) {
                case '\"': oss << "\\\""; break;
                case '\\': oss << "\\\\"; break;
                case '\b': oss << "\\b"; break;
                case '\f': oss << "\\f"; break;
                case '\n': oss << "\\n"; break;
                case '\r': oss << "\\r"; break;
                case '\t': oss << "\\t"; break;
                default:
                    if (static_cast<unsigned char>(c) < 0x20) {
                        oss << "\\u"
                            << std::hex << std::setw(4) << std::setfill('0')
                            << static_cast<int>(static_cast<unsigned char>(c));
                    } else {
                        oss << c;
                    }
            }
        }
        return oss.str();
    }

    static std::string fixed3(const double value) {
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3) << value;
        return oss.str();
    }
};
