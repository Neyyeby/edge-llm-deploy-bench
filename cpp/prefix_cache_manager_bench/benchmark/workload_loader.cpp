#include "workload_loader.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

PrefixType parse_prefix_type(const std::string& value) {
    if (value == "system_prompt") {
        return PrefixType::SystemPrompt;
    }

    if (value == "tool_schema") {
        return PrefixType::ToolSchema;
    }

    if (value == "fewshot_examples") {
        return PrefixType::FewShotExamples;
    }

    if (value == "rag_document") {
        return PrefixType::RagDocument;
    }

    if (value == "conversation_history") {
        return PrefixType::ConversationHistory;
    }

    if (value == "code_context") {
        return PrefixType::CodeContext;
    }

    throw std::runtime_error(
        "unknown semantic prefix type: "
        + value
    );
}

// File / Token Helpers
// ============================================================

std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path);
    if (!ifs) {
        throw std::runtime_error("failed to open file: " + path);
    }

    return std::string(
        (std::istreambuf_iterator<char>(ifs)),
        std::istreambuf_iterator<char>()
    );
}

std::string hash_tokens(const std::vector<llama_token>& tokens) {
    // 64-bit FNV-1a over token ids.
    uint64_t h = 1469598103934665603ull;

    for (llama_token token : tokens) {
        uint32_t x = static_cast<uint32_t>(token);

        for(int i = 0; i < 4; ++i) {
            const uint8_t byte = static_cast<uint8_t>((x >> (i * 8)) & 0xffu);
            h ^= byte;
            h *= 1099511628211ull;
        }
    }

    std::ostringstream oss;
    oss << std::hex << std::setw(16) << std::setfill('0') << h;
    return oss.str();
}

std::vector<llama_token> slice_prefix (
    const std::vector<llama_token>& all_tokens,
    int prefix_len
) {
    if (prefix_len <= 0) {
        throw std::runtime_error("prefix_len must be positive");
    }

    if(static_cast<int>(all_tokens.size()) < prefix_len) {
        throw std::runtime_error(
            "prefix corpus does not have enough tokens. available=" +
            std::to_string(all_tokens.size()) +
            ", request=" +
            std::to_string(prefix_len)
        );
    }

    return std::vector<llama_token>(
        all_tokens.begin(),
        all_tokens.begin() + prefix_len
    );
}

PrefixWorkloadItem make_prefix_item(
    const std::string& name,
    const std::vector<llama_token>& tokens,
    PrefixType prefix_type,
    const std::string& source_file = ""
) {
    PrefixWorkloadItem item;

    item.prefix_name = name;
    item.prefix_type = prefix_type;
    item.source_file = source_file;
    item.prefix_len =
        static_cast<int>(tokens.size());
    item.prefix_tokens = tokens;
    item.prefix_hash =
        hash_tokens(tokens);

    return item;
}

std::string trim_copy(const std::string& input) {
    size_t begin = 0;

    while (
        begin < input.size()
        && std::isspace(static_cast<unsigned char>(input[begin]))
    ) {
        ++begin;
    }

    size_t end = input.size();

    while (
        end > begin
        && std::isspace(static_cast<unsigned char>(input[end - 1]))
    ) {
        --end;
    }

    return input.substr(
        begin,
        end - begin
    );
}

struct ParsedTsvRow {
    int line_number = 0;
    std::vector<std::string> fields;
};

std::vector<ParsedTsvRow> read_tsv_rows(
    const std::string& path,
    size_t expected_fields
) {
    std::ifstream ifs(path);

    if (!ifs) {
        throw std::runtime_error(
            "failed to open TSV file: "
            + path
        );
    }

    std::vector<ParsedTsvRow> rows;

    std::string line;
    int line_number = 0;

    while (std::getline(ifs, line)) {
        ++line_number;

        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }

        const std::string trimmed = trim_copy(line);

        if (trimmed.empty() || trimmed.front() == '#') {
            continue;
        }

        std::vector<std::string> fields;
        std::istringstream iss(line);
        std::string field;

        while(std::getline(iss, field, '\t')) {
            fields.push_back(trim_copy(field));
        }

        if (fields.size() != expected_fields) {
            throw std::runtime_error(
                "invalid TSV field count: file="
                + path
                + ", line="
                + std::to_string(line_number)
                + ", expected="
                + std::to_string(expected_fields)
                + ", actual="
                + std::to_string(fields.size())
            );
        }

        ParsedTsvRow row;
        row.line_number = line_number;
        row.fields = std::move(fields);

        rows.push_back(std::move(row));
    }

    return rows;
}

// ============================================================
// Workload Building
// ============================================================

SemanticWorkload load_semantic_workload(
    const Config& cfg,
    const WorkloadTokenizer& tokenize_text
) {
    SemanticWorkload workload;

    std::unordered_map<std::string, int> prefix_index_by_id;

    std::unordered_map<std::string, int> query_index_by_id;

    std::unordered_set<std::string> seen_prefix_hashes;

    // --------------------------------------------------------
    // Prefix manifest
    // --------------------------------------------------------
    const auto prefix_rows =
        read_tsv_rows(cfg.semantic_prefix_manifest, 3);

    for (const auto& row : prefix_rows) {

        const std::string& prefix_id = row.fields[0];
        const std::string& type_text = row.fields[1];
        const std::string& source_file = row.fields[2];

        if (
            prefix_index_by_id.find(prefix_id)
            != prefix_index_by_id.end()
        ) {
            throw std::runtime_error(
                "duplicate semantic prefix id: "
                + prefix_id
            );
        }

        const std::string content = read_text_file(source_file);

        PrefixWorkloadItem item;
        item.prefix_name = prefix_id;
        item.prefix_type = parse_prefix_type(type_text);
        item.source_file = source_file;

        item.prefix_tokens =
            tokenize_text(
                content,
                true
            );

        item.prefix_len = static_cast<int>(item.prefix_tokens.size());

        item.prefix_hash = hash_tokens(item.prefix_tokens);

        if (!seen_prefix_hashes.insert(item.prefix_hash).second) {
            throw std::runtime_error(
                "duplicate semantic prefix token hash: "
                + item.prefix_hash
            );
        }

        const int index = static_cast<int>(workload.prefixes.size());

        prefix_index_by_id[prefix_id] = index;

        workload.prefixes.push_back(std::move(item));
    }

    // --------------------------------------------------------
    // Query manifest
    // --------------------------------------------------------
    const auto query_rows =
        read_tsv_rows(cfg.semantic_query_manifest, 2);

    for (const auto& row : query_rows) {

        const std::string& query_id = row.fields[0];
        const std::string& source_file = row.fields[1];

        if (
            query_index_by_id.find(query_id)
            != query_index_by_id.end()
        ) {
            throw std::runtime_error(
                "duplicate semantic query id: "
                + query_id
            );
        }

        QueryWorkloadItem item;
        item.query_name = query_id;
        item.source_file = source_file;

        item.query_tokens =
            tokenize_text(
                read_text_file(source_file),
                false
            );

        const int index = static_cast<int>(workload.queries.size());

        query_index_by_id[query_id] = index;

        workload.queries.push_back(std::move(item));
    }

    // --------------------------------------------------------
    // Request trace
    // --------------------------------------------------------
    const auto request_rows =
        read_tsv_rows(cfg.semantic_request_trace, 2);

    for (const auto& row : request_rows) {

        const std::string& prefix_id = row.fields[0];
        const std::string& query_id = row.fields[1];

        const auto prefix_it = prefix_index_by_id.find(prefix_id);
        if (prefix_it == prefix_index_by_id.end()) {
            throw std::runtime_error(
                "request trace references unknown prefix: "
                + prefix_id
            );
        }

        const auto query_it = query_index_by_id.find(query_id);
        if (query_it == query_index_by_id.end()) {
            throw std::runtime_error(
                "request trace references unknown query: "
                + query_id
            );
        }

        RequestWorkloadItem request;
        request.prefix_index = prefix_it->second;
        request.query_index = query_it->second;

        workload.requests.push_back(request);
    }

    if (workload.prefixes.empty()) {
        throw std::runtime_error(
            "semantic workload has no prefixes"
        );
    }

    if (workload.queries.empty()) {
        throw std::runtime_error(
            "semantic workload has no queries"
        );
    }

    if (workload.requests.empty()) {
        throw std::runtime_error(
            "semantic workload has no requests"
        );
    }

    return workload;
}

std::vector<PrefixWorkloadItem> build_smoke_prefix_workload(
    const Config& cfg,
    const std::vector<llama_token>& prefix_all
) {
    std::vector<PrefixWorkloadItem> prefixes;

    const std::vector<std::pair<std::string, int>> specs = {
        {"prefix_A", 128},
        {"prefix_B", 256},
        {"prefix_C", 512},
    };

    for (const auto& spec : specs) {
        prefixes.push_back(
            make_prefix_item(
                spec.first,
                slice_prefix(prefix_all, spec.second),
                PrefixType::Smoke,
                cfg.prefix_file
            )
        );
    }

    return prefixes;
}

std::vector<PrefixWorkloadItem> build_synthetic_prefix_workload(
    const Config& cfg,
    const std::vector<llama_token>& prefix_all
) {
    if (static_cast<int>(prefix_all.size()) < cfg.prefix_max_len) {
        throw std::runtime_error(
            "prefix corpus does not have enough tokens for prefix_max_len"
        );
    }

    std::vector<PrefixWorkloadItem> prefixes;
    prefixes.reserve(static_cast<size_t>(cfg.num_prefixes));

    const int available = static_cast<int>(prefix_all.size());
    const int len_span = cfg.prefix_max_len - cfg.prefix_min_len + 1;

    const int stride = std::max(
        1,
        (available - cfg.prefix_max_len) / std::max(1, cfg.num_prefixes - 1)
    );

    for (int i = 0; i < cfg.num_prefixes; ++i) {
        //i * 37：用质数 37 作为乘子，把线性递增的 i 打散
        //最终长度落在 [prefix_min_len, prefix_max_len] 区间内
        const int prefix_len =
            cfg.prefix_min_len + ((i * 37) % len_span);

        const int max_start = available - prefix_len;
        //start：i * stride 在 [0, max_start] 范围内循环取模
        const int start = (i * stride) % (max_start + 1);
        std::vector<llama_token> tokens(
            prefix_all.begin() + start,
            prefix_all.begin() + start + prefix_len
        );

        std::ostringstream name;
        name << "prefix_" << std::setw(2) << std::setfill('0') << i;

        prefixes.push_back(
            make_prefix_item(
                name.str(),
                tokens,
                PrefixType::Synthetic,
                cfg.prefix_file
            )
        );
    }

    return prefixes;
}

std::vector<PrefixWorkloadItem> build_prefix_workload(
    const Config& cfg,
    const std::vector<llama_token>& prefix_all
) {
    if (cfg.workload_mode == "smoke") {
        return build_smoke_prefix_workload(cfg, prefix_all);
    }

    return build_synthetic_prefix_workload(cfg, prefix_all);
}

std::vector<int> build_smoke_request_sequence() {
    return {0, 1, 0, 2, 1, 0};
}

std::vector<int> build_synthetic_request_sequence(
    const Config& cfg,
    int num_prefixes
) {
    if (num_prefixes <= 0) {
        throw std::runtime_error("num_prefixes must be positive");
    }

    std::vector<int> sequence;
    sequence.reserve(static_cast<size_t>(cfg.num_requests));

    std::mt19937 rng(static_cast<uint32_t>(cfg.workload_seed));
    std::bernoulli_distribution choose_hot(cfg.hot_prefix_ratio);

    const int hot_count = std::min(cfg.hot_prefix_count, num_prefixes);

    std::uniform_int_distribution<int> hot_dist(0, hot_count - 1);
    std::uniform_int_distribution<int> cold_dist(
        hot_count,
        std::max(hot_count, num_prefixes - 1)
    );

    for (int i = 0; i < cfg.num_requests; ++i) {
        const bool no_cold_prefix = hot_count >= num_prefixes;
        const bool use_hot = no_cold_prefix || choose_hot(rng);

        if (use_hot) {
            sequence.push_back(hot_dist(rng));
        } else {
            sequence.push_back(cold_dist(rng));
        }
    }

    return sequence;
}

std::vector<int> build_request_sequence(
    const Config& cfg,
    int num_prefixes
) {
    if (cfg.workload_mode == "smoke") {
        return build_smoke_request_sequence();
    }

    return build_synthetic_request_sequence(cfg, num_prefixes);
}

std::vector<RequestWorkloadItem>
wrap_prefix_sequence_as_requests(
    const std::vector<int>& prefix_sequence
) {
    std::vector<RequestWorkloadItem> requests;
    requests.reserve(prefix_sequence.size());

    for (int prefix_index : prefix_sequence) {
        RequestWorkloadItem request;
        request.prefix_index = prefix_index;
        request.query_index = 0;

        requests.push_back(std::move(request));
    }

    return requests;
}

// ============================================================

}  // namespace

SemanticWorkload load_workload(
    const Config& cfg,
    const WorkloadTokenizer& tokenize_text
) {
    if (cfg.workload_mode == "semantic") {
        return load_semantic_workload(cfg, tokenize_text);
    }

    const std::string prefix_text = read_text_file(cfg.prefix_file);
    const std::string query_text = read_text_file(cfg.query_file);
    const std::vector<llama_token> prefix_all =
        tokenize_text(prefix_text, true);

    SemanticWorkload workload;
    QueryWorkloadItem query;
    query.query_name = "query_1";
    query.source_file = cfg.query_file;
    query.query_tokens = tokenize_text(query_text, false);
    workload.queries.push_back(std::move(query));
    workload.prefixes = build_prefix_workload(cfg, prefix_all);
    const std::vector<int> prefix_sequence =
        build_request_sequence(cfg, static_cast<int>(workload.prefixes.size()));
    workload.requests = wrap_prefix_sequence_as_requests(prefix_sequence);
    return workload;
}
