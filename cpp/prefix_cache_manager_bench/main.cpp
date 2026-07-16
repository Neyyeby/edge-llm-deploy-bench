#include "llama.h"
#include "config.h"
#include "metrics.h"
#include "types.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <cctype>
#include <optional>
#include <random>
#include <unordered_map>
#include <unordered_set>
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

std::vector<llama_token> tokenize(
    const llama_vocab* vocab,
    const std::string& text,
    bool add_special
) {
    const int32_t text_len = static_cast<int32_t>(text.size());

    int32_t n = llama_tokenize(
        vocab,
        text.c_str(),
        text_len,
        nullptr,
        0,
        add_special,
        true
    );

    if (n < 0) {
        n = -n;
    }

    if (n <= 0) {
        throw std::runtime_error("unexpected token count in tokenizer sizing call");
    }

    std::vector<llama_token> tokens(static_cast<size_t>(n));

    const int32_t n_actual = llama_tokenize(
        vocab,
        text.c_str(),
        text_len,
        tokens.data(),
        static_cast<int32_t>(tokens.size()),
        add_special,
        true
    );

    if (n_actual <= 0) {
        throw std::runtime_error("llama_tokenize failed");
    }

    tokens.resize(static_cast<size_t>(n_actual));
    return tokens;
}

std::string token_to_piece(const llama_vocab* vocab, llama_token token) {
    std::vector<char> buf(128);

    while (true) {
        const int n = llama_token_to_piece(
            vocab,
            token,
            buf.data(),
            static_cast<int32_t>(buf.size()),
            0,
            true
        );

        if (n < 0) {
            buf.resize(buf.size() * 2);
            continue;
        }

        return std::string(buf.data(), static_cast<size_t>(n));
    }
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

std::vector<llama_token> slice_token_suffix(
    const std::vector<llama_token>& tokens,
    int begin
) {
    if (
        begin < 0 
        || begin > static_cast<int>(tokens.size())
    ) {
        throw std::runtime_error(
            "invalid token suffix begin"
        );
    }

    return std::vector<llama_token>(
        tokens.begin() + begin,
        tokens.end()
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
    const llama_vocab* vocab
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
            tokenize(
                vocab,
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
            tokenize(
                vocab,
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
// llama.cpp Runtime Helpers
// ============================================================

llama_context* create_context(
    llama_model* model,
    const Config& cfg,
    uint32_t n_seq_max,
    bool kv_unified
) {
    if (n_seq_max == 0) {
        throw std::runtime_error("n_seq_max must be positive");
    }

    llama_context_params ctx_params = llama_context_default_params();

    ctx_params.n_ctx = static_cast<uint32_t>(cfg.n_ctx);
    ctx_params.n_batch = static_cast<uint32_t>(cfg.n_batch);
    ctx_params.n_ubatch = static_cast<uint32_t>(cfg.n_ubatch);

    // cache seq ids: 0...(max_cache_entries - 1)
    // worker seq id: max_cache_entries
    ctx_params.n_seq_max = n_seq_max;

    // Partial KV reuse requires all logical sequences to share one KV stream.
    // Otherwise a range-based seq_cp becomes a cross-stream buffer copy and
    // llama.cpp only permits a full-buffer copy in that path.
    ctx_params.kv_unified = kv_unified;

    ctx_params.n_threads = cfg.n_threads;
    ctx_params.n_threads_batch = cfg.n_threads;
    ctx_params.no_perf = false;

    llama_context* ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) {
        throw std::runtime_error("failed to create llama context");
    }

    return ctx;
}

void clear_seq(llama_context* ctx, llama_seq_id seq_id) {
    llama_memory_t mem = llama_get_memory(ctx);

    llama_memory_seq_rm(mem, seq_id, -1, -1);
}

EvalStats eval_tokens(
    llama_context* ctx,
    const std::vector<llama_token>& tokens,
    int start_pos,
    llama_seq_id seq_id,
    bool logits_last
) {
    if (tokens.empty()) {
        return {};
    }

    llama_batch batch = llama_batch_init(
        static_cast<int32_t>(tokens.size()),
        0,
        1
    );

    batch.n_tokens = static_cast<int32_t>(tokens.size());

    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        batch.token[i] = tokens[static_cast<size_t>(i)];
        batch.pos[i] = static_cast<llama_pos>(start_pos + i);

        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = seq_id;

        batch.logits[i] = 0;
    }

    if (logits_last) {
        batch.logits[batch.n_tokens - 1] = 1;
    }

    Timer timer;
    const int ret = llama_decode(ctx, batch);
    const double eval_ms = timer.elapsed_ms();

    llama_batch_free(batch);

    if (ret != 0) {
        throw std::runtime_error(
            "llama_decode failed during eval_tokens, ret=" + std::to_string(ret)
        );
    }

    EvalStats stats;
    stats.eval_ms = eval_ms;
    stats.n_tokens = static_cast<int>(tokens.size());
    return stats;
}

DecodeResult decode_greedy(
    llama_context* ctx,
    const llama_vocab* vocab,
    int start_pos,
    int n_predict,
    double prefix_to_logits_ms,
    llama_seq_id seq_id
) {
    DecodeResult result;

    llama_sampler* sampler = llama_sampler_init_greedy();
    if (!sampler) {
        throw std::runtime_error("failed to create greedy sampler");
    }

    Timer total_decode_timer;

    for (int i = 0; i < n_predict; ++i) {
        Timer sample_timer;
        llama_token token = llama_sampler_sample(sampler, ctx, -1);
        const double sample_ms = sample_timer.elapsed_ms();

        if (i == 0) {
            result.first_sample_ms = sample_ms;
            result.ttft_ms = prefix_to_logits_ms + sample_ms;
        }

        llama_sampler_accept(sampler, token);

        if (llama_vocab_is_eog(vocab, token)) {
            break;
        }

        result.generated_tokens.push_back(token);
        result.text += token_to_piece(vocab, token);

        if (i + 1 < n_predict) {
            std::vector<llama_token> one = {token};

            eval_tokens(
                ctx,
                one,
                start_pos + i,
                seq_id,
                true
            );
        }
    }

    result.total_decode_ms = total_decode_timer.elapsed_ms();

    if (result.generated_tokens.size() > 1) {
        result.tpot_ms =
            (result.total_decode_ms - result.first_sample_ms) /
            static_cast<double>(result.generated_tokens.size() - 1);
    } else {
        result.tpot_ms = 0.0;
    }

    llama_sampler_free(sampler);
    return result;
}

// ============================================================
// Cache Budget Plan
// ============================================================

CacheBudgetPlan make_cache_budget_plan(
    const Config& cfg,
    const std::vector<PrefixWorkloadItem>& prefixes,
    const std::vector<QueryWorkloadItem>& queries
) {
    if (prefixes.empty()) {
        throw std::runtime_error(
            "cannot build cache budget from empty prefixes"
        );
    }

    if (queries.empty()) {
        throw std::runtime_error(
            "cannot build cache budget from empty queries"
        );
    }

    CacheBudgetPlan plan;

    int max_query_tokens = 0;

    for (const auto& prefix : prefixes) {
        plan.max_request_prefix_tokens =
            std::max(
                plan.max_request_prefix_tokens,
                static_cast<int>(prefix.prefix_tokens.size())
            );
    }

    for (const auto& query : queries) {
        max_query_tokens =
            std::max(
                max_query_tokens,
                static_cast<int>(query.query_tokens.size())
            );
    }

    const int64_t headroom =
        static_cast<int64_t>(plan.max_request_prefix_tokens) + 
        static_cast<int64_t>(max_query_tokens) +
        static_cast<int64_t>(cfg.n_predict) + 
        static_cast<int64_t>(cfg.worker_safety_tokens);

    if (headroom >= cfg.n_ctx) {
        throw std::runtime_error(
            "worker headroom exceeds context capacity"
        );
    }

    plan.worker_headroom_tokens = static_cast<int>(headroom);

    plan.auto_max_cache_tokens =
        cfg.n_ctx - plan.worker_headroom_tokens;

    if (cfg.max_cache_tokens == 0) {
        plan.effective_max_cache_tokens = plan.auto_max_cache_tokens;
    } else {
        plan.effective_max_cache_tokens =
            std::min(
                cfg.max_cache_tokens,
                plan.auto_max_cache_tokens
            );
    }

    if (plan.effective_max_cache_tokens <= 0) {
        throw std::runtime_error(
            "effective cache token budget must be positive"
        );
    }

    return plan;
}

void print_cache_budget_plan(
    const Config& cfg,
    const CacheBudgetPlan& plan
) {
    std::cout << "============================================================\n";
    std::cout << " Prefix Cache Token Budget\n";
    std::cout << "============================================================\n";
    std::cout
        << "n_ctx                       = "
        << cfg.n_ctx << "\n";

    std::cout
        << "max_request_prefix_tokens   = "
        << plan.max_request_prefix_tokens << "\n";

    std::cout
        << "worker_safety_tokens        = "
        << cfg.worker_safety_tokens << "\n";

    std::cout
        << "worker_headroom_tokens      = "
        << plan.worker_headroom_tokens << "\n";

    std::cout
        << "requested_max_cache_tokens  = "
        << cfg.max_cache_tokens << "\n";

    std::cout
        << "auto_max_cache_tokens       = "
        << plan.auto_max_cache_tokens << "\n";

    std::cout
        << "effective_max_cache_tokens  = "
        << plan.effective_max_cache_tokens << "\n";

    std::cout << "============================================================\n";
}

// ============================================================
// Context Capacity Plan & Validation
// ============================================================

struct ContextCapacityPlan {
    int max_prefix_tokens = 0;
    int query_tokens = 0;
    int n_predict = 0;
    int safety_tokens = 0;

    // 单个 cache sequence 至少要能容纳最长 prefix。
    int required_cache_seq_tokens = 0;

    // admission reject 时，worker 可能独立计算完整 prefix + query + decode。
    int required_worker_seq_tokens = 0;

    // PrefixCacheManager 允许保留的逻辑 cache token 总量。
    int64_t required_cache_budget_tokens = 0;

    // Unified KV 下的保守总容量：cache budget + worker headroom。
    int64_t required_total_ctx_tokens = 0;

    uint32_t cached_n_seq_max = 0;

    // 启动前估算值；创建 context 后仍需查询真实容量。
    int64_t estimated_min_cached_ctx = 0;
};

void validate_workload_batch_capacity(
    const Config& cfg,
    const std::vector<PrefixWorkloadItem>& prefixes,
    const std::vector<QueryWorkloadItem>& queries
) {
    for (const auto& prefix : prefixes) {
        const int prefix_tokens =
            static_cast<int>(prefix.prefix_tokens.size());

        if (prefix_tokens > cfg.n_batch) {
            throw std::runtime_error(
                "prefix exceeds n_batch: prefix="
                + prefix.prefix_name
                + ", prefix_tokens="
                + std::to_string(prefix_tokens)
                + ", n_batch="
                + std::to_string(cfg.n_batch)
                + ". Increase --batch or implement chunked prefill."
            );
        }
    }

    for (const auto& query : queries) {
        const int query_tokens =
            static_cast<int>(query.query_tokens.size());

        if (query_tokens > cfg.n_batch) {
            throw std::runtime_error(
                "query exceeds n_batch: query="
                + query.query_name
                + ", query_tokens="
                + std::to_string(query_tokens)
                + ", n_batch="
                + std::to_string(cfg.n_batch)
                + ". Increase --batch or implement chunked prefill."
            );
        }
    }
}

ContextCapacityPlan make_context_capacity_plan(
    const Config& cfg,
    const std::vector<PrefixWorkloadItem>& prefixes,
    const std::vector<QueryWorkloadItem>& queries,
    const CacheBudgetPlan& budget_plan
) {
    if (prefixes.empty() || queries.empty()) {
        throw std::runtime_error(
            "cannot build context plan from empty workload"
        );
    }

    ContextCapacityPlan plan;

    for (const auto& prefix : prefixes) {
        plan.max_prefix_tokens =
            std::max(
                plan.max_prefix_tokens,
                static_cast<int>(prefix.prefix_tokens.size())
            );
    }

    for (const auto& query : queries) {
        plan.query_tokens =
            std::max(
                plan.query_tokens,
                static_cast<int>(query.query_tokens.size())
            );
    }

    plan.n_predict = cfg.n_predict;

    plan.safety_tokens = cfg.worker_safety_tokens;

    plan.required_cache_seq_tokens = plan.max_prefix_tokens;

    plan.required_worker_seq_tokens =
        plan.max_prefix_tokens
        + plan.query_tokens
        + plan.n_predict
        + plan.safety_tokens;

    plan.required_cache_budget_tokens =
        static_cast<int64_t>(budget_plan.effective_max_cache_tokens);

    plan.required_total_ctx_tokens =
        plan.required_cache_budget_tokens
        + static_cast<int64_t>(plan.required_worker_seq_tokens);

    plan.cached_n_seq_max =
        static_cast<uint32_t>(cfg.max_cache_entries + 1);

    plan.estimated_min_cached_ctx =
        plan.required_total_ctx_tokens;

    return plan;
}

// ============================================================
// Validate Context Capacity
// ============================================================

void validate_context_capacity(
    const llama_context* ctx,
    const ContextCapacityPlan& plan,
    const std::string& context_name,
    bool require_unified
) {
    const uint32_t actual_n_ctx = llama_n_ctx(ctx);
    const uint32_t actual_n_ctx_seq = llama_n_ctx_seq(ctx);
    const uint32_t actual_n_seq_max = llama_n_seq_max(ctx);

    std::cout
        << "============================================================\n"
        << " Context Capacity: " << context_name << "\n"
        << "============================================================\n"
        << "actual_n_ctx                 = "
        << actual_n_ctx << "\n"
        << "actual_n_ctx_seq             = "
        << actual_n_ctx_seq << "\n"
        << "actual_n_seq_max             = "
        << actual_n_seq_max << "\n"
        << "required_cache_seq           = "
        << plan.required_cache_seq_tokens << "\n"
        << "required_worker_seq          = "
        << plan.required_worker_seq_tokens << "\n"
        << "required_cache_budget        = "
        << plan.required_cache_budget_tokens << "\n"
        << "required_total_ctx           = "
        << plan.required_total_ctx_tokens << "\n"
        << "required_n_seq_max           = "
        << plan.cached_n_seq_max << "\n"
        << "require_unified              = "
        << (require_unified ? 1 : 0) << "\n"
        << "estimated_min_cached_ctx     = "
        << plan.estimated_min_cached_ctx << "\n"
        << "============================================================\n";

    if (actual_n_seq_max < plan.cached_n_seq_max) {
        throw std::runtime_error(
            context_name
            + " n_seq_max is too small: actual="
            + std::to_string(actual_n_seq_max)
            + ", required="
            + std::to_string(plan.cached_n_seq_max)
        );
    }

    if (require_unified && actual_n_ctx_seq != actual_n_ctx) {
        throw std::runtime_error(
            context_name
            + " is not using unified KV cache: actual_n_ctx="
            + std::to_string(actual_n_ctx)
            + ", actual_n_ctx_seq="
            + std::to_string(actual_n_ctx_seq)
            + ". Set ctx_params.kv_unified=true for the cached context."
        );
    }

    if (
        static_cast<int64_t>(actual_n_ctx)
        < plan.required_total_ctx_tokens
    ) {
        throw std::runtime_error(
            context_name
            + " total KV capacity is too small: actual_n_ctx="
            + std::to_string(actual_n_ctx)
            + ", required_total_ctx_tokens="
            + std::to_string(plan.required_total_ctx_tokens)
            + ". Increase --ctx or reduce --max-cache-tokens, "
              "prefix length, n_predict, or worker safety tokens."
        );
    }

    if (
        static_cast<int>(actual_n_ctx_seq)
        < plan.required_worker_seq_tokens
    ) {
        throw std::runtime_error(
            context_name
            + " per-sequence context is too small: actual_n_ctx_seq="
            + std::to_string(actual_n_ctx_seq)
            + ", required_worker_seq_tokens="
            + std::to_string(plan.required_worker_seq_tokens)
        );
    }
}

// ============================================================
// Prefix Cache Types
// ============================================================

struct PrefixCacheEntry {
    std::string  prefix_hash;
    std::vector<llama_token> prefix_tokens;

    llama_seq_id cache_seq_id = -1;

    int prefix_len = 0;
    llama_pos cache_pos_max = -1;

    int hit_count = 0;
    int partial_hit_count = 0;

    int64_t last_used_step = 0;

    double build_ms = 0.0;
    
    bool ready = false;
};

struct EvictedCacheRecord {
    std::string prefix_hash;

    llama_seq_id cache_seq_id = -1;

    int prefix_len = 0;
};

struct PrefixMatchResult {
    PrefixMatchType match_type =
        PrefixMatchType::Miss;

    std::string matched_prefix_hash;

    llama_seq_id matched_cache_seq_id = -1;

    int matched_tokens = 0;

    int requested_prefix_tokens = 0;

    double reuse_ratio = 0.0;
};

struct PrefixInsertReservation {
    bool admitted = false;

    llama_seq_id cache_seq_id = -1;

    std::vector<EvictedCacheRecord> evicted_entries;

    int64_t cached_tokens_before = 0;
    int64_t cached_tokens_after = 0;
};


// ============================================================
// Common Prefix length Compute
// ============================================================

int common_prefix_length(
    const std::vector<llama_token>& lhs,
    const std::vector<llama_token>& rhs
) {
    const size_t limit = std::min(lhs.size(), rhs.size());
    size_t matched = 0;
    
    while(
        matched < limit
        && lhs[matched] == rhs[matched]
    ) {
        ++ matched;
    }

    return static_cast<int>(matched);
}

// ============================================================
// PrefixCacheManager
// ============================================================

class PrefixCacheManager {
public:
    explicit PrefixCacheManager(
        int max_cache_entries,
        int64_t max_cache_tokens
    )
        : max_cache_entries_(max_cache_entries),
          max_cache_tokens_(max_cache_tokens) {
            if (max_cache_entries_ <= 0) {
                throw std::runtime_error("max_cache_entries must be positive");
            }

            if (max_cache_tokens_ <= 0) {
                throw std::runtime_error("max_cache_tokens must be positive");
            }

            for (int i = 0; i < max_cache_entries_; ++i) {
                free_cache_seq_ids_.push_back(static_cast<llama_seq_id>(i));
            }

            worker_seq_id_ = static_cast<llama_seq_id>(max_cache_entries_);
    }

    llama_seq_id worker_seq_id() const {
        return worker_seq_id_;
    }

    const PrefixCacheStats& stats() const {
        return stats_;
    }

    size_t size() const {
        return entries_.size();
    }

    int64_t cached_tokens() const {
        return cached_tokens_;
    }

    int64_t max_cache_tokens() const {
        return max_cache_tokens_;
    }

    int64_t peak_cached_tokens() const {
        return stats_.peak_cached_tokens;
    }

    bool contains(const std::string& prefix_hash) const {
        return entries_.find(prefix_hash) != entries_.end();
    }

    PrefixMatchResult find_longest_match(
        const std::vector<llama_token>& request_tokens
    ) const {
        PrefixMatchResult result;

        result.requested_prefix_tokens =
            static_cast<int>(request_tokens.size());

        if (request_tokens.empty()) {
            return result;
        }

        const PrefixCacheEntry* best_entry = nullptr;

        int best_matched_tokens = 0;

        for (const auto& item : entries_) {
            const PrefixCacheEntry& entry = item.second;

            if (!entry.ready) {
                continue;
            }

            const int matched_tokens =
                common_prefix_length(
                    entry.prefix_tokens,
                    request_tokens
                );

            bool choose_entry = false;

            if (matched_tokens > best_matched_tokens) {
                choose_entry = true;
            } else if (
                matched_tokens == best_matched_tokens
                && matched_tokens > 0
                && best_entry != nullptr
            ) {
                // LCP 长度相同时优先选择最近使用的 Entry。
                if (entry.last_used_step > best_entry->last_used_step) {
                    choose_entry = true;
                } else if (
                    entry.last_used_step
                        == best_entry->last_used_step
                    && entry.cache_seq_id
                        < best_entry->cache_seq_id
                ) {
                    choose_entry = true;
                }
            }

            if (choose_entry) {
                best_matched_tokens = matched_tokens;
                best_entry = &entry;
            }
        }

        if (best_entry == nullptr || best_matched_tokens == 0) {
            result.match_type = PrefixMatchType::Miss;

            return result;
        }

        result.matched_prefix_hash = best_entry->prefix_hash;

        result.matched_cache_seq_id = best_entry->cache_seq_id;

        result.matched_tokens = best_matched_tokens;

        result.reuse_ratio =
            static_cast<double>(best_matched_tokens)
            / static_cast<double>(request_tokens.size());

        if (best_matched_tokens == static_cast<int>(request_tokens.size())) {
            result.match_type =
                PrefixMatchType::FullHit;
        } else {
            result.match_type =
                PrefixMatchType::PartialHit;
        }

        return result;
    }

    void begin_request() {
        ++global_step_;
        ++stats_.requests;
    }

    void record_full_hit(
        const std::string& source_hash
    ) {
        auto it = entries_.find(source_hash);

        if (it == entries_.end()) {
            throw std::runtime_error(
                "record_full_hit source entry not found"
            );
        }

        PrefixCacheEntry& entry = it->second;

        if (!entry.ready) {
            throw std::runtime_error(
                "record_full_hit source entry is not ready"
            );
        }

        ++stats_.hits;
        ++stats_.full_hits;

        ++entry.hit_count;
        entry.last_used_step = global_step_;
    }

    void record_partial_hit(
        const std::string& source_hash
    ) {
        auto it = entries_.find(source_hash);

        if (it == entries_.end()) {
            throw std::runtime_error(
                "record_partial_hit source entry not found"
            );
        }

        PrefixCacheEntry& entry = it->second;

        if (!entry.ready) {
            throw std::runtime_error(
                "record_partial_hit source entry is not ready"
            );
        }

        ++stats_.misses;
        ++stats_.partial_hits;
        ++stats_.partial_promotions;

        ++entry.partial_hit_count;
        entry.last_used_step = global_step_;
    }

    void record_complete_miss() {
        ++stats_.misses;
        ++stats_.complete_misses;
    }

private:
    std::optional<std::vector<std::string>>
    plan_evictions_for_insert(
        int prefix_len,
        llama_seq_id protected_seq_id
    ) const {
        int projected_entries = static_cast<int>(entries_.size());

        int64_t projected_tokens = cached_tokens_;

        std::vector<EvictionCandidate> candidates;

        candidates.reserve(entries_.size());

        for (const auto& item : entries_) {
            const PrefixCacheEntry& entry = item.second;

            if (!entry.ready) {
                continue;
            }

            if (entry.cache_seq_id == protected_seq_id) {
                continue;
            }

            EvictionCandidate candidate;

            candidate.prefix_hash = entry.prefix_hash;

            candidate.cache_seq_id = entry.cache_seq_id;

            candidate.prefix_len = entry.prefix_len;

            candidate.last_used_step = entry.last_used_step;

            candidates.push_back(std::move(candidate));
        }

        std::sort(candidates.begin(), candidates.end(),
        [](
                const EvictionCandidate& lhs,
                const EvictionCandidate& rhs
            ) {
                if (
                    lhs.last_used_step
                    != rhs.last_used_step
                ) {
                    return (
                        lhs.last_used_step
                        < rhs.last_used_step
                    );
                }

                return (
                    lhs.cache_seq_id
                    < rhs.cache_seq_id
                );
            }
        );

        std::vector<std::string> victim_hashes;

        size_t candidate_index = 0;

        while (
            projected_entries >= max_cache_entries_
            ||
            projected_tokens + static_cast<int64_t>(prefix_len)
                > max_cache_tokens_
        ) {
            if (candidate_index >= candidates.size()) {

                return std::nullopt;
            }

            const EvictionCandidate& victim =
                candidates[candidate_index++];

            victim_hashes.push_back(victim.prefix_hash);

            --projected_entries;

            projected_tokens -=
                static_cast<int64_t>(victim.prefix_len);
        }

        return victim_hashes;
    }

    EvictedCacheRecord evict_entry_by_hash(const std::string& prefix_hash) {
        auto it = entries_.find(prefix_hash);

        if (it == entries_.end()) {
            throw std::runtime_error(
                "eviction victim not found: "
                + prefix_hash
            );
        }

        const PrefixCacheEntry& entry = it->second;

        if (!entry.ready) {
            throw std::runtime_error(
                "cannot evict an unready entry"
            );
        }

        EvictedCacheRecord victim;

        victim.prefix_hash = entry.prefix_hash;

        victim.cache_seq_id = entry.cache_seq_id;

        victim.prefix_len = entry.prefix_len;

        cached_tokens_ -= static_cast<int64_t>(entry.prefix_len);

        if (cached_tokens_ < 0) {
            throw std::runtime_error(
                "cached_tokens became negative"
            );
        }

        release_cache_seq_id(entry.cache_seq_id);

        entries_.erase(it);

        ++stats_.evictions;

        stats_.evicted_tokens += static_cast<int64_t>(victim.prefix_len);

        return victim;
    }


public:
    PrefixInsertReservation reserve_entry(
        const std::string& prefix_hash,
        const std::vector<llama_token>& prefix_tokens,
        llama_seq_id protected_seq_id = -1
    ) {
        if (prefix_tokens.empty()) {
            throw std::runtime_error(
                "cannot reserve an empty prefix"
            );
        }

        const int prefix_len =
            static_cast<int>(prefix_tokens.size());

        PrefixInsertReservation result;

        result.cached_tokens_before = cached_tokens_;

        auto existing_it =
            entries_.find(prefix_hash);

        if (existing_it != entries_.end()) {
            if (
                existing_it->second.prefix_tokens
                != prefix_tokens
            ) {
                throw std::runtime_error(
                    "prefix hash collision detected: "
                    + prefix_hash
                );
            }

            throw std::runtime_error(
                "reserve_entry called for an existing prefix"
            );
        }

        if (static_cast<int64_t>(prefix_len) > max_cache_tokens_) {
            ++stats_.admission_rejects;

            result.admitted = false;
            result.cached_tokens_after = cached_tokens_;

            return result;
        }

        const auto planned_victims =
            plan_evictions_for_insert(
                prefix_len,
                protected_seq_id
            );

        if (!planned_victims.has_value()) {
            ++stats_.admission_rejects;

            result.admitted = false;
            result.cached_tokens_after = cached_tokens_;

            return result;
        }

        for (
            const std::string& victim_hash : planned_victims.value()
        ) {
            result.evicted_entries.push_back(
                evict_entry_by_hash(victim_hash)
            );
        }

        const llama_seq_id seq_id = allocate_cache_seq_id();

        PrefixCacheEntry entry;

        entry.prefix_hash = prefix_hash;

        entry.prefix_tokens = prefix_tokens;

        entry.cache_seq_id = seq_id;

        entry.prefix_len = prefix_len;

        entry.cache_pos_max = static_cast<llama_pos>(prefix_len - 1);

        entry.hit_count = 0;
        entry.partial_hit_count = 0;

        entry.last_used_step = global_step_;

        entry.build_ms = 0.0;
        entry.ready = false;

        entries_[prefix_hash] = std::move(entry);

        cached_tokens_ +=
            static_cast<int64_t>(prefix_len);

        stats_.peak_cached_tokens =
            std::max(
                stats_.peak_cached_tokens,
                cached_tokens_
            );

        result.admitted = true;
        result.cache_seq_id = seq_id;

        result.cached_tokens_after = cached_tokens_;

        return result;
    }

    void update_after_build(
        const std::string& prefix_hash,
        const std::vector<llama_token>& prefix_tokens,
        double build_ms,
        llama_pos cache_pos_max
    ) {
        auto it = entries_.find(prefix_hash);

        if (it == entries_.end()) {
            throw std::runtime_error(
                "update_after_build found no entry"
            );
        }

        PrefixCacheEntry& entry = it->second;

        if (entry.ready) {
            throw std::runtime_error(
                "cache entry is already ready"
            );
        }

        if (entry.prefix_tokens != prefix_tokens) {
            throw std::runtime_error(
                "cache entry token mismatch "
                "during update_after_build"
            );
        }

        const llama_pos expected_pos_max =
            static_cast<llama_pos>(prefix_tokens.size() - 1);

        if (cache_pos_max != expected_pos_max) {
            throw std::runtime_error(
                "unexpected cache position "
                "during update_after_build"
            );
        }

        entry.build_ms = build_ms;
        entry.cache_pos_max = cache_pos_max;

        entry.ready = true;

        ++stats_.inserts;
    }

    // prefix KV 构建失败时，回滚 metadata、token budget 和 seq_id。
    void rollback_insert(const std::string& prefix_hash) {
        auto it = entries_.find(prefix_hash);

        if (it == entries_.end()) {
            return;
        }

        PrefixCacheEntry& entry = it->second;

        if (entry.ready) {
            throw std::runtime_error(
                "cannot rollback a ready cache entry"
            );
        }

        cached_tokens_ -=
            static_cast<int64_t>(entry.prefix_len);

        if (cached_tokens_ < 0) {
            throw std::runtime_error(
                "cached_tokens became negative during rollback"
            );
        }

        release_cache_seq_id(entry.cache_seq_id);

        entries_.erase(it);
    }

    void dump_entries() const {
        std::vector<PrefixCacheEntry> entries;
        entries.reserve(entries_.size());

        for (const auto& kv : entries_) {
            entries.push_back(kv.second);
        }

        std::sort(
            entries.begin(),
            entries.end(),
            [](const PrefixCacheEntry& a,
               const PrefixCacheEntry& b) {
                return a.cache_seq_id < b.cache_seq_id;
            }
        );

        std::cout << "[cache entries]\n";
        std::cout
            << "  cached_tokens="
            << cached_tokens_
            << "/"
            << max_cache_tokens_
            << "\n";

        if (entries.empty()) {
            std::cout << "  <empty>\n";
            return;
        }

        for (const auto& entry : entries) {
            std::cout
                << "  hash=" << entry.prefix_hash
                << " seq=" << entry.cache_seq_id
                << " prefix_len=" << entry.prefix_len
                << " pos_max=" << entry.cache_pos_max
                << " ready=" << (entry.ready ? 1 : 0)
                << " hit_count=" << entry.hit_count
                << " last_used_step="
                << entry.last_used_step
                << " build_ms=" << entry.build_ms
                << "\n";
        }
    }

private:

    llama_seq_id allocate_cache_seq_id() {
        if (free_cache_seq_ids_.empty()) {
            throw std::runtime_error("no free cache seq id available");
        }

        std::sort(free_cache_seq_ids_.begin(), free_cache_seq_ids_.end());

        const llama_seq_id seq_id = free_cache_seq_ids_.front();
        free_cache_seq_ids_.erase(free_cache_seq_ids_.begin());

        return seq_id;
    }

    void release_cache_seq_id(llama_seq_id seq_id) {
        free_cache_seq_ids_.push_back(seq_id);
    }

private:
    int max_cache_entries_ = 0;
    int64_t max_cache_tokens_ = 0;

    int64_t cached_tokens_ = 0;

    llama_seq_id worker_seq_id_ = -1;

    int64_t global_step_ = 0;

    std::unordered_map<std::string, PrefixCacheEntry> entries_;
    std::vector<llama_seq_id> free_cache_seq_ids_;

    PrefixCacheStats stats_;

    struct EvictionCandidate {
        std::string prefix_hash;

        llama_seq_id cache_seq_id = -1;

        int prefix_len = 0;
        int64_t last_used_step = 0;
    };
};

// ============================================================
// Baseline Request
// ============================================================

RunResult run_split_seq_baseline(
    llama_model* model,
    const llama_vocab* vocab,
    const Config& cfg,
    const std::vector<llama_token>& prefix_tokens,
    const std::vector<llama_token>& query_tokens
) {
    constexpr llama_seq_id kBaselineSeqid = 0;
    llama_context* ctx = create_context(
        model,
        cfg,
        1,
        false
    );

    const uint32_t actual_n_ctx_seq = llama_n_ctx_seq(ctx);

    const int required_tokens =
        static_cast<int>(
            prefix_tokens.size()
            + query_tokens.size()
            + cfg.n_predict
        );

    if (static_cast<int>(actual_n_ctx_seq) < required_tokens) {
        llama_free(ctx);

        throw std::runtime_error(
            "baseline context is too small: "
            "actual_n_ctx_seq=" +
            std::to_string(actual_n_ctx_seq) +
            ", required=" +
            std::to_string(required_tokens)
        );
    }

    RunResult result;
    EvalStats prefix_eval = eval_tokens(
        ctx,
        prefix_tokens,
        0,
        kBaselineSeqid,
        false        
    );

    EvalStats query_eval = eval_tokens(
        ctx,
        query_tokens,
        static_cast<int>(prefix_tokens.size()),
        kBaselineSeqid,
        true
    );

    result.prompt_eval.eval_ms = prefix_eval.eval_ms + query_eval.eval_ms;
    result.prompt_eval.n_tokens = static_cast<int>(prefix_tokens.size() + query_tokens.size());

    result.decode = decode_greedy(
        ctx,
        vocab,
        static_cast<int>(prefix_tokens.size() + query_tokens.size()),
        cfg.n_predict,
        result.prompt_eval.eval_ms,
        kBaselineSeqid
    );

    result.output_text = result.decode.text;
    
    llama_free(ctx);
    return result;
}

// ============================================================
// Copy Prefix Range And Validate 
// ============================================================

void validate_source_prefix_range(
    llama_memory_t mem,
    llama_seq_id source_seq_id,
    int matched_tokens
) {
    if (matched_tokens <= 0) {
        throw std::runtime_error(
            "matched_tokens must be positive"
        );
    }

    const llama_pos pos_min =
        llama_memory_seq_pos_min(
            mem,
            source_seq_id
        );

    const llama_pos pos_max =
        llama_memory_seq_pos_max(
            mem,
            source_seq_id
        );

    const llama_pos required_max =
        static_cast<llama_pos>(matched_tokens - 1);

    if (pos_min != 0 || pos_max < required_max) {
        throw std::runtime_error(
            "source cache does not contain "
            "the required prefix range: "
            "seq=" + std::to_string(
                source_seq_id
            )
            + ", pos_min="
            + std::to_string(pos_min)
            + ", pos_max="
            + std::to_string(pos_max)
            + ", required_max="
            + std::to_string(required_max)
        );
    }
}

void validate_exact_seq_prefix(
    llama_memory_t mem,
    llama_seq_id seq_id,
    int expected_tokens,
    const std::string& label
) {
    if (expected_tokens <= 0) {
        throw std::runtime_error(
            label
            + ": expected_tokens must be positive"
        );
    }

    const llama_pos pos_min =
        llama_memory_seq_pos_min(
            mem,
            seq_id
        );

    const llama_pos pos_max =
        llama_memory_seq_pos_max(
            mem,
            seq_id
        );

    const llama_pos expected_pos_max =
        static_cast<llama_pos>(expected_tokens - 1);

    if (pos_min != 0 || pos_max != expected_pos_max) {
        throw std::runtime_error(
            label
            + ": unexpected sequence range: "
            "seq=" + std::to_string(seq_id)
            + ", pos_min="
            + std::to_string(pos_min)
            + ", pos_max="
            + std::to_string(pos_max)
            + ", expected_pos_max="
            + std::to_string(
                expected_pos_max
            )
        );
    }
}

double copy_prefix_range(
    llama_memory_t mem,
    llama_seq_id source_seq_id,
    llama_seq_id target_seq_id,
    int prefix_tokens,
    const std::string& label
) {
    validate_source_prefix_range(
        mem,
        source_seq_id,
        prefix_tokens
    );

    Timer timer;

    llama_memory_seq_cp(
        mem,
        source_seq_id,
        target_seq_id,
        0,
        static_cast<llama_pos>(prefix_tokens)
    );

    const double copy_ms = timer.elapsed_ms();

    validate_exact_seq_prefix(
        mem,
        target_seq_id,
        prefix_tokens,
        label
    );

    return copy_ms;
}


// ============================================================
// Cached Request
// ============================================================

CachedRequestResult run_cached_request(
    llama_context* ctx,
    const llama_vocab* vocab,
    const Config& cfg,
    PrefixCacheManager& manager,
    const PrefixWorkloadItem& prefix,
    const QueryWorkloadItem& query
) {
    llama_memory_t mem = llama_get_memory(ctx);

    CachedRequestResult result;

    result.prefix_name = prefix.prefix_name;
    result.prefix_hash = prefix.prefix_hash;
    result.worker_seq_id = manager.worker_seq_id();

    // Full hit 不经过 reserve_entry，因此必须在统一入口记录容量快照。
    result.cached_tokens_before = manager.cached_tokens();
    result.cached_tokens_after = manager.cached_tokens();

    // 每次请求开始前先清理 worker。
    clear_seq(ctx, result.worker_seq_id);

    manager.begin_request();

    const PrefixMatchResult lookup =
        manager.find_longest_match(
            prefix.prefix_tokens
        );

    // 调试输出：LCP 查找结果
    std::cout
        << "[lcp lookup]"
        << " request=" << prefix.prefix_name
        << " type="
        << prefix_match_type_to_string(
            lookup.match_type
        )
        << " matched_tokens="
        << lookup.matched_tokens
        << " request_tokens="
        << lookup.requested_prefix_tokens
        << " reuse_ratio="
        << lookup.reuse_ratio
        << " source_seq="
        << lookup.matched_cache_seq_id
        << "\n";

    result.lookup_match_type = lookup.match_type;
    result.matched_prefix_tokens = lookup.matched_tokens;
    result.unmatched_prefix_tokens =
        static_cast<int>(prefix.prefix_tokens.size()) - lookup.matched_tokens;
    result.prefix_reuse_ratio = lookup.reuse_ratio;
    result.source_cache_seq_id = lookup.matched_cache_seq_id;

    // ================================================
    // Full Hit / Partial Hit / Complete Miss 分支
    // ================================================
    llama_seq_id serving_cache_seq_id = -1;

    if (lookup.match_type == PrefixMatchType::FullHit) {
        result.applied_match_type = PrefixMatchType::FullHit;
        result.full_hit = true;
        result.hit = true;
        result.partial_hit = false;
        result.complete_miss = false;
        result.any_reuse = true;

        manager.record_full_hit(lookup.matched_prefix_hash);

        serving_cache_seq_id = lookup.matched_cache_seq_id;
        result.cache_seq_id = serving_cache_seq_id;
    } else {
        const bool has_partial_source =
            lookup.match_type == PrefixMatchType::PartialHit;

        const llama_seq_id protected_seq_id =
            has_partial_source ? lookup.matched_cache_seq_id : -1;

        PrefixInsertReservation reservation =
            manager.reserve_entry(
                prefix.prefix_hash,
                prefix.prefix_tokens,
                protected_seq_id
            );

        result.admitted = reservation.admitted;
        result.admission_rejected = !reservation.admitted;
        result.cached_tokens_before = reservation.cached_tokens_before;
        result.cached_tokens_after = reservation.cached_tokens_after;

        result.evicted_count =
            static_cast<int>(reservation.evicted_entries.size());
        result.evicted = result.evicted_count > 0;

        std::ostringstream evicted_hashes;

        for (size_t i = 0; i < reservation.evicted_entries.size(); ++i) {
            const EvictedCacheRecord& victim = reservation.evicted_entries[i];

            clear_seq(ctx, victim.cache_seq_id);

            result.evicted_tokens += static_cast<int64_t>(victim.prefix_len);

            if (i > 0) {
                evicted_hashes << ";";
            }

            evicted_hashes << victim.prefix_hash;

            if (i == 0) {
                result.evicted_seq_id = victim.cache_seq_id;
            }
        }

        result.evicted_hash = evicted_hashes.str();

        // ------------------------------------------------
        // 预留失败：走完整 fallback
        // ------------------------------------------------
        if (!reservation.admitted) {
            manager.record_complete_miss();

            result.applied_match_type = PrefixMatchType::Miss;
            result.complete_miss = true;
            result.fallback_to_uncached = true;

            EvalStats prefix_eval =
                eval_tokens(
                    ctx,
                    prefix.prefix_tokens,
                    0,
                    result.worker_seq_id,
                    false
                );

            result.fallback_prefix_eval_ms = prefix_eval.eval_ms;

            EvalStats query_eval =
                eval_tokens(
                    ctx,
                    query.query_tokens,
                    static_cast<int>(prefix.prefix_tokens.size()),
                    result.worker_seq_id,
                    true
                );

            result.query_eval_ms = query_eval.eval_ms;

            result.effective_prefill_ms =
                prefix_eval.eval_ms + query_eval.eval_ms;

            result.request_prefill_ms = result.effective_prefill_ms;

            result.decode =
                decode_greedy(
                    ctx,
                    vocab,
                    static_cast<int>(
                        prefix.prefix_tokens.size() + query.query_tokens.size()
                    ),
                    cfg.n_predict,
                    result.request_prefill_ms,
                    result.worker_seq_id
                );

            result.output_text = result.decode.text;

            Timer remove_timer;

            result.worker_remove_ok =
                llama_memory_seq_rm(
                    mem,
                    result.worker_seq_id,
                    -1,
                    -1
                );

            result.worker_remove_ms = remove_timer.elapsed_ms();

            if (!result.worker_remove_ok) {
                throw std::runtime_error(
                    "failed to clear fallback worker"
                );
            }

            result.cached_tokens_after = manager.cached_tokens();
            result.peak_cached_tokens = manager.peak_cached_tokens();

            return result;
        }

        // ------------------------------------------------
        // 获得 Target Cache Seq
        // ------------------------------------------------
        result.target_cache_seq_id = reservation.cache_seq_id;
        serving_cache_seq_id = reservation.cache_seq_id;
        result.cache_seq_id = serving_cache_seq_id;

        clear_seq(ctx, serving_cache_seq_id);

        // ------------------------------------------------
        // 构建 prefix：Partial Hit 或 Complete Miss
        // ------------------------------------------------
        try {
            if (has_partial_source) {
                result.applied_match_type = PrefixMatchType::PartialHit;
                result.partial_hit = true;
                result.any_reuse = true;
                result.partial_reuse_applied = true;

                result.partial_source_copy_ms =
                    copy_prefix_range(
                        mem,
                        lookup.matched_cache_seq_id,
                        serving_cache_seq_id,
                        lookup.matched_tokens,
                        "partial source to target copy"
                    );

                const std::vector<llama_token> unmatched_tokens =
                    slice_token_suffix(
                        prefix.prefix_tokens,
                        lookup.matched_tokens
                    );

                if (unmatched_tokens.empty()) {
                    throw std::runtime_error(
                        "partial hit produced empty suffix"
                    );
                }

                EvalStats suffix_eval =
                    eval_tokens(
                        ctx,
                        unmatched_tokens,
                        lookup.matched_tokens,
                        serving_cache_seq_id,
                        false
                    );

                result.unmatched_prefix_eval_ms = suffix_eval.eval_ms;

                result.prefix_build_ms =
                    result.partial_source_copy_ms + result.unmatched_prefix_eval_ms;

                validate_exact_seq_prefix(
                    mem,
                    serving_cache_seq_id,
                    static_cast<int>(prefix.prefix_tokens.size()),
                    "partial prefix build"
                );

                const llama_pos target_pos_max =
                    llama_memory_seq_pos_max(mem, serving_cache_seq_id);

                manager.update_after_build(
                    prefix.prefix_hash,
                    prefix.prefix_tokens,
                    result.prefix_build_ms,
                    target_pos_max
                );

                manager.record_partial_hit(lookup.matched_prefix_hash);

                result.partial_promoted = true;
            } else {
                result.applied_match_type = PrefixMatchType::Miss;
                result.complete_miss = true;

                EvalStats prefix_eval =
                    eval_tokens(
                        ctx,
                        prefix.prefix_tokens,
                        0,
                        serving_cache_seq_id,
                        false
                    );

                result.prefix_build_ms = prefix_eval.eval_ms;

                validate_exact_seq_prefix(
                    mem,
                    serving_cache_seq_id,
                    static_cast<int>(prefix.prefix_tokens.size()),
                    "complete prefix build"
                );

                const llama_pos target_pos_max =
                    llama_memory_seq_pos_max(mem, serving_cache_seq_id);

                manager.update_after_build(
                    prefix.prefix_hash,
                    prefix.prefix_tokens,
                    result.prefix_build_ms,
                    target_pos_max
                );

                manager.record_complete_miss();
            }
        } catch (...) {
            clear_seq(ctx, serving_cache_seq_id);
            manager.rollback_insert(prefix.prefix_hash);
            throw;
        }
    }

    // ================================================
    // Copy Prefix To Worker
    // ================================================
    const int request_prefix_tokens =
        static_cast<int>(prefix.prefix_tokens.size());

    result.seq_copy_ms =
        copy_prefix_range(
            mem,
            serving_cache_seq_id,
            result.worker_seq_id,
            request_prefix_tokens,
            "serving cache to worker copy"
        );

    result.worker_pos_max_after_copy =
        llama_memory_seq_pos_max(mem, result.worker_seq_id);

    // ================================================
    // Query eval
    // ================================================
    EvalStats query_eval =
        eval_tokens(
            ctx,
            query.query_tokens,
            request_prefix_tokens,
            result.worker_seq_id,
            true
        );

    result.query_eval_ms = query_eval.eval_ms;

    // ================================================
    // effective_prefill_ms 根据路径不同
    // ================================================
    if (result.applied_match_type == PrefixMatchType::FullHit) {
        result.effective_prefill_ms =
            result.seq_copy_ms + result.query_eval_ms;
    } else if (result.applied_match_type == PrefixMatchType::PartialHit) {
        result.effective_prefill_ms =
            result.prefix_build_ms + result.seq_copy_ms + result.query_eval_ms;
    } else {
        // Miss 的 effective prefill 不包括 cold build
        result.effective_prefill_ms =
            result.seq_copy_ms + result.query_eval_ms;
    }

    result.request_prefill_ms =
        result.prefix_build_ms + result.seq_copy_ms + result.query_eval_ms;

    // ================================================
    // Decode
    // ================================================
    result.decode =
        decode_greedy(
            ctx,
            vocab,
            request_prefix_tokens + static_cast<int>(query.query_tokens.size()),
            cfg.n_predict,
            result.request_prefill_ms,
            result.worker_seq_id
        );

    result.output_text = result.decode.text;

    // ================================================
    // 清理 worker
    // ================================================
    const llama_pos serving_pos_max_before =
        llama_memory_seq_pos_max(mem, serving_cache_seq_id);

    Timer remove_timer;

    result.worker_remove_ok =
        llama_memory_seq_rm(
            mem,
            result.worker_seq_id,
            -1,
            -1
        );

    result.worker_remove_ms = remove_timer.elapsed_ms();

    if (!result.worker_remove_ok) {
        throw std::runtime_error(
            "failed to clear worker after request"
        );
    }

    const llama_pos serving_pos_max_after =
        llama_memory_seq_pos_max(mem, serving_cache_seq_id);

    if (serving_pos_max_after != serving_pos_max_before) {
        throw std::runtime_error(
            "serving cache sequence changed after worker cleanup"
        );
    }

    result.cache_pos_max_after_worker_remove = serving_pos_max_after;

    result.cached_tokens_after = manager.cached_tokens();
    result.peak_cached_tokens = manager.peak_cached_tokens();

    return result;
}


// ============================================================
// Correctness / Printing
// ============================================================

bool tokens_equal(
    const std::vector<llama_token>& a,
    const std::vector<llama_token>& b
) {
    if (a.size() != b.size()) {
        return false;
    }

    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            return false;
        }
    }

    return true;
}

void print_token_mismatch(
    const llama_vocab* vocab,
    const std::vector<llama_token>& baseline,
    const std::vector<llama_token>& cached
) {
    const size_t n = std::min(baseline.size(), cached.size());

    for (size_t i = 0; i < n; ++i) {
        if (baseline[i] != cached[i]) {
            std::cout << "[mismatch]\n";
            std::cout << "index          = " << i << "\n";
            std::cout << "baseline_id    = " << baseline[i] << "\n";
            std::cout << "cached_id      = " << cached[i] << "\n";
            std::cout << "baseline_piece = [" << token_to_piece(vocab, baseline[i]) << "]\n";
            std::cout << "cached_piece   = [" << token_to_piece(vocab, cached[i]) << "]\n";
            return;
        }
    }

    if (baseline.size() != cached.size()) {
        std::cout << "[length mismatch]\n";
        std::cout << "baseline_size = " << baseline.size() << "\n";
        std::cout << "cached_size   = " << cached.size() << "\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const Config cfg = parse_args(argc, argv);

        llama_backend_init();

        llama_model_params model_params = llama_model_default_params();
        model_params.n_gpu_layers = cfg.n_gpu_layers;

        Timer load_timer;
        llama_model* model = llama_model_load_from_file(
            cfg.model_path.c_str(),
            model_params
        );
        const double model_load_ms = load_timer.elapsed_ms();

        if (!model) {
            throw std::runtime_error("failed to load model: " + cfg.model_path);
        }

        const llama_vocab* vocab = llama_model_get_vocab(model);

        std::vector<PrefixWorkloadItem> prefixes;
        std::vector<QueryWorkloadItem> queries;
        std::vector<RequestWorkloadItem> requests;

        if (cfg.workload_mode == "semantic") {
            SemanticWorkload semantic = load_semantic_workload(cfg, vocab);

            prefixes = std::move(semantic.prefixes);
            queries = std::move(semantic.queries);
            requests = std::move(semantic.requests);
            
        } else {
            const std::string prefix_text = read_text_file(cfg.prefix_file);

            const std::string query_text = read_text_file(cfg.query_file);

            const std::vector<llama_token> prefix_all =
                    tokenize(
                        vocab,
                        prefix_text,
                        true
                    );

            QueryWorkloadItem query;
            query.query_name = "query_1";
            query.source_file = cfg.query_file;

            query.query_tokens =
                tokenize(
                    vocab,
                    query_text,
                    false
                );

            queries.push_back(std::move(query));

            prefixes = build_prefix_workload(cfg, prefix_all);

            const std::vector<int> prefix_sequence =
                    build_request_sequence(
                        cfg,
                        static_cast<int>(prefixes.size())
                    );

            requests = wrap_prefix_sequence_as_requests(prefix_sequence);
        }

        print_workload_summary(
            cfg,
            model_load_ms,
            prefixes,
            queries,
            requests
        );

        validate_workload_batch_capacity(
            cfg,
            prefixes,
            queries
        );

        const CacheBudgetPlan budget_plan =
            make_cache_budget_plan(
                cfg,
                prefixes,
                queries
            );

        print_cache_budget_plan(cfg, budget_plan);

        const ContextCapacityPlan context_plan =
            make_context_capacity_plan(
                cfg,
                prefixes,
                queries,
                budget_plan
            );
        
        const uint32_t cached_n_seq_max = 
            static_cast<uint32_t>(cfg.max_cache_entries + 1);

        llama_context* cached_ctx =
            create_context(
                model,
                cfg,
                cached_n_seq_max,
                true
            );

        validate_context_capacity(
            cached_ctx,
            context_plan,
            "cached_context",
            true
        );

        PrefixCacheManager manager(
            cfg.max_cache_entries,
            budget_plan.effective_max_cache_tokens
        );


        bool all_match = true;

        for (size_t i = 0; i < requests.size(); ++i) {
            const RequestWorkloadItem& request = requests[i];

            const PrefixWorkloadItem& prefix =
                prefixes.at(static_cast<size_t>(request.prefix_index));

            const QueryWorkloadItem& query =
                queries.at(static_cast<size_t>(request.query_index));

            RunResult baseline =
                run_split_seq_baseline(
                    model,
                    vocab,
                    cfg,
                    prefix.prefix_tokens,
                    query.query_tokens
                );

            CachedRequestResult cached =
                run_cached_request(
                    cached_ctx,
                    vocab,
                    cfg,
                    manager,
                    prefix,
                    query
                );

            const bool match = tokens_equal(
                    baseline.decode.generated_tokens,
                    cached.decode.generated_tokens
                );

            all_match = all_match && match;

            print_request_result(
                static_cast<int>(i + 1),
                prefix,
                query,
                baseline,
                cached,
                match
            );

            append_csv_request(
                cfg,
                budget_plan,
                static_cast<int>(i + 1),
                prefix,
                query,
                baseline,
                cached,
                match
            );

            if (!match) {
                print_token_mismatch(
                    vocab,
                    baseline.decode.generated_tokens,
                    cached.decode.generated_tokens
                );
            }

            manager.dump_entries();
        }

        print_final_summary_begin(
            manager.stats(),
            manager.max_cache_tokens(),
            manager.cached_tokens()
        );
        manager.dump_entries();
        print_final_summary_end();

        std::cout << "[final correctness] all_match="
                  << (all_match ? "true" : "false") << "\n";

        llama_free(cached_ctx);
        llama_model_free(model);
        llama_backend_free();

        return all_match ? 0 : 2;

    } catch (const std::exception& e) {
        std::cerr << "[error] " << e.what() << "\n";
        return 1;
    }
}
