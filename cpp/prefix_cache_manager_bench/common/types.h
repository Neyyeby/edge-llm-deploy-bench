#pragma once

#include "llama.h"

#include <cstdint>
#include <string>
#include <vector>

struct EvalStats {
    double eval_ms = 0.0;
    int n_tokens = 0;
};

struct DecodeResult {
    std::vector<llama_token> generated_tokens;
    std::string text;
    double first_sample_ms = 0.0;
    double ttft_ms = 0.0;
    double total_decode_ms = 0.0;
    double tpot_ms = 0.0;
};

struct RunResult {
    EvalStats prompt_eval;
    double prefix_prefill_ms = 0.0;
    double query_eval_ms = 0.0;
    DecodeResult decode;
    std::string output_text;
    std::vector<float> first_token_logits;
};

enum class PrefixType {
    Smoke,
    Synthetic,
    SystemPrompt,
    ToolSchema,
    FewShotExamples,
    RagDocument,
    ConversationHistory,
    CodeContext,
};

struct PrefixWorkloadItem {
    std::string prefix_name;
    PrefixType prefix_type = PrefixType::Synthetic;
    std::string source_file;
    int prefix_len = 0;
    std::vector<llama_token> prefix_tokens;
    std::string prefix_hash;
};

struct QueryWorkloadItem {
    std::string query_name;
    std::vector<llama_token> query_tokens;
    std::string source_file;
};

struct RequestWorkloadItem {
    int prefix_index = -1;
    int query_index = -1;
};

struct SemanticWorkload {
    std::vector<PrefixWorkloadItem> prefixes;
    std::vector<QueryWorkloadItem> queries;
    std::vector<RequestWorkloadItem> requests;
};

struct CacheBudgetPlan {
    int max_request_prefix_tokens = 0;
    int worker_headroom_tokens = 0;
    int auto_max_cache_tokens = 0;
    int effective_max_cache_tokens = 0;
};

struct ContextCapacityPlan {
    int max_prefix_tokens = 0;
    int query_tokens = 0;
    int n_predict = 0;
    int safety_tokens = 0;
    int required_cache_seq_tokens = 0;
    int required_worker_seq_tokens = 0;
    int64_t required_cache_budget_tokens = 0;
    int64_t required_total_ctx_tokens = 0;
    uint32_t cached_n_seq_max = 0;
    int64_t estimated_min_cached_ctx = 0;
};

struct PrefixCacheStats {
    int requests = 0;
    int hits = 0;
    int misses = 0;
    int full_hits = 0;
    int partial_hits = 0;
    int complete_misses = 0;
    int partial_promotions = 0;
    int inserts = 0;
    int evictions = 0;
    int admission_rejects = 0;
    int64_t evicted_tokens = 0;
    int64_t peak_cached_tokens = 0;
    int64_t total_matched_blocks = 0;
    int64_t total_block_aligned_matched_tokens = 0;
};

enum class PrefixMatchType {
    Miss,
    PartialHit,
    FullHit,
};

struct CachedRequestResult {
    bool hit = false;
    bool admitted = true;
    bool admission_rejected = false;
    bool fallback_to_uncached = false;
    bool evicted = false;
    int evicted_count = 0;
    int64_t evicted_tokens = 0;
    std::string prefix_name;
    std::string prefix_hash;
    std::string evicted_hash;
    llama_seq_id evicted_seq_id = -1;
    llama_seq_id cache_seq_id = -1;
    llama_seq_id worker_seq_id = -1;
    double prefix_build_ms = 0.0;
    double lookup_ms = 0.0;
    double fallback_prefix_eval_ms = 0.0;
    double seq_copy_ms = 0.0;
    double query_eval_ms = 0.0;
    double effective_prefill_ms = 0.0;
    double request_prefill_ms = 0.0;
    double worker_remove_ms = 0.0;
    llama_pos cache_pos_max = -1;
    llama_pos worker_pos_max_after_copy = -1;
    llama_pos cache_pos_max_after_worker_remove = -1;
    bool worker_remove_ok = false;
    int64_t cached_tokens_before = 0;
    int64_t cached_tokens_after = 0;
    int cache_entries_before = 0;
    int cache_entries_after = 0;
    int64_t peak_cached_tokens = 0;
    DecodeResult decode;
    std::string output_text;
    std::vector<float> first_token_logits;
    PrefixMatchType lookup_match_type = PrefixMatchType::Miss;
    PrefixMatchType applied_match_type = PrefixMatchType::Miss;
    bool full_hit = false;
    bool partial_hit = false;
    bool complete_miss = false;
    bool any_reuse = false;
    bool partial_reuse_applied = false;
    bool partial_promoted = false;
    llama_seq_id source_cache_seq_id = -1;
    llama_seq_id target_cache_seq_id = -1;
    int matched_prefix_tokens = 0;
    int unmatched_prefix_tokens = 0;
    double prefix_reuse_ratio = 0.0;
    double partial_source_copy_ms = 0.0;
    double unmatched_prefix_eval_ms = 0.0;
    int request_full_blocks = 0;
    int request_remainder_tokens = 0;
    int matched_blocks = 0;
    int block_aligned_matched_tokens = 0;
    double canonical_reference_ttft_ms = 0.0;
    bool strict_same_plan_match = false;
    bool strict_first_token_match = false;
    double strict_max_abs_logit_diff = 0.0;
    double strict_mean_abs_logit_diff = 0.0;
    int strict_max_diff_token_id = -1;
    bool monolithic_compatibility_match = false;
    double monolithic_max_abs_logit_diff = 0.0;
    double monolithic_mean_abs_logit_diff = 0.0;
    int monolithic_max_diff_token_id = -1;
    bool structural_match = true;
    std::string structural_error_code;
    std::string structural_error_message;
    llama_token clean_first_token = -1;
    llama_token resident_first_token = -1;
    llama_token cached_first_token = -1;
    bool clean_vs_resident_first_token_match = false;
    bool resident_vs_cached_first_token_match = false;
    bool clean_vs_cached_first_token_match = false;
    bool clean_vs_resident_sequence_match = false;
    bool resident_vs_cached_sequence_match = false;
    bool clean_vs_cached_sequence_match = false;
    int clean_vs_resident_common_prefix_tokens = 0;
    int resident_vs_cached_common_prefix_tokens = 0;
    int clean_vs_cached_common_prefix_tokens = 0;
    double clean_vs_resident_common_prefix_ratio = 0.0;
    double resident_vs_cached_common_prefix_ratio = 0.0;
    double clean_vs_cached_common_prefix_ratio = 0.0;
    double clean_vs_resident_max_abs_logit_diff = 0.0;
    double resident_vs_cached_max_abs_logit_diff = 0.0;
    double clean_vs_cached_max_abs_logit_diff = 0.0;
    double top1_top2_margin_clean = 0.0;
    double top1_top2_margin_resident = 0.0;
    double top1_top2_margin_cached = 0.0;
    int clean_resident_top5_overlap = 0;
    int resident_cached_top5_overlap = 0;
    int clean_cached_top5_overlap = 0;
    bool clean_vs_resident_length_equal = false;
    bool resident_vs_cached_length_equal = false;
    bool clean_vs_cached_length_equal = false;
    double clean_vs_resident_mean_abs_logit_diff = 0.0;
    double resident_vs_cached_mean_abs_logit_diff = 0.0;
    double clean_vs_cached_mean_abs_logit_diff = 0.0;
    int clean_vs_resident_max_diff_token_id = -1;
    int resident_vs_cached_max_diff_token_id = -1;
    int clean_vs_cached_max_diff_token_id = -1;
    int clean_top1_token = -1;
    int clean_top2_token = -1;
    int resident_top1_token = -1;
    int resident_top2_token = -1;
    int cached_top1_token = -1;
    int cached_top2_token = -1;
    double clean_top1_logit = 0.0;
    double clean_top2_logit = 0.0;
    double resident_top1_logit = 0.0;
    double resident_top2_logit = 0.0;
    double cached_top1_logit = 0.0;
    double cached_top2_logit = 0.0;
    std::vector<llama_token> clean_generated_tokens;
    std::vector<llama_token> resident_generated_tokens;
};
