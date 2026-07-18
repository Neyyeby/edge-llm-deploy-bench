#include "metrics.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

std::string prefix_type_to_string(PrefixType type) {
    switch (type) {
        case PrefixType::Smoke: return "smoke";
        case PrefixType::Synthetic: return "synthetic";
        case PrefixType::SystemPrompt: return "system_prompt";
        case PrefixType::ToolSchema: return "tool_schema";
        case PrefixType::FewShotExamples: return "fewshot_examples";
        case PrefixType::RagDocument: return "rag_document";
        case PrefixType::ConversationHistory: return "conversation_history";
        case PrefixType::CodeContext: return "code_context";
    }
    throw std::runtime_error("unknown PrefixType");
}

std::string prefix_match_type_to_string(PrefixMatchType type) {
    switch (type) {
        case PrefixMatchType::Miss: return "miss";
        case PrefixMatchType::PartialHit: return "partial_hit";
        case PrefixMatchType::FullHit: return "full_hit";
    }
    throw std::runtime_error("unknown PrefixMatchType");
}

double Timer::elapsed_ms() const {
    const auto end = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(end - start_).count();
}

size_t common_prefix_len(const std::vector<llama_token>& a,
                         const std::vector<llama_token>& b) {
    const size_t n = std::min(a.size(), b.size());
    size_t i = 0;
    for (; i < n; ++i) {
        if (a[i] != b[i]) break;
    }
    return i;
}

std::string token_ids_to_string(const std::vector<llama_token>& tokens) {
    std::ostringstream out;
    for (size_t i = 0; i < tokens.size(); ++i) {
        if (i != 0) out << ';';
        out << tokens[i];
    }
    return out.str();
}

void print_workload_summary(
    const Config& cfg,
    double model_load_ms,
    const std::vector<PrefixWorkloadItem>& prefixes,
    const std::vector<QueryWorkloadItem>& queries,
    const std::vector<RequestWorkloadItem>& requests
) {
    std::cout
        << "============================================================\n"
        << " PrefixCacheManager Workload Summary\n"
        << "============================================================\n"
        << "model_path          = " << cfg.model_path << "\n"
        << "prefix_cache_mode   = " << prefix_cache_mode_name(cfg.prefix_cache_mode) << "\n"
        << "block_size          = " << cfg.block_size << "\n"
        << "block_validation    = " << block_validation_policy_name(cfg.block_validation_policy) << "\n"
        << "model_load_ms       = " << model_load_ms << "\n"
        << "workload_mode       = " << cfg.workload_mode << "\n"
        << "prefixes            = " << prefixes.size() << "\n"
        << "queries             = " << queries.size() << "\n"
        << "requests            = " << requests.size() << "\n"
        << "ctx                 = " << cfg.n_ctx << "\n"
        << "batch               = " << cfg.n_batch << "\n"
        << "ubatch              = " << cfg.n_ubatch << "\n"
        << "max_cache_entries   = " << cfg.max_cache_entries << "\n"
        << "max_cache_tokens    = " << cfg.max_cache_tokens << "\n"
        << "n_predict           = " << cfg.n_predict << "\n"
        << "------------------------------------------------------------\n";

    std::cout << "[prefixes]\n";

    for (size_t i = 0; i < prefixes.size(); ++i) {
        const auto& prefix = prefixes[i];

        std::cout
            << "index=" << i
            << " id=" << prefix.prefix_name
            << " type=" << prefix_type_to_string(prefix.prefix_type)
            << " tokens=" << prefix.prefix_tokens.size()
            << " hash=" << prefix.prefix_hash;

        if (!prefix.source_file.empty()) {
            std::cout << " source=" << prefix.source_file;
        }

        std::cout << "\n";
    }

    std::cout << "------------------------------------------------------------\n";
    std::cout << "[queries]\n";

    for (size_t i = 0; i < queries.size(); ++i) {
        const auto& query = queries[i];

        std::cout
            << "index=" << i
            << " id=" << query.query_name
            << " tokens=" << query.query_tokens.size();

        if (!query.source_file.empty()) {
            std::cout << " source=" << query.source_file;
        }

        std::cout << "\n";
    }

    std::cout << "------------------------------------------------------------\n";
    std::cout << "[request preview]\n";

    const size_t preview_count =
        std::min<size_t>(requests.size(), 30);

    for (size_t i = 0; i < preview_count; ++i) {
        const auto& request = requests[i];

        const auto& prefix = prefixes.at(
            static_cast<size_t>(request.prefix_index)
        );

        const auto& query = queries.at(
            static_cast<size_t>(request.query_index)
        );

        std::cout
            << (i + 1)
            << ". " << prefix.prefix_name
            << " [" << prefix_type_to_string(prefix.prefix_type) << "]"
            << " + " << query.query_name
            << "\n";
    }

    if (requests.size() > preview_count) {
        std::cout
            << "... total_requests="
            << requests.size()
            << "\n";
    }

    std::cout
        << "============================================================\n";
}

void print_request_result(
    int step,
    const PrefixWorkloadItem& prefix,
    const QueryWorkloadItem& query,
    const RunResult& baseline,
    const CachedRequestResult& cached,
    bool match
) {
    std::cout << "------------------------------------------------------------\n";
    std::cout << "[request] step=" << step
              << " prefix=" << prefix.prefix_name
              << " prefix_type="
              << prefix_type_to_string(prefix.prefix_type)
              << " prefix_len="
              << prefix.prefix_tokens.size()
              << " query=" << query.query_name
              << " query_tokens="
              << query.query_tokens.size()
              << "\n";

    std::cout << "[cache]   "
              << (cached.hit ? "FULL_HIT" : (cached.any_reuse ? "PARTIAL_HIT" : "MISS"))
              << " any_reuse=" << (cached.any_reuse ? 1 : 0)
              << " admitted=" << (cached.admitted ? 1 : 0)
              << " fallback="
              << (cached.fallback_to_uncached ? 1 : 0)
              << " cache_seq_id="
              << cached.cache_seq_id
              << " worker_seq_id="
              << cached.worker_seq_id
              << " evicted_count="
              << cached.evicted_count;


    if (cached.evicted) {
        std::cout << " evicted_hash=" << cached.evicted_hash
                  << " first_evicted_seq_id=" << cached.evicted_seq_id;
    }

    std::cout << "\n";

    std::cout << "[timing]  "
              << "prefix_build_ms=" << cached.prefix_build_ms
              << " seq_copy_ms=" << cached.seq_copy_ms
              << " query_eval_ms=" << cached.query_eval_ms
              << " request_prefill_ms=" << cached.request_prefill_ms
              << " cached_ttft_ms=" << cached.decode.ttft_ms
              << " cached_tpot_ms=" << cached.decode.tpot_ms
              << "\n";

    std::cout << "[baseline] "
              << "prompt_eval_ms=" << baseline.prompt_eval.eval_ms
              << " ttft_ms=" << baseline.decode.ttft_ms
              << " tpot_ms=" << baseline.decode.tpot_ms
              << "\n";

    std::cout << "[correctness] "
              << "match=" << (match ? "true" : "false")
              << " common_prefix_tokens="
              << common_prefix_len(
                     baseline.decode.generated_tokens,
                     cached.decode.generated_tokens
                 )
              << " baseline_generated=" << baseline.decode.generated_tokens.size()
              << " cached_generated=" << cached.decode.generated_tokens.size()
              << "\n";

    std::cout
        << "[prefix match]"
        << " lookup="
        << prefix_match_type_to_string(
            cached.lookup_match_type
        )
        << " applied="
        << prefix_match_type_to_string(
            cached.applied_match_type
        )
        << " source_seq="
        << cached.source_cache_seq_id
        << " target_seq="
        << cached.target_cache_seq_id
        << " matched_tokens="
        << cached.matched_prefix_tokens
        << " unmatched_tokens="
        << cached.unmatched_prefix_tokens
        << " reuse_ratio="
        << cached.prefix_reuse_ratio
        << "\n";

    std::cout
        << "[partial timing]"
        << " source_copy_ms="
        << cached.partial_source_copy_ms
        << " suffix_eval_ms="
        << cached.unmatched_prefix_eval_ms
        << " prefix_build_ms="
        << cached.prefix_build_ms
        << "\n";
}

double safe_div(
    double numerator,
    double denominator
) {
    if (denominator <= 0.0) {
        return 0.0;
    }

    return numerator / denominator;
}

std::string csv_escape(
    const std::string& value
) {
    bool need_quotes = false;

    for (char c : value) {
        if (
            c == ','
            || c == '"'
            || c == '\n'
            || c == '\r'
        ) {
            need_quotes = true;
            break;
        }
    }

    if (!need_quotes) {
        return value;
    }

    std::string output;
    output.push_back('"');

    for (char c : value) {
        if (c == '"') {
            output += "\"\"";
        } else {
            output.push_back(c);
        }
    }

    output.push_back('"');
    return output;
}

void append_csv_request(
    const Config& cfg,
    const CacheBudgetPlan& budget_plan,
    int step,
    const PrefixWorkloadItem& prefix,
    const QueryWorkloadItem& query,
    const RunResult& baseline,
    const CachedRequestResult& cached,
    bool match
) {
    if (cfg.csv_out.empty()) {
        return;
    }

    bool need_header = true;

    {
        std::ifstream check(cfg.csv_out);

        if (
            check.good()
            && check.peek() != std::ifstream::traits_type::eof()
        ) {
            need_header = false;
        }
    }

    std::ofstream ofs(cfg.csv_out, std::ios::app);

    if (!ofs) {
        throw std::runtime_error(
            "failed to open csv_out: " + cfg.csv_out
        );
    }

    const double ttft_speedup =
        safe_div(
            baseline.decode.ttft_ms,
            cached.decode.ttft_ms
        );

    const double effective_prefill_speedup =
        safe_div(
            baseline.prompt_eval.eval_ms,
            cached.effective_prefill_ms
        );

    const double request_prefill_speedup =
        safe_div(
            baseline.prompt_eval.eval_ms,
            cached.request_prefill_ms
        );

    const double cache_budget_utilization =
        safe_div(
            static_cast<double>(cached.cached_tokens_after),
            static_cast<double>(budget_plan.effective_max_cache_tokens)
        );

    if (need_header) {
        ofs
            << "case_name,"
            << "repeat_id,"
            << "step,"

            << "workload_mode,"
            << "workload_seed,"
            << "n_ctx,"
            << "n_batch,"
            << "n_ubatch,"

            << "max_cache_entries,"
            << "requested_max_cache_tokens,"
            << "effective_max_cache_tokens,"
            << "worker_headroom_tokens,"

            << "prefix_name,"
            << "prefix_type,"
            << "prefix_source,"
            << "prefix_len,"
            << "query_tokens,"
            << "query_name,"
            << "query_source,"
            << "n_predict,"

            // Legacy exact-hit fields are retained for existing analysis scripts.
            << "hit,"
            << "miss,"
            << "any_reuse,"
            << "full_hit,"
            << "partial_hit,"
            << "complete_miss,"
            << "lookup_match_type,"
            << "applied_match_type,"
            << "partial_reuse_applied,"
            << "partial_promoted,"

            << "admitted,"
            << "admission_rejected,"
            << "fallback_to_uncached,"

            << "evicted,"
            << "evicted_count,"
            << "evicted_tokens,"
            << "evicted_hash,"
            << "first_evicted_seq_id,"

            << "cache_seq_id,"
            << "worker_seq_id,"
            << "source_cache_seq_id,"
            << "target_cache_seq_id,"

            << "matched_prefix_tokens,"
            << "unmatched_prefix_tokens,"
            << "prefix_reuse_ratio,"

            << "prefix_build_ms,"
            << "fallback_prefix_eval_ms,"
            << "partial_source_copy_ms,"
            << "unmatched_prefix_eval_ms,"
            << "seq_copy_ms,"
            << "query_eval_ms,"
            << "effective_prefill_ms,"
            << "request_prefill_ms,"
            << "worker_remove_ms,"

            << "baseline_prompt_eval_ms,"
            << "baseline_ttft_ms,"
            << "baseline_tpot_ms,"

            << "cached_ttft_ms,"
            << "cached_tpot_ms,"

            << "ttft_speedup,"
            << "effective_prefill_speedup,"
            << "request_prefill_speedup,"

            << "cached_tokens_before,"
            << "cached_tokens_after,"
            << "peak_cached_tokens,"
            << "cache_budget_utilization,"

            << "worker_remove_ok,"
            << "worker_pos_max_after_copy,"
            << "cache_pos_max_after_worker_remove,"

            << "match,"
            << "common_prefix_tokens,"
            << "baseline_generated_tokens,"
            << "cached_generated_tokens,"
            << "prefix_cache_mode,block_size,request_full_blocks,request_remainder_tokens,"
            << "matched_blocks,block_aligned_matched_tokens,canonical_reference_ttft_ms,"
            << "strict_same_plan_match,strict_first_token_match,strict_max_abs_logit_diff,"
            << "strict_mean_abs_logit_diff,strict_max_diff_token_id,"
            << "monolithic_compatibility_match,monolithic_max_abs_logit_diff,"
            << "monolithic_mean_abs_logit_diff,monolithic_max_diff_token_id"
            << ",block_validation_policy,structural_match,structural_error_code,structural_error_message"
            << ",clean_first_token,resident_first_token,cached_first_token"
            << ",clean_vs_resident_first_token_match,resident_vs_cached_first_token_match,clean_vs_cached_first_token_match"
            << ",clean_vs_resident_sequence_match,resident_vs_cached_sequence_match,clean_vs_cached_sequence_match"
            << ",clean_vs_resident_length_equal,resident_vs_cached_length_equal,clean_vs_cached_length_equal"
            << ",clean_vs_resident_common_prefix_tokens,resident_vs_cached_common_prefix_tokens,clean_vs_cached_common_prefix_tokens"
            << ",clean_vs_resident_common_prefix_ratio,resident_vs_cached_common_prefix_ratio,clean_vs_cached_common_prefix_ratio"
            << ",clean_vs_resident_max_abs_logit_diff,resident_vs_cached_max_abs_logit_diff,clean_vs_cached_max_abs_logit_diff"
            << ",clean_vs_resident_mean_abs_logit_diff,resident_vs_cached_mean_abs_logit_diff,clean_vs_cached_mean_abs_logit_diff"
            << ",clean_vs_resident_max_diff_token_id,resident_vs_cached_max_diff_token_id,clean_vs_cached_max_diff_token_id"
            << ",clean_top1_token,clean_top2_token,resident_top1_token,resident_top2_token,cached_top1_token,cached_top2_token"
            << ",clean_top1_logit,clean_top2_logit,resident_top1_logit,resident_top2_logit,cached_top1_logit,cached_top2_logit"
            << ",top1_top2_margin_clean,top1_top2_margin_resident,top1_top2_margin_cached"
            << ",clean_resident_top5_overlap,resident_cached_top5_overlap,clean_cached_top5_overlap"
            << ",clean_resident_top5_overlap_ratio,resident_cached_top5_overlap_ratio,clean_cached_top5_overlap_ratio"
            << ",clean_generated_token_ids,resident_generated_token_ids,cached_generated_token_ids"
            << "\n";
    }

    ofs
        << csv_escape(cfg.case_name) << ","
        << cfg.repeat_id << ","
        << step << ","

        << csv_escape(cfg.workload_mode) << ","
        << cfg.workload_seed << ","
        << cfg.n_ctx << ","
        << cfg.n_batch << ","
        << cfg.n_ubatch << ","

        << cfg.max_cache_entries << ","
        << cfg.max_cache_tokens << ","
        << budget_plan.effective_max_cache_tokens << ","
        << budget_plan.worker_headroom_tokens << ","

        << csv_escape(prefix.prefix_name) << ","
        << csv_escape(prefix_type_to_string(prefix.prefix_type)) << ","
        << csv_escape(prefix.source_file) << ","
        << prefix.prefix_tokens.size() << ","
        << query.query_tokens.size() << ","
        << csv_escape(query.query_name) << ","
        << csv_escape(query.source_file) << ","
        << cfg.n_predict << ","

        << (cached.hit ? 1 : 0) << ","
        << (cached.hit ? 0 : 1) << ","
        << (cached.any_reuse ? 1 : 0) << ","
        << (cached.full_hit ? 1 : 0) << ","
        << (cached.partial_hit ? 1 : 0) << ","
        << (cached.complete_miss ? 1 : 0) << ","
        << csv_escape(prefix_match_type_to_string(cached.lookup_match_type)) << ","
        << csv_escape(prefix_match_type_to_string(cached.applied_match_type)) << ","
        << (cached.partial_reuse_applied ? 1 : 0) << ","
        << (cached.partial_promoted ? 1 : 0) << ","

        << (cached.admitted ? 1 : 0) << ","
        << (cached.admission_rejected ? 1 : 0) << ","
        << (cached.fallback_to_uncached ? 1 : 0) << ","

        << (cached.evicted ? 1 : 0) << ","
        << cached.evicted_count << ","
        << cached.evicted_tokens << ","
        << csv_escape(cached.evicted_hash) << ","
        << cached.evicted_seq_id << ","

        << cached.cache_seq_id << ","
        << cached.worker_seq_id << ","
        << cached.source_cache_seq_id << ","
        << cached.target_cache_seq_id << ","

        << cached.matched_prefix_tokens << ","
        << cached.unmatched_prefix_tokens << ","
        << cached.prefix_reuse_ratio << ","

        << cached.prefix_build_ms << ","
        << cached.fallback_prefix_eval_ms << ","
        << cached.partial_source_copy_ms << ","
        << cached.unmatched_prefix_eval_ms << ","
        << cached.seq_copy_ms << ","
        << cached.query_eval_ms << ","
        << cached.effective_prefill_ms << ","
        << cached.request_prefill_ms << ","
        << cached.worker_remove_ms << ","

        << baseline.prompt_eval.eval_ms << ","
        << baseline.decode.ttft_ms << ","
        << baseline.decode.tpot_ms << ","

        << cached.decode.ttft_ms << ","
        << cached.decode.tpot_ms << ","

        << ttft_speedup << ","
        << effective_prefill_speedup << ","
        << request_prefill_speedup << ","

        << cached.cached_tokens_before << ","
        << cached.cached_tokens_after << ","
        << cached.peak_cached_tokens << ","
        << cache_budget_utilization << ","

        << (cached.worker_remove_ok ? 1 : 0) << ","
        << cached.worker_pos_max_after_copy << ","
        << cached.cache_pos_max_after_worker_remove << ","

        << (match ? 1 : 0) << ","
        << common_prefix_len(
               baseline.decode.generated_tokens,
               cached.decode.generated_tokens
           ) << ","
        << baseline.decode.generated_tokens.size() << ","
        << cached.decode.generated_tokens.size() << ","
        << prefix_cache_mode_name(cfg.prefix_cache_mode) << ","
        << cfg.block_size << ","
        << cached.request_full_blocks << ","
        << cached.request_remainder_tokens << ","
        << cached.matched_blocks << ","
        << cached.block_aligned_matched_tokens << ","
        << cached.canonical_reference_ttft_ms << ","
        << (cached.strict_same_plan_match ? 1 : 0) << ","
        << (cached.strict_first_token_match ? 1 : 0) << ","
        << cached.strict_max_abs_logit_diff << ","
        << cached.strict_mean_abs_logit_diff << ","
        << cached.strict_max_diff_token_id << ","
        << (cached.monolithic_compatibility_match ? 1 : 0) << ","
        << cached.monolithic_max_abs_logit_diff << ","
        << cached.monolithic_mean_abs_logit_diff << ","
        << cached.monolithic_max_diff_token_id << ","
        << block_validation_policy_name(cfg.block_validation_policy) << ","
        << (cached.structural_match ? 1 : 0) << ","
        << csv_escape(cached.structural_error_code) << ","
        << csv_escape(cached.structural_error_message) << ","
        << cached.clean_first_token << "," << cached.resident_first_token << "," << cached.cached_first_token << ","
        << cached.clean_vs_resident_first_token_match << "," << cached.resident_vs_cached_first_token_match << "," << cached.clean_vs_cached_first_token_match << ","
        << cached.clean_vs_resident_sequence_match << "," << cached.resident_vs_cached_sequence_match << "," << cached.clean_vs_cached_sequence_match << ","
        << cached.clean_vs_resident_length_equal << "," << cached.resident_vs_cached_length_equal << "," << cached.clean_vs_cached_length_equal << ","
        << cached.clean_vs_resident_common_prefix_tokens << "," << cached.resident_vs_cached_common_prefix_tokens << "," << cached.clean_vs_cached_common_prefix_tokens << ","
        << cached.clean_vs_resident_common_prefix_ratio << "," << cached.resident_vs_cached_common_prefix_ratio << "," << cached.clean_vs_cached_common_prefix_ratio << ","
        << cached.clean_vs_resident_max_abs_logit_diff << "," << cached.resident_vs_cached_max_abs_logit_diff << "," << cached.clean_vs_cached_max_abs_logit_diff << ","
        << cached.clean_vs_resident_mean_abs_logit_diff << "," << cached.resident_vs_cached_mean_abs_logit_diff << "," << cached.clean_vs_cached_mean_abs_logit_diff << ","
        << cached.clean_vs_resident_max_diff_token_id << "," << cached.resident_vs_cached_max_diff_token_id << "," << cached.clean_vs_cached_max_diff_token_id << ","
        << cached.clean_top1_token << "," << cached.clean_top2_token << "," << cached.resident_top1_token << "," << cached.resident_top2_token << "," << cached.cached_top1_token << "," << cached.cached_top2_token << ","
        << cached.clean_top1_logit << "," << cached.clean_top2_logit << "," << cached.resident_top1_logit << "," << cached.resident_top2_logit << "," << cached.cached_top1_logit << "," << cached.cached_top2_logit << ","
        << cached.top1_top2_margin_clean << "," << cached.top1_top2_margin_resident << "," << cached.top1_top2_margin_cached << ","
        << cached.clean_resident_top5_overlap << "," << cached.resident_cached_top5_overlap << "," << cached.clean_cached_top5_overlap << ","
        << safe_div(cached.clean_resident_top5_overlap, 5.0) << "," << safe_div(cached.resident_cached_top5_overlap, 5.0) << "," << safe_div(cached.clean_cached_top5_overlap, 5.0) << ","
        << csv_escape(token_ids_to_string(cached.clean_generated_tokens)) << ","
        << csv_escape(token_ids_to_string(cached.resident_generated_tokens)) << ","
        << csv_escape(token_ids_to_string(cached.decode.generated_tokens))
        << "\n";
}

void append_performance_csv_request(
    const Config& cfg,
    int step,
    const PrefixWorkloadItem& prefix,
    const QueryWorkloadItem& query,
    const RunResult* direct,
    const CachedRequestResult* cached,
    double total_request_ms,
    int segment_count,
    bool structural_match
) {
    if (cfg.csv_out.empty()) return;

    bool need_header = true;
    {
        std::ifstream check(cfg.csv_out);
        need_header = !check.good()
            || check.peek() == std::ifstream::traits_type::eof();
    }
    std::ofstream ofs(cfg.csv_out, std::ios::app);
    if (!ofs) throw std::runtime_error("failed to open csv_out: " + cfg.csv_out);

    if (need_header) {
        ofs << "case_name,repeat_id,run_order,workload_name,performance_path,block_size,"
            << "request_id,prefix_id,query_id,prefix_tokens,query_tokens,segment_count,"
            << "lookup_result,matched_blocks,matched_tokens,reuse_ratio,"
            << "cache_entries_before,cache_entries_after,cached_tokens_before,cached_tokens_after,"
            << "evicted,admission_result,ttft_ms,prefix_prefill_ms,lookup_ms,seq_copy_ms,"
            << "suffix_prefill_ms,prefix_build_ms,query_eval_ms,decode_ms,total_request_ms,"
            << "generated_tokens,backend_actual,gpu_layers_offloaded,gr3d_mean,gr3d_max,"
            << "ram_max_mib,temperature_max_c,power_mean_mw,structural_match,"
            << "lookup_probe_result,source_seq_id,target_seq_id,worker_seq_id,"
            << "evicted_seq_id,evicted_entry_id,evicted_count,evicted_tokens,"
            << "promoted,fallback_to_uncached,worker_cleanup_pass,worker_remove_ms\n";
    }

    const auto blank = [&]() { ofs << ','; };
    const DecodeResult& decode = direct ? direct->decode : cached->decode;
    ofs << csv_escape(cfg.case_name) << ',' << cfg.repeat_id << ',' << cfg.run_order << ','
        << csv_escape(cfg.workload_mode) << ',' << performance_path_name(cfg.performance_path) << ','
        << cfg.block_size << ',' << step << ',' << csv_escape(prefix.prefix_name) << ','
        << csv_escape(query.query_name) << ',' << prefix.prefix_tokens.size() << ','
        << query.query_tokens.size() << ',' << segment_count << ',';

    if (cached) {
        ofs << prefix_match_type_to_string(cached->applied_match_type) << ','
            << cached->matched_blocks << ',' << cached->matched_prefix_tokens << ','
            << cached->prefix_reuse_ratio << ',' << cached->cache_entries_before << ','
            << cached->cache_entries_after << ',' << cached->cached_tokens_before << ','
            << cached->cached_tokens_after << ',' << (cached->evicted ? 1 : 0) << ','
            << (cached->admission_rejected ? "rejected" : "admitted") << ','
            << cached->decode.ttft_ms << ',';
        blank();
        ofs << cached->lookup_ms << ',' << cached->seq_copy_ms << ','
            << (cached->fallback_to_uncached ? cached->fallback_prefix_eval_ms
                                             : cached->unmatched_prefix_eval_ms) << ','
            << cached->prefix_build_ms << ',' << cached->query_eval_ms << ','
            << cached->decode.total_decode_ms << ',' << total_request_ms << ','
            << cached->decode.generated_tokens.size() << ',';
    } else {
        blank(); blank(); blank(); blank(); blank(); blank(); blank(); blank(); blank(); blank();
        ofs << direct->decode.ttft_ms << ',' << direct->prefix_prefill_ms << ',';
        blank(); blank(); blank(); blank();
        ofs << direct->query_eval_ms << ',' << direct->decode.total_decode_ms << ','
            << total_request_ms << ',' << direct->decode.generated_tokens.size() << ',';
    }

    // Backend and tegrastats are process-level observations. The sweep summarizer
    // joins them into the request-level aggregate after validating each process.
    blank(); blank(); blank(); blank(); blank(); blank(); blank();
    ofs << (structural_match ? 1 : 0) << ',';
    if (cached) {
        ofs << prefix_match_type_to_string(cached->lookup_match_type) << ','
            << cached->source_cache_seq_id << ',' << cached->target_cache_seq_id << ','
            << cached->worker_seq_id << ',' << cached->evicted_seq_id << ','
            << csv_escape(cached->evicted_hash) << ',' << cached->evicted_count << ','
            << cached->evicted_tokens << ',' << (cached->partial_promoted ? 1 : 0) << ','
            << (cached->fallback_to_uncached ? 1 : 0) << ','
            << (cached->worker_remove_ok ? 1 : 0) << ',' << cached->worker_remove_ms;
    } else {
        for (int field = 0; field < 11; ++field) blank();
    }
    ofs << '\n';
}

void print_final_summary_begin(
    const PrefixCacheStats& s,
    int64_t max_cache_tokens,
    int64_t cached_tokens
) {

    const double exact_hit_rate =
        s.requests > 0
            ? static_cast<double>(s.full_hits)
                / static_cast<double>(s.requests)
            : 0.0;

    const int reuse_hits = s.full_hits + s.partial_hits;

    const double reuse_hit_rate =
        s.requests > 0
            ? static_cast<double>(reuse_hits)
                / static_cast<double>(s.requests)
            : 0.0;

    std::cout << "============================================================\n";
    std::cout << " PrefixCacheManager Real KV Summary\n";
    std::cout << "============================================================\n";
    std::cout << "requests             = " << s.requests << "\n";
    std::cout << "legacy_exact_hits    = " << s.hits << "\n";
    std::cout << "legacy_non_full_hits = " << s.misses << "\n";
    std::cout << "full_hits            = " << s.full_hits << "\n";
    std::cout << "partial_hits         = " << s.partial_hits << "\n";
    std::cout << "complete_misses      = " << s.complete_misses << "\n";
    std::cout << "reuse_hits           = " << reuse_hits << "\n";
    std::cout << "exact_hit_rate       = " << exact_hit_rate << "\n";
    std::cout << "reuse_hit_rate       = " << reuse_hit_rate << "\n";
    std::cout << "partial_promotions   = " << s.partial_promotions << "\n";
    std::cout << "inserts              = " << s.inserts << "\n";
    std::cout << "evictions            = " << s.evictions << "\n";
    std::cout << "max_cache_tokens     = " << max_cache_tokens << "\n";
    std::cout << "cached_tokens        = " << cached_tokens << "\n";
    std::cout << "peak_cached_tokens   = " << s.peak_cached_tokens << "\n";
    std::cout << "evicted_tokens       = " << s.evicted_tokens << "\n";
    std::cout << "admission_rejects    = " << s.admission_rejects << "\n";
    std::cout << "total_matched_blocks = " << s.total_matched_blocks << "\n";
    std::cout << "total_block_aligned_matched_tokens = "
              << s.total_block_aligned_matched_tokens << "\n";
    std::cout << "------------------------------------------------------------\n";
}

void print_final_summary_end() {
    std::cout << "============================================================\n";
}
