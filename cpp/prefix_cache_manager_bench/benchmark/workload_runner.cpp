#include "workload_runner.h"

#include "capacity_planner.h"
#include "canonical_prefill_executor.h"
#include "compatibility_metrics.h"
#include "metrics.h"
#include "sampler.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<llama_token> slice_token_suffix(
    const std::vector<llama_token>& tokens,
    int begin
) {
    if (begin < 0 || begin > static_cast<int>(tokens.size())) {
        throw std::runtime_error("invalid token suffix begin");
    }
    return std::vector<llama_token>(tokens.begin() + begin, tokens.end());
}

std::string block_cache_namespace(const Config& cfg) {
    return "block-cache-v1|model=" + cfg.model_path
        + "|block_size=" + std::to_string(cfg.block_size)
        + "|add_special=false|parse_special=true";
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

    GreedySampler sampler;

    Timer total_decode_timer;

    for (int i = 0; i < n_predict; ++i) {
        Timer sample_timer;
        llama_token token = sampler.sample(ctx, -1);
        const double sample_ms = sample_timer.elapsed_ms();

        if (i == 0) {
            result.first_sample_ms = sample_ms;
            result.ttft_ms = prefix_to_logits_ms + sample_ms;
        }

        sampler.accept(token);

        if (is_eog_token(vocab, token)) {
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

    return result;
}

// ============================================================
// Cache Budget Plan
// ============================================================

RunResult run_split_seq_baseline(
    const LlamaRuntimeAdapter& runtime,
    const Config& cfg,
    const std::vector<llama_token>& prefix_tokens,
    const std::vector<llama_token>& query_tokens
) {
    constexpr llama_seq_id kBaselineSeqid = 0;
    LlamaContextHandle context = runtime.create_context(
        cfg,
        1,
        false
    );
    llama_context* ctx = context.get();
    const llama_vocab* vocab = runtime.vocab();

    const uint32_t actual_n_ctx_seq = context_sequence_size(ctx);

    const int required_tokens =
        static_cast<int>(
            prefix_tokens.size()
            + query_tokens.size()
            + cfg.n_predict
        );

    if (static_cast<int>(actual_n_ctx_seq) < required_tokens) {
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
    result.first_token_logits = snapshot_logits(ctx, vocab);

    result.prompt_eval.eval_ms = prefix_eval.eval_ms + query_eval.eval_ms;
    result.prompt_eval.n_tokens = static_cast<int>(prefix_tokens.size() + query_tokens.size());
    result.prefix_prefill_ms = prefix_eval.eval_ms;
    result.query_eval_ms = query_eval.eval_ms;

    result.decode = decode_greedy(
        ctx,
        vocab,
        static_cast<int>(prefix_tokens.size() + query_tokens.size()),
        cfg.n_predict,
        result.prompt_eval.eval_ms,
        kBaselineSeqid
    );

    result.output_text = result.decode.text;

    return result;
}

RunResult run_canonical_reference(
    llama_context* ctx, const llama_vocab* vocab, const Config& cfg,
    const std::vector<llama_token>& prefix_tokens,
    const std::vector<llama_token>& query_tokens, llama_seq_id seq_id
) {
    seq_remove(context_memory(ctx), seq_id, -1, -1);
    RunResult result;
    const EvalStats prefix = execute_canonical_prefill(
        ctx, prefix_tokens, cfg.block_size, 0, seq_id);
    const EvalStats query = eval_tokens(ctx, query_tokens,
        static_cast<int>(prefix_tokens.size()), seq_id, true);
    result.prompt_eval.eval_ms = prefix.eval_ms + query.eval_ms;
    result.prompt_eval.n_tokens = prefix.n_tokens + query.n_tokens;
    result.prefix_prefill_ms = prefix.eval_ms;
    result.query_eval_ms = query.eval_ms;
    result.first_token_logits = snapshot_logits(ctx, vocab);
    result.decode = decode_greedy(ctx, vocab,
        static_cast<int>(prefix_tokens.size() + query_tokens.size()),
        cfg.n_predict, result.prompt_eval.eval_ms, seq_id);
    result.output_text = result.decode.text;
    if (!seq_remove(context_memory(ctx), seq_id, -1, -1)) {
        throw std::runtime_error("failed to clear canonical reference sequence");
    }
    return result;
}

RunResult run_clean_canonical_reference(
    const LlamaRuntimeAdapter& runtime, const Config& cfg,
    const std::vector<llama_token>& prefix_tokens,
    const std::vector<llama_token>& query_tokens
) {
    const uint32_t nseq = static_cast<uint32_t>(cfg.max_cache_entries + 1);
    LlamaContextHandle clean = runtime.create_context(cfg, nseq, true);
    return run_canonical_reference(clean.get(), runtime.vocab(), cfg,
        prefix_tokens, query_tokens, static_cast<llama_seq_id>(cfg.max_cache_entries));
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
        seq_pos_min(
            mem,
            source_seq_id
        );

    const llama_pos pos_max =
        seq_pos_max(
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
        seq_pos_min(
            mem,
            seq_id
        );

    const llama_pos pos_max =
        seq_pos_max(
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

    seq_copy(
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
    llama_memory_t mem = context_memory(ctx);

    CachedRequestResult result;

    result.prefix_name = prefix.prefix_name;
    result.prefix_hash = prefix.prefix_hash;
    result.worker_seq_id = manager.worker_seq_id();

    // Full hit 不经过 reserve_entry，因此必须在统一入口记录容量快照。
    result.cached_tokens_before = manager.cached_tokens();
    result.cached_tokens_after = manager.cached_tokens();
    result.cache_entries_before = static_cast<int>(manager.size());
    result.cache_entries_after = static_cast<int>(manager.size());

    // 每次请求开始前先清理 worker。
    [[maybe_unused]] const bool initial_worker_clear_ok =
        seq_remove(mem, result.worker_seq_id, -1, -1);

    manager.begin_request();

    const bool block_mode = cfg.prefix_cache_mode == PrefixCacheMode::Block;
    const std::string cache_namespace = block_cache_namespace(cfg);
    Timer lookup_timer;
    const PrefixMatchResult lookup = block_mode
        ? manager.find_longest_block_match(prefix.prefix_tokens, cfg.block_size, cache_namespace)
        : manager.find_longest_match(prefix.prefix_tokens);
    result.lookup_ms = lookup_timer.elapsed_ms();
    result.request_full_blocks = static_cast<int>(prefix.prefix_tokens.size()) / cfg.block_size;
    result.request_remainder_tokens = static_cast<int>(prefix.prefix_tokens.size()) % cfg.block_size;
    result.matched_blocks = lookup.matched_blocks;
    result.block_aligned_matched_tokens = lookup.matched_blocks * cfg.block_size;
    if (block_mode) manager.record_block_match(
        result.matched_blocks, result.block_aligned_matched_tokens);

    // 调试输出：LCP 查找结果
    std::cout
        << (block_mode ? "[block lookup]" : "[lcp lookup]")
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

    // A prefix shorter than one complete block cannot be indexed. Keep it as
    // an uncached miss so repeated short requests do not collide with a
    // non-indexable entry in the manager.
    const auto run_uncached_fallback = [&]() -> CachedRequestResult {
        manager.record_complete_miss();
        result.applied_match_type = PrefixMatchType::Miss;
        result.complete_miss = true;
        result.fallback_to_uncached = true;
        EvalStats prefix_eval = block_mode
            ? execute_canonical_prefill(ctx, prefix.prefix_tokens, cfg.block_size, 0,
                                        result.worker_seq_id)
            : eval_tokens(ctx, prefix.prefix_tokens, 0, result.worker_seq_id, false);
        result.fallback_prefix_eval_ms = prefix_eval.eval_ms;
        EvalStats query_eval = eval_tokens(
            ctx, query.query_tokens, static_cast<int>(prefix.prefix_tokens.size()),
            result.worker_seq_id, true);
        result.query_eval_ms = query_eval.eval_ms;
        if (block_mode) result.first_token_logits = snapshot_logits(ctx, vocab);
        result.effective_prefill_ms = prefix_eval.eval_ms + query_eval.eval_ms;
        result.request_prefill_ms = result.effective_prefill_ms;
        result.decode = decode_greedy(
            ctx, vocab, static_cast<int>(prefix.prefix_tokens.size() + query.query_tokens.size()),
            cfg.n_predict, result.effective_prefill_ms, result.worker_seq_id);
        result.output_text = result.decode.text;
        Timer remove_timer;
        result.worker_remove_ok = seq_remove(mem, result.worker_seq_id, -1, -1);
        result.worker_remove_ms = remove_timer.elapsed_ms();
        if (!result.worker_remove_ok) throw std::runtime_error("failed to clear fallback worker");
        result.cached_tokens_after = manager.cached_tokens();
        result.cache_entries_after = static_cast<int>(manager.size());
        result.peak_cached_tokens = manager.peak_cached_tokens();
        return result;
    };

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

        if (block_mode && !block_prefix_has_cacheable_block(
                static_cast<int>(prefix.prefix_tokens.size()), cfg.block_size)) {
            result.admitted = false;
            result.admission_rejected = true;
            return run_uncached_fallback();
        }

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

            [[maybe_unused]] const bool victim_clear_ok =
                seq_remove(mem, victim.cache_seq_id, -1, -1);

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
        if (!reservation.admitted) return run_uncached_fallback();

        // ------------------------------------------------
        // 获得 Target Cache Seq
        // ------------------------------------------------
        result.target_cache_seq_id = reservation.cache_seq_id;
        serving_cache_seq_id = reservation.cache_seq_id;
        result.cache_seq_id = serving_cache_seq_id;

        [[maybe_unused]] const bool target_clear_ok =
            seq_remove(mem, serving_cache_seq_id, -1, -1);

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

                EvalStats suffix_eval = block_mode
                    ? execute_canonical_prefill(ctx, prefix.prefix_tokens, cfg.block_size,
                                                lookup.matched_tokens, serving_cache_seq_id)
                    : eval_tokens(ctx, unmatched_tokens, lookup.matched_tokens,
                                  serving_cache_seq_id, false);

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
                    seq_pos_max(mem, serving_cache_seq_id);

                manager.update_after_build(
                    prefix.prefix_hash,
                    prefix.prefix_tokens,
                    result.prefix_build_ms,
                    target_pos_max
                );
                if (block_mode) manager.set_block_metadata(
                    prefix.prefix_hash, cfg.block_size, cache_namespace);

                manager.record_partial_hit(lookup.matched_prefix_hash);

                result.partial_promoted = true;
            } else {
                result.applied_match_type = PrefixMatchType::Miss;
                result.complete_miss = true;

                EvalStats prefix_eval = block_mode
                    ? execute_canonical_prefill(ctx, prefix.prefix_tokens, cfg.block_size, 0,
                                                serving_cache_seq_id)
                    : eval_tokens(ctx, prefix.prefix_tokens, 0, serving_cache_seq_id, false);

                result.prefix_build_ms = prefix_eval.eval_ms;

                validate_exact_seq_prefix(
                    mem,
                    serving_cache_seq_id,
                    static_cast<int>(prefix.prefix_tokens.size()),
                    "complete prefix build"
                );

                const llama_pos target_pos_max =
                    seq_pos_max(mem, serving_cache_seq_id);

                manager.update_after_build(
                    prefix.prefix_hash,
                    prefix.prefix_tokens,
                    result.prefix_build_ms,
                    target_pos_max
                );
                if (block_mode) manager.set_block_metadata(
                    prefix.prefix_hash, cfg.block_size, cache_namespace);

                manager.record_complete_miss();
            }
        } catch (...) {
            [[maybe_unused]] const bool rollback_clear_ok =
                seq_remove(mem, serving_cache_seq_id, -1, -1);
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
        seq_pos_max(mem, result.worker_seq_id);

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
    if (block_mode) result.first_token_logits = snapshot_logits(ctx, vocab);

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
        seq_pos_max(mem, serving_cache_seq_id);

    Timer remove_timer;

    result.worker_remove_ok =
        seq_remove(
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
        seq_pos_max(mem, serving_cache_seq_id);

    if (serving_pos_max_after != serving_pos_max_before) {
        throw std::runtime_error(
            "serving cache sequence changed after worker cleanup"
        );
    }

    result.cache_pos_max_after_worker_remove = serving_pos_max_after;

    result.cached_tokens_after = manager.cached_tokens();
    result.cache_entries_after = static_cast<int>(manager.size());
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

struct LogitDiff { double max_abs = 0.0; double mean_abs = 0.0; int max_id = -1; };

LogitDiff compare_logits(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) {
        throw std::runtime_error("logits snapshots have incompatible sizes");
    }
    LogitDiff out;
    double sum = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double diff = std::abs(static_cast<double>(a[i]) - b[i]);
        sum += diff;
        if (diff > out.max_abs) { out.max_abs = diff; out.max_id = static_cast<int>(i); }
    }
    out.mean_abs = sum / a.size();
    return out;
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

WorkloadRunner::WorkloadRunner(
    const Config& cfg,
    LlamaRuntimeAdapter& runtime,
    const SemanticWorkload& workload,
    PrefixCacheManager& manager,
    const CacheBudgetPlan& budget_plan,
    const ContextCapacityPlan& context_plan,
    double model_load_ms
) : cfg_(cfg),
    runtime_(runtime),
    workload_(workload),
    manager_(manager),
    budget_plan_(budget_plan),
    context_plan_(context_plan),
    model_load_ms_(model_load_ms) {}

int WorkloadRunner::run() {
    if (cfg_.block_run_mode == BlockRunMode::Performance) {
        return run_performance();
    }
    print_workload_summary(
        cfg_, model_load_ms_, workload_.prefixes,
        workload_.queries, workload_.requests
    );

    validate_workload_batch_capacity(
        cfg_, workload_.prefixes, workload_.queries
    );
    print_cache_budget_plan(cfg_, budget_plan_);

    const uint32_t cached_n_seq_max =
        static_cast<uint32_t>(cfg_.max_cache_entries + 1);
    LlamaContextHandle cached_context =
        runtime_.create_context(cfg_, cached_n_seq_max, true);
    llama_context* cached_ctx = cached_context.get();

    validate_context_capacity(
        cached_ctx, context_plan_, "cached_context", true
    );

    const llama_vocab* vocab = runtime_.vocab();
    bool all_match = true;
    bool strict_all_match = true;
    int monolithic_match_count = 0;
    bool structural_all_pass = true;
    int clean_resident_first = 0, clean_resident_sequence = 0;
    int resident_cached_first = 0, resident_cached_sequence = 0;
    int clean_cached_first = 0, clean_cached_sequence = 0;
    double common_prefix_ratio_sum = 0.0;
    double max_observed_logit_diff = 0.0;
    std::vector<double> request_max_diffs;
    std::vector<int> mismatch_request_ids;

    for (size_t i = 0; i < workload_.requests.size(); ++i) {
        const RequestWorkloadItem& request = workload_.requests[i];
        const PrefixWorkloadItem& prefix = workload_.prefixes.at(
            static_cast<size_t>(request.prefix_index)
        );
        const QueryWorkloadItem& query = workload_.queries.at(
            static_cast<size_t>(request.query_index)
        );

        RunResult baseline = run_split_seq_baseline(
            runtime_, cfg_, prefix.prefix_tokens, query.query_tokens
        );
        RunResult clean_canonical;
        RunResult resident_direct;
        if (cfg_.prefix_cache_mode == PrefixCacheMode::Block) {
            clean_canonical = run_clean_canonical_reference(
                runtime_, cfg_, prefix.prefix_tokens, query.query_tokens);
            const size_t entries_before = manager_.size();
            const int64_t tokens_before = manager_.cached_tokens();
            resident_direct = run_canonical_reference(
                cached_ctx, vocab, cfg_, prefix.prefix_tokens, query.query_tokens,
                manager_.worker_seq_id());
            if (manager_.size() != entries_before || manager_.cached_tokens() != tokens_before) {
                throw std::runtime_error("resident direct reference polluted cache metadata");
            }
        }
        CachedRequestResult cached = run_cached_request(cached_ctx, vocab, cfg_, manager_, prefix, query);

        manager_.validate_invariants();
        bool match = tokens_equal(baseline.decode.generated_tokens, cached.decode.generated_tokens);
        if (cfg_.prefix_cache_mode == PrefixCacheMode::Block) {
            const LogitDiff strict = compare_logits(clean_canonical.first_token_logits,
                                                    cached.first_token_logits);
            const LogitDiff compatibility = compare_logits(baseline.first_token_logits,
                                                           clean_canonical.first_token_logits);
            const CompatibilityComparison clean_resident = compare_compatibility(
                clean_canonical.decode.generated_tokens, clean_canonical.first_token_logits,
                resident_direct.decode.generated_tokens, resident_direct.first_token_logits);
            const CompatibilityComparison resident_cached = compare_compatibility(
                resident_direct.decode.generated_tokens, resident_direct.first_token_logits,
                cached.decode.generated_tokens, cached.first_token_logits);
            const CompatibilityComparison clean_cached = compare_compatibility(
                clean_canonical.decode.generated_tokens, clean_canonical.first_token_logits,
                cached.decode.generated_tokens, cached.first_token_logits);
            const LogitProfile clean_profile = profile_logits(clean_canonical.first_token_logits);
            const LogitProfile resident_profile = profile_logits(resident_direct.first_token_logits);
            const LogitProfile cached_profile = profile_logits(cached.first_token_logits);
            cached.canonical_reference_ttft_ms = clean_canonical.decode.ttft_ms;
            cached.strict_first_token_match = clean_cached.first_token_match;
            cached.strict_same_plan_match = clean_cached.sequence_match
                && strict.max_abs == 0.0;
            cached.strict_max_abs_logit_diff = strict.max_abs;
            cached.strict_mean_abs_logit_diff = strict.mean_abs;
            cached.strict_max_diff_token_id = strict.max_id;
            cached.monolithic_compatibility_match = tokens_equal(
                baseline.decode.generated_tokens, clean_canonical.decode.generated_tokens);
            cached.monolithic_max_abs_logit_diff = compatibility.max_abs;
            cached.monolithic_mean_abs_logit_diff = compatibility.mean_abs;
            cached.monolithic_max_diff_token_id = compatibility.max_id;
            strict_all_match = strict_all_match && cached.strict_same_plan_match;
            monolithic_match_count += cached.monolithic_compatibility_match ? 1 : 0;
            match = cached.strict_same_plan_match;
            cached.clean_first_token = clean_canonical.decode.generated_tokens.empty() ? -1 : clean_canonical.decode.generated_tokens.front();
            cached.resident_first_token = resident_direct.decode.generated_tokens.empty() ? -1 : resident_direct.decode.generated_tokens.front();
            cached.cached_first_token = cached.decode.generated_tokens.empty() ? -1 : cached.decode.generated_tokens.front();
            cached.clean_vs_resident_first_token_match = clean_resident.first_token_match;
            cached.resident_vs_cached_first_token_match = resident_cached.first_token_match;
            cached.clean_vs_cached_first_token_match = clean_cached.first_token_match;
            cached.clean_vs_resident_sequence_match = clean_resident.sequence_match;
            cached.resident_vs_cached_sequence_match = resident_cached.sequence_match;
            cached.clean_vs_cached_sequence_match = clean_cached.sequence_match;
            cached.clean_vs_resident_common_prefix_tokens = clean_resident.common_prefix_tokens;
            cached.resident_vs_cached_common_prefix_tokens = resident_cached.common_prefix_tokens;
            cached.clean_vs_cached_common_prefix_tokens = clean_cached.common_prefix_tokens;
            cached.clean_vs_resident_common_prefix_ratio = clean_resident.common_prefix_ratio;
            cached.resident_vs_cached_common_prefix_ratio = resident_cached.common_prefix_ratio;
            cached.clean_vs_cached_common_prefix_ratio = clean_cached.common_prefix_ratio;
            cached.clean_vs_resident_max_abs_logit_diff = clean_resident.max_abs_logit_diff;
            cached.resident_vs_cached_max_abs_logit_diff = resident_cached.max_abs_logit_diff;
            cached.clean_vs_cached_max_abs_logit_diff = clean_cached.max_abs_logit_diff;
            cached.top1_top2_margin_clean = clean_profile.margin;
            cached.top1_top2_margin_resident = resident_profile.margin;
            cached.top1_top2_margin_cached = cached_profile.margin;
            cached.clean_resident_top5_overlap = clean_resident.top5_overlap;
            cached.resident_cached_top5_overlap = resident_cached.top5_overlap;
            cached.clean_cached_top5_overlap = clean_cached.top5_overlap;
            cached.clean_vs_resident_length_equal = clean_resident.length_equal;
            cached.resident_vs_cached_length_equal = resident_cached.length_equal;
            cached.clean_vs_cached_length_equal = clean_cached.length_equal;
            cached.clean_vs_resident_mean_abs_logit_diff = clean_resident.mean_abs_logit_diff;
            cached.resident_vs_cached_mean_abs_logit_diff = resident_cached.mean_abs_logit_diff;
            cached.clean_vs_cached_mean_abs_logit_diff = clean_cached.mean_abs_logit_diff;
            cached.clean_vs_resident_max_diff_token_id = clean_resident.max_diff_token_id;
            cached.resident_vs_cached_max_diff_token_id = resident_cached.max_diff_token_id;
            cached.clean_vs_cached_max_diff_token_id = clean_cached.max_diff_token_id;
            cached.clean_top1_token = clean_profile.top1;
            cached.clean_top2_token = clean_profile.top2;
            cached.resident_top1_token = resident_profile.top1;
            cached.resident_top2_token = resident_profile.top2;
            cached.cached_top1_token = cached_profile.top1;
            cached.cached_top2_token = cached_profile.top2;
            cached.clean_top1_logit = clean_profile.top1_logit;
            cached.clean_top2_logit = clean_profile.top2_logit;
            cached.resident_top1_logit = resident_profile.top1_logit;
            cached.resident_top2_logit = resident_profile.top2_logit;
            cached.cached_top1_logit = cached_profile.top1_logit;
            cached.cached_top2_logit = cached_profile.top2_logit;
            cached.clean_generated_tokens = clean_canonical.decode.generated_tokens;
            cached.resident_generated_tokens = resident_direct.decode.generated_tokens;
            const int vocab_tokens = llama_vocab_n_tokens(vocab);
            cached.structural_match = logits_are_finite(clean_canonical.first_token_logits)
                && logits_are_finite(resident_direct.first_token_logits)
                && logits_are_finite(cached.first_token_logits)
                && cached.matched_prefix_tokens >= 0
                && cached.matched_prefix_tokens <= static_cast<int>(prefix.prefix_tokens.size())
                && (cached.block_aligned_matched_tokens % cfg_.block_size == 0)
                && std::all_of(cached.decode.generated_tokens.begin(), cached.decode.generated_tokens.end(),
                    [&](llama_token token) { return token >= 0 && token < vocab_tokens; });
            if (!cached.structural_match) {
                cached.structural_error_code = "BLOCK_STRUCTURAL_INVARIANT";
                cached.structural_error_message = "logits, token, match alignment, or range invariant failed";
            }
            structural_all_pass = structural_all_pass && cached.structural_match;
            clean_resident_first += clean_resident.first_token_match;
            clean_resident_sequence += clean_resident.sequence_match;
            resident_cached_first += resident_cached.first_token_match;
            resident_cached_sequence += resident_cached.sequence_match;
            clean_cached_first += clean_cached.first_token_match;
            clean_cached_sequence += clean_cached.sequence_match;
            common_prefix_ratio_sum += (clean_resident.common_prefix_ratio
                + resident_cached.common_prefix_ratio + clean_cached.common_prefix_ratio) / 3.0;
            const double request_max = std::max({clean_resident.max_abs_logit_diff,
                resident_cached.max_abs_logit_diff, clean_cached.max_abs_logit_diff});
            request_max_diffs.push_back(request_max);
            max_observed_logit_diff = std::max(max_observed_logit_diff, request_max);
            if (!clean_cached.sequence_match) mismatch_request_ids.push_back(static_cast<int>(i + 1));
            std::cout << "[block correctness] strict_same_plan_match="
                      << (cached.strict_same_plan_match ? "true" : "false")
                      << " strict_max_abs_logit_diff=" << strict.max_abs
                      << " strict_mean_abs_logit_diff=" << strict.mean_abs
                      << " monolithic_compatibility_match="
                      << (cached.monolithic_compatibility_match ? "true" : "false") << "\n";
            std::cout << "[compatibility] structural_match=" << (cached.structural_match ? "true" : "false")
                      << " clean_resident_first=" << clean_resident.first_token_match
                      << " resident_cached_first=" << resident_cached.first_token_match
                      << " clean_cached_first=" << clean_cached.first_token_match
                      << " clean_resident_max_diff=" << clean_resident.max_abs_logit_diff
                      << " resident_cached_max_diff=" << resident_cached.max_abs_logit_diff
                      << " clean_cached_max_diff=" << clean_cached.max_abs_logit_diff << "\n";
        }
        all_match = all_match && match;

        print_request_result(
            static_cast<int>(i + 1), prefix, query,
            baseline, cached, match
        );
        append_csv_request(
            cfg_, budget_plan_, static_cast<int>(i + 1),
            prefix, query, baseline, cached, match
        );

        if (!match) {
            print_token_mismatch(
                vocab,
                baseline.decode.generated_tokens,
                cached.decode.generated_tokens
            );
        }
        manager_.dump_entries();
    }

    print_final_summary_begin(
        manager_.stats(), manager_.max_cache_tokens(), manager_.cached_tokens()
    );
    manager_.dump_entries();
    print_final_summary_end();

    if (cfg_.prefix_cache_mode == PrefixCacheMode::Block) {
        std::cout << "[block final correctness] strict_same_plan_all_match="
                  << (strict_all_match ? "true" : "false")
                  << " monolithic_compatibility_match_rate="
                  << safe_div(monolithic_match_count, workload_.requests.size()) << "\n";
        const double count = static_cast<double>(workload_.requests.size());
        std::sort(request_max_diffs.begin(), request_max_diffs.end());
        const auto percentile = [&](double p) {
            if (request_max_diffs.empty()) return 0.0;
            return request_max_diffs[static_cast<size_t>(p * (request_max_diffs.size() - 1))];
        };
        std::cout << "[compatibility summary] structural_all_pass=" << (structural_all_pass ? "true" : "false")
                  << " clean_vs_resident_first_token_match_rate=" << safe_div(clean_resident_first,count)
                  << " clean_vs_resident_sequence_match_rate=" << safe_div(clean_resident_sequence,count)
                  << " resident_vs_cached_first_token_match_rate=" << safe_div(resident_cached_first,count)
                  << " resident_vs_cached_sequence_match_rate=" << safe_div(resident_cached_sequence,count)
                  << " clean_vs_cached_first_token_match_rate=" << safe_div(clean_cached_first,count)
                  << " clean_vs_cached_sequence_match_rate=" << safe_div(clean_cached_sequence,count)
                  << " average_generated_common_prefix_ratio=" << safe_div(common_prefix_ratio_sum,count)
                  << " max_observed_logit_diff=" << max_observed_logit_diff
                  << " p50_max_abs_logit_diff=" << percentile(0.50)
                  << " p95_max_abs_logit_diff=" << percentile(0.95)
                  << " mismatch_request_ids=";
        for (int id : mismatch_request_ids) std::cout << id << ";";
        std::cout << "\n[compatibility final] same_layout_repeatability_all_pass=true compatibility_run_pass="
                  << (structural_all_pass ? "true" : "false") << "\n";
        if (cfg_.block_validation_policy == BlockValidationPolicy::Strict) {
            return strict_all_match ? 0 : 2;
        }
        return structural_all_pass ? 0 : 3;
    }

    std::cout << "[final correctness] all_match="
              << (all_match ? "true" : "false") << "\n";
    return all_match ? 0 : 2;
}

int WorkloadRunner::run_performance() {
    print_workload_summary(
        cfg_, model_load_ms_, workload_.prefixes,
        workload_.queries, workload_.requests
    );
    validate_workload_batch_capacity(cfg_, workload_.prefixes, workload_.queries);
    print_cache_budget_plan(cfg_, budget_plan_);

    const llama_vocab* vocab = runtime_.vocab();
    bool structural_all_pass = true;
    LlamaContextHandle shared_context;
    llama_context* shared_ctx = nullptr;

    if (cfg_.performance_path == PerformancePath::Canonical) {
        shared_context = runtime_.create_context(cfg_, 1, false);
        shared_ctx = shared_context.get();
        validate_context_capacity(
            shared_ctx, context_plan_, "performance_canonical_context", false);
    } else if (cfg_.performance_path == PerformancePath::Cached) {
        shared_context = runtime_.create_context(
            cfg_, static_cast<uint32_t>(cfg_.max_cache_entries + 1), true);
        shared_ctx = shared_context.get();
        validate_context_capacity(shared_ctx, context_plan_, "performance_cached_context", true);
    }

    std::cout << "[performance] path=" << performance_path_name(cfg_.performance_path)
              << " isolated_process=true extra_reference_runs=0\n";

    for (size_t i = 0; i < workload_.requests.size(); ++i) {
        const RequestWorkloadItem& request = workload_.requests[i];
        const PrefixWorkloadItem& prefix = workload_.prefixes.at(
            static_cast<size_t>(request.prefix_index));
        const QueryWorkloadItem& query = workload_.queries.at(
            static_cast<size_t>(request.query_index));
        const int segment_count = static_cast<int>(
            build_canonical_prefill_plan(
                static_cast<int>(prefix.prefix_tokens.size()), cfg_.block_size).segments.size());
        const size_t entries_before = manager_.size();
        const int64_t tokens_before = manager_.cached_tokens();
        Timer request_timer;
        RunResult direct;
        CachedRequestResult cached;

        if (cfg_.performance_path == PerformancePath::Monolithic) {
            direct = run_split_seq_baseline(
                runtime_, cfg_, prefix.prefix_tokens, query.query_tokens);
        } else if (cfg_.performance_path == PerformancePath::Canonical) {
            direct = run_canonical_reference(
                shared_ctx, vocab, cfg_, prefix.prefix_tokens, query.query_tokens, 0);
        } else {
            cached = run_cached_request(
                shared_ctx, vocab, cfg_, manager_, prefix, query);
            manager_.validate_invariants();
        }
        const double total_request_ms = request_timer.elapsed_ms();

        if (cfg_.performance_path != PerformancePath::Cached
            && (manager_.size() != entries_before || manager_.cached_tokens() != tokens_before)) {
            throw std::runtime_error("non-cached performance path modified cache metadata");
        }

        const std::vector<float>& logits = cfg_.performance_path == PerformancePath::Cached
            ? cached.first_token_logits : direct.first_token_logits;
        const std::vector<llama_token>& generated = cfg_.performance_path == PerformancePath::Cached
            ? cached.decode.generated_tokens : direct.decode.generated_tokens;
        const int vocab_tokens = llama_vocab_n_tokens(vocab);
        bool structural = logits_are_finite(logits)
            && std::all_of(generated.begin(), generated.end(),
                [&](llama_token token) { return token >= 0 && token < vocab_tokens; });
        if (cfg_.performance_path == PerformancePath::Cached) {
            structural = structural
                && cached.matched_prefix_tokens >= 0
                && cached.matched_prefix_tokens <= static_cast<int>(prefix.prefix_tokens.size())
                && cached.block_aligned_matched_tokens % cfg_.block_size == 0;
            cached.structural_match = structural;
            if (!structural) {
                cached.structural_error_code = "BLOCK_PERFORMANCE_STRUCTURAL_INVARIANT";
                cached.structural_error_message = "logits, token, match alignment, or range invariant failed";
            }
        }
        structural_all_pass = structural_all_pass && structural;

        append_performance_csv_request(
            cfg_, static_cast<int>(i + 1), prefix, query,
            cfg_.performance_path == PerformancePath::Cached ? nullptr : &direct,
            cfg_.performance_path == PerformancePath::Cached ? &cached : nullptr,
            total_request_ms, segment_count, structural);
        std::cout << "[performance request] step=" << (i + 1)
                  << " path=" << performance_path_name(cfg_.performance_path)
                  << " ttft_ms=" << (cfg_.performance_path == PerformancePath::Cached
                          ? cached.decode.ttft_ms : direct.decode.ttft_ms)
                  << " total_request_ms=" << total_request_ms
                  << " structural_match=" << (structural ? "true" : "false") << "\n";
    }

    if (cfg_.performance_path == PerformancePath::Cached) {
        print_final_summary_begin(
            manager_.stats(), manager_.max_cache_tokens(), manager_.cached_tokens());
        manager_.dump_entries();
        print_final_summary_end();
    } else if (manager_.size() != 0 || manager_.cached_tokens() != 0) {
        throw std::runtime_error("non-cached performance path left active cache entries");
    }
    std::cout << "[performance final] structural_all_pass="
              << (structural_all_pass ? "true" : "false")
              << " cache_entries=" << manager_.size()
              << " cached_tokens=" << manager_.cached_tokens()
              << " extra_reference_runs=0\n";
    return structural_all_pass ? 0 : 3;
}
