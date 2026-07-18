#include "block_prefix_index.h"
#include "canonical_prefill_plan.h"
#include "prefix_cache_manager.h"

#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int checks = 0;

void expect(bool condition, const std::string& message) {
    ++checks;
    if (!condition) {
        throw std::runtime_error("check failed: " + message);
    }
}

void expect_throws(const std::function<void()>& function, const std::string& message) {
    ++checks;
    try {
        function();
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("expected exception: " + message);
}

std::vector<llama_token> make_tokens(int count) {
    std::vector<llama_token> tokens;
    tokens.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        tokens.push_back(static_cast<llama_token>(1000 + i * 7));
    }
    return tokens;
}

std::vector<llama_token> make_variant_tokens(int variant, int count) {
    std::vector<llama_token> tokens;
    tokens.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        tokens.push_back(static_cast<llama_token>(10000 + variant * 997 + i * 11));
    }
    return tokens;
}

PrefixInsertReservation insert_ready(
    PrefixCacheManager& manager,
    const std::string& hash,
    const std::vector<llama_token>& tokens,
    llama_seq_id protected_seq_id = -1
) {
    PrefixInsertReservation reservation =
        manager.reserve_entry(hash, tokens, protected_seq_id);
    if (reservation.admitted) {
        manager.update_after_build(
            hash, tokens, 0.0, static_cast<llama_pos>(tokens.size() - 1));
        manager.set_block_metadata(hash, 64, "stage-5.9-test");
    }
    return reservation;
}

void test_block_hash_chain_shapes() {
    const auto empty = build_block_hash_chain({}, 32, "model-a");
    expect(empty.full_block_count == 0, "empty has no blocks");
    expect(empty.remainder_tokens == 0, "empty has no remainder");
    expect(empty.blocks.empty(), "empty descriptor list");

    const auto short_chain = build_block_hash_chain(make_tokens(16), 32, "model-a");
    expect(short_chain.full_block_count == 0, "short prefix has no full block");
    expect(short_chain.remainder_tokens == 16, "short prefix remainder");

    const auto exact = build_block_hash_chain(make_tokens(32), 32, "model-a");
    expect(exact.full_block_count == 1, "exactly one block");
    expect(exact.remainder_tokens == 0, "exact block no remainder");
    expect(exact.blocks[0].token_begin == 0 && exact.blocks[0].token_end == 32,
           "exact block range");

    const auto multiple = build_block_hash_chain(make_tokens(96), 32, "model-a");
    expect(multiple.full_block_count == 3, "integer multiple block count");
    expect(multiple.remainder_tokens == 0, "integer multiple no remainder");

    const auto remainder = build_block_hash_chain(make_tokens(135), 32, "model-a");
    expect(remainder.full_block_count == 4, "135 has four full blocks");
    expect(remainder.remainder_tokens == 7, "135 has seven remainder tokens");
    expect(remainder.blocks.back().token_end == 128, "remainder is not indexed");
    expect_throws([] { build_block_hash_chain({}, 0, "model-a"); },
                  "zero block size");
}

void test_hash_determinism_and_chaining() {
    const auto tokens = make_tokens(96);
    const auto first = build_block_hash_chain(tokens, 32, "model-a");
    const auto second = build_block_hash_chain(tokens, 32, "model-a");
    expect(first.blocks.size() == second.blocks.size(), "deterministic size");
    for (size_t i = 0; i < first.blocks.size(); ++i) {
        expect(first.blocks[i].block_hash == second.blocks[i].block_hash,
               "deterministic hash");
    }

    const auto other_namespace = build_block_hash_chain(tokens, 32, "model-b");
    for (size_t i = 0; i < first.blocks.size(); ++i) {
        expect(first.blocks[i].block_hash != other_namespace.blocks[i].block_hash,
               "namespace changes chain");
    }

    const auto other_size = build_block_hash_chain(tokens, 16, "model-a");
    expect(first.blocks[0].block_hash != other_size.blocks[0].block_hash,
           "block size changes hash");

    auto changed_first_tokens = tokens;
    changed_first_tokens[0] += 1;
    const auto changed_first =
        build_block_hash_chain(changed_first_tokens, 32, "model-a");
    for (size_t i = 0; i < first.blocks.size(); ++i) {
        expect(first.blocks[i].block_hash != changed_first.blocks[i].block_hash,
               "first block change propagates");
    }

    auto changed_later_tokens = tokens;
    changed_later_tokens[70] += 1;
    const auto changed_later =
        build_block_hash_chain(changed_later_tokens, 32, "model-a");
    expect(first.blocks[0].block_hash == changed_later.blocks[0].block_hash,
           "later change preserves block zero");
    expect(first.blocks[1].block_hash == changed_later.blocks[1].block_hash,
           "later change preserves block one");
    expect(first.blocks[2].block_hash != changed_later.blocks[2].block_hash,
           "changed later block hash differs");
}

void test_longest_block_prefix() {
    const std::vector<llama_token> empty;
    const auto empty_chain = build_block_hash_chain(empty, 32, "model-a");
    expect(longest_common_block_prefix(
               empty_chain, empty, empty_chain, empty).matched_tokens == 0,
           "empty prefixes return zero");

    const auto short_tokens = make_tokens(16);
    const auto short_chain = build_block_hash_chain(short_tokens, 32, "model-a");
    expect(longest_common_block_prefix(
               short_chain, short_tokens,
               short_chain, short_tokens).matched_tokens == 0,
           "prefix shorter than one block returns zero");

    const auto lhs = make_tokens(160);
    auto rhs = lhs;
    rhs[80] += 1;

    for (const auto& expected : std::vector<std::pair<int, BlockPrefixMatch>>{
             {16, {5, 80}}, {32, {2, 64}}, {64, {1, 64}}, {128, {0, 0}}}) {
        const auto lhs_chain = build_block_hash_chain(lhs, expected.first, "model-a");
        const auto rhs_chain = build_block_hash_chain(rhs, expected.first, "model-a");
        const auto match = longest_common_block_prefix(
            lhs_chain, lhs, rhs_chain, rhs
        );
        expect(match.matched_blocks == expected.second.matched_blocks,
               "LCP matched block count");
        expect(match.matched_tokens == expected.second.matched_tokens,
               "LCP matched token count");
    }

    const auto chain32 = build_block_hash_chain(lhs, 32, "model-a");
    const auto other_namespace = build_block_hash_chain(lhs, 32, "model-b");
    expect(longest_common_block_prefix(
               chain32, lhs, other_namespace, lhs).matched_tokens == 0,
           "namespace mismatch returns zero");

    const auto chain16 = build_block_hash_chain(lhs, 16, "model-a");
    expect(longest_common_block_prefix(
               chain32, lhs, chain16, lhs).matched_tokens == 0,
           "block size mismatch returns zero");

    auto first_diff = lhs;
    first_diff[0] += 1;
    const auto first_diff_chain = build_block_hash_chain(first_diff, 32, "model-a");
    expect(longest_common_block_prefix(
               chain32, lhs, first_diff_chain, first_diff).matched_tokens == 0,
           "first block mismatch returns zero");

    auto third_diff = lhs;
    third_diff[64] += 1;
    const auto third_diff_chain = build_block_hash_chain(third_diff, 32, "model-a");
    const auto third_match = longest_common_block_prefix(
        chain32, lhs, third_diff_chain, third_diff
    );
    expect(third_match.matched_blocks == 2 && third_match.matched_tokens == 64,
           "matching stops at third block");

    const auto remainder_lhs = make_tokens(70);
    auto remainder_rhs = remainder_lhs;
    remainder_rhs[69] += 1;
    const auto remainder_lhs_chain =
        build_block_hash_chain(remainder_lhs, 32, "model-a");
    const auto remainder_rhs_chain =
        build_block_hash_chain(remainder_rhs, 32, "model-a");
    expect(longest_common_block_prefix(
               remainder_lhs_chain, remainder_lhs,
               remainder_rhs_chain, remainder_rhs).matched_tokens == 64,
           "remainder does not affect full block match");

    auto forged_tokens = lhs;
    forged_tokens[0] += 1;
    auto forged_chain = build_block_hash_chain(forged_tokens, 32, "model-a");
    for (size_t i = 0; i < forged_chain.blocks.size(); ++i) {
        forged_chain.blocks[i].block_hash = chain32.blocks[i].block_hash;
    }
    expect(longest_common_block_prefix(
               chain32, lhs, forged_chain, forged_tokens).matched_tokens == 0,
           "token verification rejects equal forged hash");
}

void check_plan(int prefix_tokens, int block_size) {
    const auto plan = build_canonical_prefill_plan(prefix_tokens, block_size);
    validate_canonical_prefill_plan(plan);
    expect(plan.full_block_count == prefix_tokens / block_size,
           "plan full block count");
    expect(plan.remainder_tokens == prefix_tokens % block_size,
           "plan remainder count");

    int cursor = 0;
    for (size_t i = 0; i < plan.segments.size(); ++i) {
        const auto& segment = plan.segments[i];
        expect(segment.token_begin == cursor, "segment continuity");
        expect(segment.token_end > segment.token_begin, "segment non-empty");
        if (static_cast<int>(i) < plan.full_block_count) {
            expect(segment.is_full_block && segment.cacheable,
                   "full block cacheable flags");
            expect(segment.block_index == static_cast<int>(i),
                   "full block index");
            expect(segment.token_end - segment.token_begin == block_size,
                   "full block segment size");
        } else {
            expect(!segment.is_full_block && !segment.cacheable,
                   "remainder non-cacheable flags");
            expect(segment.block_index == -1, "remainder block index");
        }
        cursor = segment.token_end;
    }
    expect(cursor == prefix_tokens, "segment coverage");
}

void test_canonical_prefill_plan() {
    check_plan(0, 32);
    check_plan(16, 32);
    check_plan(32, 32);
    check_plan(64, 32);
    check_plan(80, 32);
    check_plan(135, 32);
    check_plan(241, 16);

    expect_throws([] { build_canonical_prefill_plan(10, 0); },
                  "zero plan block size");
    expect_throws([] { build_canonical_prefill_plan(10, -4); },
                  "negative plan block size");
    expect_throws([] { build_canonical_prefill_plan(-1, 32); },
                  "negative prefix token count");

    auto invalid = build_canonical_prefill_plan(80, 32);
    invalid.segments[1].token_begin += 1;
    expect_throws([&] { validate_canonical_prefill_plan(invalid); },
                  "coverage validation");
}

void test_short_block_prefix_bypasses_cache_admission() {
    constexpr int block_size = 64;
    const auto tokens = make_tokens(51);
    const std::string cache_namespace = "block-cache-test-b64";
    PrefixCacheManager manager(2, 2048);
    const llama_seq_id worker_seq_id = manager.worker_seq_id();

    const auto chain = build_block_hash_chain(tokens, block_size, cache_namespace);
    expect(chain.full_block_count == 0, "B64 short prefix has zero complete blocks");
    expect(!block_prefix_has_cacheable_block(static_cast<int>(tokens.size()), block_size),
           "B64 short prefix is not cache-admissible");

    for (int request = 0; request < 2; ++request) {
        manager.begin_request();
        const PrefixMatchResult lookup = manager.find_longest_block_match(
            tokens, block_size, cache_namespace);
        expect(lookup.match_type == PrefixMatchType::Miss,
               "repeated B64 short request remains an uncached miss");
        expect(lookup.matched_blocks == 0 && lookup.matched_tokens == 0,
               "B64 short miss has no matched block range");
        if (block_prefix_has_cacheable_block(static_cast<int>(tokens.size()), block_size)) {
            throw std::runtime_error("short prefix unexpectedly entered admission path");
        }
        manager.record_complete_miss();
        expect(manager.size() == 0, "short miss does not create a cache entry");
        expect(manager.cached_tokens() == 0, "short miss does not consume cache tokens");
        expect(manager.worker_seq_id() == worker_seq_id,
               "short miss does not leak or reassign a sequence id");
        manager.validate_invariants();
    }

    expect(manager.stats().complete_misses == 2,
           "both repeated short requests are counted as misses");
    expect(manager.stats().admission_rejects == 0,
           "short requests bypass admission instead of repeated rejection");
    expect(manager.stats().inserts == 0, "short requests do not record cache inserts");
    expect(manager.peak_cached_tokens() == 0, "short requests do not raise peak cache tokens");
    expect(!block_prefix_has_cacheable_block(63, block_size),
           "B64 boundary length 63 remains non-cacheable");
    expect(block_prefix_has_cacheable_block(64, block_size),
           "one complete B64 block remains cache-admissible");

    const auto full_block_tokens = make_tokens(64);
    const PrefixInsertReservation reservation = manager.reserve_entry(
        "first-cacheable-b64-prefix", full_block_tokens);
    expect(reservation.admitted, "first complete B64 block can enter admission");
    expect(reservation.cache_seq_id == 0,
           "short-prefix bypass did not consume the first cache sequence id");
    manager.rollback_insert("first-cacheable-b64-prefix");
    expect(manager.size() == 0 && manager.cached_tokens() == 0,
           "cacheable boundary reservation rolls back cleanly");
    manager.validate_invariants();
}

void test_stress_budget_and_sequence_recycling() {
    PrefixCacheManager manager(2, 192);
    const llama_seq_id worker = manager.worker_seq_id();
    bool saw_seq_zero = false;
    bool saw_seq_one = false;
    int evictions = 0;
    for (int request = 0; request < 300; ++request) {
        manager.begin_request();
        const std::string hash = "budget-" + std::to_string(request);
        const auto reservation = insert_ready(
            manager, hash, make_variant_tokens(request, 64));
        expect(reservation.admitted, "long-loop entry is admitted after LRU eviction");
        saw_seq_zero = saw_seq_zero || reservation.cache_seq_id == 0;
        saw_seq_one = saw_seq_one || reservation.cache_seq_id == 1;
        evictions += static_cast<int>(reservation.evicted_entries.size());
        manager.record_complete_miss();
        manager.validate_invariants();
        expect(manager.size() <= 2, "long-loop entry budget never exceeded");
        expect(manager.cached_tokens() <= 192, "long-loop token budget never exceeded");
        expect(manager.worker_seq_id() == worker,
               "worker sequence remains stable across cache sequence recycling");
        expect(reservation.cache_seq_id != worker,
               "cache and worker sequence IDs remain disjoint");
    }
    expect(saw_seq_zero && saw_seq_one, "both cache sequence IDs are used and recycled");
    expect(evictions == 298, "two-entry long loop has deterministic eviction count");
}

void test_stress_source_protection_promotion_and_rollback() {
    const auto source = make_variant_tokens(1, 128);
    auto partial = source;
    for (int index = 64; index < 128; ++index) partial[index] += 5000;

    PrefixCacheManager single(1, 256);
    single.begin_request();
    const auto source_reservation = insert_ready(single, "source", source);
    single.record_complete_miss();
    expect(source_reservation.admitted, "source entry is admitted");
    single.begin_request();
    const auto lookup = single.find_longest_block_match(partial, 64, "stage-5.9-test");
    expect(lookup.match_type == PrefixMatchType::PartialHit && lookup.matched_tokens == 64,
           "source-protection request finds one reusable block");
    const auto rejected = single.reserve_entry("partial", partial, lookup.matched_cache_seq_id);
    expect(!rejected.admitted, "single-entry source protection rejects promotion");
    expect(single.contains("source") && single.size() == 1,
           "rejected promotion preserves its protected source");
    single.validate_invariants();

    PrefixCacheManager double_cache(2, 256);
    double_cache.begin_request();
    insert_ready(double_cache, "source", source);
    double_cache.record_complete_miss();
    double_cache.begin_request();
    const auto promoted = double_cache.reserve_entry("partial", partial, 0);
    expect(promoted.admitted, "two-entry budget reserves partial promotion");
    expect(double_cache.cached_tokens() == 256, "promotion reservation consumes exact budget");
    double_cache.rollback_insert("partial");
    expect(double_cache.size() == 1 && double_cache.cached_tokens() == 128,
           "rollback restores entry and token budgets");
    const auto promoted_again = insert_ready(double_cache, "partial", partial, 0);
    expect(promoted_again.admitted, "promotion succeeds after rollback recovery");
    double_cache.record_partial_hit("source");
    double_cache.validate_invariants();
    expect(double_cache.size() == 2 && double_cache.cached_tokens() == 256,
           "completed promotion remains within both budgets");
}

void test_stress_eviction_removes_old_entry() {
    PrefixCacheManager manager(1, 128);
    const auto first = make_variant_tokens(10, 128);
    const auto second = make_variant_tokens(20, 128);
    manager.begin_request();
    insert_ready(manager, "first", first);
    manager.record_complete_miss();
    manager.begin_request();
    const auto second_reservation = insert_ready(manager, "second", second);
    manager.record_complete_miss();
    expect(second_reservation.evicted_entries.size() == 1,
           "single-entry churn evicts exactly one victim");
    expect(second_reservation.evicted_entries[0].prefix_hash == "first",
           "LRU eviction identity is deterministic");
    expect(!manager.contains("first") && manager.contains("second"),
           "evicted entry is removed from metadata");
    manager.begin_request();
    const auto lookup = manager.find_longest_block_match(first, 64, "stage-5.9-test");
    expect(lookup.match_type == PrefixMatchType::Miss,
           "evicted prefix cannot produce a stale hit");
    manager.validate_invariants();
}

std::vector<std::string> deterministic_stress_decisions() {
    PrefixCacheManager manager(2, 128);
    std::vector<std::string> decisions;
    decisions.reserve(500);
    for (int request = 0; request < 500; ++request) {
        const int variant = (request * 5 + 3) % 11;
        const auto tokens = make_variant_tokens(variant, 64);
        const std::string hash = "deterministic-" + std::to_string(variant);
        manager.begin_request();
        const auto lookup = manager.find_longest_block_match(
            tokens, 64, "stage-5.9-test");
        if (lookup.match_type == PrefixMatchType::FullHit) {
            manager.record_full_hit(lookup.matched_prefix_hash);
            decisions.push_back("full:" + hash + ":" +
                                std::to_string(lookup.matched_cache_seq_id));
        } else {
            const auto reservation = insert_ready(manager, hash, tokens);
            manager.record_complete_miss();
            std::string victim = reservation.evicted_entries.empty()
                ? "none" : reservation.evicted_entries[0].prefix_hash;
            decisions.push_back("miss:" + hash + ":" + victim + ":" +
                                std::to_string(reservation.cache_seq_id));
        }
        manager.validate_invariants();
    }
    return decisions;
}

void test_stress_500_decisions_are_repeatable() {
    const auto first = deterministic_stress_decisions();
    const auto second = deterministic_stress_decisions();
    expect(first.size() == 500 && second.size() == 500,
           "deterministic stress trace contains 500 decisions");
    for (size_t index = 0; index < first.size(); ++index) {
        expect(first[index] == second[index],
               "deterministic decision and eviction sequence repeats exactly");
    }
}

}  // namespace

int main() {
    try {
        test_block_hash_chain_shapes();
        test_hash_determinism_and_chaining();
        test_longest_block_prefix();
        test_canonical_prefill_plan();
        test_short_block_prefix_bypasses_cache_admission();
        test_stress_budget_and_sequence_recycling();
        test_stress_source_protection_promotion_and_rollback();
        test_stress_eviction_removes_old_entry();
        test_stress_500_decisions_are_repeatable();
        std::cout << "[block prefix components] all " << checks
                  << " deterministic checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "[block prefix components] " << error.what() << "\n";
        return 1;
    }
}
