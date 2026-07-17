#pragma once

#include "types.h"
#include "block_prefix_index.h"

#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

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
    bool has_block_metadata = false;
    int block_size = 0;
    std::string cache_namespace;
    BlockHashChain block_chain;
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
    int matched_blocks = 0;
    int request_full_blocks = 0;
    int request_remainder_tokens = 0;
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
);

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

    void validate_invariants() const {
        if (static_cast<int>(entries_.size()) > max_cache_entries_) {
            throw std::runtime_error("cache entry count exceeds limit");
        }
        if (cached_tokens_ < 0 || cached_tokens_ > max_cache_tokens_) {
            throw std::runtime_error("cached token occupancy is out of range");
        }

        int64_t token_sum = 0;
        std::unordered_set<llama_seq_id> active_seq_ids;

        for (const auto& item : entries_) {
            const PrefixCacheEntry& entry = item.second;
            token_sum += static_cast<int64_t>(entry.prefix_len);

            if (entry.cache_seq_id < 0
                || entry.cache_seq_id >= max_cache_entries_) {
                throw std::runtime_error("cache entry has invalid sequence id");
            }
            if (!active_seq_ids.insert(entry.cache_seq_id).second) {
                throw std::runtime_error("cache sequence id is assigned twice");
            }
            if (entry.ready && entry.cache_pos_max < 0) {
                throw std::runtime_error("ready cache entry has invalid position");
            }
        }

        if (token_sum != cached_tokens_) {
            throw std::runtime_error("cached token occupancy mismatch");
        }

        std::unordered_set<llama_seq_id> free_seq_ids;
        for (llama_seq_id seq_id : free_cache_seq_ids_) {
            if (seq_id < 0 || seq_id >= max_cache_entries_) {
                throw std::runtime_error("free cache sequence id is invalid");
            }
            if (active_seq_ids.find(seq_id) != active_seq_ids.end()) {
                throw std::runtime_error("free sequence id is still active");
            }
            if (!free_seq_ids.insert(seq_id).second) {
                throw std::runtime_error("free cache sequence id is duplicated");
            }
        }

        if (active_seq_ids.size() + free_seq_ids.size()
            != static_cast<size_t>(max_cache_entries_)) {
            throw std::runtime_error("cache sequence id pool is incomplete");
        }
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

    PrefixMatchResult find_longest_block_match(
        const std::vector<llama_token>& request_tokens,
        int block_size,
        const std::string& cache_namespace
    ) const {
        PrefixMatchResult result;
        result.requested_prefix_tokens = static_cast<int>(request_tokens.size());
        const BlockHashChain request_chain = build_block_hash_chain(
            request_tokens, block_size, cache_namespace);
        result.request_full_blocks = request_chain.full_block_count;
        result.request_remainder_tokens = request_chain.remainder_tokens;
        const PrefixCacheEntry* best = nullptr;
        BlockPrefixMatch best_match;
        for (const auto& item : entries_) {
            const PrefixCacheEntry& entry = item.second;
            if (!entry.ready || !entry.has_block_metadata
                || entry.block_size != block_size
                || entry.cache_namespace != cache_namespace) continue;
            const BlockPrefixMatch match = longest_common_block_prefix(
                request_chain, request_tokens, entry.block_chain, entry.prefix_tokens);
            if (match.matched_blocks > best_match.matched_blocks
                || (match.matched_blocks == best_match.matched_blocks
                    && match.matched_blocks > 0 && best
                    && (entry.last_used_step > best->last_used_step
                        || (entry.last_used_step == best->last_used_step
                            && entry.cache_seq_id < best->cache_seq_id)))) {
                best = &entry;
                best_match = match;
            }
        }
        if (!best || best_match.matched_blocks == 0) return result;
        result.matched_prefix_hash = best->prefix_hash;
        result.matched_cache_seq_id = best->cache_seq_id;
        result.matched_blocks = best_match.matched_blocks;
        result.matched_tokens = best_match.matched_tokens;
        result.reuse_ratio = static_cast<double>(result.matched_tokens) / request_tokens.size();
        if (best->prefix_tokens == request_tokens) {
            result.match_type = PrefixMatchType::FullHit;
            result.matched_tokens = static_cast<int>(request_tokens.size());
        } else {
            result.match_type = PrefixMatchType::PartialHit;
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

    void record_block_match(int blocks, int tokens) {
        stats_.total_matched_blocks += blocks;
        stats_.total_block_aligned_matched_tokens += tokens;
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

    void set_block_metadata(
        const std::string& prefix_hash, int block_size,
        const std::string& cache_namespace
    ) {
        auto it = entries_.find(prefix_hash);
        if (it == entries_.end() || !it->second.ready) {
            throw std::runtime_error("block metadata requires a ready entry");
        }
        PrefixCacheEntry& entry = it->second;
        entry.block_size = block_size;
        entry.cache_namespace = cache_namespace;
        entry.block_chain = build_block_hash_chain(
            entry.prefix_tokens, block_size, cache_namespace);
        entry.has_block_metadata = true;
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
