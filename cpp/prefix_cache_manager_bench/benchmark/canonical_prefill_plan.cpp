#include "canonical_prefill_plan.h"

#include <cstddef>
#include <stdexcept>

bool block_prefix_has_cacheable_block(
    int prefix_tokens,
    int block_size
) {
    if (prefix_tokens < 0) {
        throw std::runtime_error("prefix_tokens must be non-negative");
    }
    if (block_size <= 0) {
        throw std::runtime_error("block_size must be positive");
    }
    return prefix_tokens / block_size > 0;
}

CanonicalPrefillPlan build_canonical_prefill_plan(
    int prefix_tokens,
    int block_size
) {
    if (prefix_tokens < 0) {
        throw std::runtime_error("prefix_tokens must be non-negative");
    }
    if (block_size <= 0) {
        throw std::runtime_error("block_size must be positive");
    }

    CanonicalPrefillPlan plan;
    plan.prefix_tokens = prefix_tokens;
    plan.block_size = block_size;
    plan.full_block_count = prefix_tokens / block_size;
    plan.remainder_tokens = prefix_tokens % block_size;
    plan.segments.reserve(static_cast<size_t>(
        plan.full_block_count + (plan.remainder_tokens > 0 ? 1 : 0)
    ));

    for (int block_index = 0; block_index < plan.full_block_count; ++block_index) {
        PrefillSegment segment;
        segment.segment_index = static_cast<int>(plan.segments.size());
        segment.token_begin = block_index * block_size;
        segment.token_end = segment.token_begin + block_size;
        segment.block_index = block_index;
        segment.is_full_block = true;
        segment.cacheable = true;
        plan.segments.push_back(segment);
    }

    if (plan.remainder_tokens > 0) {
        PrefillSegment remainder;
        remainder.segment_index = static_cast<int>(plan.segments.size());
        remainder.token_begin = plan.full_block_count * block_size;
        remainder.token_end = prefix_tokens;
        remainder.block_index = -1;
        remainder.is_full_block = false;
        remainder.cacheable = false;
        plan.segments.push_back(remainder);
    }

    validate_canonical_prefill_plan(plan);
    return plan;
}

void validate_canonical_prefill_plan(const CanonicalPrefillPlan& plan) {
    if (plan.prefix_tokens < 0) {
        throw std::runtime_error("plan prefix_tokens must be non-negative");
    }
    if (plan.block_size <= 0) {
        throw std::runtime_error("plan block_size must be positive");
    }
    if (plan.full_block_count != plan.prefix_tokens / plan.block_size
        || plan.remainder_tokens != plan.prefix_tokens % plan.block_size) {
        throw std::runtime_error("plan block metadata is inconsistent");
    }

    const int expected_segments =
        plan.full_block_count + (plan.remainder_tokens > 0 ? 1 : 0);
    if (static_cast<int>(plan.segments.size()) != expected_segments) {
        throw std::runtime_error("plan segment count is inconsistent");
    }

    int expected_begin = 0;
    for (size_t i = 0; i < plan.segments.size(); ++i) {
        const PrefillSegment& segment = plan.segments[i];
        if (segment.segment_index != static_cast<int>(i)) {
            throw std::runtime_error("segment index is not canonical");
        }
        if (segment.token_begin != expected_begin
            || segment.token_end <= segment.token_begin) {
            throw std::runtime_error("segments are not continuous and non-empty");
        }

        const int segment_tokens = segment.token_end - segment.token_begin;
        const bool expected_full_block =
            static_cast<int>(i) < plan.full_block_count;
        if (expected_full_block) {
            if (segment_tokens != plan.block_size
                || !segment.is_full_block
                || !segment.cacheable
                || segment.block_index != static_cast<int>(i)) {
                throw std::runtime_error("full block segment is invalid");
            }
        } else {
            if (segment_tokens != plan.remainder_tokens
                || segment.is_full_block
                || segment.cacheable
                || segment.block_index != -1) {
                throw std::runtime_error("remainder segment is invalid");
            }
        }
        expected_begin = segment.token_end;
    }

    if (expected_begin != plan.prefix_tokens) {
        throw std::runtime_error("segments do not cover the prefix");
    }
}
