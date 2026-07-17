#pragma once

#include <vector>

struct PrefillSegment {
    int segment_index = -1;
    int token_begin = 0;
    int token_end = 0;
    int block_index = -1;
    bool is_full_block = false;
    bool cacheable = false;
};

struct CanonicalPrefillPlan {
    int prefix_tokens = 0;
    int block_size = 0;
    int full_block_count = 0;
    int remainder_tokens = 0;
    std::vector<PrefillSegment> segments;
};

CanonicalPrefillPlan build_canonical_prefill_plan(
    int prefix_tokens,
    int block_size
);

bool block_prefix_has_cacheable_block(
    int prefix_tokens,
    int block_size
);

void validate_canonical_prefill_plan(const CanonicalPrefillPlan& plan);
