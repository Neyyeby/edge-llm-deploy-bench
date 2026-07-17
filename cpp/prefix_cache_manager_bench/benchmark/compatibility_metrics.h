#pragma once

#include "llama.h"

#include <vector>

struct LogitProfile {
    int top1 = -1;
    int top2 = -1;
    double top1_logit = 0.0;
    double top2_logit = 0.0;
    double margin = 0.0;
    std::vector<int> top5;
};

struct CompatibilityComparison {
    bool first_token_match = false;
    bool sequence_match = false;
    bool length_equal = false;
    int common_prefix_tokens = 0;
    double common_prefix_ratio = 0.0;
    double max_abs_logit_diff = 0.0;
    double mean_abs_logit_diff = 0.0;
    int max_diff_token_id = -1;
    int top5_overlap = 0;
};

LogitProfile profile_logits(const std::vector<float>& logits);
CompatibilityComparison compare_compatibility(
    const std::vector<llama_token>& lhs_tokens,
    const std::vector<float>& lhs_logits,
    const std::vector<llama_token>& rhs_tokens,
    const std::vector<float>& rhs_logits);
bool logits_are_finite(const std::vector<float>& logits);
