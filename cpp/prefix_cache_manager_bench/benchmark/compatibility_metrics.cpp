#include "compatibility_metrics.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

LogitProfile profile_logits(const std::vector<float>& logits) {
    if (logits.size() < 5 || !logits_are_finite(logits)) {
        throw std::runtime_error("invalid logits for compatibility profile");
    }
    std::vector<int> ids(logits.size());
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int>(i);
    std::partial_sort(ids.begin(), ids.begin() + 5, ids.end(),
        [&](int a, int b) { return logits[a] > logits[b]; });
    LogitProfile out;
    out.top5.assign(ids.begin(), ids.begin() + 5);
    out.top1 = ids[0]; out.top2 = ids[1];
    out.top1_logit = logits[out.top1]; out.top2_logit = logits[out.top2];
    out.margin = out.top1_logit - out.top2_logit;
    return out;
}

CompatibilityComparison compare_compatibility(
    const std::vector<llama_token>& lhs_tokens, const std::vector<float>& lhs_logits,
    const std::vector<llama_token>& rhs_tokens, const std::vector<float>& rhs_logits) {
    if (lhs_logits.size() != rhs_logits.size() || lhs_logits.empty()) {
        throw std::runtime_error("incompatible logits vectors");
    }
    CompatibilityComparison out;
    out.sequence_match = lhs_tokens == rhs_tokens;
    out.length_equal = lhs_tokens.size() == rhs_tokens.size();
    out.first_token_match = !lhs_tokens.empty() && !rhs_tokens.empty()
        && lhs_tokens.front() == rhs_tokens.front();
    const size_t limit = std::min(lhs_tokens.size(), rhs_tokens.size());
    while (static_cast<size_t>(out.common_prefix_tokens) < limit
        && lhs_tokens[out.common_prefix_tokens] == rhs_tokens[out.common_prefix_tokens]) {
        ++out.common_prefix_tokens;
    }
    out.common_prefix_ratio = limit ? static_cast<double>(out.common_prefix_tokens) / limit : 1.0;
    double sum = 0.0;
    for (size_t i = 0; i < lhs_logits.size(); ++i) {
        const double diff = std::abs(static_cast<double>(lhs_logits[i]) - rhs_logits[i]);
        sum += diff;
        if (diff > out.max_abs_logit_diff) {
            out.max_abs_logit_diff = diff; out.max_diff_token_id = static_cast<int>(i);
        }
    }
    out.mean_abs_logit_diff = sum / lhs_logits.size();
    const auto lp = profile_logits(lhs_logits); const auto rp = profile_logits(rhs_logits);
    for (int token : lp.top5) if (std::find(rp.top5.begin(), rp.top5.end(), token) != rp.top5.end()) ++out.top5_overlap;
    return out;
}

bool logits_are_finite(const std::vector<float>& logits) {
    return !logits.empty() && std::all_of(logits.begin(), logits.end(),
        [](float value) { return std::isfinite(value); });
}
