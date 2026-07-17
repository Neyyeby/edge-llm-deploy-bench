#include "canonical_prefill_executor.h"

#include <stdexcept>

EvalStats execute_canonical_prefill(
    llama_context* context, const std::vector<llama_token>& tokens,
    int block_size, int start_token, llama_seq_id seq_id
) {
    const CanonicalPrefillPlan plan = build_canonical_prefill_plan(
        static_cast<int>(tokens.size()), block_size);
    if (start_token < 0 || start_token > plan.prefix_tokens
        || (start_token != plan.prefix_tokens && start_token % block_size != 0)) {
        throw std::runtime_error("canonical prefill start is not a block boundary");
    }
    EvalStats total;
    for (const PrefillSegment& segment : plan.segments) {
        if (segment.token_end <= start_token) continue;
        if (segment.token_begin < start_token) {
            throw std::runtime_error("canonical prefill start splits a segment");
        }
        std::vector<llama_token> part(tokens.begin() + segment.token_begin,
                                      tokens.begin() + segment.token_end);
        const EvalStats stats = eval_tokens(context, part, segment.token_begin, seq_id, false);
        total.eval_ms += stats.eval_ms;
        total.n_tokens += stats.n_tokens;
    }
    return total;
}
