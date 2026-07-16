#include "prefix_cache_manager.h"

int common_prefix_length(
    const std::vector<llama_token>& lhs,
    const std::vector<llama_token>& rhs
) {
    const size_t limit = std::min(lhs.size(), rhs.size());
    size_t matched = 0;

    while (
        matched < limit
        && lhs[matched] == rhs[matched]
    ) {
        ++matched;
    }

    return static_cast<int>(matched);
}
