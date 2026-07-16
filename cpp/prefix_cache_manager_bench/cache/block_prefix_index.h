#pragma once

#include "llama.h"

#include <cstdint>
#include <string>
#include <vector>

struct BlockDescriptor {
    int block_index = -1;
    int token_begin = 0;
    int token_end = 0;
    uint64_t parent_hash = 0;
    uint64_t block_hash = 0;
};

struct BlockHashChain {
    int block_size = 0;
    int full_block_count = 0;
    int remainder_tokens = 0;
    std::string cache_namespace;
    std::vector<BlockDescriptor> blocks;
};

struct BlockPrefixMatch {
    int matched_blocks = 0;
    int matched_tokens = 0;
};

BlockHashChain build_block_hash_chain(
    const std::vector<llama_token>& tokens,
    int block_size,
    const std::string& cache_namespace
);

BlockPrefixMatch longest_common_block_prefix(
    const BlockHashChain& request_chain,
    const std::vector<llama_token>& request_tokens,
    const BlockHashChain& cached_chain,
    const std::vector<llama_token>& cached_tokens
);
