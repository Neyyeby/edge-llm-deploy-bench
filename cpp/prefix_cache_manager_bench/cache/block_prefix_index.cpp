#include "block_prefix_index.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace {

constexpr uint64_t kFnvOffsetBasis = 14695981039346656037ULL;
constexpr uint64_t kFnvPrime = 1099511628211ULL;
constexpr uint64_t kRootParentHash = 0x9ae16a3b2f90404fULL;

void hash_byte(uint64_t& hash, uint8_t byte) {
    hash ^= byte;
    hash *= kFnvPrime;
}

void hash_u32(uint64_t& hash, uint32_t value) {
    for (int shift = 0; shift < 32; shift += 8) {
        hash_byte(hash, static_cast<uint8_t>((value >> shift) & 0xffU));
    }
}

void hash_u64(uint64_t& hash, uint64_t value) {
    for (int shift = 0; shift < 64; shift += 8) {
        hash_byte(hash, static_cast<uint8_t>((value >> shift) & 0xffULL));
    }
}

void hash_string(uint64_t& hash, const std::string& value) {
    hash_u64(hash, static_cast<uint64_t>(value.size()));
    for (unsigned char byte : value) {
        hash_byte(hash, byte);
    }
}

uint64_t hash_block(
    const std::vector<llama_token>& tokens,
    int begin,
    int end,
    int block_size,
    const std::string& cache_namespace,
    uint64_t parent_hash
) {
    uint64_t hash = kFnvOffsetBasis;
    hash_string(hash, cache_namespace);
    hash_u32(hash, static_cast<uint32_t>(block_size));
    hash_u64(hash, parent_hash);

    for (int i = begin; i < end; ++i) {
        hash_u32(hash, static_cast<uint32_t>(tokens[static_cast<size_t>(i)]));
    }

    hash_u32(hash, static_cast<uint32_t>(end - begin));
    return hash;
}

bool block_tokens_equal(
    const BlockDescriptor& request_block,
    const std::vector<llama_token>& request_tokens,
    const BlockDescriptor& cached_block,
    const std::vector<llama_token>& cached_tokens
) {
    const int request_count = request_block.token_end - request_block.token_begin;
    const int cached_count = cached_block.token_end - cached_block.token_begin;

    if (request_count <= 0 || request_count != cached_count) {
        return false;
    }
    if (request_block.token_begin < 0 || cached_block.token_begin < 0) {
        return false;
    }
    if (request_block.token_end > static_cast<int>(request_tokens.size())
        || cached_block.token_end > static_cast<int>(cached_tokens.size())) {
        return false;
    }

    for (int i = 0; i < request_count; ++i) {
        if (request_tokens[static_cast<size_t>(request_block.token_begin + i)]
            != cached_tokens[static_cast<size_t>(cached_block.token_begin + i)]) {
            return false;
        }
    }
    return true;
}

}  // namespace

BlockHashChain build_block_hash_chain(
    const std::vector<llama_token>& tokens,
    int block_size,
    const std::string& cache_namespace
) {
    if (block_size <= 0) {
        throw std::runtime_error("block_size must be positive");
    }

    BlockHashChain chain;
    chain.block_size = block_size;
    chain.full_block_count = static_cast<int>(tokens.size()) / block_size;
    chain.remainder_tokens = static_cast<int>(tokens.size()) % block_size;
    chain.cache_namespace = cache_namespace;
    chain.blocks.reserve(static_cast<size_t>(chain.full_block_count));

    uint64_t parent_hash = kRootParentHash;
    for (int block_index = 0; block_index < chain.full_block_count; ++block_index) {
        BlockDescriptor block;
        block.block_index = block_index;
        block.token_begin = block_index * block_size;
        block.token_end = block.token_begin + block_size;
        block.parent_hash = parent_hash;
        block.block_hash = hash_block(
            tokens,
            block.token_begin,
            block.token_end,
            block_size,
            cache_namespace,
            parent_hash
        );
        parent_hash = block.block_hash;
        chain.blocks.push_back(block);
    }

    return chain;
}

BlockPrefixMatch longest_common_block_prefix(
    const BlockHashChain& request_chain,
    const std::vector<llama_token>& request_tokens,
    const BlockHashChain& cached_chain,
    const std::vector<llama_token>& cached_tokens
) {
    BlockPrefixMatch match;

    if (request_chain.block_size <= 0
        || request_chain.block_size != cached_chain.block_size
        || request_chain.cache_namespace != cached_chain.cache_namespace) {
        return match;
    }

    const int comparable_blocks = std::min(
        std::min(request_chain.full_block_count, cached_chain.full_block_count),
        static_cast<int>(std::min(request_chain.blocks.size(), cached_chain.blocks.size()))
    );

    for (int i = 0; i < comparable_blocks; ++i) {
        const BlockDescriptor& request_block =
            request_chain.blocks[static_cast<size_t>(i)];
        const BlockDescriptor& cached_block =
            cached_chain.blocks[static_cast<size_t>(i)];

        if (request_block.block_index != i
            || cached_block.block_index != i
            || request_block.block_hash != cached_block.block_hash
            || !block_tokens_equal(
                request_block,
                request_tokens,
                cached_block,
                cached_tokens
            )) {
            break;
        }

        ++match.matched_blocks;
    }

    match.matched_tokens = match.matched_blocks * request_chain.block_size;
    return match;
}
