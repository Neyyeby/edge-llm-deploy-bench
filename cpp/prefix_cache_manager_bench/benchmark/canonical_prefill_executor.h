#pragma once

#include "canonical_prefill_plan.h"
#include "llama_runtime_adapter.h"

EvalStats execute_canonical_prefill(
    llama_context* context, const std::vector<llama_token>& tokens,
    int block_size, int start_token, llama_seq_id seq_id);
