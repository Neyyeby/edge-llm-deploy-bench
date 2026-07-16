#pragma once

#include "config.h"
#include "types.h"

#include <functional>
#include <string>
#include <vector>

using WorkloadTokenizer = std::function<
    std::vector<llama_token>(const std::string&, bool)
>;

SemanticWorkload load_workload(
    const Config& cfg,
    const WorkloadTokenizer& tokenize_text
);
