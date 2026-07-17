#pragma once

#include "config.h"
#include "types.h"

#include <chrono>
#include <cstddef>
#include <string>
#include <vector>

class Timer {
public:
    Timer() : start_(std::chrono::steady_clock::now()) {}
    double elapsed_ms() const;

private:
    std::chrono::steady_clock::time_point start_;
};

std::string prefix_type_to_string(PrefixType type);
std::string prefix_match_type_to_string(PrefixMatchType type);
size_t common_prefix_len(const std::vector<llama_token>& a,
                         const std::vector<llama_token>& b);
double safe_div(double numerator, double denominator);
std::string csv_escape(const std::string& value);

void print_workload_summary(const Config& cfg, double model_load_ms,
                            const std::vector<PrefixWorkloadItem>& prefixes,
                            const std::vector<QueryWorkloadItem>& queries,
                            const std::vector<RequestWorkloadItem>& requests);
void print_request_result(int step, const PrefixWorkloadItem& prefix,
                          const QueryWorkloadItem& query,
                          const RunResult& baseline,
                          const CachedRequestResult& cached, bool match);
void append_csv_request(const Config& cfg, const CacheBudgetPlan& budget_plan,
                        int step, const PrefixWorkloadItem& prefix,
                        const QueryWorkloadItem& query,
                        const RunResult& baseline,
                        const CachedRequestResult& cached, bool match);
void append_performance_csv_request(
    const Config& cfg, int step, const PrefixWorkloadItem& prefix,
    const QueryWorkloadItem& query, const RunResult* direct,
    const CachedRequestResult* cached, double total_request_ms,
    int segment_count, bool structural_match);
void print_final_summary_begin(const PrefixCacheStats& stats,
                               int64_t max_cache_tokens,
                               int64_t cached_tokens);
void print_final_summary_end();
