#!/usr/bin/env python3

import argparse
import csv
import math
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence


# ============================================================
# Project paths
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SUMMARY_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "prefix_cache_manager"
    / "summary"
)


# ============================================================
# Command-line arguments
# ============================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Summarize PrefixCacheManager benchmark results, "
            "including token-aware cache metrics and "
            "PrefixType semantic statistics."
        )
    )

    parser.add_argument(
        "--csv",
        required=True,
        help="Input per-request benchmark CSV.",
    )

    parser.add_argument(
        "--summary-dir",
        default=str(DEFAULT_SUMMARY_DIR),
        help="Directory used to store summary files.",
    )

    parser.add_argument(
        "--timestamp",
        default="",
        help=(
            "Run timestamp used in output filenames. "
            "If omitted, infer it from the CSV parent directory."
        ),
    )

    return parser.parse_args()


# ============================================================
# Basic parsing and statistics helpers
# ============================================================

def to_float(row: Dict[str, str], key: str) -> float:
    """
    Read a floating-point value from one CSV row.

    Missing or empty fields are treated as zero so the summarizer
    remains compatible with partially extended CSV formats.
    """
    value = row.get(key, "")

    if value == "":
        return 0.0

    return float(value)


def to_int(row: Dict[str, str], key: str) -> int:
    """
    Read an integer value from one CSV row.

    int(float(...)) also supports CSV values such as "1.0".
    """
    value = row.get(key, "")

    if value == "":
        return 0

    return int(float(value))


def mean(values: Sequence[float]) -> float:
    if not values:
        return 0.0

    return sum(values) / len(values)


def safe_ratio(
    numerator: float,
    denominator: float,
) -> float:
    """
    Safe division helper.

    Returning zero is more useful than raising ZeroDivisionError
    for groups with no hits, misses, or fallback requests.
    """
    if denominator <= 0.0:
        return 0.0

    return numerator / denominator


def overhead_pct(
    actual_values: Sequence[float],
    baseline_values: Sequence[float],
) -> float:
    """
    Calculate latency overhead relative to baseline.

    Result:
        > 0: actual path is slower than baseline
        < 0: actual path is faster than baseline
        = 0: no samples or equal total latency
    """
    if not actual_values or not baseline_values:
        return 0.0

    baseline_total = sum(baseline_values)

    if baseline_total <= 0.0:
        return 0.0

    return (
        sum(actual_values) / baseline_total
        - 1.0
    ) * 100.0


def percentile(
    values: Sequence[float],
    q: float,
) -> float:
    """
    Calculate percentile using linear interpolation.

    q=0.50 means P50.
    q=0.95 means P95.
    """
    if not values:
        return 0.0

    ordered = sorted(values)

    if len(ordered) == 1:
        return ordered[0]

    position = (len(ordered) - 1) * q

    lower = math.floor(position)
    upper = math.ceil(position)

    if lower == upper:
        return ordered[lower]

    weight = position - lower

    return (
        ordered[lower] * (1.0 - weight)
        + ordered[upper] * weight
    )


def infer_timestamp(csv_path: Path) -> str:
    """
    Infer timestamp from a path such as:

    outputs/prefix_cache_manager/runs/20260713_123909/
        prefix_cache_manager_benchmark.csv
    """
    parent_name = csv_path.parent.name

    if parent_name.startswith("20"):
        return parent_name

    return "latest"


# ============================================================
# CSV loading
# ============================================================

def load_rows(
    csv_path: Path,
) -> List[Dict[str, str]]:
    with csv_path.open(
        newline="",
        encoding="utf-8",
    ) as file:
        reader = csv.DictReader(file)
        rows = list(reader)

    if not rows:
        raise RuntimeError(
            f"empty benchmark CSV: {csv_path}"
        )

    required_fields = {
        "case_name",
        "repeat_id",
        "max_cache_entries",
        "effective_max_cache_tokens",
        "hit",
        "miss",
        "baseline_ttft_ms",
        "cached_ttft_ms",
        "match",
    }

    actual_fields = set(
        reader.fieldnames or []
    )

    missing_fields = (
        required_fields - actual_fields
    )

    if missing_fields:
        raise RuntimeError(
            "benchmark CSV is missing required fields: "
            + ", ".join(
                sorted(missing_fields)
            )
        )

    return rows


# ============================================================
# Overall case-level summary
# ============================================================

def summarize_group(
    case_name: str,
    max_entries: str,
    max_cache_tokens: str,
    rows: List[Dict[str, str]],
) -> Dict[str, object]:
    hit_rows = [
        row
        for row in rows
        if to_int(row, "hit") == 1
    ]

    miss_rows = [
        row
        for row in rows
        if to_int(row, "miss") == 1
    ]

    admitted_miss_rows = [
        row
        for row in miss_rows
        if to_int(row, "admitted") == 1
    ]

    rejected_rows = [
        row
        for row in rows
        if to_int(
            row,
            "admission_rejected",
        ) == 1
    ]

    fallback_rows = [
        row
        for row in rows
        if to_int(
            row,
            "fallback_to_uncached",
        ) == 1
    ]

    baseline_ttft = [
        to_float(
            row,
            "baseline_ttft_ms",
        )
        for row in rows
    ]

    cached_ttft = [
        to_float(
            row,
            "cached_ttft_ms",
        )
        for row in rows
    ]

    hit_baseline_ttft = [
        to_float(
            row,
            "baseline_ttft_ms",
        )
        for row in hit_rows
    ]

    hit_cached_ttft = [
        to_float(
            row,
            "cached_ttft_ms",
        )
        for row in hit_rows
    ]

    miss_baseline_ttft = [
        to_float(
            row,
            "baseline_ttft_ms",
        )
        for row in miss_rows
    ]

    miss_cached_ttft = [
        to_float(
            row,
            "cached_ttft_ms",
        )
        for row in miss_rows
    ]

    fallback_baseline_ttft = [
        to_float(
            row,
            "baseline_ttft_ms",
        )
        for row in fallback_rows
    ]

    fallback_cached_ttft = [
        to_float(
            row,
            "cached_ttft_ms",
        )
        for row in fallback_rows
    ]

    requests = len(rows)
    hits = len(hit_rows)
    misses = len(miss_rows)

    evictions = sum(
        to_int(
            row,
            "evicted_count",
        )
        for row in rows
    )

    evicted_tokens = sum(
        to_int(
            row,
            "evicted_tokens",
        )
        for row in rows
    )

    admission_rejects = len(
        rejected_rows
    )

    fallback_requests = len(
        fallback_rows
    )

    all_match = all(
        to_int(row, "match") == 1
        for row in rows
    )

    total_baseline_ttft = sum(
        baseline_ttft
    )

    total_cached_ttft = sum(
        cached_ttft
    )

    # Workload-level speedup is based on total latency,
    # not mean(per-request speedup).
    workload_ttft_speedup = safe_ratio(
        total_baseline_ttft,
        total_cached_ttft,
    )

    overall_ttft_reduction_pct = (
        1.0
        - safe_ratio(
            total_cached_ttft,
            total_baseline_ttft,
        )
    ) * 100.0

    hit_ttft_speedup = safe_ratio(
        sum(hit_baseline_ttft),
        sum(hit_cached_ttft),
    )

    effective_budget = int(
        float(max_cache_tokens)
    )

    peak_cached_tokens = max(
        (
            to_int(
                row,
                "peak_cached_tokens",
            )
            for row in rows
        ),
        default=0,
    )

    avg_cached_tokens_after = mean([
        to_float(
            row,
            "cached_tokens_after",
        )
        for row in rows
    ])

    peak_budget_utilization = safe_ratio(
        peak_cached_tokens,
        effective_budget,
    )

    avg_budget_utilization = mean([
        to_float(
            row,
            "cache_budget_utilization",
        )
        for row in rows
    ])

    return {
        "case_name": case_name,
        "max_cache_entries": int(
            float(max_entries)
        ),
        "effective_max_cache_tokens": (
            effective_budget
        ),

        "requests": requests,
        "hits": hits,
        "misses": misses,
        "hit_rate": safe_ratio(
            hits,
            requests,
        ),

        "evictions": evictions,
        "eviction_rate": safe_ratio(
            evictions,
            requests,
        ),

        "evicted_tokens": evicted_tokens,
        "avg_evicted_tokens_per_request": (
            safe_ratio(
                evicted_tokens,
                requests,
            )
        ),

        "admitted_misses": len(
            admitted_miss_rows
        ),

        "admission_rejects": (
            admission_rejects
        ),
        "admission_reject_rate": (
            safe_ratio(
                admission_rejects,
                requests,
            )
        ),

        "fallback_requests": (
            fallback_requests
        ),
        "fallback_rate": safe_ratio(
            fallback_requests,
            requests,
        ),

        "peak_cached_tokens": (
            peak_cached_tokens
        ),
        "avg_cached_tokens_after": (
            avg_cached_tokens_after
        ),
        "peak_budget_utilization": (
            peak_budget_utilization
        ),
        "avg_budget_utilization": (
            avg_budget_utilization
        ),

        "all_match": (
            1 if all_match else 0
        ),

        "avg_baseline_ttft_ms": mean(
            baseline_ttft
        ),
        "avg_cached_ttft_ms": mean(
            cached_ttft
        ),

        "workload_ttft_speedup": (
            workload_ttft_speedup
        ),
        "overall_ttft_reduction_pct": (
            overall_ttft_reduction_pct
        ),

        "hit_avg_baseline_ttft_ms": mean(
            hit_baseline_ttft
        ),
        "hit_avg_cached_ttft_ms": mean(
            hit_cached_ttft
        ),
        "hit_ttft_speedup": (
            hit_ttft_speedup
        ),

        "miss_avg_baseline_ttft_ms": mean(
            miss_baseline_ttft
        ),
        "miss_avg_cached_ttft_ms": mean(
            miss_cached_ttft
        ),
        "miss_overhead_pct": overhead_pct(
            miss_cached_ttft,
            miss_baseline_ttft,
        ),

        "fallback_avg_baseline_ttft_ms": (
            mean(
                fallback_baseline_ttft
            )
        ),
        "fallback_avg_cached_ttft_ms": (
            mean(
                fallback_cached_ttft
            )
        ),
        "fallback_overhead_pct": (
            overhead_pct(
                fallback_cached_ttft,
                fallback_baseline_ttft,
            )
        ),

        "cached_ttft_p50_ms": percentile(
            cached_ttft,
            0.50,
        ),
        "cached_ttft_p95_ms": percentile(
            cached_ttft,
            0.95,
        ),
    }


def build_summary_rows(
    rows: List[Dict[str, str]],
) -> List[Dict[str, object]]:
    groups = defaultdict(list)

    for row in rows:
        key = (
            row["case_name"],
            row["max_cache_entries"],
            row[
                "effective_max_cache_tokens"
            ],
        )

        groups[key].append(row)

    summary_rows = []

    for (
        case_name,
        max_entries,
        max_cache_tokens,
    ), group_rows in sorted(
        groups.items(),
        key=lambda item: (
            int(float(item[0][1])),
            int(float(item[0][2])),
            item[0][0],
        ),
    ):
        summary_rows.append(
            summarize_group(
                case_name,
                max_entries,
                max_cache_tokens,
                group_rows,
            )
        )

    return summary_rows


# ============================================================
# PrefixType semantic summary
# ============================================================

def summarize_prefix_type_group(
    case_name: str,
    max_entries: str,
    max_cache_tokens: str,
    prefix_type: str,
    rows: List[Dict[str, str]],
) -> Dict[str, object]:
    hit_rows = [
        row
        for row in rows
        if to_int(row, "hit") == 1
    ]

    miss_rows = [
        row
        for row in rows
        if to_int(row, "miss") == 1
    ]

    baseline_ttft = [
        to_float(
            row,
            "baseline_ttft_ms",
        )
        for row in rows
    ]

    cached_ttft = [
        to_float(
            row,
            "cached_ttft_ms",
        )
        for row in rows
    ]

    hit_baseline_ttft = [
        to_float(
            row,
            "baseline_ttft_ms",
        )
        for row in hit_rows
    ]

    hit_cached_ttft = [
        to_float(
            row,
            "cached_ttft_ms",
        )
        for row in hit_rows
    ]

    miss_baseline_ttft = [
        to_float(
            row,
            "baseline_ttft_ms",
        )
        for row in miss_rows
    ]

    miss_cached_ttft = [
        to_float(
            row,
            "cached_ttft_ms",
        )
        for row in miss_rows
    ]

    requests = len(rows)
    hits = len(hit_rows)
    misses = len(miss_rows)

    unique_prefixes = {
        row.get("prefix_name", "")
        for row in rows
        if row.get("prefix_name", "")
    }

    unique_queries = {
        row.get("query_name", "")
        for row in rows
        if row.get("query_name", "")
    }

    # Each repeat creates a fresh context and manager.
    # Therefore, the first access to each unique prefix in each
    # repeat is a compulsory cold miss.
    repeat_prefixes = defaultdict(set)

    for row in rows:
        repeat_id = row.get(
            "repeat_id",
            "0",
        )

        prefix_name = row.get(
            "prefix_name",
            "",
        )

        if prefix_name:
            repeat_prefixes[
                repeat_id
            ].add(prefix_name)

    compulsory_misses = sum(
        len(prefixes)
        for prefixes
        in repeat_prefixes.values()
    )

    theoretical_max_hits = max(
        requests - compulsory_misses,
        0,
    )

    cold_start_max_hit_rate = safe_ratio(
        theoretical_max_hits,
        requests,
    )

    # How many theoretically reusable requests actually hit.
    hit_efficiency = safe_ratio(
        hits,
        theoretical_max_hits,
    )

    total_baseline_ttft = sum(
        baseline_ttft
    )

    total_cached_ttft = sum(
        cached_ttft
    )

    workload_ttft_speedup = safe_ratio(
        total_baseline_ttft,
        total_cached_ttft,
    )

    overall_ttft_reduction_pct = (
        1.0
        - safe_ratio(
            total_cached_ttft,
            total_baseline_ttft,
        )
    ) * 100.0

    hit_ttft_speedup = safe_ratio(
        sum(hit_baseline_ttft),
        sum(hit_cached_ttft),
    )

    all_match = all(
        to_int(row, "match") == 1
        for row in rows
    )

    return {
        "case_name": case_name,
        "max_cache_entries": int(
            float(max_entries)
        ),
        "effective_max_cache_tokens": int(
            float(max_cache_tokens)
        ),

        "prefix_type": prefix_type,

        "requests": requests,
        "repeats": len(
            repeat_prefixes
        ),

        "unique_prefixes": len(
            unique_prefixes
        ),
        "unique_queries": len(
            unique_queries
        ),

        "avg_prefix_tokens": mean([
            to_float(
                row,
                "prefix_len",
            )
            for row in rows
        ]),

        "compulsory_misses": (
            compulsory_misses
        ),
        "theoretical_max_hits": (
            theoretical_max_hits
        ),
        "cold_start_max_hit_rate": (
            cold_start_max_hit_rate
        ),

        "hits": hits,
        "misses": misses,
        "hit_rate": safe_ratio(
            hits,
            requests,
        ),
        "hit_efficiency": (
            hit_efficiency
        ),

        # This means requests of this type triggered eviction.
        # It does not identify the victim's PrefixType.
        "triggered_evictions": sum(
            to_int(
                row,
                "evicted_count",
            )
            for row in rows
        ),

        "triggered_evicted_tokens": sum(
            to_int(
                row,
                "evicted_tokens",
            )
            for row in rows
        ),

        "admission_rejects": sum(
            to_int(
                row,
                "admission_rejected",
            )
            for row in rows
        ),

        "fallback_requests": sum(
            to_int(
                row,
                "fallback_to_uncached",
            )
            for row in rows
        ),

        "avg_baseline_ttft_ms": mean(
            baseline_ttft
        ),
        "avg_cached_ttft_ms": mean(
            cached_ttft
        ),

        "workload_ttft_speedup": (
            workload_ttft_speedup
        ),
        "overall_ttft_reduction_pct": (
            overall_ttft_reduction_pct
        ),

        "hit_avg_baseline_ttft_ms": mean(
            hit_baseline_ttft
        ),
        "hit_avg_cached_ttft_ms": mean(
            hit_cached_ttft
        ),
        "hit_ttft_speedup": (
            hit_ttft_speedup
        ),

        "miss_avg_baseline_ttft_ms": mean(
            miss_baseline_ttft
        ),
        "miss_avg_cached_ttft_ms": mean(
            miss_cached_ttft
        ),
        "miss_overhead_pct": overhead_pct(
            miss_cached_ttft,
            miss_baseline_ttft,
        ),

        "cached_ttft_p50_ms": percentile(
            cached_ttft,
            0.50,
        ),
        "cached_ttft_p95_ms": percentile(
            cached_ttft,
            0.95,
        ),

        "all_match": (
            1 if all_match else 0
        ),
    }


def build_prefix_type_summary_rows(
    rows: List[Dict[str, str]],
) -> List[Dict[str, object]]:
    groups = defaultdict(list)

    for row in rows:
        prefix_type = (
            row.get("prefix_type", "")
            or "unknown"
        )

        key = (
            row["case_name"],
            row["max_cache_entries"],
            row[
                "effective_max_cache_tokens"
            ],
            prefix_type,
        )

        groups[key].append(row)

    summary_rows = []

    for (
        case_name,
        max_entries,
        max_cache_tokens,
        prefix_type,
    ), group_rows in sorted(
        groups.items(),
        key=lambda item: (
            int(float(item[0][1])),
            int(float(item[0][2])),
            item[0][3],
            item[0][0],
        ),
    ):
        summary_rows.append(
            summarize_prefix_type_group(
                case_name,
                max_entries,
                max_cache_tokens,
                prefix_type,
                group_rows,
            )
        )

    return summary_rows


# ============================================================
# Output writers
# ============================================================

def write_summary_csv(
    summary_rows: List[Dict[str, object]],
    output_path: Path,
) -> None:
    if not summary_rows:
        raise RuntimeError(
            "no summary rows to write"
        )

    fieldnames = list(
        summary_rows[0].keys()
    )

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(summary_rows)


def write_summary_markdown(
    summary_rows: List[Dict[str, object]],
    prefix_type_rows: List[
        Dict[str, object]
    ],
    output_path: Path,
    raw_csv: Path,
) -> None:
    lines = []

    lines.append(
        "# PrefixCacheManager Benchmark Summary"
    )
    lines.append("")

    lines.append(
        f"- Raw CSV: `{raw_csv}`"
    )
    lines.append(
        f"- Case groups: `{len(summary_rows)}`"
    )
    lines.append(
        f"- PrefixType groups: `{len(prefix_type_rows)}`"
    )
    lines.append("")

    # --------------------------------------------------------
    # Overall performance
    # --------------------------------------------------------

    lines.append(
        "## Workload-Level Performance"
    )
    lines.append("")

    lines.append(
        "| Entries | Token Budget | Requests | "
        "Hit Rate | Evictions | Reject Rate | "
        "Baseline TTFT | Cached TTFT | "
        "Workload Speedup | TTFT Reduction | Match |"
    )

    lines.append(
        "|---:|---:|---:|---:|---:|---:|"
        "---:|---:|---:|---:|---:|"
    )

    for row in summary_rows:
        lines.append(
            "| "
            f"{row['max_cache_entries']} | "
            f"{row['effective_max_cache_tokens']} | "
            f"{row['requests']} | "
            f"{row['hit_rate']:.4f} | "
            f"{row['evictions']} | "
            f"{row['admission_reject_rate']:.4f} | "
            f"{row['avg_baseline_ttft_ms']:.4f} | "
            f"{row['avg_cached_ttft_ms']:.4f} | "
            f"{row['workload_ttft_speedup']:.4f}x | "
            f"{row['overall_ttft_reduction_pct']:.2f}% | "
            f"{row['all_match']} |"
        )

    # --------------------------------------------------------
    # Cache resource usage
    # --------------------------------------------------------

    lines.append("")
    lines.append(
        "## Cache Resource Summary"
    )
    lines.append("")

    lines.append(
        "| Entries | Token Budget | "
        "Peak Cached Tokens | Peak Utilization | "
        "Average Cached Tokens | Evicted Tokens | "
        "Admission Rejects | Fallback Requests |"
    )

    lines.append(
        "|---:|---:|---:|---:|---:|---:|---:|---:|"
    )

    for row in summary_rows:
        lines.append(
            "| "
            f"{row['max_cache_entries']} | "
            f"{row['effective_max_cache_tokens']} | "
            f"{row['peak_cached_tokens']} | "
            f"{row['peak_budget_utilization']:.4f} | "
            f"{row['avg_cached_tokens_after']:.2f} | "
            f"{row['evicted_tokens']} | "
            f"{row['admission_rejects']} | "
            f"{row['fallback_requests']} |"
        )

    # --------------------------------------------------------
    # Hit / Miss / Fallback
    # --------------------------------------------------------

    lines.append("")
    lines.append(
        "## Hit / Miss / Fallback Breakdown"
    )
    lines.append("")

    lines.append(
        "| Entries | Budget | Hit Speedup | "
        "Miss Overhead | Fallback Overhead | "
        "P50 TTFT | P95 TTFT |"
    )

    lines.append(
        "|---:|---:|---:|---:|---:|---:|---:|"
    )

    for row in summary_rows:
        lines.append(
            "| "
            f"{row['max_cache_entries']} | "
            f"{row['effective_max_cache_tokens']} | "
            f"{row['hit_ttft_speedup']:.4f}x | "
            f"{row['miss_overhead_pct']:.2f}% | "
            f"{row['fallback_overhead_pct']:.2f}% | "
            f"{row['cached_ttft_p50_ms']:.4f} | "
            f"{row['cached_ttft_p95_ms']:.4f} |"
        )

    # --------------------------------------------------------
    # PrefixType semantic summary
    # --------------------------------------------------------

    lines.append("")
    lines.append(
        "## PrefixType Semantic Summary"
    )
    lines.append("")

    lines.append(
        "| Entries | Budget | Prefix Type | "
        "Requests | Prefixes | Queries | "
        "Avg Prefix Tokens | Hit Rate | "
        "Cold Max Hit Rate | Hit Efficiency | "
        "Triggered Evictions | Workload Speedup | Match |"
    )

    lines.append(
        "|---:|---:|---|---:|---:|---:|---:|"
        "---:|---:|---:|---:|---:|---:|"
    )

    for row in prefix_type_rows:
        lines.append(
            "| "
            f"{row['max_cache_entries']} | "
            f"{row['effective_max_cache_tokens']} | "
            f"{row['prefix_type']} | "
            f"{row['requests']} | "
            f"{row['unique_prefixes']} | "
            f"{row['unique_queries']} | "
            f"{row['avg_prefix_tokens']:.2f} | "
            f"{row['hit_rate']:.4f} | "
            f"{row['cold_start_max_hit_rate']:.4f} | "
            f"{row['hit_efficiency']:.4f} | "
            f"{row['triggered_evictions']} | "
            f"{row['workload_ttft_speedup']:.4f}x | "
            f"{row['all_match']} |"
        )

    # --------------------------------------------------------
    # PrefixType latency
    # --------------------------------------------------------

    lines.append("")
    lines.append(
        "## PrefixType Latency Breakdown"
    )
    lines.append("")

    lines.append(
        "| Entries | Budget | Prefix Type | "
        "Baseline TTFT | Cached TTFT | "
        "TTFT Reduction | Hit TTFT | Hit Speedup | "
        "Miss TTFT | Miss Overhead | P95 TTFT |"
    )

    lines.append(
        "|---:|---:|---|---:|---:|---:|---:|"
        "---:|---:|---:|---:|"
    )

    for row in prefix_type_rows:
        lines.append(
            "| "
            f"{row['max_cache_entries']} | "
            f"{row['effective_max_cache_tokens']} | "
            f"{row['prefix_type']} | "
            f"{row['avg_baseline_ttft_ms']:.4f} | "
            f"{row['avg_cached_ttft_ms']:.4f} | "
            f"{row['overall_ttft_reduction_pct']:.2f}% | "
            f"{row['hit_avg_cached_ttft_ms']:.4f} | "
            f"{row['hit_ttft_speedup']:.4f}x | "
            f"{row['miss_avg_cached_ttft_ms']:.4f} | "
            f"{row['miss_overhead_pct']:.2f}% | "
            f"{row['cached_ttft_p95_ms']:.4f} |"
        )

    # --------------------------------------------------------
    # Metric definitions
    # --------------------------------------------------------

    lines.append("")
    lines.append(
        "## Metric Definitions"
    )
    lines.append("")

    lines.append(
        "- `workload_ttft_speedup = "
        "sum(baseline_ttft) / sum(cached_ttft)`。"
    )

    lines.append(
        "- `hit_ttft_speedup` 只统计 Cache Hit 请求。"
    )

    lines.append(
        "- `miss_overhead_pct` 表示 Cache Miss 路径"
        "相对 Baseline 的额外延迟。"
    )

    lines.append(
        "- `fallback_overhead_pct` 表示 Admission Reject "
        "后 Uncached Fallback 相对 Baseline 的额外延迟。"
    )

    lines.append(
        "- `cold_start_max_hit_rate` 考虑每个 Repeat 中"
        "每个唯一 Prefix 的首次访问必然为 Miss。"
    )

    lines.append(
        "- `hit_efficiency = actual_hits / "
        "theoretical_max_hits`，表示理论可复用请求中"
        "实际成功命中的比例。"
    )

    lines.append(
        "- `triggered_evictions` 表示该 PrefixType 的请求"
        "触发了多少次淘汰，不代表被淘汰的 Victim "
        "也属于该类型。"
    )

    output_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )


# ============================================================
# Console output
# ============================================================

def print_console_summary(
    summary_rows: List[Dict[str, object]],
    raw_csv: Path,
) -> None:
    print("")
    print(
        "=============================================================================================================="
    )
    print(
        " PrefixCacheManager Benchmark Summary"
    )
    print(
        "=============================================================================================================="
    )
    print(f"csv = {raw_csv}")
    print("")

    print(
        f"{'entries':>7} "
        f"{'budget':>8} "
        f"{'requests':>8} "
        f"{'hit_rate':>9} "
        f"{'evicts':>8} "
        f"{'rejects':>8} "
        f"{'peak_tok':>9} "
        f"{'baseline':>10} "
        f"{'cached':>10} "
        f"{'overall_x':>10} "
        f"{'match':>7}"
    )

    for row in summary_rows:
        print(
            f"{row['max_cache_entries']:>7} "
            f"{row['effective_max_cache_tokens']:>8} "
            f"{row['requests']:>8} "
            f"{row['hit_rate']:>9.4f} "
            f"{row['evictions']:>8} "
            f"{row['admission_rejects']:>8} "
            f"{row['peak_cached_tokens']:>9} "
            f"{row['avg_baseline_ttft_ms']:>10.4f} "
            f"{row['avg_cached_ttft_ms']:>10.4f} "
            f"{row['workload_ttft_speedup']:>10.4f} "
            f"{row['all_match']:>7}"
        )

    print(
        "=============================================================================================================="
    )


def print_prefix_type_console_summary(
    prefix_type_rows: List[
        Dict[str, object]
    ],
) -> None:
    print("")
    print(
        "================================================================================================================================"
    )
    print(
        " PrefixType Semantic Summary"
    )
    print(
        "================================================================================================================================"
    )

    print(
        f"{'entries':>7} "
        f"{'budget':>8} "
        f"{'type':>22} "
        f"{'requests':>8} "
        f"{'prefixes':>8} "
        f"{'queries':>7} "
        f"{'hit_rate':>9} "
        f"{'max_hit':>9} "
        f"{'hit_eff':>9} "
        f"{'overall_x':>10} "
        f"{'match':>7}"
    )

    for row in prefix_type_rows:
        print(
            f"{row['max_cache_entries']:>7} "
            f"{row['effective_max_cache_tokens']:>8} "
            f"{row['prefix_type']:>22} "
            f"{row['requests']:>8} "
            f"{row['unique_prefixes']:>8} "
            f"{row['unique_queries']:>7} "
            f"{row['hit_rate']:>9.4f} "
            f"{row['cold_start_max_hit_rate']:>9.4f} "
            f"{row['hit_efficiency']:>9.4f} "
            f"{row['workload_ttft_speedup']:>10.4f} "
            f"{row['all_match']:>7}"
        )

    print(
        "================================================================================================================================"
    )


# ============================================================
# Main
# ============================================================

def main() -> None:
    args = parse_args()

    csv_path = Path(
        args.csv
    ).resolve()

    if not csv_path.exists():
        raise FileNotFoundError(
            f"input CSV does not exist: {csv_path}"
        )

    timestamp = (
        args.timestamp
        if args.timestamp
        else infer_timestamp(csv_path)
    )

    summary_dir = Path(
        args.summary_dir
    ).resolve()

    summary_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    summary_csv = (
        summary_dir
        / f"prefix_cache_manager_{timestamp}.csv"
    )

    summary_md = (
        summary_dir
        / f"prefix_cache_manager_{timestamp}.md"
    )

    prefix_type_csv = (
        summary_dir
        / (
            "prefix_cache_manager_"
            f"{timestamp}_by_prefix_type.csv"
        )
    )

    latest_csv = (
        summary_dir
        / "prefix_cache_manager_latest.csv"
    )

    latest_md = (
        summary_dir
        / "prefix_cache_manager_latest.md"
    )

    latest_prefix_type_csv = (
        summary_dir
        / (
            "prefix_cache_manager_"
            "latest_by_prefix_type.csv"
        )
    )

    rows = load_rows(csv_path)

    summary_rows = build_summary_rows(
        rows
    )

    prefix_type_rows = (
        build_prefix_type_summary_rows(
            rows
        )
    )

    write_summary_csv(
        summary_rows,
        summary_csv,
    )

    write_summary_csv(
        prefix_type_rows,
        prefix_type_csv,
    )

    write_summary_markdown(
        summary_rows,
        prefix_type_rows,
        summary_md,
        csv_path,
    )

    shutil.copyfile(
        summary_csv,
        latest_csv,
    )

    shutil.copyfile(
        summary_md,
        latest_md,
    )

    shutil.copyfile(
        prefix_type_csv,
        latest_prefix_type_csv,
    )

    print_console_summary(
        summary_rows,
        csv_path,
    )

    print_prefix_type_console_summary(
        prefix_type_rows
    )

    print("")
    print(
        f"[info] summary_csv = {summary_csv}"
    )
    print(
        f"[info] summary_md = {summary_md}"
    )
    print(
        f"[info] prefix_type_csv = {prefix_type_csv}"
    )
    print(
        f"[info] latest_csv = {latest_csv}"
    )
    print(
        f"[info] latest_md = {latest_md}"
    )
    print(
        "[info] latest_prefix_type_csv = "
        f"{latest_prefix_type_csv}"
    )


if __name__ == "__main__":
    main()