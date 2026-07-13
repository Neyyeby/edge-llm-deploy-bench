#!/usr/bin/env python3

import argparse
import csv
import math
import shutil
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SUMMARY_DIR = (
    PROJECT_ROOT
    / "outputs"
    / "prefix_cache_manager"
    / "summary"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Summarize token-aware PrefixCacheManager "
            "benchmark results."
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
        help="Output summary directory.",
    )

    parser.add_argument(
        "--timestamp",
        default="latest",
        help="Timestamp used in output filenames.",
    )

    return parser.parse_args()


def to_float(row, key):
    value = row.get(key, "")

    if value == "":
        return 0.0

    return float(value)


def to_int(row, key):
    value = row.get(key, "")

    if value == "":
        return 0

    return int(float(value))


def mean(values):
    if not values:
        return 0.0

    return sum(values) / len(values)


def safe_ratio(numerator, denominator):
    if denominator <= 0.0:
        return 0.0

    return numerator / denominator


def percentile(values, q):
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


def load_rows(csv_path):
    with csv_path.open(
        newline="",
        encoding="utf-8",
    ) as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise RuntimeError(
            f"empty benchmark CSV: {csv_path}"
        )

    return rows


def summarize_group(
    case_name,
    max_entries,
    max_cache_tokens,
    rows,
):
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
        if to_int(row, "admission_rejected") == 1
    ]

    fallback_rows = [
        row
        for row in rows
        if to_int(row, "fallback_to_uncached") == 1
    ]

    baseline_ttft = [
        to_float(row, "baseline_ttft_ms")
        for row in rows
    ]

    cached_ttft = [
        to_float(row, "cached_ttft_ms")
        for row in rows
    ]

    hit_baseline_ttft = [
        to_float(row, "baseline_ttft_ms")
        for row in hit_rows
    ]

    hit_cached_ttft = [
        to_float(row, "cached_ttft_ms")
        for row in hit_rows
    ]

    miss_baseline_ttft = [
        to_float(row, "baseline_ttft_ms")
        for row in miss_rows
    ]

    miss_cached_ttft = [
        to_float(row, "cached_ttft_ms")
        for row in miss_rows
    ]

    fallback_baseline_ttft = [
        to_float(row, "baseline_ttft_ms")
        for row in fallback_rows
    ]

    fallback_cached_ttft = [
        to_float(row, "cached_ttft_ms")
        for row in fallback_rows
    ]

    requests = len(rows)
    hits = len(hit_rows)
    misses = len(miss_rows)

    evictions = sum(
        to_int(row, "evicted_count")
        for row in rows
    )

    evicted_tokens = sum(
        to_int(row, "evicted_tokens")
        for row in rows
    )

    admission_rejects = len(rejected_rows)
    fallback_requests = len(fallback_rows)

    all_match = all(
        to_int(row, "match") == 1
        for row in rows
    )

    total_baseline_ttft = sum(baseline_ttft)
    total_cached_ttft = sum(cached_ttft)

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

    miss_overhead_pct = (
        safe_ratio(
            sum(miss_cached_ttft),
            sum(miss_baseline_ttft),
        )
        - 1.0
    ) * 100.0

    fallback_overhead_pct = (
        safe_ratio(
            sum(fallback_cached_ttft),
            sum(fallback_baseline_ttft),
        )
        - 1.0
    ) * 100.0

    effective_budget = int(max_cache_tokens)

    peak_cached_tokens = max(
        (
            to_int(row, "peak_cached_tokens")
            for row in rows
        ),
        default=0,
    )

    avg_cached_tokens_after = mean([
        to_float(row, "cached_tokens_after")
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
        "max_cache_entries": int(max_entries),
        "effective_max_cache_tokens": effective_budget,

        "requests": requests,
        "hits": hits,
        "misses": misses,
        "hit_rate": safe_ratio(hits, requests),

        "evictions": evictions,
        "eviction_rate": safe_ratio(
            evictions,
            requests,
        ),

        "evicted_tokens": evicted_tokens,
        "avg_evicted_tokens_per_request": safe_ratio(
            evicted_tokens,
            requests,
        ),

        "admitted_misses": len(
            admitted_miss_rows
        ),

        "admission_rejects": admission_rejects,
        "admission_reject_rate": safe_ratio(
            admission_rejects,
            requests,
        ),

        "fallback_requests": fallback_requests,
        "fallback_rate": safe_ratio(
            fallback_requests,
            requests,
        ),

        "peak_cached_tokens": peak_cached_tokens,
        "avg_cached_tokens_after": (
            avg_cached_tokens_after
        ),

        "peak_budget_utilization": (
            peak_budget_utilization
        ),

        "avg_budget_utilization": (
            avg_budget_utilization
        ),

        "all_match": 1 if all_match else 0,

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

        "hit_avg_cached_ttft_ms": mean(
            hit_cached_ttft
        ),

        "hit_ttft_speedup": (
            hit_ttft_speedup
        ),

        "miss_avg_cached_ttft_ms": mean(
            miss_cached_ttft
        ),

        "miss_overhead_pct": (
            miss_overhead_pct
        ),

        "fallback_avg_cached_ttft_ms": mean(
            fallback_cached_ttft
        ),

        "fallback_overhead_pct": (
            fallback_overhead_pct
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


def build_summary_rows(rows):
    groups = defaultdict(list)

    for row in rows:
        key = (
            row["case_name"],
            row["max_cache_entries"],
            row["effective_max_cache_tokens"],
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
            int(item[0][1]),
            int(item[0][2]),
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


def write_summary_csv(
    summary_rows,
    output_path,
):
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
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(summary_rows)


def write_summary_markdown(
    summary_rows,
    output_path,
    raw_csv,
):
    lines = []

    lines.append(
        "# Token-Aware PrefixCacheManager Benchmark"
    )
    lines.append("")
    lines.append(
        f"- Raw CSV: `{raw_csv}`"
    )
    lines.append(
        f"- Groups: `{len(summary_rows)}`"
    )
    lines.append("")

    lines.append(
        "## Performance Summary"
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

    lines.append("")
    lines.append(
        "## Cache Resource Summary"
    )
    lines.append("")

    lines.append(
        "| Entries | Token Budget | "
        "Peak Cached Tokens | Peak Utilization | "
        "Evicted Tokens | Admission Rejects | "
        "Fallback Requests |"
    )

    lines.append(
        "|---:|---:|---:|---:|---:|---:|---:|"
    )

    for row in summary_rows:
        lines.append(
            "| "
            f"{row['max_cache_entries']} | "
            f"{row['effective_max_cache_tokens']} | "
            f"{row['peak_cached_tokens']} | "
            f"{row['peak_budget_utilization']:.4f} | "
            f"{row['evicted_tokens']} | "
            f"{row['admission_rejects']} | "
            f"{row['fallback_requests']} |"
        )

    lines.append("")
    lines.append(
        "## Hit / Miss / Fallback"
    )
    lines.append("")

    lines.append(
        "| Entries | Token Budget | "
        "Hit Speedup | Miss Overhead | "
        "Fallback Overhead | P50 TTFT | P95 TTFT |"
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
        "- `admission_reject_rate` 表示因为单个 "
        "prefix 超过 token budget 而降级到 uncached "
        "fallback 的请求比例。"
    )

    lines.append(
        "- `peak_budget_utilization = "
        "peak_cached_tokens / effective_max_cache_tokens`。"
    )

    lines.append(
        "- `evicted_tokens` 比单纯的 eviction count "
        "更能反映不同长度 prefix 的资源压力。"
    )

    output_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def print_console_summary(
    summary_rows,
    raw_csv,
):
    print("")
    print(
        "=============================================================================================================="
    )
    print(
        " Token-Aware PrefixCacheManager Benchmark Summary"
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


def main():
    args = parse_args()

    csv_path = Path(
        args.csv
    ).resolve()

    if not csv_path.exists():
        raise FileNotFoundError(
            f"input CSV does not exist: {csv_path}"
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
        / f"prefix_cache_manager_{args.timestamp}.csv"
    )

    summary_md = (
        summary_dir
        / f"prefix_cache_manager_{args.timestamp}.md"
    )

    latest_csv = (
        summary_dir
        / "prefix_cache_manager_latest.csv"
    )

    latest_md = (
        summary_dir
        / "prefix_cache_manager_latest.md"
    )

    rows = load_rows(csv_path)
    summary_rows = build_summary_rows(rows)

    write_summary_csv(
        summary_rows,
        summary_csv,
    )

    write_summary_markdown(
        summary_rows,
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

    print_console_summary(
        summary_rows,
        csv_path,
    )

    print(
        f"[info] summary_csv = {summary_csv}"
    )

    print(
        f"[info] summary_md  = {summary_md}"
    )


if __name__ == "__main__":
    main()