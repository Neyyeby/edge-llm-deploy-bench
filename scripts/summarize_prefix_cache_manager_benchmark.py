#!/usr/bin/env python3

import argparse
import csv
import math
import shutil
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SUMMARY_DIR = (
    PROJECT_ROOT / "outputs" / "prefix_cache_manager" / "summary"
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Summarize PrefixCacheManager benchmark results."
    )

    parser.add_argument(
        "--csv",
        required=True,
        help="Input per-request benchmark CSV.",
    )

    parser.add_argument(
        "--summary-dir",
        default=str(DEFAULT_SUMMARY_DIR),
        help="Directory used to store summary CSV and Markdown files.",
    )

    parser.add_argument(
        "--timestamp",
        default="",
        help="Run timestamp used in output filenames.",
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
    return sum(values) / len(values) if values else 0.0


def safe_ratio(numerator, denominator):
    if denominator <= 0.0:
        return 0.0
    return numerator / denominator


def percentile(values, q):
    """
    Linear interpolation percentile.

    q:
        0.50 -> p50
        0.95 -> p95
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


def infer_timestamp(csv_path):
    parent_name = csv_path.parent.name

    if parent_name.startswith("20"):
        return parent_name

    return "latest"


def load_rows(csv_path):
    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise RuntimeError(f"empty benchmark CSV: {csv_path}")

    return rows


def summarize_group(case_name, max_entries, rows):
    hit_rows = [row for row in rows if to_int(row, "hit") == 1]
    miss_rows = [row for row in rows if to_int(row, "miss") == 1]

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

    requests = len(rows)
    hits = len(hit_rows)
    misses = len(miss_rows)

    evictions = sum(
        to_int(row, "evicted")
        for row in rows
    )

    all_match = all(
        to_int(row, "match") == 1
        for row in rows
    )

    total_baseline_ttft = sum(baseline_ttft)
    total_cached_ttft = sum(cached_ttft)

    # 正式 workload 级 speedup：
    # 总 baseline latency / 总 cached latency
    workload_ttft_speedup = safe_ratio(
        total_baseline_ttft,
        total_cached_ttft,
    )

    overall_ttft_reduction_pct = (
        (1.0 - safe_ratio(total_cached_ttft, total_baseline_ttft))
        * 100.0
    )

    # 保留旧指标用于研究：
    # mean(baseline_i / cached_i)
    mean_request_speedup = mean([
        to_float(row, "ttft_speedup")
        for row in rows
    ])

    hit_ttft_speedup = safe_ratio(
        sum(hit_baseline_ttft),
        sum(hit_cached_ttft),
    )

    # miss_overhead_pct > 0：
    # 未命中路径比 baseline 更慢
    miss_overhead_pct = (
        (
            safe_ratio(
                sum(miss_cached_ttft),
                sum(miss_baseline_ttft),
            )
            - 1.0
        )
        * 100.0
    )

    return {
        "case_name": case_name,
        "max_cache_entries": int(max_entries),
        "requests": requests,
        "hits": hits,
        "misses": misses,
        "hit_rate": safe_ratio(hits, requests),
        "evictions": evictions,
        "eviction_rate": safe_ratio(evictions, requests),
        "all_match": 1 if all_match else 0,

        "avg_baseline_ttft_ms": mean(baseline_ttft),
        "avg_cached_ttft_ms": mean(cached_ttft),

        "workload_ttft_speedup": workload_ttft_speedup,
        "overall_ttft_reduction_pct": overall_ttft_reduction_pct,
        "mean_request_speedup": mean_request_speedup,

        "hit_avg_baseline_ttft_ms": mean(hit_baseline_ttft),
        "hit_avg_cached_ttft_ms": mean(hit_cached_ttft),
        "hit_ttft_speedup": hit_ttft_speedup,

        "miss_avg_baseline_ttft_ms": mean(miss_baseline_ttft),
        "miss_avg_cached_ttft_ms": mean(miss_cached_ttft),
        "miss_overhead_pct": miss_overhead_pct,

        "cached_ttft_p50_ms": percentile(cached_ttft, 0.50),
        "cached_ttft_p95_ms": percentile(cached_ttft, 0.95),

        "avg_effective_prefill_speedup": mean([
            to_float(row, "effective_prefill_speedup")
            for row in rows
        ]),
    }


def build_summary_rows(rows):
    groups = defaultdict(list)

    for row in rows:
        key = (
            row["case_name"],
            row["max_cache_entries"],
        )
        groups[key].append(row)

    summary_rows = []

    for (case_name, max_entries), group_rows in sorted(
        groups.items(),
        key=lambda item: int(item[0][1]),
    ):
        summary_rows.append(
            summarize_group(
                case_name,
                max_entries,
                group_rows,
            )
        )

    return summary_rows


def write_summary_csv(summary_rows, output_path):
    if not summary_rows:
        raise RuntimeError("no summary rows to write")

    fieldnames = list(summary_rows[0].keys())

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

    lines.append("# PrefixCacheManager Benchmark Summary")
    lines.append("")
    lines.append(f"- Raw CSV: `{raw_csv}`")
    lines.append(f"- Groups: `{len(summary_rows)}`")
    lines.append("")

    lines.append("## Workload-Level Results")
    lines.append("")
    lines.append(
        "| Entries | Requests | Hit Rate | Evictions | "
        "Baseline TTFT ms | Cached TTFT ms | "
        "Workload Speedup | TTFT Reduction | All Match |"
    )
    lines.append(
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    )

    for row in summary_rows:
        lines.append(
            "| "
            f"{row['max_cache_entries']} | "
            f"{row['requests']} | "
            f"{row['hit_rate']:.4f} | "
            f"{row['evictions']} | "
            f"{row['avg_baseline_ttft_ms']:.4f} | "
            f"{row['avg_cached_ttft_ms']:.4f} | "
            f"{row['workload_ttft_speedup']:.4f}x | "
            f"{row['overall_ttft_reduction_pct']:.2f}% | "
            f"{row['all_match']} |"
        )

    lines.append("")
    lines.append("## Hit / Miss Breakdown")
    lines.append("")
    lines.append(
        "| Entries | Hits | Misses | "
        "Hit TTFT ms | Hit Speedup | "
        "Miss TTFT ms | Miss Overhead | Cached P95 ms |"
    )
    lines.append(
        "|---:|---:|---:|---:|---:|---:|---:|---:|"
    )

    for row in summary_rows:
        lines.append(
            "| "
            f"{row['max_cache_entries']} | "
            f"{row['hits']} | "
            f"{row['misses']} | "
            f"{row['hit_avg_cached_ttft_ms']:.4f} | "
            f"{row['hit_ttft_speedup']:.4f}x | "
            f"{row['miss_avg_cached_ttft_ms']:.4f} | "
            f"{row['miss_overhead_pct']:.2f}% | "
            f"{row['cached_ttft_p95_ms']:.4f} |"
        )

    lines.append("")
    lines.append("## Metric Definitions")
    lines.append("")
    lines.append(
        "- `workload_ttft_speedup = "
        "sum(baseline_ttft) / sum(cached_ttft)`。"
    )
    lines.append(
        "- `mean_request_speedup` 是逐请求 speedup 的平均值，"
        "仅作为辅助统计，不用于整体性能结论。"
    )
    lines.append(
        "- `hit_ttft_speedup` 只统计 cache-hit 请求。"
    )
    lines.append(
        "- `miss_overhead_pct` 表示 cache-miss 路径相对 baseline "
        "增加或减少的延迟比例。"
    )
    lines.append(
        "- `effective_prefill_speedup` 排除了 miss 时的 prefix build，"
        "表示缓存已经存在时的稳态 Prefill 收益。"
    )
    lines.append("")

    output_path.write_text(
        "\n".join(lines),
        encoding="utf-8",
    )


def print_console_summary(summary_rows, raw_csv):
    print("")
    print("================================================================================================================")
    print(" PrefixCacheManager Benchmark Summary")
    print("================================================================================================================")
    print(f"csv = {raw_csv}")
    print("")

    print(
        f"{'entries':>7} "
        f"{'requests':>8} "
        f"{'hit_rate':>10} "
        f"{'evictions':>10} "
        f"{'all_match':>10} "
        f"{'baseline_ms':>13} "
        f"{'cached_ms':>11} "
        f"{'overall_x':>10} "
        f"{'reduction':>11} "
        f"{'hit_x':>9} "
        f"{'miss_ovh':>10}"
    )

    for row in summary_rows:
        print(
            f"{row['max_cache_entries']:>7} "
            f"{row['requests']:>8} "
            f"{row['hit_rate']:>10.4f} "
            f"{row['evictions']:>10} "
            f"{str(bool(row['all_match'])):>10} "
            f"{row['avg_baseline_ttft_ms']:>13.4f} "
            f"{row['avg_cached_ttft_ms']:>11.4f} "
            f"{row['workload_ttft_speedup']:>10.4f} "
            f"{row['overall_ttft_reduction_pct']:>10.2f}% "
            f"{row['hit_ttft_speedup']:>9.4f} "
            f"{row['miss_overhead_pct']:>9.2f}%"
        )

    print("================================================================================================================")


def main():
    args = parse_args()

    csv_path = Path(args.csv).resolve()

    if not csv_path.exists():
        raise FileNotFoundError(
            f"input CSV does not exist: {csv_path}"
        )

    timestamp = (
        args.timestamp
        if args.timestamp
        else infer_timestamp(csv_path)
    )

    summary_dir = Path(args.summary_dir).resolve()
    summary_dir.mkdir(parents=True, exist_ok=True)

    summary_csv = (
        summary_dir
        / f"prefix_cache_manager_{timestamp}.csv"
    )

    summary_md = (
        summary_dir
        / f"prefix_cache_manager_{timestamp}.md"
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

    print(f"[info] summary_csv = {summary_csv}")
    print(f"[info] summary_md  = {summary_md}")
    print(f"[info] latest_csv  = {latest_csv}")
    print(f"[info] latest_md   = {latest_md}")


if __name__ == "__main__":
    main()