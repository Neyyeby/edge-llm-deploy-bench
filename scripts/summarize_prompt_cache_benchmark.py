#!/usr/bin/env python3
import argparse
import csv
import math
import os
from collections import defaultdict


GROUP_KEYS = [
    "model_name",
    "model_size",
    "quant",
    "prefix_tokens_requested",
    "n_predict",
    "ctx",
    "ngl",
    "threads",
    "query_file",
]

NUMERIC_FIELDS = [
    "prefix_tokens_used",
    "suffix_tokens",
    "full_tokens",

    "prefix_prefill_ms",
    "state_size_mb",
    "state_save_ms",
    "state_restore_ms",
    "cached_restore_plus_suffix_ms",

    "full_batch_prompt_eval_ms",
    "split_prompt_eval_ms",
    "cached_suffix_eval_ms",

    "full_to_cached_suffix_prefill_speedup",
    "full_to_cached_effective_prefill_speedup",

    "full_batch_ttft_ms",
    "split_ttft_ms",
    "cached_ttft_ms",

    "full_to_cached_ttft_speedup",
    "split_to_cached_ttft_speedup",

    "full_batch_tpot_ms",
    "split_tpot_ms",
    "cached_tpot_ms",

    "full_batch_generated_tokens",
    "split_generated_tokens",
    "cached_generated_tokens",

    "full_vs_split_common_prefix_tokens",
    "split_vs_cached_common_prefix_tokens",
    "full_vs_cached_common_prefix_tokens",
]


BOOL_FIELDS = [
    "full_vs_split_match",
    "split_vs_cached_match",
    "full_vs_cached_match",
    "state_snapshot_correct",
]


def to_float(value):
    if value is None or value == "":
        return float("nan")
    return float(value)


def clean(values):
    return [v for v in values if not math.isnan(v)]


def mean(values):
    values = clean(values)
    if not values:
        return float("nan")
    return sum(values) / len(values)


def stddev(values):
    values = clean(values)
    if len(values) <= 1:
        return 0.0
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (len(values) - 1))


def fmt(value):
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return f"{value:.4f}"
    return str(value)


def bool_rate(rows, field):
    if not rows:
        return float("nan")
    ok = 0
    for row in rows:
        if str(row.get(field, "")).lower() == "true":
            ok += 1
    return ok / len(rows)


def aggregate(rows):
    groups = defaultdict(list)

    for row in rows:
        key = tuple(row.get(k, "") for k in GROUP_KEYS)
        groups[key].append(row)

    out_rows = []

    for key, items in sorted(
        groups.items(),
        key=lambda kv: (
            kv[0][0],
            int(kv[0][3]),
            int(kv[0][4]),
        ),
    ):
        out = {}
        for k, v in zip(GROUP_KEYS, key):
            out[k] = v

        out["num_runs"] = len(items)

        for field in NUMERIC_FIELDS:
            values = [to_float(item.get(field, "")) for item in items]
            values_clean = clean(values)

            out[f"{field}_mean"] = mean(values)
            out[f"{field}_std"] = stddev(values)
            out[f"{field}_min"] = min(values_clean) if values_clean else float("nan")
            out[f"{field}_max"] = max(values_clean) if values_clean else float("nan")

        for field in BOOL_FIELDS:
            out[f"{field}_rate"] = bool_rate(items, field)

        out_rows.append(out)

    return out_rows


def write_csv(rows, path):
    if not rows:
        raise RuntimeError("no rows to write")

    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()

        for row in rows:
            writer.writerow({k: fmt(v) for k, v in row.items()})


def print_preview(rows):
    print()
    print("Prompt Cache Benchmark Preview:")
    print("-" * 150)

    print(
        f"{'model':<18} "
        f"{'prefix':>8} "
        f"{'n_pred':>6} "
        f"{'runs':>4} "
        f"{'stateOK':>7} "
        f"{'fullTTFT':>10} "
        f"{'cachedTTFT':>11} "
        f"{'speedup':>9} "
        f"{'fullEval':>10} "
        f"{'suffixEval':>11} "
        f"{'effPrefSp':>10} "
        f"{'stateMB':>8}"
    )

    for row in rows:
        print(
            f"{row['model_name']:<18} "
            f"{row['prefix_tokens_requested']:>8} "
            f"{row['n_predict']:>6} "
            f"{row['num_runs']:>4} "
            f"{fmt(row['state_snapshot_correct_rate']):>7} "
            f"{fmt(row['full_batch_ttft_ms_mean']):>10} "
            f"{fmt(row['cached_ttft_ms_mean']):>11} "
            f"{fmt(row['full_to_cached_ttft_speedup_mean']):>9} "
            f"{fmt(row['full_batch_prompt_eval_ms_mean']):>10} "
            f"{fmt(row['cached_suffix_eval_ms_mean']):>11} "
            f"{fmt(row['full_to_cached_effective_prefill_speedup_mean']):>10} "
            f"{fmt(row['state_size_mb_mean']):>8}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        raise RuntimeError(f"empty input CSV: {args.input}")

    agg = aggregate(rows)
    write_csv(agg, args.output)

    print(f"[ok] input rows      = {len(rows)}")
    print(f"[ok] aggregated rows = {len(agg)}")
    print(f"[ok] output csv      = {args.output}")

    print_preview(agg)


if __name__ == "__main__":
    main()
