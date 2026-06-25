#!/usr/bin/env python3
import argparse
import csv
import math
import os
from collections import defaultdict


GROUP_KEYS = [
    "model_name",
    "sampler",
    "n_predict",
    "ctx",
    "ngl",
    "threads",
    "interval_ms",
]

NUMERIC_FIELDS = [
    "duration_ms",
    "num_samples_selected",

    "ram_used_mb_mean",
    "ram_used_mb_max",

    "cpu_util_mean",
    "cpu_util_max",

    "gpu_util_mean",
    "gpu_util_max",

    "gpu_temp_c_mean",
    "gpu_temp_c_max",
    "cpu_temp_c_mean",
    "cpu_temp_c_max",
    "tj_temp_c_mean",
    "tj_temp_c_max",

    "vdd_in_mw_mean",
    "vdd_in_mw_max",
    "vdd_cpu_gpu_cv_mw_mean",
    "vdd_cpu_gpu_cv_mw_max",
    "vdd_soc_mw_mean",
    "vdd_soc_mw_max",

    "runtime_prompt_tokens",
    "runtime_generated_tokens",
    "runtime_tokenize_ms",
    "runtime_prompt_eval_ms",
    "runtime_first_token_sample_ms",
    "runtime_ttft_ms",
    "runtime_tpot_ms",
    "runtime_total_decode_ms",
    "runtime_total_ms",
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
    var = sum((v - m) ** 2 for v in values) / (len(values) - 1)
    return math.sqrt(var)


def fmt(value):
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        return f"{value:.4f}"
    return str(value)


def read_rows(path):
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def aggregate(rows):
    groups = defaultdict(list)

    for row in rows:
        key = tuple(row.get(k, "") for k in GROUP_KEYS)
        groups[key].append(row)

    out_rows = []

    for key, items in sorted(groups.items()):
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

        out_rows.append(out)

    return out_rows


def write_csv(rows, path):
    if not rows:
        raise RuntimeError("no aggregated rows to write")

    os.makedirs(os.path.dirname(path), exist_ok=True)

    fieldnames = list(rows[0].keys())

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow({k: fmt(v) for k, v in row.items()})


def print_preview(rows):
    print()
    print("Aggregated profiling preview:")
    print("-" * 140)

    print(
        f"{'model':<12} "
        f"{'sampler':<8} "
        f"{'n_predict':>9} "
        f"{'runs':>5} "
        f"{'ttft_mean':>12} "
        f"{'tpot_mean':>12} "
        f"{'total_ms':>12} "
        f"{'gpu_mean':>10} "
        f"{'gpu_max':>8} "
        f"{'ram_mean':>10} "
        f"{'pwr_mean':>10} "
        f"{'temp_mean':>10}"
    )

    for row in rows:
        print(
            f"{row['model_name']:<12} "
            f"{row['sampler']:<8} "
            f"{row['n_predict']:>9} "
            f"{row['num_runs']:>5} "
            f"{fmt(row['runtime_ttft_ms_mean']):>12} "
            f"{fmt(row['runtime_tpot_ms_mean']):>12} "
            f"{fmt(row['runtime_total_ms_mean']):>12} "
            f"{fmt(row['gpu_util_mean_mean']):>10} "
            f"{fmt(row['gpu_util_max_mean']):>8} "
            f"{fmt(row['ram_used_mb_mean_mean']):>10} "
            f"{fmt(row['vdd_in_mw_mean_mean']):>10} "
            f"{fmt(row['gpu_temp_c_mean_mean']):>10}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Input profile benchmark CSV.")
    parser.add_argument("--output", required=True, help="Output aggregated profile CSV.")
    args = parser.parse_args()

    rows = read_rows(args.input)
    if not rows:
        raise RuntimeError(f"empty input CSV: {args.input}")

    agg_rows = aggregate(rows)
    write_csv(agg_rows, args.output)

    print(f"[ok] input rows      = {len(rows)}")
    print(f"[ok] aggregated rows = {len(agg_rows)}")
    print(f"[ok] output csv      = {args.output}")

    print_preview(agg_rows)


if __name__ == "__main__":
    main()
