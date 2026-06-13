#!/usr/bin/env python3
import argparse
import csv
import math
import os
from collections import defaultdict


GROUP_KEYS = [
    "model_name",
    "prompt_name",
    "sampler",
    "n_predict",
    "ctx",
    "ngl",
    "threads",
]

NUMERIC_FIELDS = [
    "prompt_tokens",
    "generated_tokens",
    "tokenize_ms",
    "prompt_eval_ms",
    "first_token_sample_ms",
    "ttft_ms",
    "tpot_ms",
    "total_decode_ms",
    "total_ms",
]


def to_float(value: str) -> float:
    if value is None or value == "":
        return float("nan")
    return float(value)


def mean(values):
    values = [v for v in values if not math.isnan(v)]
    if not values:
        return float("nan")
    return sum(values) / len(values)


def stddev(values):
    values = [v for v in values if not math.isnan(v)]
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


def read_rows(input_csv):
    with open(input_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def aggregate(rows):
    groups = defaultdict(list)

    for row in rows:
        key = tuple(row[k] for k in GROUP_KEYS)
        groups[key].append(row)

    out_rows = []

    for key, items in sorted(groups.items()):
        out = {}
        for k, v in zip(GROUP_KEYS, key):
            out[k] = v

        out["num_runs"] = len(items)

        for field in NUMERIC_FIELDS:
            values = [to_float(item.get(field, "")) for item in items]
            clean_values = [v for v in values if not math.isnan(v)]

            out[f"{field}_mean"] = mean(values)
            out[f"{field}_std"] = stddev(values)
            out[f"{field}_min"] = min(clean_values) if clean_values else float("nan")
            out[f"{field}_max"] = max(clean_values) if clean_values else float("nan")

        out_rows.append(out)

    return out_rows


def write_csv(rows, output_csv):
    if not rows:
        raise RuntimeError("no rows to write")

    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    fieldnames = list(rows[0].keys())

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for row in rows:
            writer.writerow({k: fmt(v) for k, v in row.items()})


def print_preview(rows, max_rows=20):
    print()
    print("Aggregated benchmark preview:")
    print("-" * 120)

    header = [
        "model",
        "prompt",
        "sampler",
        "n_predict",
        "runs",
        "prompt_tokens",
        "ttft_mean",
        "ttft_std",
        "tpot_mean",
        "tpot_std",
        "total_ms_mean",
    ]

    print(
        f"{header[0]:<12} "
        f"{header[1]:<14} "
        f"{header[2]:<8} "
        f"{header[3]:>9} "
        f"{header[4]:>5} "
        f"{header[5]:>13} "
        f"{header[6]:>12} "
        f"{header[7]:>10} "
        f"{header[8]:>12} "
        f"{header[9]:>10} "
        f"{header[10]:>14}"
    )

    for row in rows[:max_rows]:
        print(
            f"{row['model_name']:<12} "
            f"{row['prompt_name']:<14} "
            f"{row['sampler']:<8} "
            f"{row['n_predict']:>9} "
            f"{row['num_runs']:>5} "
            f"{fmt(row['prompt_tokens_mean']):>13} "
            f"{fmt(row['ttft_ms_mean']):>12} "
            f"{fmt(row['ttft_ms_std']):>10} "
            f"{fmt(row['tpot_ms_mean']):>12} "
            f"{fmt(row['tpot_ms_std']):>10} "
            f"{fmt(row['total_ms_mean']):>14}"
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        required=True,
        help="Input run-level benchmark CSV.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output aggregated benchmark CSV.",
    )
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
