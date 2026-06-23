#!/usr/bin/env python3
import argparse
import csv
import json
import os


RUNTIME_FIELDS = [
    "model_path",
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

PROFILE_FIELDS = [
    "case_name",
    "model_name",
    "sampler",
    "n_predict",
    "ctx",
    "ngl",
    "threads",
    "interval_ms",
    "window",
    "duration_ms",
    "num_samples_all",
    "num_samples_selected",
    "ram_used_mb_mean",
    "ram_used_mb_max",
    "ram_total_mb_mean",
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
]


def read_runtime_summary(jsonl_path):
    with open(jsonl_path, "r", encoding="utf-8") as f:
        first_line = f.readline().strip()

    if not first_line:
        raise RuntimeError(f"empty runtime jsonl: {jsonl_path}")

    summary = json.loads(first_line)

    if summary.get("event") != "summary":
        raise RuntimeError(f"first line is not summary event: {jsonl_path}")

    return summary


def read_profile_summary(profile_csv):
    with open(profile_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        raise RuntimeError(f"empty profile csv: {profile_csv}")

    if len(rows) > 1:
        raise RuntimeError(f"profile csv should contain one row, got {len(rows)}: {profile_csv}")

    return rows[0]


def merge(runtime_summary, profile_summary, runtime_jsonl, profile_csv):
    row = {}

    # Case identity comes from profiling metadata.
    for field in PROFILE_FIELDS:
        row[field] = profile_summary.get(field, "")

    # Runtime metrics are prefixed to avoid ambiguity.
    for field in RUNTIME_FIELDS:
        row[f"runtime_{field}"] = runtime_summary.get(field, "")

    row["runtime_jsonl"] = runtime_jsonl
    row["profile_csv"] = profile_csv

    return row


def write_output(row, output_csv):
    os.makedirs(os.path.dirname(output_csv), exist_ok=True)

    fieldnames = list(row.keys())

    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow(row)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runtime-jsonl", required=True, help="Runtime JSONL output file.")
    parser.add_argument("--profile-csv", required=True, help="Parsed tegrastats summary CSV.")
    parser.add_argument("--output", required=True, help="Merged output CSV.")
    args = parser.parse_args()

    runtime_summary = read_runtime_summary(args.runtime_jsonl)
    profile_summary = read_profile_summary(args.profile_csv)

    row = merge(
        runtime_summary=runtime_summary,
        profile_summary=profile_summary,
        runtime_jsonl=args.runtime_jsonl,
        profile_csv=args.profile_csv,
    )

    write_output(row, args.output)

    print("[ok] merged runtime + profile summary")
    print(f"[info] output = {args.output}")
    print()
    print("[summary]")
    print(f"  case_name                  = {row.get('case_name')}")
    print(f"  runtime_prompt_tokens      = {row.get('runtime_prompt_tokens')}")
    print(f"  runtime_generated_tokens   = {row.get('runtime_generated_tokens')}")
    print(f"  runtime_ttft_ms            = {row.get('runtime_ttft_ms')}")
    print(f"  runtime_tpot_ms            = {row.get('runtime_tpot_ms')}")
    print(f"  runtime_total_ms           = {row.get('runtime_total_ms')}")
    print(f"  gpu_util_mean              = {row.get('gpu_util_mean')}")
    print(f"  gpu_util_max               = {row.get('gpu_util_max')}")
    print(f"  ram_used_mb_mean           = {row.get('ram_used_mb_mean')}")
    print(f"  vdd_in_mw_mean             = {row.get('vdd_in_mw_mean')}")
    print(f"  gpu_temp_c_mean            = {row.get('gpu_temp_c_mean')}")


if __name__ == "__main__":
    main()
