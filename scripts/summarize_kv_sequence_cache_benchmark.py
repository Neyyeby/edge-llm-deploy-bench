#!/usr/bin/env python3
import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path
from shutil import copyfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RUN_ROOT = PROJECT_ROOT / "outputs" / "kv_sequence_cache" / "runs"
DEFAULT_SUMMARY_DIR = PROJECT_ROOT / "outputs" / "kv_sequence_cache" / "summary"


GROUP_KEYS = [
    "case_name",
    "ctx",
    "ngl",
    "threads",
    "prefix_tokens",
    "suffix_tokens",
    "full_tokens",
    "n_predict",
]


METRIC_FIELDS = [
    "prefix_build_ms",
    "seq_copy_ms",
    "cached_suffix_eval_ms",
    "kv_effective_prefill_ms",
    "seq_remove_ms",
    "split_prompt_eval_ms",
    "split_ttft_ms",
    "split_tpot_ms",
    "kv_cached_ttft_ms",
    "kv_cached_tpot_ms",
    "split_to_kv_ttft_speedup",
    "split_to_kv_eval_speedup",
]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Summarize KV sequence cache benchmark CSV."
    )
    parser.add_argument(
        "--csv",
        type=str,
        default="",
        help="Input raw benchmark CSV. If omitted, use the latest run CSV.",
    )
    parser.add_argument(
        "--summary-dir",
        type=str,
        default=str(DEFAULT_SUMMARY_DIR),
        help="Output summary directory.",
    )
    return parser.parse_args()


def find_latest_csv() -> Path:
    candidates = sorted(
        DEFAULT_RUN_ROOT.glob("*/kv_sequence_cache_benchmark.csv")
    )

    if not candidates:
        raise FileNotFoundError(
            f"no kv_sequence_cache_benchmark.csv found under {DEFAULT_RUN_ROOT}"
        )

    return candidates[-1]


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
    return statistics.mean(values)


def stdev(values):
    if len(values) <= 1:
        return 0.0
    return statistics.stdev(values)


def fmt_float(x):
    return f"{x:.6f}"


def load_rows(csv_path: Path):
    with csv_path.open(newline="") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    if not rows:
        raise RuntimeError(f"empty benchmark csv: {csv_path}")

    return rows


def group_rows(rows):
    groups = defaultdict(list)

    for row in rows:
        key = tuple(row[k] for k in GROUP_KEYS)
        groups[key].append(row)

    return groups


def summarize_group(key, rows):
    out = {}

    for name, value in zip(GROUP_KEYS, key):
        out[name] = value

    out["num_repeats"] = str(len(rows))

    correctness_values = [to_int(r, "split_vs_kv_match") for r in rows]
    remove_values = [to_int(r, "worker_remove_ok") for r in rows]

    out["correctness_pass_rate"] = fmt_float(mean(correctness_values))
    out["worker_remove_pass_rate"] = fmt_float(mean(remove_values))

    out["all_correct"] = "1" if all(v == 1 for v in correctness_values) else "0"
    out["all_worker_remove_ok"] = "1" if all(v == 1 for v in remove_values) else "0"

    cache_pos_values = [to_int(r, "cache_pos_max") for r in rows]
    worker_pos_values = [to_int(r, "worker_pos_max_after_copy") for r in rows]

    out["cache_pos_max"] = str(cache_pos_values[0])
    out["worker_pos_max_after_copy"] = str(worker_pos_values[0])

    for field in METRIC_FIELDS:
        values = [to_float(r, field) for r in rows]
        out[f"{field}_mean"] = fmt_float(mean(values))
        out[f"{field}_std"] = fmt_float(stdev(values))
        out[f"{field}_min"] = fmt_float(min(values))
        out[f"{field}_max"] = fmt_float(max(values))

    return out


def write_summary_csv(summary_rows, output_csv: Path):
    if not summary_rows:
        raise RuntimeError("no summary rows to write")

    fieldnames = list(summary_rows[0].keys())

    with output_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)


def write_summary_md(summary_rows, output_md: Path, input_csv: Path):
    lines = []

    lines.append("# KV Sequence Prefix Cache Benchmark Summary")
    lines.append("")
    lines.append(f"- Raw CSV: `{input_csv}`")
    lines.append(f"- Groups: `{len(summary_rows)}`")
    lines.append("")

    lines.append("## Correctness")
    lines.append("")
    lines.append("| case | ctx | prefix_tokens | repeats | all_correct | worker_remove_ok | cache_pos_max | worker_pos_max_after_copy |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")

    for r in summary_rows:
        lines.append(
            "| "
            f"{r['case_name']} | "
            f"{r['ctx']} | "
            f"{r['prefix_tokens']} | "
            f"{r['num_repeats']} | "
            f"{r['all_correct']} | "
            f"{r['all_worker_remove_ok']} | "
            f"{r['cache_pos_max']} | "
            f"{r['worker_pos_max_after_copy']} |"
        )

    lines.append("")
    lines.append("## Latency Summary")
    lines.append("")
    lines.append(
        "| case | prefix_tokens | split_ttft_ms | kv_cached_ttft_ms | "
        "ttft_speedup | split_eval_ms | kv_effective_prefill_ms | eval_speedup | "
        "split_tpot_ms | kv_cached_tpot_ms |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")

    for r in summary_rows:
        lines.append(
            "| "
            f"{r['case_name']} | "
            f"{r['prefix_tokens']} | "
            f"{r['split_ttft_ms_mean']} | "
            f"{r['kv_cached_ttft_ms_mean']} | "
            f"{r['split_to_kv_ttft_speedup_mean']} | "
            f"{r['split_prompt_eval_ms_mean']} | "
            f"{r['kv_effective_prefill_ms_mean']} | "
            f"{r['split_to_kv_eval_speedup_mean']} | "
            f"{r['split_tpot_ms_mean']} | "
            f"{r['kv_cached_tpot_ms_mean']} |"
        )

    lines.append("")
    lines.append("## Interpretation Notes")
    lines.append("")
    lines.append("- `split_ttft_ms` is the reference path: prefix eval + suffix eval + first sample.")
    lines.append("- `kv_cached_ttft_ms` is the cache-hit path: sequence copy + suffix eval + first sample.")
    lines.append("- `ttft_speedup > 1` indicates the KV sequence cache reduces TTFT.")
    lines.append("- `all_correct = 1` means split baseline and KV cached path generated identical token sequences.")
    lines.append("- `worker_remove_ok = 1` means worker sequence cleanup succeeded after each query.")
    lines.append("")

    output_md.write_text("\n".join(lines), encoding="utf-8")


def infer_timestamp(input_csv: Path):
    parent = input_csv.parent.name

    if parent.startswith("20"):
        return parent

    stem = input_csv.stem
    parts = stem.split("_")
    for i in range(len(parts)):
        maybe = "_".join(parts[i:])
        if maybe.startswith("20"):
            return maybe

    return "latest"


def main():
    args = parse_args()

    input_csv = Path(args.csv).resolve() if args.csv else find_latest_csv()
    summary_dir = Path(args.summary_dir).resolve()
    summary_dir.mkdir(parents=True, exist_ok=True)

    timestamp = infer_timestamp(input_csv)

    output_csv = summary_dir / f"kv_sequence_cache_{timestamp}.csv"
    output_md = summary_dir / f"kv_sequence_cache_{timestamp}.md"

    latest_csv = summary_dir / "kv_sequence_cache_latest.csv"
    latest_md = summary_dir / "kv_sequence_cache_latest.md"

    rows = load_rows(input_csv)
    groups = group_rows(rows)

    summary_rows = []

    def group_sort_key(key):
        key_dict = dict(zip(GROUP_KEYS, key))
        return (
            key_dict["case_name"],
            int(key_dict["prefix_tokens"]),
            int(key_dict["n_predict"]),
            int(key_dict["ctx"]),
        )

    for key in sorted(groups.keys(), key=group_sort_key):
        summary_rows.append(summarize_group(key, groups[key]))

    write_summary_csv(summary_rows, output_csv)
    write_summary_md(summary_rows, output_md, input_csv)

    copyfile(output_csv, latest_csv)
    copyfile(output_md, latest_md)

    print("============================================================")
    print(" KV Sequence Prefix Cache Benchmark Summary")
    print("============================================================")
    print(f"[info] input_csv    = {input_csv}")
    print(f"[info] rows         = {len(rows)}")
    print(f"[info] groups       = {len(summary_rows)}")
    print(f"[info] output_csv   = {output_csv}")
    print(f"[info] output_md    = {output_md}")
    print(f"[info] latest_csv   = {latest_csv}")
    print(f"[info] latest_md    = {latest_md}")
    print("============================================================")

    for r in summary_rows:
        print(
            "[summary] "
            f"case={r['case_name']} "
            f"prefix={r['prefix_tokens']} "
            f"ttft_speedup={r['split_to_kv_ttft_speedup_mean']} "
            f"eval_speedup={r['split_to_kv_eval_speedup_mean']} "
            f"all_correct={r['all_correct']}"
        )


if __name__ == "__main__":
    main()