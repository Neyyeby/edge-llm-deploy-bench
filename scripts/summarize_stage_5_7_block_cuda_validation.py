#!/usr/bin/env python3
"""Validate and summarize the block-only Jetson CUDA matrix."""

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_stage_5_7_compatibility import load_detokenizer, percentile, truth

EXPECTED = {
    "cuda_block_sensitive_b16": (6, 1, "sensitive"),
    "cuda_block_full_b16": (28, 3, "full"),
    "cuda_block_full_b32": (28, 3, "full"),
    "cuda_block_mini_b64": (8, 1, "mini"),
    "cuda_block_mini_b128": (8, 1, "mini"),
}
PAIRS = ("clean_vs_resident", "resident_vs_cached", "clean_vs_cached")
REPEAT_FIELDS = (
    "lookup_match_type", "applied_match_type", "source_cache_seq_id", "target_cache_seq_id",
    "worker_seq_id", "evicted_count", "evicted_hash", "first_evicted_seq_id",
    "clean_generated_token_ids", "resident_generated_token_ids", "cached_generated_token_ids",
    "clean_first_token", "resident_first_token", "cached_first_token",
    "clean_vs_resident_max_abs_logit_diff", "resident_vs_cached_max_abs_logit_diff",
    "clean_vs_cached_max_abs_logit_diff", "structural_match", "structural_error_code",
)
TIMING_FIELDS = (
    "canonical_reference_ttft_ms", "cached_ttft_ms", "prefix_build_ms", "seq_copy_ms",
    "unmatched_prefix_eval_ms", "query_eval_ms", "request_prefill_ms",
)


def rate(rows, field):
    return sum(truth(row[field]) for row in rows) / len(rows) if rows else 0.0


def parse_backend(path):
    text = path.read_text(errors="replace")
    found = bool(re.search(r"ggml_cuda_init: found [1-9]\d* CUDA devices", text))
    matches = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", text)
    layers = int(matches[-1][0]) if matches else 0
    good = found and layers > 0
    return {
        "cuda_initialized": found,
        "backend_actual": "CUDA" if good else "CPU",
        "gpu_layers_offloaded": layers,
        "device_orin": bool(re.search(r"Device 0: Orin, compute capability 8\.7", text)),
        "cuda_buffers": all(value in text for value in ("CUDA0 model buffer", "CUDA0 KV buffer", "CUDA0 compute buffer")),
        "cpu_fallback": not good,
    }


def parse_tegrastats(path):
    text = path.read_text(errors="replace")
    def values(pattern):
        return [float(value) for value in re.findall(pattern, text)]
    gr3d = values(r"GR3D_FREQ (\d+)%")
    ram = values(r"RAM (\d+)/")
    swap = values(r"SWAP (\d+)/")
    cpu_temp = values(r"cpu@([0-9.]+)C")
    gpu_temp = values(r"gpu@([0-9.]+)C")
    emc = values(r"EMC_FREQ (\d+)%")
    power = values(r"VDD_IN (\d+)mW")
    return {
        "gr3d_max": max(gr3d, default=0),
        "gr3d_mean": sum(gr3d) / len(gr3d) if gr3d else 0,
        "ram_max_mb": max(ram, default=0),
        "swap_max_mb": max(swap, default=0),
        "cpu_temp_max_c": max(cpu_temp, default=0),
        "gpu_temp_max_c": max(gpu_temp, default=0),
        "emc_max_percent": max(emc, default=0),
        "vdd_in_max_mw": max(power, default=0),
    }


def write_csv(path, rows):
    fields = list(rows[0]) if rows else ["no_data"]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--log-dir", required=True)
    parser.add_argument("--tegrastats-dir", required=True)
    parser.add_argument("--cpu-summary", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(Path(args.csv).open(newline="")))
    groups = defaultdict(list)
    for row in rows:
        groups[(row["case_name"], int(row["repeat_id"]))].append(row)

    errors = []
    backend_rows = []
    for case, (count, repeats, _) in EXPECTED.items():
        for repeat in range(repeats):
            items = groups.get((case, repeat), [])
            log = Path(args.log_dir) / f"{case}_rep{repeat}.log"
            tegra = Path(args.tegrastats_dir) / f"{case}_rep{repeat}.log"
            complete = len(items) == count and [int(row["step"]) for row in items] == list(range(1, count + 1))
            structural = complete and all(truth(row["structural_match"]) for row in items)
            finite = all(all(value.lower() not in {"nan", "inf", "-inf"} for value in row.values()) for row in items)
            block = int(items[0]["block_size"]) if items else 0
            aligned = complete and all(
                int(row["block_aligned_matched_tokens"]) % block == 0
                and (not truth(row["partial_hit"]) or int(row["matched_prefix_tokens"]) % block == 0)
                for row in items
            )
            budget = complete and all(int(row["cached_tokens_after"]) <= int(row["effective_max_cache_tokens"]) for row in items)
            state = parse_backend(log) if log.exists() else {
                "cuda_initialized": False, "backend_actual": "CPU", "gpu_layers_offloaded": 0,
                "device_orin": False, "cuda_buffers": False, "cpu_fallback": True,
            }
            resource = parse_tegrastats(tegra) if tegra.exists() else {
                "gr3d_max": 0, "gr3d_mean": 0, "ram_max_mb": 0, "swap_max_mb": 0,
                "cpu_temp_max_c": 0, "gpu_temp_max_c": 0, "emc_max_percent": 0, "vdd_in_max_mw": 0,
            }
            backend_rows.append({"case_name": case, "repeat_id": repeat, **state, **resource})
            valid = (
                complete and structural and finite and aligned and budget
                and state["backend_actual"] == "CUDA" and state["gpu_layers_offloaded"] > 0
                and state["device_orin"] and state["cuda_buffers"] and not state["cpu_fallback"]
                and resource["gr3d_max"] > 0
            )
            if not valid:
                errors.append(
                    f"{case}/repeat{repeat}: complete={complete} structural={structural} "
                    f"finite={finite} aligned={aligned} budget={budget} backend={state} "
                    f"gr3d_max={resource['gr3d_max']}"
                )

    repeat_status = {}
    for case in ("cuda_block_full_b16", "cuda_block_full_b32"):
        repeats = [groups[(case, repeat)] for repeat in range(3)]
        different = []
        for index in range(28):
            values = [tuple(run[index][field] for field in REPEAT_FIELDS) for run in repeats]
            if len(set(values)) != 1:
                different.append(index + 1)
        repeat_status[case] = not different
        if different:
            errors.append(f"{case}: repeatability steps={different}")

    aggregates = []
    pairwise = []
    for case, (_, _, workload) in EXPECTED.items():
        if workload == "sensitive":
            continue
        items = groups[(case, 0)]
        block = items[0]["block_size"]
        diffs = [max(float(row[f"{pair}_max_abs_logit_diff"]) for pair in PAIRS) for row in items]
        ratios = [sum(float(row[f"{pair}_common_prefix_ratio"]) for pair in PAIRS) / 3 for row in items]
        resource = next(row for row in backend_rows if row["case_name"] == case and row["repeat_id"] == 0)
        aggregate = {
            "workload_type": workload, "block_size": block, "request_count": len(items),
            "full_hits": sum(truth(row["full_hit"]) for row in items),
            "partial_hits": sum(truth(row["partial_hit"]) for row in items),
            "misses": sum(truth(row["complete_miss"]) for row in items),
            "evictions": sum(int(row["evicted_count"]) for row in items),
            "structural_pass_rate": rate(items, "structural_match"),
            "compatibility_run_pass": True,
            "clean_vs_resident_first_token_match_rate": rate(items, "clean_vs_resident_first_token_match"),
            "resident_vs_cached_first_token_match_rate": rate(items, "resident_vs_cached_first_token_match"),
            "clean_vs_cached_first_token_match_rate": rate(items, "clean_vs_cached_first_token_match"),
            "clean_vs_resident_sequence_match_rate": rate(items, "clean_vs_resident_sequence_match"),
            "resident_vs_cached_sequence_match_rate": rate(items, "resident_vs_cached_sequence_match"),
            "clean_vs_cached_sequence_match_rate": rate(items, "clean_vs_cached_sequence_match"),
            "average_generated_common_prefix_ratio": sum(ratios) / len(ratios),
            "max_observed_logit_diff": max(diffs),
            "mean_request_max_logit_diff": sum(diffs) / len(diffs),
            "p50_max_abs_logit_diff": percentile(diffs, .5),
            "p95_max_abs_logit_diff": percentile(diffs, .95),
            "top1_flip_count": sum(not truth(row["clean_vs_cached_first_token_match"]) for row in items),
            "low_margin_request_count": sum(float(row["top1_top2_margin_clean"]) < .1 for row in items),
            "mismatch_request_ids": ";".join(row["step"] for row in items if not truth(row["clean_vs_cached_sequence_match"])),
            "same_layout_repeatability": repeat_status.get(case, "single-run GPU functional validation"),
            "backend_actual": resource["backend_actual"],
            "gpu_layers_offloaded": resource["gpu_layers_offloaded"],
            "gr3d_max": resource["gr3d_max"], "gr3d_mean": resource["gr3d_mean"],
            "ram_max_mb": resource["ram_max_mb"],
            "temperature_max_c": max(resource["cpu_temp_max_c"], resource["gpu_temp_max_c"]),
            "timing_fields_complete": all(all(row[field] != "" for field in TIMING_FIELDS) for row in items),
        }
        aggregates.append(aggregate)
        overlap_field = {
            "clean_vs_resident": "clean_resident_top5_overlap",
            "resident_vs_cached": "resident_cached_top5_overlap",
            "clean_vs_cached": "clean_cached_top5_overlap",
        }
        for pair in PAIRS:
            pairwise.append({
                "workload_type": workload, "block_size": block, "comparison": pair,
                "first_token_match_rate": rate(items, f"{pair}_first_token_match"),
                "sequence_match_rate": rate(items, f"{pair}_sequence_match"),
                "common_prefix_ratio": sum(float(row[f"{pair}_common_prefix_ratio"]) for row in items) / len(items),
                "max_abs_logit_diff": max(float(row[f"{pair}_max_abs_logit_diff"]) for row in items),
                "mean_abs_logit_diff": sum(float(row[f"{pair}_mean_abs_logit_diff"]) for row in items) / len(items),
                "top5_overlap_mean": sum(float(row[overlap_field[pair]]) for row in items) / len(items),
            })

    detokenize = load_detokenizer(args.model)
    names = {"query_tool_plan", "query_tool_plan_no_list", "query_tool_plan_json", "query_tool_plan_chinese_first"}
    sensitive = []
    for case in ("cuda_block_full_b16", "cuda_block_full_b32"):
        for row in groups[(case, 0)]:
            if row["query_name"] in names:
                sensitive.append({
                    "block_size": row["block_size"], "query": row["query_name"],
                    "clean_first": row["clean_first_token"], "resident_first": row["resident_first_token"], "cached_first": row["cached_first_token"],
                    "first_match": row["clean_vs_cached_first_token_match"], "sequence_match": row["clean_vs_cached_sequence_match"],
                    "common_prefix_ratio": row["clean_vs_cached_common_prefix_ratio"],
                    "clean_top1_top2": f"{row['clean_top1_token']}/{row['clean_top2_token']}",
                    "margin": row["top1_top2_margin_clean"], "max_diff": row["clean_vs_cached_max_abs_logit_diff"],
                    "mean_diff": row["clean_vs_cached_mean_abs_logit_diff"], "top5_overlap": row["clean_cached_top5_overlap"],
                    "known_1_zai_flip": {row["clean_first_token"], row["cached_first_token"]} == {"16", "18493"},
                    "clean_text": detokenize(row["clean_generated_token_ids"]),
                    "resident_text": detokenize(row["resident_generated_token_ids"]),
                    "cached_text": detokenize(row["cached_generated_token_ids"]),
                })

    cpu = {
        row["block_size"]: row
        for row in csv.DictReader(Path(args.cpu_summary).open(newline=""))
        if row["workload"] == "full"
    }
    comparisons = []
    for row in aggregates:
        if row["workload_type"] != "full":
            continue
        old = cpu[row["block_size"]]
        comparisons.append({
            "block_size": row["block_size"],
            "cache_counts_equal": (old["full_hits"], old["partial_hits"], old["misses"], old["evictions"])
            == tuple(str(row[key]) for key in ("full_hits", "partial_hits", "misses", "evictions")),
            "cpu_first_match_rate": old["clean_vs_cached_first_token_match_rate"],
            "cuda_first_match_rate": row["clean_vs_cached_first_token_match_rate"],
            "cpu_sequence_match_rate": old["clean_vs_cached_sequence_match_rate"],
            "cuda_sequence_match_rate": row["clean_vs_cached_sequence_match_rate"],
            "cpu_mismatch_ids": old["mismatch_request_ids"], "cuda_mismatch_ids": row["mismatch_request_ids"],
            "cpu_max_diff": old["max_observed_logit_diff"], "cuda_max_diff": row["max_observed_logit_diff"],
        })

    write_csv(output / "block_cuda_aggregate.csv", aggregates)
    write_csv(output / "block_cuda_pairwise.csv", pairwise)
    write_csv(output / "block_cuda_backend_tegrastats.csv", backend_rows)
    write_csv(output / "block_cuda_sensitive_prompts.csv", sensitive)
    write_csv(output / "block_cuda_cpu_comparison.csv", comparisons)
    write_csv(output / "block_cuda_repeatability.csv", [
        {"case_name": case, "same_layout_repeatability": value}
        for case, value in repeat_status.items()
    ])

    md = [
        "# Stage 5.7 Phase 4B Block CUDA Validation", "",
        f"- validation_pass: {str(not errors).lower()}",
        "- Legacy, Block Strict, and diagnostics were not executed.", "",
        "| workload | B | requests | F/P/M | structural | C/R first | R/K first | C/K first | C/K sequence | max diff | mismatch IDs | repeatability | GPU layers | GR3D max/mean |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---:|---:|",
    ]
    for row in aggregates:
        md.append(
            f"| {row['workload_type']} | {row['block_size']} | {row['request_count']} | "
            f"{row['full_hits']}/{row['partial_hits']}/{row['misses']} | {row['structural_pass_rate']:.6f} | "
            f"{row['clean_vs_resident_first_token_match_rate']:.6f} | {row['resident_vs_cached_first_token_match_rate']:.6f} | "
            f"{row['clean_vs_cached_first_token_match_rate']:.6f} | {row['clean_vs_cached_sequence_match_rate']:.6f} | "
            f"{row['max_observed_logit_diff']:.9g} | {row['mismatch_request_ids'] or '-'} | "
            f"{row['same_layout_repeatability']} | {row['gpu_layers_offloaded']} | {row['gr3d_max']:.1f}/{row['gr3d_mean']:.1f} |"
        )
    md += ["", "## CPU/CUDA comparison", "", "| B | cache counts equal | CPU/CUDA first | CPU/CUDA sequence | CPU/CUDA mismatches | CPU/CUDA max diff |", "|---:|---|---|---|---|---|"]
    for row in comparisons:
        md.append(
            f"| {row['block_size']} | {row['cache_counts_equal']} | {row['cpu_first_match_rate']}/{row['cuda_first_match_rate']:.6f} | "
            f"{row['cpu_sequence_match_rate']}/{row['cuda_sequence_match_rate']:.6f} | "
            f"{row['cpu_mismatch_ids'] or '-'}/{row['cuda_mismatch_ids'] or '-'} | {row['cpu_max_diff']}/{row['cuda_max_diff']:.9g} |"
        )
    md += ["", "## Sensitive prompts", "", "| B | query | first C/R/K | first/sequence | margin | max/mean diff | top5 | 1/在 flip | text C / R / K |", "|---:|---|---|---|---:|---:|---:|---|---|"]
    for row in sensitive:
        text = f"{row['clean_text']} / {row['resident_text']} / {row['cached_text']}".replace("|", "\\|")
        md.append(
            f"| {row['block_size']} | {row['query']} | {row['clean_first']}/{row['resident_first']}/{row['cached_first']} | "
            f"{row['first_match']}/{row['sequence_match']} | {float(row['margin']):.9g} | "
            f"{float(row['max_diff']):.9g}/{float(row['mean_diff']):.9g} | {row['top5_overlap']} | "
            f"{row['known_1_zai_flip']} | {text} |"
        )
    if errors:
        md += ["", "## Failures", "", *[f"- {error}" for error in errors]]
    (output / "block_cuda_summary.md").write_text("\n".join(md) + "\n")
    print(f"summary={output / 'block_cuda_summary.md'}")
    print(f"aggregate={output / 'block_cuda_aggregate.csv'}")
    if errors:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
