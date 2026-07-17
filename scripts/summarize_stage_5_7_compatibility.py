#!/usr/bin/env python3
"""Validate and summarize Stage 5.7 resident-cache compatibility results."""

import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path


EXPECTED_ROWS = {
    "compatibility_full_b16": 28,
    "compatibility_full_b32": 28,
    "compatibility_mini_b64": 8,
    "compatibility_mini_b128": 8,
}
REPEAT_FIELDS = [
    "lookup_match_type", "applied_match_type", "cache_seq_id", "worker_seq_id",
    "source_cache_seq_id", "target_cache_seq_id", "evicted", "evicted_count",
    "evicted_hash", "first_evicted_seq_id", "clean_generated_token_ids",
    "resident_generated_token_ids", "cached_generated_token_ids", "clean_first_token",
    "resident_first_token", "cached_first_token", "clean_vs_resident_max_abs_logit_diff",
    "resident_vs_cached_max_abs_logit_diff", "clean_vs_cached_max_abs_logit_diff",
    "clean_vs_resident_first_token_match", "resident_vs_cached_first_token_match",
    "clean_vs_cached_first_token_match", "structural_match", "structural_error_code",
]
PAIR_FIELDS = {
    "clean_vs_resident": "clean_vs_resident",
    "resident_vs_cached": "resident_vs_cached",
    "clean_vs_cached": "clean_vs_cached",
}


def truth(value):
    return str(value).lower() in {"1", "true", "yes"}


def rate(rows, field):
    return sum(truth(row[field]) for row in rows) / len(rows) if rows else 0.0


def percentile(values, quantile):
    values = sorted(values)
    return values[int(quantile * (len(values) - 1))] if values else 0.0


def log_path(log_dir, case, repeat):
    if case.startswith("compatibility_full_") or case.startswith("compatibility_mini_"):
        return log_dir / f"{case}_rep{repeat}.log"
    return log_dir / f"{case}.log"


def completed_groups(rows, log_dir):
    groups = defaultdict(list)
    for row in rows:
        groups[(row["case_name"], int(row["repeat_id"]))].append(row)
    complete, ignored = {}, []
    for key, items in groups.items():
        expected = EXPECTED_ROWS.get(key[0], 6)
        log = log_path(log_dir, *key)
        text = log.read_text(errors="replace") if log.exists() else ""
        ordered = [int(item["step"]) for item in items] == list(range(1, expected + 1))
        if key[0] == "block_strict_sensitive_b16":
            ended = "[compatibility final]" in text and "strict_same_plan_all_match=false" in text
        elif key[0].startswith("legacy_"):
            ended = "[final correctness]" in text
        else:
            ended = "compatibility_run_pass=true" in text
        if len(items) == expected and ordered and ended:
            complete[key] = items
        else:
            ignored.append((key[0], key[1], len(items), expected, ended))
    return complete, ignored


def repeatability(complete):
    failures = []
    status = {}
    for case in ("compatibility_full_b16", "compatibility_full_b32"):
        reps = [complete.get((case, repeat)) for repeat in range(3)]
        if any(rep is None for rep in reps):
            status[case] = False
            failures.append(f"{case}: missing complete repeat")
            continue
        different = []
        for index in range(EXPECTED_ROWS[case]):
            values = [tuple(rep[index][field] for field in REPEAT_FIELDS) for rep in reps]
            if len(set(values)) != 1:
                different.append(index + 1)
        status[case] = not different
        if different:
            failures.append(f"{case}: different steps {different}")
    return status, failures


def backend_status(log_dir, requested_ngl):
    text = "\n".join(path.read_text(errors="replace") for path in sorted(log_dir.glob("*.log")))
    cuda_failed = bool(re.search(r"CUDA.*failed|failed to initialize CUDA", text, re.I))
    device_found = bool(re.search(r"found [1-9]\d* CUDA devices?|device .*CUDA", text, re.I))
    offloads = [int(value) for value in re.findall(r"offload(?:ed|ing) (\d+) (?:repeating )?layers?", text, re.I)]
    gpu_layers = max(offloads, default=0)
    initialized = device_found and not cuda_failed
    actual = "CUDA" if initialized and gpu_layers > 0 else "CPU"
    return {
        "backend_requested": "CUDA" if requested_ngl > 0 else "CPU",
        "backend_actual": actual,
        "gpu_layers_requested": requested_ngl,
        "gpu_layers_offloaded": gpu_layers,
        "cuda_initialized": initialized,
        "cpu_fallback": requested_ngl > 0 and actual == "CPU",
        "cuda_initialization_failed": cuda_failed,
    }


def load_detokenizer(model):
    if not model:
        return lambda value: "(model not supplied; token IDs retained)"
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo / "third_party/llama.cpp/gguf-py"))
    from gguf import GGUFReader  # pylint: disable=import-error,import-outside-toplevel
    tokens = GGUFReader(model, "r").fields["tokenizer.ggml.tokens"]
    byte_values = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    codepoints = byte_values[:]
    extra = 0
    for value in range(256):
        if value not in byte_values:
            byte_values.append(value)
            codepoints.append(256 + extra)
            extra += 1
    decoder = {chr(code): value for value, code in zip(byte_values, codepoints)}

    def detokenize(value):
        raw = bytearray()
        for token_id in (int(item) for item in value.split(";") if item):
            piece = tokens.contents(token_id)
            raw.extend(decoder.get(char, ord("?")) for char in piece)
        return raw.decode("utf-8", "replace")
    return detokenize


def aggregate_case(case, rows, repeatable, backend_actual):
    max_diffs = [max(float(row[f"{pair}_max_abs_logit_diff"]) for pair in PAIR_FIELDS) for row in rows]
    common_ratios = [sum(float(row[f"{pair}_common_prefix_ratio"]) for pair in PAIR_FIELDS) / 3.0 for row in rows]
    mismatches = [row["step"] for row in rows if not truth(row["clean_vs_cached_sequence_match"])]
    return {
        "workload": "full" if "_full_" in case else "mini",
        "block_size": rows[0]["block_size"],
        "request_count": len(rows),
        "full_hits": sum(truth(row["full_hit"]) for row in rows),
        "partial_hits": sum(truth(row["partial_hit"]) for row in rows),
        "misses": sum(truth(row["complete_miss"]) for row in rows),
        "evictions": sum(int(row["evicted_count"]) for row in rows),
        "structural_pass_rate": rate(rows, "structural_match"),
        "clean_vs_resident_first_token_match_rate": rate(rows, "clean_vs_resident_first_token_match"),
        "resident_vs_cached_first_token_match_rate": rate(rows, "resident_vs_cached_first_token_match"),
        "clean_vs_cached_first_token_match_rate": rate(rows, "clean_vs_cached_first_token_match"),
        "clean_vs_resident_sequence_match_rate": rate(rows, "clean_vs_resident_sequence_match"),
        "resident_vs_cached_sequence_match_rate": rate(rows, "resident_vs_cached_sequence_match"),
        "clean_vs_cached_sequence_match_rate": rate(rows, "clean_vs_cached_sequence_match"),
        "average_generated_common_prefix_ratio": sum(common_ratios) / len(common_ratios),
        "max_observed_logit_diff": max(max_diffs, default=0.0),
        "mean_request_max_logit_diff": sum(max_diffs) / len(max_diffs),
        "p50_max_abs_logit_diff": percentile(max_diffs, 0.50),
        "p95_max_abs_logit_diff": percentile(max_diffs, 0.95),
        "top1_flip_count": sum(not truth(row["clean_vs_cached_first_token_match"]) for row in rows),
        "low_margin_request_count": sum(float(row["top1_top2_margin_clean"]) < 0.1 for row in rows),
        "mismatch_request_ids": ";".join(mismatches),
        "same_layout_repeatability": repeatable if "_full_" in case else "single-run mini validation",
        "backend_actual": backend_actual,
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
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--ngl", type=int, default=0)
    parser.add_argument("--model")
    args = parser.parse_args()
    output, log_dir = Path(args.output_dir), Path(args.log_dir)
    output.mkdir(parents=True, exist_ok=True)
    with Path(args.csv).open(newline="") as handle:
        all_rows = list(csv.DictReader(handle))
    complete, ignored = completed_groups(all_rows, log_dir)
    repeat_status, repeat_failures = repeatability(complete)
    required = [("compatibility_full_b16", i) for i in range(3)] + [("compatibility_full_b32", i) for i in range(3)] + [("compatibility_mini_b64", 0), ("compatibility_mini_b128", 0)]
    missing = [key for key in required if key not in complete]
    structural = all(truth(row["structural_match"]) for key in required for row in complete.get(key, [])) and not missing
    backend = backend_status(log_dir, args.ngl)
    aggregates = []
    for case in EXPECTED_ROWS:
        rows = complete.get((case, 0), [])
        if rows:
            repeatable = repeat_status.get(case, "single-run mini validation")
            aggregates.append(aggregate_case(case, rows, repeatable, backend["backend_actual"]))
    write_csv(output / "compatibility_aggregate.csv", aggregates)

    pairwise = []
    for case in EXPECTED_ROWS:
        rows = complete.get((case, 0), [])
        for label, prefix in PAIR_FIELDS.items():
            if rows:
                pairwise.append({"workload": "full" if "_full_" in case else "mini", "block_size": rows[0]["block_size"], "comparison": label,
                                 "first_token_match_rate": rate(rows, f"{prefix}_first_token_match"), "sequence_match_rate": rate(rows, f"{prefix}_sequence_match"),
                                 "average_common_prefix_ratio": sum(float(row[f"{prefix}_common_prefix_ratio"]) for row in rows) / len(rows),
                                 "max_abs_logit_diff": max(float(row[f"{prefix}_max_abs_logit_diff"]) for row in rows),
                                 "mean_abs_logit_diff": sum(float(row[f"{prefix}_mean_abs_logit_diff"]) for row in rows) / len(rows)})
    write_csv(output / "compatibility_pairwise.csv", pairwise)

    margin_rows = []
    for case in EXPECTED_ROWS:
        rows = complete.get((case, 0), [])
        for label, lower, upper in (("margin_lt_0.1", 0.0, 0.1), ("margin_0.1_to_0.5", 0.1, 0.5), ("margin_ge_0.5", 0.5, float("inf"))):
            subset = [row for row in rows if lower <= float(row["top1_top2_margin_clean"]) < upper]
            flips = sum(not truth(row["clean_vs_cached_first_token_match"]) for row in subset)
            if rows:
                margin_rows.append({"workload": "full" if "_full_" in case else "mini", "block_size": rows[0]["block_size"], "margin_bucket": label,
                                    "request_count": len(subset), "top1_flip_count": flips, "flip_rate": flips / len(subset) if subset else 0.0})
    write_csv(output / "compatibility_margin_buckets.csv", margin_rows)

    detokenize = load_detokenizer(args.model)
    sensitive_names = {"query_tool_plan", "query_tool_plan_no_list", "query_tool_plan_json", "query_tool_plan_chinese_first"}
    sensitive = []
    for case in ("compatibility_full_b16", "compatibility_full_b32"):
        for row in complete.get((case, 0), []):
            if row["query_name"] in sensitive_names:
                sensitive.append({"block_size": row["block_size"], "query": row["query_name"], "clean_first_token": row["clean_first_token"],
                                  "resident_first_token": row["resident_first_token"], "cached_first_token": row["cached_first_token"],
                                  "first_token_match": row["clean_vs_cached_first_token_match"], "sequence_exact_match": row["clean_vs_cached_sequence_match"],
                                  "clean_top1_top2": f"{row['clean_top1_token']}/{row['clean_top2_token']}", "resident_top1_top2": f"{row['resident_top1_token']}/{row['resident_top2_token']}",
                                  "cached_top1_top2": f"{row['cached_top1_token']}/{row['cached_top2_token']}", "clean_margin": row["top1_top2_margin_clean"],
                                  "max_logit_diff": row["clean_vs_cached_max_abs_logit_diff"],
                                  "known_16_18493_flip": {row["clean_first_token"], row["cached_first_token"]} == {"16", "18493"},
                                  "clean_text": detokenize(row["clean_generated_token_ids"]), "resident_text": detokenize(row["resident_generated_token_ids"]),
                                  "cached_text": detokenize(row["cached_generated_token_ids"])})
    write_csv(output / "compatibility_sensitive_prompts.csv", sensitive)

    legacy_exact = complete.get(("legacy_exact", 0), [])
    legacy_partial = complete.get(("legacy_partial", 0), [])
    strict = complete.get(("block_strict_sensitive_b16", 0), [])
    compat_sensitive = complete.get(("block_compat_sensitive_b16", 0), [])
    compatibility_pass = structural and all(repeat_status.values())
    md = ["# Stage 5.7 Phase 3 Compatibility Evaluation", "", "## Contract gates", "",
          f"- structural_all_pass: `{str(structural).lower()}`", f"- same_layout_repeatability_all_pass: `{str(all(repeat_status.values())).lower()}`",
          f"- compatibility_run_pass: `{str(compatibility_pass).lower()}`", f"- ignored_partial_artifacts: `{ignored or 'none'}`",
          f"- missing_required_runs: `{missing or 'none'}`", "", "## Backend facts", ""]
    md += [f"- {key}: `{str(value).lower() if isinstance(value, bool) else value}`" for key, value in backend.items()]
    md += ["", "These are CPU functional-compatibility results, not a CUDA performance sweep or block-size selection.", "", "## Functional and numerical matrix", "",
           "| workload | B | requests | F/P/M | evictions | structural | C/R first | R/K first | C/K first | C/R seq | R/K seq | C/K seq | common prefix | max diff | p50/p95 | flips | mismatch IDs | repeatability |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    for row in aggregates:
        md.append(f"| {row['workload']} | {row['block_size']} | {row['request_count']} | {row['full_hits']}/{row['partial_hits']}/{row['misses']} | {row['evictions']} | {row['structural_pass_rate']:.6f} | {row['clean_vs_resident_first_token_match_rate']:.6f} | {row['resident_vs_cached_first_token_match_rate']:.6f} | {row['clean_vs_cached_first_token_match_rate']:.6f} | {row['clean_vs_resident_sequence_match_rate']:.6f} | {row['resident_vs_cached_sequence_match_rate']:.6f} | {row['clean_vs_cached_sequence_match_rate']:.6f} | {row['average_generated_common_prefix_ratio']:.6f} | {row['max_observed_logit_diff']:.9g} | {row['p50_max_abs_logit_diff']:.9g}/{row['p95_max_abs_logit_diff']:.9g} | {row['top1_flip_count']} | {row['mismatch_request_ids'] or '-'} | {row['same_layout_repeatability']} |")
    md += ["", "## Legacy and strict diagnostics", "",
           f"- Legacy Exact F/P/M: `{sum(truth(r['full_hit']) for r in legacy_exact)}/{sum(truth(r['partial_hit']) for r in legacy_exact)}/{sum(truth(r['complete_miss']) for r in legacy_exact)}`, all_match=`{str(all(truth(r['match']) for r in legacy_exact)).lower()}`.",
           f"- Legacy Partial F/P/M: `{sum(truth(r['full_hit']) for r in legacy_partial)}/{sum(truth(r['partial_hit']) for r in legacy_partial)}/{sum(truth(r['complete_miss']) for r in legacy_partial)}`, mismatch retained=`{str(any(not truth(r['match']) for r in legacy_partial)).lower()}`.",
           f"- Strict B=16 expected diagnostic failure retained: `{str(bool(strict) and not all(truth(r['strict_same_plan_match']) for r in strict)).lower()}`.",
           f"- Compatibility sensitive structural pass: `{str(bool(compat_sensitive) and all(truth(r['structural_match']) for r in compat_sensitive)).lower()}`.",
           "", "## Margin buckets", "", "| workload | B | bucket | requests | flips | rate |", "|---|---:|---|---:|---:|---:|"]
    for row in margin_rows:
        md.append(f"| {row['workload']} | {row['block_size']} | {row['margin_bucket']} | {row['request_count']} | {row['top1_flip_count']} | {row['flip_rate']:.6f} |")
    md += ["", "## Sensitive prompt and variants", "", "| B | query | clean/resident/cached | first/sequence match | top1/top2 C-R-K | clean margin | max diff | 16/18493 flip | generated text C / R / K |", "|---:|---|---|---|---|---:|---:|---|---|"]
    for row in sensitive:
        texts = f"{row['clean_text']} / {row['resident_text']} / {row['cached_text']}".replace("|", "\\|")
        md.append(f"| {row['block_size']} | {row['query']} | {row['clean_first_token']}/{row['resident_first_token']}/{row['cached_first_token']} | {row['first_token_match']}/{row['sequence_exact_match']} | {row['clean_top1_top2']} - {row['resident_top1_top2']} - {row['cached_top1_top2']} | {float(row['clean_margin']):.9g} | {float(row['max_logit_diff']):.9g} | {row['known_16_18493_flip']} | {texts} |")
    if repeat_failures:
        md += ["", "## Repeatability failures", "", *[f"- {failure}" for failure in repeat_failures]]
    (output / "compatibility_summary.md").write_text("\n".join(md) + "\n")
    print(f"summary={output / 'compatibility_summary.md'}")
    print(f"aggregate={output / 'compatibility_aggregate.csv'}")
    print(f"pairwise={output / 'compatibility_pairwise.csv'}")
    print(f"sensitive={output / 'compatibility_sensitive_prompts.csv'}")
    if not compatibility_pass or missing:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
