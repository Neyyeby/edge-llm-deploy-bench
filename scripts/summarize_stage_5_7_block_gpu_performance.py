#!/usr/bin/env python3
"""Audit and summarize the isolated Stage 5.7 Block CUDA performance sweep."""

import argparse
import csv
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path


PATHS = ("monolithic", "canonical", "cached")
BLOCKS = (16, 32, 64, 128)


def truth(value):
    return str(value).lower() in {"1", "true", "yes"}


def number(value, default=math.nan):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def percentile(values, q):
    values = sorted(v for v in values if math.isfinite(v))
    if not values:
        return math.nan
    position = (len(values) - 1) * q
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return values[lower]
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def describe(values):
    values = [v for v in values if math.isfinite(v)]
    if not values:
        return {key: math.nan for key in
                ("count", "mean", "median", "stddev", "cv", "min", "max", "p50", "p95")}
    mean = statistics.fmean(values)
    stddev = statistics.pstdev(values) if len(values) > 1 else 0.0
    return {
        "count": len(values), "mean": mean, "median": statistics.median(values),
        "stddev": stddev, "cv": stddev / mean if mean else math.nan,
        "min": min(values), "max": max(values),
        "p50": percentile(values, .50), "p95": percentile(values, .95),
    }


def prefixed_stats(values, prefix):
    """Return the complete required descriptive-statistics set with a prefix."""
    return {f"{prefix}_{key}": value for key, value in describe(values).items()}


def ratio(numerator, denominator):
    return numerator / denominator if denominator and math.isfinite(denominator) else math.nan


def write_csv(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else ["no_data"])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            normalized = {}
            for key in fields:
                value = row.get(key, "")
                normalized[key] = "N/A" if isinstance(value, float) and math.isnan(value) else value
            writer.writerow(normalized)


def parse_backend(path):
    text = path.read_text(errors="replace") if path.exists() else ""
    layers = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", text)
    offloaded, total = (map(int, layers[-1])) if layers else (0, 0)
    cuda = bool(re.search(r"ggml_cuda_init: found [1-9]\d* CUDA devices", text))
    return {
        "cuda_initialized": cuda,
        "backend_actual": "CUDA" if cuda and offloaded else "CPU",
        "gpu_layers_offloaded": offloaded,
        "gpu_layers_total": total,
        "device_orin": bool(re.search(r"Device 0: Orin, compute capability 8\.7", text)),
        "cuda_buffers": all(token in text for token in
                            ("CUDA0 model buffer", "CUDA0 KV buffer", "CUDA0 compute buffer")),
        "cpu_fallback": not (cuda and offloaded),
        "structural_all_pass": "[performance final] structural_all_pass=true" in text,
        "extra_reference_runs_zero": "extra_reference_runs=0" in text,
    }


def parse_tegrastats(path):
    text = path.read_text(errors="replace") if path.exists() else ""

    def values(pattern):
        return [float(value) for value in re.findall(pattern, text)]

    gr3d = values(r"GR3D_FREQ (\d+)%")
    ram = values(r"RAM (\d+)/")
    swap = values(r"SWAP (\d+)/")
    cpu_temp = values(r"cpu@([0-9.]+)C")
    gpu_temp = values(r"gpu@([0-9.]+)C")
    all_temp = values(r"[A-Za-z0-9_]+@([0-9.]+)C")
    emc = values(r"EMC_FREQ (\d+)%")
    power = values(r"VDD_IN (\d+)mW")
    cpu_groups = re.findall(r"CPU \[([^]]+)\]", text)
    cpu_util = []
    for group in cpu_groups:
        cpu_util.extend(float(value) for value in re.findall(r"(\d+)%@", group))
    return {
        "tegrastats_samples": len(gr3d),
        "gr3d_mean": statistics.fmean(gr3d) if gr3d else math.nan,
        "gr3d_max": max(gr3d, default=math.nan),
        "ram_mean_mib": statistics.fmean(ram) if ram else math.nan,
        "ram_max_mib": max(ram, default=math.nan),
        "swap_max_mib": max(swap, default=math.nan),
        "cpu_temperature_mean_c": statistics.fmean(cpu_temp) if cpu_temp else math.nan,
        "cpu_temperature_max_c": max(cpu_temp, default=math.nan),
        "gpu_temperature_mean_c": statistics.fmean(gpu_temp) if gpu_temp else math.nan,
        "gpu_temperature_max_c": max(gpu_temp, default=math.nan),
        "temperature_mean_c": statistics.fmean(all_temp) if all_temp else math.nan,
        "temperature_max_c": max(all_temp, default=math.nan),
        "emc_mean_percent": statistics.fmean(emc) if emc else math.nan,
        "emc_max_percent": max(emc, default=math.nan),
        "cpu_utilization_mean_percent": statistics.fmean(cpu_util) if cpu_util else math.nan,
        "power_mean_mw": statistics.fmean(power) if power else math.nan,
        "power_max_mw": max(power, default=math.nan),
    }


def read_rows(path):
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def validate_case(csv_path, log_path, tegra_path, expected_path, block, expected_count=28,
                  expected_cache_csv=None):
    errors = []
    rows = read_rows(csv_path) if csv_path.exists() else []
    backend = parse_backend(log_path)
    resource = parse_tegrastats(tegra_path)
    if len(rows) != expected_count:
        errors.append(f"row_count={len(rows)} expected={expected_count}")
    if rows and [int(row["request_id"]) for row in rows] != list(range(1, expected_count + 1)):
        errors.append("request_id sequence invalid")
    if rows and any(row["performance_path"] != expected_path for row in rows):
        errors.append("performance_path mismatch")
    if rows and any(int(row["block_size"]) != block for row in rows):
        errors.append("block_size mismatch")
    if rows and not all(truth(row["structural_match"]) for row in rows):
        errors.append("structural request failure")
    if any(any(str(value).lower() in {"nan", "inf", "-inf"} for value in row.values()) for row in rows):
        errors.append("NaN/Inf in request CSV")
    if expected_path != "cached" and rows:
        cache_fields = ("lookup_result", "matched_blocks", "matched_tokens", "reuse_ratio",
                        "cache_entries_before", "cache_entries_after", "cached_tokens_before",
                        "cached_tokens_after")
        if any(any(row[field] not in {"", "N/A"} for field in cache_fields) for row in rows):
            errors.append("no-cache path emitted cache data")
    if expected_path == "cached" and rows:
        if any(int(row["matched_tokens"]) % block != 0
               for row in rows if row["lookup_result"] == "partial_hit"):
            errors.append("partial match is not block aligned")
        if expected_cache_csv and expected_cache_csv.exists():
            reference = [row for row in read_rows(expected_cache_csv)
                         if row["case_name"] == "cuda_block_full_b16"
                         and int(row["repeat_id"]) == 0]
            actual = [(row["lookup_result"], int(row["matched_tokens"]), int(row["matched_blocks"]))
                      for row in rows]
            expected = [(row["applied_match_type"], int(row["matched_prefix_tokens"]),
                         int(row["matched_blocks"])) for row in reference]
            if actual != expected:
                errors.append("cached hit sequence differs from Phase 4B B16")
    if backend["backend_actual"] != "CUDA" or backend["gpu_layers_offloaded"] != 25:
        errors.append("CUDA/25-layer gate failed")
    if not backend["device_orin"] or not backend["cuda_buffers"] or backend["cpu_fallback"]:
        errors.append("Orin/buffer/fallback gate failed")
    if not backend["structural_all_pass"] or not backend["extra_reference_runs_zero"]:
        errors.append("performance final gate failed")
    if not math.isfinite(resource["gr3d_max"]) or resource["gr3d_max"] <= 0:
        errors.append("tegrastats GR3D gate failed")
    return errors, rows, backend, resource


def partial_bucket(reuse):
    if reuse <= .25:
        return "partial_(0,0.25]"
    if reuse <= .50:
        return "partial_(0.25,0.50]"
    if reuse <= .75:
        return "partial_(0.50,0.75]"
    return "partial_(0.75,1.00]"


def prefix_length_bucket(tokens):
    tokens = int(tokens)
    if tokens <= 64:
        return "<=64"
    if tokens <= 128:
        return "(64,128]"
    if tokens <= 256:
        return "(128,256]"
    return ">256"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir")
    parser.add_argument("--output-dir")
    parser.add_argument("--phase4b-summary",
                        default="outputs/stage_5_7_block_cuda_validation/summary/block_cuda_aggregate.csv")
    parser.add_argument("--validate-case", action="store_true")
    parser.add_argument("--csv")
    parser.add_argument("--log")
    parser.add_argument("--tegrastats")
    parser.add_argument("--path", choices=PATHS)
    parser.add_argument("--block", type=int)
    parser.add_argument("--expected-count", type=int, default=28)
    parser.add_argument("--expected-cache-csv")
    parser.add_argument("--print-tegrastats-max-temperature", action="store_true")
    parser.add_argument("--audit-b64-smoke", nargs=2, metavar=("CSV1", "CSV2"))
    args = parser.parse_args()

    if args.print_tegrastats_max_temperature:
        maximum = parse_tegrastats(Path(args.tegrastats))["temperature_max_c"]
        if not math.isfinite(maximum):
            return 1
        print(f"{maximum:.3f}")
        return 0

    if args.audit_b64_smoke:
        first_rows = read_rows(Path(args.audit_b64_smoke[0]))
        second_rows = read_rows(Path(args.audit_b64_smoke[1]))
        fields = ("request_id", "lookup_result", "matched_blocks", "matched_tokens",
                  "cache_entries_before", "cache_entries_after", "cached_tokens_before",
                  "cached_tokens_after", "evicted", "admission_result")
        first_decisions = [tuple(row[field] for field in fields) for row in first_rows]
        second_decisions = [tuple(row[field] for field in fields) for row in second_rows]
        errors = []
        if len(first_rows) != 28 or len(second_rows) != 28:
            errors.append("B64 smoke row count is not 28/28")
        if first_decisions != second_decisions:
            errors.append("B64 smoke cache decisions differ")
        for label, rows in (("first", first_rows), ("second", second_rows)):
            short = [row for row in rows if int(row["prefix_tokens"]) < 64]
            if not short:
                errors.append(f"{label} B64 smoke has no short-prefix samples")
            for row in short:
                if row["lookup_result"] != "miss" or row["admission_result"] != "rejected":
                    errors.append(f"{label} short prefix was not an uncached rejected miss")
                if (row["cache_entries_before"] != row["cache_entries_after"]
                        or row["cached_tokens_before"] != row["cached_tokens_after"]):
                    errors.append(f"{label} short prefix changed cache occupancy")
        if errors:
            print("; ".join(errors), file=sys.stderr)
            return 1
        print("b64_smoke_repeatability=true")
        return 0

    if args.validate_case:
        errors, *_ = validate_case(Path(args.csv), Path(args.log), Path(args.tegrastats),
                                   args.path, args.block, args.expected_count,
                                   Path(args.expected_cache_csv) if args.expected_cache_csv else None)
        if errors:
            print("; ".join(errors), file=sys.stderr)
            return 1
        print("case_valid=true")
        return 0

    root = Path(args.input_dir)
    output = Path(args.output_dir)
    manifest_path = root / "run_manifest.csv"
    manifest = read_rows(manifest_path)
    formal = [row for row in manifest if row["kind"] == "formal" and row["status"] == "complete"]
    unique = {}
    duplicate_complete_keys = []
    for row in formal:
        key = (int(row["block_size"]), row["performance_path"], int(row["repeat_id"]))
        if key in unique:
            duplicate_complete_keys.append(key)
        unique[key] = row
    formal = list(unique.values())

    audit = []
    request_by_key = {}
    raw_request_records = []
    resource_rows = []
    run_rows = []
    valid_keys = set()
    errors = []
    errors.extend(f"duplicate completed formal case B{block}/{path}/repeat{repeat}"
                  for block, path, repeat in duplicate_complete_keys)
    for row in sorted(formal, key=lambda item: int(item["run_order"])):
        block = int(row["block_size"])
        path = row["performance_path"]
        repeat = int(row["repeat_id"])
        tegra_log_path = row.get("tegrastats_log_path") or row.get("tegrastats_path")
        csv_path, log_path, tegra_path = map(Path, (row["csv_path"], row["log_path"], tegra_log_path))
        case_errors, requests, backend, resource = validate_case(
            csv_path, log_path, tegra_path, path, block)
        audit.append({**row, "audit_pass": not case_errors, "audit_errors": "; ".join(case_errors)})
        errors.extend(f"B{block}/{path}/repeat{repeat}: {item}" for item in case_errors)
        if case_errors:
            continue
        valid_keys.add((block, path, repeat))
        runtime_seconds = number(row["runtime_seconds"])
        resource["energy_joules"] = (resource["power_mean_mw"] / 1000.0 * runtime_seconds
                                      if math.isfinite(resource["power_mean_mw"]) else math.nan)
        resource_row = {"block_size": block, "performance_path": path, "repeat_id": repeat,
                        "runtime_seconds": runtime_seconds,
                        "start_temperature_c": number(row.get("pre_start_temperature_c",
                                                               row.get("start_temperature_c"))),
                        **backend, **resource,
                        "thermal_valid": (math.isfinite(resource["temperature_max_c"])
                                          and resource["temperature_max_c"] <= 75.0),
                        "thermal_invalid": (not math.isfinite(resource["temperature_max_c"])
                                            or resource["temperature_max_c"] > 75.0),
                        "energy_method": "tegrastats sampled energy estimate"}
        resource_rows.append(resource_row)
        ttfts = [number(item["ttft_ms"]) for item in requests]
        hit_ttfts = [number(item["ttft_ms"]) for item in requests
                     if path == "cached" and item["lookup_result"] in {"full_hit", "partial_hit"}]
        full_hit_ttfts = [number(item["ttft_ms"]) for item in requests
                          if path == "cached" and item["lookup_result"] == "full_hit"]
        partial_hit_ttfts = [number(item["ttft_ms"]) for item in requests
                             if path == "cached" and item["lookup_result"] == "partial_hit"]
        miss_ttfts = [number(item["ttft_ms"]) for item in requests
                      if path == "cached" and item["lookup_result"] == "miss"]
        prefix_prefill = [number(item["prefix_prefill_ms"] or item["suffix_prefill_ms"])
                          for item in requests]
        summary = describe(ttfts)
        run_rows.append({
            "block_size": block, "performance_path": path, "repeat_id": repeat,
            "repeat_count": 1, "request_count": len(requests), "mean_ttft_ms": summary["mean"],
            "p50_ttft_ms": summary["p50"], "p95_ttft_ms": summary["p95"],
            "cached_hit_mean_ttft_ms": describe(hit_ttfts)["mean"],
            "prefix_prefill_mean_ms": describe(prefix_prefill)["mean"],
            "cached_full_hit_mean_ttft_ms": describe(full_hit_ttfts)["mean"],
            "cached_partial_hit_mean_ttft_ms": describe(partial_hit_ttfts)["mean"],
            "cached_miss_mean_ttft_ms": describe(miss_ttfts)["mean"],
            "total_runtime_seconds": runtime_seconds, **backend, **resource,
            **prefixed_stats(ttfts, "ttft"),
            **prefixed_stats(hit_ttfts, "cached_hit_ttft"),
        })
        for item in requests:
            request_by_key[(block, repeat, int(item["request_id"]), path)] = item
            raw_request_records.append({
                "case_name": row["case_name"], "run_order": row["run_order"],
                "block_size": block, "performance_path": path, "repeat_id": repeat,
                **item, "backend_actual": backend["backend_actual"],
                "gpu_layers_offloaded": backend["gpu_layers_offloaded"],
                "cuda_initialized": backend["cuda_initialized"],
                "cpu_fallback": backend["cpu_fallback"],
                "device_orin": backend["device_orin"],
                "gr3d_mean": resource["gr3d_mean"], "gr3d_max": resource["gr3d_max"],
                "ram_max_mib": resource["ram_max_mib"],
                "cpu_temperature_max_c": resource["cpu_temperature_max_c"],
                "gpu_temperature_max_c": resource["gpu_temperature_max_c"],
                "temperature_max_c": resource["temperature_max_c"],
                "power_mean_mw": resource["power_mean_mw"],
            })

    required = {(block, path, repeat) for block in BLOCKS for path in PATHS for repeat in (1, 2, 3)}
    missing = sorted(required - valid_keys)
    errors.extend(f"missing formal case B{block}/{path}/repeat{repeat}" for block, path, repeat in missing)

    raw_request_records.sort(key=lambda item: (
        int(item["block_size"]), item["performance_path"],
        int(item["request_id"]), int(item["repeat_id"])))
    repeat_aggregated_requests = []
    raw_groups = defaultdict(list)
    for item in raw_request_records:
        raw_groups[(int(item["block_size"]), item["performance_path"],
                    int(item["request_id"]))].append(item)
    aggregate_metrics = (
        "ttft_ms", "prefix_prefill_ms", "lookup_ms", "seq_copy_ms",
        "suffix_prefill_ms", "prefix_build_ms", "query_eval_ms", "decode_ms",
        "total_request_ms", "gr3d_mean", "ram_max_mib", "temperature_max_c",
        "power_mean_mw")
    for (block, path, request_id), items in sorted(raw_groups.items()):
        first = items[0]
        aggregate = {
            "block_size": block, "performance_path": path, "request_id": request_id,
            "repeat_count": len(items), "prefix_id": first["prefix_id"],
            "query_id": first["query_id"], "prefix_tokens": first["prefix_tokens"],
            "query_tokens": first["query_tokens"], "lookup_result": first["lookup_result"],
            "matched_blocks": first["matched_blocks"], "matched_tokens": first["matched_tokens"],
            "reuse_ratio": first["reuse_ratio"], "admission_result": first["admission_result"],
            "structural_all_pass": all(truth(item["structural_match"]) for item in items),
            "backend_actual": first["backend_actual"],
            "gpu_layers_offloaded": first["gpu_layers_offloaded"],
        }
        for metric in aggregate_metrics:
            aggregate.update(prefixed_stats([number(item.get(metric)) for item in items], metric))
        repeat_aggregated_requests.append(aggregate)

    joined = []
    cached_keys = sorted(key for key in request_by_key if key[3] == "cached")
    resources = {(int(row["block_size"]), row["performance_path"], int(row["repeat_id"])): row
                 for row in resource_rows}
    for block, repeat, request_id, _ in cached_keys:
        cached = request_by_key[(block, repeat, request_id, "cached")]
        mono = request_by_key.get((block, repeat, request_id, "monolithic"))
        canonical = request_by_key.get((block, repeat, request_id, "canonical"))
        if not mono or not canonical:
            continue
        mono_ttft = number(mono["ttft_ms"])
        canonical_ttft = number(canonical["ttft_ms"])
        cached_ttft = number(cached["ttft_ms"])
        hit_type = cached["lookup_result"]
        reuse = number(cached["reuse_ratio"])
        category = hit_type
        if hit_type == "partial_hit":
            category = partial_bucket(reuse)
        joined.append({
            "block_size": block, "repeat_id": repeat, "request_id": request_id,
            "prefix_id": cached["prefix_id"], "query_id": cached["query_id"],
            "prefix_tokens": cached["prefix_tokens"], "query_tokens": cached["query_tokens"],
            "segment_count": canonical["segment_count"], "hit_type": hit_type,
            "hit_category": category, "reuse_ratio": reuse,
            "matched_tokens": cached["matched_tokens"], "matched_blocks": cached["matched_blocks"],
            "evicted": cached["evicted"], "admission_result": cached["admission_result"],
            "monolithic_ttft_ms": mono_ttft, "canonical_ttft_ms": canonical_ttft,
            "cached_ttft_ms": cached_ttft,
            "canonicalization_overhead_ms": canonical_ttft - mono_ttft,
            "canonicalization_overhead_ratio": ratio(canonical_ttft, mono_ttft),
            "same_plan_saved_ms": canonical_ttft - cached_ttft,
            "same_plan_speedup": ratio(canonical_ttft, cached_ttft),
            "deployment_saved_ms": mono_ttft - cached_ttft,
            "deployment_speedup": ratio(mono_ttft, cached_ttft),
            "lookup_ms": cached["lookup_ms"], "seq_copy_ms": cached["seq_copy_ms"],
            "suffix_prefill_ms": cached["suffix_prefill_ms"],
            "prefix_build_ms": cached["prefix_build_ms"],
            "query_eval_ms": cached["query_eval_ms"],
            "cached_total_request_ms": cached["total_request_ms"],
            "monolithic_total_request_ms": mono["total_request_ms"],
            "canonical_total_request_ms": canonical["total_request_ms"],
            "backend_actual": resources[(block, "cached", repeat)]["backend_actual"],
            "gpu_layers_offloaded": resources[(block, "cached", repeat)]["gpu_layers_offloaded"],
            "gr3d_mean": resources[(block, "cached", repeat)]["gr3d_mean"],
            "gr3d_max": resources[(block, "cached", repeat)]["gr3d_max"],
            "ram_max_mib": resources[(block, "cached", repeat)]["ram_max_mib"],
            "temperature_max_c": resources[(block, "cached", repeat)]["temperature_max_c"],
            "power_mean_mw": resources[(block, "cached", repeat)]["power_mean_mw"],
            "structural_match": cached["structural_match"],
        })

    hit_rows = []
    categories = ("full_hit", "partial_hit", "miss", "admission_fallback", "eviction",
                  "partial_(0,0.25]", "partial_(0.25,0.50]", "partial_(0.50,0.75]",
                  "partial_(0.75,1.00]", "overall")
    for block in BLOCKS:
        block_items = [row for row in joined if row["block_size"] == block]
        for category in categories:
            if category == "overall":
                items = block_items
            elif category == "admission_fallback":
                items = [row for row in block_items if row["admission_result"] == "rejected"]
            elif category == "eviction":
                items = [row for row in block_items if truth(row["evicted"])]
            elif category.startswith("partial_("):
                items = [row for row in block_items if row["hit_category"] == category]
            else:
                items = [row for row in block_items if row["hit_type"] == category]
            hit_rows.append({
                "block_size": block, "hit_type": category, "sample_count": len(items),
                "cached_mean_ttft_ms": describe([row["cached_ttft_ms"] for row in items])["mean"],
                "cached_p50_ttft_ms": describe([row["cached_ttft_ms"] for row in items])["p50"],
                "cached_p95_ttft_ms": describe([row["cached_ttft_ms"] for row in items])["p95"],
                "canonical_mean_ttft_ms": describe([row["canonical_ttft_ms"] for row in items])["mean"],
                "monolithic_mean_ttft_ms": describe([row["monolithic_ttft_ms"] for row in items])["mean"],
                "same_plan_speedup": ratio(
                    describe([row["canonical_ttft_ms"] for row in items])["mean"],
                    describe([row["cached_ttft_ms"] for row in items])["mean"]),
                "deployment_speedup": ratio(
                    describe([row["monolithic_ttft_ms"] for row in items])["mean"],
                    describe([row["cached_ttft_ms"] for row in items])["mean"]),
                "saved_vs_canonical_ms": describe([row["same_plan_saved_ms"] for row in items])["mean"],
                "saved_vs_monolithic_ms": describe([row["deployment_saved_ms"] for row in items])["mean"],
                "lookup_ms": describe([number(row["lookup_ms"]) for row in items])["mean"],
                "seq_copy_ms": describe([number(row["seq_copy_ms"]) for row in items])["mean"],
                "suffix_prefill_ms": describe([number(row["suffix_prefill_ms"]) for row in items])["mean"],
                "prefix_build_ms": describe([number(row["prefix_build_ms"]) for row in items])["mean"],
                "query_eval_ms": describe([number(row["query_eval_ms"]) for row in items])["mean"],
                "matched_tokens": describe([number(row["matched_tokens"]) for row in items])["mean"],
                "reuse_ratio": describe([row["reuse_ratio"] for row in items])["mean"],
            })

    repeat_cv_rows = []
    for block in BLOCKS:
        for path in PATHS:
            path_runs = [row for row in run_rows
                         if int(row["block_size"]) == block
                         and row["performance_path"] == path]
            metrics = {
                "workload_runtime_seconds": [number(row["total_runtime_seconds"]) for row in path_runs],
                "request_mean_ttft_ms": [number(row["mean_ttft_ms"]) for row in path_runs],
                "request_p50_ttft_ms": [number(row["p50_ttft_ms"]) for row in path_runs],
                "request_p95_ttft_ms": [number(row["p95_ttft_ms"]) for row in path_runs],
                "prefix_prefill_mean_ms": [number(row["prefix_prefill_mean_ms"]) for row in path_runs],
                "cached_full_hit_ttft_ms": [number(row["cached_full_hit_mean_ttft_ms"]) for row in path_runs],
                "cached_partial_hit_ttft_ms": [number(row["cached_partial_hit_mean_ttft_ms"]) for row in path_runs],
                "cached_miss_ttft_ms": [number(row["cached_miss_mean_ttft_ms"]) for row in path_runs],
                "gr3d_mean": [number(row["gr3d_mean"]) for row in path_runs],
            }
            cv_row = {"block_size": block, "performance_path": path,
                      "repeat_count": len(path_runs)}
            for name, values in metrics.items():
                cv_row.update(prefixed_stats(values, name))
            ttft_cvs = [cv_row[f"{name}_cv"] for name in (
                "request_mean_ttft_ms", "request_p50_ttft_ms", "request_p95_ttft_ms",
                "cached_full_hit_ttft_ms", "cached_partial_hit_ttft_ms", "cached_miss_ttft_ms")]
            cv_row["ttft_unstable_candidate"] = any(
                math.isfinite(value) and value > .05 for value in ttft_cvs)
            cv_row["resource_unstable_candidate"] = any(
                math.isfinite(cv_row[f"{name}_cv"]) and cv_row[f"{name}_cv"] > .05
                for name in ("workload_runtime_seconds", "gr3d_mean"))
            cv_row["unstable_candidate"] = (cv_row["ttft_unstable_candidate"]
                                              or cv_row["resource_unstable_candidate"])
            cv_row["high_variance"] = cv_row["ttft_unstable_candidate"] and len(path_runs) >= 5
            repeat_cv_rows.append(cv_row)

    comparison = []
    extension_rows = []
    for block in BLOCKS:
        items = [row for row in joined if row["block_size"] == block]
        by_path = {(row["performance_path"], int(row["repeat_id"])): row for row in run_rows
                   if int(row["block_size"]) == block}
        repeat_ids = sorted({repeat for path, repeat in by_path})
        cv_fields = {}
        for path in PATHS:
            path_runs = [by_path[(path, repeat)] for repeat in repeat_ids if (path, repeat) in by_path]
            mean_cv = describe([number(row["mean_ttft_ms"]) for row in path_runs])["cv"]
            p50_cv = describe([number(row["p50_ttft_ms"]) for row in path_runs])["cv"]
            p95_cv = describe([number(row["p95_ttft_ms"]) for row in path_runs])["cv"]
            hit_cv = (describe([number(row["cached_hit_mean_ttft_ms"]) for row in path_runs])["cv"]
                      if path == "cached" else math.nan)
            full_cv = (describe([number(row["cached_full_hit_mean_ttft_ms"]) for row in path_runs])["cv"]
                       if path == "cached" else math.nan)
            partial_cv = (describe([number(row["cached_partial_hit_mean_ttft_ms"]) for row in path_runs])["cv"]
                          if path == "cached" else math.nan)
            miss_cv = (describe([number(row["cached_miss_mean_ttft_ms"]) for row in path_runs])["cv"]
                       if path == "cached" else math.nan)
            cv_fields[f"{path}_mean_ttft_cv"] = mean_cv
            cv_fields[f"{path}_p50_ttft_cv"] = p50_cv
            cv_fields[f"{path}_p95_ttft_cv"] = p95_cv
            if path == "cached":
                cv_fields["cached_hit_ttft_cv"] = hit_cv
            unstable = any(math.isfinite(value) and value > .05
                           for value in (mean_cv, p50_cv, p95_cv, hit_cv,
                                         full_cv, partial_cv, miss_cv))
            if unstable and len(path_runs) < 5:
                extension_rows.append({"block_size": block, "performance_path": path,
                                       "reason": "core_ttft_cv_gt_5_percent",
                                       "mean_ttft_cv": mean_cv, "p50_ttft_cv": p50_cv,
                                       "p95_ttft_cv": p95_cv,
                                       "cached_hit_ttft_cv": hit_cv,
                                       "cached_full_hit_ttft_cv": full_cv,
                                       "cached_partial_hit_ttft_cv": partial_cv,
                                       "cached_miss_ttft_cv": miss_cv})
            elif unstable and len(path_runs) >= 5:
                errors.append(f"B{block}/{path}: core TTFT CV remains above 5% after 5 repeats")
        mono = describe([row["monolithic_ttft_ms"] for row in items])
        canonical = describe([row["canonical_ttft_ms"] for row in items])
        cached = describe([row["cached_ttft_ms"] for row in items])
        miss = [row for row in items if row["hit_type"] == "miss"]
        full = [row for row in items if row["hit_type"] == "full_hit"]
        partial = [row for row in items if row["hit_type"] == "partial_hit"]
        cached_resources = [row for row in resource_rows
                            if row["block_size"] == block and row["performance_path"] == "cached"]
        comparison.append({
            "block_size": block, "request_samples": len(items),
            "monolithic_mean_ttft_ms": mono["mean"], "monolithic_p50_ttft_ms": mono["p50"],
            "monolithic_p95_ttft_ms": mono["p95"],
            "canonical_mean_ttft_ms": canonical["mean"], "canonical_p50_ttft_ms": canonical["p50"],
            "canonical_p95_ttft_ms": canonical["p95"],
            "cached_mean_ttft_ms": cached["mean"], "cached_p50_ttft_ms": cached["p50"],
            "cached_p95_ttft_ms": cached["p95"],
            "canonicalization_overhead_ms": canonical["mean"] - mono["mean"],
            "canonicalization_overhead_ratio": ratio(canonical["mean"], mono["mean"]),
            "overall_same_plan_speedup": ratio(canonical["mean"], cached["mean"]),
            "overall_deployment_speedup": ratio(mono["mean"], cached["mean"]),
            "full_same_plan_speedup": describe([row["same_plan_speedup"] for row in full])["mean"],
            "partial_same_plan_speedup": describe([row["same_plan_speedup"] for row in partial])["mean"],
            "miss_penalty_ms": describe([row["cached_ttft_ms"] - row["canonical_ttft_ms"] for row in miss])["mean"],
            "miss_penalty_ratio": ratio(describe([row["cached_ttft_ms"] for row in miss])["mean"],
                                        describe([row["canonical_ttft_ms"] for row in miss])["mean"]),
            "full_hits": len(full), "partial_hits": len(partial), "misses": len(miss),
            "hit_rate": ratio(len(full) + len(partial), len(items)),
            "token_reuse_ratio": describe([row["reuse_ratio"] for row in items])["mean"],
            "cached_gr3d_mean": describe([row["gr3d_mean"] for row in cached_resources])["mean"],
            "cached_ram_max_mib": describe([row["ram_max_mib"] for row in cached_resources])["max"],
            "cached_temperature_max_c": describe([row["temperature_max_c"] for row in cached_resources])["max"],
            "cached_power_mean_mw": describe([row["power_mean_mw"] for row in cached_resources])["mean"],
            "cached_energy_joules": describe([row["energy_joules"] for row in cached_resources])["mean"],
            "structural_pass_rate": describe([1.0 if truth(row["structural_match"]) else 0.0 for row in items])["mean"],
            **cv_fields,
        })

    phase4b = {}
    phase4b_path = Path(args.phase4b_summary)
    if phase4b_path.exists():
        for row in read_rows(phase4b_path):
            phase4b[int(row["block_size"])] = row
    else:
        errors.append(f"Phase 4B compatibility summary not found: {phase4b_path}")
    missing_compatibility = sorted(set(BLOCKS) - set(phase4b))
    errors.extend(f"Phase 4B compatibility summary is missing B{block}"
                  for block in missing_compatibility)
    for row in comparison:
        compatibility = phase4b.get(row["block_size"], {})
        row["functional_compatibility_rate"] = compatibility.get(
            "clean_vs_cached_sequence_match_rate", "N/A")
        row["functional_compatibility_workload"] = compatibility.get("workload_type", "N/A")
        row["same_layout_repeatability"] = compatibility.get("same_layout_repeatability", "N/A")

    # Pareto flag: lower p95/miss/RAM and higher deployment speedup.
    for candidate in comparison:
        dominated = False
        for other in comparison:
            if other is candidate:
                continue
            no_worse = (other["cached_p95_ttft_ms"] <= candidate["cached_p95_ttft_ms"]
                        and other["miss_penalty_ms"] <= candidate["miss_penalty_ms"]
                        and other["cached_ram_max_mib"] <= candidate["cached_ram_max_mib"]
                        and other["overall_deployment_speedup"] >= candidate["overall_deployment_speedup"])
            strict = (other["cached_p95_ttft_ms"] < candidate["cached_p95_ttft_ms"]
                      or other["miss_penalty_ms"] < candidate["miss_penalty_ms"]
                      or other["cached_ram_max_mib"] < candidate["cached_ram_max_mib"]
                      or other["overall_deployment_speedup"] > candidate["overall_deployment_speedup"])
            dominated = dominated or (no_worse and strict)
        candidate["pareto_frontier"] = not dominated

    # Dedicated monolithic baseline by prefix-length bucket, independent of the
    # hit-type joins used for cache analysis.
    monolithic_baseline = []
    mono_items = [item for key, item in request_by_key.items() if key[3] == "monolithic"]
    for block in BLOCKS:
        for bucket in ("<=64", "(64,128]", "(128,256]", ">256"):
            items = [item for item in mono_items
                     if int(item["block_size"]) == block
                     and prefix_length_bucket(item["prefix_tokens"]) == bucket]
            ttft_values = [number(item["ttft_ms"]) for item in items]
            prefix_values = [number(item["prefix_prefill_ms"]) for item in items]
            total_values = [number(item["total_request_ms"]) for item in items]
            resources_for_bucket = []
            if items:
                for run in resource_rows:
                    if run["block_size"] == block and run["performance_path"] == "monolithic":
                        resources_for_bucket.append(run)
            monolithic_baseline.append({
                "block_size": block, "prefix_length_bucket": bucket,
                "request_count": len(items),
                "mean_ttft_ms": describe(ttft_values)["mean"],
                "p50_ttft_ms": describe(ttft_values)["p50"],
                "p95_ttft_ms": describe(ttft_values)["p95"],
                "prefix_prefill_mean_ms": describe(prefix_values)["mean"],
                "total_request_mean_ms": describe(total_values)["mean"],
                "gr3d_mean": describe([run["gr3d_mean"] for run in resources_for_bucket])["mean"],
                "ram_max_mib": describe([run["ram_max_mib"] for run in resources_for_bucket])["max"],
                "power_mean_mw": describe([run["power_mean_mw"] for run in resources_for_bucket])["mean"],
            })

    canonicalization = []
    for block in BLOCKS:
        items = [row for row in joined if row["block_size"] == block]
        canonicalization.append({
            "block_size": block,
            "request_count": len(items),
            "prefix_length_mean_tokens": describe([number(row["prefix_tokens"]) for row in items])["mean"],
            "segment_count_mean": describe([number(row["segment_count"]) for row in items])["mean"],
            "canonical_ttft_mean_ms": describe([row["canonical_ttft_ms"] for row in items])["mean"],
            "canonical_ttft_p50_ms": describe([row["canonical_ttft_ms"] for row in items])["p50"],
            "canonical_ttft_p95_ms": describe([row["canonical_ttft_ms"] for row in items])["p95"],
            "monolithic_ttft_mean_ms": describe([row["monolithic_ttft_ms"] for row in items])["mean"],
            "monolithic_ttft_p50_ms": describe([row["monolithic_ttft_ms"] for row in items])["p50"],
            "monolithic_ttft_p95_ms": describe([row["monolithic_ttft_ms"] for row in items])["p95"],
            "overhead_ms": describe([row["canonicalization_overhead_ms"] for row in items])["mean"],
            "overhead_ratio": ratio(
                describe([row["canonical_ttft_ms"] for row in items])["mean"],
                describe([row["monolithic_ttft_ms"] for row in items])["mean"]),
        })

    # Repeat-level stability fields required by the formal report.
    for row in comparison:
        block = row["block_size"]
        runs = [item for item in run_rows if int(item["block_size"]) == block]
        row["repeat_count"] = len({int(item["repeat_id"]) for item in runs})
        row["mean_ttft_mean_ms"] = describe([number(item["mean_ttft_ms"]) for item in runs])["mean"]
        row["mean_ttft_median_ms"] = describe([number(item["mean_ttft_ms"]) for item in runs])["median"]
        row["mean_ttft_stddev_ms"] = describe([number(item["mean_ttft_ms"]) for item in runs])["stddev"]
        row["mean_ttft_cv"] = describe([number(item["mean_ttft_ms"]) for item in runs])["cv"]
        row["mean_ttft_min_ms"] = describe([number(item["mean_ttft_ms"]) for item in runs])["min"]
        row["mean_ttft_max_ms"] = describe([number(item["mean_ttft_ms"]) for item in runs])["max"]
        row["mean_ttft_p50_ms"] = describe([number(item["mean_ttft_ms"]) for item in runs])["p50"]
        row["mean_ttft_p95_ms"] = describe([number(item["mean_ttft_ms"]) for item in runs])["p95"]
        cached_runs = [item for item in runs if item["performance_path"] == "cached"]
        row["gr3d_mean_cv"] = describe([number(item["gr3d_mean"]) for item in cached_runs])["cv"]
        row["total_runtime_cv"] = describe([number(item["total_runtime_seconds"]) for item in cached_runs])["cv"]
        row["repeatability_ok"] = row["cached_mean_ttft_cv"] <= .05 if math.isfinite(row["cached_mean_ttft_cv"]) else False

    # Re-evaluate the frontier with the dimensions required for a provisional
    # recommendation. Compatibility values are optional references; when absent
    # they are excluded from dominance rather than fabricated.
    def optional_number(value):
        parsed = number(value)
        return parsed if math.isfinite(parsed) else None

    for candidate in comparison:
        dominated = False
        for other in comparison:
            if other is candidate:
                continue
            lower = ("cached_p95_ttft_ms", "miss_penalty_ms", "canonicalization_overhead_ms", "cached_ram_max_mib")
            higher = ("overall_deployment_speedup", "full_same_plan_speedup", "partial_same_plan_speedup")
            no_worse = all(other[key] <= candidate[key] for key in lower)
            strict = any(other[key] < candidate[key] for key in lower)
            no_worse = no_worse and all(other[key] >= candidate[key] for key in higher)
            strict = strict or any(other[key] > candidate[key] for key in higher)
            candidate_compat = optional_number(candidate.get("functional_compatibility_rate"))
            other_compat = optional_number(other.get("functional_compatibility_rate"))
            if candidate_compat is not None and other_compat is not None:
                no_worse = no_worse and other_compat >= candidate_compat
                strict = strict or other_compat > candidate_compat
            no_worse = no_worse and bool(other.get("structural_pass_rate") or 0) >= bool(candidate.get("structural_pass_rate") or 0)
            no_worse = no_worse and bool(other.get("repeatability_ok")) >= bool(candidate.get("repeatability_ok"))
            strict = strict or bool(other.get("structural_pass_rate") or 0) > bool(candidate.get("structural_pass_rate") or 0)
            strict = strict or bool(other.get("repeatability_ok")) > bool(candidate.get("repeatability_ok"))
            dominated = dominated or (no_worse and strict)
        candidate["pareto_frontier"] = not dominated

    selected_run_orders = {str(row["run_order"]) for row in formal
                           if (int(row["block_size"]), row["performance_path"],
                               int(row["repeat_id"])) in valid_keys}
    manifest_audit_rows = []
    audit_by_order = {str(row["run_order"]): row for row in audit}
    for row in manifest:
        tegra_path_value = row.get("tegrastats_log_path") or row.get("tegrastats_path") or ""
        posthoc = parse_tegrastats(Path(tegra_path_value)) if tegra_path_value else {
            "temperature_max_c": math.nan, "cpu_temperature_max_c": math.nan,
            "gpu_temperature_max_c": math.nan, "temperature_mean_c": math.nan,
        }
        selected = (row.get("kind") == "formal" and row.get("status") == "complete"
                    and str(row.get("run_order")) in selected_run_orders)
        formal_audit = audit_by_order.get(str(row.get("run_order")), {})
        manifest_audit_rows.append({
            **row,
            "selected_for_statistics": selected,
            "audit_pass": formal_audit.get("audit_pass", "N/A"),
            "audit_errors": formal_audit.get("audit_errors", ""),
            "posthoc_cpu_temperature_max_c": posthoc.get("cpu_temperature_max_c", math.nan),
            "posthoc_gpu_temperature_max_c": posthoc.get("gpu_temperature_max_c", math.nan),
            "posthoc_temperature_mean_c": posthoc.get("temperature_mean_c", math.nan),
            "posthoc_max_runtime_temperature_c": posthoc.get("temperature_max_c", math.nan),
            "posthoc_thermal_valid": (math.isfinite(posthoc.get("temperature_max_c", math.nan))
                                      and posthoc["temperature_max_c"] <= 75.0),
            "pid_lifecycle_recorded": bool(row.get("tegrastats_pid")),
        })

    raw_run_count = len(formal)
    valid_run_count = len(run_rows)
    raw_request_rows = len(raw_request_records)
    repeat_group_count = len(repeat_aggregated_requests)
    block_path_combinations = len({(row["block_size"], row["performance_path"])
                                   for row in run_rows})
    invalid_runs = (len([row for row in audit if not row["audit_pass"]])
                    + len([row for row in manifest
                           if row.get("kind") == "formal" and row.get("status") != "complete"]))
    warmup_runs = len([row for row in manifest
                       if row.get("kind") == "warmup" and row.get("status") == "complete"])
    additional_cv_repeats = len([row for row in run_rows if int(row["repeat_id"]) > 3])
    thermal_reruns = len([row for row in manifest if row.get("status") == "thermal_invalid"])
    thermal_invalid_formal = [row for row in resource_rows if row["thermal_invalid"]]
    max_observed_temperature = describe(
        [row["temperature_max_c"] for row in resource_rows])["max"]

    if raw_run_count == 36 and raw_request_rows != 1008:
        errors.append(f"raw request row count is {raw_request_rows}, expected 1008")
    if raw_run_count == 36 and repeat_group_count != 336:
        errors.append(f"repeat-aggregated request group count is {repeat_group_count}, expected 336")
    if raw_run_count == 36 and block_path_combinations != 12:
        errors.append(f"block/path combination count is {block_path_combinations}, expected 12")

    write_csv(output / "raw_request_records.csv", raw_request_records)
    write_csv(output / "run_level_summary.csv", run_rows)
    write_csv(output / "repeat_aggregated_requests.csv", repeat_aggregated_requests)
    write_csv(output / "paired_request_comparison_by_repeat.csv", joined)
    # Backward-compatible aliases; the Phase 4D report uses the explicit names above.
    write_csv(output / "request_level_aggregate.csv", joined)
    write_csv(output / "run_level_aggregate.csv", run_rows)
    write_csv(output / "block_size_comparison.csv", comparison)
    write_csv(output / "monolithic_baseline_by_prefix_bucket.csv", monolithic_baseline)
    write_csv(output / "canonicalization_overhead.csv", canonicalization)
    write_csv(output / "hit_type_comparison.csv", hit_rows)
    write_csv(output / "resource_summary.csv", resource_rows)
    write_csv(output / "run_manifest_audit.csv", manifest_audit_rows)
    write_csv(output / "repeat_cv_audit.csv", repeat_cv_rows)
    write_csv(output / "cv_extensions.csv", extension_rows,
              ["block_size", "performance_path", "reason", "mean_ttft_cv",
               "p50_ttft_cv", "p95_ttft_cv", "cached_hit_ttft_cv",
               "cached_full_hit_ttft_cv", "cached_partial_hit_ttft_cv",
               "cached_miss_ttft_cv"])

    frontier = [f"B={row['block_size']}" for row in comparison if row["pareto_frontier"]]
    eligible = [row for row in comparison if row["pareto_frontier"]
                and row["structural_pass_rate"] == 1.0
                and row.get("repeatability_ok")
                and math.isfinite(row.get("cached_mean_ttft_cv", math.nan))
                and row["cached_mean_ttft_cv"] <= .05
                and row.get("functional_compatibility_rate", "N/A") != "N/A"]
    recommended = min(eligible, key=lambda row: row["cached_p95_ttft_ms"])["block_size"] if eligible else "N/A"
    recommendation_line = (
        f"B={recommended} is the provisional low-latency candidate under the current Jetson "
        "Orin Nano performance trace, pending full B64 compatibility evaluation."
        if recommended != "N/A"
        else "No provisional candidate was selected because required compatibility evidence is unavailable."
    )
    lines = [
        "# Stage 5.7 Phase 4C Jetson CUDA Performance Summary", "",
        f"- Raw runs: {raw_run_count}",
        f"- Raw request rows: {raw_request_rows}",
        f"- Repeat-aggregated request groups: {repeat_group_count}",
        f"- Valid CUDA runs: {valid_run_count}",
        f"- Invalid runs: {invalid_runs}",
        f"- Warmup runs: {warmup_runs}",
        f"- Additional CV repeats: {additional_cv_repeats}",
        f"- Thermal reruns: {thermal_reruns}",
        f"- Run-level rows: {len(run_rows)}",
        f"- Block/path combinations: {block_path_combinations}", "",
        "The former 336-row paired file was `4 block sizes × 3 repeats × 28 requests`, with all three paths joined horizontally. The new repeat-aggregated file is `4 block sizes × 3 paths × 28 requests`; the identical count is coincidental, and all 1008 raw rows remain represented.", "",
        "## Block-size comparison", "",
        "| B | Mono mean/p50/p95 | Canonical mean/p50/p95 | Cached mean/p50/p95 | Same-plan | Deployment | Canonical overhead | Miss penalty | RAM max MiB | GR3D mean | Temp max C |", "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in comparison:
        lines.append(
            f"| {row['block_size']} | {row['monolithic_mean_ttft_ms']:.3f}/{row['monolithic_p50_ttft_ms']:.3f}/{row['monolithic_p95_ttft_ms']:.3f} | "
            f"{row['canonical_mean_ttft_ms']:.3f}/{row['canonical_p50_ttft_ms']:.3f}/{row['canonical_p95_ttft_ms']:.3f} | "
            f"{row['cached_mean_ttft_ms']:.3f}/{row['cached_p50_ttft_ms']:.3f}/{row['cached_p95_ttft_ms']:.3f} | "
            f"{row['overall_same_plan_speedup']:.3f}x | {row['overall_deployment_speedup']:.3f}x | "
            f"{row['canonicalization_overhead_ms']:.3f} ms / {row['canonicalization_overhead_ratio']:.3f}x | "
            f"{row['miss_penalty_ms']:.3f} ms | {row['cached_ram_max_mib']:.0f} | "
            f"{row['cached_gr3d_mean']:.1f}% | {row['cached_temperature_max_c']:.1f} |")
    lines += ["", "## Repeat and CV audit", "",
              "| B | Path | repeats | mean TTFT CV | p50 CV | p95 CV | runtime CV | GR3D CV | unstable candidate |", "|---:|---|---:|---:|---:|---:|---:|---:|---|" ]
    for row in repeat_cv_rows:
        lines.append(
            f"| {row['block_size']} | {row['performance_path']} | {row['repeat_count']} | "
            f"{row['request_mean_ttft_ms_cv']:.3%} | {row['request_p50_ttft_ms_cv']:.3%} | "
            f"{row['request_p95_ttft_ms_cv']:.3%} | {row['workload_runtime_seconds_cv']:.3%} | "
            f"{row['gr3d_mean_cv']:.3%} | {str(row['unstable_candidate']).lower()} |")
    lines += ["", "## Thermal and validity audit", "",
              f"All selected formal cases are CUDA/Orin/25-layer structural passes: {valid_run_count == 36 and invalid_runs == 0}.",
              f"Maximum post-hoc runtime temperature: {max_observed_temperature:.3f} C.",
              f"Formal cases above 75 C: {len(thermal_invalid_formal)}; thermal reruns: {thermal_reruns}.", "",
              "## Interpretation", "",
              "Same-plan speedup compares canonical with cached; deployment speedup compares monolithic with cached; canonicalization overhead compares monolithic with canonical. Misses and negative speedups are retained.", "",
              f"Pareto frontier: {', '.join(frontier) or 'N/A'}.",
              recommendation_line, "",
              "Functional compatibility is referenced from Phase 4B and was not rerun as a three-path compatibility matrix.",
              "Energy values are tegrastats sampled energy estimates, not hardware-meter measurements."]
    if errors:
        lines += ["", "## Audit errors", ""] + [f"- {error}" for error in errors]
    (output / "performance_summary.md").write_text("\n".join(lines) + "\n")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
