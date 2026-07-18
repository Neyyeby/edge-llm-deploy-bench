#!/usr/bin/env python3
"""Validate and summarize Stage 5.8 multi-model long-prefix CUDA runs."""

import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path


PATHS = ("monolithic", "canonical", "cached")


def bounded_text(path, max_bytes=8 * 1024 * 1024):
    path = Path(path)
    if not path.exists() or not path.is_file():
        return ""
    size = path.stat().st_size
    with path.open("rb") as handle:
        if size <= max_bytes:
            data = handle.read()
        else:
            half = max_bytes // 2
            data = handle.read(half)
            handle.seek(-half, 2)
            data += b"\n[... bounded log read ...]\n" + handle.read(half)
    return data.decode(errors="replace")


def truth(value):
    return str(value).lower() in {"1", "true", "yes"}


def number(value, default=math.nan):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def percentile(values, q):
    values = sorted(value for value in values if math.isfinite(value))
    if not values:
        return math.nan
    position = (len(values) - 1) * q
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return values[lower]
    return values[lower] + (values[upper] - values[lower]) * (position - lower)


def describe(values):
    values = [value for value in values if math.isfinite(value)]
    if not values:
        return {key: math.nan for key in ("count", "mean", "median", "stddev", "cv", "min", "max", "p50", "p95")}
    mean = statistics.fmean(values)
    stddev = statistics.pstdev(values) if len(values) > 1 else 0.0
    return {"count": len(values), "mean": mean, "median": statistics.median(values),
            "stddev": stddev, "cv": stddev / mean if mean else math.nan,
            "min": min(values), "max": max(values), "p50": percentile(values, .5),
            "p95": percentile(values, .95)}


def read_csv(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def workload_request_count(root, model_id, target):
    workload = root / "generated_workloads" / model_id / str(target)
    metadata = workload / "workload_metadata.json"
    if metadata.exists():
        return int(json.loads(metadata.read_text())["request_count"])
    trace = workload / "request_trace.tsv"
    return sum(1 for line in trace.read_text().splitlines()
               if line.strip() and not line.startswith("#"))


def write_csv(path, rows, fields=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else ["no_data"])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: ("N/A" if isinstance(row.get(key), float) and math.isnan(row[key]) else row.get(key, "")) for key in fields})


def backend(log_path):
    text = bounded_text(log_path)
    layers = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", text)
    offloaded, total = map(int, layers[-1]) if layers else (0, 0)
    cuda = bool(re.search(r"ggml_cuda_init: found [1-9][0-9]* CUDA devices", text))
    context = re.findall(r"n_ctx_train\s*=\s*(\d+)", text)
    tokenizer = re.findall(r"tokenizer\.ggml\.model\s+str\s+=\s+([^\n]+)", text)
    def buffer_size(name):
        values = re.findall(rf"CUDA0 {name} buffer size\s*=\s*([0-9.]+) MiB", text)
        return float(values[-1]) if values else math.nan
    return {"cuda_initialized": cuda, "backend_actual": "CUDA" if cuda and offloaded else "CPU",
            "requested_layers": 99, "offloaded_layers": offloaded, "total_layers": total,
            "full_cuda_offload": bool(total and offloaded == total), "cpu_fallback": not (cuda and offloaded),
            "device_orin": bool(re.search(r"Device 0: Orin, compute capability 8\.7", text)),
            "cuda_buffers": all(value in text for value in ("CUDA0 model buffer", "CUDA0 KV buffer", "CUDA0 compute buffer")),
            "model_buffer_mib": buffer_size("model"), "kv_buffer_mib": buffer_size("KV"),
            "compute_buffer_mib": buffer_size("compute"),
            "native_context_length": int(context[-1]) if context else 0,
            "tokenizer_type": tokenizer[-1].strip() if tokenizer else "unknown",
            "runtime_error": "[error]" in text or "runtime error" in text.lower(), "text": text}


def tegrastats(path):
    text = Path(path).read_text(errors="replace") if Path(path).exists() else ""
    def vals(pattern): return [float(value) for value in re.findall(pattern, text)]
    gr3d, ram = vals(r"GR3D_FREQ (\d+)%"), vals(r"RAM (\d+)/")
    swap, temp = vals(r"SWAP (\d+)/"), vals(r"[A-Za-z0-9_]+@([0-9.]+)C")
    power = vals(r"VDD_IN (\d+)mW")
    return {"samples": len(gr3d), "gr3d_mean": statistics.fmean(gr3d) if gr3d else math.nan,
            "gr3d_max": max(gr3d, default=math.nan), "ram_max_mib": max(ram, default=math.nan),
            "swap_max_mib": max(swap, default=math.nan), "temperature_max_c": max(temp, default=math.nan),
            "power_mean_mw": statistics.fmean(power) if power else math.nan,
            "power_max_mw": max(power, default=math.nan)}


def finite_rows(rows):
    return not any(any(str(value).strip().lower() in {"nan", "inf", "+inf", "-inf"}
                       for value in row.values()) for row in rows)


def validate_performance(csv_path, log_path, tegra_path, path, expected_rows):
    rows = read_csv(csv_path) if Path(csv_path).exists() else []
    info, resource, errors = backend(log_path), tegrastats(tegra_path), []
    if len(rows) != expected_rows: errors.append(f"row_count={len(rows)}")
    if rows and [int(row["request_id"]) for row in rows] != list(range(1, expected_rows + 1)): errors.append("request_id_not_1_based_contiguous")
    if rows and any(row["performance_path"] != path for row in rows): errors.append("path_mismatch")
    if rows and any(not truth(row["structural_match"]) for row in rows): errors.append("structural_failure")
    if not finite_rows(rows): errors.append("nan_or_inf")
    if not info["cuda_initialized"] or info["backend_actual"] != "CUDA" or info["cpu_fallback"]: errors.append("cuda_gate")
    if not info["device_orin"] or not info["cuda_buffers"]: errors.append("orin_or_buffer_gate")
    if info["runtime_error"] or "[performance final] structural_all_pass=true" not in info["text"]: errors.append("runtime_or_final_gate")
    if not math.isfinite(resource["gr3d_max"]) or resource["gr3d_max"] <= 0: errors.append("gr3d_gate")
    if path == "cached" and rows:
        by_prefix = defaultdict(list)
        for row in rows: by_prefix[row["prefix_id"]].append(row)
        expected = {"partial_25": (.17, .33), "partial_50": (.42, .58), "partial_75": (.67, .83)}
        for prefix, (lower, upper) in expected.items():
            candidates = [row for row in by_prefix[prefix] if row["lookup_result"] == "partial_hit"]
            if not candidates or not lower <= number(candidates[0]["reuse_ratio"]) <= upper: errors.append(f"reuse_bucket_{prefix}")
        if not any(row["lookup_result"] == "full_hit" for row in rows): errors.append("missing_full_hit")
        if not any(row["lookup_result"] == "miss" for row in rows): errors.append("missing_miss")
        if not any(truth(row["evicted"]) for row in rows): errors.append("missing_eviction")
        for row in by_prefix["short_prefix"]:
            if row["lookup_result"] != "miss" or row["admission_result"] != "rejected": errors.append("short_prefix_semantics")
            if row["cache_entries_before"] != row["cache_entries_after"] or row["cached_tokens_before"] != row["cached_tokens_after"]: errors.append("short_prefix_occupancy")
        if any(int(row["matched_tokens"]) % 64 for row in rows if row["lookup_result"] == "partial_hit"): errors.append("block_alignment")
    return list(dict.fromkeys(errors)), rows, info, resource


def validate_compatibility(csv_path, log_path, tegra_path, expected_rows):
    rows = read_csv(csv_path) if Path(csv_path).exists() else []
    info, resource, errors = backend(log_path), tegrastats(tegra_path), []
    if len(rows) != expected_rows: errors.append(f"row_count={len(rows)}")
    if rows and [int(row["step"]) for row in rows] != list(range(1, expected_rows + 1)): errors.append("step_not_1_based_contiguous")
    if rows and any(not truth(row["structural_match"]) for row in rows): errors.append("structural_failure")
    if not finite_rows(rows): errors.append("nan_or_inf")
    if not info["cuda_initialized"] or info["backend_actual"] != "CUDA" or info["cpu_fallback"]: errors.append("cuda_gate")
    if not info["device_orin"] or not info["cuda_buffers"] or not math.isfinite(resource["gr3d_max"]) or resource["gr3d_max"] <= 0: errors.append("resource_gate")
    if "[compatibility summary] structural_all_pass=true" not in info["text"] or "compatibility_run_pass=true" not in info["text"]: errors.append("compatibility_gate")
    return list(dict.fromkeys(errors)), rows, info, resource


def reuse_bucket(hit, ratio):
    if hit == "full_hit": return "Full Hit"
    if hit == "miss": return "Miss"
    if ratio <= .25: return "(0,0.25]"
    if ratio <= .50: return "(0.25,0.50]"
    if ratio <= .75: return "(0.50,0.75]"
    return "(0.75,1.0)"


def aggregate(args):
    root, output = Path(args.input_dir), Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    cfg = json.load(open(args.models_config))
    manifest = read_csv(root / "run_manifest.csv")
    case_config_rows = read_csv(root / "case_configuration.csv") if (root / "case_configuration.csv").exists() else []
    case_configs = {(row["case_name"], row["run_order"]): row for row in case_config_rows}
    # A resumed case deliberately preserves every prior attempt in the manifest.
    # Statistics must therefore use only the newest successful attempt for each
    # logical formal case, while run_manifest_audit.csv continues to expose all
    # attempts for traceability.
    latest_formal = {}
    for row in manifest:
        if row["kind"] != "formal" or row["status"] != "complete":
            continue
        key = row["case_name"]
        if key not in latest_formal or int(row["run_order"]) > int(latest_formal[key]["run_order"]):
            latest_formal[key] = row
    formal = list(latest_formal.values())
    selected_formal_orders = {int(row["run_order"]) for row in formal}
    raw, run_rows, resources, errors = [], [], [], []
    expected_counts = {}
    for item in formal:
        model, target = item["model_id"], int(item["prefix_target"])
        expected_rows = workload_request_count(root, model, target)
        expected_counts[(model, target)] = expected_rows
        case_errors, rows, info, resource = validate_performance(item["csv_path"], item["log_path"], item["tegrastats_path"], item["path"], expected_rows)
        errors.extend(f"{item['case_name']}:{error}" for error in case_errors)
        if case_errors: continue
        path, repeat = item["path"], int(item["repeat_id"])
        case_config = case_configs.get((item["case_name"], item["run_order"]), {})
        execution_config = {
            "effective_ctx": int(case_config.get("ctx", 0) or 0),
            "effective_batch": int(case_config.get("batch", 0) or 0),
            "effective_ubatch": int(case_config.get("ubatch", 0) or 0),
            "max_cache_entries": int(case_config.get("max_cache_entries", 0) or 0),
            "max_cache_tokens": int(case_config.get("max_cache_tokens", 0) or 0),
        }
        ttft = [number(row["ttft_ms"]) for row in rows]
        run_rows.append({"case_name": item["case_name"], "model_id": model, "model_size": item["model_size"],
                         "quantization": item["quantization"], "prefix_target": target, "path": path,
                         "repeat_id": repeat, "request_count": len(rows), **{f"ttft_{k}": v for k, v in describe(ttft).items()},
                         "runtime_seconds": number(item["runtime_seconds"]), **execution_config,
                         **{k: v for k, v in info.items() if k != "text"}, **resource})
        resources.append({"model_id": model, "model_size": item["model_size"], "quantization": item["quantization"],
                          "prefix_target": target, "path": path, "repeat_id": repeat, **execution_config,
                          **{k: v for k, v in info.items() if k != "text"}, **resource})
        for row in rows:
            raw.append({"model_id": model, "model_size": item["model_size"], "quantization": item["quantization"],
                        "prefix_target": target, "path": path, "repeat_id": repeat, **row,
                        "gr3d_mean": resource["gr3d_mean"], "ram_max_mib": resource["ram_max_mib"],
                        "temperature_max_c": resource["temperature_max_c"], "power_mean_mw": resource["power_mean_mw"],
                        "full_cuda_offload": info["full_cuda_offload"], **execution_config})

    by_key = {(row["model_id"], int(row["prefix_target"]), int(row["repeat_id"]), int(row["request_id"]), row["path"]): row for row in raw}
    joined = []
    models_targets = sorted({(row["model_id"], int(row["prefix_target"])) for row in raw})
    for model, target in models_targets:
        repeats = sorted({int(row["repeat_id"]) for row in raw if row["model_id"] == model and int(row["prefix_target"]) == target})
        for repeat in repeats:
            for request in range(1, expected_counts[(model, target)] + 1):
                paths = {path: by_key.get((model, target, repeat, request, path)) for path in PATHS}
                if not all(paths.values()): continue
                cached = paths["cached"]
                mono, canonical, cache = (number(paths[p]["ttft_ms"]) for p in PATHS)
                joined.append({"model_id": model, "model_size": cached["model_size"], "quantization": cached["quantization"],
                               "prefix_target": target, "repeat_id": repeat, "request_id": request,
                               "prefix_id": cached["prefix_id"], "actual_prefix_tokens": int(cached["prefix_tokens"]),
                               "effective_ctx": cached["effective_ctx"], "effective_batch": cached["effective_batch"],
                               "effective_ubatch": cached["effective_ubatch"], "max_cache_tokens": cached["max_cache_tokens"],
                               "hit_type": cached["lookup_result"], "reuse_ratio": number(cached["reuse_ratio"]),
                               "reuse_bucket": reuse_bucket(cached["lookup_result"], number(cached["reuse_ratio"])),
                               "monolithic_ttft_ms": mono, "canonical_ttft_ms": canonical, "cached_ttft_ms": cache,
                               "canonicalization_overhead_ms": canonical - mono,
                               "same_plan_speedup": canonical / cache, "deployment_speedup": mono / cache,
                               "lookup_ms": number(cached["lookup_ms"]), "seq_copy_ms": number(cached["seq_copy_ms"]),
                               "suffix_prefill_ms": number(cached["suffix_prefill_ms"]), "prefix_build_ms": number(cached["prefix_build_ms"])})

    comparisons, buckets = [], []
    for model, target in models_targets:
        items = [row for row in joined if row["model_id"] == model and row["prefix_target"] == target]
        if not items: continue
        first = items[0]
        mono, canonical, cached = (describe([row[f"{path}_ttft_ms"] for row in items]) for path in PATHS)
        full = [row for row in items if row["hit_type"] == "full_hit"]
        partial = [row for row in items if row["hit_type"] == "partial_hit"]
        miss = [row for row in items if row["hit_type"] == "miss"]
        long_prefix_tokens = [row["actual_prefix_tokens"] for row in items
                              if row["actual_prefix_tokens"] >= target * .9]
        comparisons.append({"model_id": model, "model_size": first["model_size"], "quantization": first["quantization"],
                            "prefix_target": target, "actual_prefix_tokens_mean": describe(long_prefix_tokens)['mean'],
                            "actual_prefix_tokens_min": min(long_prefix_tokens), "actual_prefix_tokens_max": max(long_prefix_tokens),
                            "effective_ctx": first["effective_ctx"], "effective_batch": first["effective_batch"],
                            "effective_ubatch": first["effective_ubatch"], "max_cache_tokens": first["max_cache_tokens"],
                            "monolithic_mean_ttft_ms": mono["mean"], "monolithic_p50_ttft_ms": mono["p50"], "monolithic_p95_ttft_ms": mono["p95"],
                            "canonical_mean_ttft_ms": canonical["mean"], "canonical_p50_ttft_ms": canonical["p50"], "canonical_p95_ttft_ms": canonical["p95"],
                            "cached_mean_ttft_ms": cached["mean"], "cached_p50_ttft_ms": cached["p50"], "cached_p95_ttft_ms": cached["p95"],
                            "canonicalization_overhead_ms": canonical["mean"] - mono["mean"], "canonicalization_overhead_ratio": canonical["mean"] / mono["mean"],
                            "overall_same_plan_speedup": canonical["mean"] / cached["mean"], "overall_deployment_speedup": mono["mean"] / cached["mean"],
                            "full_hit_speedup": describe([row["same_plan_speedup"] for row in full])["mean"],
                            "partial_hit_speedup": describe([row["same_plan_speedup"] for row in partial])["mean"],
                            "miss_penalty_ms": describe([row["cached_ttft_ms"] - row["canonical_ttft_ms"] for row in miss])["mean"],
                            "full_samples": len(full), "partial_samples": len(partial), "miss_samples": len(miss)})
        for bucket in ("Full Hit", "(0,0.25]", "(0.25,0.50]", "(0.50,0.75]", "(0.75,1.0)", "Miss"):
            values = [row for row in items if row["reuse_bucket"] == bucket]
            buckets.append({"model_id": model, "model_size": first["model_size"], "prefix_target": target,
                            "reuse_bucket": bucket, "sample_count": len(values),
                            "reuse_ratio_mean": describe([row["reuse_ratio"] for row in values])["mean"],
                            "canonical_ttft_mean_ms": describe([row["canonical_ttft_ms"] for row in values])["mean"],
                            "cached_ttft_mean_ms": describe([row["cached_ttft_ms"] for row in values])["mean"],
                            "same_plan_speedup": describe([row["same_plan_speedup"] for row in values])["mean"],
                            "deployment_speedup": describe([row["deployment_speedup"] for row in values])["mean"]})

    cv_rows, extensions = [], []
    for key in sorted({(row["model_id"], row["prefix_target"], row["path"]) for row in run_rows}):
        values = [row for row in run_rows if (row["model_id"], row["prefix_target"], row["path"]) == key]
        mean_stats = describe([row["ttft_mean"] for row in values]); p50_stats = describe([row["ttft_p50"] for row in values]); p95_stats = describe([row["ttft_p95"] for row in values])
        unstable = any(stats["cv"] > .05 for stats in (mean_stats, p50_stats, p95_stats))
        cv_rows.append({"model_id": key[0], "prefix_target": key[1], "path": key[2], "repeat_count": len(values),
                        "mean_ttft_cv": mean_stats["cv"], "p50_ttft_cv": p50_stats["cv"], "p95_ttft_cv": p95_stats["cv"], "unstable": unstable})
        if unstable and len(values) < 5: extensions.append({"model_id": key[0], "prefix_target": key[1], "path": key[2], "reason": "core_ttft_cv_gt_5_percent"})

    missing = [{"model_id": model, "status": "missing", "reason": "local GGUF not available"} for model in cfg.get("missing_models", [])]
    def classified_failure(row):
        text = bounded_text(row["log_path"])
        if "prefix exceeds n_batch" in text:
            return "configuration_prefix_exceeds_n_batch"
        if "admission_rejects    = 12" in text and "cached_tokens=0/" in text:
            return "effective_cache_capacity_below_prefix"
        if row["kind"] == "pilot" and row["path"] == "cached" and Path(row["csv_path"]).exists():
            rows = read_csv(row["csv_path"])
            bounds = {"partial_25": (.17, .33), "partial_50": (.42, .58), "partial_75": (.67, .83)}
            invalid = []
            for prefix, (lower, upper) in bounds.items():
                values = [number(item["reuse_ratio"]) for item in rows
                          if item.get("prefix_id") == prefix and item.get("lookup_result") == "partial_hit"]
                if not values or not lower <= values[0] <= upper:
                    invalid.append(prefix)
            if invalid:
                return "reuse_bucket_validation_failed:" + "+".join(invalid)
        if re.search(r"out of memory|cudaMalloc.*failed|\bOOM\b", text, re.IGNORECASE):
            return "oom"
        return row["failure_reason"]

    failures = [{"model_id": row["model_id"], "prefix_target": row["prefix_target"], "path": row["path"],
                 "status": row["status"], "reason": classified_failure(row)}
                for row in manifest if row["status"] not in {"complete", "thermal_invalid"}]
    fallbacks = [{"model_id": row["model_id"], "prefix_target": row["prefix_target"], "path": row["path"],
                  "status": "mixed_or_cpu_fallback", "reason": f"offloaded={row['offloaded_layers']}/{row['total_layers']}"}
                 for row in run_rows if row["cpu_fallback"] or not row["full_cuda_offload"]]
    inventory = []
    for model in cfg.get("models", []):
        candidates = [row for row in manifest if row["kind"] == "pilot"
                      and row["model_id"] == model["id"] and row["path"] == "cached"
                      and row["status"] == "complete"]
        pilot = max(candidates, key=lambda row: int(row["run_order"])) if candidates else None
        capacity_candidates = [row for row in manifest if row["kind"] == "capacity_pilot"
                               and row["model_id"] == model["id"]]
        capacity = max(capacity_candidates, key=lambda row: int(row["run_order"])) if capacity_candidates else None
        info = backend(pilot["log_path"]) if pilot else {}
        pilot_resource = tegrastats(pilot["tegrastats_path"]) if pilot else {}
        pilot_requests = read_csv(pilot["csv_path"]) if pilot else []
        stable_targets = []
        for target in sorted({int(row["prefix_target"]) for row in run_rows
                              if row["model_id"] == model["id"]}):
            counts = [sum(1 for row in run_rows if row["model_id"] == model["id"]
                          and int(row["prefix_target"]) == target and row["path"] == path)
                      for path in PATHS]
            if all(count >= 3 for count in counts):
                stable_targets.append(target)
        model_path = Path(model["path"])
        inventory.append({
            "model_id": model["id"], "model_size": model["size"],
            "quantization": model["quantization"], "model_path": model["path"],
            "file_size_bytes": model_path.stat().st_size if model_path.exists() else 0,
            "pilot_status": "pass" if pilot else "not_available",
            "capacity_2048_status": (capacity["status"] if capacity else
                                     ("not_run" if model["size"] == "3B" else "N/A")),
            "offloaded_layers": info.get("offloaded_layers", 0),
            "total_layers": info.get("total_layers", 0),
            "full_cuda_offload": info.get("full_cuda_offload", False),
            "native_context_length": info.get("native_context_length", 0),
            "tokenizer_type": info.get("tokenizer_type", "unknown"),
            "model_buffer_mib": info.get("model_buffer_mib", math.nan),
            "kv_buffer_mib": info.get("kv_buffer_mib", math.nan),
            "compute_buffer_mib": info.get("compute_buffer_mib", math.nan),
            "pilot_ttft_mean_ms": describe([number(row["ttft_ms"]) for row in pilot_requests])["mean"],
            "pilot_ram_max_mib": pilot_resource.get("ram_max_mib", math.nan),
            "pilot_swap_max_mib": pilot_resource.get("swap_max_mib", math.nan),
            "pilot_gr3d_max": pilot_resource.get("gr3d_max", math.nan),
            "pilot_temperature_max_c": pilot_resource.get("temperature_max_c", math.nan),
            "pilot_power_mean_mw": pilot_resource.get("power_mean_mw", math.nan),
            "max_stable_prefix": max(stable_targets, default=0),
        })

    compatibility = []
    for model in cfg.get("models", []):
        candidates = [row for row in manifest if row["kind"] == "compatibility"
                      and row["model_id"] == model["id"] and row["status"] == "complete"]
        if not candidates:
            continue
        item = max(candidates, key=lambda row: int(row["run_order"]))
        rows = read_csv(item["csv_path"])
        bool_mean = lambda field: statistics.fmean(truth(row[field]) for row in rows)
        logit_fields = ("strict_max_abs_logit_diff", "monolithic_max_abs_logit_diff",
                        "clean_vs_resident_max_abs_logit_diff",
                        "resident_vs_cached_max_abs_logit_diff",
                        "clean_vs_cached_max_abs_logit_diff")
        logit_values = [number(row.get(field)) for row in rows for field in logit_fields]
        compatibility.append({
            "model_id": model["id"], "request_count": len(rows),
            "structural_pass": all(truth(row["structural_match"]) for row in rows),
            "clean_cached_first_token_rate": bool_mean("clean_vs_cached_first_token_match"),
            "clean_cached_sequence_rate": bool_mean("clean_vs_cached_sequence_match"),
            "clean_cached_common_prefix_ratio": describe(
                [number(row["clean_vs_cached_common_prefix_ratio"]) for row in rows])["mean"],
            "max_abs_logit_diff": max((value for value in logit_values if math.isfinite(value)), default=math.nan),
        })

    selected_by_path = {row["model_path"]: row for row in inventory}
    local_inventory = []
    local_inventory_path = root / "inventory" / "local_gguf_files.tsv"
    if local_inventory_path.exists():
        with local_inventory_path.open() as handle:
            next(handle, None)
            for line in handle:
                model_path, size_bytes = line.rstrip("\n").split("\t")
                selected = selected_by_path.get(model_path)
                if selected:
                    info = selected
                else:
                    key = Path(model_path).stem.replace("-instruct", "")
                    log_path = root / "inventory" / f"{key}.log"
                    info = backend(log_path) if log_path.exists() else {}
                local_inventory.append({
                    "path": model_path, "size_bytes": int(size_bytes),
                    "selected": bool(selected),
                    "tokenizer_type": info.get("tokenizer_type", "unknown"),
                    "native_context_length": info.get("native_context_length", 0),
                    "offloaded_layers": info.get("offloaded_layers", 0),
                    "total_layers": info.get("total_layers", 0),
                    "full_cuda_offload": info.get("full_cuda_offload", False),
                    "model_buffer_mib": info.get("model_buffer_mib", math.nan),
                })

    resource_envelopes = []
    for model, target in models_targets:
        values = [row for row in resources if row["model_id"] == model
                  and int(row["prefix_target"]) == target]
        if not values:
            continue
        resource_envelopes.append({
            "model_id": model, "prefix_target": target,
            "ram_max_mib": max(number(row["ram_max_mib"]) for row in values),
            "swap_max_mib": max(number(row["swap_max_mib"]) for row in values),
            "gr3d_mean": describe([number(row["gr3d_mean"]) for row in values])["mean"],
            "gr3d_max": max(number(row["gr3d_max"]) for row in values),
            "temperature_max_c": max(number(row["temperature_max_c"]) for row in values),
            "power_mean_mw": describe([number(row["power_mean_mw"]) for row in values])["mean"],
            "power_max_mw": max(number(row["power_max_mw"]) for row in values),
        })
    manifest_audit = [{**row, "selected_for_statistics": int(row["run_order"]) in selected_formal_orders,
                       "csv_exists": Path(row["csv_path"]).exists(), "log_exists": Path(row["log_path"]).exists(),
                       "tegrastats_exists": Path(row["tegrastats_path"]).exists()} for row in manifest]
    write_csv(output / "raw_request_records.csv", raw)
    write_csv(output / "run_level_summary.csv", run_rows)
    write_csv(output / "model_prefix_comparison.csv", comparisons)
    write_csv(output / "reuse_bucket_comparison.csv", buckets)
    write_csv(output / "resource_summary.csv", resources)
    write_csv(output / "run_manifest_audit.csv", manifest_audit)
    write_csv(output / "oom_and_fallback_report.csv", missing + failures + fallbacks, ["model_id", "prefix_target", "path", "status", "reason"])
    write_csv(output / "cv_audit.csv", cv_rows)
    write_csv(output / "cv_extensions.csv", extensions, ["model_id", "prefix_target", "path", "reason"])

    def fmt(value, digits=3):
        return f"{value:.{digits}f}" if isinstance(value, (int, float)) and math.isfinite(value) else "N/A"

    def with_unit(value, suffix, digits=3):
        rendered = fmt(value, digits)
        return rendered + suffix if rendered != "N/A" else rendered

    available_ids = {row["model_id"] for row in comparisons}
    base_matrix_complete = all(
        sum(1 for row in run_rows if row["model_id"] == model["id"]
            and int(row["prefix_target"]) == target and row["path"] == path) >= 3
        for model in cfg.get("models", [])
        for target in (512, 1024, 2048) for path in PATHS)
    stage_complete = base_matrix_complete and not cfg.get("missing_models")
    lines = ["# Stage 5.8 Multi-model Long-prefix CUDA Summary", "",
             f"- Available models tested: {len(available_ids)}",
             f"- Missing requested models: {', '.join(cfg.get('missing_models', [])) or 'none'}",
             f"- Formal valid runs: {len(run_rows)}", f"- Raw request rows: {len(raw)}",
             f"- CV extension combinations: {len(extensions)}",
             f"- Available-model base matrix complete: {str(base_matrix_complete).lower()}",
             f"- Stage 5B fully complete: {str(stage_complete).lower()}",
             f"- Stage 5C entry satisfied: {str(stage_complete).lower()}", "",
             "## Local GGUF inventory", "",
             "| File | Bytes | Selected | Tokenizer | Native ctx | CUDA layers | Model buffer MiB |",
             "|---|---:|---|---|---:|---:|---:|"]
    for row in local_inventory:
        lines.append(f"| {row['path']} | {row['size_bytes']} | {str(row['selected']).lower()} | {row['tokenizer_type']} | {row['native_context_length'] or 'N/A'} | {row['offloaded_layers']}/{row['total_layers']} ({'full' if row['full_cuda_offload'] else 'unknown/mixed'}) | {fmt(row['model_buffer_mib'], 2)} |")
    lines += ["", "## Selected model Pilot", "",
             "| Model | Size | Quant | Bytes | 512 Pilot | 2048 capacity | CUDA layers | Native ctx | Tokenizer | Buffers model/KV/compute MiB | Pilot TTFT ms | Pilot RAM/SWAP MiB | GR3D/Temp/Power | Max stable prefix |",
             "|---|---:|---|---:|---|---|---:|---:|---|---:|---:|---:|---:|---:|"]
    for row in inventory:
        lines.append(
            f"| {row['model_id']} | {row['model_size']} | {row['quantization']} | {row['file_size_bytes']} | "
            f"{row['pilot_status']} | {row['capacity_2048_status']} | {row['offloaded_layers']}/{row['total_layers']} "
            f"({'full' if row['full_cuda_offload'] else 'mixed/none'}) | {row['native_context_length']} | "
            f"{row['tokenizer_type']} | {fmt(row['model_buffer_mib'], 2)}/{fmt(row['kv_buffer_mib'], 2)}/{fmt(row['compute_buffer_mib'], 2)} | "
            f"{fmt(row['pilot_ttft_mean_ms'])} | {fmt(row['pilot_ram_max_mib'], 1)}/{fmt(row['pilot_swap_max_mib'], 1)} | "
            f"{with_unit(row['pilot_gr3d_max'], '%', 1)}/{with_unit(row['pilot_temperature_max_c'], 'C', 1)}/{with_unit(row['pilot_power_mean_mw'], 'mW', 1)} | "
            f"{row['max_stable_prefix'] or 'N/A'} |")
    for model in cfg.get("missing_models", []):
        lines.append(f"| {model} | requested | N/A | N/A | missing locally | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |")
    lines += ["", "## Model / prefix comparison", "",
             "| Model | Size | Prefix target (actual range) | ctx/batch/ubatch/cache | Mono mean/p50/p95 | Canonical mean/p50/p95 | Cached mean/p50/p95 | Same-plan | Deployment | Canonical overhead ratio/delta | Full speedup | Partial speedup | Miss penalty |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in comparisons:
        lines.append(f"| {row['model_id']} | {row['model_size']} | {row['prefix_target']} ({row['actual_prefix_tokens_min']}-{row['actual_prefix_tokens_max']}) | {row['effective_ctx']}/{row['effective_batch']}/{row['effective_ubatch']}/{row['max_cache_tokens']} | {row['monolithic_mean_ttft_ms']:.3f}/{row['monolithic_p50_ttft_ms']:.3f}/{row['monolithic_p95_ttft_ms']:.3f} | {row['canonical_mean_ttft_ms']:.3f}/{row['canonical_p50_ttft_ms']:.3f}/{row['canonical_p95_ttft_ms']:.3f} | {row['cached_mean_ttft_ms']:.3f}/{row['cached_p50_ttft_ms']:.3f}/{row['cached_p95_ttft_ms']:.3f} | {row['overall_same_plan_speedup']:.3f}x | {row['overall_deployment_speedup']:.3f}x | {row['canonicalization_overhead_ratio']:.3f}x/{row['canonicalization_overhead_ms']:.3f} ms | {row['full_hit_speedup']:.3f}x | {row['partial_hit_speedup']:.3f}x | {row['miss_penalty_ms']:.3f} ms |")
    lines += ["", "## Reuse buckets", "",
              "| Model | Prefix | Bucket | N | Reuse | Canonical ms | Cached ms | Same-plan | Deployment |",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|"]
    for row in buckets:
        lines.append(f"| {row['model_id']} | {row['prefix_target']} | {row['reuse_bucket']} | {row['sample_count']} | {fmt(row['reuse_ratio_mean'])} | {fmt(row['canonical_ttft_mean_ms'])} | {fmt(row['cached_ttft_mean_ms'])} | {with_unit(row['same_plan_speedup'], 'x')} | {with_unit(row['deployment_speedup'], 'x')} |")
    lines += ["", "## Resource envelope", "",
              "| Model | Prefix | RAM max MiB | SWAP max MiB | GR3D mean/max % | Temp max C | Power mean/max mW |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for row in resource_envelopes:
        lines.append(f"| {row['model_id']} | {row['prefix_target']} | {fmt(row['ram_max_mib'], 1)} | {fmt(row['swap_max_mib'], 1)} | {fmt(row['gr3d_mean'], 1)}/{fmt(row['gr3d_max'], 1)} | {fmt(row['temperature_max_c'], 1)} | {fmt(row['power_mean_mw'], 1)}/{fmt(row['power_max_mw'], 1)} |")
    lines += ["", "## Compatibility smoke", "",
              "| Model | Rows | Structural | First-token rate | Sequence rate | Common-prefix ratio | Max abs logit diff |",
              "|---|---:|---|---:|---:|---:|---:|"]
    for row in compatibility:
        lines.append(f"| {row['model_id']} | {row['request_count']} | {str(row['structural_pass']).lower()} | {fmt(row['clean_cached_first_token_rate'])} | {fmt(row['clean_cached_sequence_rate'])} | {fmt(row['clean_cached_common_prefix_ratio'])} | {fmt(row['max_abs_logit_diff'], 6)} |")
    lines += ["", "## Repeatability", "",
              "| Model | Prefix | Path | Repeats | Mean CV | p50 CV | p95 CV | Unstable |",
              "|---|---:|---|---:|---:|---:|---:|---|"]
    for row in cv_rows:
        lines.append(f"| {row['model_id']} | {row['prefix_target']} | {row['path']} | {row['repeat_count']} | {fmt(row['mean_ttft_cv'])} | {fmt(row['p50_ttft_cv'])} | {fmt(row['p95_ttft_cv'])} | {str(row['unstable']).lower()} |")
    if stage_complete:
        conclusion = "The requested 0.5B/1.5B/3B B=64 base matrix is complete; feasibility and capacity remain bounded by the recorded model, prefix, and device configuration."
    elif cfg.get("missing_models"):
        conclusion = "B=64 feasibility is reported per available model and prefix. Missing requested-model evidence prevents a complete three-model conclusion."
    else:
        conclusion = "All requested models are present, but an incomplete or failed base combination prevents a complete three-model conclusion."
    lines += ["", "## OOM, fallback, and preserved failures", "",
              f"Missing-model records: {len(missing)}. Preserved failed attempts: {len(failures)}. "
              f"Mixed/CPU fallback formal records: {len(fallbacks)}. "
              "Full details are in `oom_and_fallback_report.csv`.", "",
              "## Interpretation", "", conclusion,
              "No stress-test or final universal recommendation is made in this stage."]
    (output / "multimodel_long_prefix_summary.md").write_text("\n".join(lines) + "\n")
    if errors:
        print("\n".join(errors), file=sys.stderr); return 1
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate-case", action="store_true")
    parser.add_argument("--validate-compatibility", action="store_true")
    parser.add_argument("--print-max-temperature", action="store_true")
    parser.add_argument("--csv"); parser.add_argument("--log"); parser.add_argument("--tegrastats")
    parser.add_argument("--path", choices=PATHS); parser.add_argument("--expected-rows", type=int, default=14)
    parser.add_argument("--input-dir"); parser.add_argument("--output-dir"); parser.add_argument("--models-config")
    args = parser.parse_args()
    if args.print_max_temperature:
        value = tegrastats(args.tegrastats)["temperature_max_c"]
        if not math.isfinite(value): return 1
        print(f"{value:.3f}"); return 0
    if args.validate_case:
        errors, *_ = validate_performance(args.csv, args.log, args.tegrastats, args.path, args.expected_rows)
        if errors: print(";".join(errors), file=sys.stderr); return 1
        print("case_valid=true"); return 0
    if args.validate_compatibility:
        errors, *_ = validate_compatibility(args.csv, args.log, args.tegrastats, args.expected_rows)
        if errors: print(";".join(errors), file=sys.stderr); return 1
        print("compatibility_valid=true"); return 0
    return aggregate(args)


if __name__ == "__main__":
    raise SystemExit(main())
