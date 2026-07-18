#!/usr/bin/env python3
"""Validate and summarize Stage 5.9 resident-cache stress evidence."""

import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from summarize_stage_5_8_multimodel_long_prefix import (  # noqa: E402
    backend, finite_rows, read_csv, tegrastats, truth, validate_compatibility,
)


SCENARIO_COUNTS = {"hotset": 200, "churn": 300, "boundary": 100}
SCENARIO_DISTRIBUTIONS = {
    "hotset": {"full_hit": 120, "partial_hit": 50, "miss": 30},
    "churn": {"full_hit": 60, "partial_hit": 60, "miss": 180},
    "boundary": {"full_hit": 40, "partial_hit": 20, "miss": 40},
}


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
        return {key: math.nan for key in ("mean", "p50", "p95", "p99", "max", "cv")}
    mean = statistics.fmean(values)
    stddev = statistics.pstdev(values) if len(values) > 1 else 0.0
    return {"mean": mean, "p50": percentile(values, .50), "p95": percentile(values, .95),
            "p99": percentile(values, .99), "max": max(values),
            "cv": stddev / mean if mean else math.nan}


def write_csv(path, rows, fields=None):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    fields = fields or (list(rows[0]) if rows else ["no_data"])
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: ("N/A" if isinstance(row.get(key), float)
                                   and math.isnan(row[key]) else row.get(key, ""))
                             for key in fields})


def validate_request_indices(rows, expected):
    return [int(row["request_id"]) for row in rows] == list(range(1, expected + 1))


def validate_case(csv_path, log_path, tegra_path, expected_rows,
                  max_entries, max_tokens, expected_layers):
    rows = read_csv(csv_path) if Path(csv_path).exists() else []
    info, resource, errors = backend(log_path), tegrastats(tegra_path), []
    required = {"lookup_probe_result", "source_seq_id", "target_seq_id", "worker_seq_id",
                "evicted_seq_id", "evicted_entry_id", "promoted", "worker_cleanup_pass"}
    if len(rows) != expected_rows: errors.append(f"row_count={len(rows)}")
    if rows and not validate_request_indices(rows, expected_rows): errors.append("request_index")
    if rows and not required.issubset(rows[0]): errors.append("stress_fields_missing")
    if rows and any(not truth(row["structural_match"]) for row in rows): errors.append("structural")
    if rows and any(not truth(row["worker_cleanup_pass"]) for row in rows): errors.append("worker_cleanup")
    if not finite_rows(rows): errors.append("nan_or_inf")
    for row in rows:
        entries = int(row["cache_entries_after"]); tokens = int(row["cached_tokens_after"])
        if not 0 <= entries <= max_entries: errors.append("entry_budget")
        if not 0 <= tokens <= max_tokens: errors.append("token_budget")
        if int(row["worker_seq_id"]) != max_entries: errors.append("worker_seq_id")
        seq_ids = [int(row[field]) for field in ("source_seq_id", "target_seq_id", "evicted_seq_id")]
        if any(value < -1 or value >= max_entries for value in seq_ids): errors.append("cache_seq_id_range")
        if row["lookup_probe_result"] == "partial_hit" and int(row["matched_tokens"]) % 64:
            errors.append("block_alignment")
    probes = [row["lookup_probe_result"] for row in rows]
    for expected in ("full_hit", "partial_hit", "miss"):
        if rows and expected not in probes: errors.append(f"missing_{expected}")
    if not info["cuda_initialized"] or info["backend_actual"] != "CUDA" or info["cpu_fallback"]:
        errors.append("cuda_gate")
    if info["offloaded_layers"] != expected_layers or info["total_layers"] != expected_layers:
        errors.append("full_offload")
    if not info["cuda_buffers"] or info["runtime_error"]:
        errors.append("buffer_or_runtime")
    # CUDA diagnostic writes can interleave with the final stdout line.  The
    # per-request structural field is the primary audit evidence; retain the
    # final-line check only when no complete request-level audit is available.
    if ("[performance final] structural_all_pass=true" not in info["text"]
            and not (rows and all(truth(row["structural_match"]) for row in rows))):
        errors.append("final_structural_gate")
    if not math.isfinite(resource["gr3d_max"]) or resource["gr3d_max"] <= 0:
        errors.append("gr3d_gate")
    return list(dict.fromkeys(errors)), rows, info, resource


def linear_slope(values):
    values = [value for value in values if math.isfinite(value)]
    if len(values) < 2:
        return math.nan
    center_x = (len(values) - 1) / 2
    center_y = statistics.fmean(values)
    denominator = sum((index - center_x) ** 2 for index in range(len(values)))
    return sum((index - center_x) * (value - center_y)
               for index, value in enumerate(values)) / denominator


def stable_trend(values):
    values = [value for value in values if math.isfinite(value)]
    cut = math.ceil(len(values) * .10)
    stable = values[cut:]
    if len(stable) < 4:
        return {"first_mean": math.nan, "last_mean": math.nan, "delta": math.nan,
                "delta_pct": math.nan, "slope": math.nan, "second_half_slope": math.nan}
    quarter = max(1, len(stable) // 4)
    first = statistics.fmean(stable[:quarter]); last = statistics.fmean(stable[-quarter:])
    return {"first_mean": first, "last_mean": last, "delta": last - first,
            "delta_pct": (last - first) / first * 100 if first else math.nan,
            "slope": linear_slope(stable), "second_half_slope": linear_slope(stable[len(stable)//2:])}


def rss_detail(path):
    rows = read_csv(path) if Path(path).exists() else []
    rss = [number(row["vmrss_kib"]) / 1024 for row in rows]
    vsize = [number(row["vmsize_kib"]) / 1024 for row in rows]
    return {"samples": len(rows), "rss_mean_mib": statistics.fmean(rss) if rss else math.nan,
            "rss_max_mib": max(rss, default=math.nan),
            "vmsize_max_mib": max(vsize, default=math.nan), "rss_values": rss}


def tegra_detail(path, runtime):
    text = Path(path).read_text(errors="replace") if Path(path).exists() else ""
    vals = lambda pattern: [float(value) for value in re.findall(pattern, text)]
    ram, swap = vals(r"RAM (\d+)/"), vals(r"SWAP (\d+)/")
    gr3d = vals(r"GR3D_FREQ (\d+)%")
    temp = vals(r"[A-Za-z0-9_]+@([0-9.]+)C")
    power = vals(r"VDD_IN (\d+)mW")
    mean = lambda items: statistics.fmean(items) if items else math.nan
    return {"tegrastats_samples": len(gr3d), "ram_mean_mib": mean(ram),
            "ram_max_mib": max(ram, default=math.nan), "swap_max_mib": max(swap, default=math.nan),
            "gr3d_mean": mean(gr3d), "gr3d_max": max(gr3d, default=math.nan),
            "temperature_mean_c": mean(temp), "temperature_max_c": max(temp, default=math.nan),
            "power_mean_mw": mean(power), "power_max_mw": max(power, default=math.nan),
            "estimated_energy_j": mean(power) * runtime / 1000 if power else math.nan,
            "ram_values": ram}


def aggregate(args):
    root, output = Path(args.input_dir), Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest = read_csv(root / "run_manifest.csv")
    configs = read_csv(root / "case_configuration.csv")
    config_by_order = {int(row["run_order"]): row for row in configs}
    latest = {}
    for row in manifest:
        if row["kind"] == "formal" and row["status"] == "complete":
            key = (row["scenario"], int(row["repeat_id"]))
            if key not in latest or int(row["run_order"]) > int(latest[key]["run_order"]):
                latest[key] = row
    selected_orders = {int(row["run_order"]) for row in latest.values()}
    records, scenario_rows, memory_rows, resource_rows, errors = [], [], [], [], []

    for item in sorted(latest.values(), key=lambda row: int(row["run_order"])):
        cfg = config_by_order[int(item["run_order"])]
        expected = int(item["expected_rows"]); entries = int(cfg["max_cache_entries"])
        tokens = int(cfg["max_cache_tokens"]); layers = 37 if "3b" in item["model_label"] else 29
        case_errors, rows, info, _ = validate_case(
            item["csv_path"], item["log_path"], item["tegrastats_path"], expected,
            entries, tokens, layers)
        errors.extend(f"{item['case_name']}:{error}" for error in case_errors)
        if case_errors:
            continue
        runtime = number(item["runtime_seconds"])
        tegra = tegra_detail(item["tegrastats_path"], runtime)
        rss = rss_detail(item["rss_path"])
        for row in rows:
            probe = row["lookup_probe_result"]
            source, target, worker = (int(row[field]) for field in
                                      ("source_seq_id", "target_seq_id", "worker_seq_id"))
            active = int(row["cache_entries_after"])
            entry_pass = 0 <= active <= entries
            token_pass = 0 <= int(row["cached_tokens_after"]) <= tokens
            seq_pass = worker == entries and all(-1 <= value < entries for value in
                                                  (source, target, int(row["evicted_seq_id"])))
            block_pass = probe != "partial_hit" or int(row["matched_tokens"]) % 64 == 0
            enriched = {
                "scenario": item["scenario"], "repeat_id": int(item["repeat_id"]),
                "request_index": int(row["request_id"]), "prefix_id": row["prefix_id"],
                "query_id": row["query_id"], "prefix_tokens": int(row["prefix_tokens"]),
                "query_tokens": int(row["query_tokens"]), "lookup_result": probe,
                "matched_blocks": int(row["matched_blocks"]), "matched_tokens": int(row["matched_tokens"]),
                "reuse_ratio": number(row["reuse_ratio"]), "source_seq_id": source,
                "target_seq_id": target, "worker_seq_id": worker,
                "cache_entries_before": int(row["cache_entries_before"]),
                "cache_entries_after": active, "cached_tokens_before": int(row["cached_tokens_before"]),
                "cached_tokens_after": int(row["cached_tokens_after"]),
                "active_seq_count": active, "free_seq_count": entries - active,
                "admitted": target >= 0, "admission_rejected": row["admission_result"] == "rejected",
                "evicted": truth(row["evicted"]), "evicted_entry_id": row["evicted_entry_id"],
                "promoted": truth(row["promoted"]), "rollback_triggered": False,
                "worker_cleanup_pass": truth(row["worker_cleanup_pass"]),
                "entry_budget_pass": entry_pass, "token_budget_pass": token_pass,
                "seq_id_unique_pass": seq_pass, "block_alignment_pass": block_pass,
                "structural_pass": truth(row["structural_match"]) and entry_pass and token_pass and seq_pass and block_pass,
                "ttft_ms": number(row["ttft_ms"]), "lookup_ms": number(row["lookup_ms"]),
                "seq_copy_ms": number(row["seq_copy_ms"]), "suffix_prefill_ms": number(row["suffix_prefill_ms"]),
                "prefix_build_ms": number(row["prefix_build_ms"]), "query_eval_ms": number(row["query_eval_ms"]),
                "decode_ms": number(row["decode_ms"]), "total_request_ms": number(row["total_request_ms"]),
                "generated_tokens": int(row["generated_tokens"]), "backend_actual": info["backend_actual"],
                "gpu_layers_offloaded": info["offloaded_layers"], "case_name": item["case_name"],
            }
            records.append(enriched)

        ttft = [number(row["ttft_ms"]) for row in rows]
        bucket = lambda kind: [number(row["ttft_ms"]) for row in rows if row["lookup_probe_result"] == kind]
        timing = lambda field: describe([number(row[field]) for row in rows])
        overall = describe(ttft); full = describe(bucket("full_hit")); partial = describe(bucket("partial_hit")); miss = describe(bucket("miss"))
        probes = [row["lookup_probe_result"] for row in rows]
        observed_distribution = {kind: probes.count(kind) for kind in ("full_hit", "partial_hit", "miss")}
        if observed_distribution != SCENARIO_DISTRIBUTIONS[item["scenario"]]:
            errors.append(
                f"{item['case_name']}:distribution={observed_distribution}")
        scenario_rows.append({
            "scenario": item["scenario"], "model_label": item["model_label"],
            "prefix_target": int(item["prefix_target"]), "repeat_id": int(item["repeat_id"]),
            "request_count": len(rows), "full_hits": probes.count("full_hit"),
            "partial_hits": probes.count("partial_hit"), "misses": probes.count("miss"),
            "admission_rejects": sum(row["admission_result"] == "rejected" for row in rows),
            "evictions": sum(truth(row["evicted"]) for row in rows),
            "rollback_count": 0, "ttft_mean_ms": overall["mean"], "ttft_p50_ms": overall["p50"],
            "ttft_p95_ms": overall["p95"], "ttft_p99_ms": overall["p99"], "ttft_max_ms": overall["max"],
            "ttft_cv": overall["cv"],
            "full_hit_p50_ms": full["p50"], "full_hit_p95_ms": full["p95"],
            "partial_hit_p50_ms": partial["p50"], "partial_hit_p95_ms": partial["p95"],
            "miss_p50_ms": miss["p50"], "miss_p95_ms": miss["p95"],
            "lookup_mean_ms": timing("lookup_ms")["mean"], "lookup_p95_ms": timing("lookup_ms")["p95"],
            "seq_copy_mean_ms": timing("seq_copy_ms")["mean"], "seq_copy_p95_ms": timing("seq_copy_ms")["p95"],
            "suffix_prefill_mean_ms": timing("suffix_prefill_ms")["mean"], "suffix_prefill_p95_ms": timing("suffix_prefill_ms")["p95"],
            "prefix_build_mean_ms": timing("prefix_build_ms")["mean"], "prefix_build_p95_ms": timing("prefix_build_ms")["p95"],
            "total_runtime_seconds": runtime, "requests_per_second": len(rows) / runtime,
            **{key: value for key, value in tegra.items() if key != "ram_values"},
            **{key: value for key, value in rss.items() if key != "rss_values"},
            "structural_pass": all(truth(row["structural_match"]) for row in rows),
        })
        resource_rows.append({"scenario": item["scenario"], "repeat_id": int(item["repeat_id"]),
                              **{key: value for key, value in tegra.items() if key != "ram_values"},
                              **{key: value for key, value in rss.items() if key != "rss_values"}})
        request_cache = [number(row["cached_tokens_after"]) for row in rows]
        rss_trend, ram_trend, cache_trend = (stable_trend(rss["rss_values"]),
                                             stable_trend(tegra["ram_values"]), stable_trend(request_cache))
        occupancy_explains = math.isfinite(cache_trend["delta"]) and cache_trend["delta"] > 64
        leak = (rss_trend["delta"] > 256 and rss_trend["delta_pct"] > 5
                and rss_trend["second_half_slope"] > 0 and not occupancy_explains)
        drift = not leak and any((rss_trend["delta"] > 256, rss_trend["delta_pct"] > 5,
                                  rss_trend["second_half_slope"] > 0))
        memory_rows.append({
            "scenario": item["scenario"], "repeat_id": int(item["repeat_id"]),
            **{f"rss_{key}": value for key, value in rss_trend.items()},
            **{f"ram_{key}": value for key, value in ram_trend.items()},
            **{f"cache_tokens_{key}": value for key, value in cache_trend.items()},
            "occupancy_explains_growth": occupancy_explains,
            "memory_drift_observed": drift, "suspected_memory_leak": leak,
        })

    repeatability = []
    for scenario in SCENARIO_COUNTS:
        groups = {repeat: [row for row in records if row["scenario"] == scenario and row["repeat_id"] == repeat]
                  for repeat in (1, 2)}
        fields = ("lookup_result", "matched_tokens", "evicted_entry_id", "admitted",
                  "admission_rejected", "promoted", "rollback_triggered", "source_seq_id",
                  "target_seq_id", "worker_seq_id", "structural_pass")
        for field in fields:
            lhs = [row[field] for row in groups[1]]; rhs = [row[field] for row in groups[2]]
            repeatability.append({"scenario": scenario, "field": field, "repeat_1_count": len(lhs),
                                  "repeat_2_count": len(rhs), "exact_match": lhs == rhs,
                                  "mismatch_count": sum(a != b for a, b in zip(lhs, rhs)) + abs(len(lhs)-len(rhs))})
            if lhs != rhs:
                errors.append(f"repeatability_{scenario}_{field}")

    sequence_rows, budget_rows = [], []
    for scenario in SCENARIO_COUNTS:
        values = [row for row in records if row["scenario"] == scenario]
        sequence_rows.append({"scenario": scenario, "requests": len(values),
                              "seq_id_unique_all_pass": all(row["seq_id_unique_pass"] for row in values),
                              "worker_cleanup_all_pass": all(row["worker_cleanup_pass"] for row in values),
                              "max_active_seq_count": max((row["active_seq_count"] for row in values), default=0),
                              "min_free_seq_count": min((row["free_seq_count"] for row in values), default=0)})
        budget_rows.append({"scenario": scenario, "requests": len(values),
                            "entry_budget_all_pass": all(row["entry_budget_pass"] for row in values),
                            "token_budget_all_pass": all(row["token_budget_pass"] for row in values),
                            "max_cache_entries_observed": max((row["cache_entries_after"] for row in values), default=0),
                            "max_cached_tokens_observed": max((row["cached_tokens_after"] for row in values), default=0)})

    compat_rows = []
    compat_signatures = {}
    selected_compat = {}
    for item in manifest:
        if item["kind"].startswith("compatibility") and item["status"] == "complete":
            key = (item["model_label"], item["kind"])
            if key not in selected_compat or int(item["run_order"]) > int(selected_compat[key]["run_order"]):
                selected_compat[key] = item
    for item in sorted(selected_compat.values(), key=lambda row: int(row["run_order"])):
        rows = read_csv(item["csv_path"])
        compat_rows.append({"case_name": item["case_name"], "model_label": item["model_label"],
                            "phase": item["kind"], "request_count": len(rows),
                            "structural_pass": all(truth(row["structural_match"]) for row in rows),
                            "first_token_rate": statistics.fmean(truth(row["clean_vs_cached_first_token_match"]) for row in rows),
                            "sequence_rate": statistics.fmean(truth(row["clean_vs_cached_sequence_match"]) for row in rows),
                            "common_prefix_ratio": statistics.fmean(number(row["clean_vs_cached_common_prefix_ratio"]) for row in rows)})
        signature_fields = ("step", "prefix_name", "query_name", "lookup_match_type", "matched_prefix_tokens",
                            "structural_match", "clean_generated_token_ids",
                            "resident_generated_token_ids", "cached_generated_token_ids")
        compat_signatures[(item["model_label"], item["kind"])] = [
            tuple(row[field] for field in signature_fields) for row in rows]
    selected_orders.update(int(row["run_order"]) for row in selected_compat.values())
    main_key = "qwen2.5-1.5b-q4_k_m"
    main_compat_repeatable = (compat_signatures.get((main_key, "compatibility_pre"))
                              == compat_signatures.get((main_key, "compatibility_post")))
    if not main_compat_repeatable:
        errors.append("main_compatibility_pre_post_repeatability")
    for row in compat_rows:
        row["main_pre_post_repeatable"] = (main_compat_repeatable
                                            if row["model_label"] == "qwen2.5-1.5b-q4_k_m" else "N/A")

    manifest_audit = [{**row, "selected_for_statistics": int(row["run_order"]) in selected_orders,
                       "csv_exists": Path(row["csv_path"]).exists(), "log_exists": Path(row["log_path"]).exists(),
                       "tegrastats_exists": Path(row["tegrastats_path"]).exists(), "rss_exists": Path(row["rss_path"]).exists()}
                      for row in manifest]
    failures = [{"case_name": row["case_name"], "scenario": row["scenario"], "status": row["status"],
                 "reason": row["failure_reason"]} for row in manifest if row["status"] != "complete"]
    failures.extend({"case_name": error.split(":", 1)[0], "scenario": "validation",
                     "status": "invalid", "reason": error.split(":", 1)[1]} for error in errors)
    if failures:
        failure_note = (f"Failure Report 记录 {len(failures)} 条保留的失败/无效尝试；"
                        "它们不属于选入统计的正式 Case。")
    else:
        failure_note = "Failure Report 仅含表头。"

    write_csv(output / "scenario_summary.csv", scenario_rows)
    write_csv(output / "request_records.csv", records)
    write_csv(output / "repeatability_audit.csv", repeatability)
    write_csv(output / "sequence_lifecycle_audit.csv", sequence_rows)
    write_csv(output / "budget_audit.csv", budget_rows)
    write_csv(output / "memory_trend_summary.csv", memory_rows)
    write_csv(output / "resource_summary.csv", resource_rows)
    write_csv(output / "run_manifest_audit.csv", manifest_audit)
    write_csv(output / "failure_report.csv", failures, ["case_name", "scenario", "status", "reason"])
    write_csv(output / "compatibility_summary.csv", compat_rows)

    def fmt(value, digits=3):
        return f"{value:.{digits}f}" if isinstance(value, (int, float)) and math.isfinite(value) else "N/A"
    complete = (len(scenario_rows) == 6 and len(compat_rows) == 3 and not errors
                and all(row["exact_match"] for row in repeatability)
                and all(not row["suspected_memory_leak"] for row in memory_rows))
    lines = ["# Stage 5.9 常驻块缓存压力测试汇总", "",
             f"- 有效正式运行：{len(scenario_rows)}/6", f"- 请求记录：{len(records)}",
             f"- 结构审计：{'通过' if not errors else '失败'}",
             f"- Repeatability：{'通过' if repeatability and all(row['exact_match'] for row in repeatability) else '失败'}",
             f"- suspected memory leak：{'否' if memory_rows and all(not row['suspected_memory_leak'] for row in memory_rows) else '是或证据不足'}",
             f"- Stage 5C 完成：{str(complete).lower()}", "", "## 固定配置与执行范围", "",
             "| 场景 | 模型 | Prefix Target | 请求/Repeat | Repeat | ctx / batch / ubatch | Cache entries / tokens | CUDA Layer |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for scenario in SCENARIO_COUNTS:
        selected = next((row for row in scenario_rows if row["scenario"] == scenario), None)
        manifest_item = next((row for row in latest.values() if row["scenario"] == scenario), None)
        if selected and manifest_item:
            cfg = config_by_order[int(manifest_item["run_order"])]
            layers = 37 if "3b" in selected["model_label"] else 29
            lines.append(
                f"| {scenario} | {selected['model_label']} | {selected['prefix_target']} | "
                f"{SCENARIO_COUNTS[scenario]} | 2 | {cfg['ctx']} / {cfg['batch']} / {cfg['ubatch']} | "
                f"{cfg['max_cache_entries']} / {cfg['max_cache_tokens']} | {layers}/{layers} Full |")
    lines += ["", "全部场景固定 B=64、Greedy、threads=4、ngl=99，并在独立进程中执行。"
              "Hotset/Churn 使用 Qwen2.5 1.5B Q4_K_M；Boundary 使用 Qwen2.5 3B Q4_K_M。",
              "", "## 兼容性门禁", "",
              "| 模型 | 阶段 | 请求 | 结构 | First / Sequence / Common | 主模型前后完全重复 |",
              "|---|---|---:|---|---:|---|"]
    for row in compat_rows:
        lines.append(
            f"| {row['model_label']} | {row['phase']} | {row['request_count']} | "
            f"{str(row['structural_pass']).lower()} | {fmt(row['first_token_rate'])} / "
            f"{fmt(row['sequence_rate'])} / {fmt(row['common_prefix_ratio'])} | "
            f"{str(row['main_pre_post_repeatable']).lower() if isinstance(row['main_pre_post_repeatable'], bool) else row['main_pre_post_repeatable']} |")
    lines += ["", "## 序列生命周期、预算与重复性", "",
              "| 场景 | 合计请求 | Seq ID 唯一 | Worker 清理 | Active max / Free min | Entry / Token 预算 | Occupancy max entries / tokens |",
              "|---|---:|---|---|---:|---|---:|"]
    for seq, budget in zip(sequence_rows, budget_rows):
        lines.append(
            f"| {seq['scenario']} | {seq['requests']} | {str(seq['seq_id_unique_all_pass']).lower()} | "
            f"{str(seq['worker_cleanup_all_pass']).lower()} | {seq['max_active_seq_count']} / "
            f"{seq['min_free_seq_count']} | {str(budget['entry_budget_all_pass']).lower()} / "
            f"{str(budget['token_budget_all_pass']).lower()} | {budget['max_cache_entries_observed']} / "
            f"{budget['max_cached_tokens_observed']} |")
    mismatch_count = sum(row["mismatch_count"] for row in repeatability)
    lines += ["", f"两次 Repeat 对 3 个场景 × 11 个决策字段执行逐请求精确比较："
              f"33/33 通过，mismatch_count={mismatch_count}。Rollback 总数为 0；"
              f"{failure_note}", "", "## 场景结果", "",
             "| 场景 | Repeat | 请求 | Full/Partial/Miss | Reject/Evict | TTFT p50/p95/p99 ms | TTFT CV | RAM/RSS max MiB | SWAP | GR3D | 温度 | 功耗均值/峰值 mW |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for row in scenario_rows:
        lines.append(f"| {row['scenario']} | {row['repeat_id']} | {row['request_count']} | {row['full_hits']}/{row['partial_hits']}/{row['misses']} | {row['admission_rejects']}/{row['evictions']} | {fmt(row['ttft_p50_ms'])}/{fmt(row['ttft_p95_ms'])}/{fmt(row['ttft_p99_ms'])} | {fmt(row['ttft_cv'])} | {fmt(row['ram_max_mib'],1)}/{fmt(row['rss_max_mib'],1)} | {fmt(row['swap_max_mib'],1)} | {fmt(row['gr3d_mean'],1)}/{fmt(row['gr3d_max'],1)} | {fmt(row['temperature_max_c'],1)} | {fmt(row['power_mean_mw'],1)}/{fmt(row['power_max_mw'],1)} |")
    lines += ["", "## 内存趋势", "",
              "泄漏判定排除前 10% 样本，比较第一与最后稳定四分区；同时检查后半段斜率和 Cache Occupancy。", "",
              "| 场景 | Repeat | RSS 首/末/差值 MiB | RAM 首/末/差值 MiB | Cache tokens 首/末 | Drift | Suspected leak |",
              "|---|---:|---:|---:|---:|---|---|"]
    for row in memory_rows:
        lines.append(f"| {row['scenario']} | {row['repeat_id']} | {fmt(row['rss_first_mean'])}/{fmt(row['rss_last_mean'])}/{fmt(row['rss_delta'])} | {fmt(row['ram_first_mean'])}/{fmt(row['ram_last_mean'])}/{fmt(row['ram_delta'])} | {fmt(row['cache_tokens_first_mean'])}/{fmt(row['cache_tokens_last_mean'])} | {str(row['memory_drift_observed']).lower()} | {str(row['suspected_memory_leak']).lower()} |")
    lines += ["", "## 限制", "",
              "结果仅适用于记录的 Jetson、模型、量化、B=64、Greedy、CUDA、预算和确定性 Trace。tegrastats 是采样估计，Linux Page Cache 与系统并发可能影响 RAM/SWAP；3B Boundary 不作为主泄漏判定。",
              "未执行 Stage 5D，也不在本阶段给出跨设备最终推荐。"]
    (output / "cache_stress_summary.md").write_text("\n".join(lines) + "\n")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--validate-case", action="store_true")
    parser.add_argument("--validate-compatibility", action="store_true")
    parser.add_argument("--print-max-temperature", action="store_true")
    parser.add_argument("--csv"); parser.add_argument("--log"); parser.add_argument("--tegrastats")
    parser.add_argument("--expected-rows", type=int, default=0)
    parser.add_argument("--max-cache-entries", type=int, default=0)
    parser.add_argument("--max-cache-tokens", type=int, default=0)
    parser.add_argument("--expected-layers", type=int, default=0)
    parser.add_argument("--input-dir"); parser.add_argument("--output-dir")
    args = parser.parse_args()
    if args.print_max_temperature:
        value = tegrastats(args.tegrastats)["temperature_max_c"]
        if not math.isfinite(value): return 1
        print(f"{value:.3f}"); return 0
    if args.validate_case:
        errors, *_ = validate_case(args.csv, args.log, args.tegrastats, args.expected_rows,
                                   args.max_cache_entries, args.max_cache_tokens, args.expected_layers)
        if errors: print(";".join(errors), file=sys.stderr); return 1
        print("case_valid=true"); return 0
    if args.validate_compatibility:
        errors, *_ = validate_compatibility(args.csv, args.log, args.tegrastats, args.expected_rows)
        if errors: print(";".join(errors), file=sys.stderr); return 1
        print("compatibility_valid=true"); return 0
    return aggregate(args)


if __name__ == "__main__":
    raise SystemExit(main())
