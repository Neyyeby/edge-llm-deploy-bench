#!/usr/bin/env python3
import argparse
import csv
import math
import os
import re
from statistics import mean


RAM_RE = re.compile(r"RAM\s+(\d+)/(\d+)MB")
CPU_RE = re.compile(r"CPU\s+\[([^\]]+)\]")
GPU_RE = re.compile(r"GR3D_FREQ\s+(\d+)%")
GPU_TEMP_RE = re.compile(r"gpu@([0-9.]+)C")
CPU_TEMP_RE = re.compile(r"cpu@([0-9.]+)C")
TJ_TEMP_RE = re.compile(r"tj@([0-9.]+)C")
VDD_IN_RE = re.compile(r"VDD_IN\s+(\d+)mW/(\d+)mW")
VDD_CPU_GPU_CV_RE = re.compile(r"VDD_CPU_GPU_CV\s+(\d+)mW/(\d+)mW")
VDD_SOC_RE = re.compile(r"VDD_SOC\s+(\d+)mW/(\d+)mW")


def parse_metadata(path):
    meta = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or "=" not in line:
                continue
            k, v = line.split("=", 1)
            meta[k] = v
    return meta


def parse_cpu_utils(cpu_blob):
    utils = []
    for part in cpu_blob.split(","):
        part = part.strip()
        m = re.match(r"(\d+)%@", part)
        if m:
            utils.append(float(m.group(1)))
    return utils


def parse_line(line):
    line = line.strip()
    if not line:
        return None

    parts = line.split(" ", 1)
    if len(parts) < 2:
        return None

    try:
        sample_epoch_ms = int(parts[0])
        text = parts[1]
    except ValueError:
        return None

    sample = {
        "sample_epoch_ms": sample_epoch_ms,
    }

    m = RAM_RE.search(text)
    if m:
        sample["ram_used_mb"] = float(m.group(1))
        sample["ram_total_mb"] = float(m.group(2))

    m = CPU_RE.search(text)
    if m:
        cpu_utils = parse_cpu_utils(m.group(1))
        if cpu_utils:
            sample["cpu_util_mean"] = mean(cpu_utils)
            sample["cpu_util_max"] = max(cpu_utils)

    m = GPU_RE.search(text)
    if m:
        sample["gpu_util"] = float(m.group(1))

    m = GPU_TEMP_RE.search(text)
    if m:
        sample["gpu_temp_c"] = float(m.group(1))

    m = CPU_TEMP_RE.search(text)
    if m:
        sample["cpu_temp_c"] = float(m.group(1))

    m = TJ_TEMP_RE.search(text)
    if m:
        sample["tj_temp_c"] = float(m.group(1))

    m = VDD_IN_RE.search(text)
    if m:
        sample["vdd_in_mw"] = float(m.group(1))
        sample["vdd_in_avg_mw"] = float(m.group(2))

    m = VDD_CPU_GPU_CV_RE.search(text)
    if m:
        sample["vdd_cpu_gpu_cv_mw"] = float(m.group(1))
        sample["vdd_cpu_gpu_cv_avg_mw"] = float(m.group(2))

    m = VDD_SOC_RE.search(text)
    if m:
        sample["vdd_soc_mw"] = float(m.group(1))
        sample["vdd_soc_avg_mw"] = float(m.group(2))

    return sample


def safe_values(samples, field):
    values = []
    for s in samples:
        if field in s:
            values.append(float(s[field]))
    return values


def stat_mean(samples, field):
    values = safe_values(samples, field)
    if not values:
        return ""
    return sum(values) / len(values)


def stat_max(samples, field):
    values = safe_values(samples, field)
    if not values:
        return ""
    return max(values)


def stat_min(samples, field):
    values = safe_values(samples, field)
    if not values:
        return ""
    return min(values)


def fmt(x):
    if x == "":
        return ""
    if isinstance(x, float):
        if math.isnan(x):
            return ""
        return f"{x:.4f}"
    return str(x)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tegrastats", required=True, help="Raw tegrastats log path.")
    parser.add_argument("--metadata", required=True, help="Metadata env path.")
    parser.add_argument("--output", required=True, help="Output profiling summary CSV.")
    parser.add_argument(
        "--window",
        choices=["runtime", "all"],
        default="runtime",
        help="Use runtime window from metadata or all tegrastats samples.",
    )
    args = parser.parse_args()

    meta = parse_metadata(args.metadata)

    start_ms = int(meta["START_EPOCH_MS"])
    end_ms = int(meta["END_EPOCH_MS"])

    samples_all = []
    with open(args.tegrastats, "r", encoding="utf-8") as f:
        for line in f:
            sample = parse_line(line)
            if sample is not None:
                samples_all.append(sample)

    if args.window == "runtime":
        samples = [
            s for s in samples_all
            if start_ms <= s["sample_epoch_ms"] <= end_ms
        ]
    else:
        samples = samples_all

    if not samples:
        raise RuntimeError("no samples selected; check timestamp prefix and metadata window")

    row = {
        "case_name": meta.get("CASE_NAME", ""),
        "model_name": meta.get("MODEL_NAME", ""),
        "sampler": meta.get("SAMPLER", ""),
        "n_predict": meta.get("N_PREDICT", ""),
        "ctx": meta.get("CTX", ""),
        "ngl": meta.get("NGL", ""),
        "threads": meta.get("THREADS", ""),
        "interval_ms": meta.get("INTERVAL_MS", ""),
        "window": args.window,
        "start_epoch_ms": start_ms,
        "end_epoch_ms": end_ms,
        "duration_ms": end_ms - start_ms,
        "num_samples_all": len(samples_all),
        "num_samples_selected": len(samples),

        "ram_used_mb_mean": stat_mean(samples, "ram_used_mb"),
        "ram_used_mb_max": stat_max(samples, "ram_used_mb"),
        "ram_total_mb_mean": stat_mean(samples, "ram_total_mb"),

        "cpu_util_mean": stat_mean(samples, "cpu_util_mean"),
        "cpu_util_max": stat_max(samples, "cpu_util_max"),

        "gpu_util_mean": stat_mean(samples, "gpu_util"),
        "gpu_util_max": stat_max(samples, "gpu_util"),

        "gpu_temp_c_mean": stat_mean(samples, "gpu_temp_c"),
        "gpu_temp_c_max": stat_max(samples, "gpu_temp_c"),

        "cpu_temp_c_mean": stat_mean(samples, "cpu_temp_c"),
        "cpu_temp_c_max": stat_max(samples, "cpu_temp_c"),

        "tj_temp_c_mean": stat_mean(samples, "tj_temp_c"),
        "tj_temp_c_max": stat_max(samples, "tj_temp_c"),

        "vdd_in_mw_mean": stat_mean(samples, "vdd_in_mw"),
        "vdd_in_mw_max": stat_max(samples, "vdd_in_mw"),

        "vdd_cpu_gpu_cv_mw_mean": stat_mean(samples, "vdd_cpu_gpu_cv_mw"),
        "vdd_cpu_gpu_cv_mw_max": stat_max(samples, "vdd_cpu_gpu_cv_mw"),

        "vdd_soc_mw_mean": stat_mean(samples, "vdd_soc_mw"),
        "vdd_soc_mw_max": stat_max(samples, "vdd_soc_mw"),

        "tegrastats_log": args.tegrastats,
        "metadata": args.metadata,
    }

    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    fieldnames = list(row.keys())

    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerow({k: fmt(v) for k, v in row.items()})

    print("[ok] parsed tegrastats")
    print(f"[info] samples_all      = {len(samples_all)}")
    print(f"[info] samples_selected = {len(samples)}")
    print(f"[info] output           = {args.output}")
    print(f"[summary] gpu_util_mean = {fmt(row['gpu_util_mean'])}")
    print(f"[summary] gpu_util_max  = {fmt(row['gpu_util_max'])}")
    print(f"[summary] ram_used_mean = {fmt(row['ram_used_mb_mean'])} MB")
    print(f"[summary] vdd_in_mean   = {fmt(row['vdd_in_mw_mean'])} mW")


if __name__ == "__main__":
    main()
