#!/usr/bin/env python3

import csv
import sys
from collections import defaultdict

def to_float(row, key):
    try:
        return float(row[key])
    except Exception:
        return 0.0

def to_int(row, key):
    try:
        return int(float(row[key]))
    except Exception:
        return 0

def avg(values):
    return sum(values) / len(values) if values else 0.0

def main():
    if len(sys.argv) != 2:
        print("Usage: summarize_prefix_cache_manager_benchmark.py <csv>")
        return 1

    csv_path = sys.argv[1]

    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))

    groups = defaultdict(list)

    for row in rows:
        key = (row["case_name"], row["max_cache_entries"])
        groups[key].append(row)

    print("")
    print("============================================================")
    print(" PrefixCacheManager Benchmark Summary")
    print("============================================================")
    print(f"csv = {csv_path}")
    print("")

    header = (
        "case_name",
        "entries",
        "requests",
        "hit_rate",
        "evictions",
        "all_match",
        "avg_baseline_ttft",
        "avg_cached_ttft",
        "avg_ttft_speedup",
        "avg_effective_prefill_speedup",
    )

    print(
        f"{header[0]:<28} {header[1]:>7} {header[2]:>8} "
        f"{header[3]:>9} {header[4]:>9} {header[5]:>9} "
        f"{header[6]:>18} {header[7]:>16} {header[8]:>17} {header[9]:>28}"
    )

    for (case_name, entries), group in sorted(groups.items(), key=lambda x: int(x[0][1])):
        requests = len(group)
        hits = sum(to_int(r, "hit") for r in group)
        evictions = sum(to_int(r, "evicted") for r in group)
        all_match = all(to_int(r, "match") == 1 for r in group)

        hit_rate = hits / requests if requests else 0.0

        avg_baseline_ttft = avg([to_float(r, "baseline_ttft_ms") for r in group])
        avg_cached_ttft = avg([to_float(r, "cached_ttft_ms") for r in group])
        avg_ttft_speedup = avg([to_float(r, "ttft_speedup") for r in group])
        avg_effective_prefill_speedup = avg(
            [to_float(r, "effective_prefill_speedup") for r in group]
        )

        print(
            f"{case_name:<28} {entries:>7} {requests:>8} "
            f"{hit_rate:>9.4f} {evictions:>9} {str(all_match):>9} "
            f"{avg_baseline_ttft:>18.4f} {avg_cached_ttft:>16.4f} "
            f"{avg_ttft_speedup:>17.4f} {avg_effective_prefill_speedup:>28.4f}"
        )

    print("============================================================")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())