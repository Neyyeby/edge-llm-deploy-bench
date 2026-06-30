#!/usr/bin/env python3
import argparse
import csv
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if not rows:
        print("[error] empty csv")
        return 1

    invalid = []
    valid = []

    for row in rows:
        model = row.get("model_name", "")
        n_predict = float(row.get("n_predict", "nan"))
        generated = float(row.get("runtime_generated_tokens_mean", "nan"))

        ok = abs(n_predict - generated) < 1e-6

        item = {
            "model": model,
            "size": row.get("model_size", ""),
            "quant": row.get("quant", ""),
            "n_predict": int(n_predict),
            "generated": generated,
            "tpot": row.get("runtime_tpot_ms_mean", ""),
            "total": row.get("runtime_total_ms_mean", ""),
            "gpu_mean": row.get("gpu_util_mean_mean", ""),
            "power": row.get("vdd_in_mw_mean_mean", ""),
            "ok": ok,
        }

        if ok:
            valid.append(item)
        else:
            invalid.append(item)

    print("============================================================")
    print(" Quant Pareto Validity Check")
    print("============================================================")
    print(f"[info] total rows  = {len(rows)}")
    print(f"[info] valid rows  = {len(valid)}")
    print(f"[info] invalid rows= {len(invalid)}")
    print()

    if invalid:
        print("[warning] invalid rows: generated_tokens_mean != n_predict")
        print("-" * 100)
        print(f"{'model':<18} {'size':<6} {'quant':<8} {'n_pred':>8} {'gen':>8} {'tpot':>10} {'total':>10}")
        for x in invalid:
            print(
                f"{x['model']:<18} "
                f"{x['size']:<6} "
                f"{x['quant']:<8} "
                f"{x['n_predict']:>8} "
                f"{x['generated']:>8.1f} "
                f"{x['tpot']:>10} "
                f"{x['total']:>10}"
            )
        print()

    print("[valid rows]")
    print("-" * 120)
    print(f"{'model':<18} {'size':<6} {'quant':<8} {'n_pred':>8} {'gen':>8} {'tpot':>10} {'total':>10} {'gpu':>10} {'power':>10}")
    for x in valid:
        print(
            f"{x['model']:<18} "
            f"{x['size']:<6} "
            f"{x['quant']:<8} "
            f"{x['n_predict']:>8} "
            f"{x['generated']:>8.1f} "
            f"{x['tpot']:>10} "
            f"{x['total']:>10} "
            f"{x['gpu_mean']:>10} "
            f"{x['power']:>10}"
        )

    if invalid:
        return 2

    return 0


if __name__ == "__main__":
    sys.exit(main())
