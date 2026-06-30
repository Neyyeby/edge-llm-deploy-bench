#!/usr/bin/env python3
import argparse
import os
import sys

try:
    import yaml
except ImportError:
    print("[error] PyYAML is not installed. Try: sudo apt-get install -y python3-yaml", file=sys.stderr)
    sys.exit(1)


def parse_filter(value):
    if not value:
        return None
    return {x.strip() for x in value.split(",") if x.strip()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/models.yaml")
    parser.add_argument("--filter", default="", help="Comma-separated short_name/name filter.")
    args = parser.parse_args()

    wanted = parse_filter(args.filter)

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    models = cfg.get("models", [])

    for m in models:
        enabled = bool(m.get("enabled", False))
        status = str(m.get("status", ""))

        if not enabled:
            continue

        short_name = str(m.get("short_name") or m.get("name"))
        name = str(m.get("name"))
        model_path = str(m.get("path"))
        model_size = str(m.get("model_size", ""))
        quant = str(m.get("quant", ""))

        if wanted is not None and short_name not in wanted and name not in wanted:
            continue

        if status != "available":
            raise RuntimeError(f"enabled model is not available: {short_name}, status={status}")

        if not os.path.isfile(model_path):
            raise RuntimeError(f"model file not found: {short_name}, path={model_path}")

        file_mb = os.path.getsize(model_path) / 1024 / 1024

        print(
            f"{short_name}\t"
            f"{model_path}\t"
            f"{model_size}\t"
            f"{quant}\t"
            f"{file_mb:.2f}"
        )


if __name__ == "__main__":
    main()
