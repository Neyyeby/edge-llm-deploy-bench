#!/usr/bin/env python3
"""Generate deterministic, tokenizer-calibrated long-prefix workloads."""

import argparse
import json
import re
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_ROOT = ROOT / "prompts/long_prefix_benchmark"
TEMPLATES = (
    "edge_inference_manual.txt", "device_troubleshooting_manual.txt",
    "cuda_analysis_manual.txt", "kv_lifecycle_manual.txt",
    "configuration_schema_manual.txt", "rag_operations_manual.txt",
)


def render_corpus(theme_offset: int, sections: int = 180) -> str:
    templates = [(TEMPLATE_ROOT / name).read_text() for name in TEMPLATES]
    rendered = []
    for index in range(sections):
        template = templates[(index + theme_offset) % len(templates)]
        rendered.append(template.format(section_id=f"{theme_offset + 1}-{index + 1:03d}"))
    return "\n\n".join(rendered) + "\n"


class TokenCounter:
    def __init__(self, tokenizer: Path, model: Path, scratch: Path):
        self.tokenizer = tokenizer
        self.model = model
        self.scratch = scratch
        self.calls = 0

    def count(self, text: str) -> int:
        self.calls += 1
        path = self.scratch / f"token_count_{self.calls:04d}.txt"
        path.write_text(text)
        result = subprocess.run(
            [str(self.tokenizer), "--model", str(self.model), "--file", str(path),
             "--show-count", "--log-disable"], text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
        matches = re.findall(r"Total number of tokens:\s*(\d+)", result.stdout)
        if not matches:
            raise RuntimeError(f"tokenizer count missing for {path}")
        return int(matches[-1])

    def ids(self, text: str) -> list[int]:
        self.calls += 1
        path = self.scratch / f"token_ids_{self.calls:04d}.txt"
        path.write_text(text)
        result = subprocess.run(
            [str(self.tokenizer), "--model", str(self.model), "--file", str(path),
             "--ids", "--log-disable"], text=True,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=True)
        match = re.search(r"\[[0-9, ]*\]", result.stdout)
        if not match:
            raise RuntimeError(f"tokenizer IDs missing for {path}")
        return json.loads(match.group(0))


def fit_text(counter: TokenCounter, corpus: str, target: int, prefix: str = ""):
    prefix_count = counter.count(prefix) if prefix else 0
    full_count = counter.count(prefix + corpus)
    available_tokens = max(1, full_count - prefix_count)
    wanted_tokens = max(1, target - prefix_count)
    length = max(1, min(len(corpus), round(len(corpus) * wanted_tokens / available_tokens)))
    best = None
    for _ in range(6):
        candidate = prefix + corpus[:length]
        count = counter.count(candidate)
        score = abs(count - target)
        if best is None or score < best[0]:
            best = (score, candidate, count)
        if count == target:
            break
        observed_tokens = max(1, count - prefix_count)
        revised = round(length * wanted_tokens / observed_tokens)
        if revised == length:
            revised += 1 if count < target else -1
        length = max(1, min(len(corpus), revised))
    return best[1], best[2]


def fit_shared(counter: TokenCounter, base: str, target: int):
    full_count = counter.count(base)
    length = max(1, min(len(base), round(len(base) * target / full_count)))
    best = None
    for _ in range(6):
        candidate = base[:length]
        count = counter.count(candidate)
        score = abs(count - target)
        if best is None or score < best[0]:
            best = (score, candidate, count)
        if count == target:
            break
        revised = round(length * target / max(1, count))
        if revised == length:
            revised += 1 if count < target else -1
        length = max(1, min(len(base), revised))
    return best[1], best[2]


def relative(path: Path) -> str:
    return str(path.relative_to(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--model-id", required=True)
    parser.add_argument("--target-prefix-tokens", required=True, type=int)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    scratch = output / ".calibration"
    scratch.mkdir(exist_ok=True)
    counter = TokenCounter(args.tokenizer, args.model, scratch)
    target = args.target_prefix_tokens

    corpora = [render_corpus(offset) for offset in range(8)]
    texts, counts = {}, {}
    for name, corpus in zip(("prefix_a", "prefix_b", "prefix_c", "prefix_d"), corpora):
        texts[name], counts[name] = fit_text(counter, corpus, target)

    shared_metadata = {}
    base_ids = counter.ids(texts["prefix_a"])
    for label, ratio, corpus in (("partial_75", .75, corpora[4]),
                                 ("partial_50", .50, corpora[5]),
                                 ("partial_25", .25, corpora[6])):
        desired_matched = round(target * ratio / args.block_size) * args.block_size
        shared_target = desired_matched
        for _ in range(4):
            shared, shared_tokens = fit_shared(counter, texts["prefix_a"], shared_target)
            marker = f"\n\nDIVERGENT {label.upper()} CONTINUATION\n"
            text, actual = fit_text(counter, corpus, target, shared + marker)
            partial_ids = counter.ids(text)
            common_tokens = 0
            for base_token, partial_token in zip(base_ids, partial_ids):
                if base_token != partial_token:
                    break
                common_tokens += 1
            expected_matched = (common_tokens // args.block_size) * args.block_size
            if expected_matched == desired_matched:
                break
            shared_target += desired_matched - common_tokens
        else:
            raise RuntimeError(
                f"{label} could not calibrate {desired_matched} matched tokens")
        texts[label], counts[label] = text, actual
        shared_metadata[label] = {
            "shared_text_tokens": shared_tokens,
            "desired_block_aligned_matched_tokens": desired_matched,
            "actual_common_prefix_tokens": common_tokens,
            "expected_block_aligned_matched_tokens": expected_matched,
            "expected_reuse_ratio": expected_matched / actual,
        }

    texts["short_prefix"], counts["short_prefix"] = fit_text(counter, corpora[7], 48)
    for name, actual in counts.items():
        if name != "short_prefix" and abs(actual - target) / target > .05:
            raise RuntimeError(f"{name} token calibration {actual} outside ±5% of {target}")
    bucket_bounds = {"partial_25": (.17, .33), "partial_50": (.42, .58),
                     "partial_75": (.67, .83)}
    for name, (lower, upper) in bucket_bounds.items():
        ratio = shared_metadata[name]["expected_reuse_ratio"]
        if not lower <= ratio <= upper:
            raise RuntimeError(f"{name} expected reuse ratio {ratio:.4f} outside bucket")

    prefix_types = {"prefix_a": "rag_document", "partial_75": "rag_document",
                    "partial_50": "rag_document", "partial_25": "rag_document",
                    "prefix_b": "system_prompt", "prefix_c": "code_context",
                    "prefix_d": "tool_schema", "short_prefix": "conversation_history"}
    prefix_lines = ["# prefix_id\tprefix_type\tsource_file"]
    for name in ("prefix_a", "partial_75", "partial_50", "partial_25",
                 "prefix_b", "prefix_c", "prefix_d", "short_prefix"):
        path = output / f"{name}.txt"
        path.write_text(texts[name])
        prefix_lines.append(f"{name}\t{prefix_types[name]}\t{relative(path)}")
    (output / "prefix_manifest.tsv").write_text("\n".join(prefix_lines) + "\n")
    query_answer, query_json = TEMPLATE_ROOT / "query_answer.txt", TEMPLATE_ROOT / "query_json.txt"
    (output / "query_manifest.tsv").write_text(
        "# query_id\tsource_file\n" f"q_answer\t{relative(query_answer)}\n"
        f"q_json\t{relative(query_json)}\n")
    # Revisit A between partial requests so the two-entry LRU retains the
    # intended lookup source while each newly admitted partial entry is
    # evicted. This preserves the required 75/50/25 ordering and produces the
    # target buckets from actual B=64 lookup telemetry.
    trace = (("prefix_a", "q_answer"), ("prefix_a", "q_json"),
             ("partial_75", "q_answer"), ("prefix_a", "q_json"),
             ("partial_50", "q_json"), ("prefix_a", "q_answer"),
             ("partial_25", "q_answer"), ("prefix_b", "q_json"),
             ("prefix_b", "q_answer"), ("prefix_c", "q_json"),
             ("prefix_d", "q_answer"), ("prefix_a", "q_json"),
             ("short_prefix", "q_answer"), ("short_prefix", "q_json"))
    (output / "request_trace.tsv").write_text(
        "# prefix_id\tquery_id\n" + "".join(f"{p}\t{q}\n" for p, q in trace))
    metadata = {
        "model_id": args.model_id, "model_path": str(args.model),
        "tokenizer": str(args.tokenizer), "target_prefix_tokens": target,
        "block_size": args.block_size, "tokenizer_calls": counter.calls,
        "prefixes": {name: {"actual_prefix_tokens": count,
                             "error_ratio": (count - (48 if name == "short_prefix" else target)) /
                                            (48 if name == "short_prefix" else target),
                             **shared_metadata.get(name, {})}
                     for name, count in counts.items()},
        "request_count": len(trace),
    }
    (output / "workload_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, sort_keys=True))


if __name__ == "__main__":
    main()
