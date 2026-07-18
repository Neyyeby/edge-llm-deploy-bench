#!/usr/bin/env python3
"""Generate deterministic, tokenizer-calibrated Stage 5.9 stress traces."""

import argparse
import hashlib
import json
from pathlib import Path

from generate_stage_5_8_long_prefix_workload import TokenCounter, fit_shared, fit_text


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE_ROOT = ROOT / "prompts/cache_stress"
SEED = 590064
SCENARIOS = {
    "hotset": {"requests": 200, "entries": 6, "base_count": 13},
    "churn": {"requests": 300, "entries": 1, "base_count": 12},
    "boundary": {"requests": 100, "entries": 2, "base_count": 8},
}


def render_corpus(stream_id: int, sections: int = 260) -> str:
    templates = [
        (TEMPLATE_ROOT / "operations_manual.txt").read_text(),
        (TEMPLATE_ROOT / "incident_runbook.txt").read_text(),
    ]
    lines = [f"UNIQUE STRESS STREAM {stream_id:03d}. This identity separates the first cache block."]
    for index in range(sections):
        lines.append(templates[(index + stream_id) % len(templates)].format(
            stream_id=f"{stream_id:03d}", section_id=f"{index + 1:04d}"))
    return "\n\n".join(lines) + "\n"


def category_targets(scenario: str) -> dict[str, int]:
    if scenario == "hotset":
        return {"full_hit": 120, "partial_hit": 50, "miss": 30}
    if scenario == "churn":
        return {"full_hit": 60, "partial_hit": 60, "miss": 180}
    if scenario == "boundary":
        return {"full_hit": 40, "partial_hit": 20, "miss": 40}
    raise ValueError(scenario)


class LruPlan:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.step = 0
        self.entries: dict[str, int] = {}

    def miss(self, prefix_id: str):
        assert prefix_id not in self.entries
        self.step += 1
        if len(self.entries) >= self.capacity:
            victim = min(self.entries, key=lambda item: (self.entries[item], item))
            del self.entries[victim]
        self.entries[prefix_id] = self.step

    def full(self, prefix_id: str):
        assert prefix_id in self.entries
        self.step += 1
        self.entries[prefix_id] = self.step

    def partial(self, prefix_id: str, source_id: str):
        assert source_id in self.entries and prefix_id not in self.entries
        self.step += 1
        self.entries[source_id] = self.step
        if len(self.entries) >= self.capacity:
            candidates = [item for item in self.entries if item != source_id]
            assert candidates
            victim = min(candidates, key=lambda item: (self.entries[item], item))
            del self.entries[victim]
        self.entries[prefix_id] = self.step


def hotset_trace(base_ids: list[str], partial_sources: dict[str, str], short_id: str):
    hot, cold = base_ids[:5], base_ids[5:]
    plan = LruPlan(6)
    trace: list[tuple[str, str]] = []
    counts = {"full_hit": 0, "partial_hit": 0, "miss": 0}
    query_index = 0

    def emit(prefix_id: str, category: str):
        nonlocal query_index
        trace.append((prefix_id, "q_status" if query_index % 2 == 0 else "q_json"))
        query_index += 1
        counts[category] += 1

    for prefix_id in hot:
        plan.miss(prefix_id); emit(prefix_id, "miss")
    # Exercise the short-prefix bypass twice without mutating the simulated LRU.
    # These remain uncached misses and count toward the planned miss distribution.
    emit(short_id, "miss")
    emit(short_id, "miss")

    remaining = {"full_hit": 120, "partial_hit": 50, "miss": 23}
    pattern = ("full_hit", "full_hit", "partial_hit", "full_hit", "miss",
               "full_hit", "partial_hit", "full_hit")
    cursor = 0
    full_cursor = 0
    partial_ids = sorted(partial_sources)
    while sum(remaining.values()):
        category = pattern[cursor % len(pattern)]
        cursor += 1
        if remaining[category] == 0:
            continue
        if category == "full_hit":
            resident_hot = [item for item in hot if item in plan.entries]
            resident = resident_hot or sorted(plan.entries)
            prefix_id = resident[full_cursor % len(resident)]
            full_cursor += 1
            plan.full(prefix_id)
        elif category == "partial_hit":
            candidates = [item for item in partial_ids
                          if item not in plan.entries and partial_sources[item] in plan.entries]
            if not candidates:
                continue
            prefix_id = candidates[0]
            plan.partial(prefix_id, partial_sources[prefix_id])
        else:
            candidates = [item for item in hot if item not in plan.entries]
            if not candidates:
                candidates = [item for item in cold if item not in plan.entries]
            prefix_id = candidates[0]
            plan.miss(prefix_id)
        emit(prefix_id, category)
        remaining[category] -= 1
    assert len(trace) == 200 and counts == category_targets("hotset")
    return trace


def churn_trace(base_ids: list[str], partial_by_source: dict[str, list[str]], short_id: str):
    trace = []
    for cycle in range(30):
        a, b, c, d = [base_ids[(cycle * 4 + offset) % len(base_ids)] for offset in range(4)]
        p75, p50 = partial_by_source[a][:2]
        trace.extend(((a, "q_status"), (a, "q_json"), (p75, "q_status"),
                      (a, "q_json"), (p50, "q_json"), (b, "q_status"),
                      (c, "q_json"), (d, "q_status"), (a, "q_json"),
                      (short_id, "q_status")))
    assert len(trace) == 300
    return trace


def boundary_trace(base_ids: list[str], partial_by_source: dict[str, list[str]], short_id: str):
    trace = []
    for cycle in range(10):
        a, b, c = [base_ids[(cycle * 3 + offset) % len(base_ids)] for offset in range(3)]
        p75, p50 = partial_by_source[a][:2]
        trace.extend(((a, "q_status"), (a, "q_json"), (p75, "q_status"),
                      (a, "q_json"), (p50, "q_json"), (b, "q_status"),
                      (b, "q_json"), (c, "q_status"), (c, "q_json"),
                      (short_id, "q_status")))
    assert len(trace) == 100
    return trace


def workload_digest(output: Path, names: list[str]) -> str:
    digest = hashlib.sha256()
    for name in sorted(names):
        path = output / name
        digest.update(name.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def verify(output: Path) -> int:
    metadata = json.loads((output / "workload_metadata.json").read_text())
    actual = workload_digest(output, metadata["hashed_files"])
    if actual != metadata["workload_sha256"]:
        raise RuntimeError(f"workload SHA256 mismatch: {actual} != {metadata['workload_sha256']}")
    print(actual)
    return 0


def relative(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT))


def generate(args) -> int:
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    scratch = output / ".calibration"
    scratch.mkdir(exist_ok=True)
    counter = TokenCounter(args.tokenizer, args.model, scratch)
    target = args.prefix_target
    spec = SCENARIOS[args.scenario]

    texts, counts = {}, {}
    base_ids = [f"base_{index:02d}" for index in range(spec["base_count"])]
    for index, prefix_id in enumerate(base_ids):
        texts[prefix_id], counts[prefix_id] = fit_text(counter, render_corpus(index), target)

    ratios = (.75, .50, .25) if args.scenario == "hotset" else (.75, .50)
    source_ids = base_ids[:5] if args.scenario == "hotset" else base_ids
    partial_sources: dict[str, str] = {}
    partial_by_source: dict[str, list[str]] = {item: [] for item in source_ids}
    partial_meta = {}
    stream = 100
    for source_id in source_ids:
        source_ids_tokens = counter.ids(texts[source_id])
        for ratio in ratios:
            label = f"partial_{source_id}_{int(ratio * 100):02d}"
            desired = round(target * ratio / args.block_size) * args.block_size
            shared_target = desired
            for variant in range(5):
                shared, shared_tokens = fit_shared(counter, texts[source_id], shared_target)
                marker = f"\n\nDIVERGENT STRESS CONTINUATION {label} {variant}\n"
                text, actual = fit_text(counter, render_corpus(stream), target, shared + marker)
                ids = counter.ids(text)
                common = 0
                for lhs, rhs in zip(source_ids_tokens, ids):
                    if lhs != rhs:
                        break
                    common += 1
                matched = common // args.block_size * args.block_size
                if matched == desired:
                    break
                shared_target += desired - common
            else:
                raise RuntimeError(f"unable to calibrate {label}")
            stream += 1
            texts[label], counts[label] = text, actual
            partial_sources[label] = source_id
            partial_by_source[source_id].append(label)
            partial_meta[label] = {
                "source_prefix_id": source_id,
                "shared_text_tokens": shared_tokens,
                "actual_common_prefix_tokens": common,
                "expected_matched_tokens": matched,
                "expected_reuse_ratio": matched / actual,
            }

    short_id = "short_prefix"
    texts[short_id], counts[short_id] = fit_text(counter, render_corpus(250), 48)
    for prefix_id, actual in counts.items():
        expected = 48 if prefix_id == short_id else target
        if abs(actual - expected) / expected > .05:
            raise RuntimeError(f"{prefix_id} token count {actual} outside ±5%")

    if args.scenario == "hotset":
        trace = hotset_trace(base_ids, partial_sources, short_id)
    elif args.scenario == "churn":
        trace = churn_trace(base_ids, partial_by_source, short_id)
    else:
        trace = boundary_trace(base_ids, partial_by_source, short_id)

    prefix_lines = ["# prefix_id\tprefix_type\tsource_file"]
    hashed_files = []
    for prefix_id in sorted(texts):
        path = output / f"{prefix_id}.txt"
        path.write_text(texts[prefix_id])
        hashed_files.append(path.name)
        prefix_lines.append(f"{prefix_id}\trag_document\t{relative(path)}")
    (output / "prefix_manifest.tsv").write_text("\n".join(prefix_lines) + "\n")
    hashed_files.append("prefix_manifest.tsv")

    query_status = TEMPLATE_ROOT / "query_status.txt"
    query_json = TEMPLATE_ROOT / "query_json.txt"
    (output / "query_manifest.tsv").write_text(
        "# query_id\tsource_file\n"
        f"q_status\t{relative(query_status)}\nq_json\t{relative(query_json)}\n")
    hashed_files.append("query_manifest.tsv")
    trace_lines = ["# prefix_id\tquery_id"] + [f"{prefix}\t{query}" for prefix, query in trace]
    (output / "request_trace.tsv").write_text("\n".join(trace_lines) + "\n")
    hashed_files.append("request_trace.tsv")
    (output / "warmup_trace.tsv").write_text("\n".join(trace_lines[:13]) + "\n")
    hashed_files.append("warmup_trace.tsv")

    digest = workload_digest(output, hashed_files)
    metadata = {
        "scenario": args.scenario,
        "seed": SEED,
        "model_label": args.model_label,
        "model_path": str(args.model),
        "tokenizer": str(args.tokenizer),
        "prefix_target": target,
        "block_size": args.block_size,
        "request_count": len(trace),
        "expected_distribution": category_targets(args.scenario),
        "max_cache_entries": spec["entries"],
        "recommended_max_cache_tokens": target * spec["entries"] + args.block_size * 4,
        "tokenizer_calls": counter.calls,
        "prefixes": {name: {"actual_prefix_tokens": counts[name],
                             "error_ratio": (counts[name] - (48 if name == short_id else target)) /
                                            (48 if name == short_id else target),
                             **partial_meta.get(name, {})}
                     for name in sorted(texts)},
        "hashed_files": sorted(hashed_files),
        "workload_sha256": digest,
    }
    (output / "workload_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, sort_keys=True))
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--model-label")
    parser.add_argument("--prefix-target", type=int)
    parser.add_argument("--scenario", choices=SCENARIOS)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    if args.verify:
        return verify(args.output_dir.resolve())
    missing = [name for name in ("model", "model_label", "prefix_target", "scenario", "tokenizer")
               if getattr(args, name) is None]
    if missing:
        parser.error("missing generation arguments: " + ", ".join(missing))
    return generate(args)


if __name__ == "__main__":
    raise SystemExit(main())
