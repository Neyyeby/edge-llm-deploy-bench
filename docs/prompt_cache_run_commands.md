# Prompt Cache Run Commands

本文档记录 EdgeLLM RuntimeLab 中 Prompt Cache 阶段常用的编译、单次测试、批量 benchmark 和结果聚合命令。

---

## 1. Build

```bash
cd /home/seeed/workspaces/edge-llm-deploy-bench

rm -rf build_runtime
scripts/build_cpp_runtime.sh
```

---

## 2. Single Smoke Test

```bash
cd /home/seeed/workspaces/edge-llm-deploy-bench

mkdir -p outputs/prompt_cache/smoke

rm -f outputs/prompt_cache/smoke/prompt_cache_smoke.csv

./build_runtime/prompt_cache_bench \
  --model /home/seeed/models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --model-name qwen05b_q4_k_m \
  --model-size 0.5B \
  --quant q4_k_m \
  --case-name smoke_qwen05b_prefix128_n32 \
  --prefix-file prompts/cache/prefix_corpus_long.txt \
  --query-file prompts/cache/query_1.txt \
  --prefix-tokens 128 \
  --n-predict 32 \
  --ctx 2048 \
  --ngl 999 \
  --threads 4 \
  --csv-output outputs/prompt_cache/smoke/prompt_cache_smoke.csv

cat outputs/prompt_cache/smoke/prompt_cache_smoke.csv
```

重点检查：

```text
split_vs_cached_match = true
state_snapshot_correct = true
```

---

## 3. CPU-only Correctness Smoke Test

```bash
cd /home/seeed/workspaces/edge-llm-deploy-bench

mkdir -p outputs/prompt_cache/smoke

rm -f outputs/prompt_cache/smoke/prompt_cache_smoke_cpu.csv

./build_runtime/prompt_cache_bench \
  --model /home/seeed/models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --model-name qwen05b_q4_k_m \
  --model-size 0.5B \
  --quant q4_k_m \
  --case-name smoke_cpu_qwen05b_prefix128_n32 \
  --prefix-file prompts/cache/prefix_corpus_long.txt \
  --query-file prompts/cache/query_1.txt \
  --prefix-tokens 128 \
  --n-predict 32 \
  --ctx 2048 \
  --ngl 0 \
  --threads 4 \
  --csv-output outputs/prompt_cache/smoke/prompt_cache_smoke_cpu.csv

cat outputs/prompt_cache/smoke/prompt_cache_smoke_cpu.csv
```

CPU-only 主要用于 correctness 验证，不作为最终性能主线。

---

## 4. Small Benchmark Test

```bash
cd /home/seeed/workspaces/edge-llm-deploy-bench

MODEL_FILTER="qwen05b_q4_k_m" \
PREFIX_TOKENS_VALUES="128" \
N_PREDICT_VALUES="32" \
REPEATS=1 \
scripts/run_prompt_cache_benchmark.sh
```

---

## 5. Aggregate Small Benchmark

```bash
cd /home/seeed/workspaces/edge-llm-deploy-bench

python3 scripts/summarize_prompt_cache_benchmark.py \
  --input outputs/prompt_cache/summary/prompt_cache_latest.csv \
  --output outputs/prompt_cache/summary/prompt_cache_latest_agg.csv
```

---

## 6. Full State Snapshot Prompt Cache Benchmark

```bash
cd /home/seeed/workspaces/edge-llm-deploy-bench

MODEL_FILTER="qwen05b_q4_k_m,qwen15b_q4_k_m" \
PREFIX_TOKENS_VALUES="128 512 1024" \
N_PREDICT_VALUES="32 64" \
REPEATS=3 \
scripts/run_prompt_cache_benchmark.sh
```

该实验矩阵为：

```text
2 models × 3 prefix lengths × 2 n_predict values × 3 repeats = 36 runs
```

---

## 7. Aggregate Full Benchmark

```bash
cd /home/seeed/workspaces/edge-llm-deploy-bench

python3 scripts/summarize_prompt_cache_benchmark.py \
  --input outputs/prompt_cache/summary/prompt_cache_latest.csv \
  --output outputs/prompt_cache/summary/prompt_cache_latest_agg.csv
```

---

## 8. Preview Important Fields

```bash
cd /home/seeed/workspaces/edge-llm-deploy-bench

python3 - <<'PY'
import csv

path = "outputs/prompt_cache/summary/prompt_cache_latest_agg.csv"

with open(path, "r", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

for r in rows:
    print(
        r["model_name"],
        "prefix=", r["prefix_tokens_requested"],
        "n=", r["n_predict"],
        "stateOK=", r["state_snapshot_correct_rate"],
        "fullTTFT=", r["full_batch_ttft_ms_mean"],
        "cachedTTFT=", r["cached_ttft_ms_mean"],
        "speedup=", r["full_to_cached_ttft_speedup_mean"],
    )
PY
```

---

## 9. Check Generated Output Files

```bash
cd /home/seeed/workspaces/edge-llm-deploy-bench

ls -lh outputs/prompt_cache/summary/
ls -lh outputs/prompt_cache/logs/
```

常用文件：

```text
outputs/prompt_cache/summary/prompt_cache_latest.csv
outputs/prompt_cache/summary/prompt_cache_latest_agg.csv
```

---

## 10. Clean Prompt Cache Outputs

如需清理生成结果：

```bash
cd /home/seeed/workspaces/edge-llm-deploy-bench

rm -rf outputs/prompt_cache/
```

注意：该目录应被 `.gitignore` 忽略，不应提交到 Git。

---

## 11. Git Commit Commands

如果只是提交文档：

```bash
cd /home/seeed/workspaces/edge-llm-deploy-bench

git add docs/prompt_cache_state_snapshot_analysis.md \
        docs/prompt_cache_run_commands.md

git commit -m "docs: add state snapshot prompt cache analysis"
```

如果还需要提交 benchmark 脚本：

```bash
cd /home/seeed/workspaces/edge-llm-deploy-bench

git add scripts/run_prompt_cache_benchmark.sh \
        scripts/summarize_prompt_cache_benchmark.py \
        prompts/cache/prefix_corpus_long.txt \
        .gitignore

git commit -m "feat: add prompt cache benchmark pipeline"
```

---

## 12. What Should Be Remembered

不需要死记完整长命令。

需要记住的是：

```text
编译：scripts/build_cpp_runtime.sh
单次测试：build_runtime/prompt_cache_bench
批量测试：scripts/run_prompt_cache_benchmark.sh
聚合结果：scripts/summarize_prompt_cache_benchmark.py
```

关键参数：

| 参数 | 含义 |
|---|---|
| `--model` | GGUF 模型路径 |
| `--prefix-file` | prefix 文本 |
| `--query-file` | query 文本 |
| `--prefix-tokens` | 截取多少个 prefix tokens |
| `--n-predict` | 生成多少 tokens |
| `--ngl` | GPU offload 层数 |
| `--csv-output` | 输出 CSV 路径 |

工程上应优先使用脚本和本文档，而不是靠记忆长命令。
