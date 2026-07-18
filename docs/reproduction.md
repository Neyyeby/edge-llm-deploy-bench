# 复现指南

## 前置条件

- 可正常使用 CUDA-enabled llama.cpp 的 Jetson Orin
- 文档所列 Qwen2.5 Q4_K_M GGUF 模型
- `tegrastats`、CMake、C++ Toolchain、Python 3 和 tmux
- 可写的隔离构建与输出空间

模型和生成证据必须留在 Git 提交之外。

## 构建

```bash
cmake -S cpp -B build_runtime_cuda_verify -DCMAKE_BUILD_TYPE=Release
cmake --build build_runtime_cuda_verify \
  --target block_prefix_components_test prefix_cache_manager_bench -j2
./build_runtime_cuda_verify/block_prefix_components_test
```

冻结 Stage 5.7 基线的组件测试数量为 226。Stage 5C 加入无模型长循环审计后数量为
2242，另有 4 项 Python Stress Harness 测试。Compatibility 或正式 Stress 进程运行时
不得重建 Benchmark。

## B=64 完整 Compatibility 命令形态

每个 Repeat 使用新进程以及独立 CSV、Runtime Log 和 tegrastats Log：

```bash
./build_runtime_cuda_verify/prefix_cache_manager_bench \
  --model /path/to/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --ctx 4096 --batch 1024 --ubatch 512 --ngl 99 --threads 4 \
  --max-cache-entries 2 --max-cache-tokens 2048 \
  --worker-safety-tokens 128 --n-predict 4 \
  --workload-mode semantic --prefix-cache-mode block \
  --block-size 64 --block-validation compatibility \
  --semantic-prefix-manifest \
    prompts/semantic_cache/compatibility_eval/prefix_manifest_compatibility.tsv \
  --semantic-query-manifest \
    prompts/semantic_cache/compatibility_eval/query_manifest_compatibility.tsv \
  --semantic-request-trace \
    prompts/semantic_cache/compatibility_eval/request_trace_compatibility.tsv \
  --csv-out outputs/stage_5_8_b64_full_compatibility/repeat_N.csv \
  --case-name b64_full_compat --repeat-id N
```

使用 tmux 管理任务，不以普通后台 Shell 作为主任务。记录 Session Name、Start Time、
Pane/Runner PID、Branch、Commit 和 Output Directory。每个 Repeat 后停止并 `wait`
专用 tegrastats PID。

## 每 Repeat 审计

验证 28 个有序请求行、CUDA/Orin/Layer 证据、无 CPU Fallback、结构与 Compatibility
通过、数值有限、Block Alignment、Cache Token Budget、合法 Sequence ID、Worker
Cleanup 和 GR3D 非零。

三个 Repeat 之间比较请求顺序、Full/Partial/Miss 分类、Sequence ID、Eviction
Identity/Order、Generated Token、Logit 指标、Mismatch ID 和结构结果。只有审计后的
聚合结果进入[结果](results.md)；Raw 输出和日志保持未跟踪。

## 性能复现

`scripts/run_stage_5_7_block_gpu_performance_sweep.sh` 仅用于文档所述隔离性能流程。
项目收口不得为了改善观测数值而重跑 Performance Sweep。

## 多模型配置与运行

将 `configs/stage_5_8_models.example.json` 复制到被忽略的输出目录，只填写本地已有
GGUF 路径。记录缺失规模，不下载或替换模型。

```bash
python3 scripts/generate_stage_5_8_long_prefix_workload.py \
  --model /path/to/model.gguf --model-id qwen2.5-size-quant \
  --target-prefix-tokens 1024 --block-size 64 \
  --tokenizer /path/to/llama-tokenize \
  --output-dir outputs/stage_5_8_multimodel_long_prefix/generated_workloads/model/1024

tmux new-session -d -s edgellm-multimodel \
  "bash scripts/run_stage_5_8_multimodel_long_prefix.sh \
    --models-config outputs/stage_5_8_multimodel_long_prefix/models.local.json \
    --prefix-lengths 512,1024,2048 --repeats 3 --block-size 64 \
    --output-dir outputs/stage_5_8_multimodel_long_prefix \
    --cooldown-seconds 20 --temperature-stop 75 --temperature-resume 65 --resume \
    > outputs/stage_5_8_multimodel_long_prefix/runner.log 2>&1"
```

本地配置、校准 Workload、Manifest、CSV、tegrastats 和 Runner Metadata 均为证据输出，
不得提交。

模型配置提供基础 Batch Shape。单次 Semantic Prefix Ingestion 要求 Runner 记录并使用
`batch=max(configured_batch, maximum_actual_prefix_tokens)`，Micro-batch 保持配置值。
例如校准后为 2049 Token 的前缀不会被强制塞入 Batch 2048，避免把 `prefix exceeds
n_batch` 配置拒绝错误报告为 OOM 或 Cache 失败。

Runner 还确保 Context 能容纳实际最大 Worker Prefix、请求的 Cache Budget 和
Worker/Query Safety Guard，并将最小值向上取整到 1024 Token。校准后的 2048 Workload
使用 ctx 7168；ctx 4096 只留下 1889 个有效 Cache Token，会正确拒绝全部 2048 Token
Admission。

## Stress 复现

将 `configs/stage_5_9_stress.example.json` 复制到 `outputs/` 并填写本地路径。主 Runner
必须由 `edgellm-cache-stress` tmux Session 管理；以下仅展示单场景命令形态：

```bash
STAGE5C_TOKENIZER=/path/to/llama-tokenize \
bash scripts/run_stage_5_9_cache_stress.sh \
  --model /path/to/qwen2.5-1.5b-instruct-q4_k_m.gguf \
  --model-label qwen2.5-1.5b-q4_k_m \
  --prefix-target 2048 --scenario hotset --repeats 2 --block-size 64 \
  --output-dir outputs/stage_5_9_cache_stress \
  --temperature-stop 75 --temperature-resume 65 \
  --cooldown-seconds 20 --resume
```

依次执行 `hotset`、`churn` 和 3B `boundary` 后，且确认没有正式 Case 在运行，再执行：

```bash
python3 scripts/summarize_stage_5_9_cache_stress.py \
  --input-dir outputs/stage_5_9_cache_stress \
  --output-dir outputs/stage_5_9_cache_stress/summary
```

每个正式进程使用独立 tegrastats 与 RSS Sampler，均按 PID 清理。不得在正式 Case
期间运行汇总器、扫描 Raw CSV、修改系统 Swap/nvpmodel/风扇或启用 jetson_clocks。
