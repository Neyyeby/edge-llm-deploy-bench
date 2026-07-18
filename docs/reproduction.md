# 复现指南

## 前置条件

- 可正常使用 CUDA-enabled llama.cpp 的 Jetson Orin
- 文档所列 Qwen2.5 Q4_K_M GGUF 模型
- `tegrastats`、CMake、C++ Toolchain 和 Python 3；tmux 仅为可选的长任务管理工具
- 可写的隔离构建与输出空间

模型和生成证据必须留在 Git 提交之外。

v1.0 固定 llama.cpp Revision 记录于 [`LLAMA_CPP_REVISION`](../LLAMA_CPP_REVISION)。首次在
本机准备依赖时运行（不会下载模型或修改系统）：

```bash
bash scripts/bootstrap_llama_cpp.sh
```

确认当前 llama.cpp Revision：

```bash
git -C third_party/llama.cpp rev-parse HEAD
cat LLAMA_CPP_REVISION
```

## 构建

```bash
cmake -S cpp -B build_runtime_cuda_verify -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_CPP_ROOT="$PWD/third_party/llama.cpp"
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

长任务可选使用 tmux 管理，并记录 Session Name、Start Time、Pane/Runner PID、Branch、
Commit 和 Output Directory；tmux 不是构建依赖。每个 Repeat 后停止并 `wait` 专用
tegrastats PID。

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

bash scripts/run_stage_5_8_multimodel_long_prefix.sh \
  --models-config outputs/stage_5_8_multimodel_long_prefix/models.local.json \
  --prefix-lengths 512,1024,2048 --repeats 3 --block-size 64 \
  --output-dir outputs/stage_5_8_multimodel_long_prefix \
  --cooldown-seconds 20 --temperature-stop 75 --temperature-resume 65 --resume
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
复用 Stage 5B 生成的 Compatibility Trace；因此应先完成上节多模型流程，以生成对应
`generated_workloads/<model>/<prefix>/request_trace.tsv`，否则 Runner 会在启动前拒绝缺少
兼容性证据的场景。以下仅展示单场景命令形态；可选使用 tmux，但不依赖 `/tmp` 中的
可执行文件：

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

## Release Smoke 与结果判定

`outputs/release_v1_smoke/` 是本地未追踪目录。先将模型路径导出为环境变量，再运行
0.5B Compatibility、1.5B/2048 Cached、3B/1024 Cached 和 0.5B 三路径 Mini；命令必须
使用上述 Benchmark 二进制、B=64、独立 CSV/Log 和 `--ngl 99`。可复用
`scripts/run_stage_5_7_compatibility_eval.sh`、`scripts/run_stage_5_7_block_cuda_validation.sh`
与 `scripts/run_stage_5_7_block_gpu_performance_sweep.sh` 的参数形态，但 Release 不重跑
完整矩阵。

Full CUDA 必须同时满足：CUDA initialized、实际 offloaded layers 等于模型总层数、CUDA
model/KV/compute buffer 存在、`cpu_fallback=false`、GR3D 非零和结构通过。若 Codex 默认
沙箱隔离 `/dev/nvmap` 或 `/dev/nvhost-gpu`，应在设备拥有者批准的原生 Jetson 环境运行；
不要把 Sandbox CPU fallback 当成 CUDA 结果。

常见错误：`prefix exceeds n_batch` 表示 Batch 小于校准后的实际 Prefix；应提升 Batch，
不是修改 Cache。`ctx` 不足是容量边界；短于一个 Block 的前缀应是未缓存 Miss/准入拒绝。
