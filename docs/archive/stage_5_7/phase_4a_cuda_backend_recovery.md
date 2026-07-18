# Stage 5.7 Phase 4A CUDA 后端审计

> 历史工程诊断记录，保留当时的环境和证据；不作为 v1.0 最终功能状态的入口。

## 结论

Phase 4A 将 CUDA 初始化失败定位为 Codex 默认沙箱的设备隔离，而不是 CUDA 构建、链接器、RPATH 或后端注册缺陷。在沙箱外运行既有仓库 CUDA 栈后，立即检测到 Jetson Orin 并卸载全部 25 个模型层。因此不应提交源码修复。

首次必须执行的 CUDA Legacy Exact 回归虽然保持 Full/Partial/Miss `3/2/1` 与 eviction 1，却未保持功能相等（`1249 [To]` 对 `785 [The]`，`all_match=false`）。按阶段停止条件，未启动 Legacy Partial 与 B=16/B=32 Compatibility CUDA 运行，未修改 Cache 逻辑，也未创建修复提交。

## 环境身份

- 主机/内核：`Linux seeed 5.15.148-tegra`，aarch64。
- 操作系统：Ubuntu 22.04.5 LTS。
- L4T：R36.4.3，内核变体 `oot`。
- 工作区：本地 ext4 根文件系统上的 `/home/seeed/workspaces/edge-llm-deploy-bench`。
- 默认 Codex 命令环境：bubblewrap/权限沙箱，进程与设备视图隔离；缺少 `/dev/nvmap`、`/dev/nvhost-gpu`，有效用户组也被缩减。
- 提权后的原生执行：同一用户拥有 `video`、`render` 组；`/dev/nvmap` 与 `/dev/nvhost-gpu` 是可写字符设备。

这解释了沙箱日志中的 `NvRmMemInitNvmap failed` / `ggml_cuda_init: failed to initialize CUDA`，同时原生 Jetson 执行能够成功。

## CUDA 与 JetPack 运行时

- CUDA Toolkit：12.6，nvcc 12.6.68 位于 `/usr/local/cuda-12.6/bin/nvcc`。
- CUDA Runtime、cuBLAS、NVRTC 与 `libcuda.so.1` 均存在于 aarch64 链接器缓存中。
- `tegrastats` 位于 `/usr/bin/tegrastats`。
- 未假定 `nvidia-smi` 可用。

## llama.cpp 构建与动态链接

仓库构建 `third_party/llama.cpp/build` 为 Release/aarch64，具备：

- `GGML_CUDA=ON`;
- `CMAKE_CUDA_COMPILER=/usr/local/cuda-12.6/bin/nvcc`;
- `CMAKE_CUDA_ARCHITECTURES=87`;
- shared libraries enabled;
- `libggml-cuda.so.0.13.1` present.

`llama-bench`、`llama-cli` 与 `prefix_cache_manager_bench` 都解析到同一组仓库本地库：`libllama.so.0`、`libggml.so.0`、`libggml-cpu.so.0` 和 `libggml-cuda.so.0`。Benchmark 的 RUNPATH 指向 `third_party/llama.cpp/build/bin`。`libggml-cuda` 为 aarch64，所有 CUDA/Jetson 依赖均可解析、RUNPATH 正确，且未加载系统的仅 CPU llama 库。

顶层 `cpp` 项目导入这组预构建 llama.cpp 库，并不自行构建 ggml。因此 wrapper configure 中的 `-DGGML_CUDA=ON` 会被记录为未使用、未初始化的缓存变量；CUDA 是否启用由被导入的 llama.cpp 构建控制。受控的 `build_runtime_cuda_verify` 二进制与 `build_runtime` 具有相同 BuildID 和链接库集合。

## 原生 llama-bench 证据

在默认沙箱之外，既有 `llama-bench` 报告：

- 一个 CUDA 设备：Orin，计算能力 8.7，统一 VRAM 7619 MiB；
- 后端 CUDA，参数 `ngl=99`；
- pp64 和 tg16 已完成；
- tegrastats 观测到 GR3D 最高 15%。

因此原始失败被归类为：原生 GPU 正常，但 Codex 默认设备命名空间无法初始化它。

## 原生前缀 Benchmark Smoke

沙箱外以 `--ngl 99` 运行的受控验证 Benchmark 报告：

- `ggml_cuda_init: found 1 CUDA devices`；
- 已选中 CUDA0 Orin；
- 已卸载 25/25 层；
- CUDA0 模型缓冲区 373.73 MiB；
- CUDA0 KV 缓冲区 48 MiB；
- CUDA0 计算缓冲区 298.50 MiB；
- tegrastats GR3D 最高 75%。

因此原生执行满足 `cuda_initialized=true`、`backend_actual=CUDA`、`gpu_layers_offloaded=25` 和 `cpu_fallback=false`。

## 回归停止点

同一 CUDA Smoke 保持了预期的 Legacy 缓存决策，却未保持完全一致的生成输出：

- Full/Partial/Miss：`3/2/1`；
- eviction：1；
- 请求 3 和请求 6 的首个生成 Token：基线 `1249 [To]`，Cached `785 [The]`；
- 最终 `all_match=false`。

这不同于 Phase 3 CPU Legacy Exact 的结果（`all_match=true`）。它是真实的 CUDA 功能差异，不能通过后端报告掩盖，也不能在 Phase 4A 内通过修改 Cache 逻辑修复。因此本阶段不宣称 Component、Legacy Partial 和 Block Compatibility 的 CUDA 回归结果；仅保留 Phase 3 已建立的 205 项 CPU 组件结果。

## 最小修复决策

未进行任何已跟踪修复。源码/CMake/RPATH/后端加载已在原生 Jetson 环境正常工作。操作要求是在暴露 Jetson GPU 设备节点并保留 `video`/`render` 组的进程环境中执行 GPU 验证；代码修改无法安全修复刻意隔离的 `/dev` 命名空间。

## 后端加载链

```mermaid
flowchart LR
  App[prefix_cache_manager_bench] --> L[repository libllama]
  L --> G[repository libggml]
  G --> C[libggml-cuda]
  C --> R[CUDA 12.6 and Jetson driver]
  R --> D[/dev/nvmap and nvhost-gpu]
  D --> O[Orin CUDA0]
```

## 根因决策树

```mermaid
flowchart TD
  F[CUDA init failed] --> N{CUDA libs and nvcc present?}
  N -- no --> T[Toolkit/runtime defect]
  N -- yes --> B{llama build has GGML_CUDA and libggml-cuda?}
  B -- no --> C[CMake/build defect]
  B -- yes --> D{GPU device nodes visible and writable?}
  D -- no --> S[Sandbox/device isolation]
  D -- yes --> L{Native llama-bench works?}
  L -- no --> R[Driver/runtime defect]
  L -- yes --> S
```

## CMake 到 GPU 的数据流

```mermaid
flowchart LR
  CM[llama.cpp CMake GGML_CUDA=ON sm_87] --> SO[libggml-cuda.so]
  SO --> RP[RUNPATH and resolved CUDA libraries]
  RP --> BI[Backend initialization]
  BI --> PL[25/25 layer placement]
  PL --> KV[CUDA model, KV and compute buffers]
  KV --> GR[tegrastats GR3D activity]
```

## Phase 4B 就绪性

尚未就绪。原生 CUDA 可用性和全层卸载已获证明，但必须通过的 Legacy Exact 功能门禁失败。下一步必须是单独授权的 CUDA-only Legacy direct 与 cached 差异调查；在该正确性门禁解决或明确重新评估其验收契约前，不得开始正式 B=16/B=32 GPU 性能 Sweep。
