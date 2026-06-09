# llama.cpp 编译与基础运行记录

## 1. 本阶段目标

本阶段目标是在 Jetson Orin Nano 上完成 llama.cpp CUDA backend 编译，并确认以下核心工具可用：

- `llama-cli`
- `llama-server`
- `llama-bench`

当前阶段不进行模型性能对比，也不进行正式 benchmark，只验证 llama.cpp runtime 在 Jetson 上的编译链路是否可用，为后续 GGUF 模型运行、量化对比和 profiling 打基础。

---

## 2. 当前项目环境

本项目根目录：

```text
/home/seeed/workspaces/edge-llm-deploy-bench
```

llama.cpp 源码目录：

```text
/home/seeed/workspaces/edge-llm-deploy-bench/third_party/llama.cpp
```

编译产物目录：

```text
/home/seeed/workspaces/edge-llm-deploy-bench/third_party/llama.cpp/build/bin
```

说明：

- `llama.cpp` 源码仅作为第三方依赖保存在本地；
- `third_party/llama.cpp/` 已加入 `.gitignore`；
- 本项目不会将 llama.cpp 源码、模型文件、构建产物提交到 GitHub；
- 项目仓库只保留构建脚本、配置文件、运行脚本、benchmark 代码和文档。

---

## 3. 环境检查

环境检查脚本：

```bash
scripts/env_check.sh
```

环境检查日志保存位置：

```text
outputs/logs/env_check_*.log
```

环境检查重点包括：

| 检查项 | 目的 |
|---|---|
| Jetson / L4T / JetPack 版本 | 确认端侧系统环境 |
| CUDA / nvcc 版本 | 确认 CUDA 编译链路 |
| GCC / G++ 版本 | 确认 C++ 编译器 |
| CMake 版本 | 确认构建工具 |
| Python 版本 | 为后续 benchmark 脚本做准备 |
| 系统内存 | 判断模型运行和编译压力 |
| 磁盘空间 | 判断是否能保存模型和日志 |
| `tegrastats` | 后续用于功耗、温度、内存监控 |
| `nvpmodel` / `jetson_clocks` | 后续用于功耗模式和频率状态确认 |

---

## 4. llama.cpp 源码版本

当前 llama.cpp commit：

```text
a121232fdc80ad93587adfcec2c56452c9052b850
```

当前 llama.cpp 最新 commit 简要信息：

```text
a121232 agents: refactor, include more guidelines (#24111)
```

获取方式：

```bash
cd third_party/llama.cpp
git rev-parse HEAD
git log -1 --oneline
cd -
```

说明：

- `git rev-parse HEAD` 用于记录完整 commit hash；
- `git log -1 --oneline` 用于记录当前源码最新一次提交摘要；
- 记录 commit 的目的是保证后续项目结果可复现；
- llama.cpp 更新较快，不同 commit 可能导致编译选项、二进制名称、benchmark 输出格式发生变化。

---

## 5. CUDA 编译方式

编译脚本：

```bash
scripts/build_llama_cpp_cuda.sh
```

实际运行命令：

```bash
JOBS=4 ./scripts/build_llama_cpp_cuda.sh 2>&1 | tee outputs/logs/build_llama_cpp_cuda_$(date +%Y%m%d_%H%M%S).log
```

如果 Jetson 编译时内存压力较大，也可以使用：

```bash
JOBS=2 ./scripts/build_llama_cpp_cuda.sh 2>&1 | tee outputs/logs/build_llama_cpp_cuda_$(date +%Y%m%d_%H%M%S).log
```

核心 CMake 选项：

```bash
-DCMAKE_BUILD_TYPE=Release
-DGGML_CUDA=ON
-DCMAKE_CUDA_ARCHITECTURES=87
```

参数说明：

| 参数 | 含义 |
|---|---|
| `-DCMAKE_BUILD_TYPE=Release` | 使用 Release 模式编译，获得更好的运行性能 |
| `-DGGML_CUDA=ON` | 开启 llama.cpp 的 CUDA backend |
| `-DCMAKE_CUDA_ARCHITECTURES=87` | 针对 Jetson Orin 系列 GPU 架构编译 |
| `JOBS=2` / `JOBS=4` | 控制并行编译线程数，避免 Jetson 编译时内存压力过大 |

---

## 6. 编译结果

当前编译结果：

| 项目 | 结果 |
|---|---|
| 是否编译成功 | 成功 |
| 源码路径 | `third_party/llama.cpp` |
| 编译方式 | CMake + CUDA backend |
| CUDA backend | 已开启 |
| CUDA 架构 | `87` |
| 编译脚本 | `scripts/build_llama_cpp_cuda.sh` |
| 编译日志 | `outputs/logs/build_llama_cpp_cuda_*.log` |
| 是否生成 `llama-cli` | 是 |
| 是否生成 `llama-server` | 是 |
| 是否生成 `llama-bench` | 是 |

编译产物检查命令：

```bash
ls -lh third_party/llama.cpp/build/bin | grep llama
```

核心工具帮助信息检查命令：

```bash
third_party/llama.cpp/build/bin/llama-cli --help | head -30
third_party/llama.cpp/build/bin/llama-bench --help | head -30
third_party/llama.cpp/build/bin/llama-server --help | head -30
```

如果以上三个命令均能正常输出帮助信息，说明 llama.cpp 编译链路和基础运行入口已经可用。

---

## 7. 三个核心工具的作用

### 7.1 llama-cli

`llama-cli` 是命令行推理入口，用于加载 GGUF 模型并进行单次文本生成。

后续用途：

- 完成第一个 Qwen GGUF 模型首跑；
- 测试中文 prompt；
- 测试不同 `n-gpu-layers`；
- 保存推理日志；
- 快速验证模型是否能正常运行。

---

### 7.2 llama-server

`llama-server` 是本地服务化入口，可以启动一个本地 HTTP 服务，提供类似 OpenAI-compatible 的接口能力。

后续用途：

- 测试本地端侧 LLM 服务；
- 为后续 C++ / Python client 调用做准备；
- 模拟端侧应用中的本地模型服务；
- 和 YOLO 项目的结构化事件输出进行联动。

---

### 7.3 llama-bench

`llama-bench` 是 llama.cpp 提供的性能测试工具。

后续用途：

- 测试 prompt processing 性能；
- 测试 token generation 性能；
- 对比不同模型；
- 对比不同量化格式；
- 对比 CPU-only 与 GPU offload；
- 为后续 benchmark parser 提供原始输出。

---

## 8. 当前阶段结论

当前阶段已经完成：

1. Jetson 项目目录初始化；
2. llama.cpp 源码拉取；
3. llama.cpp CUDA backend 编译；
4. `llama-cli`、`llama-server`、`llama-bench` 生成；
5. 编译脚本工程化；
6. 第三方源码路径和项目路径整理；
7. 编译结果记录。

这说明当前 Jetson 环境已经具备运行 GGUF LLM 的基本条件。

---

## 9. 下一步计划

下一阶段进入：

> **阶段 3：下载第一个 GGUF 小模型并完成 llama-cli 首次推理。**

具体任务：

1. 创建模型存放目录；
2. 建立 `configs/models.yaml`；
3. 创建中文测试 prompt；
4. 下载第一个小型 GGUF 模型；
5. 使用 `llama-cli` 完成首次推理；
6. 分别测试 CPU-only 与 CUDA GPU offload；
7. 保存首跑日志；
8. 更新本文档和模型运行记录。

推荐第一个模型：

```text
Qwen2.5-0.5B-Instruct GGUF Q4_K_M
```

推荐原因：

- 模型小；
- 中文能力可用；
- Jetson 运行压力较低；
- 适合作为 first run baseline；
- 后续可继续对比 Q8、Q5、Q6 和 1.5B 模型。
