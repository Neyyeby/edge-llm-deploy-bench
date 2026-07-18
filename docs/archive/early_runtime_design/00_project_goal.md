# EdgeLLM-DeployBench 项目目标说明

## 1. 项目名称

### EdgeLLM-DeployBench：Jetson 端侧大模型量化部署与性能评测系统

本项目面向端侧大模型部署场景，基于 **NVIDIA Jetson Orin Nano** 构建一个可复现、可测试、可分析、可扩展的 LLM 部署与 benchmark 工程，用于系统评估小型大语言模型在边缘 SoC 上的运行能力、量化效果、资源占用和性能瓶颈。

项目核心不是“做一个能聊天的 Demo”，而是围绕 **端侧 AI Infra / 大模型部署工程** 的真实问题展开：

* 模型能否在端侧稳定运行？
* 不同量化格式如何影响内存、速度和稳定性？
* CPU-only 与 GPU offload 的性能差异在哪里？
* Prefill 与 Decode 阶段的瓶颈是否不同？
* Jetson 上的 LLM 推理瓶颈来自计算、内存带宽、显存、CPU 调度，还是 KV Cache？
* 如何建立一套可复用的端侧 LLM benchmark 与 profiling 方法论？

---

## 2. 项目背景

在前一个 YOLO TensorRT Jetson 项目中，已经完成了视觉模型在 Jetson Orin Nano 上的端侧部署闭环，内容包括：

* YOLOv8 模型部署；
* TensorRT engine 加载与推理；
* C++ 推理工程封装；
* CUDA 图像预处理；
* 视频输入与摄像头输入；
* 后处理与可视化；
* ROI / tracking / alert 等业务模块；
* benchmark 统计；
* Jetson 真实环境运行验证；
* GitHub 项目收口与文档化。

该项目解决的是：

> **CNN 视觉模型如何在端侧设备上实时运行。**

本项目进一步升级到 LLM 端侧部署，解决的是：

> **大语言模型如何在资源受限的边缘 SoC 上稳定运行、量化压缩、性能评测和瓶颈分析。**

与 YOLO 项目相比，LLM 推理具有明显不同的系统特征：

| 对比项   | YOLO / CNN 推理                      | LLM 推理                                                |
| -------- | ------------------------------------ | ------------------------------------------------------- |
| 典型输入 | 图像 / 视频帧                        | 文本 token 序列                                         |
| 典型输出 | 检测框 / 分类结果                    | 自回归生成 token                                        |
| 主要瓶颈 | 卷积计算、图像预处理、后处理         | 权重读取、KV Cache、内存带宽、token 调度                |
| 推理形态 | 单次前向，输入输出相对固定           | Prefill + Decode，多步自回归                            |
| 性能指标 | FPS、latency、GPU 利用率             | TTFT、TPOT、tok/s、KV Cache、显存占用                   |
| 优化重点 | TensorRT、CUDA 预处理、NMS、pipeline | 量化、KV Cache、GPU offload、batching、memory bandwidth |

因此，本项目的重点不是重新做一个应用层 Demo，而是建立一套完整的 **端侧 LLM 部署评测工程体系**。

---

## 3. 项目定位

本项目定位为：

> **面向端侧大模型部署岗位的 LLM 量化部署、性能评测与系统分析项目。**

它不是：

1. 不是大模型训练项目；
2. 不是简单调用云端 API 的聊天机器人；
3. 不是只运行 llama.cpp 后截图的演示项目；
4. 不是从零完整实现 Transformer 推理引擎；
5. 不是云端高并发 LLM serving 系统；
6. 不是一次性追求部署最大参数模型；
7. 不是为了堆砌工具链而同时尝试所有框架。

它是：

1. 面向 Jetson Orin Nano 的端侧 LLM 部署工程；
2. 面向 GGUF / INT4 / INT8 等量化模型的评测系统；
3. 面向 TTFT、TPOT、tok/s、内存、功耗、温度的 benchmark 系统；
4. 面向 CPU / GPU / 内存带宽 / KV Cache 瓶颈分析的 profiling 项目；
5. 面向 AI Infra / 端侧大模型部署实习岗位的简历级工程项目；
6. 后续学习 TensorRT-LLM、TensorRT Edge-LLM、AWQ、TinyChat、vLLM 的基础项目。

---

## 4. 项目核心目标

### 4.1 跑通 Jetson 端侧 LLM 推理

第一目标是在 Jetson Orin Nano 上稳定运行小型 LLM。

候选模型包括：

* Qwen2.5-0.5B-Instruct；
* Qwen2.5-1.5B-Instruct；
* Qwen3-0.6B；
* Qwen3-1.7B；
* TinyLlama-1.1B；
* SmolLM / SmolLM2。

第一阶段优先使用 **GGUF 格式模型**，并基于 **llama.cpp** 完成端侧运行。

初期不直接追求 7B / 14B 等大模型，而是优先保证：

1. 模型可以稳定加载；
2. 推理流程可以复现；
3. 日志可以保存；
4. benchmark 可以执行；
5. profiling 可以记录；
6. 数据可以汇总成报告。

---

### 4.2 建立量化对比实验

对同一模型的不同量化格式进行横向对比，包括但不限于：

* F16；
* Q8_0；
* Q6_K；
* Q5_K_M；
* Q4_K_M；
* Q4_0。

重点分析：

1. 模型文件大小变化；
2. 峰值内存占用变化；
3. Prefill tok/s 变化；
4. Decode tok/s 变化；
5. TTFT 变化；
6. TPOT 变化；
7. 功耗变化；
8. 温度变化；
9. 是否出现 OOM；
10. 是否存在明显质量下降或输出异常；
11. 哪种量化格式最适合 Jetson Orin Nano。

---

### 4.3 建立 CPU-only 与 GPU offload 对比实验

llama.cpp 支持 CPU-only 和 GPU offload。Jetson Orin Nano 具有 ARM CPU 与 NVIDIA GPU，因此需要系统评估：

* CPU-only 运行；
* 部分 GPU layer offload；
* 全量 GPU layer offload；
* 不同 `n-gpu-layers` 配置下的性能变化。

重点回答：

1. GPU offload 是否一定更快？
2. Prefill 阶段和 Decode 阶段对 GPU offload 的收益是否一致？
3. 在 Jetson 统一内存架构下，CPU/GPU 数据访问有何特点？
4. 显存和系统内存压力如何影响推理稳定性？
5. GPU offload 层数过高是否会导致 OOM 或性能退化？

---

### 4.4 建立 benchmark 流程

项目需要形成自动化 benchmark 流程，至少记录以下指标：

| 指标              | 含义                                           |
| ----------------- | ---------------------------------------------- |
| model_name        | 模型名称                                       |
| model_size        | 模型文件大小                                   |
| quant_type        | 量化格式                                       |
| backend           | 推理后端，例如 CPU / CUDA                      |
| n_gpu_layers      | GPU offload 层数                               |
| context_size      | 上下文长度                                     |
| prompt_tokens     | 输入 token 数                                  |
| generated_tokens  | 输出 token 数                                  |
| prefill_tok_per_s | Prefill 阶段吞吐                               |
| decode_tok_per_s  | Decode 阶段吞吐                                |
| TTFT              | Time To First Token，首 token 延迟             |
| TPOT              | Time Per Output Token，平均每个输出 token 延迟 |
| total_latency     | 总生成耗时                                     |
| peak_memory       | 峰值内存占用                                   |
| cpu_usage         | CPU 使用情况                                   |
| gpu_usage         | GPU 使用情况                                   |
| power             | 功耗                                           |
| temperature       | 温度                                           |
| oom_status        | 是否 OOM                                       |
| stability         | 是否稳定运行                                   |
| notes             | 额外说明                                       |

最终 benchmark 结果需要以结构化形式保存，例如：

* JSON；
* CSV；
* Markdown table；
* 项目报告。

---

### 4.5 建立 profiling 分析流程

使用 Jetson 平台工具对运行过程进行 profiling，包括：

* `tegrastats`；
* `jtop`；
* 系统内存监控；
* CPU 占用监控；
* GPU 占用监控；
* 温度监控；
* 功耗监控；
* 日志解析脚本。

重点回答：

1. Jetson 上 LLM 推理的主要瓶颈是什么？
2. Prefill 阶段和 Decode 阶段的资源占用有什么区别？
3. GPU offload 对不同阶段的加速是否一致？
4. 低比特量化为什么不一定总是最快？
5. context length 增大后 KV Cache 对内存的影响有多大？
6. 哪种模型和量化格式最适合 Jetson Orin Nano？
7. 什么配置最容易 OOM？
8. 哪些优化能提升端侧部署稳定性？

---

## 5. 技术路线

### 5.1 主线技术路线

本项目第一阶段采用：

```text
llama.cpp + GGUF + Jetson Orin Nano + CUDA backend + benchmark/profiling
```

选择 llama.cpp 作为主线原因：

1. C/C++ 实现，适合理解底层推理流程；
2. 支持 GGUF 模型格式；
3. 支持多种量化格式；
4. 支持 CPU-only 和 CUDA GPU offload；
5. 支持 llama-cli、llama-server、llama-bench；
6. 适合 Jetson 这类显存和内存受限的平台；
7. 工程生态成熟，适合作为端侧 LLM 部署 baseline；
8. 后续可与 TensorRT Edge-LLM、AWQ、TinyChat 等路线对比。

---

### 5.2 进阶调研路线

在 llama.cpp 主线完成后，进一步调研：

1. TensorRT Edge-LLM；
2. TensorRT-LLM；
3. AWQ；
4. TinyChat / TinyChatEngine；
5. MLC-LLM；
6. vLLM 的核心思想，包括 KV Cache、PagedAttention、Continuous Batching。

其中，vLLM 暂时不作为第二项目实现主线，只作为后续云端推理系统学习方向。

---

## 6. 项目阶段规划

### 阶段 0：项目初始化

目标：

1. 创建项目目录；
2. 初始化 Git；
3. 创建 GitHub Private 仓库；
4. 编写 `.gitignore`；
5. 编写项目目标文档；
6. 编写 README 初版。

产出：

* `README.md`
* `.gitignore`
* `docs/00_project_goal.md`
* 基础目录结构
* GitHub Private 仓库

---

### 阶段 1：LLM 推理基础学习

学习内容：

1. Tokenizer；
2. Embedding；
3. Decoder-only Transformer；
4. RMSNorm；
5. RoPE；
6. Self-Attention；
7. MLP / FFN / SwiGLU；
8. KV Cache；
9. Prefill；
10. Decode；
11. Sampling；
12. TTFT / TPOT / tok/s；
13. LLM 推理为什么偏 memory-bound；
14. LLM 量化为什么重要。

产出：

* `docs/01_llm_inference_basics.md`

---

### 阶段 2：llama.cpp 编译与基础运行

目标：

1. 在 Jetson 上编译 llama.cpp；
2. 跑通 CPU-only 推理；
3. 跑通 CUDA GPU offload 推理；
4. 跑通 llama-cli；
5. 跑通 llama-server；
6. 跑通 llama-bench。

产出：

* `scripts/env_check.sh`
* `scripts/build_llama_cpp_cuda.sh`
* `scripts/run_chat_cli.sh`
* `scripts/run_server.sh`
* `scripts/run_llama_bench.sh`
* `docs/02_llama_cpp_build_and_run.md`
* `outputs/logs/jetson_first_run.log`

---

### 阶段 3：模型选择与 GGUF 运行

目标：

1. 选择第一批小型 LLM；
2. 下载 GGUF 模型；
3. 建立模型配置文件；
4. 完成第一个 Qwen 小模型在 Jetson 上运行；
5. 记录不同模型的基本运行情况。

产出：

* `configs/models.yaml`
* `docs/03_model_selection.md`
* `outputs/logs/jetson_first_qwen_run.log`

---

### 阶段 4：benchmark 系统开发

目标：

1. 封装 benchmark 运行脚本；
2. 自动执行多模型、多量化、多 prompt 长度测试；
3. 解析 llama-bench 输出；
4. 解析 tegrastats 输出；
5. 结构化保存 JSON / CSV 结果；
6. 自动生成 Markdown 报告。

产出：

* `configs/benchmark.yaml`
* `src/edgellm_bench/benchmark_runner.py`
* `src/edgellm_bench/log_parser.py`
* `src/edgellm_bench/power_monitor.py`
* `src/edgellm_bench/report_generator.py`
* `outputs/benchmark/*.json`
* `outputs/reports/*.md`

---

### 阶段 5：量化对比实验

目标：

1. 对比 Q8 / Q6 / Q5 / Q4 等量化格式；
2. 记录模型大小、速度、内存、功耗、温度；
3. 分析端侧部署推荐配置；
4. 给出 Jetson Orin Nano 上的模型选择建议。

产出：

* `docs/04_quantization_report.md`
* `outputs/benchmark/quant_compare.json`
* `outputs/reports/quant_compare.md`

---

### 阶段 6：profiling 与瓶颈分析

目标：

1. 使用 tegrastats / jtop 记录运行状态；
2. 分析 CPU / GPU / 内存 / 功耗 / 温度；
3. 判断主要性能瓶颈；
4. 给出优化建议；
5. 整理工程踩坑记录。

产出：

* `scripts/monitor_jetson.sh`
* `docs/06_profiling_report.md`
* `outputs/profiling/*.log`

---

### 阶段 7：进阶部署框架调研

目标：

1. 调研 TensorRT Edge-LLM；
2. 调研 TensorRT-LLM；
3. 调研 AWQ / TinyChat；
4. 对比 llama.cpp 与 TensorRT 路线；
5. 总结端侧 LLM runtime 选择策略。

产出：

* `docs/07_tensorrt_edge_llm_study.md`
* `docs/08_awq_tinychat_study.md`

---

### 阶段 8：项目收口与面试材料整理

目标：

1. 完善 README；
2. 整理 benchmark 表格；
3. 整理 profiling 报告；
4. 整理项目架构图；
5. 整理简历描述；
6. 整理面试问答；
7. 将项目从 Private 整理为可 Public 的展示状态。

产出：

* `docs/09_interview_qa.md`
* `docs/project_summary.md`
* `README.md`
* `RESUME_PROJECT.md`

---

## 7. 项目目录规划

```text
edge-llm-deploy-bench/
├── README.md
├── requirements.txt
├── docs/
│   ├── 00_project_goal.md
│   ├── 01_llm_inference_basics.md
│   ├── 02_llama_cpp_build_and_run.md
│   ├── 03_model_selection.md
│   ├── 04_quantization_report.md
│   ├── 05_benchmark_methodology.md
│   ├── 06_profiling_report.md
│   ├── 07_tensorrt_edge_llm_study.md
│   ├── 08_awq_tinychat_study.md
│   └── 09_interview_qa.md
│
├── scripts/
│   ├── env_check.sh
│   ├── build_llama_cpp_cuda.sh
│   ├── run_chat_cli.sh
│   ├── run_server.sh
│   ├── run_llama_bench.sh
│   ├── monitor_jetson.sh
│   └── run_full_benchmark.sh
│
├── configs/
│   ├── models.yaml
│   ├── benchmark.yaml
│   └── jetson_orin_nano.yaml
│
├── src/
│   └── edgellm_bench/
│       ├── __init__.py
│       ├── cli.py
│       ├── benchmark_runner.py
│       ├── log_parser.py
│       ├── power_monitor.py
│       ├── report_generator.py
│       └── utils.py
│
├── cpp/
│   └── simple_client/
│       ├── CMakeLists.txt
│       └── README.md
│
├── prompts/
│   ├── short_zh.txt
│   ├── long_zh.txt
│   ├── coding.txt
│   └── safety_scene_prompt.txt
│
├── third_party/
│   └── README.md
│
└── outputs/
    ├── logs/
    ├── benchmark/
    ├── profiling/
    └── reports/
```

---

## 8. 工程实现原则

### 8.1 不直接修改 llama.cpp 主体代码

第一阶段主要使用、编译、封装和评测 llama.cpp，而不是直接大改其源码。

项目重点是：

1. 构建；
2. 运行；
3. 配置；
4. benchmark；
5. profiling；
6. 日志解析；
7. 报告生成；
8. 工程化复现。

当基础流程完全跑通后，再阅读和研究 llama.cpp 内部源码。

---

### 8.2 不把模型权重提交到 Git

模型文件通常很大，不能提交到 GitHub。

`.gitignore` 中需要忽略：

* `*.gguf`
* `*.bin`
* `*.safetensors`
* `*.pt`
* `*.pth`
* `*.onnx`
* `*.engine`
* `models/`

推荐模型统一放在：

```text
~/models/llm/
```

项目中只通过配置文件引用模型路径。

---

### 8.3 先稳定复现，再追求优化

项目推进顺序：

```text
先跑通单模型
再跑通多模型
再跑通 benchmark
再做量化对比
再做 profiling
最后做工程优化和项目收口
```

不一开始追求最大模型、最高性能或最复杂架构。

---

## 9. 项目最终验收标准

### 9.1 工程验收标准

项目完成时，至少满足：

1. README 能指导别人复现主要流程；
2. scripts 中有完整构建、运行、benchmark、profiling 脚本；
3. configs 中有模型配置和 benchmark 配置；
4. outputs 中有真实运行日志和 benchmark 结果；
5. docs 中有完整方法论、量化分析和 profiling 报告；
6. GitHub 提交记录清晰；
7. 不把模型权重、构建产物、大日志提交到 Git；
8. 项目结构清晰，能够被面试官快速理解。

---

### 9.2 技术验收标准

项目完成时，至少满足：

1. 在 Jetson Orin Nano 上跑通至少 2 个小型 LLM；
2. 对比至少 3 种量化格式；
3. 对比 CPU-only 与 GPU offload；
4. 对比至少 2 种 prompt 长度；
5. 对比至少 2 种 context size；
6. 记录 TTFT、TPOT、tok/s、内存、功耗、温度；
7. 输出至少 1 份完整 profiling 报告；
8. 能解释至少 3 个性能现象；
9. 能给出 Jetson Orin Nano 上的推荐部署配置；
10. 能说明项目和端侧大模型部署岗位的对应关系。

---

### 9.3 面试验收标准

完成项目后，需要能够回答：

1. LLM 推理为什么分 Prefill 和 Decode？
2. KV Cache 存的是什么？为什么重要？
3. 为什么 LLM Decode 阶段经常是 memory-bound？
4. Q4 / Q5 / Q8 量化有什么区别？
5. 为什么低比特量化可以降低内存占用？
6. 为什么低比特量化不一定总是更快？
7. llama.cpp 在 Jetson 上如何使用 GPU？
8. `n-gpu-layers` 参数的作用是什么？
9. prompt length 和 context length 如何影响 KV Cache？
10. 端侧 LLM 部署的主要瓶颈是什么？
11. TensorRT Edge-LLM 和 llama.cpp 的区别是什么？
12. 这个项目和 YOLO TensorRT Jetson 项目的区别是什么？
13. 这个项目为什么能体现 AI Infra 能力？
14. 如果换成 RK3588 / 昇腾 / 地平线平台，迁移难点在哪里？
15. 如果未来转云端 vLLM / TensorRT-LLM，这个项目能迁移哪些能力？

---

## 10. 项目预期简历表述

项目完成后，可以将其总结为：

> 基于 Jetson Orin Nano 构建端侧大模型量化部署与性能评测系统，完成 Qwen / TinyLlama 等 GGUF 模型在 llama.cpp CUDA backend 下的本地推理、OpenAI-compatible 服务化和自动化 benchmark；系统对比 Q8 / Q6 / Q5 / Q4 等量化格式以及 CPU-only / GPU-offload 策略下的 TTFT、TPOT、decode tok/s、峰值内存、功耗和温度表现，输出端侧 SoC 上 LLM 推理瓶颈分析与部署优化报告；调研 TensorRT Edge-LLM、AWQ / TinyChat 等端侧 LLM runtime，形成模型转换、量化、profiling 与工程化部署文档。

---

## 11. 当前阶段下一步

当前阶段完成后，进入：

> **阶段 1：LLM 推理基础学习与 `docs/01_llm_inference_basics.md` 编写。**

在开始写大量代码之前，需要先补齐 LLM 推理基础，重点理解：

1. Transformer Decoder-only 推理流程；
2. Tokenizer 与 token；
3. Embedding；
4. RMSNorm；
5. RoPE；
6. Attention；
7. MLP / FFN；
8. KV Cache；
9. Prefill；
10. Decode；
11. Sampling；
12. 量化；
13. TTFT / TPOT / tok/s；
14. LLM 推理为什么通常是 memory-bound；
15. 端侧 LLM 部署与云端 LLM serving 的区别。
