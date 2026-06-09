# Profiling Report

## 1. 目标

本阶段使用 `tegrastats` 对 `llama.cpp` benchmark 过程进行同步 profiling，记录 Jetson Orin Nano 上运行 LLM 时的系统资源变化，包括：

- RAM
- SWAP
- CPU
- GPU / GR3D_FREQ
- 温度
- 功耗

目标不是只看模型速度，而是分析端侧 LLM 推理的系统瓶颈。

---

## 2. 测试环境

| 项目 | 配置 |
|---|---|
| Device | Jetson Orin Nano |
| OS / Kernel | Linux 5.15.148-tegra |
| Architecture | aarch64 |
| Runtime | llama.cpp |
| Backend | CUDA |
| llama.cpp build | a121232 |
| Power Mode | MAXN_SUPER |
| CUDA Device | Orin, compute capability 8.7 |
| Total VRAM | 7619 MiB |
| System RAM | 7620 MB |
| SWAP | 3810 MB |
| Disk | 233G total, 56G available |

说明：本次测试开始前系统已有约 1GB SWAP 使用，因此 SWAP 数据主要用于观察相对变化，而不是作为绝对干净环境下的内存占用结论。

---

## 3. 测试方法

使用脚本：

```bash
scripts/run_profiled_benchmark.sh
```

每个 case 同时产生：

```text
outputs/benchmark/profiled_*.txt
outputs/logs/profiled_*.err.log
outputs/profiling/tegrastats_*.log
outputs/profiling/profiled_summary_*.txt
```

测试参数：

| 参数 | 值 |
|---|---:|
| prompt tokens | 512 |
| generation tokens | 128 |
| repeats | 3 |
| n_gpu_layers | 99 |
| tegrastats interval | 1000 ms |
| timeout | 900 s |

其中：

- `pp512` 近似对应 Prefill 阶段；
- `tg128` 近似对应 Decode 阶段；
- `ngl=99` 表示尽可能将模型层 offload 到 GPU；
- `GR3D_FREQ` 用于观察 GPU 是否参与推理；
- `VDD_IN` 用于观察整机功耗变化。

---

## 4. 测试 Case

| Case | Model | Quant | Size | Params | ngl |
|---|---|---:|---:|---:|---:|
| qwen05b_q4_gpu | Qwen2.5-0.5B-Instruct | Q4_K_M | 462.96 MiB | 630.17M | 99 |
| qwen15b_q4_gpu | Qwen2.5-1.5B-Instruct | Q4_K_M | 1.04 GiB | 1.78B | 99 |

---

## 5. Benchmark 结果

| Case | pp512 tok/s | tg128 tok/s |
|---|---:|---:|
| qwen05b_q4_gpu | 4719.27 ± 168.30 | 111.83 ± 0.32 |
| qwen15b_q4_gpu | 1749.26 ± 28.14 | 41.89 ± 0.07 |

---

## 6. 模型规模对性能的影响

Qwen2.5-1.5B 相比 Qwen2.5-0.5B：

| 指标 | 计算 | 比例 |
|---|---:|---:|
| 参数量增加 | 1.78B / 0.630B | ≈ 2.82x |
| Prefill 速度下降 | 4719.27 / 1749.26 | ≈ 2.70x |
| Decode 速度下降 | 111.83 / 41.89 | ≈ 2.67x |

结论：

> 参数量增加后，Prefill 和 Decode 速度均明显下降，下降比例接近参数量增长比例。这说明模型规模是端侧 LLM 推理性能的核心影响因素之一。

从部署角度看，这个现象非常关键：

```text
模型能力提升
    ↓
参数规模增加
    ↓
权重读取量增加
    ↓
Prefill / Decode 速度下降
    ↓
端侧实时性下降
```

---

## 7. tegrastats 观察

### 7.1 Qwen2.5-0.5B Q4_K_M

| 资源 | 观察 |
|---|---|
| RAM | 约 4473 MB → 4526 MB |
| SWAP | 基本保持 1052 MB |
| GR3D_FREQ | 推理阶段约 97% - 99% |
| GPU 温度 | 约 51.1°C → 53.6°C |
| VDD_IN | 峰值约 17.28 W |
| CPU | 除加载阶段外，多数核心占用较低 |

结论：

> Qwen0.5B Q4 对 Jetson Orin Nano 压力较小，GPU offload 生效明显，内存压力较低，温度安全。

---

### 7.2 Qwen2.5-1.5B Q4_K_M

| 资源 | 观察 |
|---|---|
| RAM | 约 4366 MB → 4911 MB |
| SWAP | 约 1052 MB → 1247 MB |
| GR3D_FREQ | 推理阶段约 98% - 99% |
| GPU 温度 | 约 51.1°C → 55.0°C |
| VDD_IN | 峰值约 18.18 W |
| CPU | 加载阶段 CPU 有短时较高占用，推理阶段主要由 GPU 承担 |

结论：

> Qwen1.5B Q4 仍可稳定运行，但 RAM 占用和 SWAP 均上升，说明端侧内存压力已经开始显现。

---

## 8. 系统瓶颈分析

### 8.1 GPU offload 已经生效

两组 case 在推理阶段均出现接近 100% 的 `GR3D_FREQ`，说明 CUDA backend 与 GPU layer offload 生效。

这说明当前不是“没有使用 GPU”的问题，后续性能优化重点不应停留在“是否调用 GPU”，而应关注：

- 模型规模；
- 量化格式；
- Decode 阶段访存压力；
- KV Cache；
- 内存与 SWAP；
- 端侧功耗和热稳定性。

---

### 8.2 模型规模是主要性能变量

Qwen1.5B 的参数量约为 Qwen0.5B 的 2.82 倍，Prefill 和 Decode 速度下降约 2.7 倍。

这说明模型参数规模直接影响：

- 权重读取量；
- 矩阵计算量；
- Decode 阶段访存压力；
- 端侧实时性。

对于 Jetson Orin Nano 这种边缘设备，模型选择不能只看效果，还必须考虑：

```text
参数量 / 模型大小 / 量化格式 / tok/s / 内存 / 功耗
```

---

### 8.3 内存压力随模型规模增加而上升

Qwen0.5B 运行期间 SWAP 基本不变，而 Qwen1.5B 运行期间 SWAP 从约 1052 MB 增加到约 1247 MB。

这说明更大模型已经开始对系统内存造成额外压力。

后续如果尝试 3B / 4B 模型，需要重点关注：

- 是否出现明显 SWAP 增长；
- 是否导致 Decode 速度下降；
- 是否引发 OOM；
- 是否出现系统卡顿；
- 是否需要降低 context size；
- 是否需要更激进量化格式。

---

### 8.4 温度不是当前主要瓶颈

两组测试中 GPU 温度均未超过 55°C，说明当前散热条件下没有明显热瓶颈。

因此当前阶段不应优先优化散热，而应继续关注：

- 模型大小；
- 量化格式；
- GPU offload 策略；
- 内存压力；
- context size。

---

### 8.5 功耗上升但不是唯一瓶颈

两组测试中 VDD_IN 峰值约 17W - 18W，说明推理期间 GPU 负载较高。

但模型从 0.5B 增加到 1.5B 后，功耗峰值没有成倍上升，速度却下降约 2.7 倍。因此更关键的问题是：

> 单位 token 的计算与访存成本显著增加，导致单位 token 能耗变高。

也就是说，大模型不只是“更慢”，而是：

```text
同样功耗水平下，每秒生成 token 数显著下降。
```

这对于端侧部署非常重要，因为边缘设备通常同时受限于：

- 实时性；
- 功耗；
- 温度；
- 内存；
- 电源预算。

---

## 9. 当前结论

本阶段 profiling 说明：

1. Jetson Orin Nano 可以稳定运行 Qwen2.5-0.5B 与 Qwen2.5-1.5B 的 Q4_K_M GGUF 模型；
2. llama.cpp CUDA backend 与 GPU offload 生效，推理阶段 `GR3D_FREQ` 接近满载；
3. Qwen1.5B 相比 Qwen0.5B，Prefill 与 Decode 均下降约 2.7 倍；
4. 模型参数规模是端侧 LLM 推理性能的关键因素；
5. Qwen1.5B 开始带来更明显的 RAM 与 SWAP 压力；
6. 当前温度安全，未观察到明显热瓶颈；
7. 功耗峰值在 17W - 18W 区间，模型变大后单位 token 成本上升；
8. 后续需要继续完善自动化结果解析，并加入更多量化格式对比。

---

## 10. 局限性

当前测试仍存在一些局限：

1. 测试开始前系统已有约 1GB SWAP 使用；
2. 当前 profiling 只测试了 Q4_K_M，没有加入 Q8_0 的 tegrastats 对比；
3. 当前没有自动解析 tegrastats，只是人工观察；
4. 当前未测试不同 context size 对 KV Cache 和内存的影响；
5. 当前未测试长时间运行稳定性；
6. 当前未单独构建 CPU-only llama.cpp 版本，`ngl=0` 仍是在 CUDA build 下的对照。

这些局限不影响当前阶段结论，但最终项目收口前需要在 README 或报告中说明。

---

## 11. 下一步计划

后续工作：

1. 编写 Python parser，自动解析 llama-bench 输出；
2. 编写 tegrastats parser，自动提取 RAM / SWAP / GR3D / Temp / Power；
3. 生成 CSV / Markdown 报告；
4. 增加 Qwen0.5B Q8 与 Qwen1.5B Q8 的 profiling；
5. 测试不同 context size 对内存和速度的影响；
6. 在更干净的系统状态下重新跑一轮最终 benchmark；
7. 最终整理成 README 与简历项目描述。

---

## 12. 面试可讲述要点

如果面试官问：

> 你这个端侧 LLM 项目做了什么性能分析？

可以回答：

> 我不仅用 llama.cpp 在 Jetson Orin Nano 上跑通了 Qwen2.5 GGUF 模型，还用 llama-bench 区分了 Prefill 和 Decode 性能，并用 tegrastats 同步记录了 RAM、SWAP、GPU 利用率、温度和功耗。结果显示，Qwen1.5B 相比 Qwen0.5B 参数量增加约 2.82 倍，Prefill 和 Decode 速度分别下降约 2.70 倍和 2.67 倍；同时 1.5B 模型引入了更明显的 SWAP 增长，说明端侧部署瓶颈不仅是计算速度，还包括内存压力和单位 token 能耗。
