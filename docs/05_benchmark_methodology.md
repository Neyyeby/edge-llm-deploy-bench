# Benchmark Methodology

## 1. 目标

本阶段使用 llama.cpp 提供的 `llama-bench` 对 Jetson Orin Nano 上的小型 LLM 进行初步性能评测，重点观察：

1. GPU layer offload 对性能的影响；
2. 不同量化格式对性能和模型大小的影响；
3. 不同参数规模模型在端侧设备上的速度差异。

---

## 2. 测试环境

- Device: Jetson Orin Nano
- Runtime: llama.cpp
- Build: CUDA backend enabled
- llama.cpp commit: `a121232`
- CUDA arch: `87`
- Benchmark tool: `llama-bench`

---

## 3. 测试参数

| 参数 | 值 |
|---|---:|
| prompt processing tokens | 512 |
| token generation tokens | 128 |
| repeats | 3 |
| timeout | 900s |

说明：

- `pp512` 近似对应 Prefill 阶段；
- `tg128` 近似对应 Decode 阶段；
- `t/s` 表示 tokens per second；
- `ngl=99` 表示尽可能将模型层 offload 到 GPU；
- `ngl=0` 表示不进行 GPU layer offload 的对照配置。

---

## 4. 第一轮 Benchmark 结果

| Case | Model | Quant | Size | Params | ngl | pp512 tok/s | tg128 tok/s |
|---|---|---:|---:|---:|---:|---:|---:|
| qwen05b_q4_gpu | Qwen2.5-0.5B | Q4_K_M | 462.96 MiB | 630.17M | 99 | 4710.17 ± 163.53 | 111.77 ± 0.35 |
| qwen05b_q4_ngl0 | Qwen2.5-0.5B | Q4_K_M | 462.96 MiB | 630.17M | 0 | 2766.65 ± 233.23 | 54.52 ± 1.50 |
| qwen05b_q8_gpu | Qwen2.5-0.5B | Q8_0 | 638.74 MiB | 630.17M | 99 | 5120.78 ± 198.48 | 115.22 ± 0.34 |
| qwen15b_q4_gpu | Qwen2.5-1.5B | Q4_K_M | 1.04 GiB | 1.78B | 99 | 1746.11 ± 29.36 | 41.89 ± 0.05 |

---

## 5. 初步分析

### 5.1 GPU layer offload 明显提升性能

在 Qwen2.5-0.5B Q4_K_M 上：

| 配置 | pp512 | tg128 |
|---|---:|---:|
| ngl=99 | 4710.17 tok/s | 111.77 tok/s |
| ngl=0 | 2766.65 tok/s | 54.52 tok/s |

加速比：

- Prefill: 约 1.70x
- Decode: 约 2.05x

说明 llama.cpp CUDA backend 在 Jetson Orin Nano 上对小型 LLM 有明显加速效果。

---

### 5.2 Q8_0 在小模型上略快于 Q4_K_M

在 Qwen2.5-0.5B 上：

| 量化 | Size | pp512 | tg128 |
|---|---:|---:|---:|
| Q4_K_M | 462.96 MiB | 4710.17 | 111.77 |
| Q8_0 | 638.74 MiB | 5120.78 | 115.22 |

Q8_0 文件体积约为 Q4_K_M 的 1.38 倍，但本轮 benchmark 中速度略高。

这说明：

> 低比特量化不一定总是最快。量化格式的实际性能还取决于 kernel 实现、反量化开销、访存模式和模型规模。

---

### 5.3 1.5B 模型相比 0.5B 模型速度明显下降

Qwen2.5-1.5B Q4_K_M 相比 Qwen2.5-0.5B Q4_K_M：

| 模型 | Params | pp512 | tg128 |
|---|---:|---:|---:|
| Qwen2.5-0.5B Q4 | 630.17M | 4710.17 | 111.77 |
| Qwen2.5-1.5B Q4 | 1.78B | 1746.11 | 41.89 |

参数量约增加 2.82x，Prefill 和 Decode 速度约下降 2.7x。

这说明模型参数规模是端侧 LLM 推理性能的关键影响因素。

---

## 6. 当前结论

第一轮 benchmark 说明：

1. Jetson Orin Nano 可以稳定运行 Qwen2.5-0.5B / 1.5B GGUF 模型；
2. llama.cpp CUDA backend 可以显著提升端侧 LLM 推理速度；
3. Q8_0 在小模型上不一定比 Q4_K_M 慢；
4. 模型参数规模增加会显著降低 Prefill 和 Decode 速度；
5. 后续需要继续加入 tegrastats，补充内存、功耗和温度数据。

---

## 7. 下一步

下一阶段计划：

1. 增加 `tegrastats` profiling；
2. 记录功耗、温度、RAM、GPU 频率；
3. 对比不同 context size 下的 KV Cache 和性能变化；
4. 编写 benchmark parser，将结果自动转为 Markdown / CSV；
5. 扩展 Qwen1.5B Q8_0 和更多量化格式。
