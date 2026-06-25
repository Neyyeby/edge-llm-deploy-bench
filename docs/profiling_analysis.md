# EdgeLLM RuntimeLab Profiling Analysis

## 1. 实验目的

本文档用于记录 EdgeLLM RuntimeLab 在 Jetson Orin Nano 上的 Runtime Profiling 实验结果。

当前项目已经完成了基于 `llama.cpp` C API 的端侧 LLM Runtime 主链路，包括：

* GGUF 模型加载
* Prompt tokenize
* Prompt prefill
* Greedy decode loop
* Token-level latency 记录
* Runtime JSONL 输出
* 多 case benchmark runner
* `tegrastats` 硬件资源采样
* Runtime summary 与 hardware profiling summary 合并
* 多 case profiling 聚合统计

本阶段的核心目标是回答：

> 模型在端侧设备上跑得有多快？同时 GPU、内存、功耗、温度状态如何？

也就是说，本阶段不只关注 `TTFT`、`TPOT`、`total latency`，还要把这些 Runtime 指标与硬件资源状态关联起来，用于分析端侧 LLM 部署时的性能瓶颈和资源开销。

---

## 2. 实验环境

### 2.1 硬件环境

| 项目       | 配置                         |
| -------- | -------------------------- |
| 设备       | Jetson Orin Nano 8GB       |
| GPU      | NVIDIA Orin integrated GPU |
| 内存       | 8GB shared memory          |
| 存储       | SSD                        |
| 系统       | JetPack r36.4.0            |
| CUDA     | CUDA 12.5                  |
| TensorRT | TensorRT 10.3.0.30         |
| C++ 编译器  | GCC 13.3.0                 |

### 2.2 软件环境

| 模块               | 说明                |
| ---------------- | ----------------- |
| Runtime backend  | llama.cpp         |
| Runtime language | C++               |
| Profiling tool   | tegrastats        |
| Result format    | JSONL + CSV       |
| Aggregation      | Python CSV parser |

### 2.3 测试模型

| 项目              | 配置                                                         |
| --------------- | ---------------------------------------------------------- |
| 模型              | Qwen2.5-0.5B-Instruct                                      |
| 格式              | GGUF                                                       |
| 量化              | Q4_K_M                                                     |
| 模型路径            | `/home/seeed/models/llm/qwen2.5-0.5b-instruct-q4_k_m.gguf` |
| 模型规模            | 约 0.5B 参数                                                  |
| Runtime offload | `n_gpu_layers=999`，尽可能将层 offload 到 GPU                     |

---

## 3. Profiling Pipeline 设计

当前 profiling pipeline 由以下脚本组成：

| 脚本                                           | 作用                                            |
| -------------------------------------------- | --------------------------------------------- |
| `scripts/profile_runtime_with_tegrastats.sh` | 单次 Runtime 推理 + tegrastats 同步采集               |
| `scripts/parse_tegrastats_log.py`            | 解析 tegrastats 原始日志，生成硬件资源 summary             |
| `scripts/merge_runtime_profile_summary.py`   | 合并 Runtime JSONL summary 与 tegrastats summary |
| `scripts/run_runtime_profile_benchmark.sh`   | 多 case profiling runner                       |
| `scripts/summarize_profile_benchmark.py`     | 对 repeat profiling 结果做 mean/std/min/max 聚合    |

整体数据流如下：

```text
edge_llm_runtime
    ↓
runtime JSONL
    ├── summary event
    └── token-level event

tegrastats
    ↓
tegrastats raw log
    ↓
parse_tegrastats_log.py
    ↓
tegrastats_summary.csv

runtime JSONL + tegrastats_summary.csv
    ↓
merge_runtime_profile_summary.py
    ↓
runtime_profile_merged.csv

多 case merged CSV
    ↓
summarize_profile_benchmark.py
    ↓
profile_benchmark_latest_agg.csv
```

---

## 4. Profiling 采样方式

### 4.1 tegrastats 采样

profiling wrapper 会在 Runtime 运行前启动 `tegrastats`：

```bash
tegrastats --interval 100
```

为了实现后续时间窗口对齐，wrapper 对每一行 tegrastats 输出添加毫秒级 epoch timestamp：

```text
1782118952951 06-22-2026 17:02:32 RAM ... GR3D_FREQ ...
```

这样可以根据 metadata 中的 Runtime 时间窗口进行筛选：

```text
START_EPOCH_MS <= sample_epoch_ms <= END_EPOCH_MS
```

### 4.2 metadata 记录

每次 profiling 会生成对应的 metadata 文件，例如：

```text
CASE_NAME=qwen05b_q4_greedy_n128_ctx2048_profile_20260622_170232
MODEL_NAME=qwen05b_q4
N_PREDICT=128
CTX=2048
NGL=999
THREADS=4
SAMPLER=greedy
INTERVAL_MS=100
START_EPOCH_MS=...
END_EPOCH_MS=...
RUNTIME_JSONL=...
TEGRALOG=...
```

metadata 的作用是：

1. 记录本次 profiling case 的配置；
2. 记录 Runtime 执行开始和结束时间；
3. 让 tegrastats parser 能够筛选 Runtime 窗口内的硬件样本；
4. 保证 Runtime 结果和硬件采样结果可以一一对应。

---

## 5. 指标定义

### 5.1 Runtime 指标

| 指标                              | 含义                                               |
| ------------------------------- | ------------------------------------------------ |
| `runtime_prompt_tokens`         | prompt tokenize 后的 token 数                       |
| `runtime_generated_tokens`      | 实际生成 token 数                                     |
| `runtime_tokenize_ms`           | prompt tokenize 耗时                               |
| `runtime_prompt_eval_ms`        | prefill 阶段耗时                                     |
| `runtime_first_token_sample_ms` | prefill 后采样第一个 token 的额外耗时                       |
| `runtime_ttft_ms`               | Time To First Token，从 generate 开始到第一个 token 输出   |
| `runtime_tpot_ms`               | Time Per Output Token，第 2 个 token 之后的平均 token 间隔 |
| `runtime_total_decode_ms`       | decode 阶段总耗时                                     |
| `runtime_total_ms`              | generate 总耗时                                     |

### 5.2 tegrastats 硬件指标

| 指标                       | 含义                |
| ------------------------ | ----------------- |
| `ram_used_mb_mean`       | Runtime 窗口内平均内存占用 |
| `ram_used_mb_max`        | Runtime 窗口内峰值内存占用 |
| `cpu_util_mean`          | CPU 平均利用率         |
| `cpu_util_max`           | CPU 峰值利用率         |
| `gpu_util_mean`          | GPU 平均利用率         |
| `gpu_util_max`           | GPU 峰值利用率         |
| `gpu_temp_c_mean`        | GPU 平均温度          |
| `gpu_temp_c_max`         | GPU 峰值温度          |
| `vdd_in_mw_mean`         | 整板平均输入功耗          |
| `vdd_in_mw_max`          | 整板峰值输入功耗          |
| `vdd_cpu_gpu_cv_mw_mean` | CPU/GPU/CV 域平均功耗  |
| `vdd_soc_mw_mean`        | SoC 域平均功耗         |

---

## 6. 实验配置

本次 profiling benchmark 使用如下配置：

| 参数                  | 值                                |
| ------------------- | -------------------------------- |
| 模型                  | Qwen2.5-0.5B-Instruct Q4_K_M     |
| Prompt              | `prompts/benchmark/kv_cache.txt` |
| Sampler             | greedy                           |
| Context length      | 2048                             |
| GPU layers          | 999                              |
| CPU threads         | 4                                |
| tegrastats interval | 100 ms                           |
| n_predict           | 32 / 64 / 128                    |
| repeats             | 3                                |

测试 prompt 内容为：

```text
In LLM autoregressive inference, explain what the KV cache stores and why it improves decoding speed in one concise paragraph.
```

---

## 7. 聚合实验结果

Profiling 聚合结果如下：

| n_predict | TTFT mean / ms | TPOT mean / ms | total_ms mean / ms | GPU mean / % | GPU max / % | RAM mean / MB | Power mean / mW | GPU temp mean / ℃ |
| --------: | -------------: | -------------: | -----------------: | -----------: | ----------: | ------------: | --------------: | ----------------: |
|        32 |        76.1980 |         9.8477 |           381.4837 |      20.3974 |     93.3333 |     5527.4561 |       8690.7289 |           51.7523 |
|        64 |        56.2537 |         9.5417 |           657.4027 |      34.3750 |     95.0000 |     5558.2292 |       9914.2292 |           52.2183 |
|       128 |        55.2160 |         9.3990 |          1248.8417 |      50.4920 |     95.3333 |     5551.1587 |      11562.3016 |           53.0224 |

---

## 8. 结果分析

### 8.1 Decode 总耗时随生成长度近似线性增长

从结果可以看到：

| n_predict | total_ms mean / ms |
| --------: | -----------------: |
|        32 |           381.4837 |
|        64 |           657.4027 |
|       128 |          1248.8417 |

随着 `n_predict` 从 32 增加到 128，`runtime_total_ms` 近似线性增长。这符合 autoregressive decoding 的特征：

```text
每生成一个 token，都需要执行一次 decode forward
```

因此，在 batch size 为 1 的单请求推理中，总生成时间主要由生成 token 数决定。

---

### 8.2 TPOT 稳定在约 9.4~9.8 ms/token

本次实验中：

| n_predict | TPOT mean / ms |
| --------: | -------------: |
|        32 |         9.8477 |
|        64 |         9.5417 |
|       128 |         9.3990 |

TPOT 整体稳定在 `9.x ms/token`。这说明在当前模型、量化方式和上下文长度下，decode 阶段的单 token 生成开销比较稳定。

短生成长度下 `TPOT` 稍高，可能与首次执行、调度波动、统计样本较少有关。随着生成长度增加，decode 阶段占比提高，TPOT 估计更加稳定。

---

### 8.3 GPU 平均利用率随生成长度增加而上升

| n_predict | GPU mean / % | GPU max / % |
| --------: | -----------: | ----------: |
|        32 |      20.3974 |     93.3333 |
|        64 |      34.3750 |     95.0000 |
|       128 |      50.4920 |     95.3333 |

GPU 峰值利用率接近 95%，说明 decode 阶段能够有效触发 GPU 计算负载。

GPU 平均利用率随着 `n_predict` 增大明显上升，原因是：

```text
profiling window 中 decode 阶段占比越来越高
```

当 `n_predict=32` 时，进程启动、模型加载、context 创建、tokenize、prefill、JSON 写出等非 decode 阶段占比较高，因此 GPU 平均利用率偏低。

当 `n_predict=128` 时，decode 阶段持续时间更长，因此 profiling 窗口内 GPU 活跃占比更高，GPU 平均利用率提升到约 50.5%。

---

### 8.4 平均功耗随生成长度增加而上升

| n_predict | Power mean / mW |
| --------: | --------------: |
|        32 |       8690.7289 |
|        64 |       9914.2292 |
|       128 |      11562.3016 |

整板平均输入功耗随着生成长度增加而上升。原因同样是 decode 阶段占比提高，GPU 持续活跃时间更长。

对于端侧部署，这说明：

```text
生成长度不仅影响 latency，也直接影响平均功耗和能耗。
```

后续可以进一步计算：

```text
energy_per_token = average_power * total_time / generated_tokens
```

用于比较不同量化模型或不同优化策略的能效差异。

---

### 8.5 RAM 占用基本稳定

| n_predict | RAM mean / MB |
| --------: | ------------: |
|        32 |     5527.4561 |
|        64 |     5558.2292 |
|       128 |     5551.1587 |

RAM 平均占用基本稳定在 5.5GB 左右，没有随着 `n_predict` 明显增长。

这符合当前实验设置：

```text
context length 固定为 2048
模型固定
KV cache 预分配规模基本固定
n_predict 只改变实际生成长度
```

因此，在相同 `n_ctx` 下，短时间生成长度变化不会显著改变内存占用。后续如果要研究内存影响，应重点改变：

```text
n_ctx
模型大小
量化精度
batch size
并发请求数
```

---

### 8.6 温度短时间内小幅上升

| n_predict | GPU temp mean / ℃ |
| --------: | ----------------: |
|        32 |           51.7523 |
|        64 |           52.2183 |
|       128 |           53.0224 |

GPU 平均温度随生成长度增加小幅上升，但整体仍处于较低范围。本次实验是短时间 profiling，尚不能说明长时间运行下的热稳定性。

后续如需测试热稳定性，应设计：

```text
长时间连续生成测试
持续 5~10 分钟
记录 GPU 温度、频率、功耗是否发生下降
```

---

## 9. 当前实验局限

### 9.1 Profiling window 仍是进程级窗口

当前 profiling window 的时间范围是：

```text
启动 edge_llm_runtime 进程前
    ↓
edge_llm_runtime 进程结束后
```

因此该窗口包含：

* 进程启动
* 模型加载
* context 创建
* tokenize
* prefill
* decode
* JSONL 写出
* 进程退出

这意味着：

```text
gpu_util_mean / power_mean 是端到端 profiling window 的平均值，不是纯 decode 阶段平均值。
```

这也是为什么 GPU 峰值接近 95%，但 GPU 平均值低于峰值很多。

后续如果要进行更精确分析，需要在 Runtime 内部记录更细粒度的阶段时间戳，例如：

```text
load_start_epoch_ms
load_end_epoch_ms
generate_start_epoch_ms
prefill_start_epoch_ms
decode_start_epoch_ms
generate_end_epoch_ms
```

然后将 tegrastats 样本划分为：

```text
load window
prefill window
decode window
```

---

### 9.2 TTFT 存在一定波动

本次结果中：

| n_predict | TTFT mean / ms |
| --------: | -------------: |
|        32 |        76.1980 |
|        64 |        56.2537 |
|       128 |        55.2160 |

理论上，对于相同 prompt、相同模型、相同 context 配置，TTFT 不应强依赖 `n_predict`。`n_predict=32` 的 TTFT 偏高，可能与以下因素有关：

* 首次运行冷启动
* CUDA graph warmup
* 系统调度波动
* 后台进程干扰
* 功耗状态切换
* 短任务统计不稳定

后续可以通过以下方式降低波动：

```text
增加 warmup run
增加 repeat 次数
固定功耗模式
固定风扇模式
固定 Jetson clocks
区分 cold start 和 warm start
```

---

### 9.3 当前仅测试单模型单量化版本

当前实验只测试了：

```text
Qwen2.5-0.5B-Instruct Q4_K_M
```

因此还不能得出不同量化方式之间的 Pareto 结论。

后续需要测试：

```text
Q4_K_M
Q5_K_M
Q8_0
可能再加入 Qwen2.5-1.5B Q4_K_M
```

然后对比：

* 模型文件大小
* RAM 占用
* TTFT
* TPOT
* GPU 利用率
* 功耗
* 温度
* 能效指标

---

## 10. 阶段性结论

本阶段完成了 EdgeLLM RuntimeLab 的 profiling pipeline，并基于 Jetson Orin Nano 对 Qwen2.5-0.5B-Instruct Q4_K_M 进行了多 case profiling benchmark。

实验结果表明：

1. 当前 C++ Runtime 在 Jetson Orin Nano 上可以稳定完成 GGUF 模型推理；
2. 在 greedy decoding 下，TPOT 稳定在约 `9.4~9.8 ms/token`；
3. 随着生成长度从 32 增加到 128 tokens，总生成时间从约 `381 ms` 增加到约 `1249 ms`；
4. GPU 峰值利用率接近 `95%`，说明 decode 阶段能够有效触发 GPU 计算负载；
5. GPU 平均利用率从约 `20.4%` 上升到约 `50.5%`，表明生成长度越长，decode 阶段在端到端窗口中的占比越高；
6. 整板平均功耗从约 `8.7W` 上升到约 `11.6W`，说明生成长度会显著影响端侧推理功耗；
7. RAM 占用基本稳定在约 `5.5GB`，说明在固定 context length 下，生成长度变化对内存占用影响有限；
8. 短时间 profiling 下 GPU 温度从约 `51.8℃` 上升到约 `53.0℃`，未观察到明显热压力。

该阶段已经形成了完整的：

```text
Runtime latency
+
hardware utilization
+
power
+
temperature
```

联合分析链路，为后续 Quantization Pareto、Prompt Cache、长时间稳定性测试和端侧部署优化分析提供了基础。

---

## 11. 后续工作

下一阶段建议进入 **Quantization Pareto Analysis**，重点比较不同量化模型在端侧设备上的性能与资源权衡：

| 实验方向                         | 目标                                   |
| ---------------------------- | ------------------------------------ |
| Q4 / Q5 / Q8 对比              | 分析量化精度对 TPOT、RAM、功耗的影响               |
| 0.5B / 1.5B 对比               | 分析模型规模对端侧可部署性的影响                     |
| n_ctx 扩展                     | 分析 context length 对 KV cache 内存占用的影响 |
| Prompt Cache 实验              | 分析重复 prefix 下 TTFT 优化效果              |
| 长时间连续生成                      | 分析温度、功耗、频率稳定性                        |
| decode-only window profiling | 更精确区分 load / prefill / decode 阶段硬件负载 |

---

## 12. 当前可用于项目展示的核心表述

可以在 README 或简历中使用如下描述：

> 基于 llama.cpp C API 实现 Jetson Orin Nano 端侧 LLM Runtime，并构建 Runtime Benchmark + tegrastats Profiling Pipeline。Runtime 记录 tokenize、prefill、TTFT、TPOT 和 token-level latency，profiling pipeline 同步采集 GPU 利用率、内存占用、功耗和温度，并自动生成聚合 CSV。实测 Qwen2.5-0.5B-Instruct Q4_K_M 在 Jetson Orin Nano 上 greedy decoding 的 TPOT 约为 9.4~9.8 ms/token，GPU 峰值利用率约 95%，整板平均功耗随生成长度从约 8.7W 上升到约 11.6W。

```
```
