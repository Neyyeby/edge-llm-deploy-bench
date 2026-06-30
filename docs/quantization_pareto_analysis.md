# EdgeLLM RuntimeLab Quantization Pareto Analysis

## 1. 实验目的

本文档记录 EdgeLLM RuntimeLab 在 Jetson Orin Nano 上进行的 Quantization Pareto 实验。

前序阶段已经完成：

* 基于 `llama.cpp` C API 的 C++ Runtime；
* GGUF 模型加载；
* Prompt tokenize；
* Prompt prefill；
* Greedy decode loop；
* token-level latency JSONL 记录；
* Runtime benchmark runner；
* `tegrastats` profiling pipeline；
* Runtime + Profiling summary merge；
* 多 case profiling aggregation。

本阶段进一步将实验对象扩展到不同模型规模和不同量化格式，重点回答：

> 在 Jetson Orin Nano 上，不同模型规模和不同量化格式如何影响 LLM 推理延迟、内存占用、GPU 利用率、功耗和温度？

核心关注指标包括：

* 模型文件大小；
* TTFT；
* TPOT；
* 总生成时间；
* GPU 平均/峰值利用率；
* RAM 占用；
* 整板功耗；
* GPU 温度。

本实验的目标不是评估模型回答质量，而是建立端侧部署场景下的性能与资源 Pareto 分析基础。

---

## 2. 实验环境

### 2.1 硬件环境

| 项目       | 配置                         |
| -------- | -------------------------- |
| 设备       | Jetson Orin Nano 8GB       |
| GPU      | NVIDIA Orin integrated GPU |
| 内存       | 8GB unified memory         |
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
| Runtime output   | JSONL             |
| Profiling output | CSV               |
| Aggregation      | Python CSV parser |

---

## 3. 实验模型矩阵

本阶段测试 4 个 GGUF 模型：

| short_name       | 模型                    |   规模 | 量化     | 文件大小 / MB |
| ---------------- | --------------------- | ---: | ------ | --------: |
| `qwen05b_q4_k_m` | Qwen2.5-0.5B-Instruct | 0.5B | Q4_K_M |    468.64 |
| `qwen05b_q8_0`   | Qwen2.5-0.5B-Instruct | 0.5B | Q8_0   |    644.41 |
| `qwen15b_q4_k_m` | Qwen2.5-1.5B-Instruct | 1.5B | Q4_K_M |   1065.56 |
| `qwen15b_q8_0`   | Qwen2.5-1.5B-Instruct | 1.5B | Q8_0   |   1806.77 |

该矩阵可以支持两个维度的 Pareto 分析：

### 3.1 同模型规模，不同量化

```text
Qwen2.5-0.5B Q4_K_M vs Qwen2.5-0.5B Q8_0
Qwen2.5-1.5B Q4_K_M vs Qwen2.5-1.5B Q8_0
```

该维度用于分析量化格式对推理速度、内存和功耗的影响。

### 3.2 同量化格式，不同模型规模

```text
Qwen2.5-0.5B Q4_K_M vs Qwen2.5-1.5B Q4_K_M
Qwen2.5-0.5B Q8_0 vs Qwen2.5-1.5B Q8_0
```

该维度用于分析模型规模扩大后对 Jetson Orin Nano 的部署压力。

---

## 4. 实验配置

本次 Quantization Pareto 使用统一配置：

| 参数                  | 值                                       |
| ------------------- | --------------------------------------- |
| Sampler             | greedy                                  |
| Context length      | 2048                                    |
| GPU layers          | 999                                     |
| CPU threads         | 4                                       |
| tegrastats interval | 100 ms                                  |
| n_predict           | 32 / 64 / 128                           |
| repeats             | 3                                       |
| Prompt              | `prompts/benchmark/long_generation.txt` |

Prompt 内容：

```text
Continue writing technical notes about LLM inference optimization. Do not conclude early. Write a long paragraph covering KV cache, prefill, decode, quantization, memory bandwidth, GPU utilization, power consumption, thermal behavior, and edge deployment constraints.
```

该 prompt 的设计目标是降低模型提前输出 EOG 的概率，使不同模型尽可能生成相同数量的 token，保证固定 token 数 benchmark 的公平性。

---

## 5. 有效性检查

固定生成长度 benchmark 的关键要求是：

```text
runtime_generated_tokens_mean == n_predict
```

如果模型提前输出 EOG，实际生成 token 数小于 `n_predict`，则该 case 的 `total_ms`、`gpu_util_mean`、`power_mean` 等指标不能直接与其他 case 公平比较。

本次使用 `long_generation` prompt 后，4 个模型在 `n_predict=32/64/128` 下均生成满目标 token 数，因此本次结果可作为正式 Pareto 分析基础。

---

## 6. 指标定义

### 6.1 Runtime 指标

| 指标                              | 含义                         |
| ------------------------------- | -------------------------- |
| `runtime_prompt_tokens_mean`    | prompt tokenize 后的 token 数 |
| `runtime_generated_tokens_mean` | 实际生成 token 数               |
| `runtime_prompt_eval_ms_mean`   | prefill 阶段耗时               |
| `runtime_ttft_ms_mean`          | Time To First Token        |
| `runtime_tpot_ms_mean`          | Time Per Output Token      |
| `runtime_total_decode_ms_mean`  | decode 阶段总耗时               |
| `runtime_total_ms_mean`         | generate 总耗时               |

### 6.2 Profiling 指标

| 指标                      | 含义                           |
| ----------------------- | ---------------------------- |
| `gpu_util_mean_mean`    | profiling window 内 GPU 平均利用率 |
| `gpu_util_max_mean`     | profiling window 内 GPU 峰值利用率 |
| `ram_used_mb_mean_mean` | profiling window 内平均内存占用     |
| `vdd_in_mw_mean_mean`   | profiling window 内整板平均输入功耗   |
| `gpu_temp_c_mean_mean`  | profiling window 内 GPU 平均温度  |

### 6.3 重要说明

当前 profiling window 是进程级窗口，包含：

* 进程启动；
* 模型加载；
* context 创建；
* tokenize；
* prefill；
* decode；
* JSONL 写出；
* 进程退出。

因此：

```text
gpu_util_mean / power_mean 是端到端 profiling window 平均值，不是纯 decode-only 平均值。
```

decode 阶段的瞬时 GPU 利用率可参考 `gpu_util_max_mean`。

---

## 7. 聚合结果总览

### 7.1 n_predict = 32

| model_name     | size | quant  | file MB | TTFT / ms | TPOT / ms | total / ms | GPU mean / % | GPU max / % | RAM mean / MB | Power mean / W | GPU temp / ℃ |
| -------------- | ---: | ------ | ------: | --------: | --------: | ---------: | -----------: | ----------: | ------------: | -------------: | -----------: |
| qwen05b_q4_k_m | 0.5B | Q4_K_M |  468.64 |   66.4237 |    9.7863 |   369.8110 |      24.8579 |     94.3333 |     4340.6774 |         8.5444 |      51.6241 |
| qwen05b_q8_0   | 0.5B | Q8_0   |  644.41 |   51.6350 |    9.5373 |   347.3050 |      23.2279 |     93.6667 |     4422.0897 |         8.7145 |      52.8742 |
| qwen15b_q4_k_m | 1.5B | Q4_K_M | 1065.56 |   91.4197 |   24.9247 |   864.0897 |      34.0793 |     99.0000 |     4579.4633 |        10.2030 |      54.1272 |
| qwen15b_q8_0   | 1.5B | Q8_0   | 1806.77 |   97.3547 |   31.1923 |  1064.3277 |      32.8446 |     99.0000 |     4728.8983 |        10.4859 |      55.9648 |

### 7.2 n_predict = 64

| model_name     | size | quant  | file MB | TTFT / ms | TPOT / ms | total / ms | GPU mean / % | GPU max / % | RAM mean / MB | Power mean / W | GPU temp / ℃ |
| -------------- | ---: | ------ | ------: | --------: | --------: | ---------: | -----------: | ----------: | ------------: | -------------: | -----------: |
| qwen05b_q4_k_m | 0.5B | Q4_K_M |  468.64 |   59.1980 |    9.5273 |   659.4320 |      36.3611 |     95.6667 |     4397.5875 |         9.9018 |      52.0727 |
| qwen05b_q8_0   | 0.5B | Q8_0   |  644.41 |   49.6340 |    9.1987 |   629.1750 |      34.0625 |     95.0000 |     4539.9167 |        10.1641 |      53.2385 |
| qwen15b_q4_k_m | 1.5B | Q4_K_M | 1065.56 |   77.4203 |   24.4260 |  1616.2697 |      53.3691 |     98.3333 |     4724.7262 |        12.3746 |      54.8553 |
| qwen15b_q8_0   | 1.5B | Q8_0   | 1806.77 |   76.1457 |   30.7597 |  2014.0060 |      53.5627 |     99.0000 |     4918.1198 |        12.6627 |      56.4630 |

### 7.3 n_predict = 128

| model_name     | size | quant  | file MB | TTFT / ms | TPOT / ms | total / ms | GPU mean / % | GPU max / % | RAM mean / MB | Power mean / W | GPU temp / ℃ |
| -------------- | ---: | ------ | ------: | --------: | --------: | ---------: | -----------: | ----------: | ------------: | -------------: | -----------: |
| qwen05b_q4_k_m | 0.5B | Q4_K_M |  468.64 |   58.1970 |    9.3727 |  1248.5447 |      52.6508 |     96.3333 |     4489.5238 |        11.5407 |      52.8945 |
| qwen05b_q8_0   | 0.5B | Q8_0   |  644.41 |   50.3120 |    9.1600 |  1213.6127 |      49.7727 |     95.0000 |     4557.7121 |        12.0985 |      53.9996 |
| qwen15b_q4_k_m | 1.5B | Q4_K_M | 1065.56 |   76.7807 |   24.2913 |  3161.7960 |      68.5814 |     99.0000 |     4772.5814 |        14.3403 |      56.1286 |
| qwen15b_q8_0   | 1.5B | Q8_0   | 1806.77 |   77.7410 |   30.6887 |  3975.1987 |      69.0679 |     99.0000 |     5016.9630 |        14.5757 |      57.4912 |

---

## 8. 0.5B 模型：Q4_K_M vs Q8_0

### 8.1 文件大小

| 模型             | 文件大小 / MB |
| -------------- | --------: |
| qwen05b_q4_k_m |    468.64 |
| qwen05b_q8_0   |    644.41 |

Q8_0 文件大小约为 Q4_K_M 的：

```text
644.41 / 468.64 ≈ 1.38x
```

即 Q8_0 文件大小增加约 37.5%。

### 8.2 Decode latency

在 `n_predict=128` 下：

| 模型             | TPOT / ms | total / ms |
| -------------- | --------: | ---------: |
| qwen05b_q4_k_m |    9.3727 |  1248.5447 |
| qwen05b_q8_0   |    9.1600 |  1213.6127 |

Q8_0 的 TPOT 略低于 Q4_K_M，约快：

```text
(9.3727 - 9.1600) / 9.3727 ≈ 2.3%
```

这说明在当前 Jetson Orin Nano + llama.cpp + Qwen2.5-0.5B 设置下，Q8_0 虽然文件更大，但 decode latency 略优于 Q4_K_M。

这不代表 Q8_0 在所有平台上都一定更快。该现象可能与以下因素有关：

* llama.cpp 对不同 GGUF quant kernel 的实现差异；
* Q4_K_M dequant 开销；
* 小模型下计算量较小，kernel launch 和 memory access pattern 影响更明显；
* Orin GPU 对不同数据布局的执行效率不同。

### 8.3 资源占用

在 `n_predict=128` 下：

| 模型             | RAM mean / MB | Power mean / W | GPU temp / ℃ |
| -------------- | ------------: | -------------: | -----------: |
| qwen05b_q4_k_m |     4489.5238 |        11.5407 |      52.8945 |
| qwen05b_q8_0   |     4557.7121 |        12.0985 |      53.9996 |

Q8_0 的 RAM 与功耗略高：

* RAM 增加约 68 MB；
* 平均功耗增加约 0.56 W；
* GPU 平均温度增加约 1.1 ℃。

### 8.4 小结

对于 0.5B 模型：

```text
Q8_0 的文件更大、功耗略高，但 TPOT 略低；
Q4_K_M 文件更小、功耗略低，整体资源效率更好。
```

在端侧部署中，Q4_K_M 更适合作为资源受限 baseline；Q8_0 可作为更高精度、略高资源开销的对照版本。

---

## 9. 1.5B 模型：Q4_K_M vs Q8_0

### 9.1 文件大小

| 模型             | 文件大小 / MB |
| -------------- | --------: |
| qwen15b_q4_k_m |   1065.56 |
| qwen15b_q8_0   |   1806.77 |

Q8_0 文件大小约为 Q4_K_M 的：

```text
1806.77 / 1065.56 ≈ 1.70x
```

即 Q8_0 文件大小增加约 69.6%。

### 9.2 Decode latency

在 `n_predict=128` 下：

| 模型             | TPOT / ms | total / ms |
| -------------- | --------: | ---------: |
| qwen15b_q4_k_m |   24.2913 |  3161.7960 |
| qwen15b_q8_0   |   30.6887 |  3975.1987 |

Q8_0 的 TPOT 明显高于 Q4_K_M：

```text
30.6887 / 24.2913 ≈ 1.26x
```

也就是说，在 1.5B 规模下，Q8_0 每 token 生成时间约比 Q4_K_M 高 26%。

### 9.3 资源占用

在 `n_predict=128` 下：

| 模型             | RAM mean / MB | Power mean / W | GPU temp / ℃ |
| -------------- | ------------: | -------------: | -----------: |
| qwen15b_q4_k_m |     4772.5814 |        14.3403 |      56.1286 |
| qwen15b_q8_0   |     5016.9630 |        14.5757 |      57.4912 |

Q8_0 相比 Q4_K_M：

* RAM 增加约 244 MB；
* 平均功耗增加约 0.24 W；
* GPU 平均温度增加约 1.36 ℃；
* TPOT 明显变慢。

### 9.4 小结

对于 1.5B 模型：

```text
Q4_K_M 明显更适合 Jetson Orin Nano。
```

Q8_0 虽然可能具备更高数值精度，但在端侧部署中带来更大的模型文件、更高 RAM 占用、更高温度和明显更慢的 decode latency。

---

## 10. 模型规模影响：0.5B vs 1.5B

### 10.1 Q4_K_M 下的模型规模对比

在 `n_predict=128` 下：

| 模型             | 文件大小 / MB | TPOT / ms | total / ms | RAM mean / MB | Power mean / W |
| -------------- | --------: | --------: | ---------: | ------------: | -------------: |
| qwen05b_q4_k_m |    468.64 |    9.3727 |  1248.5447 |     4489.5238 |        11.5407 |
| qwen15b_q4_k_m |   1065.56 |   24.2913 |  3161.7960 |     4772.5814 |        14.3403 |

模型从 0.5B 扩大到 1.5B 后：

```text
TPOT: 24.2913 / 9.3727 ≈ 2.59x
total_ms: 3161.7960 / 1248.5447 ≈ 2.53x
```

也就是说，在 Q4_K_M 量化下，模型规模扩大约 3 倍，实际 decode TPOT 增加约 2.6 倍。

### 10.2 Q8_0 下的模型规模对比

在 `n_predict=128` 下：

| 模型           | 文件大小 / MB | TPOT / ms | total / ms | RAM mean / MB | Power mean / W |
| ------------ | --------: | --------: | ---------: | ------------: | -------------: |
| qwen05b_q8_0 |    644.41 |    9.1600 |  1213.6127 |     4557.7121 |        12.0985 |
| qwen15b_q8_0 |   1806.77 |   30.6887 |  3975.1987 |     5016.9630 |        14.5757 |

模型从 0.5B 扩大到 1.5B 后：

```text
TPOT: 30.6887 / 9.1600 ≈ 3.35x
total_ms: 3975.1987 / 1213.6127 ≈ 3.28x
```

在 Q8_0 量化下，模型规模扩大带来的 latency 增长更加明显。

### 10.3 小结

模型规模是影响端侧 LLM decode latency 的主要因素之一。对于 Jetson Orin Nano：

```text
0.5B 模型适合作为低延迟 baseline；
1.5B 模型仍可运行，但 TPOT 和功耗明显上升；
1.5B Q8_0 是当前测试矩阵中资源压力最大的配置。
```

---

## 11. GPU 利用率分析

在 `n_predict=128` 下：

| 模型             | GPU mean / % | GPU max / % |
| -------------- | -----------: | ----------: |
| qwen05b_q4_k_m |      52.6508 |     96.3333 |
| qwen05b_q8_0   |      49.7727 |     95.0000 |
| qwen15b_q4_k_m |      68.5814 |     99.0000 |
| qwen15b_q8_0   |      69.0679 |     99.0000 |

可以看到：

1. 所有模型的 GPU 峰值利用率都接近或超过 95%；
2. 1.5B 模型的 GPU 平均利用率明显高于 0.5B 模型；
3. 生成长度越长，decode 阶段在 profiling window 中占比越高，因此 GPU 平均利用率越高；
4. 1.5B 模型使 GPU 负载更持续，profiling window 内 GPU 活跃时间更长。

这说明当前 Runtime 已经能够有效触发 Jetson Orin Nano 的 GPU 计算能力。

---

## 12. RAM 占用分析

在 `n_predict=128` 下：

| 模型             | RAM mean / MB |
| -------------- | ------------: |
| qwen05b_q4_k_m |     4489.5238 |
| qwen05b_q8_0   |     4557.7121 |
| qwen15b_q4_k_m |     4772.5814 |
| qwen15b_q8_0   |     5016.9630 |

趋势如下：

```text
模型规模越大，RAM 占用越高；
同规模下，Q8_0 RAM 占用高于 Q4_K_M；
1.5B Q8_0 是当前 RAM 压力最大的模型。
```

但需要注意，当前 `n_ctx=2048` 固定，因此 KV cache 预分配规模基本固定。如果后续增加 `n_ctx`，RAM 占用会进一步上升。

后续可以专门做 context length scaling：

```text
n_ctx = 1024 / 2048 / 4096 / 8192
```

用于分析 KV cache 对内存的影响。

---

## 13. 功耗与温度分析

### 13.1 平均功耗

在 `n_predict=128` 下：

| 模型             | Power mean / W |
| -------------- | -------------: |
| qwen05b_q4_k_m |        11.5407 |
| qwen05b_q8_0   |        12.0985 |
| qwen15b_q4_k_m |        14.3403 |
| qwen15b_q8_0   |        14.5757 |

趋势如下：

```text
0.5B 模型平均功耗约 11.5~12.1W；
1.5B 模型平均功耗约 14.3~14.6W；
模型规模扩大后，平均功耗明显上升。
```

### 13.2 GPU 温度

在 `n_predict=128` 下：

| 模型             | GPU temp mean / ℃ |
| -------------- | ----------------: |
| qwen05b_q4_k_m |           52.8945 |
| qwen05b_q8_0   |           53.9996 |
| qwen15b_q4_k_m |           56.1286 |
| qwen15b_q8_0   |           57.4912 |

短时间测试中没有观察到明显 thermal throttling，但 1.5B Q8_0 的温度最高。后续需要进行长时间连续生成测试，观察温度、频率和功耗是否稳定。

---

## 14. Pareto 结论

### 14.1 当前最优低延迟配置

```text
qwen05b_q8_0
```

在当前测试中，0.5B Q8_0 的 TPOT 最低：

```text
n128 TPOT ≈ 9.16 ms/token
```

但它的文件大小和功耗略高于 0.5B Q4_K_M。

### 14.2 当前最优资源效率配置

```text
qwen05b_q4_k_m
```

0.5B Q4_K_M 文件最小、功耗较低、TPOT 仍保持在约 9.37 ms/token，是较好的端侧 baseline。

### 14.3 当前推荐 1.5B 配置

```text
qwen15b_q4_k_m
```

在 1.5B 规模下，Q4_K_M 明显优于 Q8_0。Q8_0 文件更大、RAM 更高、温度更高，且 TPOT 明显更慢。

### 14.4 当前压力最大配置

```text
qwen15b_q8_0
```

该模型文件大小约 1.8GB，n128 下 TPOT 约 30.69 ms/token，平均功耗约 14.58W，GPU 平均温度约 57.49℃，是当前实验矩阵中资源压力最大的 case。

---

## 15. 当前实验局限

### 15.1 Profiling window 是进程级窗口

当前硬件 profiling 统计窗口包括模型加载、context 创建、tokenize、prefill、decode 和 JSON 写出，不是严格 decode-only window。

因此：

```text
gpu_util_mean / power_mean 不能直接解释为纯 decode 阶段平均值。
```

后续可以在 Runtime 内部增加阶段级 epoch timestamp：

```text
load_start_epoch_ms
load_end_epoch_ms
generate_start_epoch_ms
prefill_start_epoch_ms
decode_start_epoch_ms
generate_end_epoch_ms
```

然后把 tegrastats 样本划分为：

```text
load window
prefill window
decode window
```

### 15.2 当前只测试 batch size = 1

本实验主要关注单请求、batch size = 1 的端侧交互式推理。后续如果研究并发，需要引入：

* multi-prompt batching；
* continuous batching；
* 多请求队列；
* throughput-oriented benchmark。

### 15.3 当前只比较 Q4_K_M 和 Q8_0

当前本地模型矩阵包含 Q4_K_M 和 Q8_0。后续可以补充：

* Q5_K_M；
* Q6_K；
* FP16；
* 其他模型家族。

这样可以形成更完整的量化 Pareto 曲线。

### 15.4 当前没有评估回答质量

本实验只关注推理性能和资源占用，没有评估输出质量。不同量化格式对模型回答质量的影响需要单独设计任务集评估。

---

## 16. 阶段性结论

本阶段完成了 EdgeLLM RuntimeLab 的 Quantization Pareto Pipeline，并在 Jetson Orin Nano 上完成了 Qwen2.5-0.5B / Qwen2.5-1.5B 在 Q4_K_M / Q8_0 量化下的性能与资源对比。

主要结论如下：

1. 0.5B 模型在 Jetson Orin Nano 上可以实现约 9.1~9.4 ms/token 的 TPOT；
2. 1.5B Q4_K_M 的 n128 TPOT 约为 24.29 ms/token，约为 0.5B Q4_K_M 的 2.6 倍；
3. 1.5B Q8_0 的 n128 TPOT 约为 30.69 ms/token，是当前测试中最慢的配置；
4. 所有模型在 decode 阶段都可以将 GPU 峰值利用率推到约 95%~99%；
5. 模型规模扩大后，GPU 平均利用率、平均功耗和 GPU 温度均明显上升；
6. 1.5B Q8_0 是当前资源压力最大的模型，n128 下平均功耗约 14.58W，GPU 平均温度约 57.49℃；
7. 对于资源受限端侧设备，Q4_K_M 仍然是更稳妥的部署格式，尤其在 1.5B 模型上优势明显；
8. 对于 0.5B 小模型，Q8_0 在当前平台上 TPOT 略低，但文件更大、功耗略高，需要结合质量和资源约束选择。

---

## 17. 后续工作

后续建议继续推进以下方向：

| 方向                     | 目标                                   |
| ---------------------- | ------------------------------------ |
| Decode-only profiling  | 精确区分 load / prefill / decode 的硬件资源状态 |
| Context length scaling | 分析 `n_ctx` 对 KV cache 内存占用的影响        |
| Prompt Cache 实验        | 分析重复 prefix 下 TTFT 优化效果              |
| 长时间稳定性测试               | 观察温度、功耗、频率是否稳定                       |
| Q5/Q6/FP16 补充          | 构建更完整的量化 Pareto 曲线                   |
| 输出质量评估                 | 分析量化对回答质量的影响                         |
| 多请求实验                  | 探索 batching / queueing 对吞吐的影响        |

---

## 18. 可用于 README / 简历的表述

可以在 README 或简历中使用如下描述：

> 基于 llama.cpp C API 实现 Jetson Orin Nano 端侧 LLM Runtime，并构建 Runtime Benchmark + tegrastats Profiling Pipeline。系统支持 GGUF 模型加载、prefill/decode latency 统计、token-level JSONL 记录、多模型多量化自动 benchmark、GPU/RAM/功耗/温度采集与聚合分析。实测 Qwen2.5-0.5B Q4_K_M 在 n_predict=128 时 TPOT 约 9.37 ms/token，Qwen2.5-1.5B Q4_K_M 约 24.29 ms/token；1.5B Q8_0 文件大小约 1.8GB，TPOT 约 30.69 ms/token，是当前资源压力最大的配置。
