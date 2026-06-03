# LLM 推理基础学习笔记

## 1. 本文档目标

本文档用于梳理本项目所需的 LLM 推理基础知识，帮助理解后续 Jetson 端侧 LLM 部署、量化、benchmark 和 profiling 的技术背景。

本文档重点关注 **推理部署**，而不是训练。核心目标是理解：

1. LLM 推理的基本数据流；
2. Decoder-only Transformer 的主要模块；
3. Prefill 和 Decode 阶段的区别；
4. KV Cache 的作用；
5. 为什么 LLM 推理通常是 memory-bound；
6. 为什么量化对端侧部署重要；
7. TTFT、TPOT、tok/s 等 benchmark 指标的含义；
8. 这些知识如何对应本项目的工程实现。

---

## 2. LLM 推理整体流程

大语言模型推理可以简化为：

```text
输入文本
  ↓
Tokenizer
  ↓
Token IDs
  ↓
Embedding
  ↓
多层 Transformer Decoder Block
  ↓
Logits
  ↓
Sampling / Decoding
  ↓
输出 token
  ↓
Detokenizer
  ↓
输出文本
```

例如输入：

```text
请解释什么是 KV Cache
```

会先被 tokenizer 切分成一串 token id：

```text
[1234, 5678, 910, ...]
```

模型并不是直接处理自然语言文本，而是处理 token id 对应的向量表示。

---

## 3. Tokenizer

### 3.1 Tokenizer 是什么

Tokenizer 的作用是把自然语言文本切分成模型能够处理的 token 序列。

文本：

```text
Jetson 上部署大模型
```

可能被切分为：

```text
["Jet", "son", " 上", "部署", "大", "模型"]
```

不同模型的 tokenizer 规则不同，因此同一句话在不同模型下可能得到不同 token 数。

### 3.2 Token 数为什么重要

LLM 推理的计算量和内存占用与 token 数密切相关。

主要影响包括：

1. prompt token 越长，Prefill 阶段计算量越大；
2. context length 越长，KV Cache 占用越大；
3. 输出 token 越多，Decode 阶段迭代次数越多；
4. token 数直接影响 TTFT、TPOT 和 tok/s。

因此 benchmark 时不能只记录文本长度，而应尽量记录 token 数。

---

## 4. Embedding

Tokenizer 输出 token id 后，模型会通过 embedding table 将 token id 转换为向量。

例如：

```text
token id: 1234
  ↓
embedding vector: [0.12, -0.03, 0.87, ...]
```

Embedding 层本质上是一个查表操作：

```text
embedding_matrix[token_id] -> hidden_state
```

如果模型 hidden size 是 2048，那么每个 token 会被转换成一个 2048 维向量。

---

## 5. Decoder-only Transformer

当前主流 LLM，例如 LLaMA、Qwen、Mistral 等，大多采用 **Decoder-only Transformer** 架构。

一个典型 Decoder-only Transformer 由多层 Transformer Decoder Block 组成，每一层通常包括：

```text
RMSNorm
  ↓
Self-Attention
  ↓
Residual Connection
  ↓
RMSNorm
  ↓
MLP / FFN
  ↓
Residual Connection
```

整体结构可以简化为：

```text
Input Embedding
  ↓
Decoder Block 1
  ↓
Decoder Block 2
  ↓
...
  ↓
Decoder Block N
  ↓
Final Norm
  ↓
LM Head
  ↓
Logits
```

---

## 6. RMSNorm

### 6.1 RMSNorm 是什么

RMSNorm 是一种归一化方法，很多现代 LLM 使用 RMSNorm 替代传统 LayerNorm。

它的作用是稳定每一层的输入分布，使模型推理更加稳定。

RMSNorm 的核心思想是使用向量的均方根进行归一化。

简化理解：

```text
输入 hidden state
  ↓
计算均方根 RMS
  ↓
归一化
  ↓
乘以可学习权重
```

### 6.2 为什么需要关注 RMSNorm

在部署角度，RMSNorm 是 Transformer Block 中的一个基础算子。虽然它的计算量不如矩阵乘大，但在推理引擎中依然需要高效实现。

在后续阅读 llama.cpp 或 TensorRT-LLM 时，会频繁看到 RMSNorm 相关实现。

---

## 7. RoPE

### 7.1 RoPE 是什么

RoPE，全称 Rotary Position Embedding，即旋转位置编码。

Transformer 本身并不知道 token 的顺序，因此需要位置编码告诉模型：

```text
第 1 个 token、第 2 个 token、第 3 个 token……
```

RoPE 的特点是将位置信息通过旋转变换作用到 Query 和 Key 向量上。

### 7.2 RoPE 在推理中的作用

在 Self-Attention 中，模型需要判断当前 token 和历史 token 的关系。RoPE 使模型能够感知 token 之间的相对位置关系。

对于长上下文推理，RoPE scaling、context length、KV Cache 都会影响模型行为和性能。

### 7.3 工程意义

在部署时，RoPE 相关逻辑通常出现在 Attention 计算之前：

```text
Q/K projection
  ↓
Apply RoPE to Q and K
  ↓
Attention score = QK^T
```

因此在阅读 LLM 推理源码时，看到 `rope`、`rotary`、`position embedding` 等关键词，需要知道它们和位置信息有关。

---

## 8. Self-Attention

### 8.1 Attention 的核心思想

Self-Attention 的作用是让当前 token 根据上下文中其他 token 的信息更新自身表示。

输入 hidden state 经过线性变换得到：

```text
Q = Query
K = Key
V = Value
```

Attention 的核心计算可以简化为：

```text
Attention(Q, K, V) = softmax(QK^T / sqrt(d)) V
```

其中：

* Q 用来表示“当前 token 想查询什么”；
* K 用来表示“历史 token 提供什么索引”；
* V 用来表示“历史 token 提供什么内容”；
* QK^T 计算当前 token 和历史 token 的相关性；
* softmax 得到 attention 权重；
* 加权求和 V 得到新的表示。

### 8.2 Causal Mask

LLM 是自回归生成模型，生成当前 token 时不能看到未来 token。

因此需要 causal mask，保证：

```text
第 t 个 token 只能看到第 1 到第 t 个 token
```

不能看到：

```text
第 t+1、t+2、... 个 token
```

### 8.3 Attention 的部署瓶颈

Attention 在 Prefill 和 Decode 阶段表现不同：

* Prefill 阶段：可以对整个 prompt 并行计算；
* Decode 阶段：每次只生成一个 token，需要不断访问历史 KV Cache。

在 Decode 阶段，计算量不一定最大，但需要频繁读取 KV Cache，因此容易受到内存带宽限制。

---

## 9. MLP / FFN / SwiGLU

### 9.1 MLP 是什么

Transformer Block 中除了 Attention，还有 MLP，也常称为 FFN。

MLP 的作用是对每个 token 的 hidden state 做非线性变换，提高模型表达能力。

典型结构：

```text
Linear
  ↓
Activation
  ↓
Linear
```

现代 LLM 中常见的是 SwiGLU 结构。

### 9.2 工程意义

MLP 部分通常包含大规模矩阵乘，因此是 LLM 推理中的主要计算来源之一。

在部署优化中，MLP 相关矩阵乘通常会受到：

* 权重量化；
* GEMM kernel；
* GPU 利用率；
* 内存带宽；
* batch size；
* token 数；

等因素影响。

---

## 10. LM Head 与 Logits

经过多层 Transformer 后，模型会通过 LM Head 将 hidden state 映射到词表大小的 logits。

如果词表大小是 150000，那么每个位置会输出一个长度为 150000 的向量。

```text
hidden state
  ↓
LM Head
  ↓
logits over vocabulary
```

logits 表示模型认为下一个 token 是每个词表 token 的可能性。

---

## 11. Sampling / Decoding

### 11.1 Sampling 是什么

得到 logits 后，需要选择下一个 token。常见策略包括：

1. greedy decoding；
2. temperature sampling；
3. top-k sampling；
4. top-p sampling。

### 11.2 Greedy Decoding

每次选择概率最高的 token。

优点：

* 稳定；
* 可复现；
* 速度快。

缺点：

* 输出可能单调；
* 创造性较弱。

### 11.3 Temperature

Temperature 控制随机性。

* temperature 越低，输出越确定；
* temperature 越高，输出越随机。

### 11.4 Top-k

只从概率最高的 k 个 token 中采样。

### 11.5 Top-p

也叫 nucleus sampling，从累计概率达到 p 的 token 集合中采样。

### 11.6 工程意义

benchmark 时，为了降低随机性，通常可以使用较稳定的 decoding 参数，例如：

```text
temperature = 0
or
temperature 较低
固定 prompt
固定输出长度
重复运行多次取平均
```

---

## 12. Prefill 阶段

### 12.1 Prefill 是什么

Prefill 阶段指模型处理输入 prompt 的阶段。

例如用户输入：

```text
请解释 Jetson 上部署大模型的主要瓶颈。
```

模型需要一次性处理这段 prompt 的所有 token，并为后续生成建立 KV Cache。

### 12.2 Prefill 的特点

Prefill 阶段特点：

1. 输入 token 数较多；
2. 可以并行计算；
3. 计算密集度较高；
4. GPU 利用率通常较高；
5. prompt 越长，Prefill 耗时越明显；
6. Prefill 结束后会生成 KV Cache。

### 12.3 Prefill 相关指标

常用指标：

* prompt tokens；
* prefill latency；
* prefill tok/s；
* TTFT。

TTFT 通常和 Prefill 强相关，因为模型必须先处理完 prompt，才能生成第一个 token。

---

## 13. Decode 阶段

### 13.1 Decode 是什么

Decode 阶段指模型自回归生成输出 token 的阶段。

LLM 每次生成一个 token：

```text
生成第 1 个 token
  ↓
把该 token 加入上下文
  ↓
生成第 2 个 token
  ↓
继续生成
```

### 13.2 Decode 的特点

Decode 阶段特点：

1. 每次只生成一个 token；
2. 每一步都需要访问历史 KV Cache；
3. 难以像 Prefill 那样充分并行；
4. 对内存带宽和 KV Cache 访问敏感；
5. 输出越长，Decode 总耗时越长；
6. batch size 和并发请求会影响 GPU 利用率。

### 13.3 Decode 相关指标

常用指标：

* output tokens；
* decode tok/s；
* TPOT；
* total latency。

TPOT 越低，说明每个输出 token 的生成延迟越低。

---

## 14. KV Cache

### 14.1 KV Cache 是什么

KV Cache 是 LLM 推理中的核心机制。

在 Attention 中，每一层都会计算 Key 和 Value。对于历史 token，这些 K/V 不需要每次重新计算，可以缓存起来。

KV Cache 存储的是：

```text
每一层 Transformer 中历史 token 对应的 Key / Value 张量
```

简化结构：

```text
Layer 1:
  K cache: [past_tokens, num_heads, head_dim]
  V cache: [past_tokens, num_heads, head_dim]

Layer 2:
  K cache
  V cache

...

Layer N:
  K cache
  V cache
```

### 14.2 为什么需要 KV Cache

如果没有 KV Cache，每生成一个新 token，都需要重新计算整个历史上下文的 K/V。

例如已经有 1000 个历史 token，再生成第 1001 个 token 时：

* 没有 KV Cache：重新计算前 1000 个 token；
* 有 KV Cache：只计算当前 token 的 Q/K/V，并读取历史 K/V。

因此 KV Cache 可以极大降低 Decode 阶段的重复计算。

### 14.3 KV Cache 的代价

KV Cache 虽然减少计算，但会增加内存占用。

KV Cache 大小与以下因素有关：

1. layer 数；
2. hidden size；
3. attention head 数；
4. head dim；
5. context length；
6. batch size；
7. KV cache dtype。

context length 越大，KV Cache 占用越大。

### 14.4 工程意义

在端侧设备上，KV Cache 是非常关键的资源压力来源。

Jetson Orin Nano 内存有限，因此需要关注：

1. context size 设置；
2. batch size 设置；
3. prompt length；
4. output length；
5. 模型参数规模；
6. KV Cache 数据类型；
7. 是否 OOM；
8. Decode 阶段是否受内存带宽限制。

---

## 15. 为什么 LLM 推理常常是 memory-bound

### 15.1 Compute-bound 与 memory-bound

一个任务可能主要受两种因素限制：

| 类型          | 含义                                 |
| ------------- | ------------------------------------ |
| compute-bound | 主要瓶颈是计算能力，例如 FLOPS 不够  |
| memory-bound  | 主要瓶颈是内存访问速度，例如带宽不够 |

YOLO / CNN 推理常常更偏 compute-bound，尤其是卷积和矩阵计算较多。

LLM 推理，尤其是 Decode 阶段，经常更偏 memory-bound。

### 15.2 为什么 Decode 容易 memory-bound

Decode 阶段每次只生成一个 token，计算粒度小，但需要读取大量模型权重和历史 KV Cache。

核心问题是：

```text
每生成一个 token，都要读取大量权重和 KV Cache，但有效计算 batch 很小。
```

因此 GPU 计算单元可能没有完全吃满，反而在等待内存数据。

### 15.3 端侧设备上的影响

Jetson Orin Nano 的 GPU 算力、内存带宽和可用内存都有限，因此 LLM Decode 阶段可能出现：

1. GPU 利用率不稳定；
2. tok/s 较低；
3. 增大 context 后速度下降；
4. 低比特量化显著降低内存占用；
5. 模型越大，权重读取压力越明显；
6. CPU/GPU offload 策略影响性能。

---

## 16. LLM 量化

### 16.1 量化是什么

量化是把模型中的高精度权重转换为低精度表示。

例如：

```text
FP16 -> INT8
FP16 -> INT4
```

量化可以降低：

1. 模型文件大小；
2. 内存占用；
3. 权重读取带宽压力；
4. 部署成本。

### 16.2 常见量化格式

在 GGUF / llama.cpp 生态中，常见量化格式包括：

| 格式   | 大致特点                    |
| ------ | --------------------------- |
| F16    | 精度高，体积大，内存占用高  |
| Q8_0   | 接近原始精度，体积比 F16 小 |
| Q6_K   | 精度与压缩率折中            |
| Q5_K_M | 常见折中格式                |
| Q4_K_M | 端侧常用，压缩明显          |
| Q4_0   | 更激进，可能质量下降更明显  |

### 16.3 为什么量化适合端侧部署

端侧设备的限制包括：

1. 内存有限；
2. 显存有限；
3. 内存带宽有限；
4. 功耗有限；
5. 散热有限。

量化可以减小模型体积，使模型更容易在端侧运行。

### 16.4 为什么低比特量化不一定总是最快

低比特量化虽然减少了权重读取量，但不一定总是更快，原因包括：

1. 需要反量化开销；
2. kernel 实现不一定最优；
3. 小模型可能不是纯内存带宽瓶颈；
4. CPU/GPU 后端对不同量化格式支持不同；
5. 数据对齐和访存模式可能影响性能；
6. 量化格式越复杂，解码权重的开销可能越大。

因此本项目需要通过真实 benchmark 验证，而不是只根据理论判断。

---

## 17. CPU-only 与 GPU Offload

### 17.1 CPU-only

CPU-only 表示所有推理计算都在 CPU 上完成。

优点：

1. 部署简单；
2. 不依赖 CUDA；
3. 内存管理相对直接。

缺点：

1. 推理速度慢；
2. 长文本生成体验差；
3. 不适合较大模型。

### 17.2 GPU Offload

GPU offload 表示将部分或全部 Transformer 层放到 GPU 上执行。

在 llama.cpp 中，常见参数是：

```text
n-gpu-layers
```

它表示将多少层模型 offload 到 GPU。

### 17.3 GPU Offload 的工程问题

GPU offload 不一定总是线性加速，因为：

1. GPU 显存 / 统一内存有限；
2. CPU-GPU 数据调度存在开销；
3. 部分算子可能仍在 CPU；
4. 小模型可能 CPU 已经足够；
5. offload 层数过多可能 OOM；
6. 不同量化格式的 GPU kernel 性能不同。

因此本项目需要测试：

```text
n-gpu-layers = 0
n-gpu-layers = 16
n-gpu-layers = 32
n-gpu-layers = 99
```

并观察性能变化。

---

## 18. Benchmark 指标

### 18.1 TTFT

TTFT，全称 Time To First Token，表示从请求开始到生成第一个 token 的时间。

TTFT 主要受以下因素影响：

1. prompt 长度；
2. Prefill 阶段速度；
3. 模型大小；
4. 是否使用 GPU；
5. 后端初始化开销；
6. tokenizer 和调度开销。

用户体验上，TTFT 越低，模型响应越快。

### 18.2 TPOT

TPOT，全称 Time Per Output Token，表示平均每生成一个输出 token 的耗时。

TPOT 主要反映 Decode 阶段性能。

TPOT 越低，说明生成速度越快。

### 18.3 tok/s

tok/s 表示每秒处理或生成多少 token。

需要区分：

| 指标          | 含义                 |
| ------------- | -------------------- |
| prefill tok/s | 输入 prompt 处理速度 |
| decode tok/s  | 输出 token 生成速度  |
| overall tok/s | 整体平均速度         |

### 18.4 Peak Memory

Peak Memory 表示运行过程中的峰值内存占用。

端侧部署中，内存是关键指标，因为模型可能无法加载或运行中 OOM。

### 18.5 Power / Temperature

Jetson 是边缘设备，功耗和温度非常重要。

需要记录：

1. GPU 温度；
2. CPU 温度；
3. 总功耗；
4. 是否降频；
5. 长时间运行是否稳定。

---

## 19. Prompt Length 与 Context Length

### 19.1 Prompt Length

Prompt length 指输入 prompt 的 token 数。

prompt 越长：

1. Prefill 计算越多；
2. TTFT 越高；
3. KV Cache 初始占用越大。

### 19.2 Context Length

Context length 指模型一次推理最多能处理的上下文 token 数。

context length 越大：

1. KV Cache 可容纳更长历史；
2. 内存占用更高；
3. Decode 阶段访问 KV Cache 压力更大；
4. 端侧 OOM 风险更高。

### 19.3 本项目中的测试策略

本项目至少测试：

```text
短 prompt：128 tokens 左右
中等 prompt：512 tokens 左右
长 prompt：1024 tokens 左右
```

后续可扩展：

```text
context size = 512
context size = 1024
context size = 2048
context size = 4096
```

---

## 20. llama.cpp 在本项目中的角色

llama.cpp 在本项目中作为主线 runtime，主要承担：

1. GGUF 模型加载；
2. CPU-only 推理；
3. CUDA GPU offload；
4. llama-cli 单次推理；
5. llama-server 本地服务化；
6. llama-bench 性能测试；
7. 多种量化格式支持。

本项目不是直接复制 llama.cpp，也不是直接修改其主体代码。

本项目主要围绕 llama.cpp 做：

1. 构建封装；
2. 运行脚本；
3. 配置管理；
4. benchmark 自动化；
5. 日志解析；
6. profiling；
7. 报告生成；
8. 端侧部署分析。

---

## 21. Jetson Orin Nano 上的端侧部署关注点

Jetson Orin Nano 上部署 LLM，需要重点关注：

1. ARM64 架构；
2. JetPack / CUDA 版本；
3. llama.cpp CUDA backend 编译；
4. 系统内存占用；
5. GPU offload 层数；
6. 模型量化格式；
7. 温度与功耗；
8. 是否触发降频；
9. 是否需要 swap；
10. 长时间运行稳定性；
11. 依赖是否可复现；
12. benchmark 是否可信。

---

## 22. 与 YOLO TensorRT 项目的区别

| 维度     | YOLO TensorRT 项目         | EdgeLLM-DeployBench 项目                      |
| -------- | -------------------------- | --------------------------------------------- |
| 模型类型 | CNN / Object Detection     | Decoder-only LLM                              |
| 输入     | 图像 / 视频                | 文本 token                                    |
| 输出     | bounding boxes             | generated tokens                              |
| 推理方式 | 单次前向                   | 自回归生成                                    |
| 部署后端 | TensorRT Runtime           | llama.cpp / GGUF / CUDA backend               |
| 关键优化 | CUDA 预处理、NMS、pipeline | 量化、KV Cache、GPU offload、memory bandwidth |
| 指标     | FPS、latency               | TTFT、TPOT、tok/s、memory、power              |
| 工程重点 | 实时视频流                 | 端侧 LLM benchmark 与 profiling               |
| 面试价值 | 视觉端侧部署               | 大模型端侧部署 / AI Infra                     |

---

## 23. 与云端 LLM Serving 的区别

端侧 LLM 部署和云端 LLM serving 关注点不同。

| 维度     | 端侧 LLM                              | 云端 LLM Serving                           |
| -------- | ------------------------------------- | ------------------------------------------ |
| 设备     | Jetson / RK / 手机 / AI PC            | A100 / H100 / GPU 集群                     |
| 核心限制 | 内存、功耗、温度、算力有限            | 高并发、吞吐、调度、成本                   |
| 典型框架 | llama.cpp、MLC-LLM、TensorRT Edge-LLM | vLLM、TensorRT-LLM、TGI                    |
| 优化重点 | 量化、offload、模型压缩               | PagedAttention、Continuous Batching、TP/PP |
| 指标     | tok/s、功耗、温度、可部署性           | QPS、TTFT、TPOT、吞吐、SLA                 |
| 职业方向 | 端侧 AI Infra / SoC 部署              | 云端 AI Infra / LLM serving                |

本项目优先服务端侧岗位，但其中的 Prefill、Decode、KV Cache、量化、benchmark 方法，也为后续学习 vLLM / TensorRT-LLM 打基础。

---

## 24. 本项目需要掌握的核心问题

完成本文档学习后，需要能够回答：

1. LLM 推理的完整数据流是什么？
2. Tokenizer 的作用是什么？
3. Decoder-only Transformer 由哪些模块组成？
4. RMSNorm 的作用是什么？
5. RoPE 的作用是什么？
6. Self-Attention 中 Q/K/V 分别是什么？
7. causal mask 的作用是什么？
8. MLP / FFN 在 Transformer 中承担什么功能？
9. Prefill 和 Decode 的区别是什么？
10. KV Cache 存储什么？
11. KV Cache 为什么能加速 Decode？
12. KV Cache 为什么会增加内存占用？
13. 为什么 LLM Decode 阶段容易 memory-bound？
14. 为什么量化对端侧部署重要？
15. 为什么低比特量化不一定总是最快？
16. CPU-only 和 GPU offload 的区别是什么？
17. `n-gpu-layers` 的作用是什么？
18. TTFT、TPOT、tok/s 分别表示什么？
19. prompt length 和 context length 如何影响性能？
20. Jetson 上部署 LLM 的主要瓶颈可能有哪些？

---

## 25. 下一步学习任务

完成本文档后，进入下一阶段：

> **阶段 2：llama.cpp 编译与基础运行。**

下一阶段需要完成：

1. 编写 `scripts/env_check.sh`；
2. 检查 Jetson 环境；
3. 下载 / 克隆 llama.cpp；
4. 编写 `scripts/build_llama_cpp_cuda.sh`；
5. 在 Jetson 上编译 llama.cpp CUDA backend；
6. 下载第一个小型 GGUF 模型；
7. 使用 llama-cli 跑通第一条推理；
8. 保存日志到 `outputs/logs/`；
9. 编写 `docs/02_llama_cpp_build_and_run.md`。

项目推进原则：

```text
先跑通
再记录
再评测
再分析
最后优化
```
