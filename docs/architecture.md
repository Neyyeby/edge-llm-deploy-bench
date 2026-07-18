# 块前缀缓存架构

## 系统概览

数据平面持有一个模型、一个统一 KV Context、若干常驻 Cache Sequence 和一个
Worker Sequence。逻辑块用于标识可复用前缀范围，并不是物理 KV Page。

```mermaid
flowchart LR
  Req[请求前缀与 Query] --> Plan[规范化分块计划]
  Plan --> Lookup[最长块前缀查找]
  Lookup --> Manager[PrefixCacheManager]
  Manager --> Index[Block Hash Chain 索引]
  Manager --> Policy[LRU、Admission 与 Eviction]
  Lookup --> Copy[限定范围的 seq_copy]
  Copy --> Worker[Worker Sequence]
  Plan --> Suffix[未命中后缀预填充]
  Suffix --> Worker
  Worker --> Query[Query Eval 与 Greedy Decode]
  Worker --> Promote[Promotion 或 Rollback]
  Promote --> Manager
```

## 块标识与查找

只有 `floor(prefix_tokens / block_size)` 个完整块参与索引。链式 Hash 包含
namespace、block size、parent hash、Token ID 和 Token 数。Hash 命中后还会执行
精确 Token 校验。

```mermaid
flowchart TD
  P[输入前缀] --> Split[拆分完整块与 Remainder]
  Split --> H1[使用 Namespace 计算第一个块 Hash]
  H1 --> H2[使用 Parent Hash 计算第二个块]
  H2 --> HN[继续构建 Hash Chain]
  HN --> Probe[从最深候选开始探测]
  Probe --> Verify{存储 Token 是否一致}
  Verify -- 否 --> Shorter[尝试更短的完整块前缀]
  Shorter --> Probe
  Verify -- 是 --> Match[最长已校验块匹配]
  Probe -- 无候选 --> Miss[完全未命中]
```

短于一个块的前缀始终是未缓存 Miss。Remainder 会被计算，但不会独立形成可复用块。

## Full、Partial 与 Miss 路径

- Full Hit：复制完整常驻前缀，然后计算 Query。
- Partial Hit：只复制已校验的完整块范围，以规范化位置计算未命中后缀，再将完成的
  Entry 提升为常驻状态。
- Miss：计算完整规范化前缀；前缀至少包含一个可缓存块且满足策略与预算时才 Admission。

```mermaid
sequenceDiagram
  participant R as 请求
  participant I as Block Index
  participant C as 常驻 Cache Sequence
  participant W as Worker Sequence
  participant M as Cache Manager
  R->>I: 查找最长已校验块前缀
  I-->>R: Partial Hit，匹配 K 个块
  R->>C: 保护 Source Sequence
  C->>W: seq_copy [0, K × B)
  R->>W: 预填充未命中后缀
  R->>W: Query Eval 与 Decode
  R->>M: 提升 Worker Target
  M-->>R: Commit 或 Rollback Metadata
```

## Cache Entry 生命周期

Admission 在修改前预留 Target Sequence。Partial Hit 使用的 Source Entry 不参与
Eviction。任何 Runtime 失败都会回滚 Target 并清理 Worker。

```mermaid
stateDiagram-v2
  [*] --> Candidate: 已校验请求前缀
  Candidate --> Bypassed: 不含完整块
  Candidate --> Rejected: Admission 或预算拒绝
  Candidate --> Reserved: 预留 Target Seq
  Reserved --> Building: Copy 与后缀 Prefill
  Building --> Resident: Promotion 与 Commit
  Building --> RolledBack: Runtime 或验证失败
  Resident --> Touched: Cache Hit
  Touched --> Resident: 更新 LRU
  Resident --> Evicted: LRU 需要释放容量
  Bypassed --> [*]
  Rejected --> [*]
  RolledBack --> [*]
  Evicted --> [*]
```

## 所有权与 Sequence 布局

Cache Sequence ID 的范围由 `max_cache_entries` 限定，Worker 使用紧随其后的专用
ID。Promotion、Rollback、Source Protection、Token Occupancy 和 Worker Removal
均作为结构不变量验证。物理 CUDA KV 分配仍由 Runtime 控制，因此逻辑 Token 与
Position 相同的 Sequence 仍可能出现与布局相关的数值差异。

## 多模型评测平面

评测平面位于冻结的 Cache 数据平面之外。每个模型使用自身 tokenizer 生成专属文本
产物；隔离进程执行三条路径；只有通过 CUDA 与结构门禁的数据才参与联合汇总。

```mermaid
flowchart LR
  Templates[确定性技术模板] --> Calibrate[按模型执行 Tokenizer 校准]
  Calibrate --> Workloads[512、1024、2048 Workload]
  Workloads --> Pilot[每模型 CUDA Pilot]
  Pilot --> Compat[B64 Compatibility Smoke]
  Pilot --> Paths[Monolithic、Canonical、Cached]
  Compat --> Audit[正确性与 Offload 审计]
  Paths --> Audit
  Audit --> Aggregate[Model × Prefix × Reuse 汇总]
```

## 稳定性与 Churn 评测平面

Stage 5C 只在外围增加确定性 Stress Trace、请求级结构审计、RSS/tegrastats 采样和
趋势汇总。Hotset、Churn 与 3B Boundary 每个 Repeat 都使用新进程和空 Cache；
Stress Harness 不改变 Block Hash、查找、LRU、Admission、Eviction 或 Worker 生命周期。
