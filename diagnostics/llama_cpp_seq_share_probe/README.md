# llama.cpp Sequence Sharing Correctness Probe

该目录用于独立验证 llama.cpp Unified KV 与 sequence sharing 的正确性。

## 与主 PrefixCacheManager 的关系

- 不注册到 cpp/CMakeLists.txt
- 不使用主项目 build_runtime
- 不修改 cpp/prefix_cache_manager_bench/main.cpp
- 使用独立 build 和 outputs 目录
- 删除整个 diagnostics/llama_cpp_seq_share_probe 不会影响主项目

## 测试路径

- R0：Target Prefix 一次性完整 Prefill
- R1：Target Prefix 在同一 Sequence 中分段 Prefill
- R2：Source 到 Target 的局部 Sequence Sharing
- R3：局部 Sharing 后再由 Target Sharing 到 Worker

## 后续运行

使用 run.sh 独立配置、编译和执行 Probe。
