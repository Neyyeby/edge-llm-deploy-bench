cmake_minimum_required(VERSION 3.16)
project(edge_llm_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(PROJECT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(LLAMA_CPP_ROOT "${PROJECT_ROOT}/third_party/llama.cpp" CACHE PATH
    "Path to a llama.cpp checkout built for this platform")
set(LLAMA_CPP_INCLUDE_DIR "${LLAMA_CPP_ROOT}/include")
set(LLAMA_CPP_GGML_INCLUDE_DIR "${LLAMA_CPP_ROOT}/ggml/include")
set(LLAMA_CPP_BIN_DIR "${LLAMA_CPP_ROOT}/build/bin")

if(NOT EXISTS "${LLAMA_CPP_INCLUDE_DIR}/llama.h")
    message(FATAL_ERROR "llama.cpp headers were not found at ${LLAMA_CPP_ROOT}. Run scripts/bootstrap_llama_cpp.sh or set -DLLAMA_CPP_ROOT=/path/to/llama.cpp.")
endif()
if(NOT EXISTS "${LLAMA_CPP_GGML_INCLUDE_DIR}")
    message(FATAL_ERROR "llama.cpp ggml headers were not found at ${LLAMA_CPP_GGML_INCLUDE_DIR}.")
endif()
if(NOT EXISTS "${LLAMA_CPP_BIN_DIR}")
    message(FATAL_ERROR "llama.cpp build/bin was not found at ${LLAMA_CPP_BIN_DIR}. Build llama.cpp first with scripts/bootstrap_llama_cpp.sh.")
endif()

enable_testing()

# ------------------------------------------------------------
# Common helper for llama.cpp linked executables
# ------------------------------------------------------------
function(link_llama_cpp TARGET_NAME)
    target_include_directories(${TARGET_NAME} PRIVATE
        ${LLAMA_CPP_INCLUDE_DIR}
        ${LLAMA_CPP_GGML_INCLUDE_DIR}
    )

    target_link_directories(${TARGET_NAME} PRIVATE
        ${LLAMA_CPP_BIN_DIR}
    )

    target_link_libraries(${TARGET_NAME} PRIVATE
        llama
        ggml
        ggml-base
        ggml-cpu
        ggml-cuda
        pthread
        dl
        m
    )

    set_target_properties(${TARGET_NAME} PROPERTIES
        BUILD_RPATH "${LLAMA_CPP_BIN_DIR}"
        INSTALL_RPATH "${LLAMA_CPP_BIN_DIR}"
    )
endfunction()

# ------------------------------------------------------------
# Main EdgeLLM Runtime executable
# ------------------------------------------------------------
add_executable(edge_llm_runtime
    benchmark/main.cpp
    llama_runtime/LlamaRuntime.cpp
)

target_include_directories(edge_llm_runtime PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/llama_runtime
)

link_llama_cpp(edge_llm_runtime)

# ------------------------------------------------------------
# Prompt Cache Benchmark executable
# ------------------------------------------------------------
add_executable(prompt_cache_bench
    prompt_cache_bench/main.cpp
)

link_llama_cpp(prompt_cache_bench)

# ------------------------------------------------------------
# KV Sequence Prefix Cache Benchmark executable
# ------------------------------------------------------------
add_executable(kv_sequence_cache_bench
    kv_sequence_cache_bench/main.cpp
)

link_llama_cpp(kv_sequence_cache_bench)

# ------------------------------------------------------------
# Prefix Cache Manager Benchmark executable
# ------------------------------------------------------------
add_executable(prefix_cache_manager_bench
    prefix_cache_manager_bench/main.cpp
    prefix_cache_manager_bench/common/config.cpp
    prefix_cache_manager_bench/benchmark/metrics.cpp
    prefix_cache_manager_bench/runtime/llama_runtime_adapter.cpp
    prefix_cache_manager_bench/runtime/sampler.cpp
    prefix_cache_manager_bench/cache/prefix_cache_manager.cpp
    prefix_cache_manager_bench/benchmark/workload_loader.cpp
    prefix_cache_manager_bench/benchmark/capacity_planner.cpp
    prefix_cache_manager_bench/benchmark/workload_runner.cpp
    prefix_cache_manager_bench/cache/block_prefix_index.cpp
    prefix_cache_manager_bench/benchmark/canonical_prefill_plan.cpp
    prefix_cache_manager_bench/benchmark/canonical_prefill_executor.cpp
    prefix_cache_manager_bench/benchmark/compatibility_metrics.cpp
)

target_include_directories(prefix_cache_manager_bench PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/prefix_cache_manager_bench/common
    ${CMAKE_CURRENT_SOURCE_DIR}/prefix_cache_manager_bench/benchmark
    ${CMAKE_CURRENT_SOURCE_DIR}/prefix_cache_manager_bench/runtime
    ${CMAKE_CURRENT_SOURCE_DIR}/prefix_cache_manager_bench/cache
)

link_llama_cpp(prefix_cache_manager_bench)

# ------------------------------------------------------------
# Deterministic Block Prefix Components Test (no model/runtime)
# ------------------------------------------------------------
add_executable(block_prefix_components_test
    prefix_cache_manager_bench/tests/block_prefix_components_test.cpp
    prefix_cache_manager_bench/cache/block_prefix_index.cpp
    prefix_cache_manager_bench/cache/prefix_cache_manager.cpp
    prefix_cache_manager_bench/benchmark/canonical_prefill_plan.cpp
)

target_include_directories(block_prefix_components_test PRIVATE
    ${LLAMA_CPP_INCLUDE_DIR}
    ${LLAMA_CPP_GGML_INCLUDE_DIR}
    ${CMAKE_CURRENT_SOURCE_DIR}/prefix_cache_manager_bench/common
    ${CMAKE_CURRENT_SOURCE_DIR}/prefix_cache_manager_bench/cache
    ${CMAKE_CURRENT_SOURCE_DIR}/prefix_cache_manager_bench/benchmark
)

add_test(NAME block_prefix_components_test COMMAND block_prefix_components_test)
