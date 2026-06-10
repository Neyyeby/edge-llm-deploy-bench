cmake_minimum_required(VERSION 3.16)
project(edge_llm_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(PROJECT_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/..")
set(LLAMA_CPP_ROOT "${PROJECT_ROOT}/third_party/llama.cpp")
set(LLAMA_CPP_INCLUDE_DIR "${LLAMA_CPP_ROOT}/include")
set(LLAMA_CPP_GGML_INCLUDE_DIR "${LLAMA_CPP_ROOT}/ggml/include")
set(LLAMA_CPP_BIN_DIR "${LLAMA_CPP_ROOT}/build/bin")

add_executable(edge_llm_runtime
    benchmark/main.cpp
    llama_runtime/LlamaRuntime.cpp
)

target_include_directories(edge_llm_runtime PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/llama_runtime
    ${LLAMA_CPP_INCLUDE_DIR}
    ${LLAMA_CPP_GGML_INCLUDE_DIR}
)

target_link_directories(edge_llm_runtime PRIVATE
    ${LLAMA_CPP_BIN_DIR}
)

target_link_libraries(edge_llm_runtime PRIVATE
    llama
    ggml
    ggml-base
    ggml-cpu
    ggml-cuda
    pthread
    dl
    m
)

set_target_properties(edge_llm_runtime PROPERTIES
    BUILD_RPATH "${LLAMA_CPP_BIN_DIR}"
    INSTALL_RPATH "${LLAMA_CPP_BIN_DIR}"
)