cmake_minimum_required(VERSION 3.16)
project(edge_llm_runtime LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_executable(edge_llm_runtime
    benchmark/main.cpp
    llama_runtime/LlamaRuntime.cpp
)

target_include_directories(edge_llm_runtime PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/common
    ${CMAKE_CURRENT_SOURCE_DIR}/llama_runtime
)
