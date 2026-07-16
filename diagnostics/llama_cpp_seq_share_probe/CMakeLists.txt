cmake_minimum_required(VERSION 3.16)

project(
    llama_cpp_seq_share_probe
    LANGUAGES C CXX
)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Probe 使用独立构建目录，不进入主项目 build_runtime。
set(
    CMAKE_RUNTIME_OUTPUT_DIRECTORY
    "${CMAKE_BINARY_DIR}/bin"
)

# 只构建 Probe 需要的 llama.cpp library。
set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL OFF CACHE BOOL "" FORCE)

# Jetson CUDA 后端。
set(GGML_CUDA ON CACHE BOOL "" FORCE)

get_filename_component(
    EDGE_LLM_PROJECT_ROOT
    "${CMAKE_CURRENT_LIST_DIR}/../.."
    ABSOLUTE
)

set(
    LLAMA_CPP_SOURCE_DIR
    "${EDGE_LLM_PROJECT_ROOT}/third_party/llama.cpp"
)

if(NOT EXISTS "${LLAMA_CPP_SOURCE_DIR}/CMakeLists.txt")
    message(
        FATAL_ERROR
        "llama.cpp source not found: ${LLAMA_CPP_SOURCE_DIR}"
    )
endif()

add_subdirectory(
    "${LLAMA_CPP_SOURCE_DIR}"
    "${CMAKE_BINARY_DIR}/llama.cpp"
)

add_executable(
    llama_cpp_seq_share_probe
    main.cpp
)

target_compile_features(
    llama_cpp_seq_share_probe
    PRIVATE
    cxx_std_17
)

target_compile_options(
    llama_cpp_seq_share_probe
    PRIVATE
    -Wall
    -Wextra
    -Wpedantic
)

target_link_libraries(
    llama_cpp_seq_share_probe
    PRIVATE
    llama
)
