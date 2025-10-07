
cmake_minimum_required(VERSION 3.12)
project(performance_ops)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Optimization flags
if(CMAKE_BUILD_TYPE STREQUAL "Release")
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -O3 -march=native -ffast-math")
endif()

find_package(pybind11 REQUIRED)

pybind11_add_module(performance_ops 
    performance_ops.cpp
    python_bindings.cpp
)

# SIMD optimizations
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" OR CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    target_compile_options(performance_ops PRIVATE -mavx2 -mfma)
endif()

# ARM optimizations
if(CMAKE_SYSTEM_PROCESSOR MATCHES "arm" OR CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
    target_compile_options(performance_ops PRIVATE -mfpu=neon -mcpu=cortex-a72)
endif()

install(TARGETS performance_ops DESTINATION .)
