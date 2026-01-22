# Copyright 2024 QBlock Authors
# SPDX-License-Identifier: Apache-2.0
#
# CMake build configuration for QBlock sparse vector retrieval library.

cmake_minimum_required(VERSION 3.18)
project(QBlock VERSION 1.0.0 LANGUAGES CXX)

# C++ standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Options
option(USE_FLOAT "Use float for values instead of uint8" OFF)
option(ENABLE_DEBUG "Enable debug mode" OFF)
option(ENABLE_WEIGHTED_SCORING "Enable weighted scoring (WSCORE)" OFF)
option(USE_LUT "Enable per-term lookup tables" OFF)
option(ENABLE_GPROF "Enable gprof profiling" OFF)
option(ENABLE_EXE "Build standalone executable" OFF)

# Build type default
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# Compiler flags
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall")
set(CMAKE_CXX_FLAGS_RELEASE "-O3 -DNDEBUG")
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0")

if(ENABLE_GPROF)
    set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -pg")
    set(CMAKE_EXE_LINKER_FLAGS "${CMAKE_EXE_LINKER_FLAGS} -pg")
endif()

# SIMD detection
include(CheckCXXCompilerFlag)

# Check for AVX512
check_cxx_compiler_flag("-mavx512f" COMPILER_SUPPORTS_AVX512F)
if(COMPILER_SUPPORTS_AVX512F)
    execute_process(
        COMMAND bash -c "lscpu | grep -q avx512f && echo 1 || echo 0"
        OUTPUT_VARIABLE CPU_SUPPORTS_AVX512
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(CPU_SUPPORTS_AVX512 EQUAL 1)
        message(STATUS "AVX512F supported - enabling")
        add_compile_definitions(HAVE_AVX512)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx512f -mavx512bw -mavx512dq")
    endif()
endif()

# Check for AVX2
check_cxx_compiler_flag("-mavx2" COMPILER_SUPPORTS_AVX2)
if(COMPILER_SUPPORTS_AVX2)
    execute_process(
        COMMAND bash -c "lscpu | grep -q avx2 && echo 1 || echo 0"
        OUTPUT_VARIABLE CPU_SUPPORTS_AVX2
        OUTPUT_STRIP_TRAILING_WHITESPACE
    )
    if(CPU_SUPPORTS_AVX2 EQUAL 1)
        message(STATUS "AVX2 supported - enabling")
        add_compile_definitions(HAVE_AVX2)
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -mavx2 -mfma")
    endif()
endif()

# Check for NEON (ARM)
check_cxx_compiler_flag("-march=armv8-a+simd" COMPILER_SUPPORTS_NEON)
if(COMPILER_SUPPORTS_NEON)
    message(STATUS "NEON supported - enabling")
    add_compile_definitions(HAVE_NEON)
endif()

# Apply compile definitions based on options
if(USE_FLOAT)
    add_compile_definitions(USE_FLOAT)
    message(STATUS "USE_FLOAT enabled - using float for values")
endif()

if(ENABLE_DEBUG)
    add_compile_definitions(DEBUG)
    message(STATUS "ENABLE_DEBUG enabled")
endif()

if(ENABLE_WEIGHTED_SCORING)
    add_compile_definitions(ENABLE_WEIGHTED_SCORING)
    message(STATUS "ENABLE_WEIGHTED_SCORING enabled")
endif()

if(USE_LUT)
    add_compile_definitions(LUT)
    message(STATUS "USE_LUT enabled - per-term lookup tables")
endif()

# Source files
set(QBLOCK_SOURCES
    src/bitq_index.cpp
    src/csr_reader.cpp
    src/index_analyzer.cpp
    src/lut.cpp
    src/quant_map.cpp
    src/stop_timer_aggregator.cpp
)

set(QBLOCK_HEADERS
    src/bitq_index.h
    src/common.h
    src/csr_reader.h
    src/data_types.h
    src/distance.h
    src/in_mem_vector_storage.h
    src/index.h
    src/index_analyzer.h
    src/lut.h
    src/parallelization.h
    src/quant_map.h
    src/ranker.h
    src/stop_timer_aggregator.h
    src/thread_pool.h
    src/timer.h
    src/topk_optimized.h
    src/type_convert.h
    src/types.h
    src/vector_processor.h
)

# Static library
add_library(qblock_static STATIC ${QBLOCK_SOURCES})
target_include_directories(qblock_static PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
set_target_properties(qblock_static PROPERTIES OUTPUT_NAME qblock)

# Shared library
add_library(qblock_shared SHARED ${QBLOCK_SOURCES})
target_include_directories(qblock_shared PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
set_target_properties(qblock_shared PROPERTIES OUTPUT_NAME qblock)

# Threading
find_package(Threads REQUIRED)
target_link_libraries(qblock_static Threads::Threads)
target_link_libraries(qblock_shared Threads::Threads)

# Python bindings
find_package(Python3 COMPONENTS Interpreter Development)
if(Python3_FOUND)
    # Try to find pybind11
    execute_process(
        COMMAND ${Python3_EXECUTABLE} -c "import pybind11; print(pybind11.get_cmake_dir())"
        OUTPUT_VARIABLE PYBIND11_CMAKE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE PYBIND11_RESULT
    )

    if(PYBIND11_RESULT EQUAL 0 AND EXISTS "${PYBIND11_CMAKE_DIR}")
        list(APPEND CMAKE_PREFIX_PATH "${PYBIND11_CMAKE_DIR}")
        find_package(pybind11 CONFIG)

        if(pybind11_FOUND)
            message(STATUS "pybind11 found - building Python module")
            pybind11_add_module(qblock MODULE src/py_binding.cpp ${QBLOCK_SOURCES})
            target_include_directories(qblock PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
            target_link_libraries(qblock PRIVATE Threads::Threads)

            # Install Python module to site-packages
            execute_process(
                COMMAND ${Python3_EXECUTABLE} -c "import site; print(site.getsitepackages()[0])"
                OUTPUT_VARIABLE PYTHON_SITE_PACKAGES
                OUTPUT_STRIP_TRAILING_WHITESPACE
            )
            install(TARGETS qblock DESTINATION ${PYTHON_SITE_PACKAGES})
        else()
            message(WARNING "pybind11 not found - skipping Python bindings")
        endif()
    else()
        message(WARNING "pybind11 not installed - skipping Python bindings")
    endif()
else()
    message(WARNING "Python3 not found - skipping Python bindings")
endif()

# Standalone executable (optional)
if(ENABLE_EXE)
    add_executable(qblock_exe src/main.cpp)
    target_link_libraries(qblock_exe qblock_static Threads::Threads)
    set_target_properties(qblock_exe PROPERTIES OUTPUT_NAME qblock)
endif()

# Installation
install(TARGETS qblock_static qblock_shared
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
)
install(FILES ${QBLOCK_HEADERS} DESTINATION include/qblock)

# Print configuration summary
message(STATUS "")
message(STATUS "QBlock Configuration Summary:")
message(STATUS "  Build type: ${CMAKE_BUILD_TYPE}")
message(STATUS "  USE_FLOAT: ${USE_FLOAT}")
message(STATUS "  ENABLE_DEBUG: ${ENABLE_DEBUG}")
message(STATUS "  ENABLE_WEIGHTED_SCORING: ${ENABLE_WEIGHTED_SCORING}")
message(STATUS "  USE_LUT: ${USE_LUT}")
message(STATUS "  ENABLE_GPROF: ${ENABLE_GPROF}")
message(STATUS "  ENABLE_EXE: ${ENABLE_EXE}")
message(STATUS "")
