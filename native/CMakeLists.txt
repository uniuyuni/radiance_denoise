cmake_minimum_required(VERSION 3.20)
project(radiance_denoise_native
    VERSION 0.4.0
    DESCRIPTION "radiance_denoise native core (CPU/OpenMP, GPU planned)"
    LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(pybind11 CONFIG REQUIRED)
find_package(OpenMP)

pybind11_add_module(_native
    src/dispatch.cpp
    src/cpu.cpp
    src/metal_stub.cpp
    bindings/module.cpp
)
target_include_directories(_native PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(_native PRIVATE -O3)

if(OpenMP_CXX_FOUND)
    target_link_libraries(_native PRIVATE OpenMP::OpenMP_CXX)
else()
    message(WARNING "OpenMP not found; building single-threaded")
endif()

# Drop the compiled extension straight into the Python package so
# `from radiance_denoise import _native` works without an install step.
set_target_properties(_native PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../radiance_denoise)
