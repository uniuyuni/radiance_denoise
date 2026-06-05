cmake_minimum_required(VERSION 3.20)
project(radiance_denoise_native
    VERSION 0.4.0
    DESCRIPTION "radiance_denoise native core (CPU/OpenMP + Metal GPU)"
    LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenMP)

if(APPLE)
    set(GPU_SRC src/metal.mm)
    set_source_files_properties(src/metal.mm PROPERTIES
        COMPILE_FLAGS "-x objective-c++ -fobjc-arc")
else()
    set(GPU_SRC src/metal_stub.cpp)
endif()

# ─── C/C++ core library (link this from a C++/C app; header: rdn/denoise.hpp) ───
add_library(rdn STATIC src/dispatch.cpp src/cpu.cpp ${GPU_SRC})
target_include_directories(rdn PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(rdn PRIVATE -O3)
if(APPLE)
    target_link_libraries(rdn PUBLIC "-framework Metal" "-framework Foundation")
endif()
if(OpenMP_CXX_FOUND)
    target_link_libraries(rdn PUBLIC OpenMP::OpenMP_CXX)
else()
    message(WARNING "OpenMP not found; CPU backend will be single-threaded")
endif()

# ─── Python extension (built only when pybind11 is available) ───
find_package(pybind11 CONFIG QUIET)
if(pybind11_FOUND)
    pybind11_add_module(_native bindings/module.cpp)
    target_link_libraries(_native PRIVATE rdn)
    # Drop the extension into the Python package so `from radiance_denoise import
    # _native` works with no install step.
    set_target_properties(_native PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/../radiance_denoise)
else()
    message(STATUS "pybind11 not found; building the C++ core only (no Python module)")
endif()
