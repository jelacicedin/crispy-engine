cmake_minimum_required(VERSION 4.2)

# `import std` is still experimental in CMake; this key is specific to CMake 4.4
# and must be updated if CMake reports it as unknown after an upgrade.
set(CMAKE_EXPERIMENTAL_CXX_IMPORT_STD "d0edc3af-4c50-42ea-a356-e2862fe7a444")   # CMake 4.2
project(crispy_engine LANGUAGES CXX)
find_package(OpenMP REQUIRED) # For threading

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_MODULE_STD ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_subdirectory(common)
add_subdirectory(tensor)
add_subdirectory(ops)
add_subdirectory(tensor-loading)
add_subdirectory(gpt2)
add_subdirectory(tokenization)
add_subdirectory(inference)
add_subdirectory(apps/crispy)
add_subdirectory(apps/bench)

# Testing suite Google Test
include(FetchContent)
FetchContent_Declare(googletest
        URL https://github.com/google/googletest/releases/download/v1.17.0/googletest-1.17.0.tar.gz)
FetchContent_MakeAvailable(googletest)

enable_testing()
add_subdirectory(tests)