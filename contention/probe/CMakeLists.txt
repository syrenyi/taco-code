cmake_minimum_required(VERSION 3.10)
project(mem_con_probe CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(OpenMP REQUIRED)

add_executable(probe main.cpp contention_generator.cpp precise_sleep.cpp)
target_compile_options(probe PRIVATE -Ofast -march=native -mtune=native)
target_link_libraries(probe PRIVATE OpenMP::OpenMP_CXX)
