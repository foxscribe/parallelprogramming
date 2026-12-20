cmake_minimum_required(VERSION 3.31)
project(parallelprogramming)

set(CMAKE_CXX_STANDARD 23)

find_package(Catch2 3 REQUIRED)
include(CTest)
include(Catch)

add_subdirectory(lw1)
add_subdirectory(lw2)
add_subdirectory(lw3)
add_subdirectory(lw3.5)
add_subdirectory(lw4)
add_subdirectory(lw5)
add_subdirectory(lw6)