cmake_minimum_required(VERSION 3.21)
project(MINERAL LANGUAGES CXX)

find_package(PNG REQUIRED)
add_executable(mineral_navigate dense.cpp)
target_compile_features(mineral_navigate PRIVATE cxx_std_17)
target_link_libraries(mineral_navigate PRIVATE PNG::PNG psapi)

add_library(mineral_match SHARED matching.cpp)
target_compile_features(mineral_match PRIVATE cxx_std_17)

install(TARGETS mineral_navigate mineral_match RUNTIME DESTINATION .)
