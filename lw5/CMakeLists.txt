find_package(OpenMP)

add_executable(pi pi.cpp)
target_link_libraries(pi OpenMP::OpenMP_CXX m)

add_executable(prime prime.cpp)
target_link_libraries(prime OpenMP::OpenMP_CXX m)
