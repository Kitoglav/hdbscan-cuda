cmake_minimum_required(VERSION 3.24)
project(image_hdbscan VERSION 0.1.0 LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
find_package(CUDAToolkit 12.0 REQUIRED)
find_package(Threads REQUIRED)

add_executable(image-hdbscan
    src/main.cpp
    src/io.cpp
    src/image_codec.cpp
    src/hierarchy.cpp
    src/linkage.cpp
    src/spatial_tree.cpp
    src/gpu.cu
    src/pandora.cu
)
target_include_directories(image-hdbscan PRIVATE include)
target_include_directories(image-hdbscan SYSTEM PRIVATE third_party/stb)
if(CMAKE_CUDA_RUNTIME_LIBRARY STREQUAL "Static")
    target_link_libraries(image-hdbscan PRIVATE CUDA::cudart_static Threads::Threads)
else()
    target_link_libraries(image-hdbscan PRIVATE CUDA::cudart Threads::Threads)
endif()
target_compile_options(image-hdbscan PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,Clang>>:-Wall;-Wextra;-Wpedantic>
)
if(MSVC)
    target_compile_options(image-hdbscan PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
endif()
install(TARGETS image-hdbscan RUNTIME DESTINATION bin)
