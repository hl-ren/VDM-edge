cmake_minimum_required(VERSION 3.15)
project(vdm_edge_native LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

add_library(vdm_edge_native STATIC
  native/src/vdm_edge.cpp
)
target_include_directories(vdm_edge_native PUBLIC
  native/include
)

add_executable(vdm_edge_benchmark
  native/examples/benchmark.cpp
)
target_link_libraries(vdm_edge_benchmark PRIVATE vdm_edge_native)

if(WIN32)
  add_executable(vdm_camera_vfw
    native/examples/camera_vfw.cpp
  )
  target_link_libraries(vdm_camera_vfw PRIVATE
    vdm_edge_native
    vfw32
    gdiplus
    ole32
    user32
    gdi32
  )
endif()
