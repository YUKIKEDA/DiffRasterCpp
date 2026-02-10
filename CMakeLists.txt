cmake_minimum_required(VERSION 3.16)
project(DiffRasterCpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)

find_package(Eigen3 CONFIG REQUIRED)
find_package(directx-dxc CONFIG REQUIRED)

add_executable(DiffRasterCpp
  src/main.cpp
  src/math_util.cpp
  src/rasterizer_cpu.cpp
  src/rasterizer_d3d12.cpp
)
target_include_directories(DiffRasterCpp PRIVATE
  ${CMAKE_SOURCE_DIR}/include
)
target_link_libraries(DiffRasterCpp PRIVATE
  Eigen3::Eigen
  Microsoft::DirectXShaderCompiler
)
if(MSVC)
  target_compile_options(DiffRasterCpp PRIVATE /utf-8 /EHsc)
endif()
if(WIN32)
  target_link_libraries(DiffRasterCpp PRIVATE d3d12 dxgi)
endif()

# HLSL → DXIL のオフラインコンパイル（第24章 24.5.2）
if(DEFINED DIRECTX_DXC_TOOL)
  set(DXC_EXE ${DIRECTX_DXC_TOOL})
endif()
if(NOT DXC_EXE)
  find_program(DXC_EXE NAMES dxc dxc.exe)
endif()
if(DXC_EXE)
  set(SHADER_OUT_DIR ${CMAKE_CURRENT_BINARY_DIR}/shaders)
  file(MAKE_DIRECTORY ${SHADER_OUT_DIR})
  add_custom_command(
    OUTPUT ${SHADER_OUT_DIR}/rasterize.cso
    COMMAND ${DXC_EXE} -T cs_6_0 -E main -Fo ${SHADER_OUT_DIR}/rasterize.cso ${CMAKE_CURRENT_SOURCE_DIR}/shaders/rasterize.hlsl
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/rasterize.hlsl
    COMMENT "Compiling rasterize.hlsl"
  )
  add_custom_command(
    OUTPUT ${SHADER_OUT_DIR}/gradient.cso
    COMMAND ${DXC_EXE} -T cs_6_0 -E main -Fo ${SHADER_OUT_DIR}/gradient.cso ${CMAKE_CURRENT_SOURCE_DIR}/shaders/gradient.hlsl
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/gradient.hlsl
    COMMENT "Compiling gradient.hlsl"
  )
  add_custom_target(shaders ALL DEPENDS ${SHADER_OUT_DIR}/rasterize.cso ${SHADER_OUT_DIR}/gradient.cso)
  add_dependencies(DiffRasterCpp shaders)
endif()
