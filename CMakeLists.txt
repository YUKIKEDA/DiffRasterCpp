cmake_minimum_required(VERSION 3.16)
project(DiffRasterCpp LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)

find_package(Eigen3 CONFIG REQUIRED)
find_package(directx-dxc CONFIG REQUIRED)

# ライブラリ: メインアプリとテストの両方でリンク
add_library(DiffRasterCppLib STATIC
  src/math_util.cpp
  src/rasterizer_cpu.cpp
  src/rasterizer_d3d12.cpp
  src/antialias_cpu.cpp
  src/antialias_d3d12.cpp
  src/pipeline_d3d12.cpp
  src/optim_d3d12.cpp
)
target_include_directories(DiffRasterCppLib PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(DiffRasterCppLib PUBLIC Eigen3::Eigen)
if(WIN32)
  target_link_libraries(DiffRasterCppLib PUBLIC d3d12 dxgi)
endif()
if(MSVC)
  target_compile_options(DiffRasterCppLib PRIVATE /utf-8 /EHsc)
endif()

add_executable(DiffRasterCpp src/main.cpp)
target_include_directories(DiffRasterCpp PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(DiffRasterCpp PRIVATE
  DiffRasterCppLib
  Microsoft::DirectXShaderCompiler
)
if(MSVC)
  target_compile_options(DiffRasterCpp PRIVATE /utf-8 /EHsc)
endif()

# テスト（第25章）
enable_testing()
add_subdirectory(tests)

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
  add_custom_command(
    OUTPUT ${SHADER_OUT_DIR}/antialias_fwd.cso
    COMMAND ${DXC_EXE} -T cs_6_0 -E main -Fo ${SHADER_OUT_DIR}/antialias_fwd.cso ${CMAKE_CURRENT_SOURCE_DIR}/shaders/antialias_fwd.hlsl
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/antialias_fwd.hlsl
    COMMENT "Compiling antialias_fwd.hlsl"
  )
  add_custom_command(
    OUTPUT ${SHADER_OUT_DIR}/antialias_bwd.cso
    COMMAND ${DXC_EXE} -T cs_6_0 -E main -Fo ${SHADER_OUT_DIR}/antialias_bwd.cso ${CMAKE_CURRENT_SOURCE_DIR}/shaders/antialias_bwd.hlsl
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/antialias_bwd.hlsl
    COMMENT "Compiling antialias_bwd.hlsl"
  )
  add_custom_command(
    OUTPUT ${SHADER_OUT_DIR}/aa_merge_fwd.cso
    COMMAND ${DXC_EXE} -T cs_6_0 -E main -Fo ${SHADER_OUT_DIR}/aa_merge_fwd.cso ${CMAKE_CURRENT_SOURCE_DIR}/shaders/aa_merge_fwd.hlsl
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/aa_merge_fwd.hlsl
    COMMENT "Compiling aa_merge_fwd.hlsl"
  )
  add_custom_command(
    OUTPUT ${SHADER_OUT_DIR}/aa_merge_bwd.cso
    COMMAND ${DXC_EXE} -T cs_6_0 -E main -Fo ${SHADER_OUT_DIR}/aa_merge_bwd.cso ${CMAKE_CURRENT_SOURCE_DIR}/shaders/aa_merge_bwd.hlsl
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/aa_merge_bwd.hlsl
    COMMENT "Compiling aa_merge_bwd.hlsl"
  )
  add_custom_command(
    OUTPUT ${SHADER_OUT_DIR}/loss_mse.cso
    COMMAND ${DXC_EXE} -T cs_6_0 -E main -Fo ${SHADER_OUT_DIR}/loss_mse.cso ${CMAKE_CURRENT_SOURCE_DIR}/shaders/loss_mse.hlsl
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/loss_mse.hlsl
    COMMENT "Compiling loss_mse.hlsl"
  )
  add_custom_command(
    OUTPUT ${SHADER_OUT_DIR}/vertex_update.cso
    COMMAND ${DXC_EXE} -T cs_6_0 -E main -Fo ${SHADER_OUT_DIR}/vertex_update.cso ${CMAKE_CURRENT_SOURCE_DIR}/shaders/vertex_update.hlsl
    DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/shaders/vertex_update.hlsl
    COMMENT "Compiling vertex_update.hlsl"
  )
  add_custom_target(shaders ALL DEPENDS
    ${SHADER_OUT_DIR}/rasterize.cso
    ${SHADER_OUT_DIR}/gradient.cso
    ${SHADER_OUT_DIR}/antialias_fwd.cso
    ${SHADER_OUT_DIR}/antialias_bwd.cso
    ${SHADER_OUT_DIR}/aa_merge_fwd.cso
    ${SHADER_OUT_DIR}/aa_merge_bwd.cso
    ${SHADER_OUT_DIR}/loss_mse.cso
    ${SHADER_OUT_DIR}/vertex_update.cso
  )
  add_dependencies(DiffRasterCpp shaders)
  if(TARGET DiffRasterCppTests)
    add_dependencies(DiffRasterCppTests shaders)
  endif()
  if(TARGET DiffRasterCppBench)
    add_dependencies(DiffRasterCppBench shaders)
  endif()
endif()
