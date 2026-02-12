# 第25章 テスト戦略: Google Test による単体・結合・CPU/GPU 一致テスト
# add_test により ctest で実行可能

find_package(GTest CONFIG REQUIRED)

add_executable(DiffRasterCppTests
  test_math_util.cpp
  test_rasterizer_cpu.cpp
  test_rasterizer_d3d12.cpp
  test_cpu_gpu_match.cpp
  test_gradient_check.cpp
  test_edge_cases.cpp
  test_nvdiffrast_compare.cpp
  test_antialias_cpu.cpp
  test_antialias_d3d12.cpp
)
target_include_directories(DiffRasterCppTests PRIVATE
  ${CMAKE_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}
)
target_link_libraries(DiffRasterCppTests PRIVATE
  DiffRasterCppLib
  Eigen3::Eigen
  GTest::gtest_main
)
# PROJECT_SOURCE_DIR をコンパイル定義で渡す（test_nvdiffrast_compare.cpp のバイナリ出力パス用）
target_compile_definitions(DiffRasterCppTests PRIVATE
  PROJECT_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
if(MSVC)
  target_compile_options(DiffRasterCppTests PRIVATE /utf-8 /EHsc)
endif()
if(WIN32)
  target_link_libraries(DiffRasterCppTests PRIVATE d3d12 dxgi)
endif()

# 各 TEST/TEST_F を CTest に登録し、テストエクスプローラーで個別に表示・実行できるようにする
include(GoogleTest)
gtest_discover_tests(DiffRasterCppTests)
