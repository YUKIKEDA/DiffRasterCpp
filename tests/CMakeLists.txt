# 第25章 テスト戦略: Google Test による単体・結合・CPU/GPU 一致テスト
# add_test により ctest で実行可能

find_package(GTest CONFIG REQUIRED)

# ── 共通設定マクロ ──
# テストターゲットに共通のインクルード・リンク・コンパイルオプションを適用する
macro(configure_test_target TARGET_NAME)
  target_include_directories(${TARGET_NAME} PRIVATE
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}
  )
  target_link_libraries(${TARGET_NAME} PRIVATE
    DiffRasterCppLib
    Eigen3::Eigen
    GTest::gtest_main
  )
  target_compile_definitions(${TARGET_NAME} PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
  )
  if(MSVC)
    target_compile_options(${TARGET_NAME} PRIVATE /utf-8 /EHsc)
  endif()
  if(WIN32)
    target_link_libraries(${TARGET_NAME} PRIVATE d3d12 dxgi)
  endif()
endmacro()

# ── 単体・結合テスト ──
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
configure_test_target(DiffRasterCppTests)

# 各 TEST/TEST_F を CTest に登録し、テストエクスプローラーで個別に表示・実行できるようにする
include(GoogleTest)
gtest_discover_tests(DiffRasterCppTests)

# ── パフォーマンスベンチマーク（別バイナリ） ──
# 大規模データで長時間かかるため通常テストとは分離。
# 実行: ctest -R Benchmark  または  ./DiffRasterCppBench
add_executable(DiffRasterCppBench
  test_benchmark.cpp
)
configure_test_target(DiffRasterCppBench)
gtest_discover_tests(DiffRasterCppBench)
