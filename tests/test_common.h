/**
 * @file test_common.h
 * @brief テスト用の共通定数・ヘルパ（第25章 テスト戦略）
 *
 * Google Test を利用。浮動小数点比較の許容誤差など、テスト間で共有する定数を定義する。
 */
#pragma once

#include <cmath>

namespace diffrast_test
{
  constexpr float kEps = 1e-5f;
  constexpr float kGeometryTolerance = 1e-5f;
  constexpr float kFrameTolerance = 1e-5f;
  /** 第25章 T-match-004: vertex_grad の CPU vs GPU 絶対誤差 */
  constexpr float kVertexGradTolerance = 1e-4f;
}
