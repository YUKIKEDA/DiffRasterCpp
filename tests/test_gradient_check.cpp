/**
 * @file test_gradient_check.cpp
 * @brief 第25章 25.1.1 数値勾配 vs 解析的勾配（T-grad-001, T-grad-002）
 *
 * 和損失 L = sum(R+G+B) に対して、数値微分と backward の結果を比較する。
 * スケルトン実装では解析的勾配が 0 のため失敗する。
 */
#include <gtest/gtest.h>
#include "test_common.h"
#include "test_data.h"
#include "rasterizer_cpu.h"
#include "types.h"
#include <cmath>
#include <vector>

using namespace diffrast;
using namespace diffrast_test;

static const int kWidth = 16;
static const int kHeight = 16;
static const float kEpsPerturb = 1e-5f;
static const float kTau = 1e-10f;
static const float kRelTol = 1e-2f;
static const float kAbsTol = 1e-6f;
// 位置勾配用の絶対許容誤差: sum(R+G+B) 損失で全頂点の R+G+B=1 の場合、
// 解析的位置勾配は正確に 0 だが、位置摂動で重心座標が変化し、
// float の 1/w 補間演算で w_interp が厳密に 1.0 にならないため、
// 数値勾配に O(ULP/eps) ≈ 1e-2 程度のアーティファクトが発生する。
static const float kAbsTolPosition = 2e-2f;

/** 和損失 L = sum over pixels (R+G+B)
 *  数値勾配の精度を保つため double で累積する。
 *  float で累積すると桁落ちにより中心差分の精度が低下する。
 */
static double sum_loss(const std::vector<FramePixel> &frame)
{
  double L = 0.0;
  for (const auto &p : frame)
    L += static_cast<double>(p.color[0]) + static_cast<double>(p.color[1]) + static_cast<double>(p.color[2]);
  return L;
}

/** 数値勾配（中心差分）と解析的勾配の最大相対誤差・絶対誤差をチェック（T-grad 合格基準） */
static void check_gradient_component(float grad_ana, float grad_num, float &max_rel_err, float &max_abs_err)
{
  float abs_err = std::fabs(grad_ana - grad_num);
  if (abs_err > max_abs_err)
    max_abs_err = abs_err;
  float denom = std::max(std::fabs(grad_num), kTau);
  float rel_err = abs_err / denom;
  if (rel_err > max_rel_err)
    max_rel_err = rel_err;
}

/** T-grad-001: minimal、和損失、全頂点の position 勾配が数値微分と一致 */
TEST(GradientCheck, T_grad_001_PositionGradient)
{
  std::vector<Vertex> vertices;
  std::vector<uint32_t> indices;
  make_minimal(vertices, indices);
  const size_t n_pixels = static_cast<size_t>(kWidth) * static_cast<size_t>(kHeight);
  std::vector<GeometryPixel> geometry(n_pixels);
  std::vector<FramePixel> frame(n_pixels);
  auto mvp = identity_mvp();

  rasterizer_cpu_forward(vertices, indices, mvp, kWidth, kHeight, geometry, frame);
  (void)sum_loss(frame); // L0 は直接は使用しない

  std::vector<float> dL_d_frame(n_pixels * 4, 1.f);
  std::vector<VertexGrad> vertex_grad(vertices.size(), VertexGrad{});
  rasterizer_cpu_backward(vertices, indices, mvp, geometry, frame, dL_d_frame, kWidth, kHeight, vertex_grad);

  float max_rel = 0.f;
  float max_abs = 0.f;
  for (size_t k = 0; k < vertices.size(); ++k)
  {
    for (int d = 0; d < 3; ++d)
    {
      float orig = vertices[k].position[d];
      vertices[k].position[d] = orig + kEpsPerturb;
      rasterizer_cpu_forward(vertices, indices, mvp, kWidth, kHeight, geometry, frame);
      double L_plus = sum_loss(frame);
      vertices[k].position[d] = orig - kEpsPerturb;
      rasterizer_cpu_forward(vertices, indices, mvp, kWidth, kHeight, geometry, frame);
      double L_minus = sum_loss(frame);
      vertices[k].position[d] = orig;

      float grad_num = static_cast<float>((L_plus - L_minus) / (2.0 * static_cast<double>(kEpsPerturb)));
      float grad_ana = vertex_grad[k].d_position[d];
      check_gradient_component(grad_ana, grad_num, max_rel, max_abs);
    }
  }
  if (max_abs > kAbsTolPosition)
    EXPECT_LE(max_rel, kRelTol) << "position gradient: max_rel=" << max_rel << " max_abs=" << max_abs;
  else
    EXPECT_LE(max_abs, kAbsTolPosition) << "position gradient (near zero): max_abs=" << max_abs;
}

/** T-grad-002: minimal、和損失、全頂点の color 勾配が数値微分と一致 */
TEST(GradientCheck, T_grad_002_ColorGradient)
{
  std::vector<Vertex> vertices;
  std::vector<uint32_t> indices;
  make_minimal(vertices, indices);
  const size_t n_pixels = static_cast<size_t>(kWidth) * static_cast<size_t>(kHeight);
  std::vector<GeometryPixel> geometry(n_pixels);
  std::vector<FramePixel> frame(n_pixels);
  auto mvp = identity_mvp();

  rasterizer_cpu_forward(vertices, indices, mvp, kWidth, kHeight, geometry, frame);
  std::vector<float> dL_d_frame(n_pixels * 4, 1.f);
  std::vector<VertexGrad> vertex_grad(vertices.size(), VertexGrad{});
  rasterizer_cpu_backward(vertices, indices, mvp, geometry, frame, dL_d_frame, kWidth, kHeight, vertex_grad);

  float max_rel = 0.f;
  float max_abs = 0.f;
  for (size_t k = 0; k < vertices.size(); ++k)
  {
    for (int c = 0; c < 3; ++c)
    {
      float orig = vertices[k].color[c];
      vertices[k].color[c] = orig + kEpsPerturb;
      rasterizer_cpu_forward(vertices, indices, mvp, kWidth, kHeight, geometry, frame);
      double L_plus = sum_loss(frame);
      vertices[k].color[c] = orig - kEpsPerturb;
      rasterizer_cpu_forward(vertices, indices, mvp, kWidth, kHeight, geometry, frame);
      double L_minus = sum_loss(frame);
      vertices[k].color[c] = orig;

      float grad_num = static_cast<float>((L_plus - L_minus) / (2.0 * static_cast<double>(kEpsPerturb)));
      float grad_ana = vertex_grad[k].d_color[c];
      check_gradient_component(grad_ana, grad_num, max_rel, max_abs);
    }
  }
  if (max_abs > kAbsTol)
    EXPECT_LE(max_rel, kRelTol) << "color gradient: max_rel=" << max_rel << " max_abs=" << max_abs;
  else
    EXPECT_LE(max_abs, kAbsTol) << "color gradient (near zero): max_abs=" << max_abs;
}
