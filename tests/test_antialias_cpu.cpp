/**
 * @file test_antialias_cpu.cpp
 * @brief シルエット勾配（アンチエイリアシング）の CPU テスト
 *
 * antialias_cpu_forward / backward の正確性を検証する。
 *   T-aa-001: フォワード — 内部ピクセルは変化しないこと
 *   T-aa-002: フォワード — シルエット境界ピクセルにブレンドが適用されること
 *   T-aa-003: バックワード — 数値勾配との一致（位置への勾配）
 *   T-aa-004: バックワード — 内部勾配 + シルエット勾配の統合フロー
 *   T-aa-005: 空入力でクラッシュしないこと
 */
#include <gtest/gtest.h>

#include "antialias_cpu.h"
#include "rasterizer_cpu.h"
#include "test_common.h"
#include "test_data.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>
#include <vector>

using namespace diffrast;
using namespace diffrast_test;

namespace
{

  /** 全ピクセルの色チャネルの和を損失として計算 */
  static float compute_sum_loss(std::span<const FramePixel> frame, int width, int height)
  {
    float loss = 0.f;
    const size_t n = static_cast<size_t>(width) * height;
    for (size_t i = 0; i < n; ++i)
      for (int c = 0; c < 3; ++c)
        loss += frame[i].color[c];
    return loss;
  }

  /** 和損失に対応する dL/d_frame を作成（全ピクセルの RGB = 1, A = 0） */
  static void fill_sum_loss_grad(std::vector<float> &dL, int width, int height)
  {
    dL.assign(static_cast<size_t>(width) * height * 4, 0.f);
    for (size_t i = 0; i < static_cast<size_t>(width) * height; ++i)
    {
      dL[4 * i + 0] = 1.f;
      dL[4 * i + 1] = 1.f;
      dL[4 * i + 2] = 1.f;
      dL[4 * i + 3] = 0.f;
    }
  }

  /**
   * @brief フォワード + アンチエイリアスのパイプラインを実行し、和損失を計算
   *
   * 数値勾配チェック用のヘルパ。頂点を受け取り、forward → antialias → 和損失を返す。
   */
  static float pipeline_sum_loss(
      std::span<const Vertex> vertices,
      std::span<const uint32_t> indices,
      std::span<const float, 16> mvp,
      int width, int height)
  {
    const size_t n = static_cast<size_t>(width) * height;
    std::vector<GeometryPixel> geometry(n);
    std::vector<FramePixel> frame(n);
    std::vector<FramePixel> aa_frame(n);

    rasterizer_cpu_forward(vertices, indices, mvp, width, height, geometry, frame);
    antialias_cpu_forward(geometry, frame, vertices, indices, mvp, width, height, aa_frame);
    return compute_sum_loss(aa_frame, width, height);
  }

} // namespace

// ── T-aa-001: 内部ピクセルは変化しない ──

TEST(Antialias, ForwardInteriorUnchanged)
{
  std::vector<Vertex> vertices;
  std::vector<uint32_t> indices;
  make_minimal(vertices, indices);
  const auto mvp = identity_mvp();
  constexpr int W = 32, H = 32;
  const size_t n = W * H;

  std::vector<GeometryPixel> geometry(n);
  std::vector<FramePixel> frame(n);
  std::vector<FramePixel> aa_frame(n);

  rasterizer_cpu_forward(vertices, indices, mvp, W, H, geometry, frame);
  antialias_cpu_forward(geometry, frame, vertices, indices, mvp, W, H, aa_frame);

  // 内部ピクセル = 全隣接ピクセルが同じ tri_id のピクセル
  int interior_count = 0;
  for (int py = 1; py < H - 1; ++py)
  {
    for (int px = 1; px < W - 1; ++px)
    {
      const size_t idx = static_cast<size_t>(py) * W + px;
      const uint32_t tid = geometry[idx].tri_id;
      // 4 近傍を確認
      bool all_same = true;
      all_same &= (geometry[idx - 1].tri_id == tid);
      all_same &= (geometry[idx + 1].tri_id == tid);
      all_same &= (geometry[idx - W].tri_id == tid);
      all_same &= (geometry[idx + W].tri_id == tid);
      if (!all_same)
        continue;

      // 内部ピクセルは元のフレームと一致するはず
      for (int c = 0; c < 3; ++c)
        EXPECT_NEAR(aa_frame[idx].color[c], frame[idx].color[c], kEps)
            << "Interior pixel (" << px << "," << py << ") channel " << c;
      ++interior_count;
    }
  }
  // 内部ピクセルが少なくとも 1 つ存在すること
  EXPECT_GT(interior_count, 0) << "No interior pixels found";
}

// ── T-aa-002: シルエット境界でブレンドが発生 ──

TEST(Antialias, ForwardSilhouetteBlended)
{
  std::vector<Vertex> vertices;
  std::vector<uint32_t> indices;
  make_minimal(vertices, indices);
  const auto mvp = identity_mvp();
  constexpr int W = 32, H = 32;
  const size_t n = W * H;

  std::vector<GeometryPixel> geometry(n);
  std::vector<FramePixel> frame(n);
  std::vector<FramePixel> aa_frame(n);

  rasterizer_cpu_forward(vertices, indices, mvp, W, H, geometry, frame);
  antialias_cpu_forward(geometry, frame, vertices, indices, mvp, W, H, aa_frame);

  // シルエットピクセル = 隣接で tri_id が異なるピクセル
  int silhouette_count = 0;
  int blended_count = 0;
  for (int py = 0; py < H; ++py)
  {
    for (int px = 0; px < W - 1; ++px)
    {
      const size_t idx_p = static_cast<size_t>(py) * W + px;
      const size_t idx_q = idx_p + 1;
      if (geometry[idx_p].tri_id != geometry[idx_q].tri_id)
      {
        ++silhouette_count;
        // 少なくとも片方のピクセルの色が変化していれば OK
        float diff = 0.f;
        for (int c = 0; c < 3; ++c)
        {
          diff += std::fabs(aa_frame[idx_p].color[c] - frame[idx_p].color[c]);
          diff += std::fabs(aa_frame[idx_q].color[c] - frame[idx_q].color[c]);
        }
        if (diff > 1e-6f)
          ++blended_count;
      }
    }
  }
  EXPECT_GT(silhouette_count, 0) << "No silhouette edges found";
  // 全シルエットペアでブレンドが発生する保証はないが、一部は発生するはず
  EXPECT_GT(blended_count, 0) << "No blending at silhouette edges";
}

// ── T-aa-003: 数値勾配との一致（シルエット勾配含む） ──

TEST(Antialias, BackwardNumericalGradientCheck)
{
  std::vector<Vertex> vertices;
  std::vector<uint32_t> indices;
  make_minimal(vertices, indices);
  const auto mvp = identity_mvp();
  constexpr int W = 16, H = 16;
  const size_t n = W * H;

  // 解析的勾配: forward → antialias_forward → backward パイプライン
  std::vector<GeometryPixel> geometry(n);
  std::vector<FramePixel> frame(n);
  std::vector<FramePixel> aa_frame(n);

  rasterizer_cpu_forward(vertices, indices, mvp, W, H, geometry, frame);
  antialias_cpu_forward(geometry, frame, vertices, indices, mvp, W, H, aa_frame);

  std::vector<float> dL_d_aa(n * 4), dL_d_frame(n * 4);
  fill_sum_loss_grad(dL_d_aa, W, H);

  // antialias backward → dL_d_frame + シルエット vertex_grad
  std::vector<VertexGrad> vg(vertices.size());
  std::memset(vg.data(), 0, vg.size() * sizeof(VertexGrad));
  antialias_cpu_backward(
      geometry, frame, vertices, indices, mvp,
      dL_d_aa, W, H, dL_d_frame, vg);

  // rasterizer backward → 内部 vertex_grad を加算
  rasterizer_cpu_backward(
      vertices, indices, mvp,
      geometry, frame, dL_d_frame, W, H, vg);

  // 数値勾配: 各頂点位置を ε 摂動して和損失の変化を測る
  constexpr float eps = 1e-4f;
  constexpr float tol_rel = 2e-2f;  // 相対誤差 2%
  constexpr float tol_abs = 5e-3f;  // 絶対誤差（シルエット付近の離散的な不連続性を許容）
  constexpr float tau = 1e-8f;

  const std::span<const float, 16> mvp_span{mvp};
  int checked = 0;

  for (size_t vi = 0; vi < vertices.size(); ++vi)
  {
    for (int d = 0; d < 3; ++d)
    {
      // +ε
      std::vector<Vertex> vp = vertices;
      vp[vi].position[d] += eps;
      const float Lp = pipeline_sum_loss(vp, indices, mvp_span, W, H);

      // -ε
      std::vector<Vertex> vm = vertices;
      vm[vi].position[d] -= eps;
      const float Lm = pipeline_sum_loss(vm, indices, mvp_span, W, H);

      const float num_grad = (Lp - Lm) / (2.f * eps);
      const float ana_grad = vg[vi].d_position[d];
      const float abs_err = std::fabs(ana_grad - num_grad);
      const float denom = std::max(std::fabs(num_grad), tau);

      // 絶対誤差が小さければ OK（勾配がほぼゼロの場合を許容）
      // それ以外は相対誤差で判定
      if (abs_err < tol_abs)
      {
        // pass — 絶対誤差が十分小さい
      }
      else if (std::fabs(num_grad) > tau)
      {
        EXPECT_LT(abs_err / denom, tol_rel)
            << "Vertex " << vi << " dim " << d
            << " ana=" << ana_grad << " num=" << num_grad;
      }
      else
      {
        EXPECT_LT(abs_err, tol_abs)
            << "Vertex " << vi << " dim " << d
            << " ana=" << ana_grad << " num=" << num_grad;
      }
      ++checked;
    }
  }
  EXPECT_GT(checked, 0);
}

// ── T-aa-004: 統合パイプライン（two_triangles） ──

TEST(Antialias, BackwardTwoTrianglesIntegration)
{
  std::vector<Vertex> vertices;
  std::vector<uint32_t> indices;
  make_two_triangles(vertices, indices);
  const auto mvp = identity_mvp();
  constexpr int W = 16, H = 16;
  const size_t n = W * H;

  std::vector<GeometryPixel> geometry(n);
  std::vector<FramePixel> frame(n);
  std::vector<FramePixel> aa_frame(n);

  rasterizer_cpu_forward(vertices, indices, mvp, W, H, geometry, frame);
  antialias_cpu_forward(geometry, frame, vertices, indices, mvp, W, H, aa_frame);

  std::vector<float> dL_d_aa(n * 4), dL_d_frame(n * 4);
  fill_sum_loss_grad(dL_d_aa, W, H);

  std::vector<VertexGrad> vg(vertices.size());
  std::memset(vg.data(), 0, vg.size() * sizeof(VertexGrad));
  antialias_cpu_backward(
      geometry, frame, vertices, indices, mvp,
      dL_d_aa, W, H, dL_d_frame, vg);
  rasterizer_cpu_backward(
      vertices, indices, mvp,
      geometry, frame, dL_d_frame, W, H, vg);

  // 勾配が NaN/Inf でないこと
  for (size_t vi = 0; vi < vertices.size(); ++vi)
  {
    for (int d = 0; d < 3; ++d)
    {
      EXPECT_FALSE(std::isnan(vg[vi].d_position[d]))
          << "NaN at vertex " << vi << " dim " << d;
      EXPECT_FALSE(std::isinf(vg[vi].d_position[d]))
          << "Inf at vertex " << vi << " dim " << d;
    }
  }

  // 数値勾配チェック（two_triangles）
  constexpr float eps = 1e-4f;
  constexpr float tol_rel = 5e-2f;  // 相対誤差 5%
  constexpr float tol_abs = 1e-2f;  // 絶対誤差（シルエットの離散性を許容）
  constexpr float tau = 1e-8f;

  const std::span<const float, 16> mvp_span{mvp};

  for (size_t vi = 0; vi < vertices.size(); ++vi)
  {
    for (int d = 0; d < 3; ++d)
    {
      std::vector<Vertex> vp = vertices;
      vp[vi].position[d] += eps;
      const float Lp = pipeline_sum_loss(vp, indices, mvp_span, W, H);

      std::vector<Vertex> vm = vertices;
      vm[vi].position[d] -= eps;
      const float Lm = pipeline_sum_loss(vm, indices, mvp_span, W, H);

      const float num_grad = (Lp - Lm) / (2.f * eps);
      const float ana_grad = vg[vi].d_position[d];
      const float abs_err = std::fabs(ana_grad - num_grad);
      const float denom = std::max(std::fabs(num_grad), tau);

      // 絶対誤差が小さければ OK（勾配がほぼゼロの場合を許容）
      if (abs_err < tol_abs)
      {
        // pass
      }
      else if (std::fabs(num_grad) > tau)
      {
        EXPECT_LT(abs_err / denom, tol_rel)
            << "Vertex " << vi << " dim " << d
            << " ana=" << ana_grad << " num=" << num_grad;
      }
      else
      {
        EXPECT_LT(abs_err, tol_abs)
            << "Vertex " << vi << " dim " << d
            << " ana=" << ana_grad << " num=" << num_grad;
      }
    }
  }
}

// ── T-aa-005: 空入力でクラッシュしないこと ──

TEST(Antialias, EmptyInput)
{
  constexpr int W = 4, H = 4;
  const size_t n = W * H;
  const auto mvp = identity_mvp();

  std::vector<GeometryPixel> geometry(n, {0.f, 0.f, 1.f, 0});
  std::vector<FramePixel> frame(n, {{0.f, 0.f, 0.f}, 0.f});
  std::vector<FramePixel> aa_frame(n);
  std::vector<Vertex> vertices;
  std::vector<uint32_t> indices;

  // 頂点・三角形ゼロでも落ちない
  EXPECT_NO_THROW(
      antialias_cpu_forward(geometry, frame, vertices, indices, mvp, W, H, aa_frame));

  std::vector<float> dL_aa(n * 4, 1.f), dL_frame(n * 4);
  std::vector<VertexGrad> vg;
  EXPECT_NO_THROW(
      antialias_cpu_backward(geometry, frame, vertices, indices, mvp, dL_aa, W, H, dL_frame, vg));
}
