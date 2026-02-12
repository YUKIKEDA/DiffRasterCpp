/**
 * @file test_antialias_d3d12.cpp
 * @brief D3D12 GPU アンチエイリアシングのテスト
 *
 *   T-aa-006: D3D12 GPU フォワード — CPU と一致すること
 *   T-aa-007: D3D12 GPU バックワード — CPU と一致すること
 *   T-aa-008: D3D12 生成・空入力でクラッシュしないこと
 */
#include <gtest/gtest.h>

#include "antialias_cpu.h"
#include "antialias_d3d12.h"
#include "rasterizer_cpu.h"
#include "test_common.h"
#include "test_data.h"

#include <cmath>
#include <cstring>
#include <vector>

using namespace diffrast;
using namespace diffrast_test;

#if defined(_WIN32) || defined(_WIN64)

namespace
{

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

} // namespace

// ── T-aa-006: D3D12 GPU フォワード — CPU と一致 ──

TEST(AntialiasD3D12, ForwardMatchesCPU_Minimal)
{
  constexpr int W = 16, H = 16;
  const size_t n = static_cast<size_t>(W) * H;
  const auto mvp = identity_mvp();

  std::vector<Vertex> vertices;
  std::vector<uint32_t> indices;
  make_minimal(vertices, indices);

  // CPU ラスタライズ → geometry, frame
  std::vector<GeometryPixel> geometry(n);
  std::vector<FramePixel> frame(n);
  rasterizer_cpu_forward(vertices, indices, mvp, W, H, geometry, frame);

  // CPU アンチエイリアス
  std::vector<FramePixel> aa_cpu(n);
  antialias_cpu_forward(geometry, frame, vertices, indices, mvp, W, H, aa_cpu);

  // GPU アンチエイリアス
  auto r = antialias_d3d12_create(W, H);
  ASSERT_NE(r, nullptr);

  std::vector<FramePixel> aa_gpu(n);
  antialias_d3d12_forward(*r, geometry, frame, vertices, indices, mvp, aa_gpu);

  // 比較（整数エンコードによる誤差を考慮して緩めの閾値）
  constexpr float tol = 5e-4f;
  int mismatches = 0;
  for (size_t i = 0; i < n; ++i)
  {
    for (int c = 0; c < 3; ++c)
    {
      if (std::fabs(aa_cpu[i].color[c] - aa_gpu[i].color[c]) > tol)
      {
        ++mismatches;
        EXPECT_NEAR(aa_cpu[i].color[c], aa_gpu[i].color[c], tol)
            << "pixel " << i << " ch " << c;
      }
    }
    if (std::fabs(aa_cpu[i].alpha - aa_gpu[i].alpha) > tol)
    {
      ++mismatches;
      EXPECT_NEAR(aa_cpu[i].alpha, aa_gpu[i].alpha, tol)
          << "pixel " << i << " alpha";
    }
  }
  EXPECT_LT(mismatches, 5) << "Too many mismatches between CPU and GPU antialias";
}

TEST(AntialiasD3D12, ForwardMatchesCPU_TwoTriangles)
{
  constexpr int W = 16, H = 16;
  const size_t n = static_cast<size_t>(W) * H;
  const auto mvp = identity_mvp();

  std::vector<Vertex> vertices;
  std::vector<uint32_t> indices;
  make_two_triangles(vertices, indices);

  std::vector<GeometryPixel> geometry(n);
  std::vector<FramePixel> frame(n);
  rasterizer_cpu_forward(vertices, indices, mvp, W, H, geometry, frame);

  std::vector<FramePixel> aa_cpu(n);
  antialias_cpu_forward(geometry, frame, vertices, indices, mvp, W, H, aa_cpu);

  auto r = antialias_d3d12_create(W, H);
  ASSERT_NE(r, nullptr);

  std::vector<FramePixel> aa_gpu(n);
  antialias_d3d12_forward(*r, geometry, frame, vertices, indices, mvp, aa_gpu);

  constexpr float tol = 5e-4f;
  int mismatches = 0;
  for (size_t i = 0; i < n; ++i)
  {
    for (int c = 0; c < 3; ++c)
    {
      if (std::fabs(aa_cpu[i].color[c] - aa_gpu[i].color[c]) > tol)
      {
        ++mismatches;
        EXPECT_NEAR(aa_cpu[i].color[c], aa_gpu[i].color[c], tol)
            << "pixel " << i << " ch " << c;
      }
    }
    if (std::fabs(aa_cpu[i].alpha - aa_gpu[i].alpha) > tol)
    {
      ++mismatches;
      EXPECT_NEAR(aa_cpu[i].alpha, aa_gpu[i].alpha, tol)
          << "pixel " << i << " alpha";
    }
  }
  EXPECT_LT(mismatches, 10) << "Too many mismatches between CPU and GPU antialias (two triangles)";
}

// ── T-aa-007: D3D12 GPU バックワード — CPU と一致 ──

TEST(AntialiasD3D12, BackwardMatchesCPU_Minimal)
{
  constexpr int W = 16, H = 16;
  const size_t n = static_cast<size_t>(W) * H;
  const auto mvp = identity_mvp();

  std::vector<Vertex> vertices;
  std::vector<uint32_t> indices;
  make_minimal(vertices, indices);

  // CPU ラスタライズ
  std::vector<GeometryPixel> geometry(n);
  std::vector<FramePixel> frame(n);
  rasterizer_cpu_forward(vertices, indices, mvp, W, H, geometry, frame);

  // CPU アンチエイリアス forward
  std::vector<FramePixel> aa_cpu(n);
  antialias_cpu_forward(geometry, frame, vertices, indices, mvp, W, H, aa_cpu);

  // 和損失の勾配
  std::vector<float> dL_d_aa(n * 4);
  fill_sum_loss_grad(dL_d_aa, W, H);

  // CPU backward
  std::vector<float> dL_d_frame_cpu(n * 4, 0.f);
  std::vector<VertexGrad> vg_cpu(vertices.size(), VertexGrad{});
  antialias_cpu_backward(geometry, frame, vertices, indices, mvp, dL_d_aa,
                         W, H, dL_d_frame_cpu, vg_cpu);

  // GPU backward
  auto r = antialias_d3d12_create(W, H);
  ASSERT_NE(r, nullptr);

  std::vector<float> dL_d_frame_gpu(n * 4, 0.f);
  std::vector<VertexGrad> vg_gpu(vertices.size(), VertexGrad{});
  antialias_d3d12_backward(*r, geometry, frame, vertices, indices, mvp,
                           dL_d_aa, dL_d_frame_gpu, vg_gpu);

  // dL_d_frame 比較
  constexpr float tol_frame = 5e-4f;
  for (size_t i = 0; i < n * 4; ++i)
  {
    EXPECT_NEAR(dL_d_frame_cpu[i], dL_d_frame_gpu[i], tol_frame)
        << "dL_d_frame index " << i;
  }

  // vertex_grad 比較（シルエット勾配部分）
  constexpr float tol_grad = 5e-3f;
  for (size_t vi = 0; vi < vertices.size(); ++vi)
  {
    for (int d = 0; d < 3; ++d)
    {
      EXPECT_NEAR(vg_cpu[vi].d_position[d], vg_gpu[vi].d_position[d], tol_grad)
          << "Vertex " << vi << " dim " << d;
    }
  }
}

TEST(AntialiasD3D12, BackwardMatchesCPU_TwoTriangles)
{
  constexpr int W = 16, H = 16;
  const size_t n = static_cast<size_t>(W) * H;
  const auto mvp = identity_mvp();

  std::vector<Vertex> vertices;
  std::vector<uint32_t> indices;
  make_two_triangles(vertices, indices);

  std::vector<GeometryPixel> geometry(n);
  std::vector<FramePixel> frame(n);
  rasterizer_cpu_forward(vertices, indices, mvp, W, H, geometry, frame);

  std::vector<FramePixel> aa_cpu(n);
  antialias_cpu_forward(geometry, frame, vertices, indices, mvp, W, H, aa_cpu);

  std::vector<float> dL_d_aa(n * 4);
  fill_sum_loss_grad(dL_d_aa, W, H);

  // CPU backward
  std::vector<float> dL_d_frame_cpu(n * 4, 0.f);
  std::vector<VertexGrad> vg_cpu(vertices.size(), VertexGrad{});
  antialias_cpu_backward(geometry, frame, vertices, indices, mvp, dL_d_aa,
                         W, H, dL_d_frame_cpu, vg_cpu);

  // GPU backward
  auto r = antialias_d3d12_create(W, H);
  ASSERT_NE(r, nullptr);

  std::vector<float> dL_d_frame_gpu(n * 4, 0.f);
  std::vector<VertexGrad> vg_gpu(vertices.size(), VertexGrad{});
  antialias_d3d12_backward(*r, geometry, frame, vertices, indices, mvp,
                           dL_d_aa, dL_d_frame_gpu, vg_gpu);

  constexpr float tol_frame = 5e-4f;
  for (size_t i = 0; i < n * 4; ++i)
  {
    EXPECT_NEAR(dL_d_frame_cpu[i], dL_d_frame_gpu[i], tol_frame)
        << "dL_d_frame index " << i;
  }

  constexpr float tol_grad = 1e-2f; // 2 三角形のシルエットでは許容誤差を緩め
  for (size_t vi = 0; vi < vertices.size(); ++vi)
  {
    for (int d = 0; d < 3; ++d)
    {
      EXPECT_NEAR(vg_cpu[vi].d_position[d], vg_gpu[vi].d_position[d], tol_grad)
          << "Vertex " << vi << " dim " << d;
    }
  }
}

// ── T-aa-008: D3D12 クラッシュしないテスト ──

TEST(AntialiasD3D12, Create_ReturnsNonNull)
{
  auto r = antialias_d3d12_create(16, 16);
  EXPECT_NE(r, nullptr);
}

TEST(AntialiasD3D12, Forward_EmptyInput_NoCrash)
{
  auto r = antialias_d3d12_create(4, 4);
  ASSERT_NE(r, nullptr);
  std::vector<GeometryPixel> geom(16, {0.f, 0.f, 1.f, 0});
  std::vector<FramePixel> frame(16, {{0.f, 0.f, 0.f}, 0.f});
  std::vector<FramePixel> aa(16);
  std::vector<Vertex> verts;
  std::vector<uint32_t> idx;
  EXPECT_NO_THROW(
      antialias_d3d12_forward(*r, geom, frame, verts, idx, identity_mvp(), aa));
}

TEST(AntialiasD3D12, Backward_EmptyInput_NoCrash)
{
  auto r = antialias_d3d12_create(4, 4);
  ASSERT_NE(r, nullptr);
  std::vector<GeometryPixel> geom(16, {0.f, 0.f, 1.f, 0});
  std::vector<FramePixel> frame(16, {{0.f, 0.f, 0.f}, 0.f});
  std::vector<float> dL_aa(64, 0.f), dL_frame(64, 0.f);
  std::vector<Vertex> verts;
  std::vector<uint32_t> idx;
  std::vector<VertexGrad> vg;
  EXPECT_NO_THROW(
      antialias_d3d12_backward(*r, geom, frame, verts, idx, identity_mvp(),
                               dL_aa, dL_frame, vg));
}

#endif // defined(_WIN32) || defined(_WIN64)
