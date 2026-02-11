/**
 * @file test_rasterizer_cpu.cpp
 * @brief CPU ラスタライザの結合テスト（第25章 T-forward-001, T-grad-001 等）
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

TEST(RasterizerCpu, Forward_TriIdAndNoNaN)
{
  std::vector<Vertex> vertices;
  std::vector<uint32_t> indices;
  make_minimal(vertices, indices);

  const int width = 16;
  const int height = 16;
  const size_t n_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);

  std::vector<GeometryPixel> geometry(n_pixels);
  std::vector<FramePixel> frame(n_pixels);
  auto mvp = identity_mvp();

  rasterizer_cpu_forward(vertices, indices, mvp, width, height, geometry, frame);

  for (size_t i = 0; i < n_pixels; ++i)
  {
    EXPECT_TRUE(geometry[i].tri_id == 0 || geometry[i].tri_id == 1);
    EXPECT_TRUE(std::isfinite(frame[i].color[0]) && std::isfinite(frame[i].color[1]) && std::isfinite(frame[i].color[2]));
    EXPECT_TRUE(std::isfinite(frame[i].alpha));
  }
}

TEST(RasterizerCpu, Forward_AtLeastOnePixelVisible)
{
  std::vector<Vertex> vertices;
  std::vector<uint32_t> indices;
  make_minimal(vertices, indices);

  const int width = 16;
  const int height = 16;
  const size_t n_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);

  std::vector<GeometryPixel> geometry(n_pixels);
  std::vector<FramePixel> frame(n_pixels);
  auto mvp = identity_mvp();

  rasterizer_cpu_forward(vertices, indices, mvp, width, height, geometry, frame);

  int visible_count = 0;
  for (size_t i = 0; i < n_pixels; ++i)
    if (geometry[i].tri_id != 0)
      ++visible_count;
  EXPECT_GT(visible_count, 0) << "minimal では単一三角形が画面内にあるため、少なくとも1ピクセルは三角形内であるべき（スケルトン実装では失敗）";
}

TEST(RasterizerCpu, Backward_NonZeroGradient)
{
  std::vector<Vertex> vertices;
  std::vector<uint32_t> indices;
  make_minimal(vertices, indices);

  const int width = 16;
  const int height = 16;
  const size_t n_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);

  std::vector<GeometryPixel> geometry(n_pixels);
  std::vector<FramePixel> frame(n_pixels);
  auto mvp = identity_mvp();
  rasterizer_cpu_forward(vertices, indices, mvp, width, height, geometry, frame);

  std::vector<float> dL_d_frame(n_pixels * 4, 1.f);
  std::vector<VertexGrad> vertex_grad(vertices.size(), VertexGrad{});
  rasterizer_cpu_backward(vertices, indices, mvp, geometry, frame, dL_d_frame, width, height, vertex_grad);

  bool any_nonzero = false;
  for (const auto &g : vertex_grad)
  {
    if (g.d_position[0] != 0.f || g.d_position[1] != 0.f || g.d_position[2] != 0.f)
      any_nonzero = true;
    if (g.d_color[0] != 0.f || g.d_color[1] != 0.f || g.d_color[2] != 0.f)
      any_nonzero = true;
  }
  EXPECT_TRUE(any_nonzero) << "実装完了時は少なくとも1頂点に非零勾配が乗る（スケルトンでは失敗）";
}
