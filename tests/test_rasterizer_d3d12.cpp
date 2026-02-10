/**
 * @file test_rasterizer_d3d12.cpp
 * @brief D3D12 ラスタライザの結合テスト（第25章 T-match-001 前段）
 */
#include <gtest/gtest.h>
#include "rasterizer_d3d12.h"
#include "types.h"
#include <array>
#include <vector>

using namespace diffrast;

#if defined(_WIN32) || defined(_WIN64)

TEST(RasterizerD3D12, Create_ReturnsNonNull)
{
  auto r = rasterizer_d3d12_create(16, 16);
  EXPECT_NE(r, nullptr);
}

TEST(RasterizerD3D12, Forward_EmptyBuffer_NoCrash)
{
  auto r = rasterizer_d3d12_create(16, 16);
  ASSERT_NE(r, nullptr);
  rasterizer_d3d12_forward(*r, {}, {}, std::array<float, 16>{}, {}, {});
}

TEST(RasterizerD3D12, Forward_WithBuffers_NoCrash)
{
  auto r = rasterizer_d3d12_create(16, 16);
  ASSERT_NE(r, nullptr);

  std::vector<Vertex> vertices(3);
  std::vector<uint32_t> indices = {0, 1, 2};
  std::array<float, 16> mvp = {};
  mvp[0] = mvp[5] = mvp[10] = mvp[15] = 1.f;
  const size_t n_pixels = 16u * 16u;
  std::vector<GeometryPixel> geometry(n_pixels);
  std::vector<FramePixel> frame(n_pixels);

  rasterizer_d3d12_forward(*r, vertices, indices, mvp, geometry, frame);
}

TEST(RasterizerD3D12, Backward_NoCrash)
{
  auto r = rasterizer_d3d12_create(16, 16);
  ASSERT_NE(r, nullptr);
  const size_t n_pixels = 16u * 16u;
  std::vector<float> dL_d_frame(n_pixels * 4, 0.f);
  std::vector<VertexGrad> vertex_grad(3, VertexGrad{});
  rasterizer_d3d12_backward(*r, dL_d_frame, vertex_grad);
}

#endif
