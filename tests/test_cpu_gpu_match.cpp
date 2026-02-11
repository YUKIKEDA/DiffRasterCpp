/**
 * @file test_cpu_gpu_match.cpp
 * @brief CPU と GPU の出力一致テスト（第25章 T-match-001 ～ T-match-004）
 */
#include <gtest/gtest.h>
#include "test_common.h"
#include "test_data.h"
#include "rasterizer_cpu.h"
#include "rasterizer_d3d12.h"
#include "types.h"
#include <cmath>
#include <vector>

using namespace diffrast;
using namespace diffrast_test;

#if defined(_WIN32) || defined(_WIN64)

static const int kMatchWidth = 16;
static const int kMatchHeight = 16;

TEST(CpuGpuMatch, T_match_001_GeometryBuffer_Minimal)
{
  std::vector<Vertex> vertices;
  std::vector<uint32_t> indices;
  make_minimal(vertices, indices);
  const size_t n_pixels = static_cast<size_t>(kMatchWidth) * static_cast<size_t>(kMatchHeight);
  std::vector<GeometryPixel> geom_cpu(n_pixels);
  std::vector<FramePixel> frame_cpu(n_pixels);
  rasterizer_cpu_forward(vertices, indices, identity_mvp(), kMatchWidth, kMatchHeight, geom_cpu, frame_cpu);

  auto r = rasterizer_d3d12_create(kMatchWidth, kMatchHeight);
  ASSERT_NE(r, nullptr);
  std::vector<GeometryPixel> geom_gpu(n_pixels);
  std::vector<FramePixel> frame_gpu(n_pixels);
  rasterizer_d3d12_forward(*r, vertices, indices, identity_mvp(), geom_gpu, frame_gpu);

  for (size_t i = 0; i < n_pixels; ++i)
  {
    EXPECT_EQ(geom_cpu[i].tri_id, geom_gpu[i].tri_id) << "pixel " << i;
    EXPECT_NEAR(geom_cpu[i].u, geom_gpu[i].u, kGeometryTolerance) << "pixel " << i;
    EXPECT_NEAR(geom_cpu[i].v, geom_gpu[i].v, kGeometryTolerance) << "pixel " << i;
    EXPECT_NEAR(geom_cpu[i].depth, geom_gpu[i].depth, kGeometryTolerance) << "pixel " << i;
  }
}

TEST(CpuGpuMatch, T_match_002_FrameBuffer_Minimal)
{
  std::vector<Vertex> vertices;
  std::vector<uint32_t> indices;
  make_minimal(vertices, indices);
  const size_t n_pixels = static_cast<size_t>(kMatchWidth) * static_cast<size_t>(kMatchHeight);
  std::vector<GeometryPixel> geom_cpu(n_pixels);
  std::vector<FramePixel> frame_cpu(n_pixels);
  rasterizer_cpu_forward(vertices, indices, identity_mvp(), kMatchWidth, kMatchHeight, geom_cpu, frame_cpu);

  auto r = rasterizer_d3d12_create(kMatchWidth, kMatchHeight);
  ASSERT_NE(r, nullptr);
  std::vector<GeometryPixel> geom_gpu(n_pixels);
  std::vector<FramePixel> frame_gpu(n_pixels);
  rasterizer_d3d12_forward(*r, vertices, indices, identity_mvp(), geom_gpu, frame_gpu);

  for (size_t i = 0; i < n_pixels; ++i)
  {
    for (int c = 0; c < 3; ++c)
      EXPECT_NEAR(frame_cpu[i].color[c], frame_gpu[i].color[c], kFrameTolerance) << "pixel " << i << " c " << c;
    EXPECT_NEAR(frame_cpu[i].alpha, frame_gpu[i].alpha, kFrameTolerance) << "pixel " << i;
  }
}

TEST(CpuGpuMatch, T_match_003_TwoTriangles_GeometryAndFrame)
{
  std::vector<Vertex> vertices;
  std::vector<uint32_t> indices;
  make_two_triangles(vertices, indices);
  const size_t n_pixels = static_cast<size_t>(kMatchWidth) * static_cast<size_t>(kMatchHeight);
  std::vector<GeometryPixel> geom_cpu(n_pixels);
  std::vector<FramePixel> frame_cpu(n_pixels);
  rasterizer_cpu_forward(vertices, indices, identity_mvp(), kMatchWidth, kMatchHeight, geom_cpu, frame_cpu);

  auto r = rasterizer_d3d12_create(kMatchWidth, kMatchHeight);
  ASSERT_NE(r, nullptr);
  std::vector<GeometryPixel> geom_gpu(n_pixels);
  std::vector<FramePixel> frame_gpu(n_pixels);
  rasterizer_d3d12_forward(*r, vertices, indices, identity_mvp(), geom_gpu, frame_gpu);

  for (size_t i = 0; i < n_pixels; ++i)
  {
    EXPECT_EQ(geom_cpu[i].tri_id, geom_gpu[i].tri_id) << "pixel " << i;
    EXPECT_NEAR(geom_cpu[i].u, geom_gpu[i].u, kGeometryTolerance) << "pixel " << i;
    EXPECT_NEAR(geom_cpu[i].v, geom_gpu[i].v, kGeometryTolerance) << "pixel " << i;
    EXPECT_NEAR(geom_cpu[i].depth, geom_gpu[i].depth, kGeometryTolerance) << "pixel " << i;
    for (int c = 0; c < 3; ++c)
      EXPECT_NEAR(frame_cpu[i].color[c], frame_gpu[i].color[c], kFrameTolerance) << "pixel " << i << " c " << c;
    EXPECT_NEAR(frame_cpu[i].alpha, frame_gpu[i].alpha, kFrameTolerance) << "pixel " << i;
  }
}

TEST(CpuGpuMatch, T_match_004_VertexGrad_Minimal)
{
  std::vector<Vertex> vertices;
  std::vector<uint32_t> indices;
  make_minimal(vertices, indices);
  const size_t n_pixels = static_cast<size_t>(kMatchWidth) * static_cast<size_t>(kMatchHeight);
  std::vector<GeometryPixel> geom_cpu(n_pixels);
  std::vector<FramePixel> frame_cpu(n_pixels);
  rasterizer_cpu_forward(vertices, indices, identity_mvp(), kMatchWidth, kMatchHeight, geom_cpu, frame_cpu);

  std::vector<float> dL_d_frame(n_pixels * 4, 1.f);
  std::vector<VertexGrad> grad_cpu(vertices.size(), VertexGrad{});
  rasterizer_cpu_backward(vertices, indices, identity_mvp(), geom_cpu, frame_cpu, dL_d_frame, kMatchWidth, kMatchHeight, grad_cpu);

  auto r = rasterizer_d3d12_create(kMatchWidth, kMatchHeight);
  ASSERT_NE(r, nullptr);
  std::vector<GeometryPixel> geom_gpu(n_pixels);
  std::vector<FramePixel> frame_gpu(n_pixels);
  rasterizer_d3d12_forward(*r, vertices, indices, identity_mvp(), geom_gpu, frame_gpu);
  std::vector<VertexGrad> grad_gpu(vertices.size(), VertexGrad{});
  rasterizer_d3d12_backward(*r, dL_d_frame, grad_gpu);

  for (size_t k = 0; k < vertices.size(); ++k)
  {
    for (int d = 0; d < 3; ++d)
      EXPECT_NEAR(grad_cpu[k].d_position[d], grad_gpu[k].d_position[d], kVertexGradTolerance) << "vertex " << k << " d_pos[" << d << "]";
    for (int c = 0; c < 3; ++c)
      EXPECT_NEAR(grad_cpu[k].d_color[c], grad_gpu[k].d_color[c], kVertexGradTolerance) << "vertex " << k << " d_color[" << c << "]";
  }
}

#endif
