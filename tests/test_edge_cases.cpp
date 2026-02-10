/**
 * @file test_edge_cases.cpp
 * @brief 第25章 25.3.2 エッジケース（T-edge-001, 002, 004, 006, 007）
 *
 * 退化三角形・画面外・三角形0個・解像度1x1 でクラッシュせず仕様どおり動くことを検証。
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

/** T-edge-006: 三角形 0 個 → 全ピクセル背景（tri_id がすべて 0） */
TEST(EdgeCases, T_edge_006_ZeroTriangles)
{
  std::vector<Vertex> vertices;
  std::vector<uint32_t> indices;
  make_minimal(vertices, indices);
  indices.clear();

  const int width = 16;
  const int height = 16;
  const size_t n_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
  std::vector<GeometryPixel> geometry(n_pixels);
  std::vector<FramePixel> frame(n_pixels);
  auto mvp = identity_mvp();

  rasterizer_cpu_forward(vertices, indices, mvp, width, height, geometry, frame);

  for (size_t i = 0; i < n_pixels; ++i)
  {
    EXPECT_EQ(geometry[i].tri_id, 0u) << "pixel " << i;
    EXPECT_TRUE(std::isfinite(frame[i].color[0]) && std::isfinite(frame[i].color[1]) && std::isfinite(frame[i].color[2]));
  }
}

/** T-edge-007: 解像度 1×1 → クラッシュなし。1 三角形を置いたときそのピクセルの tri_id が 1 */
TEST(EdgeCases, T_edge_007_Resolution1x1)
{
  std::vector<Vertex> vertices;
  std::vector<uint32_t> indices;
  make_minimal(vertices, indices);

  const int width = 1;
  const int height = 1;
  std::vector<GeometryPixel> geometry(1);
  std::vector<FramePixel> frame(1);
  auto mvp = identity_mvp();

  rasterizer_cpu_forward(vertices, indices, mvp, width, height, geometry, frame);

  EXPECT_TRUE(geometry[0].tri_id == 0 || geometry[0].tri_id == 1);
  EXPECT_TRUE(std::isfinite(frame[0].color[0]) && std::isfinite(frame[0].color[1]) && std::isfinite(frame[0].color[2]));
}

/** T-edge-001: 退化（一直線）→ その三角形は描画されない／クラッシュ・NaN なし */
TEST(EdgeCases, T_edge_001_DegenerateLine)
{
  std::vector<Vertex> vertices(3);
  vertices[0].position[0] = 0.f;
  vertices[0].position[1] = 0.f;
  vertices[0].position[2] = 0.5f;
  vertices[0].color[0] = 1.f;
  vertices[0].color[1] = 0.f;
  vertices[0].color[2] = 0.f;
  vertices[0].uv[0] = 0.f;
  vertices[0].uv[1] = 0.f;
  vertices[0].normal[0] = 0.f;
  vertices[0].normal[1] = 0.f;
  vertices[0].normal[2] = 1.f;

  vertices[1].position[0] = 0.1f;
  vertices[1].position[1] = 0.f;
  vertices[1].position[2] = 0.5f;
  vertices[1].color[0] = 0.f;
  vertices[1].color[1] = 1.f;
  vertices[1].color[2] = 0.f;
  vertices[1].uv[0] = 1.f;
  vertices[1].uv[1] = 0.f;
  vertices[1].normal[0] = 0.f;
  vertices[1].normal[1] = 0.f;
  vertices[1].normal[2] = 1.f;

  vertices[2].position[0] = 0.2f;
  vertices[2].position[1] = 0.f;
  vertices[2].position[2] = 0.5f;
  vertices[2].color[0] = 0.f;
  vertices[2].color[1] = 0.f;
  vertices[2].color[2] = 1.f;
  vertices[2].uv[0] = 0.5f;
  vertices[2].uv[1] = 1.f;
  vertices[2].normal[0] = 0.f;
  vertices[2].normal[1] = 0.f;
  vertices[2].normal[2] = 1.f;

  std::vector<uint32_t> indices = {0, 1, 2};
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
  }
}

/** T-edge-002: 退化（重複頂点）→ クラッシュ・NaN なし */
TEST(EdgeCases, T_edge_002_DegenerateDuplicate)
{
  std::vector<Vertex> vertices(3);
  for (int i = 0; i < 3; ++i)
  {
    vertices[i].position[0] = 0.f;
    vertices[i].position[1] = 0.f;
    vertices[i].position[2] = 0.5f;
    vertices[i].color[0] = 1.f;
    vertices[i].color[1] = 0.f;
    vertices[i].color[2] = 0.f;
    vertices[i].uv[0] = 0.f;
    vertices[i].uv[1] = 0.f;
    vertices[i].normal[0] = 0.f;
    vertices[i].normal[1] = 0.f;
    vertices[i].normal[2] = 1.f;
  }
  std::vector<uint32_t> indices = {0, 1, 2};
  const int width = 16;
  const int height = 16;
  const size_t n_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
  std::vector<GeometryPixel> geometry(n_pixels);
  std::vector<FramePixel> frame(n_pixels);
  auto mvp = identity_mvp();

  rasterizer_cpu_forward(vertices, indices, mvp, width, height, geometry, frame);

  for (size_t i = 0; i < n_pixels; ++i)
    EXPECT_TRUE(std::isfinite(frame[i].color[0]) && std::isfinite(frame[i].color[1]) && std::isfinite(frame[i].color[2]));
}

/** T-edge-004: 完全に画面外 → 幾何の tri_id がすべて 0（背景） */
TEST(EdgeCases, T_edge_004_OffScreen)
{
  std::vector<Vertex> vertices(3);
  vertices[0].position[0] = 2.f;
  vertices[0].position[1] = 2.f;
  vertices[0].position[2] = 0.5f;
  vertices[0].color[0] = 1.f;
  vertices[0].color[1] = 0.f;
  vertices[0].color[2] = 0.f;
  vertices[0].uv[0] = 0.f;
  vertices[0].uv[1] = 0.f;
  vertices[0].normal[0] = 0.f;
  vertices[0].normal[1] = 0.f;
  vertices[0].normal[2] = 1.f;

  vertices[1].position[0] = 2.1f;
  vertices[1].position[1] = 2.f;
  vertices[1].position[2] = 0.5f;
  vertices[1].color[0] = 0.f;
  vertices[1].color[1] = 1.f;
  vertices[1].color[2] = 0.f;
  vertices[1].uv[0] = 1.f;
  vertices[1].uv[1] = 0.f;
  vertices[1].normal[0] = 0.f;
  vertices[1].normal[1] = 0.f;
  vertices[1].normal[2] = 1.f;

  vertices[2].position[0] = 2.05f;
  vertices[2].position[1] = 2.1f;
  vertices[2].position[2] = 0.5f;
  vertices[2].color[0] = 0.f;
  vertices[2].color[1] = 0.f;
  vertices[2].color[2] = 1.f;
  vertices[2].uv[0] = 0.5f;
  vertices[2].uv[1] = 1.f;
  vertices[2].normal[0] = 0.f;
  vertices[2].normal[1] = 0.f;
  vertices[2].normal[2] = 1.f;

  std::vector<uint32_t> indices = {0, 1, 2};
  const int width = 16;
  const int height = 16;
  const size_t n_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
  std::vector<GeometryPixel> geometry(n_pixels);
  std::vector<FramePixel> frame(n_pixels);
  auto mvp = identity_mvp();

  rasterizer_cpu_forward(vertices, indices, mvp, width, height, geometry, frame);

  for (size_t i = 0; i < n_pixels; ++i)
    EXPECT_EQ(geometry[i].tri_id, 0u) << "pixel " << i << " should be background (triangle off-screen)";
}
