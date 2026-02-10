/**
 * @file test_data.h
 * @brief 第25章 25.0.4 テストデータ（minimal, two_triangles）の生成
 */
#pragma once

#include "types.h"
#include <array>
#include <vector>

namespace diffrast_test
{
  using namespace diffrast;

  /** 単位 MVP（列優先 16 要素） */
  inline std::array<float, 16> identity_mvp()
  {
    std::array<float, 16> m = {};
    m[0] = m[5] = m[10] = m[15] = 1.f;
    return m;
  }

  /** minimal: 頂点 3、三角形 1、画面中央付近に収まる単一三角形 */
  inline void make_minimal(std::vector<Vertex> &vertices, std::vector<uint32_t> &indices)
  {
    vertices.resize(3);
    vertices[0].position[0] = -0.2f;
    vertices[0].position[1] = -0.2f;
    vertices[0].position[2] = 0.5f;
    vertices[0].color[0] = 1.f;
    vertices[0].color[1] = 0.f;
    vertices[0].color[2] = 0.f;
    vertices[0].uv[0] = 0.f;
    vertices[0].uv[1] = 0.f;
    vertices[0].normal[0] = 0.f;
    vertices[0].normal[1] = 0.f;
    vertices[0].normal[2] = 1.f;

    vertices[1].position[0] = 0.2f;
    vertices[1].position[1] = -0.2f;
    vertices[1].position[2] = 0.5f;
    vertices[1].color[0] = 0.f;
    vertices[1].color[1] = 1.f;
    vertices[1].color[2] = 0.f;
    vertices[1].uv[0] = 1.f;
    vertices[1].uv[1] = 0.f;
    vertices[1].normal[0] = 0.f;
    vertices[1].normal[1] = 0.f;
    vertices[1].normal[2] = 1.f;

    vertices[2].position[0] = 0.f;
    vertices[2].position[1] = 0.2f;
    vertices[2].position[2] = 0.5f;
    vertices[2].color[0] = 0.f;
    vertices[2].color[1] = 0.f;
    vertices[2].color[2] = 1.f;
    vertices[2].uv[0] = 0.5f;
    vertices[2].uv[1] = 1.f;
    vertices[2].normal[0] = 0.f;
    vertices[2].normal[1] = 0.f;
    vertices[2].normal[2] = 1.f;

    indices = {0, 1, 2};
  }

  /** two_triangles: 頂点 6、三角形 2。手前・奥で深度が異なる（奥: z=0.8, 手前: z=0.3） */
  inline void make_two_triangles(std::vector<Vertex> &vertices, std::vector<uint32_t> &indices)
  {
    vertices.resize(6);
    // 奥の三角形（赤寄り）
    vertices[0].position[0] = -0.3f;
    vertices[0].position[1] = -0.3f;
    vertices[0].position[2] = 0.8f;
    vertices[0].color[0] = 1.f;
    vertices[0].color[1] = 0.2f;
    vertices[0].color[2] = 0.2f;
    vertices[0].uv[0] = 0.f;
    vertices[0].uv[1] = 0.f;
    vertices[0].normal[0] = 0.f;
    vertices[0].normal[1] = 0.f;
    vertices[0].normal[2] = 1.f;

    vertices[1].position[0] = 0.3f;
    vertices[1].position[1] = -0.3f;
    vertices[1].position[2] = 0.8f;
    vertices[1].color[0] = 1.f;
    vertices[1].color[1] = 0.2f;
    vertices[1].color[2] = 0.2f;
    vertices[1].uv[0] = 1.f;
    vertices[1].uv[1] = 0.f;
    vertices[1].normal[0] = 0.f;
    vertices[1].normal[1] = 0.f;
    vertices[1].normal[2] = 1.f;

    vertices[2].position[0] = 0.f;
    vertices[2].position[1] = 0.3f;
    vertices[2].position[2] = 0.8f;
    vertices[2].color[0] = 1.f;
    vertices[2].color[1] = 0.2f;
    vertices[2].color[2] = 0.2f;
    vertices[2].uv[0] = 0.5f;
    vertices[2].uv[1] = 1.f;
    vertices[2].normal[0] = 0.f;
    vertices[2].normal[1] = 0.f;
    vertices[2].normal[2] = 1.f;

    // 手前の三角形（青寄り）
    vertices[3].position[0] = -0.15f;
    vertices[3].position[1] = -0.15f;
    vertices[3].position[2] = 0.3f;
    vertices[3].color[0] = 0.2f;
    vertices[3].color[1] = 0.2f;
    vertices[3].color[2] = 1.f;
    vertices[3].uv[0] = 0.f;
    vertices[3].uv[1] = 0.f;
    vertices[3].normal[0] = 0.f;
    vertices[3].normal[1] = 0.f;
    vertices[3].normal[2] = 1.f;

    vertices[4].position[0] = 0.15f;
    vertices[4].position[1] = -0.15f;
    vertices[4].position[2] = 0.3f;
    vertices[4].color[0] = 0.2f;
    vertices[4].color[1] = 0.2f;
    vertices[4].color[2] = 1.f;
    vertices[4].uv[0] = 1.f;
    vertices[4].uv[1] = 0.f;
    vertices[4].normal[0] = 0.f;
    vertices[4].normal[1] = 0.f;
    vertices[4].normal[2] = 1.f;

    vertices[5].position[0] = 0.f;
    vertices[5].position[1] = 0.15f;
    vertices[5].position[2] = 0.3f;
    vertices[5].color[0] = 0.2f;
    vertices[5].color[1] = 0.2f;
    vertices[5].color[2] = 1.f;
    vertices[5].uv[0] = 0.5f;
    vertices[5].uv[1] = 1.f;
    vertices[5].normal[0] = 0.f;
    vertices[5].normal[1] = 0.f;
    vertices[5].normal[2] = 1.f;

    indices = {0, 1, 2, 3, 4, 5};
  }
}
