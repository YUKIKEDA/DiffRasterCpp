#include "math_util.h"
#include "rasterizer_cpu.h"
#include "rasterizer_d3d12.h"
#include "types.h"
#include <array>
#include <cmath>
#include <cstdlib>
#include <vector>

int main()
{
  const int width = 16;
  const int height = 16;
  const int num_vertices = 3;
  const int num_triangles = 1;

  std::vector<diffrast::Vertex> vertices(static_cast<size_t>(num_vertices));
  std::vector<uint32_t> indices(static_cast<size_t>(num_triangles) * 3);
  std::vector<diffrast::GeometryPixel> geometry(static_cast<size_t>(width) * static_cast<size_t>(height));
  std::vector<diffrast::FramePixel> frame(static_cast<size_t>(width) * static_cast<size_t>(height));

  diffrast::Float4x4 mvp = {
      1.f, 0.f, 0.f, 0.f,
      0.f, 1.f, 0.f, 0.f,
      0.f, 0.f, 1.f, 0.f,
      0.f, 0.f, 0.f, 1.f};

  diffrast::rasterizer_cpu_forward(
      vertices,
      indices,
      mvp,
      width,
      height,
      geometry,
      frame);

  auto r = diffrast::rasterizer_d3d12_create(width, height);
  if (r)
  {
    diffrast::rasterizer_d3d12_forward(*r, vertices, indices, mvp, geometry, frame);
  }

  return 0;
}
