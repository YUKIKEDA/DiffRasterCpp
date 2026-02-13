/**
 * @file test_benchmark.cpp
 * @brief CPU / D3D12 GPU パフォーマンスベンチマーク
 *
 * GPU オーバーヘッドを超える大規模スケール（131K〜2M 三角形、1M〜16M ピクセル）で
 * ラスタライズ＋アンチエイリアスのフォワード・バックワードを計測し比較する。
 *
 * nvdiffrast のタイミングデータ（benchmark_nvdiffrast.py で生成）が
 * tests/data/benchmark/ に存在すれば、3実装の比較表を出力する。
 *
 * 実行:
 *   ctest -R Benchmark --output-on-failure
 *   ./DiffRasterCppTests --gtest_filter="Benchmark.*"
 */
#include <gtest/gtest.h>

#include "antialias_cpu.h"
#include "rasterizer_cpu.h"
#include "test_data.h"
#include "types.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#if defined(_WIN32) || defined(_WIN64)
#include "antialias_d3d12.h"
#include "optim_d3d12.h"
#include "pipeline_d3d12.h"
#include "rasterizer_d3d12.h"
#endif

using namespace diffrast;
using namespace diffrast_test;
namespace fs = std::filesystem;

// ── 設定 ──

struct BenchConfig
{
  int grid_n;
  int width;
  int height;
  int warmup;
  int iters;
};

// GPU オーバーヘッド（~0.2ms）を超えるスケールで計測する
static std::vector<BenchConfig> make_configs()
{
  //                grid_n  W     H     warmup iters
  return {
      {128, 1024, 1024, 1, 3},  //  32K tris,  1M px
      {256, 2048, 2048, 1, 3},  // 131K tris,  4M px
      {512, 2048, 2048, 1, 2},  // 524K tris,  4M px
      {512, 4096, 4096, 1, 2},  // 524K tris, 16M px
      {1024, 4096, 4096, 1, 1}, //   2M tris, 16M px
  };
}

// ── タイミングヘルパ ──

using Clock = std::chrono::high_resolution_clock;
using Ms = std::chrono::duration<double, std::milli>;

struct TimingResult
{
  double fwd_ms; // Forward 合計 (rasterize + antialias)
  double bwd_ms; // Backward 合計 (antialias_bwd + rasterize_bwd)
  double total_ms;
};

// ── CPU ベンチマーク ──

static TimingResult benchmark_cpu(
    std::vector<Vertex> &verts,
    std::vector<uint32_t> &indices,
    int W, int H, int warmup, int iters)
{
  const size_t n = static_cast<size_t>(W) * H;
  const auto mvp = identity_mvp();

  std::vector<GeometryPixel> geometry(n);
  std::vector<FramePixel> frame(n);
  std::vector<FramePixel> aa_frame(n);
  std::vector<float> dL_d_aa(n * 4, 0.f);
  std::vector<float> dL_d_frame(n * 4, 0.f);
  std::vector<VertexGrad> vg(verts.size(), VertexGrad{});

  for (size_t i = 0; i < n; ++i)
  {
    dL_d_aa[4 * i + 0] = 1.f;
    dL_d_aa[4 * i + 1] = 1.f;
    dL_d_aa[4 * i + 2] = 1.f;
  }

  // ウォームアップ
  for (int i = 0; i < warmup; ++i)
  {
    rasterizer_cpu_forward(verts, indices, mvp, W, H, geometry, frame);
    antialias_cpu_forward(geometry, frame, verts, indices, mvp, W, H, aa_frame);
    std::memset(vg.data(), 0, vg.size() * sizeof(VertexGrad));
    antialias_cpu_backward(geometry, frame, verts, indices, mvp, dL_d_aa, W, H, dL_d_frame, vg);
    rasterizer_cpu_backward(verts, indices, mvp, geometry, frame, dL_d_frame, W, H, vg);
  }

  // 計測
  double fwd_sum = 0, bwd_sum = 0;

  for (int i = 0; i < iters; ++i)
  {
    // Forward: rasterize + antialias
    auto t0 = Clock::now();
    rasterizer_cpu_forward(verts, indices, mvp, W, H, geometry, frame);
    antialias_cpu_forward(geometry, frame, verts, indices, mvp, W, H, aa_frame);
    auto t1 = Clock::now();

    // Backward: antialias_bwd + rasterize_bwd
    std::memset(vg.data(), 0, vg.size() * sizeof(VertexGrad));
    auto t2 = Clock::now();
    antialias_cpu_backward(geometry, frame, verts, indices, mvp, dL_d_aa, W, H, dL_d_frame, vg);
    rasterizer_cpu_backward(verts, indices, mvp, geometry, frame, dL_d_frame, W, H, vg);
    auto t3 = Clock::now();

    fwd_sum += Ms(t1 - t0).count();
    bwd_sum += Ms(t3 - t2).count();
  }

  TimingResult r;
  r.fwd_ms = fwd_sum / iters;
  r.bwd_ms = bwd_sum / iters;
  r.total_ms = r.fwd_ms + r.bwd_ms;
  return r;
}

// ── GPU ベンチマーク ──

#if defined(_WIN32) || defined(_WIN64)

static TimingResult benchmark_gpu(
    std::vector<Vertex> &verts,
    std::vector<uint32_t> &indices,
    int W, int H, int warmup, int iters)
{
  const size_t n = static_cast<size_t>(W) * H;
  const auto mvp = identity_mvp();

  auto rast = rasterizer_d3d12_create(W, H);
  auto aa = antialias_d3d12_create(W, H);

  if (!rast || !aa)
    return {-1, -1, -1};

  std::vector<GeometryPixel> geometry(n);
  std::vector<FramePixel> frame(n);
  std::vector<FramePixel> aa_frame(n);
  std::vector<float> dL_d_aa(n * 4, 0.f);
  std::vector<float> dL_d_frame(n * 4, 0.f);
  std::vector<VertexGrad> vg(verts.size(), VertexGrad{});

  for (size_t i = 0; i < n; ++i)
  {
    dL_d_aa[4 * i + 0] = 1.f;
    dL_d_aa[4 * i + 1] = 1.f;
    dL_d_aa[4 * i + 2] = 1.f;
  }

  // ウォームアップ
  for (int i = 0; i < warmup; ++i)
  {
    rasterizer_d3d12_forward(*rast, verts, indices, mvp, geometry, frame);
    antialias_d3d12_forward(*aa, geometry, frame, verts, indices, mvp, aa_frame);
    std::memset(vg.data(), 0, vg.size() * sizeof(VertexGrad));
    antialias_d3d12_backward(*aa, geometry, frame, verts, indices, mvp, dL_d_aa, dL_d_frame, vg);
    rasterizer_d3d12_backward(*rast, dL_d_frame, vg);
  }

  // 計測
  double fwd_sum = 0, bwd_sum = 0;

  for (int i = 0; i < iters; ++i)
  {
    auto t0 = Clock::now();
    rasterizer_d3d12_forward(*rast, verts, indices, mvp, geometry, frame);
    antialias_d3d12_forward(*aa, geometry, frame, verts, indices, mvp, aa_frame);
    auto t1 = Clock::now();

    std::memset(vg.data(), 0, vg.size() * sizeof(VertexGrad));
    auto t2 = Clock::now();
    antialias_d3d12_backward(*aa, geometry, frame, verts, indices, mvp, dL_d_aa, dL_d_frame, vg);
    rasterizer_d3d12_backward(*rast, dL_d_frame, vg);
    auto t3 = Clock::now();

    fwd_sum += Ms(t1 - t0).count();
    bwd_sum += Ms(t3 - t2).count();
  }

  TimingResult r;
  r.fwd_ms = fwd_sum / iters;
  r.bwd_ms = bwd_sum / iters;
  r.total_ms = r.fwd_ms + r.bwd_ms;
  return r;
}

// ── Pipeline ベンチマーク ──

static TimingResult benchmark_pipeline(
    std::vector<Vertex> &verts,
    std::vector<uint32_t> &indices,
    int W, int H, int warmup, int iters)
{
  const size_t n = static_cast<size_t>(W) * H;
  const auto mvp = identity_mvp();

  auto pl = pipeline_d3d12_create(W, H);
  if (!pl)
    return {-1, -1, -1};

  std::vector<FramePixel> aa_frame(n);
  std::vector<float> dL_d_aa(n * 4, 0.f);
  std::vector<VertexGrad> vg(verts.size(), VertexGrad{});

  for (size_t i = 0; i < n; ++i)
  {
    dL_d_aa[4 * i + 0] = 1.f;
    dL_d_aa[4 * i + 1] = 1.f;
    dL_d_aa[4 * i + 2] = 1.f;
  }

  // ウォームアップ
  for (int i = 0; i < warmup; ++i)
  {
    pipeline_d3d12_forward(*pl, verts, indices, mvp, aa_frame);
    std::memset(vg.data(), 0, vg.size() * sizeof(VertexGrad));
    pipeline_d3d12_backward(*pl, dL_d_aa, vg);
  }

  // 計測
  double fwd_sum = 0, bwd_sum = 0;

  for (int i = 0; i < iters; ++i)
  {
    auto t0 = Clock::now();
    pipeline_d3d12_forward(*pl, verts, indices, mvp, aa_frame);
    auto t1 = Clock::now();

    std::memset(vg.data(), 0, vg.size() * sizeof(VertexGrad));
    auto t2 = Clock::now();
    pipeline_d3d12_backward(*pl, dL_d_aa, vg);
    auto t3 = Clock::now();

    fwd_sum += Ms(t1 - t0).count();
    bwd_sum += Ms(t3 - t2).count();
  }

  TimingResult r;
  r.fwd_ms = fwd_sum / iters;
  r.bwd_ms = bwd_sum / iters;
  r.total_ms = r.fwd_ms + r.bwd_ms;
  return r;
}

// ── OptimLoop ベンチマーク ──

static double benchmark_optim_loop(
    std::vector<Vertex> &verts,
    std::vector<uint32_t> &indices,
    int W, int H, int warmup, int iters,
    float lr = 0.001f, int iters_per_run = 10)
{
  const size_t n = static_cast<size_t>(W) * H;
  const auto mvp = identity_mvp();

  auto opt = optim_d3d12_create(W, H);
  if (!opt)
    return -1.0;

  // ターゲット: オール黒 (MSE は sum(pixel^2)/N に等しい)
  std::vector<float> target(n * 4, 0.f);

  optim_d3d12_set_scene(*opt, verts, indices, mvp);
  optim_d3d12_set_target(*opt, target);

  // ウォームアップ
  for (int i = 0; i < warmup; ++i)
    optim_d3d12_run(*opt, iters_per_run, lr);

  // 頂点を再初期化（ウォームアップで位置が変わっている）
  optim_d3d12_set_scene(*opt, verts, indices, mvp);

  // 計測
  double total_ms = 0;
  for (int i = 0; i < iters; ++i)
  {
    auto t0 = Clock::now();
    optim_d3d12_run(*opt, iters_per_run, lr);
    auto t1 = Clock::now();
    total_ms += Ms(t1 - t0).count();
  }

  // 1 反復あたりの時間を返す
  return total_ms / (static_cast<double>(iters) * iters_per_run);
}

#endif

// ── nvdiffrast タイミング読み込み ──

#ifndef PROJECT_SOURCE_DIR
#define PROJECT_SOURCE_DIR "."
#endif

struct NvdiffrastTiming
{
  int grid_n, width, height;
  double fwd_ms, bwd_ms, total_ms;
};

/// grid_n と解像度のペアをキーにして探す
struct ConfigKey
{
  int grid_n, width, height;
  bool operator<(const ConfigKey &o) const
  {
    if (grid_n != o.grid_n)
      return grid_n < o.grid_n;
    if (width != o.width)
      return width < o.width;
    return height < o.height;
  }
};

static std::map<ConfigKey, NvdiffrastTiming> load_nvdiffrast_timings()
{
  std::map<ConfigKey, NvdiffrastTiming> result;
  auto path = fs::path(PROJECT_SOURCE_DIR) / "tests" / "data" / "benchmark" / "nvdiffrast_timing.txt";
  std::ifstream ifs(path);
  if (!ifs)
    return result;

  std::string line;
  while (std::getline(ifs, line))
  {
    if (line.empty() || line[0] == '#')
      continue;
    NvdiffrastTiming t;
    if (std::sscanf(line.c_str(), "%d %d %d %lf %lf %lf",
                    &t.grid_n, &t.width, &t.height,
                    &t.fwd_ms, &t.bwd_ms, &t.total_ms) == 6)
    {
      result[{t.grid_n, t.width, t.height}] = t;
    }
  }
  return result;
}

/// nvdiffrast 最適化ループタイミング (per-iteration ms)
static std::map<ConfigKey, double> load_nvdiffrast_optim_timings()
{
  std::map<ConfigKey, double> result;
  auto path = fs::path(PROJECT_SOURCE_DIR) / "tests" / "data" / "benchmark" / "nvdiffrast_optim_timing.txt";
  std::ifstream ifs(path);
  if (!ifs)
    return result;

  std::string line;
  while (std::getline(ifs, line))
  {
    if (line.empty() || line[0] == '#')
      continue;
    int gn, w, h;
    double per_iter;
    if (std::sscanf(line.c_str(), "%d %d %d %lf", &gn, &w, &h, &per_iter) == 4)
      result[{gn, w, h}] = per_iter;
  }
  return result;
}

// ── 表示ヘルパ ──

static void print_row(const char *impl, double fwd, double bwd, double total,
                      double cpu_total = -1)
{
  std::printf("  %-10s | %10.1f %10.1f %10.1f", impl, fwd, bwd, total);
  if (cpu_total > 0 && total > 0 && impl[0] != 'C')
    std::printf("  (%.1fx vs CPU)", cpu_total / total);
  std::printf("\n");
}

// ── ベンチマークテスト ──

TEST(Benchmark, RasterizerAndAntialias)
{
  auto configs = make_configs();
  auto nv_timings = load_nvdiffrast_timings();
  auto nv_optim = load_nvdiffrast_optim_timings();
  bool has_nv = !nv_timings.empty();

  std::printf("\n");
  std::printf("============================================================================\n");
  std::printf("  Performance Benchmark: Rasterize + Antialias (Forward + Backward)\n");
  std::printf("============================================================================\n");

  for (auto &cfg : configs)
  {
    std::vector<Vertex> verts;
    std::vector<uint32_t> indices;
    make_grid(verts, indices, cfg.grid_n);

    const int num_tris = static_cast<int>(indices.size()) / 3;
    const int num_px = cfg.width * cfg.height;

    char label[32];
    std::snprintf(label, sizeof(label), "n=%d", cfg.grid_n);

    std::printf("\n  %-10s | %d verts, %dK tris, %dx%d (%dM px)\n",
                label,
                static_cast<int>(verts.size()),
                num_tris / 1000,
                cfg.width, cfg.height,
                num_px / 1000000);
    std::printf("  %-10s | %10s %10s %10s\n", "", "Forward", "Backward", "Total");
    std::printf("  %-10s | %10s %10s %10s\n", "", "(ms)", "(ms)", "(ms)");
    std::printf("  -----------+-------------------------------------\n");

    // CPU
    auto cpu = benchmark_cpu(verts, indices, cfg.width, cfg.height,
                             cfg.warmup, cfg.iters);
    print_row("CPU", cpu.fwd_ms, cpu.bwd_ms, cpu.total_ms);

    // GPU (individual modules)
#if defined(_WIN32) || defined(_WIN64)
    auto gpu = benchmark_gpu(verts, indices, cfg.width, cfg.height,
                             cfg.warmup, cfg.iters);
    if (gpu.total_ms >= 0)
      print_row("D3D12", gpu.fwd_ms, gpu.bwd_ms, gpu.total_ms, cpu.total_ms);
    else
      std::printf("  %-10s | (GPU not available)\n", "D3D12");

    // GPU (pipeline - no CPU-GPU roundtrips)
    auto pl = benchmark_pipeline(verts, indices, cfg.width, cfg.height,
                                 cfg.warmup, cfg.iters);
    if (pl.total_ms >= 0)
      print_row("Pipeline", pl.fwd_ms, pl.bwd_ms, pl.total_ms, cpu.total_ms);
    else
      std::printf("  %-10s | (GPU not available)\n", "Pipeline");

    // GPU (full optimization loop - all on GPU)
    {
      double per_iter = benchmark_optim_loop(verts, indices, cfg.width, cfg.height,
                                             cfg.warmup, cfg.iters);
      if (per_iter >= 0)
        std::printf("  %-10s | %10s %10s %10.1f", "OptimLoop", "-", "-", per_iter);
      else
        std::printf("  %-10s | (GPU not available)", "OptimLoop");
      if (per_iter > 0 && cpu.total_ms > 0)
        std::printf("  (%.1fx vs CPU)", cpu.total_ms / per_iter);
      std::printf("\n");
    }
#endif

    // nvdiffrast
    ConfigKey key{cfg.grid_n, cfg.width, cfg.height};
    auto it = nv_timings.find(key);
    if (it != nv_timings.end())
    {
      auto &nv = it->second;
      print_row("nvdiffrast", nv.fwd_ms, nv.bwd_ms, nv.total_ms, cpu.total_ms);
    }

    // nvdiffrast optim loop
    auto oit = nv_optim.find(key);
    if (oit != nv_optim.end())
    {
      double pi = oit->second;
      std::printf("  %-10s | %10s %10s %10.1f", "nv-optim", "-", "-", pi);
      if (cpu.total_ms > 0 && pi > 0)
        std::printf("  (%.1fx vs CPU)", cpu.total_ms / pi);
      std::printf("\n");
    }
  }

  std::printf("\n");
  if (!has_nv)
  {
    std::printf("  NOTE: nvdiffrast timing not found. Run:\n");
    std::printf("    python scripts/benchmark_nvdiffrast.py\n\n");
  }
  std::printf("============================================================================\n\n");

  SUCCEED();
}
