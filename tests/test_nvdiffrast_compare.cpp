/**
 * @file test_nvdiffrast_compare.cpp
 * @brief nvdiffrast 正解データとの比較テスト（第25章 25.2.3 T-nv-001 ～ T-nv-004）
 *
 * gen_nvdiffrast_data.py で一度だけ生成した nvdiffrast の正解データ（バイナリ）を
 * 読み込み、自作 CPU ラスタライザの出力と比較する。
 *
 * 正解データがなければテストは SKIP される（GTEST_SKIP）。
 *
 * 検証フロー:
 *   1. python scripts/gen_nvdiffrast_data.py   → 正解データ生成（一度だけ、要 CUDA）
 *   2. git add tests/data/nvdiffrast/           → リポジトリにコミット
 *   3. ctest -R NvdiffrastCompare               → 毎回の検証
 *
 * 重心座標の慣習変換:
 *   nvdiffrast: A = u_nv * A0 + v_nv * A1 + (1-u_nv-v_nv) * A2
 *   本プロジェクト: A = (1-u-v) * A0 + u * A1 + v * A2
 *   変換: u_ours = v_nv, v_ours = 1 - u_nv - v_nv
 */
#include <gtest/gtest.h>
#include "test_common.h"
#include "test_data.h"
#include "rasterizer_cpu.h"
#include "types.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <set>
#include <string>
#include <vector>

using namespace diffrast;
using namespace diffrast_test;
namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// 定数
// ---------------------------------------------------------------------------

/// nvdiffrast 比較用の解像度（第25章推奨: 32×32、gen_nvdiffrast_data.py のデフォルトと一致）
static constexpr int kNvWidth = 32;
static constexpr int kNvHeight = 32;
static constexpr size_t kNvPixels = static_cast<size_t>(kNvWidth) * static_cast<size_t>(kNvHeight);

/// 合格基準（第25章 25.2.3）
static constexpr float kFrameAbsTol = 1e-4f;          // フレームバッファ: 絶対誤差
static constexpr float kFramePixelMatchRatio = 0.99f; // 99% のピクセルが一致
static constexpr float kGeomAbsTol = 1e-5f;           // 重心座標・深度
static constexpr float kGradRelTol = 1e-2f;           // 勾配: 相対誤差
static constexpr float kGradAbsTol = 1e-5f;           // 勾配: 絶対誤差（ゼロ付近）

// ---------------------------------------------------------------------------
// 正解データのディレクトリ
// ---------------------------------------------------------------------------

#ifndef PROJECT_SOURCE_DIR
#define PROJECT_SOURCE_DIR "."
#endif

static fs::path ref_dir()
{
  return fs::path(PROJECT_SOURCE_DIR) / "tests" / "data" / "nvdiffrast";
}

// ---------------------------------------------------------------------------
// バイナリ読み込みヘルパ
// ---------------------------------------------------------------------------

/// raw float32 バイナリを読み込む。ファイルが存在しなければ空ベクタを返す。
static std::vector<float> read_floats(const fs::path &path, size_t expected)
{
  std::vector<float> buf(expected);
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs)
    return {};
  ifs.read(reinterpret_cast<char *>(buf.data()),
           static_cast<std::streamsize>(expected * sizeof(float)));
  if (!ifs)
    return {};
  return buf;
}

/// 正解データの存在チェック。なければテストを SKIP する。
#define SKIP_IF_NO_REF(scenario)                                             \
  do                                                                         \
  {                                                                          \
    if (!fs::exists(ref_dir() / (std::string(scenario) + "_ref_frame.bin"))) \
    {                                                                        \
      GTEST_SKIP() << "正解データが見つかりません (" << scenario << ")。"    \
                   << " python scripts/gen_nvdiffrast_data.py を実行して"    \
                      "ください。";                                          \
    }                                                                        \
  } while (0)

// ---------------------------------------------------------------------------
// 自作ラスタライザ実行ヘルパ
// ---------------------------------------------------------------------------

struct OursResult
{
  std::vector<GeometryPixel> geometry;
  std::vector<FramePixel> frame;
  std::vector<VertexGrad> grad;
  double loss;
};

/// 和損失 (L = ΣC, dL/dR=dL/dG=dL/dB=1, dL/dAlpha=0) で forward + backward を実行
static OursResult run_ours(std::vector<Vertex> &verts, std::vector<uint32_t> &indices)
{
  OursResult r;
  r.geometry.resize(kNvPixels);
  r.frame.resize(kNvPixels);
  auto mvp = identity_mvp();

  rasterizer_cpu_forward(verts, indices, mvp, kNvWidth, kNvHeight, r.geometry, r.frame);

  // dL_d_frame: RGB=1, Alpha=0（nvdiffrast は色 3ch のみ interpolate）
  std::vector<float> dL(kNvPixels * 4, 0.f);
  for (size_t i = 0; i < kNvPixels; ++i)
  {
    dL[i * 4 + 0] = 1.f;
    dL[i * 4 + 1] = 1.f;
    dL[i * 4 + 2] = 1.f;
  }

  r.grad.resize(verts.size(), VertexGrad{});
  rasterizer_cpu_backward(verts, indices, mvp, r.geometry, r.frame,
                          dL, kNvWidth, kNvHeight, r.grad);

  r.loss = 0.0;
  for (size_t i = 0; i < kNvPixels; ++i)
    r.loss += static_cast<double>(r.frame[i].color[0]) +
              static_cast<double>(r.frame[i].color[1]) +
              static_cast<double>(r.frame[i].color[2]);
  return r;
}

// ---------------------------------------------------------------------------
// T-nv-001: minimal — 順方向フレームバッファ + ジオメトリバッファ
// ---------------------------------------------------------------------------

TEST(NvdiffrastCompare, T_nv_001_Minimal_Forward)
{
  SKIP_IF_NO_REF("minimal");

  // --- 正解データ読み込み ---
  auto ref_frame_raw = read_floats(ref_dir() / "minimal_ref_frame.bin", kNvPixels * 3);
  auto ref_rast_raw = read_floats(ref_dir() / "minimal_ref_rast.bin", kNvPixels * 4);
  ASSERT_EQ(ref_frame_raw.size(), kNvPixels * 3) << "正解フレームデータの読み込み失敗";
  ASSERT_EQ(ref_rast_raw.size(), kNvPixels * 4) << "正解 rast データの読み込み失敗";

  // --- 自作ラスタライザ実行 ---
  std::vector<Vertex> verts;
  std::vector<uint32_t> indices;
  make_minimal(verts, indices);
  auto ours = run_ours(verts, indices);

  // --- フレームバッファ比較 (補間された色) ---
  int frame_match = 0;
  float frame_max_diff = 0.f;
  for (size_t i = 0; i < kNvPixels; ++i)
  {
    float ref_r = ref_frame_raw[i * 3 + 0];
    float ref_g = ref_frame_raw[i * 3 + 1];
    float ref_b = ref_frame_raw[i * 3 + 2];
    float dr = std::fabs(ours.frame[i].color[0] - ref_r);
    float dg = std::fabs(ours.frame[i].color[1] - ref_g);
    float db = std::fabs(ours.frame[i].color[2] - ref_b);
    float d = std::max({dr, dg, db});
    frame_max_diff = std::max(frame_max_diff, d);
    if (d < kFrameAbsTol)
      ++frame_match;
  }
  float match_ratio = static_cast<float>(frame_match) / static_cast<float>(kNvPixels);
  EXPECT_GE(match_ratio, kFramePixelMatchRatio)
      << "フレームバッファ: match=" << match_ratio << " max_diff=" << frame_max_diff;

  // --- ジオメトリバッファ: tri_id 比較 ---
  int tri_match = 0;
  for (size_t i = 0; i < kNvPixels; ++i)
  {
    // nvdiffrast の tri_id は float (rast_out[...,3]) → int 変換
    auto ref_tri = static_cast<uint32_t>(ref_rast_raw[i * 4 + 3]);
    if (ours.geometry[i].tri_id == ref_tri)
      ++tri_match;
  }
  float tri_ratio = static_cast<float>(tri_match) / static_cast<float>(kNvPixels);
  EXPECT_GE(tri_ratio, kFramePixelMatchRatio)
      << "tri_id 一致率: " << tri_ratio;

  // --- ジオメトリバッファ: 重心座標・深度 (描画ピクセルのみ) ---
  float max_uv_diff = 0.f;
  float max_depth_diff = 0.f;
  for (size_t i = 0; i < kNvPixels; ++i)
  {
    auto ref_tri = static_cast<uint32_t>(ref_rast_raw[i * 4 + 3]);
    if (ours.geometry[i].tri_id == 0 || ref_tri == 0 || ours.geometry[i].tri_id != ref_tri)
      continue;

    float u_nv = ref_rast_raw[i * 4 + 0];
    float v_nv = ref_rast_raw[i * 4 + 1];
    // 重心座標変換: u_ours = v_nv, v_ours = 1 - u_nv - v_nv
    float expected_u = v_nv;
    float expected_v = 1.f - u_nv - v_nv;
    max_uv_diff = std::max(max_uv_diff, std::fabs(ours.geometry[i].u - expected_u));
    max_uv_diff = std::max(max_uv_diff, std::fabs(ours.geometry[i].v - expected_v));

    float ref_depth = ref_rast_raw[i * 4 + 2];
    max_depth_diff = std::max(max_depth_diff, std::fabs(ours.geometry[i].depth - ref_depth));
  }
  EXPECT_LT(max_uv_diff, kGeomAbsTol)
      << "重心座標の最大差: " << max_uv_diff;
  EXPECT_LT(max_depth_diff, kGeomAbsTol)
      << "深度の最大差: " << max_depth_diff;

  std::printf("  [T-nv-001] minimal forward: frame_match=%.4f max_frame_diff=%.2e "
              "tri_match=%.4f max_uv=%.2e max_depth=%.2e\n",
              match_ratio, frame_max_diff, tri_ratio, max_uv_diff, max_depth_diff);
}

// ---------------------------------------------------------------------------
// T-nv-002: minimal — 逆方向頂点勾配
// ---------------------------------------------------------------------------

TEST(NvdiffrastCompare, T_nv_002_Minimal_Backward)
{
  SKIP_IF_NO_REF("minimal");

  std::vector<Vertex> verts;
  std::vector<uint32_t> indices;
  make_minimal(verts, indices);
  const size_t V = verts.size();

  auto ref_grad_raw = read_floats(ref_dir() / "minimal_ref_grad.bin", V * 4);
  ASSERT_EQ(ref_grad_raw.size(), V * 4) << "正解勾配データの読み込み失敗";

  auto ours = run_ours(verts, indices);

  // identity MVP → d_model = d_clip[:3]
  float max_abs = 0.f;
  float max_rel = 0.f;
  int pass_count = 0;
  int total = 0;
  for (size_t k = 0; k < V; ++k)
  {
    for (int d = 0; d < 3; ++d)
    {
      float ref = ref_grad_raw[k * 4 + d]; // clip 空間の xyz 勾配
      float our = ours.grad[k].d_position[d];
      float ae = std::fabs(our - ref);
      max_abs = std::max(max_abs, ae);

      bool ok;
      if (std::fabs(ref) < 1e-6f)
      {
        ok = ae < kGradAbsTol;
      }
      else
      {
        float re = ae / std::fabs(ref);
        max_rel = std::max(max_rel, re);
        ok = re < kGradRelTol;
      }
      if (ok)
        ++pass_count;
      ++total;
    }
  }
  float pass_ratio = static_cast<float>(pass_count) / static_cast<float>(total);
  EXPECT_EQ(pass_count, total)
      << "勾配比較: pass=" << pass_count << "/" << total
      << " max_abs=" << max_abs << " max_rel=" << max_rel;

  std::printf("  [T-nv-002] minimal backward: pass=%d/%d max_abs=%.2e max_rel=%.2e\n",
              pass_count, total, max_abs, max_rel);
}

// ---------------------------------------------------------------------------
// T-nv-003: two_triangles — 順方向 + 逆方向
// ---------------------------------------------------------------------------

TEST(NvdiffrastCompare, T_nv_003_TwoTriangles)
{
  SKIP_IF_NO_REF("two_triangles");

  std::vector<Vertex> verts;
  std::vector<uint32_t> indices;
  make_two_triangles(verts, indices);
  const size_t V = verts.size();

  auto ref_frame_raw = read_floats(ref_dir() / "two_triangles_ref_frame.bin", kNvPixels * 3);
  auto ref_rast_raw = read_floats(ref_dir() / "two_triangles_ref_rast.bin", kNvPixels * 4);
  auto ref_grad_raw = read_floats(ref_dir() / "two_triangles_ref_grad.bin", V * 4);
  ASSERT_EQ(ref_frame_raw.size(), kNvPixels * 3);
  ASSERT_EQ(ref_rast_raw.size(), kNvPixels * 4);
  ASSERT_EQ(ref_grad_raw.size(), V * 4);

  auto ours = run_ours(verts, indices);

  // --- フレーム比較 ---
  int frame_match = 0;
  float frame_max = 0.f;
  for (size_t i = 0; i < kNvPixels; ++i)
  {
    float d = 0.f;
    for (int c = 0; c < 3; ++c)
      d = std::max(d, std::fabs(ours.frame[i].color[c] - ref_frame_raw[i * 3 + c]));
    frame_max = std::max(frame_max, d);
    if (d < kFrameAbsTol)
      ++frame_match;
  }
  float fm = static_cast<float>(frame_match) / static_cast<float>(kNvPixels);
  EXPECT_GE(fm, kFramePixelMatchRatio)
      << "two_triangles frame: match=" << fm << " max=" << frame_max;

  // --- tri_id 比較 ---
  int tri_match = 0;
  for (size_t i = 0; i < kNvPixels; ++i)
  {
    auto ref_tri = static_cast<uint32_t>(ref_rast_raw[i * 4 + 3]);
    if (ours.geometry[i].tri_id == ref_tri)
      ++tri_match;
  }
  float tr = static_cast<float>(tri_match) / static_cast<float>(kNvPixels);
  EXPECT_GE(tr, kFramePixelMatchRatio)
      << "two_triangles tri_id: " << tr;

  // --- 深度テスト: 手前 (tri_id=2, z=0.3) が奥 (tri_id=1, z=0.8) に優先 ---
  bool front_exists = false;
  bool back_only_exists = false;
  for (size_t i = 0; i < kNvPixels; ++i)
  {
    if (ours.geometry[i].tri_id == 2)
      front_exists = true;
    if (ours.geometry[i].tri_id == 1)
      back_only_exists = true;
  }
  EXPECT_TRUE(front_exists) << "手前の三角形 (tri_id=2) が描画されるべき";
  EXPECT_TRUE(back_only_exists) << "奥の三角形のみのピクセルも存在するべき";

  // --- 勾配比較 ---
  int grad_pass = 0;
  int grad_total = 0;
  float grad_max_abs = 0.f;
  for (size_t k = 0; k < V; ++k)
  {
    for (int d = 0; d < 3; ++d)
    {
      float ref = ref_grad_raw[k * 4 + d];
      float our = ours.grad[k].d_position[d];
      float ae = std::fabs(our - ref);
      grad_max_abs = std::max(grad_max_abs, ae);
      bool ok = (std::fabs(ref) < 1e-6f) ? (ae < kGradAbsTol) : (ae / std::fabs(ref) < kGradRelTol);
      if (ok)
        ++grad_pass;
      ++grad_total;
    }
  }
  float gp = static_cast<float>(grad_pass) / static_cast<float>(grad_total);
  EXPECT_EQ(grad_pass, grad_total)
      << "two_triangles grad: pass=" << gp << " max_abs=" << grad_max_abs;

  std::printf("  [T-nv-003] two_triangles: frame=%.4f tri=%.4f grad=%d/%d max_grad=%.2e\n",
              fm, tr, grad_pass, grad_total, grad_max_abs);
}

// ---------------------------------------------------------------------------
// T-nv-004: grid — 多数三角形の順方向
// ---------------------------------------------------------------------------

TEST(NvdiffrastCompare, T_nv_004_Grid_Forward)
{
  SKIP_IF_NO_REF("grid");

  std::vector<Vertex> verts;
  std::vector<uint32_t> indices;
  make_grid(verts, indices, 4);

  auto ref_frame_raw = read_floats(ref_dir() / "grid_ref_frame.bin", kNvPixels * 3);
  auto ref_rast_raw = read_floats(ref_dir() / "grid_ref_rast.bin", kNvPixels * 4);
  ASSERT_EQ(ref_frame_raw.size(), kNvPixels * 3);
  ASSERT_EQ(ref_rast_raw.size(), kNvPixels * 4);

  auto ours = run_ours(verts, indices);

  // --- フレーム比較 ---
  int frame_match = 0;
  float frame_max = 0.f;
  for (size_t i = 0; i < kNvPixels; ++i)
  {
    float d = 0.f;
    for (int c = 0; c < 3; ++c)
      d = std::max(d, std::fabs(ours.frame[i].color[c] - ref_frame_raw[i * 3 + c]));
    frame_max = std::max(frame_max, d);
    if (d < kFrameAbsTol)
      ++frame_match;
  }
  float fm = static_cast<float>(frame_match) / static_cast<float>(kNvPixels);
  EXPECT_GE(fm, kFramePixelMatchRatio)
      << "grid frame: match=" << fm << " max=" << frame_max;

  // --- tri_id 比較 ---
  int tri_match = 0;
  for (size_t i = 0; i < kNvPixels; ++i)
  {
    auto ref_tri = static_cast<uint32_t>(ref_rast_raw[i * 4 + 3]);
    if (ours.geometry[i].tri_id == ref_tri)
      ++tri_match;
  }
  float tr = static_cast<float>(tri_match) / static_cast<float>(kNvPixels);
  EXPECT_GE(tr, kFramePixelMatchRatio)
      << "grid tri_id: " << tr;

  // --- 複数三角形が描画されていること ---
  std::set<uint32_t> unique_tris;
  for (size_t i = 0; i < kNvPixels; ++i)
    if (ours.geometry[i].tri_id != 0)
      unique_tris.insert(ours.geometry[i].tri_id);
  EXPECT_GT(unique_tris.size(), 1u) << "grid: 複数三角形が描画されるべき";

  std::printf("  [T-nv-004] grid forward: frame=%.4f tri=%.4f unique_tris=%zu\n",
              fm, tr, unique_tris.size());
}
