/**
 * @file rasterizer_cpu.cpp
 * @brief CPU 微分可能ラスタライザの実装（フォワード・バックワード）
 *
 * 現状はスケルトン実装。フォワードではジオメトリ/フレームバッファをクリアするのみ。
 * バックワードでは頂点勾配への加算は行わない（呼び出し側でゼロ初期化済みを前提）。
 */
#include "rasterizer_cpu.h"
#include <algorithm>

namespace diffrast
{

  /**
   * @brief CPU ラスタライザのフォワードパス（実装）
   *
   * 頂点を MVP 変換し三角形をラスタライズし、ジオメトリバッファ・フレームバッファに書き込む。
   * 現状はスケルトン：実際のラスタライズは行わず、両バッファをデフォルト値でクリアする。
   *
   * @param vertices 頂点配列（位置・色・UV・法線）
   * @param indices 三角形インデックス（3 要素 × 三角形数）
   * @param model_view_proj_4x4 4×4 モデルビュー射影行列（行優先 16 要素）
   * @param width フレーム幅（ピクセル）
   * @param height フレーム高さ（ピクセル）
   * @param out_geometry 出力用ジオメトリバッファ（size() == width×height を推奨）
   * @param out_frame 出力用フレームバッファ（size() == width×height を推奨）
   */
  void rasterizer_cpu_forward(
      std::span<const Vertex> /*vertices*/,
      std::span<const uint32_t> /*indices*/,
      std::span<const float, 16> /*model_view_proj_4x4*/,
      int width,
      int height,
      std::span<GeometryPixel> out_geometry,
      std::span<FramePixel> out_frame)
  {
    // width×height と各バッファ長の最小値でループし、範囲外アクセスを防ぐ
    const size_t n = std::min({ static_cast<size_t>(width) * static_cast<size_t>(height),
                                out_geometry.size(),
                                out_frame.size() });
    for (size_t i = 0; i < n; ++i)
    {
      out_geometry[i].u = 0.f;
      out_geometry[i].v = 0.f;
      out_geometry[i].depth = 1.f;
      out_geometry[i].tri_id = 0;
      out_frame[i].color[0] = 0.f;
      out_frame[i].color[1] = 0.f;
      out_frame[i].color[2] = 0.f;
      out_frame[i].alpha = 0.f;
    }
  }

  /**
   * @brief CPU ラスタライザのバックワードパス（実装）
   *
   * フレームバッファに対する損失勾配から頂点勾配を逆伝播する。
   * 現状はスケルトン：頂点勾配への加算は行わない。呼び出し側で vertex_grad をゼロ初期化しておくこと。
   *
   * @param vertices フォワードで使用した頂点配列
   * @param indices フォワードで使用した三角形インデックス
   * @param geometry フォワードで出力したジオメトリバッファ
   * @param frame フォワードで出力したフレームバッファ
   * @param dL_d_frame 損失のフレームバッファ各ピクセルに対する勾配（RGBA、width×height×4 要素）
   * @param width フレーム幅（ピクセル）
   * @param height フレーム高さ（ピクセル）
   * @param vertex_grad 出力用頂点勾配配列（ゼロ初期化済みを前提）
   */
  void rasterizer_cpu_backward(
      std::span<const Vertex> /*vertices*/,
      std::span<const uint32_t> /*indices*/,
      std::span<const GeometryPixel> /*geometry*/,
      std::span<const FramePixel> /*frame*/,
      std::span<const float> /*dL_d_frame*/,
      int /*width*/,
      int /*height*/,
      std::span<VertexGrad> /*vertex_grad*/)
  {
    // 呼び出し側でゼロ初期化済みを前提。本スケルトンでは加算しない。
  }

} // namespace diffrast
