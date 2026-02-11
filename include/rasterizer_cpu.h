/**
 * @file rasterizer_cpu.h
 * @brief CPU 実装の微分可能ラスタライザ（フォワード・バックワード）
 *
 * 頂点・インデックス・MVP 行列からラスタライズを行い、ジオメトリバッファと
 * フレームバッファを出力する。バックワードではフレームバッファの勾配から
 * 頂点勾配を逆伝播する。
 */
#pragma once

#include "types.h"
#include <span>

namespace diffrast
{

  /**
   * @brief CPU ラスタライザのフォワードパス
   *
   * 頂点を MVP 変換し、三角形をラスタライズしてジオメトリバッファ（重心座標・深度・三角形 ID）
   * とフレームバッファ（色・アルファ）を書き込む。
   *
   * @param vertices 頂点配列（位置・色・UV・法線）
   * @param indices 三角形インデックス（3 要素 × 三角形数）
   * @param model_view_proj_4x4 4×4 モデルビュー射影行列（行優先 16 要素）
   * @param width フレーム幅（ピクセル）
   * @param height フレーム高さ（ピクセル）
   * @param out_geometry 出力用ジオメトリバッファ（size() == width×height）
   * @param out_frame 出力用フレームバッファ（size() == width×height）
   */
  void rasterizer_cpu_forward(
      std::span<const Vertex> vertices,
      std::span<const uint32_t> indices,
      std::span<const float, 16> model_view_proj_4x4,
      int width,
      int height,
      std::span<GeometryPixel> out_geometry,
      std::span<FramePixel> out_frame);

  /**
   * @brief CPU ラスタライザのバックワードパス
   *
   * フレームバッファに対する損失勾配 dL_d_frame から、フォワードで使用した
   * ジオメトリ・フレーム情報を用いて頂点勾配を逆伝播し、vertex_grad に書き込む。
   * 逆伝播にはスクリーン座標→クリップ空間→モデル空間の変換が必要なため MVP を受け取る。
   *
   * @param vertices フォワードで使用した頂点配列
   * @param indices フォワードで使用した三角形インデックス
   * @param model_view_proj_4x4 4×4 モデルビュー射影行列（列優先 16 要素、フォワードと同一のもの）
   * @param geometry フォワードで出力したジオメトリバッファ
   * @param frame フォワードで出力したフレームバッファ
   * @param dL_d_frame 損失のフレームバッファ各ピクセルに対する勾配（size() == width×height×4、RGBA）
   * @param width フレーム幅（ピクセル）
   * @param height フレーム高さ（ピクセル）
   * @param vertex_grad 出力用頂点勾配配列（呼び出し側でゼロ初期化推奨）
   */
  void rasterizer_cpu_backward(
      std::span<const Vertex> vertices,
      std::span<const uint32_t> indices,
      std::span<const float, 16> model_view_proj_4x4,
      std::span<const GeometryPixel> geometry,
      std::span<const FramePixel> frame,
      std::span<const float> dL_d_frame,
      int width,
      int height,
      std::span<VertexGrad> vertex_grad);

} // namespace diffrast
