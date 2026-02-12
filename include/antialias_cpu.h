/**
 * @file antialias_cpu.h
 * @brief シルエット勾配のための微分可能アンチエイリアシング（CPU 実装）
 *
 * ラスタライザの出力に対するポストプロセスとして、シルエットエッジ（隣接ピクセル間で
 * tri_id が異なる境界）を検出し、ピクセル色を滑らかにブレンドする。これにより、
 * メッシュのシルエット（輪郭）の変化に対する解析的勾配が得られる。
 *
 * nvdiffrast の antialias 操作に相当する。フォワードではエッジ近傍のピクセル色を
 * ブレンドし、バックワードではブレンド係数（エッジとピクセルの距離）を介して
 * 頂点位置への勾配（シルエット勾配）を算出する。
 *
 * 使用の流れ:
 *   1. rasterizer_cpu_forward → geometry, frame
 *   2. antialias_cpu_forward(geometry, frame, ...) → aa_frame
 *   3. 損失計算: L = f(aa_frame), dL/d_aa_frame を求める
 *   4. antialias_cpu_backward(..., dL_d_aa_frame) → dL_d_frame, vertex_grad（シルエット成分）
 *   5. rasterizer_cpu_backward(..., dL_d_frame) → vertex_grad に内部勾配を加算
 */
#pragma once

#include "types.h"
#include <span>

namespace diffrast
{

  /**
   * @brief シルエットアンチエイリアシングのフォワードパス
   *
   * 隣接ピクセル間で tri_id が異なる境界（シルエットエッジ）を検出し、
   * エッジとピクセル中心の距離に基づいてピクセル色をブレンドする。
   * 内部のピクセルは変化せず、境界ピクセルのみ修正される。
   *
   * @param geometry フォワードで得たジオメトリバッファ（tri_id を参照）
   * @param frame フォワードで得たフレームバッファ（ブレンド元の色）
   * @param vertices 頂点配列（スクリーン座標の再計算用）
   * @param indices 三角形インデックス（シルエットエッジの辺を特定するため）
   * @param model_view_proj_4x4 MVP 行列（列優先 16 要素、フォワードと同一）
   * @param width フレーム幅（ピクセル）
   * @param height フレーム高さ（ピクセル）
   * @param out_frame 出力先のアンチエイリアス済みフレームバッファ
   *                  （frame と同一バッファは不可。サイズは width×height 以上）
   */
  void antialias_cpu_forward(
      std::span<const GeometryPixel> geometry,
      std::span<const FramePixel> frame,
      std::span<const Vertex> vertices,
      std::span<const uint32_t> indices,
      std::span<const float, 16> model_view_proj_4x4,
      int width,
      int height,
      std::span<FramePixel> out_frame);

  /**
   * @brief シルエットアンチエイリアシングのバックワードパス
   *
   * AA 済みフレームバッファに対する損失勾配 dL_d_aa_frame から、以下を計算する。
   *   (1) 元のフレームバッファへの勾配 dL_d_frame（rasterizer_cpu_backward の入力用）
   *   (2) 頂点位置へのシルエット勾配（vertex_grad に加算）
   *
   * vertex_grad には加算されるため、呼び出し前にゼロ初期化しておくこと。
   * rasterizer_cpu_backward で得た内部勾配と合わせて使う場合は、
   * antialias_cpu_backward → rasterizer_cpu_backward の順に同じ vertex_grad に加算する。
   *
   * @param geometry フォワードで得たジオメトリバッファ
   * @param frame フォワードで得たフレームバッファ（AA 前の元の色）
   * @param vertices 頂点配列
   * @param indices 三角形インデックス
   * @param model_view_proj_4x4 MVP 行列（列優先 16 要素）
   * @param dL_d_aa_frame AA 済みフレームに対する損失勾配（width×height×4、RGBA）
   * @param width フレーム幅
   * @param height フレーム高さ
   * @param dL_d_frame 出力: 元フレームバッファへの勾配（width×height×4、RGBA）
   * @param vertex_grad 出力: 頂点勾配（シルエット成分を加算）
   */
  void antialias_cpu_backward(
      std::span<const GeometryPixel> geometry,
      std::span<const FramePixel> frame,
      std::span<const Vertex> vertices,
      std::span<const uint32_t> indices,
      std::span<const float, 16> model_view_proj_4x4,
      std::span<const float> dL_d_aa_frame,
      int width,
      int height,
      std::span<float> dL_d_frame,
      std::span<VertexGrad> vertex_grad);

} // namespace diffrast
