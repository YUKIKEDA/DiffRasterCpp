/**
 * @file antialias_d3d12.h
 * @brief D3D12 実装のシルエットアンチエイリアシング（フォワード・バックワード）
 *
 * 作成したモジュールは std::unique_ptr で管理し、スコープを抜けると自動解放される。
 * バッファは std::span で渡す。
 */
#pragma once

#include "types.h"
#include <memory>
#include <span>

namespace diffrast
{

  struct AntialiasD3D12;

  /** @brief 不透明型の破棄を .cpp 側で行うためのカスタム Deleter（不完全型の unique_ptr 用） */
  struct AntialiasD3D12Deleter
  {
    void operator()(AntialiasD3D12 *p) const;
  };

  /** @brief D3D12 アンチエイリアスの所有権。破棄時に Deleter が .cpp で定義されるためヘッダのみで安全。 */
  using AntialiasD3D12UniquePtr = std::unique_ptr<AntialiasD3D12, AntialiasD3D12Deleter>;

  /**
   * @brief D3D12 アンチエイリアスモジュールを生成する
   * @param width フレーム幅（ピクセル）
   * @param height フレーム高さ（ピクセル）
   * @return 所有権を持つ unique_ptr。不要になったらスコープを抜けるか reset する
   */
  AntialiasD3D12UniquePtr antialias_d3d12_create(int width, int height);

  /**
   * @brief D3D12 アンチエイリアスのフォワードパス
   *
   * geometry/frame を GPU へアップロードし、シルエット境界でのブレンド補正を
   * コンピュートシェーダーで算出。結果を out_frame に書き込む。
   *
   * @param r アンチエイリアスモジュール（create で得た参照）
   * @param geometry フォワードで得たジオメトリバッファ（tri_id を参照）
   * @param frame フォワードで得たフレームバッファ（ブレンド元の色）
   * @param vertices 頂点配列（スクリーン座標の再計算用）
   * @param indices 三角形インデックス
   * @param model_view_proj_4x4 MVP 行列（列優先 16 要素）
   * @param out_frame 出力先のアンチエイリアス済みフレームバッファ
   */
  void antialias_d3d12_forward(
      AntialiasD3D12 &r,
      std::span<const GeometryPixel> geometry,
      std::span<const FramePixel> frame,
      std::span<const Vertex> vertices,
      std::span<const uint32_t> indices,
      std::span<const float, 16> model_view_proj_4x4,
      std::span<FramePixel> out_frame);

  /**
   * @brief D3D12 アンチエイリアスのバックワードパス
   *
   * AA 済みフレームに対する損失勾配から、元フレームへの勾配 dL_d_frame と
   * 頂点位置へのシルエット勾配を算出する。vertex_grad にはシルエット成分が加算される。
   *
   * @param r アンチエイリアスモジュール
   * @param geometry フォワードで得たジオメトリバッファ
   * @param frame フォワードで得たフレームバッファ（AA 前の元の色）
   * @param vertices 頂点配列
   * @param indices 三角形インデックス
   * @param model_view_proj_4x4 MVP 行列（列優先 16 要素）
   * @param dL_d_aa_frame AA 済みフレームに対する損失勾配（width×height×4、RGBA）
   * @param dL_d_frame 出力: 元フレームバッファへの勾配（width×height×4、RGBA）
   * @param vertex_grad 出力: 頂点勾配（シルエット成分を加算）
   */
  void antialias_d3d12_backward(
      AntialiasD3D12 &r,
      std::span<const GeometryPixel> geometry,
      std::span<const FramePixel> frame,
      std::span<const Vertex> vertices,
      std::span<const uint32_t> indices,
      std::span<const float, 16> model_view_proj_4x4,
      std::span<const float> dL_d_aa_frame,
      std::span<float> dL_d_frame,
      std::span<VertexGrad> vertex_grad);

} // namespace diffrast
