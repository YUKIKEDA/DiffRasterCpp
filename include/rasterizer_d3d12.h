/**
 * @file rasterizer_d3d12.h
 * @brief D3D12 実装の微分可能ラスタライザ（フォワード・バックワード）
 *
 * 作成したラスタライザは std::unique_ptr で管理し、スコープを抜けると自動解放される。
 * バッファは std::span で渡す。
 */
#pragma once

#include "types.h"
#include <memory>
#include <span>

namespace diffrast
{

  struct RasterizerD3D12;

  /** @brief 不透明型の破棄を .cpp 側で行うためのカスタム Deleter（不完全型の unique_ptr 用） */
  struct RasterizerD3D12Deleter
  {
    void operator()(RasterizerD3D12 *p) const;
  };

  /** @brief D3D12 ラスタライザの所有権。破棄時に Deleter が .cpp で定義されるためヘッダのみで安全。 */
  using RasterizerD3D12UniquePtr = std::unique_ptr<RasterizerD3D12, RasterizerD3D12Deleter>;

  /**
   * @brief D3D12 ラスタライザを生成する
   * @param width フレーム幅（ピクセル）
   * @param height フレーム高さ（ピクセル）
   * @return 所有権を持つ unique_ptr。不要になったらスコープを抜けるか reset する
   */
  RasterizerD3D12UniquePtr rasterizer_d3d12_create(int width, int height);

  /**
   * @brief D3D12 ラスタライザのフォワードパス
   * @param r ラスタライザ（create で得た参照）
   * @param vertices 頂点配列
   * @param indices 三角形インデックス（3 要素 × 三角形数）
   * @param model_view_proj_4x4 4×4 モデルビュー射影行列（行優先 16 要素）
   * @param out_geometry 出力用ジオメトリバッファ（size() == width×height）
   * @param out_frame 出力用フレームバッファ（size() == width×height）
   */
  void rasterizer_d3d12_forward(
      RasterizerD3D12 &r,
      std::span<const Vertex> vertices,
      std::span<const uint32_t> indices,
      std::span<const float, 16> model_view_proj_4x4,
      std::span<GeometryPixel> out_geometry,
      std::span<FramePixel> out_frame);

  /**
   * @brief D3D12 ラスタライザのバックワードパス
   * @param r ラスタライザ
   * @param dL_d_frame 損失のフレームバッファ各ピクセルに対する勾配（RGBA）
   * @param vertex_grad 出力用頂点勾配配列（ゼロ初期化推奨）
   */
  void rasterizer_d3d12_backward(
      RasterizerD3D12 &r,
      std::span<const float> dL_d_frame,
      std::span<VertexGrad> vertex_grad);

} // namespace diffrast
