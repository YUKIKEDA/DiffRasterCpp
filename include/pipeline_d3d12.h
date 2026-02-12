/**
 * @file pipeline_d3d12.h
 * @brief D3D12 統合パイプライン（ラスタライズ＋アンチエイリアス）
 *
 * rasterizer_d3d12 と antialias_d3d12 を単一 D3D12 デバイス・コマンドリストに統合し、
 * 中間バッファ（geometry, frame）を GPU 上に保持することで CPU-GPU ラウンドトリップを
 * 排除する。フォワード・バックワードそれぞれ 1 回のコマンドリスト実行で完結する。
 *
 * 作成したモジュールは std::unique_ptr で管理し、スコープを抜けると自動解放される。
 */
#pragma once

#include "types.h"
#include <memory>
#include <span>

namespace diffrast
{

  struct PipelineD3D12;

  struct PipelineD3D12Deleter
  {
    void operator()(PipelineD3D12 *p) const;
  };

  using PipelineD3D12UniquePtr = std::unique_ptr<PipelineD3D12, PipelineD3D12Deleter>;

  /**
   * @brief D3D12 統合パイプラインを生成する
   * @param width フレーム幅（ピクセル）
   * @param height フレーム高さ（ピクセル）
   * @return 所有権を持つ unique_ptr。GPU 初期化失敗時も非 null だが forward/backward は no-op
   */
  PipelineD3D12UniquePtr pipeline_d3d12_create(int width, int height);

  /**
   * @brief 統合フォワードパス（ラスタライズ + アンチエイリアス）
   *
   * vertices/indices/MVP を一度だけ GPU にアップロードし、ラスタライズ→AA→マージを
   * 1 コマンドリストで実行。最終 AA 済みフレームのみ CPU に readback する。
   * geometry/frame は GPU 上に保持され、backward で再利用される。
   *
   * @param r パイプライン
   * @param vertices 頂点配列
   * @param indices 三角形インデックス
   * @param model_view_proj_4x4 MVP 行列（16 要素）
   * @param out_aa_frame 出力先の AA 済みフレームバッファ（size == width*height）
   */
  void pipeline_d3d12_forward(
      PipelineD3D12 &r,
      std::span<const Vertex> vertices,
      std::span<const uint32_t> indices,
      std::span<const float, 16> model_view_proj_4x4,
      std::span<FramePixel> out_aa_frame);

  /**
   * @brief 統合バックワードパス（AA バックワード + ラスタライザバックワード）
   *
   * dL_d_aa_frame のみ GPU にアップロードし、AA backward→マージ→ラスタライザ backward を
   * 1 コマンドリストで実行。最終頂点勾配のみ CPU に readback する。
   * forward で GPU 上に保持された geometry/frame を再利用する。
   *
   * @param r パイプライン
   * @param dL_d_aa_frame AA 済みフレームに対する損失勾配（width*height*4 floats, RGBA）
   * @param vertex_grad 出力: 頂点勾配（ゼロ初期化推奨、上書きされる）
   */
  void pipeline_d3d12_backward(
      PipelineD3D12 &r,
      std::span<const float> dL_d_aa_frame,
      std::span<VertexGrad> vertex_grad);

} // namespace diffrast
