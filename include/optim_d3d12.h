/**
 * @file optim_d3d12.h
 * @brief D3D12 全 GPU 最適化ループ
 *
 * ラスタライズ＋アンチエイリアスのフォワード・バックワードに加え、
 * MSE 損失計算・勾配計算・SGD 頂点更新を全て GPU 上で実行する。
 *
 * N 反復を単一の D3D12 コマンドリストで記録・実行し、
 * 毎反復の PCIe 転送をゼロにする。CPU-GPU 転送は初期データアップロードと
 * 最終結果（損失値・頂点）の readback のみ。
 *
 * 使用フロー:
 *   1. optim_d3d12_create(W, H)         // D3D12 初期化
 *   2. optim_d3d12_set_scene(...)        // 頂点・インデックス・MVP アップロード
 *   3. optim_d3d12_set_target(...)       // ターゲット画像アップロード
 *   4. float loss = optim_d3d12_run(...) // N 反復を GPU 上で実行
 *   5. optim_d3d12_read_vertices(...)    // 最適化後の頂点を取得（任意）
 */
#pragma once

#include "types.h"
#include <memory>
#include <span>

namespace diffrast
{

  struct OptimD3D12;

  struct OptimD3D12Deleter
  {
    void operator()(OptimD3D12 *p) const;
  };

  using OptimD3D12UniquePtr = std::unique_ptr<OptimD3D12, OptimD3D12Deleter>;

  /**
   * @brief D3D12 全 GPU 最適化ループを生成する
   * @param width フレーム幅（ピクセル）
   * @param height フレーム高さ（ピクセル）
   * @return 所有権を持つ unique_ptr。GPU 初期化失敗時も非 null だが run は no-op
   */
  OptimD3D12UniquePtr optim_d3d12_create(int width, int height);

  /**
   * @brief シーンデータ（頂点・インデックス・MVP）をGPUにアップロードする
   *
   * 頂点データは GPU DEFAULT ヒープにコピーされ、最適化中に vertex_update
   * シェーダーで直接更新される。繰り返し呼び出すことで頂点を再初期化できる。
   */
  void optim_d3d12_set_scene(
      OptimD3D12 &r,
      std::span<const Vertex> vertices,
      std::span<const uint32_t> indices,
      std::span<const float, 16> model_view_proj_4x4);

  /**
   * @brief ターゲット画像をGPUにアップロードする
   *
   * MSE 損失計算の基準となる画像。RGBA float (width*height*4 要素)。
   * set_scene の後に呼ぶこと。
   */
  void optim_d3d12_set_target(
      OptimD3D12 &r,
      std::span<const float> target_rgba);

  /**
   * @brief N 反復の最適化ループを全 GPU 上で実行する
   *
   * 1反復 = Rasterize → AA → Merge → Loss/Grad → AA Bwd → Merge Bwd → Rast Bwd → SGD
   * 全 N 反復を 1 コマンドリストで記録し、1 回の ExecuteCommandLists で実行。
   * 最終反復の MSE 損失値を返す。
   *
   * @param r 最適化コンテキスト
   * @param num_iterations 反復回数
   * @param learning_rate SGD 学習率
   * @return 最終反復の MSE 損失値。GPU 未初期化時は -1.0f
   */
  float optim_d3d12_run(
      OptimD3D12 &r,
      int num_iterations,
      float learning_rate);

  /**
   * @brief GPU 上の現在の頂点を CPU に読み戻す
   *
   * 最適化後の頂点位置を確認するために使用。
   */
  void optim_d3d12_read_vertices(
      OptimD3D12 &r,
      std::span<Vertex> out_vertices);

} // namespace diffrast
