/**
 * @file rasterizer_d3d12.cpp
 * @brief D3D12 微分可能ラスタライザの実装（作成・フォワード・バックワード）
 *
 * 現状はスケルトン実装。フォワードではバッファが空でなければ早期 return するのみ。
 * バックワードでは頂点勾配への加算は行わない。D3D12 デバイス・キューは未初期化。
 */
#include "rasterizer_d3d12.h"

#if defined(_WIN32) || defined(_WIN64)
#include <d3d12.h>
#include <dxgi1_6.h>
#endif

#include <cstdlib>
#include <cstring>
#include <memory>

namespace diffrast
{

  /** @brief D3D12 ラスタライザの内部状態（幅・高さ・デバイス・コマンドキュー等） */
  struct RasterizerD3D12
  {
    int width;
    int height;
#if defined(_WIN32) || defined(_WIN64)
    // スケルトン: デバイス・キュー等は未初期化。実装時に追加する。
    ID3D12Device *device = nullptr;
    ID3D12CommandQueue *queue = nullptr;
#endif
    ~RasterizerD3D12();
  };

  /** @brief D3D12 リソース（キュー・デバイス）を解放する。 */
  RasterizerD3D12::~RasterizerD3D12()
  {
#if defined(_WIN32) || defined(_WIN64)
    if (queue)
      queue->Release();
    if (device)
      device->Release();
#endif
  }

  void RasterizerD3D12Deleter::operator()(RasterizerD3D12 *p) const
  {
    delete p;
  }

  /**
   * @brief D3D12 ラスタライザを生成する（実装）
   *
   * 幅・高さを記録した unique_ptr を返す。現状は D3D12 デバイス・キューは未作成。
   *
   * @param width フレーム幅（ピクセル）
   * @param height フレーム高さ（ピクセル）
   * @return 所有権を持つ unique_ptr。スコープを抜けるか reset で解放される
   */
  RasterizerD3D12UniquePtr rasterizer_d3d12_create(int width, int height)
  {
    auto r = RasterizerD3D12UniquePtr(new RasterizerD3D12());
    r->width = width;
    r->height = height;
#if defined(_WIN32) || defined(_WIN64)
    (void)r;
    // TODO: D3D12CreateDevice, CreateCommandQueue 等
#endif
    return r;
  }

  /**
   * @brief D3D12 ラスタライザのフォワードパス（実装）
   *
   * 頂点を MVP 変換し三角形をラスタライズし、ジオメトリバッファ・フレームバッファに書き込む。
   * 現状はスケルトン：out_geometry または out_frame が空なら即 return、それ以外は何も描画しない。
   *
   * @param r ラスタライザ（create で得たオブジェクトへの参照）
   * @param vertices 頂点配列
   * @param indices 三角形インデックス（3 要素 × 三角形数）
   * @param model_view_proj_4x4 4×4 モデルビュー射影行列（行優先 16 要素）
   * @param out_geometry 出力用ジオメトリバッファ（size() == width×height を推奨）
   * @param out_frame 出力用フレームバッファ（size() == width×height を推奨）
   */
  void rasterizer_d3d12_forward(
      RasterizerD3D12 & /*r*/,
      std::span<const Vertex> /*vertices*/,
      std::span<const uint32_t> /*indices*/,
      std::span<const float, 16> /*model_view_proj_4x4*/,
      std::span<GeometryPixel> out_geometry,
      std::span<FramePixel> out_frame)
  {
    if (out_geometry.empty() || out_frame.empty())
      return;
    // スケルトン: 何も描画せず背景でクリアするだけ（サイズは呼び出し側が保証）
    (void)out_geometry;
    (void)out_frame;
  }

  /**
   * @brief D3D12 ラスタライザのバックワードパス（実装）
   *
   * フレームバッファに対する損失勾配から頂点勾配を逆伝播する。
   * 現状はスケルトン：頂点勾配への加算は行わない。
   *
   * @param r ラスタライザ
   * @param dL_d_frame 損失のフレームバッファ各ピクセルに対する勾配（RGBA）
   * @param vertex_grad 出力用頂点勾配配列（ゼロ初期化推奨）
   */
  void rasterizer_d3d12_backward(
      RasterizerD3D12 & /*r*/,
      std::span<const float> /*dL_d_frame*/,
      std::span<VertexGrad> /*vertex_grad*/)
  {
    // スケルトン: 何もしない
  }

} // namespace diffrast
