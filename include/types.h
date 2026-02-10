/**
 * @file types.h
 * @brief 微分可能ラスタライザ用の共通データ型（CPU/GPU 同一レイアウト）
 *
 * 第22章 22.3.6 データ構造定義に従い、頂点・ジオメトリバッファ・フレームバッファ・
 * 勾配用の構造体および型エイリアスを定義する。パディングにより 16 バイト境界を維持する。
 */
#pragma once

#include <cstdint>

namespace diffrast
{

  /**
   * @brief 頂点データ（位置・色・UV・法線）
   *
   * 位置・色・UV・法線の各配列とパディングで 16 バイトアラインを満たす。
   * CPU 側のラスタライザおよび D3D12/HLSL で同一レイアウトとして扱う。
   */
  struct Vertex
  {
    float position[3]; //< 位置 (x, y, z)
    float _pad1;       //< 16 バイトアライン用パディング
    float color[3];    //< 色 (R, G, B)
    float _pad2;       //< 16 バイトアライン用パディング
    float uv[2];       //< テクスチャ座標 (u, v)
    float _pad3[2];    //< 16 バイトアライン用パディング
    float normal[3];   //< 法線 (nx, ny, nz)
    float _pad4;       //< 16 バイトアライン用パディング
  };

  /**
   * @brief ジオメトリバッファの 1 ピクセル（三角形 ID・重心座標・深度）
   *
   * フォワードパスでラスタライザが書き込む中間結果。u, v は重心座標、深度、
   * 三角形 ID を保持する。
   */
  struct GeometryPixel
  {
    float u;          //< 重心座標 u
    float v;          //< 重心座標 v
    float depth;      //< 深度
    uint32_t tri_id;  //< 三角形 ID
  };

  /**
   * @brief フレームバッファの 1 ピクセル（色・アルファ）
   *
   * フォワードパスの最終出力。色（RGB）とアルファ値を保持する。
   */
  struct FramePixel
  {
    float color[3];  //< 色 (R, G, B)
    float alpha;     //< アルファ値
  };

  /**
   * @brief 頂点に対する勾配（Vertex の各フィールドの微分）
   *
   * バックワードパスで頂点の位置・色・UV・法線へ逆伝播する勾配を格納する。
   * Vertex と同じパディングでレイアウトを揃える。
   */
  struct VertexGrad
  {
    float d_position[3];  //< 位置の勾配
    float _pad1;          //< 16 バイトアライン用パディング
    float d_color[3];     //< 色の勾配
    float _pad2;          //< 16 バイトアライン用パディング
    float d_uv[2];        //< テクスチャ座標の勾配
    float _pad3[2];       //< 16 バイトアライン用パディング
    float d_normal[3];    //< 法線の勾配
    float _pad4;          //< 16 バイトアライン用パディング
  };

  /** @brief ジオメトリバッファ。GeometryPixel の配列（ラスタライズ中間結果）を指す。 */
  using GeometryBuffer = GeometryPixel *;

  /** @brief フレームバッファ。FramePixel の配列（最終描画結果）を指す。 */
  using FrameBuffer = FramePixel *;

} // namespace diffrast
