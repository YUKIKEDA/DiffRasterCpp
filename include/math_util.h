#pragma once

#include <array>
#include <Eigen/Dense>

namespace diffrast
{

  /** 2 要素の float 配列（例: スクリーン座標 xy, NDC xy） */
  using Float2 = std::array<float, 2>;
  /** 4 要素の float 配列（例: 同次座標 xyzw、ベクトル） */
  using Float4 = std::array<float, 4>;
  /** 列優先 4x4 行列を表す 16 要素の float 配列 */
  using Float4x4 = std::array<float, 16>;

  /**
   * @brief 行列・ベクトル演算および MVP 変換のユーティリティ（第22章 22.3.5）
   *
   * 頂点のモデル空間からクリップ空間への変換、NDC からスクリーン座標への変換、
   * および 4x4 行列・4 要素ベクトルの演算を提供する。実装は math_util.cpp にあり、
   * Eigen（Eigen::Matrix4f, Eigen::Vector4f）を用いて計算する。
   *
   * 4x4 行列はすべて列優先（column-major）で格納する。このレイアウトは Eigen の
   * デフォルトであり、HLSL の float4x4 および D3D12 の定数バッファレイアウトと
   * 一致する。配列の並びは [col0, col1, col2, col3] すなわち
   * [m00,m10,m20,m30, m01,m11,m21,m31, m02,m12,m22,m32, m03,m13,m23,m33] である。
   */

  /**
   * @brief 4x4 行列の積を計算し、結果を指定バッファに書き込む。
   *
   * 計算式は out_4x4 = A_4x4 * B_4x4（行列の乗算順）。A, B とも列優先 16 要素の
   * float 配列で、out_4x4 にも列優先で 16 要素を書き込む。参照渡しのため nullptr は存在しない。
   *
   * @param out_4x4 積の結果を格納する 16 要素配列（参照）。
   * @param A_4x4   左辺の 4x4 行列（列優先、16 要素）。参照渡し。
   * @param B_4x4   右辺の 4x4 行列（列優先、16 要素）。参照渡し。
   */
  void multiply_m4_m4(Float4x4 &out_4x4, const Float4x4 &A_4x4, const Float4x4 &B_4x4);

  /**
   * @brief 4x4 行列と 4 要素ベクトルの積を計算し、結果を指定バッファに書き込む。
   *
   * 計算式は out_4 = M_4x4 * v_4。M は列優先 16 要素、v は 4 要素、out_4 には
   * 4 要素を書き込む。参照渡しのため nullptr は存在しない。
   *
   * @param out_4  積の結果を格納する 4 要素配列（参照）。
   * @param M_4x4  4x4 行列（列優先、16 要素）。参照渡し。
   * @param v_4    4 要素ベクトル (x, y, z, w)。参照渡し。
   */
  void multiply_m4_v4(Float4 &out_4, const Float4x4 &M_4x4, const Float4 &v_4);

  /**
   * @brief モデル・ビュー・射影行列を適用し、モデル空間の位置をクリップ空間の位置に変換する。
   *
   * 入力 pos はモデル空間の同次座標 (x, y, z, 1) を 4 要素で渡す。model_view_proj_4x4 は
   * モデル行列・ビュー行列・射影行列の積（列優先 4x4）であること。出力 clip_pos には
   * クリップ空間の同次座標 (x, y, z, w) が 4 要素で書き込まれる。ラスタライザへ
   * 渡す前の頂点位置の計算に用いる。参照渡しのため nullptr は存在しない。
   *
   * @param clip_pos              出力先。クリップ空間の位置 (x, y, z, w) が 4 要素で書き込まれる配列（参照）。
   * @param pos                   入力。モデル空間の位置 (x, y, z, 1)。4 要素。参照渡し。
   * @param model_view_proj_4x4   モデル・ビュー・射影の積である 4x4 行列（列優先、16 要素）。参照渡し。
   */
  void apply_mvp(Float4 &clip_pos, const Float4 &pos, const Float4x4 &model_view_proj_4x4);

  /**
   * @brief 正規化デバイス座標（NDC）をスクリーン座標（ピクセル中心）に変換する。
   *
   * NDC は x, y がともに [-1, 1] の範囲で、原点が画面中央であるとする。解像度
   * (width, height) に従い、ピクセル中心を整数＋0.5 で表すか、あるいは第 22 章
   * 22.3.6 で定める写像に従い、screen_xy に (x, y) を書き込む。Y 軸の向きや
   * ピクセル中心の定義はラスタライザの設計（第 22 章）に合わせる。参照渡しのため nullptr は存在しない。
   *
   * @param screen_xy 出力先。スクリーン座標 (x, y) が 2 要素で書き込まれる配列（参照）。
   * @param ndc_xy    入力。NDC 座標 (x, y)。通常は [-1, 1] の範囲。2 要素。参照渡し。
   * @param width     解像度の幅（ピクセル数）。正の整数であること。
   * @param height    解像度の高さ（ピクセル数）。正の整数であること。
   */
  void ndc_to_screen(Float2 &screen_xy, const Float2 &ndc_xy, int width, int height);

  /**
   * @brief Eigen の 4x4 行列を列優先の float 配列に書き出し、定数バッファ等に渡せる形式にする。
   *
   * Eigen::Matrix4f は内部で列優先で保持されているため、data() の並びをそのまま
   * out_16 にコピーする。D3D12 の定数バッファや HLSL の float4x4 に渡す際の
   * レイアウトと一致する。参照渡しのため nullptr は存在しない。
   *
   * @param M      入力。Eigen の 4x4 単精度浮動小数点行列。参照の有効期間中は変更されないこと。
   * @param out_16 出力先。列優先で 16 要素の float が書き込まれる配列（参照）。
   */
  void matrix4f_to_float(const Eigen::Matrix4f &M, Float4x4 &out_16);

} // namespace diffrast
