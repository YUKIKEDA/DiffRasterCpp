/**
 * @file math_util.cpp
 * @brief math_util の実装（第22章 22.3.5）
 *
 * 本翻訳単位は、math_util.h で宣言された行列・ベクトル演算および MVP 変換の
 * 実装を提供する。計算はすべて Eigen（Eigen::Matrix4f, Eigen::Vector4f）を
 * 用いて行う。入出力は std::array の参照で受け渡すため nullptr は存在しない。内部で .data() を
 * Eigen::Map<const Eigen::Matrix4f> または Eigen::Map<const Eigen::Vector4f> に渡して演算し、
 * 結果は std::memcpy で参照先のバッファに書き戻す。4x4 行列のメモリレイアウトは Eigen の
 * デフォルト（列優先）のため、data() の並びはそのまま HLSL の float4x4 および D3D12 の定数バッファと一致する。
 * 各関数の API 仕様・パラメータの意味・前提条件の詳細は math_util.h の
 * ドキュメンテーションコメントを参照すること。
 */

#include "math_util.h"
#include <Eigen/Dense>
#include <cstring>

namespace diffrast
{

  /**
   * @brief 4x4 行列の積 A * B を計算し、結果を out_4x4 に列優先で書き込む（実装）。
   *
   * 左辺 A_4x4 と右辺 B_4x4 をそれぞれ Eigen::Map<const Eigen::Matrix4f> で
   * ラップし、Eigen の演算子 * で行列積 C = A * B を計算する。結果 C の
   * data() は列優先で 16 要素の連続メモリを指すため、std::memcpy で
   * out_4x4 に 16 * sizeof(float) バイトを書き込む。参照渡しのため nullptr は存在しない。
   *
   * @param out_4x4 積の結果を格納する 16 要素配列（参照）。
   * @param A_4x4   左辺の 4x4 行列（列優先、16 要素）。参照渡し。
   * @param B_4x4   右辺の 4x4 行列（列優先、16 要素）。参照渡し。
   */
  void multiply_m4_m4(Float4x4 &out_4x4, const Float4x4 &A_4x4, const Float4x4 &B_4x4)
  {
    Eigen::Map<const Eigen::Matrix4f> A(A_4x4.data());
    Eigen::Map<const Eigen::Matrix4f> B(B_4x4.data());
    Eigen::Matrix4f C = A * B;
    std::memcpy(out_4x4.data(), C.data(), 16 * sizeof(float));
  }

  /**
   * @brief 4x4 行列 M と 4 要素ベクトル v の積 M * v を計算し、結果を out_4 に書き込む（実装）。
   *
   * M_4x4 を Eigen::Map<const Eigen::Matrix4f>、v_4 を Eigen::Map<const Eigen::Vector4f> で
   * ラップし、Eigen の演算子 * でベクトル r = M * v を計算する。r の data() は
   * 4 要素の連続メモリを指すため、std::memcpy で out_4 に 4 * sizeof(float) バイトを
   * 書き込む。参照渡しのため nullptr は存在しない。
   *
   * @param out_4  積の結果を格納する 4 要素配列（参照）。
   * @param M_4x4  4x4 行列（列優先、16 要素）。参照渡し。
   * @param v_4    4 要素ベクトル (x, y, z, w)。参照渡し。
   */
  void multiply_m4_v4(Float4 &out_4, const Float4x4 &M_4x4, const Float4 &v_4)
  {
    Eigen::Map<const Eigen::Matrix4f> M(M_4x4.data());
    Eigen::Map<const Eigen::Vector4f> v(v_4.data());
    Eigen::Vector4f r = M * v;
    std::memcpy(out_4.data(), r.data(), 4 * sizeof(float));
  }

  /**
   * @brief モデル・ビュー・射影行列を適用し、モデル空間の位置をクリップ空間の位置に変換する（実装）。
   *
   * 入力 pos はモデル空間の同次座標 (x, y, z, 1)、model_view_proj_4x4 はその積（列優先 4x4）である。
   * 本関数は内部で multiply_m4_v4(clip_pos, model_view_proj_4x4, pos) を 1 回呼び出すだけである。
   * すなわち clip_pos = model_view_proj_4x4 * pos を計算し、clip_pos にクリップ空間の同次座標
   * (x, y, z, w) を 4 要素で書き込む。参照渡しのため nullptr は存在しない。
   *
   * @param clip_pos              出力先。クリップ空間の位置 (x, y, z, w) が 4 要素で書き込まれる配列（参照）。
   * @param pos                   入力。モデル空間の位置 (x, y, z, 1)。4 要素。参照渡し。
   * @param model_view_proj_4x4   モデル・ビュー・射影の積である 4x4 行列（列優先、16 要素）。参照渡し。
   */
  void apply_mvp(Float4 &clip_pos, const Float4 &pos, const Float4x4 &model_view_proj_4x4)
  {
    multiply_m4_v4(clip_pos, model_view_proj_4x4, pos);
  }

  /**
   * @brief 正規化デバイス座標（NDC）をスクリーン座標（ピクセル中心）に変換する（実装）。
   *
   * NDC の x, y はそれぞれ [-1, 1] の範囲とする。解像度 (width, height) に従い、
   * 次の式でスクリーン座標を計算する。
   *   screen_xy[0] = (ndc_xy[0] + 1) * 0.5 * width  - 0.5
   *   screen_xy[1] = (ndc_xy[1] + 1) * 0.5 * height - 0.5
   * 第 22 章 22.3.6 で定める「Y 上向き・ピクセル中心を整数で表す」写像に合わせている。
   * 参照渡しのため nullptr は存在しない。width と height は正の整数であること。
   *
   * @param screen_xy 出力先。スクリーン座標 (x, y) が 2 要素で書き込まれる配列（参照）。
   * @param ndc_xy    入力。NDC 座標 (x, y)。通常は [-1, 1] の範囲。2 要素。参照渡し。
   * @param width     解像度の幅（ピクセル数）。正の整数であること。
   * @param height    解像度の高さ（ピクセル数）。正の整数であること。
   */
  void ndc_to_screen(Float2 &screen_xy, const Float2 &ndc_xy, int width, int height)
  {
    (void)width;
    (void)height;
    screen_xy[0] = (ndc_xy[0] + 1.f) * 0.5f * static_cast<float>(width) - 0.5f;
    screen_xy[1] = (ndc_xy[1] + 1.f) * 0.5f * static_cast<float>(height) - 0.5f;
  }

  /**
   * @brief Eigen の 4x4 行列を列優先の float 配列に書き出し、定数バッファ等に渡せる形式にする（実装）。
   *
   * Eigen::Matrix4f は内部で列優先（column-major）で保持されている。data() が指す
   * 並びであるため、std::memcpy で 16 * sizeof(float) バイトを out_16 にコピーするだけで、
   * D3D12 の定数バッファや HLSL の float4x4 のレイアウトと一致する。参照渡しのため nullptr は存在しない。
   *
   * @param M      入力。Eigen の 4x4 単精度浮動小数点行列。参照の有効期間中は変更されないこと。
   * @param out_16 出力先。列優先で 16 要素の float が書き込まれる配列（参照）。
   */
  void matrix4f_to_float(const Eigen::Matrix4f &M, Float4x4 &out_16)
  {
    std::memcpy(out_16.data(), M.data(), 16 * sizeof(float));
  }

} // namespace diffrast
