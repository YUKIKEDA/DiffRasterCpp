/**
 * @file antialias_cpu.cpp
 * @brief シルエット勾配のための微分可能アンチエイリアシング（CPU 実装）
 *
 * 隣接ピクセル間で tri_id が異なる境界（シルエットエッジ）を検出し、
 * エッジとピクセル中心の符号付き垂直距離に基づいてピクセル色をブレンドする。
 * バックワードではブレンド係数の頂点スクリーン座標に対する微分を通じて、
 * シルエット勾配（頂点位置への解析的勾配）を算出する。
 *
 * アルゴリズム概要:
 *   フォワード:
 *     各ピクセル p の右隣・下隣 q について tri_id が異なる場合、
 *     メッシュの辺のうち p と q を分離するもの（シルエットエッジ）を特定し、
 *     p→q セグメント上の交差パラメータ t = f_p / (f_p − f_q) に基づいて
 *     ブレンド係数 α を算出。ボックスフィルタ相当の滑らかな遷移を得る。
 *       α_p = max(0, 0.5 − t)   （ピクセル p の領域がエッジを越えた割合）
 *       α_q = max(0, t − 0.5)   （ピクセル q の領域がエッジを越えた割合）
 *
 *   バックワード:
 *     (1) パススルー勾配: dL/d_frame = dL/d_aa_frame + ブレンドによる調整
 *     (2) シルエット勾配: dL/dα × dα/dt × dt/d(f_p, f_q) × df/d(screen_pos)
 *         を screen → clip → model の連鎖律で頂点位置勾配に変換。
 *         t は f_p と f_q の両方に依存するため、α_p = 0 でも f_p を通じて
 *         α_q への勾配が流れる（交差パラメータの結合効果）。
 */
#include "antialias_cpu.h"
#include "math_util.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace diffrast
{

  // ── 定数 ────────────────────────────────────────────

  /** スクリーン空間でこの長さ未満の辺はシルエットエッジ候補から除外する */
  static constexpr float kEpsSilhouette = 1e-7f;

  // ── シルエットエッジ検出 ──────────────────────────────

  /**
   * @brief シルエットエッジの情報
   *
   * 隣接ピクセル (p, q) を分離するメッシュの辺と、各ピクセルの符号付き垂直距離。
   */
  struct SilhouetteEdgeInfo
  {
    uint32_t va;     //< 辺の頂点 A のインデックス
    uint32_t vb;     //< 辺の頂点 B のインデックス
    float f_p;       //< ピクセル p のエッジに対する符号付き垂直距離（ピクセル単位）
    float f_q;       //< ピクセル q のエッジに対する符号付き垂直距離（ピクセル単位）
    float edge_len;  //< スクリーン空間での辺の長さ
    bool valid;      //< 有効なエッジが見つかったか
  };

  /**
   * @brief 隣接ピクセル (p, q) を分離するシルエットエッジを探す
   *
   * 両方の三角形（tri_id が非ゼロの場合）の 3 辺を候補とし、
   * (1) p と q がエッジの反対側にある（符号付き距離の積が負）
   * (2) 2 ピクセルの中点からの距離が最小
   * の条件で最良のエッジを返す。
   *
   * 符号付き垂直距離の定義:
   *   f(P) = ((Px − Ax)(By − Ay) − (Py − Ay)(Bx − Ax)) / |AB|
   * A→B の左側が正、右側が負。
   *
   * @param px, py ピクセル p の中心座標
   * @param qx, qy ピクセル q の中心座標
   * @param tri_id_p ピクセル p の三角形 ID（0 = 背景）
   * @param tri_id_q ピクセル q の三角形 ID（0 = 背景）
   * @param indices 三角形インデックス配列
   * @param scr 全頂点のスクリーン座標
   * @return シルエットエッジ情報（valid == false の場合は有効なエッジなし）
   */
  static SilhouetteEdgeInfo find_silhouette_edge(
      float px, float py, float qx, float qy,
      uint32_t tri_id_p, uint32_t tri_id_q,
      std::span<const uint32_t> indices,
      const std::vector<Float2> &scr)
  {
    SilhouetteEdgeInfo best{};
    best.valid = false;
    float best_score = 1e30f;

    // 候補の辺を評価するラムダ
    auto try_edge = [&](uint32_t va, uint32_t vb)
    {
      const float ax = scr[va][0], ay = scr[va][1];
      const float bx = scr[vb][0], by = scr[vb][1];
      const float ex = bx - ax, ey = by - ay;
      const float elen = std::sqrt(ex * ex + ey * ey);
      if (elen < kEpsSilhouette)
        return;

      // 符号付き垂直距離（ピクセル単位）
      const float fp = ((px - ax) * ey - (py - ay) * ex) / elen;
      const float fq = ((qx - ax) * ey - (qy - ay) * ex) / elen;

      // p と q がエッジの反対側にあるか
      if (fp * fq >= 0.f)
        return;

      // スコア: 2 ピクセルの中点からエッジまでの距離が最小のものを選ぶ
      const float mx = 0.5f * (px + qx), my = 0.5f * (py + qy);
      const float fm = std::fabs(((mx - ax) * ey - (my - ay) * ex) / elen);

      if (fm < best_score)
      {
        best.va = va;
        best.vb = vb;
        best.f_p = fp;
        best.f_q = fq;
        best.edge_len = elen;
        best.valid = true;
        best_score = fm;
      }
    };

    // 三角形 p の 3 辺を候補に
    if (tri_id_p != 0)
    {
      const int ti = static_cast<int>(tri_id_p) - 1;
      const uint32_t v0 = indices[3 * ti + 0];
      const uint32_t v1 = indices[3 * ti + 1];
      const uint32_t v2 = indices[3 * ti + 2];
      try_edge(v0, v1);
      try_edge(v1, v2);
      try_edge(v2, v0);
    }

    // 三角形 q の 3 辺を候補に
    if (tri_id_q != 0)
    {
      const int ti = static_cast<int>(tri_id_q) - 1;
      const uint32_t v0 = indices[3 * ti + 0];
      const uint32_t v1 = indices[3 * ti + 1];
      const uint32_t v2 = indices[3 * ti + 2];
      try_edge(v0, v1);
      try_edge(v1, v2);
      try_edge(v2, v0);
    }

    return best;
  }

  // ── フォワードパス ──────────────────────────────────

  void antialias_cpu_forward(
      std::span<const GeometryPixel> geometry,
      std::span<const FramePixel> frame,
      std::span<const Vertex> vertices,
      std::span<const uint32_t> indices,
      std::span<const float, 16> model_view_proj_4x4,
      int width,
      int height,
      std::span<FramePixel> out_frame)
  {
    const int num_verts = static_cast<int>(vertices.size());
    const size_t n_pixels = static_cast<size_t>(width) * height;
    const size_t n = std::min({n_pixels, geometry.size(), frame.size(), out_frame.size()});

    // 出力を元フレームのコピーで初期化（シルエット付近のみ補正を加算）
    std::copy(frame.begin(), frame.begin() + n, out_frame.begin());

    if (num_verts == 0 || indices.empty())
      return;

    // 頂点のクリップ / スクリーン座標を計算
    Float4x4 mvp;
    std::copy(model_view_proj_4x4.begin(), model_view_proj_4x4.end(), mvp.begin());

    std::vector<Float4> clip(static_cast<size_t>(num_verts));
    std::vector<Float2> scr(static_cast<size_t>(num_verts));

    for (int vi = 0; vi < num_verts; ++vi)
    {
      const Float4 pos = {vertices[vi].position[0],
                          vertices[vi].position[1],
                          vertices[vi].position[2], 1.f};
      apply_mvp(clip[vi], pos, mvp);
      if (clip[vi][3] > 0.f)
      {
        const Float2 ndc = {clip[vi][0] / clip[vi][3],
                            clip[vi][1] / clip[vi][3]};
        ndc_to_screen(scr[vi], ndc, width, height);
      }
    }

    // 各ピクセルの右隣・下隣とのシルエット境界を検出してブレンド
    for (int py = 0; py < height; ++py)
    {
      for (int px = 0; px < width; ++px)
      {
        const size_t idx_p = static_cast<size_t>(py) * width + px;

        // 2 方向: 右 (dir=0) と下 (dir=1)
        for (int dir = 0; dir < 2; ++dir)
        {
          const int nx = px + (dir == 0 ? 1 : 0);
          const int ny = py + (dir == 0 ? 0 : 1);
          if (nx >= width || ny >= height)
            continue;

          const size_t idx_q = static_cast<size_t>(ny) * width + nx;

          if (geometry[idx_p].tri_id == geometry[idx_q].tri_id)
            continue;

          const float fpx = static_cast<float>(px);
          const float fpy = static_cast<float>(py);
          const float fqx = static_cast<float>(nx);
          const float fqy = static_cast<float>(ny);

          const auto edge = find_silhouette_edge(
              fpx, fpy, fqx, fqy,
              geometry[idx_p].tri_id, geometry[idx_q].tri_id,
              indices, scr);

          if (!edge.valid)
            continue;

          // 交差パラメータ: p→q セグメント上でエッジが横切る位置
          // t = f_p / (f_p - f_q), 0 < t < 1  (f_p と f_q は異符号)
          const float s = edge.f_p - edge.f_q; // f_p - f_q, always nonzero
          const float t = edge.f_p / s;

          // ブレンド係数:
          //   α_p = max(0, 0.5 - t)  ← エッジが p の中心に近い場合に非ゼロ
          //   α_q = max(0, t - 0.5)  ← エッジが q の中心に近い場合に非ゼロ
          const float alpha_p = std::max(0.f, 0.5f - t);
          const float alpha_q = std::max(0.f, t - 0.5f);

          // ピクセル p: エッジの向こう側（q 側）の色を alpha_p 分混ぜる
          // ピクセル q: エッジの向こう側（p 側）の色を alpha_q 分混ぜる
          for (int c = 0; c < 3; ++c)
          {
            out_frame[idx_p].color[c] +=
                alpha_p * (frame[idx_q].color[c] - frame[idx_p].color[c]);
            out_frame[idx_q].color[c] +=
                alpha_q * (frame[idx_p].color[c] - frame[idx_q].color[c]);
          }
          out_frame[idx_p].alpha +=
              alpha_p * (frame[idx_q].alpha - frame[idx_p].alpha);
          out_frame[idx_q].alpha +=
              alpha_q * (frame[idx_p].alpha - frame[idx_q].alpha);
        }
      }
    }
  }

  // ── バックワードパス ────────────────────────────────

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
      std::span<VertexGrad> vertex_grad)
  {
    const int num_verts = static_cast<int>(vertices.size());
    const size_t n_pixels = static_cast<size_t>(width) * height;

    // パススルー: dL_d_frame を dL_d_aa_frame のコピーで初期化
    const size_t n_floats = std::min(dL_d_aa_frame.size(), dL_d_frame.size());
    std::copy(dL_d_aa_frame.begin(), dL_d_aa_frame.begin() + n_floats, dL_d_frame.begin());

    if (num_verts == 0 || indices.empty())
      return;

    // 頂点のクリップ / スクリーン座標を計算
    Float4x4 mvp;
    std::copy(model_view_proj_4x4.begin(), model_view_proj_4x4.end(), mvp.begin());

    std::vector<Float4> clip(static_cast<size_t>(num_verts));
    std::vector<Float2> scr(static_cast<size_t>(num_verts));

    for (int vi = 0; vi < num_verts; ++vi)
    {
      const Float4 pos = {vertices[vi].position[0],
                          vertices[vi].position[1],
                          vertices[vi].position[2], 1.f};
      apply_mvp(clip[vi], pos, mvp);
      if (clip[vi][3] > 0.f)
      {
        const Float2 ndc = {clip[vi][0] / clip[vi][3],
                            clip[vi][1] / clip[vi][3]};
        ndc_to_screen(scr[vi], ndc, width, height);
      }
    }

    const float half_w = 0.5f * static_cast<float>(width);
    const float half_h = 0.5f * static_cast<float>(height);

    // 各シルエット境界で勾配を計算
    for (int py = 0; py < height; ++py)
    {
      for (int px = 0; px < width; ++px)
      {
        const size_t idx_p = static_cast<size_t>(py) * width + px;

        for (int dir = 0; dir < 2; ++dir)
        {
          const int nx = px + (dir == 0 ? 1 : 0);
          const int ny = py + (dir == 0 ? 0 : 1);
          if (nx >= width || ny >= height)
            continue;

          const size_t idx_q = static_cast<size_t>(ny) * width + nx;

          if (geometry[idx_p].tri_id == geometry[idx_q].tri_id)
            continue;

          const float fpx = static_cast<float>(px);
          const float fpy = static_cast<float>(py);
          const float fqx = static_cast<float>(nx);
          const float fqy = static_cast<float>(ny);

          const auto edge = find_silhouette_edge(
              fpx, fpy, fqx, fqy,
              geometry[idx_p].tri_id, geometry[idx_q].tri_id,
              indices, scr);

          if (!edge.valid)
            continue;

          // 交差パラメータ: t = f_p / (f_p - f_q)
          const float s = edge.f_p - edge.f_q;
          const float t = edge.f_p / s;
          const float alpha_p = std::max(0.f, 0.5f - t);
          const float alpha_q = std::max(0.f, t - 0.5f);

          // ── (1) パススルー勾配の調整 ──
          // Forward: out[p] += alpha_p * (frame[q] - frame[p])
          //          out[q] += alpha_q * (frame[p] - frame[q])
          // 逆伝播:
          //   dL/d_frame[p] += -alpha_p * dL_out[p] + alpha_q * dL_out[q]
          //   dL/d_frame[q] +=  alpha_p * dL_out[p] - alpha_q * dL_out[q]
          for (int c = 0; c < 4; ++c)
          {
            const float dLp = dL_d_aa_frame[4 * idx_p + c];
            const float dLq = dL_d_aa_frame[4 * idx_q + c];
            dL_d_frame[4 * idx_p + c] += -alpha_p * dLp + alpha_q * dLq;
            dL_d_frame[4 * idx_q + c] += alpha_p * dLp - alpha_q * dLq;
          }

          // ── (2) シルエット勾配 ──
          // dL/d_alpha_p = Σ_c (frame[q][c] - frame[p][c]) * dL_out[p][c]
          // dL/d_alpha_q = Σ_c (frame[p][c] - frame[q][c]) * dL_out[q][c]
          float dL_d_alpha_p = 0.f, dL_d_alpha_q = 0.f;
          for (int c = 0; c < 3; ++c)
          {
            dL_d_alpha_p +=
                (frame[idx_q].color[c] - frame[idx_p].color[c]) *
                dL_d_aa_frame[4 * idx_p + c];
            dL_d_alpha_q +=
                (frame[idx_p].color[c] - frame[idx_q].color[c]) *
                dL_d_aa_frame[4 * idx_q + c];
          }
          // alpha チャネル
          dL_d_alpha_p +=
              (frame[idx_q].alpha - frame[idx_p].alpha) *
              dL_d_aa_frame[4 * idx_p + 3];
          dL_d_alpha_q +=
              (frame[idx_p].alpha - frame[idx_q].alpha) *
              dL_d_aa_frame[4 * idx_q + 3];

          // ── 交差パラメータ経由の微分 ──
          //
          // α_p = max(0, 0.5 - t),  α_q = max(0, t - 0.5)
          //   t = f_p / (f_p - f_q) = f_p / s
          //
          // dt/df_p = -f_q / s²
          // dt/df_q =  f_p / s²
          //
          // Case 1: t < 0.5 → α_p > 0, α_q = 0
          //   dα_p/dt = -1
          //   dL/df_p = dL/dα_p * (-1) * (-f_q/s²)  =  dL/dα_p * f_q / s²
          //   dL/df_q = dL/dα_p * (-1) * ( f_p/s²)  = -dL/dα_p * f_p / s²
          //
          // Case 2: t > 0.5 → α_p = 0, α_q > 0
          //   dα_q/dt = 1
          //   dL/df_p = dL/dα_q * (1) * (-f_q/s²) = -dL/dα_q * f_q / s²
          //   dL/df_q = dL/dα_q * (1) * ( f_p/s²) =  dL/dα_q * f_p / s²
          //
          const float inv_s2 = 1.f / (s * s);
          float dL_d_fp = 0.f, dL_d_fq = 0.f;

          if (alpha_p > 0.f) // t < 0.5
          {
            dL_d_fp += dL_d_alpha_p * edge.f_q * inv_s2;
            dL_d_fq += -dL_d_alpha_p * edge.f_p * inv_s2;
          }
          if (alpha_q > 0.f) // t > 0.5
          {
            dL_d_fp += -dL_d_alpha_q * edge.f_q * inv_s2;
            dL_d_fq += dL_d_alpha_q * edge.f_p * inv_s2;
          }

          // 勾配が微小なら以降をスキップ
          if (std::fabs(dL_d_fp) < 1e-20f && std::fabs(dL_d_fq) < 1e-20f)
            continue;

          // ── f のスクリーン座標に対する微分 ──
          //
          // f(P) = N(P) / L
          //   N(P) = (Px−Ax)(By−Ay) − (Py−Ay)(Bx−Ax)
          //   L    = √((Bx−Ax)² + (By−Ay)²)
          //
          // ∂f/∂Ax = (Py−By)/L + f·ex/L²
          // ∂f/∂Ay = (Bx−Px)/L + f·ey/L²
          // ∂f/∂Bx = (Ay−Py)/L − f·ex/L²
          // ∂f/∂By = (Px−Ax)/L − f·ey/L²
          //   ※ P は固定（ピクセル中心）、ex = Bx−Ax, ey = By−Ay
          //
          const uint32_t va = edge.va, vb = edge.vb;
          const float ax = scr[va][0], ay = scr[va][1];
          const float bx = scr[vb][0], by = scr[vb][1];
          const float ex = bx - ax, ey = by - ay;
          const float L = edge.edge_len;
          const float inv_L = 1.f / L;
          const float inv_L2 = inv_L * inv_L;

          // ピクセル p からの寄与
          const float dfp_dax = (fpy - by) * inv_L + edge.f_p * ex * inv_L2;
          const float dfp_day = (bx - fpx) * inv_L + edge.f_p * ey * inv_L2;
          const float dfp_dbx = (ay - fpy) * inv_L - edge.f_p * ex * inv_L2;
          const float dfp_dby = (fpx - ax) * inv_L - edge.f_p * ey * inv_L2;

          // ピクセル q からの寄与
          const float dfq_dax = (fqy - by) * inv_L + edge.f_q * ex * inv_L2;
          const float dfq_day = (bx - fqx) * inv_L + edge.f_q * ey * inv_L2;
          const float dfq_dbx = (ay - fqy) * inv_L - edge.f_q * ex * inv_L2;
          const float dfq_dby = (fqx - ax) * inv_L - edge.f_q * ey * inv_L2;

          // 合成: dL/d(screen_va) = dL_d_fp · ∂fp/∂A + dL_d_fq · ∂fq/∂A
          const float dL_dsx_a = dL_d_fp * dfp_dax + dL_d_fq * dfq_dax;
          const float dL_dsy_a = dL_d_fp * dfp_day + dL_d_fq * dfq_day;
          const float dL_dsx_b = dL_d_fp * dfp_dbx + dL_d_fq * dfq_dbx;
          const float dL_dsy_b = dL_d_fp * dfp_dby + dL_d_fq * dfq_dby;

          // ── スクリーン → クリップ → モデル空間 ──
          // screen_x = (clip_x/clip_w + 1) · half_w − 0.5
          //   ∂screen_x/∂clip_x = half_w / clip_w
          //   ∂screen_x/∂clip_w = −half_w · clip_x / clip_w²
          // screen_y = (clip_y/clip_w + 1) · half_h − 0.5
          //   ∂screen_y/∂clip_y = half_h / clip_w
          //   ∂screen_y/∂clip_w = −half_h · clip_y / clip_w²
          //
          // clip = MVP · model_pos  →  dL/d(model_pos) = MVP^T · dL/d(clip)

          const uint32_t vert_ids[2] = {va, vb};
          const float dL_dsx[2] = {dL_dsx_a, dL_dsx_b};
          const float dL_dsy[2] = {dL_dsy_a, dL_dsy_b};

          for (int k = 0; k < 2; ++k)
          {
            const uint32_t vi = vert_ids[k];
            const float cx = clip[vi][0];
            const float cy = clip[vi][1];
            const float cw = clip[vi][3];
            if (cw <= 0.f)
              continue;
            const float cw2 = cw * cw;

            const float dL_dcx = dL_dsx[k] * half_w / cw;
            const float dL_dcy = dL_dsy[k] * half_h / cw;
            const float dL_dcz = 0.f; // シルエット勾配では深度成分なし
            const float dL_dcw = dL_dsx[k] * half_w * (-cx / cw2) +
                                 dL_dsy[k] * half_h * (-cy / cw2);

            const float dL_dclip[4] = {dL_dcx, dL_dcy, dL_dcz, dL_dcw};

            // MVP^T · dL/d(clip)
            for (int d = 0; d < 3; ++d)
            {
              float grad = 0.f;
              for (int cj = 0; cj < 4; ++cj)
                grad += mvp[static_cast<size_t>(d) * 4 + cj] * dL_dclip[cj];
              vertex_grad[vi].d_position[d] += grad;
            }
          }
        }
      }
    }
  }

} // namespace diffrast
