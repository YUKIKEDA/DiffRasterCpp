/**
 * @file rasterizer_cpu.cpp
 * @brief CPU 微分可能ラスタライザの実装（フォワード・バックワード）
 *
 * 第 23 章に従い、フォワードでは MVP 変換 → エッジ関数 → 深度テスト → パースペクティブ補正補間
 * を行い、バックワードでは補間の逆伝播 → 重心座標→スクリーン→クリップ→モデル空間の解析的勾配を
 * 頂点ごとに蓄積する。自動微分ライブラリには依存しない。
 */
#include "rasterizer_cpu.h"
#include "math_util.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace diffrast
{

  // ── ヘルパ定数 ──────────────────────────────────────

  /** 符号付き面積 2A がこの値未満の三角形を退化とみなしスキップする閾値（12.1.1） */
  static constexpr float kEpsDegen = 1e-7f;

  // ── フォワードパス ──────────────────────────────────

  /**
   * @brief CPU ラスタライザのフォワードパス（実装）
   *
   * 頂点を MVP 変換し、三角形をラスタライズしてジオメトリバッファ（重心座標・深度・三角形 ID）
   * とフレームバッファ（色・アルファ）を書き込む。
   *
   * @details
   * 処理フロー:
   * 1. 出力バッファをクリア（深度 1.0、tri_id 0）
   * 2. 全頂点をクリップ空間・スクリーン空間に変換（23.1）
   * 3. 各三角形について AABB をクリップし、エッジ関数・重心座標・深度テスト・
   *    パースペクティブ補正補間（23.2–23.3）でピクセルを書き込み
   *
   * @param vertices 頂点配列（位置・色・UV・法線）
   * @param indices 三角形インデックス（3 要素 × 三角形数）
   * @param model_view_proj_4x4 4×4 モデルビュー射影行列（列優先 16 要素）
   * @param width フレーム幅（ピクセル）
   * @param height フレーム高さ（ピクセル）
   * @param out_geometry 出力用ジオメトリバッファ（size() >= width×height）
   * @param out_frame 出力用フレームバッファ（size() >= width×height）
   */
  void rasterizer_cpu_forward(
      std::span<const Vertex> vertices,
      std::span<const uint32_t> indices,
      std::span<const float, 16> model_view_proj_4x4,
      int width,
      int height,
      std::span<GeometryPixel> out_geometry,
      std::span<FramePixel> out_frame)
  {
    const int num_verts = static_cast<int>(vertices.size());
    const int num_tris = static_cast<int>(indices.size() / 3);
    const size_t n_pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
    const size_t n = std::min({n_pixels, out_geometry.size(), out_frame.size()});

    // 1. バッファをクリア（深度 1.0 = 最奥、tri_id 0 = 背景）
    for (size_t i = 0; i < n; ++i)
    {
      out_geometry[i] = {0.f, 0.f, 1.f, 0};
      out_frame[i] = {{0.f, 0.f, 0.f}, 0.f};
    }

    if (num_verts == 0 || num_tris == 0)
      return;

    // 2. 全頂点をクリップ空間・スクリーン空間に変換（23.1）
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

    // 3. 三角形ごとにラスタライズ（23.2 – 23.3）
    for (int t = 0; t < num_tris; ++t)
    {
      const uint32_t i0 = indices[3 * t + 0];
      const uint32_t i1 = indices[3 * t + 1];
      const uint32_t i2 = indices[3 * t + 2];

      // インデックス範囲チェック
      if (i0 >= static_cast<uint32_t>(num_verts) ||
          i1 >= static_cast<uint32_t>(num_verts) ||
          i2 >= static_cast<uint32_t>(num_verts))
        continue;

      // w <= 0 の頂点を含む三角形はスキップ（カメラ後方）
      if (clip[i0][3] <= 0.f || clip[i1][3] <= 0.f || clip[i2][3] <= 0.f)
        continue;

      const float x0 = scr[i0][0], y0 = scr[i0][1];
      const float x1 = scr[i1][0], y1 = scr[i1][1];
      const float x2 = scr[i2][0], y2 = scr[i2][1];

      // 符号付き面積の 2 倍  2A = E12(p0)（23.2.1）
      const float two_a = (x0 - x1) * (y2 - y1) - (y0 - y1) * (x2 - x1);
      if (std::fabs(two_a) < kEpsDegen)
        continue; // 退化三角形（12.1.1）

      const float inv_two_a = 1.f / two_a;

      // AABB（23.2.3）をスクリーン範囲にクリップ
      const int ixmin = std::max(0, static_cast<int>(std::floor(std::min({x0, x1, x2}))));
      const int ixmax = std::min(width - 1, static_cast<int>(std::ceil(std::max({x0, x1, x2}))));
      const int iymin = std::max(0, static_cast<int>(std::floor(std::min({y0, y1, y2}))));
      const int iymax = std::min(height - 1, static_cast<int>(std::ceil(std::max({y0, y1, y2}))));

      const float w0 = clip[i0][3], w1 = clip[i1][3], w2 = clip[i2][3];
      const float z0 = clip[i0][2], z1 = clip[i1][2], z2 = clip[i2][2];

      for (int pj = iymin; pj <= iymax; ++pj)
      {
        for (int pi = ixmin; pi <= ixmax; ++pi)
        {
          // ピクセル中心（ndc_to_screen の -0.5 オフセットに合わせ整数座標）
          const float qx = static_cast<float>(pi);
          const float qy = static_cast<float>(pj);

          // エッジ関数（23.2.1）
          const float e01 = (qx - x0) * (y1 - y0) - (qy - y0) * (x1 - x0);
          const float e12 = (qx - x1) * (y2 - y1) - (qy - y1) * (x2 - x1);
          const float e20 = (qx - x2) * (y0 - y2) - (qy - y2) * (x0 - x2);

          // 重心座標（23.2.2）— 巻き方向に依存しない判定
          const float u_bary = e20 * inv_two_a; // b1（頂点 1 の重み）
          const float v_bary = e01 * inv_two_a; // b2（頂点 2 の重み）
          const float b0 = 1.f - u_bary - v_bary;

          if (u_bary < 0.f || v_bary < 0.f || b0 < 0.f)
            continue; // 三角形の外側

          // 深度 z/w の線形補間（23.3.1）
          const float depth = b0 * (z0 / w0) + u_bary * (z1 / w1) + v_bary * (z2 / w2);

          const size_t idx = static_cast<size_t>(pj) * static_cast<size_t>(width) + static_cast<size_t>(pi);
          if (idx >= n)
            continue;

          // 深度テスト：小さい（手前）が勝つ（22.3.6）
          if (depth < out_geometry[idx].depth)
          {
            out_geometry[idx].u = u_bary;
            out_geometry[idx].v = v_bary;
            out_geometry[idx].depth = depth;
            out_geometry[idx].tri_id = static_cast<uint32_t>(t + 1); // 1-based

            // パースペクティブ補正属性補間（23.3.3）
            const float inv_w = b0 / w0 + u_bary / w1 + v_bary / w2;
            const float w_interp = 1.f / inv_w;

            for (int c = 0; c < 3; ++c)
            {
              const float A0 = vertices[i0].color[c];
              const float A1 = vertices[i1].color[c];
              const float A2 = vertices[i2].color[c];
              out_frame[idx].color[c] =
                  (b0 * A0 / w0 + u_bary * A1 / w1 + v_bary * A2 / w2) * w_interp;
            }
            out_frame[idx].alpha = 1.f;
          }
        }
      }
    }
  }

  // ── バックワードパス ────────────────────────────────

  /**
   * @brief CPU ラスタライザのバックワードパス（実装）
   *
   * フレームバッファに対する損失勾配 dL_d_frame から、フォワードで使用した
   * ジオメトリ・フレーム情報を用いて頂点勾配を逆伝播し、vertex_grad に加算する。
   *
   * @details
   * 処理フロー（23.4）:
   * 1. 頂点のクリップ・スクリーン座標を再計算
   * 2. 各ピクセルについて tri_id が有効な場合のみ逆伝播
   * 3. 補間の逆伝播（23.4.2）→ 頂点色・頂点 w への勾配
   * 4. 重心座標 → スクリーン座標の勾配（23.4.3）
   * 5. スクリーン → クリップ → モデル空間（MVP^T で 23.4.4–23.4.5）
   *
   * @param vertices フォワードで使用した頂点配列
   * @param indices フォワードで使用した三角形インデックス
   * @param model_view_proj_4x4 4×4 モデルビュー射影行列（列優先、フォワードと同一）
   * @param geometry フォワードで出力したジオメトリバッファ
   * @param frame フォワードで出力したフレームバッファ
   * @param dL_d_frame 損失のフレームバッファに対する勾配（width×height×4、RGBA）
   * @param width フレーム幅（ピクセル）
   * @param height フレーム高さ（ピクセル）
   * @param vertex_grad 出力用頂点勾配配列（加算されるため呼び出し前にゼロ初期化推奨）
   */
  void rasterizer_cpu_backward(
      std::span<const Vertex> vertices,
      std::span<const uint32_t> indices,
      std::span<const float, 16> model_view_proj_4x4,
      std::span<const GeometryPixel> geometry,
      std::span<const FramePixel> frame,
      std::span<const float> dL_d_frame,
      int width,
      int height,
      std::span<VertexGrad> vertex_grad)
  {
    const int num_verts = static_cast<int>(vertices.size());
    if (num_verts == 0)
      return;

    // ── 頂点のクリップ / スクリーン座標を再計算 ──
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

    // ── ピクセルごとに逆伝播（23.4） ──
    for (int pj = 0; pj < height; ++pj)
    {
      for (int pi = 0; pi < width; ++pi)
      {
        const size_t idx = static_cast<size_t>(pj) * static_cast<size_t>(width) + static_cast<size_t>(pi);
        const uint32_t tri_id = geometry[idx].tri_id;
        if (tri_id == 0)
          continue; // 背景

        const int tri_idx = static_cast<int>(tri_id) - 1; // 0-based
        const uint32_t i0 = indices[3 * tri_idx + 0];
        const uint32_t i1 = indices[3 * tri_idx + 1];
        const uint32_t i2 = indices[3 * tri_idx + 2];

        const float u = geometry[idx].u;
        const float v = geometry[idx].v;
        const float b0 = 1.f - u - v;

        // 頂点のクリップ w / スクリーン座標
        const float w0 = clip[i0][3], w1 = clip[i1][3], w2 = clip[i2][3];
        const float x0 = scr[i0][0], y0 = scr[i0][1];
        const float x1 = scr[i1][0], y1 = scr[i1][1];
        const float x2 = scr[i2][0], y2 = scr[i2][1];

        const float qx = static_cast<float>(pi);
        const float qy = static_cast<float>(pj);

        // 2A の再計算
        const float two_a = (x0 - x1) * (y2 - y1) - (y0 - y1) * (x2 - x1);
        const float inv_two_a = 1.f / two_a;

        // ─ dL/d(frame) を読み取り ─
        float dL_dA[3];
        for (int c = 0; c < 3; ++c)
          dL_dA[c] = dL_d_frame[4 * idx + c];

        // ─ 補間の逆伝播（23.4.2） ─
        const float inv_w = b0 / w0 + u / w1 + v / w2;
        const float w_interp = 1.f / inv_w;

        // dL/dN_c  と  dL/d(inv_w) の蓄積
        float dL_dN[3];
        float dL_d_inv_w = 0.f;
        float dL_du = 0.f;
        float dL_dv = 0.f;

        for (int c = 0; c < 3; ++c)
        {
          const float A_c0 = vertices[i0].color[c];
          const float A_c1 = vertices[i1].color[c];
          const float A_c2 = vertices[i2].color[c];

          // 順方向の補間結果（frame から取得でも可）
          const float N_c = b0 * A_c0 / w0 + u * A_c1 / w1 + v * A_c2 / w2;
          const float A_c = N_c * w_interp;

          // dL/dN_c = dL/dA_c  * (1/D)  where D = inv_w
          dL_dN[c] = dL_dA[c] * w_interp;

          // dL/d(inv_w) に対するチャネル c の寄与
          dL_d_inv_w += -dL_dA[c] * A_c * w_interp;

          // dN_c/du = A_c1/w1 - A_c0/w0,  dN_c/dv = A_c2/w2 - A_c0/w0
          dL_du += dL_dN[c] * (A_c1 / w1 - A_c0 / w0);
          dL_dv += dL_dN[c] * (A_c2 / w2 - A_c0 / w0);
        }

        // dD/du = 1/w1 - 1/w0,  dD/dv = 1/w2 - 1/w0
        dL_du += dL_d_inv_w * (1.f / w1 - 1.f / w0);
        dL_dv += dL_d_inv_w * (1.f / w2 - 1.f / w0);

        // ─ 頂点色への勾配 ─
        for (int c = 0; c < 3; ++c)
        {
          vertex_grad[i0].d_color[c] += dL_dN[c] * b0 / w0;
          vertex_grad[i1].d_color[c] += dL_dN[c] * u / w1;
          vertex_grad[i2].d_color[c] += dL_dN[c] * v / w2;
        }

        // ─ 頂点 w への勾配（1/w 補間からの寄与） ─
        float dL_dw[3]; // 各頂点の clip_w への勾配
        {
          float sum_dLdN_A[3] = {0.f, 0.f, 0.f};
          for (int c = 0; c < 3; ++c)
          {
            sum_dLdN_A[0] += dL_dN[c] * vertices[i0].color[c];
            sum_dLdN_A[1] += dL_dN[c] * vertices[i1].color[c];
            sum_dLdN_A[2] += dL_dN[c] * vertices[i2].color[c];
          }
          dL_dw[0] = -b0 / (w0 * w0) * (sum_dLdN_A[0] + dL_d_inv_w);
          dL_dw[1] = -u / (w1 * w1) * (sum_dLdN_A[1] + dL_d_inv_w);
          dL_dw[2] = -v / (w2 * w2) * (sum_dLdN_A[2] + dL_d_inv_w);
        }

        // ─ 重心座標 → スクリーン座標の勾配（23.4.3） ─
        //   u = E20(q)/(2A),  v = E01(q)/(2A)
        //   du/dx_k = (dE20/dx_k - u * d(2A)/dx_k) / (2A)
        //   dv/dx_k = (dE01/dx_k - v * d(2A)/dx_k) / (2A)

        // エッジ関数の各頂点スクリーン座標に対する偏微分
        const float dE20_dx[3] = {-(qy - y2), 0.f, (qy - y0)};
        const float dE20_dy[3] = {(qx - x2), 0.f, (x0 - qx)};
        const float dE01_dx[3] = {(qy - y1), -(qy - y0), 0.f};
        const float dE01_dy[3] = {(x1 - qx), (qx - x0), 0.f};

        // 2A の各頂点スクリーン座標に対する偏微分
        const float d2A_dx[3] = {(y2 - y1), (y0 - y2), -(y0 - y1)};
        const float d2A_dy[3] = {-(x2 - x1), (x2 - x0), (x0 - x1)};

        // ─ スクリーン → クリップ → モデル空間の勾配（23.4.4–23.4.5） ─
        const uint32_t vert_ids[3] = {i0, i1, i2};

        for (int k = 0; k < 3; ++k)
        {
          // du/d(screen_k), dv/d(screen_k)
          const float du_dxk = (dE20_dx[k] - u * d2A_dx[k]) * inv_two_a;
          const float du_dyk = (dE20_dy[k] - u * d2A_dy[k]) * inv_two_a;
          const float dv_dxk = (dE01_dx[k] - v * d2A_dx[k]) * inv_two_a;
          const float dv_dyk = (dE01_dy[k] - v * d2A_dy[k]) * inv_two_a;

          const float dL_dsx = dL_du * du_dxk + dL_dv * dv_dxk;
          const float dL_dsy = dL_du * du_dyk + dL_dv * dv_dyk;

          // スクリーン → クリップ空間
          const uint32_t vi = vert_ids[k];
          const float cx = clip[vi][0];
          const float cy = clip[vi][1];
          const float cw = clip[vi][3];
          const float cw2 = cw * cw;

          //   screen_x = (clip_x/clip_w + 1)*half_w - 0.5
          //   d(screen_x)/d(clip_x)  = half_w / clip_w
          //   d(screen_x)/d(clip_w) = -half_w * clip_x / clip_w^2
          const float dL_dcx = dL_dsx * half_w / cw;
          const float dL_dcy = dL_dsy * half_h / cw;
          const float dL_dcz = 0.f;                                                                      // 深度は離散判定のみ（シルエット勾配なし）
          const float dL_dcw = dL_dsx * half_w * (-cx / cw2) + dL_dsy * half_h * (-cy / cw2) + dL_dw[k]; // 1/w 補間からの寄与を加算

          // クリップ → モデル空間（23.4.5）
          //   clip = MVP * model_pos  →  dL/d(model_pos) = MVP^T * dL/d(clip)
          //   列優先格納: mvp[i*4+j] = M(j, i)
          //   (M^T * v)[d] = Σ_j mvp[d*4+j] * v[j]
          const float dL_dclip[4] = {dL_dcx, dL_dcy, dL_dcz, dL_dcw};

          for (int d = 0; d < 3; ++d)
          {
            float grad = 0.f;
            for (int cj = 0; cj < 4; ++cj)
              grad += mvp[static_cast<size_t>(d) * 4 + static_cast<size_t>(cj)] * dL_dclip[cj];
            vertex_grad[vi].d_position[d] += grad;
          }
        }
      }
    }
  }

} // namespace diffrast
