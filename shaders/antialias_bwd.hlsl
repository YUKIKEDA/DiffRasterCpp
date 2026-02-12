// アンチエイリアシング バックワード コンピュートシェーダー（ピクセル並列）
// シルエット境界で (1) パススルー勾配調整、(2) シルエット頂点勾配 を計算する。
// 整数エンコード + InterlockedAdd で蓄積し、CPU 側で float にデコードする。
//
// バインド: b0(定数), t0(頂点), t1(インデックス), t2(幾何), t3(フレーム),
//           t4(dL/d_aa_frame), u0(dL/d_frame調整int), u1(vertex_grad_int)

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj;
  uint2 resolution;
  uint num_vertices;
  uint num_triangles;
};

struct Vertex
{
  float3 position;
  float pad1;
  float3 color;
  float pad2;
  float2 uv;
  float2 pad3;
  float3 normal;
  float pad4;
};

struct GeometryPixel
{
  float u;
  float v;
  float depth;
  uint tri_id;
};

struct FramePixel
{
  float3 color;
  float alpha;
};

StructuredBuffer<Vertex> vertices : register(t0);
StructuredBuffer<uint> indices : register(t1);
StructuredBuffer<GeometryPixel> geometry_buffer : register(t2);
StructuredBuffer<FramePixel> frame_buffer : register(t3);
StructuredBuffer<float4> dL_d_aa_frame_buf : register(t4);

// 出力: パススルー勾配の調整 (4 int per pixel)
RWStructuredBuffer<int> dL_d_frame_adj_int : register(u0);
// 出力: 頂点位置勾配 (16 int per vertex)
RWStructuredBuffer<int> vertex_grad_int : register(u1);

static const float GRAD_SCALE = 1000000.0f;
static const float kEpsSilhouette = 1e-7f;

float2 ndc_to_screen(float2 ndc)
{
  return float2(
      (ndc.x + 1.0f) * 0.5f * (float)resolution.x - 0.5f,
      (ndc.y + 1.0f) * 0.5f * (float)resolution.y - 0.5f);
}

float2 compute_screen_pos(uint vi)
{
  float4 clip = mul(float4(vertices[vi].position, 1.0f), model_view_proj);
  if (clip.w <= 0.0f)
    return float2(-1e10, -1e10);
  return ndc_to_screen(clip.xy / clip.w);
}

void atomicAddGrad(uint vertIdx, uint fieldOffset, float value)
{
  int ival = (int)(value * GRAD_SCALE);
  if (ival != 0)
  {
    uint slot = vertIdx * 16 + fieldOffset;
    InterlockedAdd(vertex_grad_int[slot], ival);
  }
}

// ── シルエットエッジ検出（フォワードと同一ロジック） ──

struct EdgeInfo
{
  uint va, vb;
  float f_p, f_q;
  float edge_len;
  int valid;
};

void try_edge_candidate(
    uint va, uint vb, float2 sa, float2 sb,
    float px, float py, float qx, float qy,
    inout EdgeInfo best, inout float best_score)
{
  float ex = sb.x - sa.x, ey = sb.y - sa.y;
  float elen = sqrt(ex * ex + ey * ey);
  if (elen < kEpsSilhouette)
    return;

  float fp = ((px - sa.x) * ey - (py - sa.y) * ex) / elen;
  float fq = ((qx - sa.x) * ey - (qy - sa.y) * ex) / elen;

  if (fp * fq >= 0.0f)
    return;

  float mx = 0.5f * (px + qx), my = 0.5f * (py + qy);
  float fm = abs(((mx - sa.x) * ey - (my - sa.y) * ex) / elen);

  if (fm < best_score)
  {
    best.va = va;
    best.vb = vb;
    best.f_p = fp;
    best.f_q = fq;
    best.edge_len = elen;
    best.valid = 1;
    best_score = fm;
  }
}

EdgeInfo find_silhouette_edge(
    float px, float py, float qx, float qy,
    uint tri_p, uint tri_q)
{
  EdgeInfo best;
  best.valid = 0;
  float best_score = 1e30f;

  if (tri_p != 0)
  {
    uint ti = tri_p - 1;
    uint v0 = indices[3 * ti + 0], v1 = indices[3 * ti + 1], v2 = indices[3 * ti + 2];
    float2 s0 = compute_screen_pos(v0);
    float2 s1 = compute_screen_pos(v1);
    float2 s2 = compute_screen_pos(v2);
    try_edge_candidate(v0, v1, s0, s1, px, py, qx, qy, best, best_score);
    try_edge_candidate(v1, v2, s1, s2, px, py, qx, qy, best, best_score);
    try_edge_candidate(v2, v0, s2, s0, px, py, qx, qy, best, best_score);
  }

  if (tri_q != 0)
  {
    uint ti = tri_q - 1;
    uint v0 = indices[3 * ti + 0], v1 = indices[3 * ti + 1], v2 = indices[3 * ti + 2];
    float2 s0 = compute_screen_pos(v0);
    float2 s1 = compute_screen_pos(v1);
    float2 s2 = compute_screen_pos(v2);
    try_edge_candidate(v0, v1, s0, s1, px, py, qx, qy, best, best_score);
    try_edge_candidate(v1, v2, s1, s2, px, py, qx, qy, best, best_score);
    try_edge_candidate(v2, v0, s2, s0, px, py, qx, qy, best, best_score);
  }

  return best;
}

// ── ピクセルペア処理 ──

void process_pair_backward(
    uint idx_p, uint idx_q,
    float fpx, float fpy, float fqx, float fqy)
{
  uint tri_p = geometry_buffer[idx_p].tri_id;
  uint tri_q = geometry_buffer[idx_q].tri_id;
  if (tri_p == tri_q)
    return;

  EdgeInfo edge = find_silhouette_edge(fpx, fpy, fqx, fqy, tri_p, tri_q);
  if (!edge.valid)
    return;

  // 交差パラメータ
  float s = edge.f_p - edge.f_q;
  float t = edge.f_p / s;
  float alpha_p = max(0.0f, 0.5f - t);
  float alpha_q = max(0.0f, t - 0.5f);

  // ── (1) パススルー勾配の調整 ──
  float4 dLp = dL_d_aa_frame_buf[idx_p];
  float4 dLq = dL_d_aa_frame_buf[idx_q];

  [unroll] for (int c = 0; c < 4; ++c)
  {
    float comp_p = (c < 3) ? dLp[c] : dLp.w;
    float comp_q = (c < 3) ? dLq[c] : dLq.w;
    float adj_p_val = -alpha_p * comp_p + alpha_q * comp_q;
    float adj_q_val = alpha_p * comp_p - alpha_q * comp_q;

    int iadj_p = (int)(adj_p_val * GRAD_SCALE);
    int iadj_q = (int)(adj_q_val * GRAD_SCALE);
    if (iadj_p != 0)
      InterlockedAdd(dL_d_frame_adj_int[idx_p * 4 + c], iadj_p);
    if (iadj_q != 0)
      InterlockedAdd(dL_d_frame_adj_int[idx_q * 4 + c], iadj_q);
  }

  // ── (2) シルエット勾配 ──
  FramePixel fp = frame_buffer[idx_p];
  FramePixel fq_px = frame_buffer[idx_q];

  float dL_d_alpha_p = 0.0f, dL_d_alpha_q = 0.0f;
  [unroll] for (int ch = 0; ch < 3; ++ch)
  {
    dL_d_alpha_p += (fq_px.color[ch] - fp.color[ch]) * dLp[ch];
    dL_d_alpha_q += (fp.color[ch] - fq_px.color[ch]) * dLq[ch];
  }
  dL_d_alpha_p += (fq_px.alpha - fp.alpha) * dLp.w;
  dL_d_alpha_q += (fp.alpha - fq_px.alpha) * dLq.w;

  // 交差パラメータ経由の微分
  float inv_s2 = 1.0f / (s * s);
  float dL_d_fp = 0.0f, dL_d_fq = 0.0f;

  if (alpha_p > 0.0f)
  {
    dL_d_fp += dL_d_alpha_p * edge.f_q * inv_s2;
    dL_d_fq += -dL_d_alpha_p * edge.f_p * inv_s2;
  }
  if (alpha_q > 0.0f)
  {
    dL_d_fp += -dL_d_alpha_q * edge.f_q * inv_s2;
    dL_d_fq += dL_d_alpha_q * edge.f_p * inv_s2;
  }

  if (abs(dL_d_fp) < 1e-20f && abs(dL_d_fq) < 1e-20f)
    return;

  // ── 符号付き距離のスクリーン座標微分 ──
  float2 sa = compute_screen_pos(edge.va);
  float2 sb = compute_screen_pos(edge.vb);
  float ex = sb.x - sa.x, ey = sb.y - sa.y;
  float L = edge.edge_len;
  float inv_L = 1.0f / L;
  float inv_L2 = inv_L * inv_L;

  float dfp_dax = (fpy - sb.y) * inv_L + edge.f_p * ex * inv_L2;
  float dfp_day = (sb.x - fpx) * inv_L + edge.f_p * ey * inv_L2;
  float dfp_dbx = (sa.y - fpy) * inv_L - edge.f_p * ex * inv_L2;
  float dfp_dby = (fpx - sa.x) * inv_L - edge.f_p * ey * inv_L2;

  float dfq_dax = (fqy - sb.y) * inv_L + edge.f_q * ex * inv_L2;
  float dfq_day = (sb.x - fqx) * inv_L + edge.f_q * ey * inv_L2;
  float dfq_dbx = (sa.y - fqy) * inv_L - edge.f_q * ex * inv_L2;
  float dfq_dby = (fqx - sa.x) * inv_L - edge.f_q * ey * inv_L2;

  float dL_dsx_a = dL_d_fp * dfp_dax + dL_d_fq * dfq_dax;
  float dL_dsy_a = dL_d_fp * dfp_day + dL_d_fq * dfq_day;
  float dL_dsx_b = dL_d_fp * dfp_dbx + dL_d_fq * dfq_dbx;
  float dL_dsy_b = dL_d_fp * dfp_dby + dL_d_fq * dfq_dby;

  // ── スクリーン → クリップ → モデル空間 ──
  float half_w = 0.5f * (float)resolution.x;
  float half_h = 0.5f * (float)resolution.y;

  uint vert_ids[2] = {edge.va, edge.vb};
  float dL_dsx_arr[2] = {dL_dsx_a, dL_dsx_b};
  float dL_dsy_arr[2] = {dL_dsy_a, dL_dsy_b};

  [unroll] for (int k = 0; k < 2; ++k)
  {
    uint vi = vert_ids[k];
    float4 clip = mul(float4(vertices[vi].position, 1.0f), model_view_proj);
    if (clip.w <= 0.0f)
      continue;

    float cx = clip.x, cy = clip.y, cw = clip.w;
    float cw2 = cw * cw;

    float dL_dcx = dL_dsx_arr[k] * half_w / cw;
    float dL_dcy = dL_dsy_arr[k] * half_h / cw;
    float dL_dcz = 0.0f;
    float dL_dcw = dL_dsx_arr[k] * half_w * (-cx / cw2) +
                   dL_dsy_arr[k] * half_h * (-cy / cw2);

    float4 dL_dclip = float4(dL_dcx, dL_dcy, dL_dcz, dL_dcw);
    float4 grad_model = mul(model_view_proj, dL_dclip);

    atomicAddGrad(vi, 0, grad_model.x);
    atomicAddGrad(vi, 1, grad_model.y);
    atomicAddGrad(vi, 2, grad_model.z);
  }
}

[numthreads(8, 8, 1)] void main(uint3 dtid : SV_DispatchThreadID)
{
  uint px = dtid.x;
  uint py = dtid.y;
  if (px >= resolution.x || py >= resolution.y)
    return;

  uint idx_p = py * resolution.x + px;

  // 右隣
  if (px + 1 < resolution.x)
  {
    uint idx_q = py * resolution.x + (px + 1);
    process_pair_backward(idx_p, idx_q,
                          (float)px, (float)py, (float)(px + 1), (float)py);
  }

  // 下隣
  if (py + 1 < resolution.y)
  {
    uint idx_q = (py + 1) * resolution.x + px;
    process_pair_backward(idx_p, idx_q,
                          (float)px, (float)py, (float)px, (float)(py + 1));
  }
}
