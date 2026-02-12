// アンチエイリアシング フォワード コンピュートシェーダー（ピクセル並列）
// 隣接ピクセル間で tri_id が異なるシルエット境界を検出し、
// 交差パラメータに基づいた色ブレンド補正を整数エンコード + InterlockedAdd で蓄積する。
// CPU 側で frame + adj * inv_scale として最終出力を得る。
//
// バインド: b0(定数), t0(頂点), t1(インデックス), t2(幾何), t3(フレーム), u0(補正int)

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

// 補正バッファ: 4 int (RGBA) × ピクセル数。整数エンコード（SCALE）で蓄積
RWStructuredBuffer<int> aa_adj_int : register(u0);

static const float SCALE = 1000000.0f;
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

// ── シルエットエッジ検出 ──

struct EdgeInfo
{
  uint va, vb;
  float f_p, f_q;
  float edge_len;
  int valid; // 0 or 1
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
    return; // 同じ側 → 分離しない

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

void process_pair(uint idx_p, uint idx_q,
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

  if (alpha_p == 0.0f && alpha_q == 0.0f)
    return;

  FramePixel fp = frame_buffer[idx_p];
  FramePixel fq = frame_buffer[idx_q];

  // 色チャネル補正（整数エンコード + InterlockedAdd）
  [unroll] for (int c = 0; c < 3; ++c)
  {
    float diff = fq.color[c] - fp.color[c];
    int adj_p = (int)(alpha_p * diff * SCALE);
    int adj_q = (int)(-alpha_q * diff * SCALE);
    if (adj_p != 0)
      InterlockedAdd(aa_adj_int[idx_p * 4 + c], adj_p);
    if (adj_q != 0)
      InterlockedAdd(aa_adj_int[idx_q * 4 + c], adj_q);
  }

  // アルファチャネル補正
  {
    float diff = fq.alpha - fp.alpha;
    int adj_p = (int)(alpha_p * diff * SCALE);
    int adj_q = (int)(-alpha_q * diff * SCALE);
    if (adj_p != 0)
      InterlockedAdd(aa_adj_int[idx_p * 4 + 3], adj_p);
    if (adj_q != 0)
      InterlockedAdd(aa_adj_int[idx_q * 4 + 3], adj_q);
  }
}

[numthreads(8, 8, 1)] void main(uint3 dtid : SV_DispatchThreadID)
{
  uint px = dtid.x;
  uint py = dtid.y;
  if (px >= resolution.x || py >= resolution.y)
    return;

  uint idx_p = py * resolution.x + px;

  // 右隣 (dir=0)
  if (px + 1 < resolution.x)
  {
    uint idx_q = py * resolution.x + (px + 1);
    process_pair(idx_p, idx_q,
                 (float)px, (float)py, (float)(px + 1), (float)py);
  }

  // 下隣 (dir=1)
  if (py + 1 < resolution.y)
  {
    uint idx_q = (py + 1) * resolution.x + px;
    process_pair(idx_p, idx_q,
                 (float)px, (float)py, (float)px, (float)(py + 1));
  }
}
