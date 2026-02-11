// ラスタライズ＋補間 コンピュートシェーダー（三角形並列）
// 第24章 24.3: 三角形ごとに AABB 内ピクセルをループし、
// アトミック深度テスト (InterlockedMin) で手前の三角形を残す。
// バインド: b0(定数), t0(頂点), t1(インデックス), u0(幾何), u1(フレーム), u2(深度uint)

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj; // CPU 列優先 → HLSL 行優先で読むと転置になる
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
RWStructuredBuffer<GeometryPixel> geometry_buffer : register(u0);
RWStructuredBuffer<FramePixel> frame_buffer : register(u1);
RWStructuredBuffer<uint> depth_buffer : register(u2);

static const float kEpsDegen = 1e-7f;

// CPU の ndc_to_screen と同一: screen = (ndc + 1) * 0.5 * dim - 0.5
float2 ndc_to_screen(float2 ndc)
{
  return float2(
      (ndc.x + 1.0f) * 0.5f * (float)resolution.x - 0.5f,
      (ndc.y + 1.0f) * 0.5f * (float)resolution.y - 0.5f);
}

[numthreads(64, 1, 1)] void main(uint3 dtid : SV_DispatchThreadID)
{
  uint tri = dtid.x;
  if (tri >= num_triangles)
    return;

  uint i0 = indices[3 * tri + 0];
  uint i1 = indices[3 * tri + 1];
  uint i2 = indices[3 * tri + 2];

  if (i0 >= num_vertices || i1 >= num_vertices || i2 >= num_vertices)
    return;

  // MVP 変換: CPU が列優先で格納 → HLSL の行優先解釈では転置
  // mul(pos, M_hlsl) = M_ours * pos となる
  float4 clip0 = mul(float4(vertices[i0].position, 1.0f), model_view_proj);
  float4 clip1 = mul(float4(vertices[i1].position, 1.0f), model_view_proj);
  float4 clip2 = mul(float4(vertices[i2].position, 1.0f), model_view_proj);

  // w <= 0 はカメラ後方 → スキップ
  if (clip0.w <= 0.0f || clip1.w <= 0.0f || clip2.w <= 0.0f)
    return;

  // NDC → スクリーン座標
  float2 scr0 = ndc_to_screen(clip0.xy / clip0.w);
  float2 scr1 = ndc_to_screen(clip1.xy / clip1.w);
  float2 scr2 = ndc_to_screen(clip2.xy / clip2.w);

  float x0 = scr0.x, y0 = scr0.y;
  float x1 = scr1.x, y1 = scr1.y;
  float x2 = scr2.x, y2 = scr2.y;

  // 符号付き面積の 2 倍
  float two_a = (x0 - x1) * (y2 - y1) - (y0 - y1) * (x2 - x1);
  if (abs(two_a) < kEpsDegen)
    return; // 退化三角形

  float inv_two_a = 1.0f / two_a;

  // AABB をスクリーン範囲にクリップ
  int ixmin = max(0, (int)floor(min(x0, min(x1, x2))));
  int ixmax = min((int)resolution.x - 1, (int)ceil(max(x0, max(x1, x2))));
  int iymin = max(0, (int)floor(min(y0, min(y1, y2))));
  int iymax = min((int)resolution.y - 1, (int)ceil(max(y0, max(y1, y2))));

  float w0 = clip0.w, w1 = clip1.w, w2 = clip2.w;
  float z0 = clip0.z, z1 = clip1.z, z2 = clip2.z;

  for (int pj = iymin; pj <= iymax; ++pj)
  {
    for (int pi = ixmin; pi <= ixmax; ++pi)
    {
      float qx = (float)pi;
      float qy = (float)pj;

      // エッジ関数（e12 は b0 = 1-u-v で代替するため不要）
      float e01 = (qx - x0) * (y1 - y0) - (qy - y0) * (x1 - x0);
      float e20 = (qx - x2) * (y0 - y2) - (qy - y2) * (x0 - x2);

      // 重心座標
      float u_bary = e20 * inv_two_a;
      float v_bary = e01 * inv_two_a;
      float b0_val = 1.0f - u_bary - v_bary;

      if (u_bary < 0.0f || v_bary < 0.0f || b0_val < 0.0f)
        continue;

      // 深度 z/w の補間
      float depth = b0_val * (z0 / w0) + u_bary * (z1 / w1) + v_bary * (z2 / w2);

      uint idx = (uint)pj * resolution.x + (uint)pi;

      // アトミック深度テスト: 正の float は uint 化しても順序が保存される
      uint depth_uint = asuint(depth);
      uint old_depth;
      InterlockedMin(depth_buffer[idx], depth_uint, old_depth);

      if (depth < asfloat(old_depth))
      {
        // 深度テストに勝利 → 幾何・フレームバッファを書き込み
        GeometryPixel gp;
        gp.u = u_bary;
        gp.v = v_bary;
        gp.depth = depth;
        gp.tri_id = tri + 1; // 1-based

        geometry_buffer[idx] = gp;

        // パースペクティブ補正属性補間（1/w 補間）
        float inv_w_val = b0_val / w0 + u_bary / w1 + v_bary / w2;
        float w_interp = 1.0f / inv_w_val;

        FramePixel fp;
        [unroll] for (int c = 0; c < 3; ++c)
        {
          float A0c = vertices[i0].color[c];
          float A1c = vertices[i1].color[c];
          float A2c = vertices[i2].color[c];
          fp.color[c] = (b0_val * A0c / w0 + u_bary * A1c / w1 + v_bary * A2c / w2) * w_interp;
        }
        fp.alpha = 1.0f;

        frame_buffer[idx] = fp;
      }
    }
  }
}
