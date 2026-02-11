// 勾配コンピュートシェーダー（ピクセル並列）
// 第24章 24.4: ピクセルごとに補間→重心→スクリーン→クリップ→モデルの逆伝播を行い、
// 整数エンコード + InterlockedAdd で頂点勾配を蓄積する。
// バインド: b0(定数), t0(頂点), t1(インデックス), t2(幾何), t3(フレーム), t4(dL/d_frame), u0(勾配int)

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj; // CPU 列優先 → HLSL 行優先で読むと転置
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
StructuredBuffer<float4> dL_d_frame_buf : register(t4);

RWStructuredBuffer<int> vertex_grad_int : register(u0);

static const float GRAD_SCALE = 1000000.0f;

float2 ndc_to_screen(float2 ndc)
{
  return float2(
      (ndc.x + 1.0f) * 0.5f * (float)resolution.x - 0.5f,
      (ndc.y + 1.0f) * 0.5f * (float)resolution.y - 0.5f);
}

// VertexGrad は 16 float 幅。各フィールドへのオフセット:
//   d_position[0..2] = 0,1,2  (3 = pad)
//   d_color[0..2]    = 4,5,6  (7 = pad)
void atomicAddGrad(uint vertIdx, uint fieldOffset, float value)
{
  int ival = (int)(value * GRAD_SCALE);
  if (ival != 0)
  {
    uint slot = vertIdx * 16 + fieldOffset;
    InterlockedAdd(vertex_grad_int[slot], ival);
  }
}

[numthreads(8, 8, 1)] void main(uint3 dtid : SV_DispatchThreadID)
{
  uint pi = dtid.x;
  uint pj = dtid.y;
  if (pi >= resolution.x || pj >= resolution.y)
    return;

  uint idx = pj * resolution.x + pi;
  GeometryPixel gp = geometry_buffer[idx];

  if (gp.tri_id == 0)
    return; // 背景

  uint tri_idx = gp.tri_id - 1; // 0-based
  uint i0 = indices[3 * tri_idx + 0];
  uint i1 = indices[3 * tri_idx + 1];
  uint i2 = indices[3 * tri_idx + 2];

  float u = gp.u;
  float v = gp.v;
  float b0 = 1.0f - u - v;

  // 頂点のクリップ / スクリーン座標を再計算（フォワードと同一）
  float4 clip0 = mul(float4(vertices[i0].position, 1.0f), model_view_proj);
  float4 clip1 = mul(float4(vertices[i1].position, 1.0f), model_view_proj);
  float4 clip2 = mul(float4(vertices[i2].position, 1.0f), model_view_proj);

  float2 scr0 = ndc_to_screen(clip0.xy / clip0.w);
  float2 scr1 = ndc_to_screen(clip1.xy / clip1.w);
  float2 scr2 = ndc_to_screen(clip2.xy / clip2.w);

  float w_arr[3] = {clip0.w, clip1.w, clip2.w};
  float x_arr[3] = {scr0.x, scr1.x, scr2.x};
  float y_arr[3] = {scr0.y, scr1.y, scr2.y};

  float qx = (float)pi;
  float qy = (float)pj;

  // 2A の再計算
  float two_a = (x_arr[0] - x_arr[1]) * (y_arr[2] - y_arr[1]) - (y_arr[0] - y_arr[1]) * (x_arr[2] - x_arr[1]);
  float inv_two_a = 1.0f / two_a;

  // ── dL/d(frame) を読み取り ──
  float4 dL_pixel = dL_d_frame_buf[idx];
  float dL_dA[3] = {dL_pixel.x, dL_pixel.y, dL_pixel.z};

  // ── 補間の逆伝播 ──
  float inv_w = b0 / w_arr[0] + u / w_arr[1] + v / w_arr[2];
  float w_interp = 1.0f / inv_w;

  float3 col0 = vertices[i0].color;
  float3 col1 = vertices[i1].color;
  float3 col2 = vertices[i2].color;
  float colors[9] = {col0.x, col0.y, col0.z,
                     col1.x, col1.y, col1.z,
                     col2.x, col2.y, col2.z};

  float dL_dN[3];
  float dL_d_inv_w = 0.0f;
  float dL_du = 0.0f;
  float dL_dv = 0.0f;

  [unroll] for (int c = 0; c < 3; ++c)
  {
    float A_c0 = colors[0 * 3 + c]; // vertex 0, channel c
    float A_c1 = colors[1 * 3 + c]; // vertex 1, channel c
    float A_c2 = colors[2 * 3 + c]; // vertex 2, channel c

    float N_c = b0 * A_c0 / w_arr[0] + u * A_c1 / w_arr[1] + v * A_c2 / w_arr[2];
    float A_c = N_c * w_interp;

    dL_dN[c] = dL_dA[c] * w_interp;
    dL_d_inv_w += -dL_dA[c] * A_c * w_interp;

    dL_du += dL_dN[c] * (A_c1 / w_arr[1] - A_c0 / w_arr[0]);
    dL_dv += dL_dN[c] * (A_c2 / w_arr[2] - A_c0 / w_arr[0]);
  }

  // dD/du, dD/dv
  dL_du += dL_d_inv_w * (1.0f / w_arr[1] - 1.0f / w_arr[0]);
  dL_dv += dL_d_inv_w * (1.0f / w_arr[2] - 1.0f / w_arr[0]);

  // ── 頂点色への勾配 ──
  uint vert_ids[3] = {i0, i1, i2};
  [unroll] for (int c2 = 0; c2 < 3; ++c2)
  {
    atomicAddGrad(i0, 4 + (uint)c2, dL_dN[c2] * b0 / w_arr[0]);
    atomicAddGrad(i1, 4 + (uint)c2, dL_dN[c2] * u / w_arr[1]);
    atomicAddGrad(i2, 4 + (uint)c2, dL_dN[c2] * v / w_arr[2]);
  }

  // ── 頂点 w への勾配 ──
  float dL_dw[3];
  {
    float sum_dLdN_A[3] = {0, 0, 0};
    [unroll] for (int c3 = 0; c3 < 3; ++c3)
    {
      sum_dLdN_A[0] += dL_dN[c3] * colors[0 * 3 + c3];
      sum_dLdN_A[1] += dL_dN[c3] * colors[1 * 3 + c3];
      sum_dLdN_A[2] += dL_dN[c3] * colors[2 * 3 + c3];
    }
    dL_dw[0] = -b0 / (w_arr[0] * w_arr[0]) * (sum_dLdN_A[0] + dL_d_inv_w);
    dL_dw[1] = -u / (w_arr[1] * w_arr[1]) * (sum_dLdN_A[1] + dL_d_inv_w);
    dL_dw[2] = -v / (w_arr[2] * w_arr[2]) * (sum_dLdN_A[2] + dL_d_inv_w);
  }

  // ── 重心座標 → スクリーン座標の勾配 ──
  // エッジ関数の各頂点スクリーン座標に対する偏微分
  float dE20_dx[3] = {-(qy - y_arr[2]), 0, (qy - y_arr[0])};
  float dE20_dy[3] = {(qx - x_arr[2]), 0, (x_arr[0] - qx)};
  float dE01_dx[3] = {(qy - y_arr[1]), -(qy - y_arr[0]), 0};
  float dE01_dy[3] = {(x_arr[1] - qx), (qx - x_arr[0]), 0};

  float d2A_dx[3] = {(y_arr[2] - y_arr[1]), (y_arr[0] - y_arr[2]), -(y_arr[0] - y_arr[1])};
  float d2A_dy[3] = {-(x_arr[2] - x_arr[1]), (x_arr[2] - x_arr[0]), (x_arr[0] - x_arr[1])};

  float half_w = 0.5f * (float)resolution.x;
  float half_h = 0.5f * (float)resolution.y;

  // ── スクリーン → クリップ → モデル空間の勾配 ──
  float4 clip_arr[3] = {clip0, clip1, clip2};

  [unroll] for (int k = 0; k < 3; ++k)
  {
    float du_dxk = (dE20_dx[k] - u * d2A_dx[k]) * inv_two_a;
    float du_dyk = (dE20_dy[k] - u * d2A_dy[k]) * inv_two_a;
    float dv_dxk = (dE01_dx[k] - v * d2A_dx[k]) * inv_two_a;
    float dv_dyk = (dE01_dy[k] - v * d2A_dy[k]) * inv_two_a;

    float dL_dsx = dL_du * du_dxk + dL_dv * dv_dxk;
    float dL_dsy = dL_du * du_dyk + dL_dv * dv_dyk;

    // スクリーン → クリップ空間
    float cx = clip_arr[k].x;
    float cy = clip_arr[k].y;
    float cw = clip_arr[k].w;
    float cw2 = cw * cw;

    float dL_dcx = dL_dsx * half_w / cw;
    float dL_dcy = dL_dsy * half_h / cw;
    float dL_dcz = 0.0f;
    float dL_dcw = dL_dsx * half_w * (-cx / cw2) + dL_dsy * half_h * (-cy / cw2) + dL_dw[k];

    float4 dL_dclip = float4(dL_dcx, dL_dcy, dL_dcz, dL_dcw);

    // クリップ → モデル空間: dL/d(pos) = M_ours^T * dL/d(clip)
    // model_view_proj in HLSL = M_ours^T
    // mul(M_hlsl, v) = M_hlsl * v = M_ours^T * v
    float4 grad_model = mul(model_view_proj, dL_dclip);

    uint vi = vert_ids[k];
    atomicAddGrad(vi, 0, grad_model.x); // d_position[0]
    atomicAddGrad(vi, 1, grad_model.y); // d_position[1]
    atomicAddGrad(vi, 2, grad_model.z); // d_position[2]
  }
}
