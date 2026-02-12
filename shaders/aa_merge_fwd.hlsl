// aa_merge_fwd.hlsl — AA フォワードマージ
// GPU 上で out[i] = frame[i] + aaAdjInt[i] * inv_scale を実行し、
// frame の CPU readback を不要にする。
//
// バインド: b0(定数), t0(frame), t1(aaAdjInt), u0(aaFrame)

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj; // 未使用（共通定数レイアウト）
  uint2 resolution;
  uint num_vertices;
  uint num_triangles;
};

StructuredBuffer<float4> frame_buf : register(t0);
StructuredBuffer<int> aa_adj_int : register(t1);

RWStructuredBuffer<float4> aa_frame : register(u0);

static const float kInvScale = 1.0f / 1000000.0f;

[numthreads(256, 1, 1)] void main(uint3 dtid : SV_DispatchThreadID)
{
  uint num_pixels = resolution.x * resolution.y;
  uint i = dtid.x;
  if (i >= num_pixels)
    return;

  float4 f = frame_buf[i];
  f.x += float(aa_adj_int[i * 4 + 0]) * kInvScale;
  f.y += float(aa_adj_int[i * 4 + 1]) * kInvScale;
  f.z += float(aa_adj_int[i * 4 + 2]) * kInvScale;
  f.w += float(aa_adj_int[i * 4 + 3]) * kInvScale;
  aa_frame[i] = f;
}
