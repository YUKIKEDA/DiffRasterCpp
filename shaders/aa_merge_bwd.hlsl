// aa_merge_bwd.hlsl — AA バックワードマージ
// GPU 上で dL_d_frame[i] = dL_d_aa_frame[i] + adjInt[i] * inv_scale を実行し、
// dL_d_frame の CPU ラウンドトリップを排除する。
//
// バインド: b0(定数), t0(dL_d_aa_frame), t1(dL_d_frame_adj_int), u0(dL_d_frame)

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj; // 未使用（共通定数レイアウト）
  uint2 resolution;
  uint num_vertices;
  uint num_triangles;
};

StructuredBuffer<float> dL_d_aa_frame : register(t0);
StructuredBuffer<int> dL_d_frame_adj_int : register(t1);

RWStructuredBuffer<float> dL_d_frame : register(u0);

static const float kInvScale = 1.0f / 1000000.0f;

[numthreads(256, 1, 1)] void main(uint3 dtid : SV_DispatchThreadID)
{
  uint num_elements = resolution.x * resolution.y * 4;
  uint i = dtid.x;
  if (i >= num_elements)
    return;

  dL_d_frame[i] = dL_d_aa_frame[i] + float(dL_d_frame_adj_int[i]) * kInvScale;
}
