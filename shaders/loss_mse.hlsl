// loss_mse.hlsl — MSE 損失 + 勾配計算
// GPU 上で dL/d_aa = 2*(aa - target)/N を計算し、aaFrame の CPU readback を不要にする。
// Workgroup 内 shared memory reduction で部分損失和を計算。
//
// バインド: b0(定数), t0(aaFrame float4), t1(target float4),
//           u0(dLdAaFrame float4), u1(partialLoss float)

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj; // 未使用（共通定数レイアウト）
  uint2 resolution;
  uint num_vertices;
  uint num_triangles;
  float learning_rate; // 未使用（vertex_update 用）
};

StructuredBuffer<float4> aa_frame : register(t0);
StructuredBuffer<float4> target_frame : register(t1);

RWStructuredBuffer<float4> dL_d_aa_frame : register(u0);
RWStructuredBuffer<float> partial_loss : register(u1);

groupshared float shared_loss[256];

[numthreads(256, 1, 1)] void main(uint3 dtid
                                   : SV_DispatchThreadID, uint gtid
                                   : SV_GroupIndex, uint3 gid
                                   : SV_GroupID)
{
  uint num_pixels = resolution.x * resolution.y;
  uint i = dtid.x;

  float pixel_loss = 0.0f;

  if (i < num_pixels)
  {
    float4 aa = aa_frame[i];
    float4 tgt = target_frame[i];
    float4 diff = aa - tgt;

    // MSE gradient: dL/d_aa = 2 * (aa - target) / N
    float inv_n = 1.0f / float(num_pixels);
    dL_d_aa_frame[i] = 2.0f * diff * inv_n;

    // Per-pixel MSE loss contribution: sum(diff^2) / N
    pixel_loss = dot(diff, diff) * inv_n;
  }

  // Workgroup parallel reduction (sum partial losses)
  shared_loss[gtid] = pixel_loss;
  GroupMemoryBarrierWithGroupSync();

  [unroll] for (uint s = 128; s > 0; s >>= 1)
  {
    if (gtid < s)
      shared_loss[gtid] += shared_loss[gtid + s];
    GroupMemoryBarrierWithGroupSync();
  }

  if (gtid == 0)
  {
    partial_loss[gid.x] = shared_loss[0];
  }
}
