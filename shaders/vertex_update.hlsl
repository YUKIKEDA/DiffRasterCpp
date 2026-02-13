// vertex_update.hlsl — SGD 頂点位置更新 + 勾配バッファクリア
// GPU 上で pos -= lr * decode(grad) を実行し、
// vertGradInt の CPU readback と頂点再アップロードを不要にする。
//
// バインド: b0(定数), u0(vertices Vertex), u1(vertGradInt int)

cbuffer Constants : register(b0)
{
  float4x4 model_view_proj; // 未使用（共通定数レイアウト）
  uint2 resolution;
  uint num_vertices;
  uint num_triangles;
  float learning_rate;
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

RWStructuredBuffer<Vertex> vertices : register(u0);
RWStructuredBuffer<int> vertex_grad_int : register(u1);

static const float kInvScale = 1.0f / 1000000.0f;

[numthreads(256, 1, 1)] void main(uint3 dtid : SV_DispatchThreadID)
{
  uint v = dtid.x;
  if (v >= num_vertices)
    return;

  // 整数エンコードされた勾配をデコード
  float3 d_pos;
  d_pos.x = float(vertex_grad_int[v * 16 + 0]) * kInvScale;
  d_pos.y = float(vertex_grad_int[v * 16 + 1]) * kInvScale;
  d_pos.z = float(vertex_grad_int[v * 16 + 2]) * kInvScale;

  // SGD: position -= learning_rate * gradient
  Vertex vert = vertices[v];
  vert.position -= learning_rate * d_pos;
  vertices[v] = vert;

  // 勾配バッファを全クリア（次反復用）
  // VertexGrad は 16 int 幅: d_position[0..2], pad, d_color[0..2], pad, ...
  [unroll] for (uint i = 0; i < 16; i++)
  {
    vertex_grad_int[v * 16 + i] = 0;
  }
}
