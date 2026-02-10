// ラスタライズ＋補間 コンピュートシェーダー（スケルトン）
// 第22章 22.4.3 ラスタライズ PSO: b0, t0, t1, u0, u1

cbuffer Constants : register(b0) {
    float4x4 model_view_proj;
    uint2 resolution;
    uint num_vertices;
    uint num_triangles;
};

struct Vertex {
    float3 position;
    float pad1;
    float3 color;
    float pad2;
    float2 uv;
    float2 pad3;
    float3 normal;
    float pad4;
};
struct GeometryPixel {
    float u;
    float v;
    float depth;
    uint tri_id;
};
struct FramePixel {
    float3 color;
    float alpha;
};

StructuredBuffer<Vertex> vertices : register(t0);
StructuredBuffer<uint> indices : register(t1);
RWStructuredBuffer<GeometryPixel> geometry_buffer : register(u0);
RWStructuredBuffer<FramePixel> frame_buffer : register(u1);

[numthreads(64, 1, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= num_triangles)
        return;
    // スケルトン: 何も書かず return
}
