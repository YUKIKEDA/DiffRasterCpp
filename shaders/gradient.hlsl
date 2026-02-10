// 勾配コンピュートシェーダー（スケルトン）
// 第22章 22.4.3 勾配 PSO: b0, t0, t1, t2, t3, t4, u0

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
struct VertexGrad {
    float3 d_position;
    float pad1;
    float3 d_color;
    float pad2;
    float2 d_uv;
    float2 pad3;
    float3 d_normal;
    float pad4;
};

StructuredBuffer<Vertex> vertices : register(t0);
StructuredBuffer<uint> indices : register(t1);
StructuredBuffer<GeometryPixel> geometry_buffer : register(t2);
StructuredBuffer<FramePixel> frame_buffer : register(t3);
StructuredBuffer<float4> dL_d_frame : register(t4);
RWStructuredBuffer<VertexGrad> vertex_grad : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= resolution.x || dtid.y >= resolution.y)
        return;
    // スケルトン: 何も書かず return
}
