/**
 * @file pipeline_d3d12.cpp
 * @brief D3D12 統合パイプライン（ラスタライズ＋アンチエイリアス）
 *
 * rasterizer_d3d12 と antialias_d3d12 を 1 つの D3D12 デバイス・コマンドリストに統合し、
 * 中間バッファ（geometry, frame）を GPU DEFAULT ヒープ上に保持したまま
 * 全パスを単一コマンドリストで実行する。CPU-GPU 転送は入出力のみ。
 *
 * Forward: Upload(vertices,indices,MVP) → Rasterize → AA Fwd → Merge Fwd → Readback(aaFrame)
 * Backward: Upload(dL_d_aa_frame) → AA Bwd → Merge Bwd → Rast Bwd → Readback(vertGradInt)
 *
 * 既存シェーダー (rasterize.cso, gradient.cso, antialias_fwd.cso, antialias_bwd.cso) を
 * そのまま利用し、2 つの小さなマージシェーダー (aa_merge_fwd.cso, aa_merge_bwd.cso) を追加。
 */
#include "pipeline_d3d12.h"

#if defined(_WIN32) || defined(_WIN64)

#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;

namespace diffrast
{

  // ── ヘルパ関数 ──

  static ComPtr<ID3D12Resource> pl_createBuffer(
      ID3D12Device *dev, UINT64 size,
      D3D12_HEAP_TYPE heap,
      D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE,
      D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON)
  {
    if (size == 0)
      size = 4;
    D3D12_HEAP_PROPERTIES hp = {};
    hp.Type = heap;
    D3D12_RESOURCE_DESC rd = {};
    rd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    rd.Width = size;
    rd.Height = 1;
    rd.DepthOrArraySize = 1;
    rd.MipLevels = 1;
    rd.Format = DXGI_FORMAT_UNKNOWN;
    rd.SampleDesc.Count = 1;
    rd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    rd.Flags = flags;
    ComPtr<ID3D12Resource> res;
    if (FAILED(dev->CreateCommittedResource(
            &hp, D3D12_HEAP_FLAG_NONE, &rd, state,
            nullptr, IID_PPV_ARGS(&res))))
      return nullptr;
    return res;
  }

  static void pl_transition(
      ID3D12GraphicsCommandList *cmd,
      ID3D12Resource *res,
      D3D12_RESOURCE_STATES &cur,
      D3D12_RESOURCE_STATES next)
  {
    if (cur == next)
      return;
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = res;
    b.Transition.StateBefore = cur;
    b.Transition.StateAfter = next;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    cmd->ResourceBarrier(1, &b);
    cur = next;
  }

  static void pl_uavBarrier(ID3D12GraphicsCommandList *cmd, ID3D12Resource *res)
  {
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = res;
    cmd->ResourceBarrier(1, &b);
  }

  static std::vector<uint8_t> pl_readBinaryFile(const std::string &path)
  {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f)
      return {};
    auto sz = static_cast<size_t>(f.tellg());
    if (sz == 0)
      return {};
    std::vector<uint8_t> data(sz);
    f.seekg(0);
    f.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(sz));
    return data;
  }

  static std::vector<uint8_t> pl_loadCSO(const char *name)
  {
    const std::string paths[] = {
        std::string("shaders/") + name,
        std::string("../shaders/") + name,
        std::string("../../shaders/") + name,
    };
    for (auto &p : paths)
    {
      auto data = pl_readBinaryFile(p);
      if (!data.empty())
        return data;
    }
    return {};
  }

  static ComPtr<ID3D12RootSignature> pl_createRootSig(
      ID3D12Device *dev,
      const D3D12_DESCRIPTOR_RANGE *ranges,
      UINT numRanges)
  {
    D3D12_ROOT_PARAMETER param = {};
    param.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    param.DescriptorTable.NumDescriptorRanges = numRanges;
    param.DescriptorTable.pDescriptorRanges = ranges;
    param.ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL;
    D3D12_ROOT_SIGNATURE_DESC desc = {};
    desc.NumParameters = 1;
    desc.pParameters = &param;
    desc.Flags = D3D12_ROOT_SIGNATURE_FLAG_NONE;
    ComPtr<ID3DBlob> blob, err;
    if (FAILED(D3D12SerializeRootSignature(
            &desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &err)))
      return nullptr;
    ComPtr<ID3D12RootSignature> rs;
    if (FAILED(dev->CreateRootSignature(
            0, blob->GetBufferPointer(), blob->GetBufferSize(),
            IID_PPV_ARGS(&rs))))
      return nullptr;
    return rs;
  }

  // ── 定数バッファ ──

  struct alignas(256) PlGpuConstants
  {
    float mvp[16];
    uint32_t res_x;
    uint32_t res_y;
    uint32_t num_verts;
    uint32_t num_tris;
    uint8_t _pad[176];
  };
  static_assert(sizeof(PlGpuConstants) == 256);

  // ── デスクリプタヒープスロット定義 ──
  //
  // Pass 0 — Rasterize Forward (slots 0–5)
  //   0: CBV b0 (constants)
  //   1: SRV t0 (vertices)          → vertexUpload
  //   2: SRV t1 (indices)           → indexUpload
  //   3: UAV u0 (geometry)          → geomDefault
  //   4: UAV u1 (frame)             → frameDefault
  //   5: UAV u2 (depth)             → depthDefault
  //
  // Pass 1 — AA Forward (slots 6–11)
  //   6:  CBV b0 (constants)
  //   7:  SRV t0 (vertices)         → vertexUpload
  //   8:  SRV t1 (indices)          → indexUpload
  //   9:  SRV t2 (geometry)         → geomDefault (SRV)
  //   10: SRV t3 (frame)            → frameDefault (SRV)
  //   11: UAV u0 (aa_adj_int)       → aaAdjIntDefault
  //
  // Pass 2 — AA Merge Forward (slots 12–15)
  //   12: CBV b0 (constants)
  //   13: SRV t0 (frame)            → frameDefault (SRV)
  //   14: SRV t1 (aa_adj_int)       → aaAdjIntDefault (SRV)
  //   15: UAV u0 (aa_frame)         → aaFrameDefault
  //
  // Pass 3 — AA Backward (slots 16–23)
  //   16: CBV b0 (constants)
  //   17: SRV t0 (vertices)         → vertexUpload
  //   18: SRV t1 (indices)          → indexUpload
  //   19: SRV t2 (geometry)         → geomDefault (SRV)
  //   20: SRV t3 (frame)            → frameDefault (SRV)
  //   21: SRV t4 (dL_d_aa_frame)    → dLdAaFrameUpload
  //   22: UAV u0 (dL_d_frame_adj_int) → dLdFrameAdjIntDefault
  //   23: UAV u1 (vertex_grad_int)  → vertGradIntDefault
  //
  // Pass 4 — AA Merge Backward (slots 24–27)
  //   24: CBV b0 (constants)
  //   25: SRV t0 (dL_d_aa_frame)    → dLdAaFrameUpload
  //   26: SRV t1 (dL_d_frame_adj_int) → dLdFrameAdjIntDefault (SRV)
  //   27: UAV u0 (dL_d_frame)       → dLdFrameDefault
  //
  // Pass 5 — Rasterize Backward (slots 28–34)
  //   28: CBV b0 (constants)
  //   29: SRV t0 (vertices)         → vertexUpload
  //   30: SRV t1 (indices)          → indexUpload
  //   31: SRV t2 (geometry)         → geomDefault (SRV)
  //   32: SRV t3 (frame)            → frameDefault (SRV)
  //   33: SRV t4 (dL_d_frame)       → dLdFrameDefault (SRV)
  //   34: UAV u0 (vertex_grad_int)  → vertGradIntDefault

  static constexpr UINT kPlDescTotal = 35;

  // ── PipelineD3D12 構造体 ──

  struct PipelineD3D12
  {
    int width = 0;
    int height = 0;
    bool gpuReady = false;
    bool buffersAllocated = false;

    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> cmdQueue;
    ComPtr<ID3D12CommandAllocator> cmdAlloc;
    ComPtr<ID3D12GraphicsCommandList> cmdList;
    ComPtr<ID3D12Fence> fence;
    HANDLE fenceEvent = nullptr;
    uint64_t fenceValue = 0;

    // 6 PSOs + ルートシグネチャ
    ComPtr<ID3D12RootSignature> rasterizeRS;  // CBV1 SRV2 UAV3
    ComPtr<ID3D12RootSignature> aaFwdRS;      // CBV1 SRV4 UAV1
    ComPtr<ID3D12RootSignature> mergeRS;      // CBV1 SRV2 UAV1 (fwd/bwd 共用)
    ComPtr<ID3D12RootSignature> aaBwdRS;      // CBV1 SRV5 UAV2
    ComPtr<ID3D12RootSignature> rastBwdRS;    // CBV1 SRV5 UAV1

    ComPtr<ID3D12PipelineState> rasterizePSO;
    ComPtr<ID3D12PipelineState> aaFwdPSO;
    ComPtr<ID3D12PipelineState> mergeFwdPSO;
    ComPtr<ID3D12PipelineState> aaBwdPSO;
    ComPtr<ID3D12PipelineState> mergeBwdPSO;
    ComPtr<ID3D12PipelineState> rastBwdPSO;

    ComPtr<ID3D12DescriptorHeap> srvUavHeap;
    UINT descSize = 0;

    uint32_t allocVerts = 0;
    uint32_t allocIndices = 0;
    uint32_t allocPixels = 0;

    uint32_t lastNumVerts = 0;
    uint32_t lastNumTris = 0;

    // Upload バッファ
    ComPtr<ID3D12Resource> vertexUpload;
    ComPtr<ID3D12Resource> indexUpload;
    ComPtr<ID3D12Resource> constantUpload;
    ComPtr<ID3D12Resource> dLdAaFrameUpload;

    // Default (GPU-resident, UAV)
    ComPtr<ID3D12Resource> geomDefault;
    ComPtr<ID3D12Resource> frameDefault;
    ComPtr<ID3D12Resource> depthDefault;
    ComPtr<ID3D12Resource> aaAdjIntDefault;
    ComPtr<ID3D12Resource> aaFrameDefault;
    ComPtr<ID3D12Resource> dLdFrameAdjIntDefault;
    ComPtr<ID3D12Resource> dLdFrameDefault;
    ComPtr<ID3D12Resource> vertGradIntDefault;

    // Readback
    ComPtr<ID3D12Resource> aaFrameReadback;
    ComPtr<ID3D12Resource> vertGradIntReadback;

    // Clear 用 Upload
    ComPtr<ID3D12Resource> depthClearUpload;
    ComPtr<ID3D12Resource> geomClearUpload;
    ComPtr<ID3D12Resource> frameClearUpload;
    ComPtr<ID3D12Resource> aaAdjIntClear;
    ComPtr<ID3D12Resource> dLdFrameAdjIntClear;
    ComPtr<ID3D12Resource> vertGradIntClear;

    // リソースステート追跡
    D3D12_RESOURCE_STATES geomState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES frameState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES depthState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES aaAdjIntState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES aaFrameState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES dLdFrameAdjIntState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES dLdFrameState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES vertGradIntState = D3D12_RESOURCE_STATE_COMMON;

    ~PipelineD3D12()
    {
      if (fenceEvent)
        CloseHandle(fenceEvent);
    }
  };

  void PipelineD3D12Deleter::operator()(PipelineD3D12 *p) const { delete p; }

  // ── GPU 待機 ──

  static void pl_waitForGpu(PipelineD3D12 &r)
  {
    r.fenceValue++;
    r.cmdQueue->Signal(r.fence.Get(), r.fenceValue);
    if (r.fence->GetCompletedValue() < r.fenceValue)
    {
      r.fence->SetEventOnCompletion(r.fenceValue, r.fenceEvent);
      WaitForSingleObject(r.fenceEvent, INFINITE);
    }
  }

  // ── Upload ヘルパ ──

  static void pl_uploadBuffer(ID3D12Resource *buf, const void *src, size_t bytes)
  {
    void *p = nullptr;
    buf->Map(0, nullptr, &p);
    std::memcpy(p, src, bytes);
    buf->Unmap(0, nullptr);
  }

  static void pl_uploadConstants(
      PipelineD3D12 &r,
      std::span<const float, 16> mvp,
      uint32_t numVerts, uint32_t numTris)
  {
    void *p = nullptr;
    r.constantUpload->Map(0, nullptr, &p);
    auto *c = static_cast<PlGpuConstants *>(p);
    std::memset(c, 0, sizeof(PlGpuConstants));
    std::memcpy(c->mvp, mvp.data(), 16 * sizeof(float));
    c->res_x = static_cast<uint32_t>(r.width);
    c->res_y = static_cast<uint32_t>(r.height);
    c->num_verts = numVerts;
    c->num_tris = numTris;
    r.constantUpload->Unmap(0, nullptr);
  }

  // ── デスクリプタ設定 ──

  static void pl_setupDescriptors(
      PipelineD3D12 &r,
      uint32_t numVerts, uint32_t numIndices, uint32_t numPixels)
  {
    auto cpuBase = r.srvUavHeap->GetCPUDescriptorHandleForHeapStart();
    auto handle = [&](UINT idx) -> D3D12_CPU_DESCRIPTOR_HANDLE
    {
      return {cpuBase.ptr + static_cast<SIZE_T>(idx) * r.descSize};
    };
    ID3D12Device *dev = r.device.Get();

    // SRV ヘルパ
    auto makeSRV = [&](UINT slot, ID3D12Resource *res, UINT count, UINT stride)
    {
      D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
      d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
      d.Format = DXGI_FORMAT_UNKNOWN;
      d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
      d.Buffer.NumElements = count;
      d.Buffer.StructureByteStride = stride;
      dev->CreateShaderResourceView(res, &d, handle(slot));
    };
    // UAV ヘルパ
    auto makeUAV = [&](UINT slot, ID3D12Resource *res, UINT count, UINT stride)
    {
      D3D12_UNORDERED_ACCESS_VIEW_DESC d = {};
      d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
      d.Format = DXGI_FORMAT_UNKNOWN;
      d.Buffer.NumElements = count;
      d.Buffer.StructureByteStride = stride;
      dev->CreateUnorderedAccessView(res, nullptr, &d, handle(slot));
    };
    // CBV ヘルパ
    auto makeCBV = [&](UINT slot)
    {
      D3D12_CONSTANT_BUFFER_VIEW_DESC d = {};
      d.BufferLocation = r.constantUpload->GetGPUVirtualAddress();
      d.SizeInBytes = 256;
      dev->CreateConstantBufferView(&d, handle(slot));
    };

    // ── Pass 0: Rasterize Forward (slots 0-5) ──
    makeCBV(0);
    makeSRV(1, r.vertexUpload.Get(), numVerts, sizeof(Vertex));
    makeSRV(2, r.indexUpload.Get(), numIndices, sizeof(uint32_t));
    makeUAV(3, r.geomDefault.Get(), numPixels, sizeof(GeometryPixel));
    makeUAV(4, r.frameDefault.Get(), numPixels, sizeof(FramePixel));
    makeUAV(5, r.depthDefault.Get(), numPixels, sizeof(uint32_t));

    // ── Pass 1: AA Forward (slots 6-11) ──
    makeCBV(6);
    makeSRV(7, r.vertexUpload.Get(), numVerts, sizeof(Vertex));
    makeSRV(8, r.indexUpload.Get(), numIndices, sizeof(uint32_t));
    makeSRV(9, r.geomDefault.Get(), numPixels, sizeof(GeometryPixel));
    makeSRV(10, r.frameDefault.Get(), numPixels, sizeof(FramePixel));
    makeUAV(11, r.aaAdjIntDefault.Get(), numPixels * 4, sizeof(int32_t));

    // ── Pass 2: AA Merge Forward (slots 12-15) ──
    makeCBV(12);
    makeSRV(13, r.frameDefault.Get(), numPixels, sizeof(FramePixel));
    makeSRV(14, r.aaAdjIntDefault.Get(), numPixels * 4, sizeof(int32_t));
    makeUAV(15, r.aaFrameDefault.Get(), numPixels, 16); // float4 per pixel

    // ── Pass 3: AA Backward (slots 16-23) ──
    makeCBV(16);
    makeSRV(17, r.vertexUpload.Get(), numVerts, sizeof(Vertex));
    makeSRV(18, r.indexUpload.Get(), numIndices, sizeof(uint32_t));
    makeSRV(19, r.geomDefault.Get(), numPixels, sizeof(GeometryPixel));
    makeSRV(20, r.frameDefault.Get(), numPixels, sizeof(FramePixel));
    makeSRV(21, r.dLdAaFrameUpload.Get(), numPixels, 16); // float4 per pixel
    makeUAV(22, r.dLdFrameAdjIntDefault.Get(), numPixels * 4, sizeof(int32_t));
    makeUAV(23, r.vertGradIntDefault.Get(), numVerts * 16, sizeof(int32_t));

    // ── Pass 4: AA Merge Backward (slots 24-27) ──
    makeCBV(24);
    makeSRV(25, r.dLdAaFrameUpload.Get(), numPixels * 4, sizeof(float));
    makeSRV(26, r.dLdFrameAdjIntDefault.Get(), numPixels * 4, sizeof(int32_t));
    makeUAV(27, r.dLdFrameDefault.Get(), numPixels * 4, sizeof(float));

    // ── Pass 5: Rasterize Backward (slots 28-34) ──
    makeCBV(28);
    makeSRV(29, r.vertexUpload.Get(), numVerts, sizeof(Vertex));
    makeSRV(30, r.indexUpload.Get(), numIndices, sizeof(uint32_t));
    makeSRV(31, r.geomDefault.Get(), numPixels, sizeof(GeometryPixel));
    makeSRV(32, r.frameDefault.Get(), numPixels, sizeof(FramePixel));
    makeSRV(33, r.dLdFrameDefault.Get(), numPixels, 16); // float4 per pixel
    makeUAV(34, r.vertGradIntDefault.Get(), numVerts * 16, sizeof(int32_t));
  }

  // ── バッファ確保 ──

  static bool pl_ensureBuffers(
      PipelineD3D12 &r,
      uint32_t numVerts, uint32_t numIndices, uint32_t numPixels)
  {
    bool changed = (!r.buffersAllocated ||
                    numVerts != r.allocVerts ||
                    numIndices != r.allocIndices ||
                    numPixels != r.allocPixels);
    if (!changed)
      return true;

    ID3D12Device *dev = r.device.Get();

    const auto mkUpload = [&](UINT64 sz)
    {
      return pl_createBuffer(dev, sz, D3D12_HEAP_TYPE_UPLOAD,
                             D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    };
    const auto mkDefault = [&](UINT64 sz)
    {
      return pl_createBuffer(dev, sz, D3D12_HEAP_TYPE_DEFAULT,
                             D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    };
    const auto mkReadback = [&](UINT64 sz)
    {
      return pl_createBuffer(dev, sz, D3D12_HEAP_TYPE_READBACK,
                             D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    };

    // Upload
    r.vertexUpload = mkUpload(static_cast<UINT64>(numVerts) * sizeof(Vertex));
    r.indexUpload = mkUpload(static_cast<UINT64>(numIndices) * sizeof(uint32_t));
    r.constantUpload = mkUpload(256);
    r.dLdAaFrameUpload = mkUpload(static_cast<UINT64>(numPixels) * 16);

    // Default (UAV)
    r.geomDefault = mkDefault(static_cast<UINT64>(numPixels) * sizeof(GeometryPixel));
    r.frameDefault = mkDefault(static_cast<UINT64>(numPixels) * sizeof(FramePixel));
    r.depthDefault = mkDefault(static_cast<UINT64>(numPixels) * sizeof(uint32_t));

    const UINT64 adjSize = static_cast<UINT64>(numPixels) * 4 * sizeof(int32_t);
    const UINT64 gradSize = static_cast<UINT64>(numVerts) * 16 * sizeof(int32_t);
    const UINT64 frameFloatSize = static_cast<UINT64>(numPixels) * 4 * sizeof(float);

    r.aaAdjIntDefault = mkDefault(adjSize);
    r.aaFrameDefault = mkDefault(static_cast<UINT64>(numPixels) * sizeof(FramePixel));
    r.dLdFrameAdjIntDefault = mkDefault(adjSize);
    r.dLdFrameDefault = mkDefault(frameFloatSize);
    r.vertGradIntDefault = mkDefault(gradSize);

    // Readback
    r.aaFrameReadback = mkReadback(static_cast<UINT64>(numPixels) * sizeof(FramePixel));
    r.vertGradIntReadback = mkReadback(gradSize);

    // Clear 用 Upload バッファ
    auto createZeroClear = [&](UINT64 sz)
    {
      auto buf = mkUpload(sz);
      void *p = nullptr;
      buf->Map(0, nullptr, &p);
      std::memset(p, 0, static_cast<size_t>(sz));
      buf->Unmap(0, nullptr);
      return buf;
    };

    // depth → asuint(1.0f)
    {
      auto sz = static_cast<UINT64>(numPixels) * sizeof(uint32_t);
      r.depthClearUpload = mkUpload(sz);
      void *p = nullptr;
      r.depthClearUpload->Map(0, nullptr, &p);
      auto *u = static_cast<uint32_t *>(p);
      const uint32_t kDepthOne = 0x3F800000u;
      for (uint32_t i = 0; i < numPixels; ++i)
        u[i] = kDepthOne;
      r.depthClearUpload->Unmap(0, nullptr);
    }

    // geometry → {0, 0, 1.0f, 0}
    {
      auto sz = static_cast<UINT64>(numPixels) * sizeof(GeometryPixel);
      r.geomClearUpload = mkUpload(sz);
      void *p = nullptr;
      r.geomClearUpload->Map(0, nullptr, &p);
      auto *gp = static_cast<GeometryPixel *>(p);
      for (uint32_t i = 0; i < numPixels; ++i)
        gp[i] = {0.f, 0.f, 1.f, 0};
      r.geomClearUpload->Unmap(0, nullptr);
    }

    // frame → all zero
    {
      auto sz = static_cast<UINT64>(numPixels) * sizeof(FramePixel);
      r.frameClearUpload = mkUpload(sz);
      void *p = nullptr;
      r.frameClearUpload->Map(0, nullptr, &p);
      std::memset(p, 0, static_cast<size_t>(sz));
      r.frameClearUpload->Unmap(0, nullptr);
    }

    r.aaAdjIntClear = createZeroClear(adjSize);
    r.dLdFrameAdjIntClear = createZeroClear(adjSize);
    r.vertGradIntClear = createZeroClear(gradSize);

    // ステートリセット
    r.geomState = D3D12_RESOURCE_STATE_COMMON;
    r.frameState = D3D12_RESOURCE_STATE_COMMON;
    r.depthState = D3D12_RESOURCE_STATE_COMMON;
    r.aaAdjIntState = D3D12_RESOURCE_STATE_COMMON;
    r.aaFrameState = D3D12_RESOURCE_STATE_COMMON;
    r.dLdFrameAdjIntState = D3D12_RESOURCE_STATE_COMMON;
    r.dLdFrameState = D3D12_RESOURCE_STATE_COMMON;
    r.vertGradIntState = D3D12_RESOURCE_STATE_COMMON;

    r.allocVerts = numVerts;
    r.allocIndices = numIndices;
    r.allocPixels = numPixels;
    r.buffersAllocated = true;

    pl_setupDescriptors(r, numVerts, numIndices, numPixels);
    return true;
  }

  // ── 作成 ──

  PipelineD3D12UniquePtr pipeline_d3d12_create(int width, int height)
  {
    auto r = PipelineD3D12UniquePtr(new PipelineD3D12());
    r->width = width;
    r->height = height;

    // 1. DXGI Factory → Adapter → Device
    ComPtr<IDXGIFactory4> factory;
    if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory))))
      return r;

    ComPtr<IDXGIAdapter1> adapter;
    bool found = false;
    for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i)
    {
      DXGI_ADAPTER_DESC1 ad;
      adapter->GetDesc1(&ad);
      if (ad.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)
        continue;
      if (SUCCEEDED(D3D12CreateDevice(
              adapter.Get(), D3D_FEATURE_LEVEL_11_0,
              IID_PPV_ARGS(&r->device))))
      {
        found = true;
        break;
      }
      adapter.Reset();
    }
    if (!found)
    {
      if (FAILED(factory->EnumWarpAdapter(IID_PPV_ARGS(&adapter))))
        return r;
      if (FAILED(D3D12CreateDevice(
              adapter.Get(), D3D_FEATURE_LEVEL_11_0,
              IID_PPV_ARGS(&r->device))))
        return r;
    }

    // 2. コマンドキュー
    D3D12_COMMAND_QUEUE_DESC qd = {};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    if (FAILED(r->device->CreateCommandQueue(&qd, IID_PPV_ARGS(&r->cmdQueue))))
      return r;

    // 3. コマンドアロケータ＋コマンドリスト
    if (FAILED(r->device->CreateCommandAllocator(
            D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&r->cmdAlloc))))
      return r;
    if (FAILED(r->device->CreateCommandList(
            0, D3D12_COMMAND_LIST_TYPE_DIRECT,
            r->cmdAlloc.Get(), nullptr,
            IID_PPV_ARGS(&r->cmdList))))
      return r;
    r->cmdList->Close();

    // 4. フェンス
    if (FAILED(r->device->CreateFence(
            0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&r->fence))))
      return r;
    r->fenceEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!r->fenceEvent)
      return r;

    // 5. CSO 読み込み（6 シェーダー）
    auto rasterizeCSO = pl_loadCSO("rasterize.cso");
    auto gradientCSO = pl_loadCSO("gradient.cso");
    auto aaFwdCSO = pl_loadCSO("antialias_fwd.cso");
    auto aaBwdCSO = pl_loadCSO("antialias_bwd.cso");
    auto mergeFwdCSO = pl_loadCSO("aa_merge_fwd.cso");
    auto mergeBwdCSO = pl_loadCSO("aa_merge_bwd.cso");

    if (rasterizeCSO.empty() || gradientCSO.empty() ||
        aaFwdCSO.empty() || aaBwdCSO.empty() ||
        mergeFwdCSO.empty() || mergeBwdCSO.empty())
      return r;

    // 6. ルートシグネチャ

    // Rasterize: CBV1 SRV2 UAV3
    {
      D3D12_DESCRIPTOR_RANGE ranges[3] = {};
      ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_CBV;
      ranges[0].NumDescriptors = 1;
      ranges[0].BaseShaderRegister = 0;
      ranges[0].OffsetInDescriptorsFromTableStart = 0;
      ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
      ranges[1].NumDescriptors = 2;
      ranges[1].BaseShaderRegister = 0;
      ranges[1].OffsetInDescriptorsFromTableStart = 1;
      ranges[2].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
      ranges[2].NumDescriptors = 3;
      ranges[2].BaseShaderRegister = 0;
      ranges[2].OffsetInDescriptorsFromTableStart = 3;
      r->rasterizeRS = pl_createRootSig(r->device.Get(), ranges, 3);
      if (!r->rasterizeRS)
        return r;
    }

    // AA Forward: CBV1 SRV4 UAV1
    {
      D3D12_DESCRIPTOR_RANGE ranges[3] = {};
      ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_CBV;
      ranges[0].NumDescriptors = 1;
      ranges[0].BaseShaderRegister = 0;
      ranges[0].OffsetInDescriptorsFromTableStart = 0;
      ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
      ranges[1].NumDescriptors = 4;
      ranges[1].BaseShaderRegister = 0;
      ranges[1].OffsetInDescriptorsFromTableStart = 1;
      ranges[2].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
      ranges[2].NumDescriptors = 1;
      ranges[2].BaseShaderRegister = 0;
      ranges[2].OffsetInDescriptorsFromTableStart = 5;
      r->aaFwdRS = pl_createRootSig(r->device.Get(), ranges, 3);
      if (!r->aaFwdRS)
        return r;
    }

    // Merge (fwd/bwd shared): CBV1 SRV2 UAV1
    {
      D3D12_DESCRIPTOR_RANGE ranges[3] = {};
      ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_CBV;
      ranges[0].NumDescriptors = 1;
      ranges[0].BaseShaderRegister = 0;
      ranges[0].OffsetInDescriptorsFromTableStart = 0;
      ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
      ranges[1].NumDescriptors = 2;
      ranges[1].BaseShaderRegister = 0;
      ranges[1].OffsetInDescriptorsFromTableStart = 1;
      ranges[2].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
      ranges[2].NumDescriptors = 1;
      ranges[2].BaseShaderRegister = 0;
      ranges[2].OffsetInDescriptorsFromTableStart = 3;
      r->mergeRS = pl_createRootSig(r->device.Get(), ranges, 3);
      if (!r->mergeRS)
        return r;
    }

    // AA Backward: CBV1 SRV5 UAV2
    {
      D3D12_DESCRIPTOR_RANGE ranges[3] = {};
      ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_CBV;
      ranges[0].NumDescriptors = 1;
      ranges[0].BaseShaderRegister = 0;
      ranges[0].OffsetInDescriptorsFromTableStart = 0;
      ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
      ranges[1].NumDescriptors = 5;
      ranges[1].BaseShaderRegister = 0;
      ranges[1].OffsetInDescriptorsFromTableStart = 1;
      ranges[2].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
      ranges[2].NumDescriptors = 2;
      ranges[2].BaseShaderRegister = 0;
      ranges[2].OffsetInDescriptorsFromTableStart = 6;
      r->aaBwdRS = pl_createRootSig(r->device.Get(), ranges, 3);
      if (!r->aaBwdRS)
        return r;
    }

    // Rasterize Backward: CBV1 SRV5 UAV1
    {
      D3D12_DESCRIPTOR_RANGE ranges[3] = {};
      ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_CBV;
      ranges[0].NumDescriptors = 1;
      ranges[0].BaseShaderRegister = 0;
      ranges[0].OffsetInDescriptorsFromTableStart = 0;
      ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
      ranges[1].NumDescriptors = 5;
      ranges[1].BaseShaderRegister = 0;
      ranges[1].OffsetInDescriptorsFromTableStart = 1;
      ranges[2].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
      ranges[2].NumDescriptors = 1;
      ranges[2].BaseShaderRegister = 0;
      ranges[2].OffsetInDescriptorsFromTableStart = 6;
      r->rastBwdRS = pl_createRootSig(r->device.Get(), ranges, 3);
      if (!r->rastBwdRS)
        return r;
    }

    // 7. PSO
    auto makePSO = [&](ID3D12RootSignature *rs, const std::vector<uint8_t> &cso)
        -> ComPtr<ID3D12PipelineState>
    {
      D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
      pd.pRootSignature = rs;
      pd.CS.pShaderBytecode = cso.data();
      pd.CS.BytecodeLength = cso.size();
      ComPtr<ID3D12PipelineState> pso;
      if (FAILED(r->device->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso))))
        return nullptr;
      return pso;
    };

    r->rasterizePSO = makePSO(r->rasterizeRS.Get(), rasterizeCSO);
    r->aaFwdPSO = makePSO(r->aaFwdRS.Get(), aaFwdCSO);
    r->mergeFwdPSO = makePSO(r->mergeRS.Get(), mergeFwdCSO);
    r->aaBwdPSO = makePSO(r->aaBwdRS.Get(), aaBwdCSO);
    r->mergeBwdPSO = makePSO(r->mergeRS.Get(), mergeBwdCSO);
    r->rastBwdPSO = makePSO(r->rastBwdRS.Get(), gradientCSO);

    if (!r->rasterizePSO || !r->aaFwdPSO || !r->mergeFwdPSO ||
        !r->aaBwdPSO || !r->mergeBwdPSO || !r->rastBwdPSO)
      return r;

    // 8. デスクリプタヒープ
    {
      D3D12_DESCRIPTOR_HEAP_DESC hd = {};
      hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
      hd.NumDescriptors = kPlDescTotal;
      hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
      if (FAILED(r->device->CreateDescriptorHeap(
              &hd, IID_PPV_ARGS(&r->srvUavHeap))))
        return r;
      r->descSize = r->device->GetDescriptorHandleIncrementSize(
          D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
    }

    r->gpuReady = true;
    return r;
  }

  // ── フォワードパス ──

  void pipeline_d3d12_forward(
      PipelineD3D12 &r,
      std::span<const Vertex> vertices,
      std::span<const uint32_t> indices,
      std::span<const float, 16> model_view_proj_4x4,
      std::span<FramePixel> out_aa_frame)
  {
    if (!r.gpuReady || out_aa_frame.empty())
      return;

    const auto numVerts = static_cast<uint32_t>(vertices.size());
    const auto numIndices = static_cast<uint32_t>(indices.size());
    const auto numTris = numIndices / 3;
    const auto numPixels = static_cast<uint32_t>(r.width) * static_cast<uint32_t>(r.height);

    if (numVerts == 0 || numTris == 0)
      return;

    if (!pl_ensureBuffers(r, numVerts, numIndices, numPixels))
      return;

    // Upload: vertices, indices, constants (一度だけ)
    pl_uploadBuffer(r.vertexUpload.Get(), vertices.data(),
                    static_cast<size_t>(numVerts) * sizeof(Vertex));
    pl_uploadBuffer(r.indexUpload.Get(), indices.data(),
                    static_cast<size_t>(numIndices) * sizeof(uint32_t));
    pl_uploadConstants(r, model_view_proj_4x4, numVerts, numTris);

    r.lastNumVerts = numVerts;
    r.lastNumTris = numTris;

    // コマンド記録開始
    r.cmdAlloc->Reset();
    r.cmdList->Reset(r.cmdAlloc.Get(), nullptr);
    auto *cmd = r.cmdList.Get();

    ID3D12DescriptorHeap *heaps[] = {r.srvUavHeap.Get()};
    cmd->SetDescriptorHeaps(1, heaps);
    auto gpuBase = r.srvUavHeap->GetGPUDescriptorHandleForHeapStart();

    // ─── Pass 0: Rasterize Forward ───
    // クリア
    pl_transition(cmd, r.geomDefault.Get(), r.geomState, D3D12_RESOURCE_STATE_COPY_DEST);
    pl_transition(cmd, r.frameDefault.Get(), r.frameState, D3D12_RESOURCE_STATE_COPY_DEST);
    pl_transition(cmd, r.depthDefault.Get(), r.depthState, D3D12_RESOURCE_STATE_COPY_DEST);
    cmd->CopyResource(r.geomDefault.Get(), r.geomClearUpload.Get());
    cmd->CopyResource(r.frameDefault.Get(), r.frameClearUpload.Get());
    cmd->CopyResource(r.depthDefault.Get(), r.depthClearUpload.Get());

    pl_transition(cmd, r.geomDefault.Get(), r.geomState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    pl_transition(cmd, r.frameDefault.Get(), r.frameState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    pl_transition(cmd, r.depthDefault.Get(), r.depthState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    cmd->SetComputeRootSignature(r.rasterizeRS.Get());
    cmd->SetPipelineState(r.rasterizePSO.Get());
    cmd->SetComputeRootDescriptorTable(0, gpuBase); // slots 0-5
    cmd->Dispatch((numTris + 63) / 64, 1, 1);

    // UAV バリア → SRV に遷移（AA が geometry/frame を読む）
    pl_uavBarrier(cmd, r.geomDefault.Get());
    pl_uavBarrier(cmd, r.frameDefault.Get());
    pl_transition(cmd, r.geomDefault.Get(), r.geomState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    pl_transition(cmd, r.frameDefault.Get(), r.frameState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // ─── Pass 1: AA Forward ───
    // aaAdjInt クリア
    pl_transition(cmd, r.aaAdjIntDefault.Get(), r.aaAdjIntState, D3D12_RESOURCE_STATE_COPY_DEST);
    cmd->CopyResource(r.aaAdjIntDefault.Get(), r.aaAdjIntClear.Get());
    pl_transition(cmd, r.aaAdjIntDefault.Get(), r.aaAdjIntState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    cmd->SetComputeRootSignature(r.aaFwdRS.Get());
    cmd->SetPipelineState(r.aaFwdPSO.Get());
    D3D12_GPU_DESCRIPTOR_HANDLE aaFwdBase = {gpuBase.ptr + 6ULL * r.descSize};
    cmd->SetComputeRootDescriptorTable(0, aaFwdBase);
    cmd->Dispatch(
        (static_cast<uint32_t>(r.width) + 7) / 8,
        (static_cast<uint32_t>(r.height) + 7) / 8,
        1);

    // ─── Pass 2: AA Merge Forward ───
    pl_uavBarrier(cmd, r.aaAdjIntDefault.Get());
    pl_transition(cmd, r.aaAdjIntDefault.Get(), r.aaAdjIntState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    pl_transition(cmd, r.aaFrameDefault.Get(), r.aaFrameState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    cmd->SetComputeRootSignature(r.mergeRS.Get());
    cmd->SetPipelineState(r.mergeFwdPSO.Get());
    D3D12_GPU_DESCRIPTOR_HANDLE mergeFwdBase = {gpuBase.ptr + 12ULL * r.descSize};
    cmd->SetComputeRootDescriptorTable(0, mergeFwdBase);
    cmd->Dispatch((numPixels + 255) / 256, 1, 1);

    // ─── Readback aaFrame のみ ───
    pl_uavBarrier(cmd, r.aaFrameDefault.Get());
    pl_transition(cmd, r.aaFrameDefault.Get(), r.aaFrameState, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmd->CopyResource(r.aaFrameReadback.Get(), r.aaFrameDefault.Get());

    cmd->Close();
    ID3D12CommandList *lists[] = {cmd};
    r.cmdQueue->ExecuteCommandLists(1, lists);
    pl_waitForGpu(r);

    // CPU に読み戻し
    {
      void *p = nullptr;
      const SIZE_T sz = static_cast<SIZE_T>(numPixels) * sizeof(FramePixel);
      D3D12_RANGE range = {0, sz};
      r.aaFrameReadback->Map(0, &range, &p);
      std::memcpy(out_aa_frame.data(), p, sz);
      D3D12_RANGE empty = {0, 0};
      r.aaFrameReadback->Unmap(0, &empty);
    }
  }

  // ── バックワードパス ──

  void pipeline_d3d12_backward(
      PipelineD3D12 &r,
      std::span<const float> dL_d_aa_frame,
      std::span<VertexGrad> vertex_grad)
  {
    if (!r.gpuReady || !r.buffersAllocated)
      return;
    if (vertex_grad.empty() || dL_d_aa_frame.empty())
      return;
    if (r.lastNumVerts == 0 || r.lastNumTris == 0)
      return;

    const uint32_t numVerts = r.lastNumVerts;
    const uint32_t numPixels = r.allocPixels;

    // Upload: dL_d_aa_frame のみ
    pl_uploadBuffer(r.dLdAaFrameUpload.Get(), dL_d_aa_frame.data(),
                    static_cast<size_t>(numPixels) * 4 * sizeof(float));

    // コマンド記録開始
    r.cmdAlloc->Reset();
    r.cmdList->Reset(r.cmdAlloc.Get(), nullptr);
    auto *cmd = r.cmdList.Get();

    ID3D12DescriptorHeap *heaps[] = {r.srvUavHeap.Get()};
    cmd->SetDescriptorHeaps(1, heaps);
    auto gpuBase = r.srvUavHeap->GetGPUDescriptorHandleForHeapStart();

    // geometry/frame は forward 後に SRV 状態（または COPY_SOURCE）。SRV に遷移
    pl_transition(cmd, r.geomDefault.Get(), r.geomState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    pl_transition(cmd, r.frameDefault.Get(), r.frameState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // ─── Pass 3: AA Backward ───
    // クリア
    pl_transition(cmd, r.dLdFrameAdjIntDefault.Get(), r.dLdFrameAdjIntState, D3D12_RESOURCE_STATE_COPY_DEST);
    pl_transition(cmd, r.vertGradIntDefault.Get(), r.vertGradIntState, D3D12_RESOURCE_STATE_COPY_DEST);
    cmd->CopyResource(r.dLdFrameAdjIntDefault.Get(), r.dLdFrameAdjIntClear.Get());
    cmd->CopyResource(r.vertGradIntDefault.Get(), r.vertGradIntClear.Get());
    pl_transition(cmd, r.dLdFrameAdjIntDefault.Get(), r.dLdFrameAdjIntState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    pl_transition(cmd, r.vertGradIntDefault.Get(), r.vertGradIntState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    cmd->SetComputeRootSignature(r.aaBwdRS.Get());
    cmd->SetPipelineState(r.aaBwdPSO.Get());
    D3D12_GPU_DESCRIPTOR_HANDLE aaBwdBase = {gpuBase.ptr + 16ULL * r.descSize};
    cmd->SetComputeRootDescriptorTable(0, aaBwdBase);
    cmd->Dispatch(
        (static_cast<uint32_t>(r.width) + 7) / 8,
        (static_cast<uint32_t>(r.height) + 7) / 8,
        1);

    // ─── Pass 4: AA Merge Backward ───
    pl_uavBarrier(cmd, r.dLdFrameAdjIntDefault.Get());
    pl_transition(cmd, r.dLdFrameAdjIntDefault.Get(), r.dLdFrameAdjIntState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    pl_transition(cmd, r.dLdFrameDefault.Get(), r.dLdFrameState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    cmd->SetComputeRootSignature(r.mergeRS.Get());
    cmd->SetPipelineState(r.mergeBwdPSO.Get());
    D3D12_GPU_DESCRIPTOR_HANDLE mergeBwdBase = {gpuBase.ptr + 24ULL * r.descSize};
    cmd->SetComputeRootDescriptorTable(0, mergeBwdBase);
    cmd->Dispatch((numPixels * 4 + 255) / 256, 1, 1);

    // ─── Pass 5: Rasterize Backward ───
    pl_uavBarrier(cmd, r.dLdFrameDefault.Get());
    pl_transition(cmd, r.dLdFrameDefault.Get(), r.dLdFrameState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    // vertGradInt はまだ UAV 状態（AA bwd の出力がある）。
    // rast bwd も同じバッファに InterlockedAdd するので UAV バリアで同期
    pl_uavBarrier(cmd, r.vertGradIntDefault.Get());

    cmd->SetComputeRootSignature(r.rastBwdRS.Get());
    cmd->SetPipelineState(r.rastBwdPSO.Get());
    D3D12_GPU_DESCRIPTOR_HANDLE rastBwdBase = {gpuBase.ptr + 28ULL * r.descSize};
    cmd->SetComputeRootDescriptorTable(0, rastBwdBase);
    cmd->Dispatch(
        (static_cast<uint32_t>(r.width) + 7) / 8,
        (static_cast<uint32_t>(r.height) + 7) / 8,
        1);

    // ─── Readback vertGradInt のみ ───
    pl_uavBarrier(cmd, r.vertGradIntDefault.Get());
    pl_transition(cmd, r.vertGradIntDefault.Get(), r.vertGradIntState, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmd->CopyResource(r.vertGradIntReadback.Get(), r.vertGradIntDefault.Get());

    cmd->Close();
    ID3D12CommandList *lists[] = {cmd};
    r.cmdQueue->ExecuteCommandLists(1, lists);
    pl_waitForGpu(r);

    // CPU に読み戻し + int→float デコード
    {
      void *p = nullptr;
      const SIZE_T sz = static_cast<SIZE_T>(numVerts) * 16 * sizeof(int32_t);
      D3D12_RANGE range = {0, sz};
      r.vertGradIntReadback->Map(0, &range, &p);
      const auto *ints = static_cast<const int32_t *>(p);

      static constexpr float kInvScale = 1.0f / 1000000.0f;
      const auto outCount = static_cast<uint32_t>(vertex_grad.size());
      const auto n = (std::min)(numVerts, outCount);
      for (uint32_t v = 0; v < n; ++v)
      {
        for (int d = 0; d < 3; ++d)
          vertex_grad[v].d_position[d] = static_cast<float>(ints[v * 16 + d]) * kInvScale;
        for (int c = 0; c < 3; ++c)
          vertex_grad[v].d_color[c] = static_cast<float>(ints[v * 16 + 4 + c]) * kInvScale;
      }

      D3D12_RANGE empty = {0, 0};
      r.vertGradIntReadback->Unmap(0, &empty);
    }
  }

} // namespace diffrast

#else // !Windows

namespace diffrast
{
  void PipelineD3D12Deleter::operator()(PipelineD3D12 *p) const { delete p; }
  PipelineD3D12UniquePtr pipeline_d3d12_create(int, int) { return nullptr; }
  void pipeline_d3d12_forward(PipelineD3D12 &, std::span<const Vertex>,
                              std::span<const uint32_t>, std::span<const float, 16>,
                              std::span<FramePixel>) {}
  void pipeline_d3d12_backward(PipelineD3D12 &, std::span<const float>,
                               std::span<VertexGrad>) {}
} // namespace diffrast

#endif
