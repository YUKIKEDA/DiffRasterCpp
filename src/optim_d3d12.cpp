/**
 * @file optim_d3d12.cpp
 * @brief D3D12 全 GPU 最適化ループ
 *
 * ラスタライズ＋アンチエイリアスのフォワード・バックワード、MSE 損失/勾配計算、
 * SGD 頂点更新を全て 1 つの D3D12 コマンドリストで N 反復実行する。
 *
 * Per-iteration GPU passes (8 dispatches + clears):
 *   Clear(geom,frame,depth,aaAdjInt,dLdFrameAdjInt)
 *   → Rasterize Fwd → AA Fwd → AA Merge Fwd
 *   → Loss MSE (+ dL_d_aa gradient)
 *   → AA Bwd → AA Merge Bwd → Rast Bwd
 *   → Vertex Update (SGD + grad clear)
 *
 * PCIe 転送: 初回アップロード (vertices,indices,MVP,target) と
 *            最終 readback (partialLoss, vertices) のみ。
 */
#include "optim_d3d12.h"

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

  // ── ヘルパ関数（pipeline_d3d12.cpp と同一パターン） ──

  static ComPtr<ID3D12Resource> opt_createBuffer(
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

  static void opt_transition(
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

  static void opt_uavBarrier(ID3D12GraphicsCommandList *cmd, ID3D12Resource *res)
  {
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = res;
    cmd->ResourceBarrier(1, &b);
  }

  static std::vector<uint8_t> opt_readBinaryFile(const std::string &path)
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

  static std::vector<uint8_t> opt_loadCSO(const char *name)
  {
    const std::string paths[] = {
        std::string("shaders/") + name,
        std::string("../shaders/") + name,
        std::string("../../shaders/") + name,
    };
    for (auto &p : paths)
    {
      auto data = opt_readBinaryFile(p);
      if (!data.empty())
        return data;
    }
    return {};
  }

  static ComPtr<ID3D12RootSignature> opt_createRootSig(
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

  static void opt_uploadBuffer(ID3D12Resource *buf, const void *src, size_t bytes)
  {
    void *p = nullptr;
    buf->Map(0, nullptr, &p);
    std::memcpy(p, src, bytes);
    buf->Unmap(0, nullptr);
  }

  // ── 定数バッファ（拡張: learning_rate 追加） ──

  struct alignas(256) OptGpuConstants
  {
    float mvp[16];
    uint32_t res_x;
    uint32_t res_y;
    uint32_t num_verts;
    uint32_t num_tris;
    float learning_rate;
    uint8_t _pad[172];
  };
  static_assert(sizeof(OptGpuConstants) == 256);

  // ── デスクリプタヒープスロット定義 ──
  //
  // Pass 0 — Rasterize Forward (slots 0–5)
  //   0: CBV b0     1: SRV t0 (vertices) → vertexDefault
  //   2: SRV t1 (indices)  → indexUpload
  //   3: UAV u0 (geometry) → geomDefault
  //   4: UAV u1 (frame)    → frameDefault
  //   5: UAV u2 (depth)    → depthDefault
  //
  // Pass 1 — AA Forward (slots 6–11)
  //   6: CBV    7: SRV t0 (vertices)  8: SRV t1 (indices)
  //   9: SRV t2 (geometry) → SRV   10: SRV t3 (frame) → SRV
  //  11: UAV u0 (aaAdjInt)
  //
  // Pass 2 — AA Merge Forward (slots 12–15)
  //  12: CBV   13: SRV t0 (frame)   14: SRV t1 (aaAdjInt)
  //  15: UAV u0 (aaFrame)
  //
  // Pass 3 — Loss MSE (slots 16–20) [NEW]
  //  16: CBV   17: SRV t0 (aaFrame)   18: SRV t1 (target)
  //  19: UAV u0 (dLdAaFrame)   20: UAV u1 (partialLoss)
  //
  // Pass 4 — AA Backward (slots 21–28)
  //  21: CBV   22: SRV t0 (vertices)   23: SRV t1 (indices)
  //  24: SRV t2 (geometry)   25: SRV t3 (frame)
  //  26: SRV t4 (dLdAaFrame)
  //  27: UAV u0 (dLdFrameAdjInt)   28: UAV u1 (vertGradInt)
  //
  // Pass 5 — AA Merge Backward (slots 29–32)
  //  29: CBV   30: SRV t0 (dLdAaFrame as float)
  //  31: SRV t1 (dLdFrameAdjInt)   32: UAV u0 (dLdFrame)
  //
  // Pass 6 — Rasterize Backward (slots 33–39)
  //  33: CBV   34: SRV t0 (vertices)   35: SRV t1 (indices)
  //  36: SRV t2 (geometry)   37: SRV t3 (frame)
  //  38: SRV t4 (dLdFrame)   39: UAV u0 (vertGradInt)
  //
  // Pass 7 — Vertex Update (slots 40–42) [NEW]
  //  40: CBV   41: UAV u0 (vertices)   42: UAV u1 (vertGradInt)

  static constexpr UINT kOptDescTotal = 43;

  // ── OptimD3D12 構造体 ──

  struct OptimD3D12
  {
    int width = 0;
    int height = 0;
    bool gpuReady = false;
    bool buffersAllocated = false;
    bool sceneReady = false;
    bool targetReady = false;

    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> cmdQueue;
    ComPtr<ID3D12CommandAllocator> cmdAlloc;
    ComPtr<ID3D12GraphicsCommandList> cmdList;
    ComPtr<ID3D12Fence> fence;
    HANDLE fenceEvent = nullptr;
    uint64_t fenceValue = 0;

    // 8 PSOs + ルートシグネチャ
    ComPtr<ID3D12RootSignature> rasterizeRS;  // CBV1 SRV2 UAV3
    ComPtr<ID3D12RootSignature> aaFwdRS;      // CBV1 SRV4 UAV1
    ComPtr<ID3D12RootSignature> mergeRS;      // CBV1 SRV2 UAV1 (fwd/bwd 共用)
    ComPtr<ID3D12RootSignature> aaBwdRS;      // CBV1 SRV5 UAV2
    ComPtr<ID3D12RootSignature> rastBwdRS;    // CBV1 SRV5 UAV1
    ComPtr<ID3D12RootSignature> lossMseRS;    // CBV1 SRV2 UAV2
    ComPtr<ID3D12RootSignature> vertUpdateRS; // CBV1 UAV2

    ComPtr<ID3D12PipelineState> rasterizePSO;
    ComPtr<ID3D12PipelineState> aaFwdPSO;
    ComPtr<ID3D12PipelineState> mergeFwdPSO;
    ComPtr<ID3D12PipelineState> aaBwdPSO;
    ComPtr<ID3D12PipelineState> mergeBwdPSO;
    ComPtr<ID3D12PipelineState> rastBwdPSO;
    ComPtr<ID3D12PipelineState> lossMsePSO;
    ComPtr<ID3D12PipelineState> vertUpdatePSO;

    ComPtr<ID3D12DescriptorHeap> srvUavHeap;
    UINT descSize = 0;

    uint32_t allocVerts = 0;
    uint32_t allocIndices = 0;
    uint32_t allocPixels = 0;
    uint32_t numVerts = 0;
    uint32_t numTris = 0;

    // Upload バッファ
    ComPtr<ID3D12Resource> vertexUpload;
    ComPtr<ID3D12Resource> indexUpload;
    ComPtr<ID3D12Resource> constantUpload;
    ComPtr<ID3D12Resource> targetUpload;

    // Default (GPU-resident) — 作業バッファ
    ComPtr<ID3D12Resource> vertexDefault;
    ComPtr<ID3D12Resource> geomDefault;
    ComPtr<ID3D12Resource> frameDefault;
    ComPtr<ID3D12Resource> depthDefault;
    ComPtr<ID3D12Resource> aaAdjIntDefault;
    ComPtr<ID3D12Resource> aaFrameDefault;
    ComPtr<ID3D12Resource> targetDefault;
    ComPtr<ID3D12Resource> dLdAaFrameDefault;
    ComPtr<ID3D12Resource> dLdFrameAdjIntDefault;
    ComPtr<ID3D12Resource> dLdFrameDefault;
    ComPtr<ID3D12Resource> vertGradIntDefault;
    ComPtr<ID3D12Resource> partialLossDefault;

    // Default — クリアソース（GPU-to-GPU 高速コピー用）
    ComPtr<ID3D12Resource> geomClearDefault;
    ComPtr<ID3D12Resource> frameClearDefault;
    ComPtr<ID3D12Resource> depthClearDefault;
    ComPtr<ID3D12Resource> aaAdjIntClearDefault;
    ComPtr<ID3D12Resource> dLdFrameAdjIntClearDefault;

    // Readback
    ComPtr<ID3D12Resource> partialLossReadback;
    ComPtr<ID3D12Resource> vertexReadback;

    // リソースステート追跡
    D3D12_RESOURCE_STATES vertexState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES geomState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES frameState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES depthState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES aaAdjIntState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES aaFrameState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES targetState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES dLdAaFrameState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES dLdFrameAdjIntState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES dLdFrameState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES vertGradIntState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES partialLossState = D3D12_RESOURCE_STATE_COMMON;

    // クリアソースステート（初期化後 COPY_SOURCE 固定）
    D3D12_RESOURCE_STATES geomClearState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES frameClearState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES depthClearState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES aaAdjIntClearState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES dLdFrameAdjIntClearState = D3D12_RESOURCE_STATE_COMMON;

    ~OptimD3D12()
    {
      if (fenceEvent)
        CloseHandle(fenceEvent);
    }
  };

  void OptimD3D12Deleter::operator()(OptimD3D12 *p) const { delete p; }

  // ── GPU 待機 ──

  static void opt_waitForGpu(OptimD3D12 &r)
  {
    r.fenceValue++;
    r.cmdQueue->Signal(r.fence.Get(), r.fenceValue);
    if (r.fence->GetCompletedValue() < r.fenceValue)
    {
      r.fence->SetEventOnCompletion(r.fenceValue, r.fenceEvent);
      WaitForSingleObject(r.fenceEvent, INFINITE);
    }
  }

  // ── デスクリプタ設定 ──

  static void opt_setupDescriptors(
      OptimD3D12 &r,
      uint32_t numVerts, uint32_t numIndices, uint32_t numPixels)
  {
    auto cpuBase = r.srvUavHeap->GetCPUDescriptorHandleForHeapStart();
    auto handle = [&](UINT idx) -> D3D12_CPU_DESCRIPTOR_HANDLE
    {
      return {cpuBase.ptr + static_cast<SIZE_T>(idx) * r.descSize};
    };
    ID3D12Device *dev = r.device.Get();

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
    auto makeUAV = [&](UINT slot, ID3D12Resource *res, UINT count, UINT stride)
    {
      D3D12_UNORDERED_ACCESS_VIEW_DESC d = {};
      d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
      d.Format = DXGI_FORMAT_UNKNOWN;
      d.Buffer.NumElements = count;
      d.Buffer.StructureByteStride = stride;
      dev->CreateUnorderedAccessView(res, nullptr, &d, handle(slot));
    };
    auto makeCBV = [&](UINT slot)
    {
      D3D12_CONSTANT_BUFFER_VIEW_DESC d = {};
      d.BufferLocation = r.constantUpload->GetGPUVirtualAddress();
      d.SizeInBytes = 256;
      dev->CreateConstantBufferView(&d, handle(slot));
    };

    // ── Pass 0: Rasterize Forward (slots 0-5) ──
    makeCBV(0);
    makeSRV(1, r.vertexDefault.Get(), numVerts, sizeof(Vertex));
    makeSRV(2, r.indexUpload.Get(), numIndices, sizeof(uint32_t));
    makeUAV(3, r.geomDefault.Get(), numPixels, sizeof(GeometryPixel));
    makeUAV(4, r.frameDefault.Get(), numPixels, sizeof(FramePixel));
    makeUAV(5, r.depthDefault.Get(), numPixels, sizeof(uint32_t));

    // ── Pass 1: AA Forward (slots 6-11) ──
    makeCBV(6);
    makeSRV(7, r.vertexDefault.Get(), numVerts, sizeof(Vertex));
    makeSRV(8, r.indexUpload.Get(), numIndices, sizeof(uint32_t));
    makeSRV(9, r.geomDefault.Get(), numPixels, sizeof(GeometryPixel));
    makeSRV(10, r.frameDefault.Get(), numPixels, sizeof(FramePixel));
    makeUAV(11, r.aaAdjIntDefault.Get(), numPixels * 4, sizeof(int32_t));

    // ── Pass 2: AA Merge Forward (slots 12-15) ──
    makeCBV(12);
    makeSRV(13, r.frameDefault.Get(), numPixels, sizeof(FramePixel));
    makeSRV(14, r.aaAdjIntDefault.Get(), numPixels * 4, sizeof(int32_t));
    makeUAV(15, r.aaFrameDefault.Get(), numPixels, 16); // float4 per pixel

    // ── Pass 3: Loss MSE (slots 16-20) ──
    uint32_t numWg = (numPixels + 255) / 256;
    makeCBV(16);
    makeSRV(17, r.aaFrameDefault.Get(), numPixels, 16); // float4 per pixel
    makeSRV(18, r.targetDefault.Get(), numPixels, 16);   // float4 per pixel
    makeUAV(19, r.dLdAaFrameDefault.Get(), numPixels, 16);
    makeUAV(20, r.partialLossDefault.Get(), numWg, sizeof(float));

    // ── Pass 4: AA Backward (slots 21-28) ──
    makeCBV(21);
    makeSRV(22, r.vertexDefault.Get(), numVerts, sizeof(Vertex));
    makeSRV(23, r.indexUpload.Get(), numIndices, sizeof(uint32_t));
    makeSRV(24, r.geomDefault.Get(), numPixels, sizeof(GeometryPixel));
    makeSRV(25, r.frameDefault.Get(), numPixels, sizeof(FramePixel));
    makeSRV(26, r.dLdAaFrameDefault.Get(), numPixels, 16);
    makeUAV(27, r.dLdFrameAdjIntDefault.Get(), numPixels * 4, sizeof(int32_t));
    makeUAV(28, r.vertGradIntDefault.Get(), numVerts * 16, sizeof(int32_t));

    // ── Pass 5: AA Merge Backward (slots 29-32) ──
    makeCBV(29);
    makeSRV(30, r.dLdAaFrameDefault.Get(), numPixels * 4, sizeof(float));
    makeSRV(31, r.dLdFrameAdjIntDefault.Get(), numPixels * 4, sizeof(int32_t));
    makeUAV(32, r.dLdFrameDefault.Get(), numPixels * 4, sizeof(float));

    // ── Pass 6: Rasterize Backward (slots 33-39) ──
    makeCBV(33);
    makeSRV(34, r.vertexDefault.Get(), numVerts, sizeof(Vertex));
    makeSRV(35, r.indexUpload.Get(), numIndices, sizeof(uint32_t));
    makeSRV(36, r.geomDefault.Get(), numPixels, sizeof(GeometryPixel));
    makeSRV(37, r.frameDefault.Get(), numPixels, sizeof(FramePixel));
    makeSRV(38, r.dLdFrameDefault.Get(), numPixels, 16);
    makeUAV(39, r.vertGradIntDefault.Get(), numVerts * 16, sizeof(int32_t));

    // ── Pass 7: Vertex Update (slots 40-42) ──
    makeCBV(40);
    makeUAV(41, r.vertexDefault.Get(), numVerts, sizeof(Vertex));
    makeUAV(42, r.vertGradIntDefault.Get(), numVerts * 16, sizeof(int32_t));
  }

  // ── バッファ確保 ──

  static bool opt_ensureBuffers(
      OptimD3D12 &r,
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
      return opt_createBuffer(dev, sz, D3D12_HEAP_TYPE_UPLOAD,
                              D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    };
    const auto mkDefault = [&](UINT64 sz)
    {
      return opt_createBuffer(dev, sz, D3D12_HEAP_TYPE_DEFAULT,
                              D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    };
    const auto mkDefaultNoUav = [&](UINT64 sz)
    {
      return opt_createBuffer(dev, sz, D3D12_HEAP_TYPE_DEFAULT);
    };
    const auto mkReadback = [&](UINT64 sz)
    {
      return opt_createBuffer(dev, sz, D3D12_HEAP_TYPE_READBACK,
                              D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    };

    const UINT64 vertBytes = static_cast<UINT64>(numVerts) * sizeof(Vertex);
    const UINT64 idxBytes = static_cast<UINT64>(numIndices) * sizeof(uint32_t);
    const UINT64 geomBytes = static_cast<UINT64>(numPixels) * sizeof(GeometryPixel);
    const UINT64 frameBytes = static_cast<UINT64>(numPixels) * sizeof(FramePixel);
    const UINT64 depthBytes = static_cast<UINT64>(numPixels) * sizeof(uint32_t);
    const UINT64 adjIntBytes = static_cast<UINT64>(numPixels) * 4 * sizeof(int32_t);
    const UINT64 gradIntBytes = static_cast<UINT64>(numVerts) * 16 * sizeof(int32_t);
    const UINT64 frameFloatBytes = static_cast<UINT64>(numPixels) * 4 * sizeof(float);
    const uint32_t numWg = (numPixels + 255) / 256;
    const UINT64 partialLossBytes = static_cast<UINT64>(numWg) * sizeof(float);

    // Upload buffers
    r.vertexUpload = mkUpload(vertBytes);
    r.indexUpload = mkUpload(idxBytes);
    r.constantUpload = mkUpload(256);
    r.targetUpload = mkUpload(frameBytes);

    // Default (GPU-resident) work buffers
    r.vertexDefault = mkDefault(vertBytes);
    r.geomDefault = mkDefault(geomBytes);
    r.frameDefault = mkDefault(frameBytes);
    r.depthDefault = mkDefault(depthBytes);
    r.aaAdjIntDefault = mkDefault(adjIntBytes);
    r.aaFrameDefault = mkDefault(frameBytes);
    r.targetDefault = mkDefaultNoUav(frameBytes);
    r.dLdAaFrameDefault = mkDefault(frameBytes);
    r.dLdFrameAdjIntDefault = mkDefault(adjIntBytes);
    r.dLdFrameDefault = mkDefault(frameFloatBytes);
    r.vertGradIntDefault = mkDefault(gradIntBytes);
    r.partialLossDefault = mkDefault(partialLossBytes);

    // Default clear sources (GPU-to-GPU copy, no PCIe per iteration)
    r.geomClearDefault = mkDefaultNoUav(geomBytes);
    r.frameClearDefault = mkDefaultNoUav(frameBytes);
    r.depthClearDefault = mkDefaultNoUav(depthBytes);
    r.aaAdjIntClearDefault = mkDefaultNoUav(adjIntBytes);
    r.dLdFrameAdjIntClearDefault = mkDefaultNoUav(adjIntBytes);

    // Readback
    r.partialLossReadback = mkReadback(partialLossBytes);
    r.vertexReadback = mkReadback(vertBytes);

    // ステートリセット
    r.vertexState = D3D12_RESOURCE_STATE_COMMON;
    r.geomState = D3D12_RESOURCE_STATE_COMMON;
    r.frameState = D3D12_RESOURCE_STATE_COMMON;
    r.depthState = D3D12_RESOURCE_STATE_COMMON;
    r.aaAdjIntState = D3D12_RESOURCE_STATE_COMMON;
    r.aaFrameState = D3D12_RESOURCE_STATE_COMMON;
    r.targetState = D3D12_RESOURCE_STATE_COMMON;
    r.dLdAaFrameState = D3D12_RESOURCE_STATE_COMMON;
    r.dLdFrameAdjIntState = D3D12_RESOURCE_STATE_COMMON;
    r.dLdFrameState = D3D12_RESOURCE_STATE_COMMON;
    r.vertGradIntState = D3D12_RESOURCE_STATE_COMMON;
    r.partialLossState = D3D12_RESOURCE_STATE_COMMON;
    r.geomClearState = D3D12_RESOURCE_STATE_COMMON;
    r.frameClearState = D3D12_RESOURCE_STATE_COMMON;
    r.depthClearState = D3D12_RESOURCE_STATE_COMMON;
    r.aaAdjIntClearState = D3D12_RESOURCE_STATE_COMMON;
    r.dLdFrameAdjIntClearState = D3D12_RESOURCE_STATE_COMMON;

    r.allocVerts = numVerts;
    r.allocIndices = numIndices;
    r.allocPixels = numPixels;
    r.buffersAllocated = true;

    return true;
  }

  // ── クリアソース初期化 (UPLOAD → DEFAULT 一括コピー) ──

  static bool opt_initClearSources(OptimD3D12 &r)
  {
    ID3D12Device *dev = r.device.Get();
    const uint32_t numPixels = r.allocPixels;
    const uint32_t numVerts = r.allocVerts;

    const UINT64 geomBytes = static_cast<UINT64>(numPixels) * sizeof(GeometryPixel);
    const UINT64 frameBytes = static_cast<UINT64>(numPixels) * sizeof(FramePixel);
    const UINT64 depthBytes = static_cast<UINT64>(numPixels) * sizeof(uint32_t);
    const UINT64 adjIntBytes = static_cast<UINT64>(numPixels) * 4 * sizeof(int32_t);
    const UINT64 gradIntBytes = static_cast<UINT64>(numVerts) * 16 * sizeof(int32_t);

    // 一時 UPLOAD バッファ作成 + データ充填
    auto mkUpload = [&](UINT64 sz)
    {
      return opt_createBuffer(dev, sz, D3D12_HEAP_TYPE_UPLOAD,
                              D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    };

    // depth → asuint(1.0f)
    auto depthClearUpload = mkUpload(depthBytes);
    {
      void *p = nullptr;
      depthClearUpload->Map(0, nullptr, &p);
      auto *u = static_cast<uint32_t *>(p);
      const uint32_t kDepthOne = 0x3F800000u;
      for (uint32_t i = 0; i < numPixels; ++i)
        u[i] = kDepthOne;
      depthClearUpload->Unmap(0, nullptr);
    }

    // geometry → {0, 0, 1.0f, 0}
    auto geomClearUpload = mkUpload(geomBytes);
    {
      void *p = nullptr;
      geomClearUpload->Map(0, nullptr, &p);
      auto *gp = static_cast<GeometryPixel *>(p);
      for (uint32_t i = 0; i < numPixels; ++i)
        gp[i] = {0.f, 0.f, 1.f, 0};
      geomClearUpload->Unmap(0, nullptr);
    }

    // frame → all zero
    auto frameClearUpload = mkUpload(frameBytes);
    {
      void *p = nullptr;
      frameClearUpload->Map(0, nullptr, &p);
      std::memset(p, 0, static_cast<size_t>(frameBytes));
      frameClearUpload->Unmap(0, nullptr);
    }

    // aaAdjInt → all zero
    auto aaAdjIntClearUpload = mkUpload(adjIntBytes);
    {
      void *p = nullptr;
      aaAdjIntClearUpload->Map(0, nullptr, &p);
      std::memset(p, 0, static_cast<size_t>(adjIntBytes));
      aaAdjIntClearUpload->Unmap(0, nullptr);
    }

    // dLdFrameAdjInt → all zero
    auto dLdFrameAdjIntClearUpload = mkUpload(adjIntBytes);
    {
      void *p = nullptr;
      dLdFrameAdjIntClearUpload->Map(0, nullptr, &p);
      std::memset(p, 0, static_cast<size_t>(adjIntBytes));
      dLdFrameAdjIntClearUpload->Unmap(0, nullptr);
    }

    // vertGradInt → all zero (for initial iteration)
    auto vertGradIntClearUpload = mkUpload(gradIntBytes);
    {
      void *p = nullptr;
      vertGradIntClearUpload->Map(0, nullptr, &p);
      std::memset(p, 0, static_cast<size_t>(gradIntBytes));
      vertGradIntClearUpload->Unmap(0, nullptr);
    }

    // コマンドリスト記録: UPLOAD → DEFAULT コピー
    r.cmdAlloc->Reset();
    r.cmdList->Reset(r.cmdAlloc.Get(), nullptr);
    auto *cmd = r.cmdList.Get();

    // クリアソース DEFAULT → COPY_DEST
    opt_transition(cmd, r.geomClearDefault.Get(), r.geomClearState, D3D12_RESOURCE_STATE_COPY_DEST);
    opt_transition(cmd, r.frameClearDefault.Get(), r.frameClearState, D3D12_RESOURCE_STATE_COPY_DEST);
    opt_transition(cmd, r.depthClearDefault.Get(), r.depthClearState, D3D12_RESOURCE_STATE_COPY_DEST);
    opt_transition(cmd, r.aaAdjIntClearDefault.Get(), r.aaAdjIntClearState, D3D12_RESOURCE_STATE_COPY_DEST);
    opt_transition(cmd, r.dLdFrameAdjIntClearDefault.Get(), r.dLdFrameAdjIntClearState, D3D12_RESOURCE_STATE_COPY_DEST);

    // vertGradInt → COPY_DEST (初期ゼロクリア)
    opt_transition(cmd, r.vertGradIntDefault.Get(), r.vertGradIntState, D3D12_RESOURCE_STATE_COPY_DEST);

    // コピー
    cmd->CopyResource(r.geomClearDefault.Get(), geomClearUpload.Get());
    cmd->CopyResource(r.frameClearDefault.Get(), frameClearUpload.Get());
    cmd->CopyResource(r.depthClearDefault.Get(), depthClearUpload.Get());
    cmd->CopyResource(r.aaAdjIntClearDefault.Get(), aaAdjIntClearUpload.Get());
    cmd->CopyResource(r.dLdFrameAdjIntClearDefault.Get(), dLdFrameAdjIntClearUpload.Get());
    cmd->CopyResource(r.vertGradIntDefault.Get(), vertGradIntClearUpload.Get());

    // クリアソース → COPY_SOURCE (以降固定)
    opt_transition(cmd, r.geomClearDefault.Get(), r.geomClearState, D3D12_RESOURCE_STATE_COPY_SOURCE);
    opt_transition(cmd, r.frameClearDefault.Get(), r.frameClearState, D3D12_RESOURCE_STATE_COPY_SOURCE);
    opt_transition(cmd, r.depthClearDefault.Get(), r.depthClearState, D3D12_RESOURCE_STATE_COPY_SOURCE);
    opt_transition(cmd, r.aaAdjIntClearDefault.Get(), r.aaAdjIntClearState, D3D12_RESOURCE_STATE_COPY_SOURCE);
    opt_transition(cmd, r.dLdFrameAdjIntClearDefault.Get(), r.dLdFrameAdjIntClearState, D3D12_RESOURCE_STATE_COPY_SOURCE);

    // vertGradInt → UAV (run() で使う初期状態)
    opt_transition(cmd, r.vertGradIntDefault.Get(), r.vertGradIntState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    cmd->Close();
    ID3D12CommandList *lists[] = {cmd};
    r.cmdQueue->ExecuteCommandLists(1, lists);
    opt_waitForGpu(r);

    return true;
  }

  // ── 作成 ──

  OptimD3D12UniquePtr optim_d3d12_create(int width, int height)
  {
    auto r = OptimD3D12UniquePtr(new OptimD3D12());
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

    // 5. CSO 読み込み（8 シェーダー）
    auto rasterizeCSO = opt_loadCSO("rasterize.cso");
    auto gradientCSO = opt_loadCSO("gradient.cso");
    auto aaFwdCSO = opt_loadCSO("antialias_fwd.cso");
    auto aaBwdCSO = opt_loadCSO("antialias_bwd.cso");
    auto mergeFwdCSO = opt_loadCSO("aa_merge_fwd.cso");
    auto mergeBwdCSO = opt_loadCSO("aa_merge_bwd.cso");
    auto lossMseCSO = opt_loadCSO("loss_mse.cso");
    auto vertUpdateCSO = opt_loadCSO("vertex_update.cso");

    if (rasterizeCSO.empty() || gradientCSO.empty() ||
        aaFwdCSO.empty() || aaBwdCSO.empty() ||
        mergeFwdCSO.empty() || mergeBwdCSO.empty() ||
        lossMseCSO.empty() || vertUpdateCSO.empty())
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
      r->rasterizeRS = opt_createRootSig(r->device.Get(), ranges, 3);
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
      r->aaFwdRS = opt_createRootSig(r->device.Get(), ranges, 3);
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
      r->mergeRS = opt_createRootSig(r->device.Get(), ranges, 3);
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
      r->aaBwdRS = opt_createRootSig(r->device.Get(), ranges, 3);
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
      r->rastBwdRS = opt_createRootSig(r->device.Get(), ranges, 3);
      if (!r->rastBwdRS)
        return r;
    }

    // Loss MSE: CBV1 SRV2 UAV2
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
      ranges[2].NumDescriptors = 2;
      ranges[2].BaseShaderRegister = 0;
      ranges[2].OffsetInDescriptorsFromTableStart = 3;
      r->lossMseRS = opt_createRootSig(r->device.Get(), ranges, 3);
      if (!r->lossMseRS)
        return r;
    }

    // Vertex Update: CBV1 UAV2
    {
      D3D12_DESCRIPTOR_RANGE ranges[2] = {};
      ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_CBV;
      ranges[0].NumDescriptors = 1;
      ranges[0].BaseShaderRegister = 0;
      ranges[0].OffsetInDescriptorsFromTableStart = 0;
      ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
      ranges[1].NumDescriptors = 2;
      ranges[1].BaseShaderRegister = 0;
      ranges[1].OffsetInDescriptorsFromTableStart = 1;
      r->vertUpdateRS = opt_createRootSig(r->device.Get(), ranges, 2);
      if (!r->vertUpdateRS)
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
    r->lossMsePSO = makePSO(r->lossMseRS.Get(), lossMseCSO);
    r->vertUpdatePSO = makePSO(r->vertUpdateRS.Get(), vertUpdateCSO);

    if (!r->rasterizePSO || !r->aaFwdPSO || !r->mergeFwdPSO ||
        !r->aaBwdPSO || !r->mergeBwdPSO || !r->rastBwdPSO ||
        !r->lossMsePSO || !r->vertUpdatePSO)
      return r;

    // 8. デスクリプタヒープ
    {
      D3D12_DESCRIPTOR_HEAP_DESC hd = {};
      hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
      hd.NumDescriptors = kOptDescTotal;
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

  // ── set_scene ──

  void optim_d3d12_set_scene(
      OptimD3D12 &r,
      std::span<const Vertex> vertices,
      std::span<const uint32_t> indices,
      std::span<const float, 16> model_view_proj_4x4)
  {
    if (!r.gpuReady)
      return;

    const auto nv = static_cast<uint32_t>(vertices.size());
    const auto ni = static_cast<uint32_t>(indices.size());
    const auto np = static_cast<uint32_t>(r.width) * static_cast<uint32_t>(r.height);
    if (nv == 0 || ni < 3)
      return;

    if (!opt_ensureBuffers(r, nv, ni, np))
      return;

    r.numVerts = nv;
    r.numTris = ni / 3;

    // Upload vertices, indices
    opt_uploadBuffer(r.vertexUpload.Get(), vertices.data(),
                     static_cast<size_t>(nv) * sizeof(Vertex));
    opt_uploadBuffer(r.indexUpload.Get(), indices.data(),
                     static_cast<size_t>(ni) * sizeof(uint32_t));

    // Upload constants (MVP, resolution, numVerts, numTris — learning_rate は run() で更新)
    {
      void *p = nullptr;
      r.constantUpload->Map(0, nullptr, &p);
      auto *c = static_cast<OptGpuConstants *>(p);
      std::memset(c, 0, sizeof(OptGpuConstants));
      std::memcpy(c->mvp, model_view_proj_4x4.data(), 16 * sizeof(float));
      c->res_x = static_cast<uint32_t>(r.width);
      c->res_y = static_cast<uint32_t>(r.height);
      c->num_verts = nv;
      c->num_tris = r.numTris;
      c->learning_rate = 0.0f;
      r.constantUpload->Unmap(0, nullptr);
    }

    // クリアソース初期化 + vertGradInt ゼロ初期化
    opt_initClearSources(r);

    // Vertex UPLOAD → DEFAULT コピー
    r.cmdAlloc->Reset();
    r.cmdList->Reset(r.cmdAlloc.Get(), nullptr);
    auto *cmd = r.cmdList.Get();

    opt_transition(cmd, r.vertexDefault.Get(), r.vertexState, D3D12_RESOURCE_STATE_COPY_DEST);
    cmd->CopyResource(r.vertexDefault.Get(), r.vertexUpload.Get());
    opt_transition(cmd, r.vertexDefault.Get(), r.vertexState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    cmd->Close();
    ID3D12CommandList *lists[] = {cmd};
    r.cmdQueue->ExecuteCommandLists(1, lists);
    opt_waitForGpu(r);

    // デスクリプタ設定
    opt_setupDescriptors(r, nv, ni, np);

    r.sceneReady = true;
  }

  // ── set_target ──

  void optim_d3d12_set_target(
      OptimD3D12 &r,
      std::span<const float> target_rgba)
  {
    if (!r.gpuReady || !r.sceneReady)
      return;

    const auto np = r.allocPixels;
    if (target_rgba.size() < static_cast<size_t>(np) * 4)
      return;

    opt_uploadBuffer(r.targetUpload.Get(), target_rgba.data(),
                     static_cast<size_t>(np) * 4 * sizeof(float));

    r.cmdAlloc->Reset();
    r.cmdList->Reset(r.cmdAlloc.Get(), nullptr);
    auto *cmd = r.cmdList.Get();

    opt_transition(cmd, r.targetDefault.Get(), r.targetState, D3D12_RESOURCE_STATE_COPY_DEST);
    cmd->CopyResource(r.targetDefault.Get(), r.targetUpload.Get());
    opt_transition(cmd, r.targetDefault.Get(), r.targetState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    cmd->Close();
    ID3D12CommandList *lists[] = {cmd};
    r.cmdQueue->ExecuteCommandLists(1, lists);
    opt_waitForGpu(r);

    r.targetReady = true;
  }

  // ── run ──

  float optim_d3d12_run(
      OptimD3D12 &r,
      int num_iterations,
      float learning_rate)
  {
    if (!r.gpuReady || !r.sceneReady || !r.targetReady)
      return -1.0f;
    if (num_iterations <= 0)
      return -1.0f;

    const uint32_t nv = r.numVerts;
    const uint32_t nt = r.numTris;
    const uint32_t np = r.allocPixels;
    const uint32_t W = static_cast<uint32_t>(r.width);
    const uint32_t H = static_cast<uint32_t>(r.height);
    const uint32_t numWg = (np + 255) / 256;

    // 定数更新 (learning_rate)
    {
      void *p = nullptr;
      r.constantUpload->Map(0, nullptr, &p);
      auto *c = static_cast<OptGpuConstants *>(p);
      c->learning_rate = learning_rate;
      r.constantUpload->Unmap(0, nullptr);
    }

    // ── コマンドリスト記録開始 ──
    r.cmdAlloc->Reset();
    r.cmdList->Reset(r.cmdAlloc.Get(), nullptr);
    auto *cmd = r.cmdList.Get();

    ID3D12DescriptorHeap *heaps[] = {r.srvUavHeap.Get()};
    cmd->SetDescriptorHeaps(1, heaps);
    auto gpuBase = r.srvUavHeap->GetGPUDescriptorHandleForHeapStart();

    auto tableAt = [&](UINT slot) -> D3D12_GPU_DESCRIPTOR_HANDLE
    {
      return {gpuBase.ptr + static_cast<UINT64>(slot) * r.descSize};
    };

    // ── N 反復ループ ──
    for (int iter = 0; iter < num_iterations; ++iter)
    {
      // ═══════════════════════════════════════════
      // バッファクリア (DEFAULT→DEFAULT CopyResource)
      // ═══════════════════════════════════════════

      // geom, frame, depth → COPY_DEST
      opt_transition(cmd, r.geomDefault.Get(), r.geomState, D3D12_RESOURCE_STATE_COPY_DEST);
      opt_transition(cmd, r.frameDefault.Get(), r.frameState, D3D12_RESOURCE_STATE_COPY_DEST);
      opt_transition(cmd, r.depthDefault.Get(), r.depthState, D3D12_RESOURCE_STATE_COPY_DEST);
      cmd->CopyResource(r.geomDefault.Get(), r.geomClearDefault.Get());
      cmd->CopyResource(r.frameDefault.Get(), r.frameClearDefault.Get());
      cmd->CopyResource(r.depthDefault.Get(), r.depthClearDefault.Get());

      // aaAdjInt → COPY_DEST
      opt_transition(cmd, r.aaAdjIntDefault.Get(), r.aaAdjIntState, D3D12_RESOURCE_STATE_COPY_DEST);
      cmd->CopyResource(r.aaAdjIntDefault.Get(), r.aaAdjIntClearDefault.Get());

      // dLdFrameAdjInt → COPY_DEST
      opt_transition(cmd, r.dLdFrameAdjIntDefault.Get(), r.dLdFrameAdjIntState, D3D12_RESOURCE_STATE_COPY_DEST);
      cmd->CopyResource(r.dLdFrameAdjIntDefault.Get(), r.dLdFrameAdjIntClearDefault.Get());

      // → UAV
      opt_transition(cmd, r.geomDefault.Get(), r.geomState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      opt_transition(cmd, r.frameDefault.Get(), r.frameState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      opt_transition(cmd, r.depthDefault.Get(), r.depthState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      opt_transition(cmd, r.aaAdjIntDefault.Get(), r.aaAdjIntState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      opt_transition(cmd, r.dLdFrameAdjIntDefault.Get(), r.dLdFrameAdjIntState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

      // ═══════════════════════════════════════════
      // Pass 0: Rasterize Forward
      // ═══════════════════════════════════════════
      opt_transition(cmd, r.vertexDefault.Get(), r.vertexState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      cmd->SetComputeRootSignature(r.rasterizeRS.Get());
      cmd->SetPipelineState(r.rasterizePSO.Get());
      cmd->SetComputeRootDescriptorTable(0, tableAt(0));
      cmd->Dispatch((nt + 63) / 64, 1, 1);

      // geom/frame → SRV
      opt_uavBarrier(cmd, r.geomDefault.Get());
      opt_uavBarrier(cmd, r.frameDefault.Get());
      opt_transition(cmd, r.geomDefault.Get(), r.geomState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      opt_transition(cmd, r.frameDefault.Get(), r.frameState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

      // ═══════════════════════════════════════════
      // Pass 1: AA Forward
      // ═══════════════════════════════════════════
      cmd->SetComputeRootSignature(r.aaFwdRS.Get());
      cmd->SetPipelineState(r.aaFwdPSO.Get());
      cmd->SetComputeRootDescriptorTable(0, tableAt(6));
      cmd->Dispatch((W + 7) / 8, (H + 7) / 8, 1);

      // ═══════════════════════════════════════════
      // Pass 2: AA Merge Forward
      // ═══════════════════════════════════════════
      opt_uavBarrier(cmd, r.aaAdjIntDefault.Get());
      opt_transition(cmd, r.aaAdjIntDefault.Get(), r.aaAdjIntState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      opt_transition(cmd, r.aaFrameDefault.Get(), r.aaFrameState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

      cmd->SetComputeRootSignature(r.mergeRS.Get());
      cmd->SetPipelineState(r.mergeFwdPSO.Get());
      cmd->SetComputeRootDescriptorTable(0, tableAt(12));
      cmd->Dispatch((np + 255) / 256, 1, 1);

      // ═══════════════════════════════════════════
      // Pass 3: Loss MSE
      // ═══════════════════════════════════════════
      opt_uavBarrier(cmd, r.aaFrameDefault.Get());
      opt_transition(cmd, r.aaFrameDefault.Get(), r.aaFrameState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      opt_transition(cmd, r.dLdAaFrameDefault.Get(), r.dLdAaFrameState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
      opt_transition(cmd, r.partialLossDefault.Get(), r.partialLossState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

      cmd->SetComputeRootSignature(r.lossMseRS.Get());
      cmd->SetPipelineState(r.lossMsePSO.Get());
      cmd->SetComputeRootDescriptorTable(0, tableAt(16));
      cmd->Dispatch(numWg, 1, 1);

      // ═══════════════════════════════════════════
      // Pass 4: AA Backward
      // ═══════════════════════════════════════════
      opt_uavBarrier(cmd, r.dLdAaFrameDefault.Get());
      opt_transition(cmd, r.dLdAaFrameDefault.Get(), r.dLdAaFrameState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      // vertGradInt: UAV (cleared by vertex_update in prev iter, or by init)
      opt_uavBarrier(cmd, r.vertGradIntDefault.Get());

      cmd->SetComputeRootSignature(r.aaBwdRS.Get());
      cmd->SetPipelineState(r.aaBwdPSO.Get());
      cmd->SetComputeRootDescriptorTable(0, tableAt(21));
      cmd->Dispatch((W + 7) / 8, (H + 7) / 8, 1);

      // ═══════════════════════════════════════════
      // Pass 5: AA Merge Backward
      // ═══════════════════════════════════════════
      opt_uavBarrier(cmd, r.dLdFrameAdjIntDefault.Get());
      opt_transition(cmd, r.dLdFrameAdjIntDefault.Get(), r.dLdFrameAdjIntState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      opt_transition(cmd, r.dLdFrameDefault.Get(), r.dLdFrameState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

      cmd->SetComputeRootSignature(r.mergeRS.Get());
      cmd->SetPipelineState(r.mergeBwdPSO.Get());
      cmd->SetComputeRootDescriptorTable(0, tableAt(29));
      cmd->Dispatch((np * 4 + 255) / 256, 1, 1);

      // ═══════════════════════════════════════════
      // Pass 6: Rasterize Backward
      // ═══════════════════════════════════════════
      opt_uavBarrier(cmd, r.dLdFrameDefault.Get());
      opt_transition(cmd, r.dLdFrameDefault.Get(), r.dLdFrameState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
      opt_uavBarrier(cmd, r.vertGradIntDefault.Get());

      cmd->SetComputeRootSignature(r.rastBwdRS.Get());
      cmd->SetPipelineState(r.rastBwdPSO.Get());
      cmd->SetComputeRootDescriptorTable(0, tableAt(33));
      cmd->Dispatch((W + 7) / 8, (H + 7) / 8, 1);

      // ═══════════════════════════════════════════
      // Pass 7: Vertex Update (SGD + grad clear)
      // ═══════════════════════════════════════════
      opt_uavBarrier(cmd, r.vertGradIntDefault.Get());
      opt_transition(cmd, r.vertexDefault.Get(), r.vertexState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

      cmd->SetComputeRootSignature(r.vertUpdateRS.Get());
      cmd->SetPipelineState(r.vertUpdatePSO.Get());
      cmd->SetComputeRootDescriptorTable(0, tableAt(40));
      cmd->Dispatch((nv + 255) / 256, 1, 1);

    } // end iteration loop

    // ── 最終 readback: partialLoss ──
    opt_uavBarrier(cmd, r.partialLossDefault.Get());
    opt_transition(cmd, r.partialLossDefault.Get(), r.partialLossState, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmd->CopyResource(r.partialLossReadback.Get(), r.partialLossDefault.Get());

    cmd->Close();
    ID3D12CommandList *lists[] = {cmd};
    r.cmdQueue->ExecuteCommandLists(1, lists);
    opt_waitForGpu(r);

    // ── CPU 側で partialLoss を合計 ──
    float totalLoss = 0.0f;
    {
      void *p = nullptr;
      const SIZE_T sz = static_cast<SIZE_T>(numWg) * sizeof(float);
      D3D12_RANGE range = {0, sz};
      r.partialLossReadback->Map(0, &range, &p);
      const auto *sums = static_cast<const float *>(p);
      for (uint32_t i = 0; i < numWg; ++i)
        totalLoss += sums[i];
      D3D12_RANGE empty = {0, 0};
      r.partialLossReadback->Unmap(0, &empty);
    }

    return totalLoss;
  }

  // ── read_vertices ──

  void optim_d3d12_read_vertices(
      OptimD3D12 &r,
      std::span<Vertex> out_vertices)
  {
    if (!r.gpuReady || !r.sceneReady || out_vertices.empty())
      return;

    const uint32_t nv = r.numVerts;
    const auto n = (std::min)(nv, static_cast<uint32_t>(out_vertices.size()));
    const UINT64 bytes = static_cast<UINT64>(nv) * sizeof(Vertex);

    r.cmdAlloc->Reset();
    r.cmdList->Reset(r.cmdAlloc.Get(), nullptr);
    auto *cmd = r.cmdList.Get();

    opt_transition(cmd, r.vertexDefault.Get(), r.vertexState, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmd->CopyResource(r.vertexReadback.Get(), r.vertexDefault.Get());

    cmd->Close();
    ID3D12CommandList *lists[] = {cmd};
    r.cmdQueue->ExecuteCommandLists(1, lists);
    opt_waitForGpu(r);

    void *p = nullptr;
    D3D12_RANGE range = {0, static_cast<SIZE_T>(bytes)};
    r.vertexReadback->Map(0, &range, &p);
    std::memcpy(out_vertices.data(), p, static_cast<size_t>(n) * sizeof(Vertex));
    D3D12_RANGE empty = {0, 0};
    r.vertexReadback->Unmap(0, &empty);
  }

} // namespace diffrast

#else // !Windows

namespace diffrast
{
  void OptimD3D12Deleter::operator()(OptimD3D12 *p) const { delete p; }
  OptimD3D12UniquePtr optim_d3d12_create(int, int) { return nullptr; }
  void optim_d3d12_set_scene(OptimD3D12 &, std::span<const Vertex>,
                             std::span<const uint32_t>, std::span<const float, 16>) {}
  void optim_d3d12_set_target(OptimD3D12 &, std::span<const float>) {}
  float optim_d3d12_run(OptimD3D12 &, int, float) { return -1.0f; }
  void optim_d3d12_read_vertices(OptimD3D12 &, std::span<Vertex>) {}
} // namespace diffrast

#endif
