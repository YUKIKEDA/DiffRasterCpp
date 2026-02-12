/**
 * @file antialias_d3d12.cpp
 * @brief D3D12 シルエットアンチエイリアシングの実装（作成・フォワード・バックワード）
 *
 * DirectX 12 コンピュートシェーダーによる GPU アンチエイリアシング。
 * フォワードでは antialias_fwd.hlsl、バックワードでは antialias_bwd.hlsl を
 * ディスパッチし、整数エンコード（InterlockedAdd）で補正値を蓄積する。
 * CPU 側でデコードして最終的な出力バッファに書き込む。
 */
#include "antialias_d3d12.h"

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

  // ── ヘルパ関数（rasterizer_d3d12.cpp と共通パターン） ──

  static ComPtr<ID3D12Resource> aa_createBuffer(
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

  static void aa_transition(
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

  static void aa_uavBarrier(ID3D12GraphicsCommandList *cmd, ID3D12Resource *res)
  {
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = res;
    cmd->ResourceBarrier(1, &b);
  }

  static std::vector<uint8_t> aa_readBinaryFile(const std::string &path)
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

  static std::vector<uint8_t> aa_loadCSO(const char *name)
  {
    const std::string paths[] = {
        std::string("shaders/") + name,
        std::string("../shaders/") + name,
        std::string("../../shaders/") + name,
    };
    for (auto &p : paths)
    {
      auto data = aa_readBinaryFile(p);
      if (!data.empty())
        return data;
    }
    return {};
  }

  static ComPtr<ID3D12RootSignature> aa_createRootSig(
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

  // ── GPU 定数バッファ（HLSL cbuffer Constants と一致） ──

  struct alignas(256) AaGpuConstants
  {
    float mvp[16];
    uint32_t res_x;
    uint32_t res_y;
    uint32_t num_verts;
    uint32_t num_tris;
    uint8_t _pad[176];
  };
  static_assert(sizeof(AaGpuConstants) == 256);

  // ── デスクリプタヒープのスロット定義 ──
  // フォワードパス: スロット 0–5
  //   0: CBV b0  (constants)
  //   1: SRV t0  (vertices)
  //   2: SRV t1  (indices)
  //   3: SRV t2  (geometry)
  //   4: SRV t3  (frame)
  //   5: UAV u0  (aa_adj_int)
  // バックワードパス: スロット 6–13
  //   6:  CBV b0  (constants)
  //   7:  SRV t0  (vertices)
  //   8:  SRV t1  (indices)
  //   9:  SRV t2  (geometry)
  //   10: SRV t3  (frame)
  //   11: SRV t4  (dL_d_aa_frame)
  //   12: UAV u0  (dL_d_frame_adj_int)
  //   13: UAV u1  (vertex_grad_int)

  static constexpr UINT kAaDescTotal = 14;

  // ── AntialiasD3D12 構造体 ──

  struct AntialiasD3D12
  {
    int width = 0;
    int height = 0;
    bool gpuReady = false;
    bool buffersAllocated = false;

    // D3D12 基盤
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> cmdQueue;
    ComPtr<ID3D12CommandAllocator> cmdAlloc;
    ComPtr<ID3D12GraphicsCommandList> cmdList;
    ComPtr<ID3D12Fence> fence;
    HANDLE fenceEvent = nullptr;
    uint64_t fenceValue = 0;

    // パイプライン
    ComPtr<ID3D12RootSignature> fwdRS;
    ComPtr<ID3D12RootSignature> bwdRS;
    ComPtr<ID3D12PipelineState> fwdPSO;
    ComPtr<ID3D12PipelineState> bwdPSO;

    // デスクリプタヒープ
    ComPtr<ID3D12DescriptorHeap> srvUavHeap;
    UINT descSize = 0;

    // 確保済みサイズ
    uint32_t allocVerts = 0;
    uint32_t allocIndices = 0;
    uint32_t allocPixels = 0;

    // Upload バッファ
    ComPtr<ID3D12Resource> vertexUpload;
    ComPtr<ID3D12Resource> indexUpload;
    ComPtr<ID3D12Resource> constantUpload;
    ComPtr<ID3D12Resource> geomUpload;
    ComPtr<ID3D12Resource> frameUpload;
    ComPtr<ID3D12Resource> dLdAaFrameUpload;

    // Default バッファ（UAV）
    ComPtr<ID3D12Resource> aaAdjIntDefault;
    ComPtr<ID3D12Resource> dLdFrameAdjIntDefault;
    ComPtr<ID3D12Resource> vertGradIntDefault;

    // クリア用 Upload
    ComPtr<ID3D12Resource> aaAdjIntClear;
    ComPtr<ID3D12Resource> dLdFrameAdjIntClear;
    ComPtr<ID3D12Resource> vertGradIntClear;

    // Readback バッファ
    ComPtr<ID3D12Resource> aaAdjIntReadback;
    ComPtr<ID3D12Resource> dLdFrameAdjIntReadback;
    ComPtr<ID3D12Resource> vertGradIntReadback;

    // リソースステート
    D3D12_RESOURCE_STATES aaAdjIntState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES dLdFrameAdjIntState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES vertGradIntState = D3D12_RESOURCE_STATE_COMMON;

    ~AntialiasD3D12();
  };

  AntialiasD3D12::~AntialiasD3D12()
  {
    if (fenceEvent)
      CloseHandle(fenceEvent);
  }

  void AntialiasD3D12Deleter::operator()(AntialiasD3D12 *p) const { delete p; }

  static void aa_waitForGpu(AntialiasD3D12 &r)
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

  static void aa_setupDescriptors(
      AntialiasD3D12 &r,
      uint32_t numVerts, uint32_t numIndices, uint32_t numPixels)
  {
    auto cpuBase = r.srvUavHeap->GetCPUDescriptorHandleForHeapStart();
    auto handle = [&](UINT idx) -> D3D12_CPU_DESCRIPTOR_HANDLE
    {
      return {cpuBase.ptr + static_cast<SIZE_T>(idx) * r.descSize};
    };
    ID3D12Device *dev = r.device.Get();

    // ── フォワードパス (スロット 0–5) ──

    // 0: CBV b0
    {
      D3D12_CONSTANT_BUFFER_VIEW_DESC d = {};
      d.BufferLocation = r.constantUpload->GetGPUVirtualAddress();
      d.SizeInBytes = 256;
      dev->CreateConstantBufferView(&d, handle(0));
    }
    // 1: SRV t0 (vertices)
    {
      D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
      d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
      d.Format = DXGI_FORMAT_UNKNOWN;
      d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
      d.Buffer.NumElements = numVerts;
      d.Buffer.StructureByteStride = sizeof(Vertex);
      dev->CreateShaderResourceView(r.vertexUpload.Get(), &d, handle(1));
    }
    // 2: SRV t1 (indices)
    {
      D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
      d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
      d.Format = DXGI_FORMAT_UNKNOWN;
      d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
      d.Buffer.NumElements = numIndices;
      d.Buffer.StructureByteStride = sizeof(uint32_t);
      dev->CreateShaderResourceView(r.indexUpload.Get(), &d, handle(2));
    }
    // 3: SRV t2 (geometry)
    {
      D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
      d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
      d.Format = DXGI_FORMAT_UNKNOWN;
      d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
      d.Buffer.NumElements = numPixels;
      d.Buffer.StructureByteStride = sizeof(GeometryPixel);
      dev->CreateShaderResourceView(r.geomUpload.Get(), &d, handle(3));
    }
    // 4: SRV t3 (frame)
    {
      D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
      d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
      d.Format = DXGI_FORMAT_UNKNOWN;
      d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
      d.Buffer.NumElements = numPixels;
      d.Buffer.StructureByteStride = sizeof(FramePixel);
      dev->CreateShaderResourceView(r.frameUpload.Get(), &d, handle(4));
    }
    // 5: UAV u0 (aa_adj_int: 4 int per pixel)
    {
      D3D12_UNORDERED_ACCESS_VIEW_DESC d = {};
      d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
      d.Format = DXGI_FORMAT_UNKNOWN;
      d.Buffer.NumElements = numPixels * 4;
      d.Buffer.StructureByteStride = sizeof(int32_t);
      dev->CreateUnorderedAccessView(r.aaAdjIntDefault.Get(), nullptr, &d, handle(5));
    }

    // ── バックワードパス (スロット 6–13) ──

    // 6: CBV b0
    {
      D3D12_CONSTANT_BUFFER_VIEW_DESC d = {};
      d.BufferLocation = r.constantUpload->GetGPUVirtualAddress();
      d.SizeInBytes = 256;
      dev->CreateConstantBufferView(&d, handle(6));
    }
    // 7: SRV t0 (vertices)
    {
      D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
      d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
      d.Format = DXGI_FORMAT_UNKNOWN;
      d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
      d.Buffer.NumElements = numVerts;
      d.Buffer.StructureByteStride = sizeof(Vertex);
      dev->CreateShaderResourceView(r.vertexUpload.Get(), &d, handle(7));
    }
    // 8: SRV t1 (indices)
    {
      D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
      d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
      d.Format = DXGI_FORMAT_UNKNOWN;
      d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
      d.Buffer.NumElements = numIndices;
      d.Buffer.StructureByteStride = sizeof(uint32_t);
      dev->CreateShaderResourceView(r.indexUpload.Get(), &d, handle(8));
    }
    // 9: SRV t2 (geometry)
    {
      D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
      d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
      d.Format = DXGI_FORMAT_UNKNOWN;
      d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
      d.Buffer.NumElements = numPixels;
      d.Buffer.StructureByteStride = sizeof(GeometryPixel);
      dev->CreateShaderResourceView(r.geomUpload.Get(), &d, handle(9));
    }
    // 10: SRV t3 (frame)
    {
      D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
      d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
      d.Format = DXGI_FORMAT_UNKNOWN;
      d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
      d.Buffer.NumElements = numPixels;
      d.Buffer.StructureByteStride = sizeof(FramePixel);
      dev->CreateShaderResourceView(r.frameUpload.Get(), &d, handle(10));
    }
    // 11: SRV t4 (dL_d_aa_frame)
    {
      D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
      d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
      d.Format = DXGI_FORMAT_UNKNOWN;
      d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
      d.Buffer.NumElements = numPixels;
      d.Buffer.StructureByteStride = 16; // sizeof(float4)
      dev->CreateShaderResourceView(r.dLdAaFrameUpload.Get(), &d, handle(11));
    }
    // 12: UAV u0 (dL_d_frame_adj_int: 4 int per pixel)
    {
      D3D12_UNORDERED_ACCESS_VIEW_DESC d = {};
      d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
      d.Format = DXGI_FORMAT_UNKNOWN;
      d.Buffer.NumElements = numPixels * 4;
      d.Buffer.StructureByteStride = sizeof(int32_t);
      dev->CreateUnorderedAccessView(r.dLdFrameAdjIntDefault.Get(), nullptr, &d, handle(12));
    }
    // 13: UAV u1 (vertex_grad_int: 16 int per vertex)
    {
      D3D12_UNORDERED_ACCESS_VIEW_DESC d = {};
      d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
      d.Format = DXGI_FORMAT_UNKNOWN;
      d.Buffer.NumElements = numVerts * 16;
      d.Buffer.StructureByteStride = sizeof(int32_t);
      dev->CreateUnorderedAccessView(r.vertGradIntDefault.Get(), nullptr, &d, handle(13));
    }
  }

  // ── バッファ確保 ──

  static bool aa_ensureBuffers(
      AntialiasD3D12 &r,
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
      return aa_createBuffer(dev, sz, D3D12_HEAP_TYPE_UPLOAD,
                             D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ);
    };
    const auto mkDefault = [&](UINT64 sz)
    {
      return aa_createBuffer(dev, sz, D3D12_HEAP_TYPE_DEFAULT,
                             D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    };
    const auto mkReadback = [&](UINT64 sz)
    {
      return aa_createBuffer(dev, sz, D3D12_HEAP_TYPE_READBACK,
                             D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST);
    };

    // Upload
    r.vertexUpload = mkUpload(static_cast<UINT64>(numVerts) * sizeof(Vertex));
    r.indexUpload = mkUpload(static_cast<UINT64>(numIndices) * sizeof(uint32_t));
    r.constantUpload = mkUpload(256);
    r.geomUpload = mkUpload(static_cast<UINT64>(numPixels) * sizeof(GeometryPixel));
    r.frameUpload = mkUpload(static_cast<UINT64>(numPixels) * sizeof(FramePixel));
    r.dLdAaFrameUpload = mkUpload(static_cast<UINT64>(numPixels) * 16);

    const UINT64 adjSize = static_cast<UINT64>(numPixels) * 4 * sizeof(int32_t);
    const UINT64 gradSize = static_cast<UINT64>(numVerts) * 16 * sizeof(int32_t);

    // Default (UAV)
    r.aaAdjIntDefault = mkDefault(adjSize);
    r.dLdFrameAdjIntDefault = mkDefault(adjSize);
    r.vertGradIntDefault = mkDefault(gradSize);

    // Readback
    r.aaAdjIntReadback = mkReadback(adjSize);
    r.dLdFrameAdjIntReadback = mkReadback(adjSize);
    r.vertGradIntReadback = mkReadback(gradSize);

    // Clear（ゼロ初期化済み Upload）
    auto createZeroClear = [&](UINT64 sz)
    {
      auto buf = mkUpload(sz);
      void *p = nullptr;
      buf->Map(0, nullptr, &p);
      std::memset(p, 0, static_cast<size_t>(sz));
      buf->Unmap(0, nullptr);
      return buf;
    };
    r.aaAdjIntClear = createZeroClear(adjSize);
    r.dLdFrameAdjIntClear = createZeroClear(adjSize);
    r.vertGradIntClear = createZeroClear(gradSize);

    // ステートリセット
    r.aaAdjIntState = D3D12_RESOURCE_STATE_COMMON;
    r.dLdFrameAdjIntState = D3D12_RESOURCE_STATE_COMMON;
    r.vertGradIntState = D3D12_RESOURCE_STATE_COMMON;

    r.allocVerts = numVerts;
    r.allocIndices = numIndices;
    r.allocPixels = numPixels;
    r.buffersAllocated = true;

    aa_setupDescriptors(r, numVerts, numIndices, numPixels);
    return true;
  }

  // ── antialias_d3d12_create ──

  AntialiasD3D12UniquePtr antialias_d3d12_create(int width, int height)
  {
    auto r = AntialiasD3D12UniquePtr(new AntialiasD3D12());
    r->width = width;
    r->height = height;

    // 1. DXGI → Device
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

    // 3. コマンドアロケータ + リスト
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

    // 5. CSO 読み込み
    auto fwdCSO = aa_loadCSO("antialias_fwd.cso");
    auto bwdCSO = aa_loadCSO("antialias_bwd.cso");
    if (fwdCSO.empty() || bwdCSO.empty())
      return r;

    // 6. ルートシグネチャ: フォワード
    //    CBV×1 (b0), SRV×4 (t0-t3), UAV×1 (u0)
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
      r->fwdRS = aa_createRootSig(r->device.Get(), ranges, 3);
      if (!r->fwdRS)
        return r;
    }

    // 7. ルートシグネチャ: バックワード
    //    CBV×1 (b0), SRV×5 (t0-t4), UAV×2 (u0-u1)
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
      r->bwdRS = aa_createRootSig(r->device.Get(), ranges, 3);
      if (!r->bwdRS)
        return r;
    }

    // 8. PSO: フォワード
    {
      D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
      pd.pRootSignature = r->fwdRS.Get();
      pd.CS.pShaderBytecode = fwdCSO.data();
      pd.CS.BytecodeLength = fwdCSO.size();
      if (FAILED(r->device->CreateComputePipelineState(
              &pd, IID_PPV_ARGS(&r->fwdPSO))))
        return r;
    }

    // 9. PSO: バックワード
    {
      D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
      pd.pRootSignature = r->bwdRS.Get();
      pd.CS.pShaderBytecode = bwdCSO.data();
      pd.CS.BytecodeLength = bwdCSO.size();
      if (FAILED(r->device->CreateComputePipelineState(
              &pd, IID_PPV_ARGS(&r->bwdPSO))))
        return r;
    }

    // 10. デスクリプタヒープ
    {
      D3D12_DESCRIPTOR_HEAP_DESC hd = {};
      hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
      hd.NumDescriptors = kAaDescTotal;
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

  // ── Upload ヘルパ ──

  static void aa_uploadConstants(
      AntialiasD3D12 &r,
      std::span<const float, 16> mvp,
      uint32_t numVerts, uint32_t numTris)
  {
    void *p = nullptr;
    r.constantUpload->Map(0, nullptr, &p);
    auto *c = static_cast<AaGpuConstants *>(p);
    std::memset(c, 0, sizeof(AaGpuConstants));
    std::memcpy(c->mvp, mvp.data(), 16 * sizeof(float));
    c->res_x = static_cast<uint32_t>(r.width);
    c->res_y = static_cast<uint32_t>(r.height);
    c->num_verts = numVerts;
    c->num_tris = numTris;
    r.constantUpload->Unmap(0, nullptr);
  }

  static void aa_uploadBuffer(ID3D12Resource *buf, const void *src, size_t bytes)
  {
    void *p = nullptr;
    buf->Map(0, nullptr, &p);
    std::memcpy(p, src, bytes);
    buf->Unmap(0, nullptr);
  }

  // ── antialias_d3d12_forward ──

  void antialias_d3d12_forward(
      AntialiasD3D12 &r,
      std::span<const GeometryPixel> geometry,
      std::span<const FramePixel> frame,
      std::span<const Vertex> vertices,
      std::span<const uint32_t> indices,
      std::span<const float, 16> model_view_proj_4x4,
      std::span<FramePixel> out_frame)
  {
    if (!r.gpuReady || out_frame.empty())
      return;

    const auto numVerts = static_cast<uint32_t>(vertices.size());
    const auto numIndices = static_cast<uint32_t>(indices.size());
    const auto numTris = numIndices / 3;
    const auto numPixels = static_cast<uint32_t>(r.width) * static_cast<uint32_t>(r.height);

    if (numVerts == 0)
      return;

    if (!aa_ensureBuffers(r, numVerts, numIndices, numPixels))
      return;

    // Upload
    aa_uploadBuffer(r.vertexUpload.Get(), vertices.data(),
                    static_cast<size_t>(numVerts) * sizeof(Vertex));
    aa_uploadBuffer(r.indexUpload.Get(), indices.data(),
                    static_cast<size_t>(numIndices) * sizeof(uint32_t));
    aa_uploadBuffer(r.geomUpload.Get(), geometry.data(),
                    static_cast<size_t>(numPixels) * sizeof(GeometryPixel));
    aa_uploadBuffer(r.frameUpload.Get(), frame.data(),
                    static_cast<size_t>(numPixels) * sizeof(FramePixel));
    aa_uploadConstants(r, model_view_proj_4x4, numVerts, numTris);

    // コマンド記録
    r.cmdAlloc->Reset();
    r.cmdList->Reset(r.cmdAlloc.Get(), nullptr);
    auto *cmd = r.cmdList.Get();

    // aaAdjInt クリア
    aa_transition(cmd, r.aaAdjIntDefault.Get(), r.aaAdjIntState, D3D12_RESOURCE_STATE_COPY_DEST);
    cmd->CopyResource(r.aaAdjIntDefault.Get(), r.aaAdjIntClear.Get());
    aa_transition(cmd, r.aaAdjIntDefault.Get(), r.aaAdjIntState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // ディスパッチ
    ID3D12DescriptorHeap *heaps[] = {r.srvUavHeap.Get()};
    cmd->SetDescriptorHeaps(1, heaps);
    cmd->SetComputeRootSignature(r.fwdRS.Get());
    cmd->SetPipelineState(r.fwdPSO.Get());

    auto gpuBase = r.srvUavHeap->GetGPUDescriptorHandleForHeapStart();
    cmd->SetComputeRootDescriptorTable(0, gpuBase);

    cmd->Dispatch(
        (static_cast<uint32_t>(r.width) + 7) / 8,
        (static_cast<uint32_t>(r.height) + 7) / 8,
        1);

    // Readback
    aa_uavBarrier(cmd, r.aaAdjIntDefault.Get());
    aa_transition(cmd, r.aaAdjIntDefault.Get(), r.aaAdjIntState, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmd->CopyResource(r.aaAdjIntReadback.Get(), r.aaAdjIntDefault.Get());

    cmd->Close();
    ID3D12CommandList *lists[] = {cmd};
    r.cmdQueue->ExecuteCommandLists(1, lists);
    aa_waitForGpu(r);

    // デコード: out_frame = frame + adj * inv_scale
    {
      void *p = nullptr;
      const SIZE_T sz = static_cast<SIZE_T>(numPixels) * 4 * sizeof(int32_t);
      D3D12_RANGE range = {0, sz};
      r.aaAdjIntReadback->Map(0, &range, &p);
      const auto *ints = static_cast<const int32_t *>(p);

      static constexpr float kInvScale = 1.0f / 1000000.0f;
      const auto n = (std::min)(static_cast<size_t>(numPixels), out_frame.size());
      for (size_t i = 0; i < n; ++i)
      {
        for (int c = 0; c < 3; ++c)
          out_frame[i].color[c] = frame[i].color[c] +
                                  static_cast<float>(ints[i * 4 + c]) * kInvScale;
        out_frame[i].alpha = frame[i].alpha +
                             static_cast<float>(ints[i * 4 + 3]) * kInvScale;
      }

      D3D12_RANGE empty = {0, 0};
      r.aaAdjIntReadback->Unmap(0, &empty);
    }
  }

  // ── antialias_d3d12_backward ──

  void antialias_d3d12_backward(
      AntialiasD3D12 &r,
      std::span<const GeometryPixel> geometry,
      std::span<const FramePixel> frame,
      std::span<const Vertex> vertices,
      std::span<const uint32_t> indices,
      std::span<const float, 16> model_view_proj_4x4,
      std::span<const float> dL_d_aa_frame,
      std::span<float> dL_d_frame,
      std::span<VertexGrad> vertex_grad)
  {
    if (!r.gpuReady || dL_d_frame.empty())
      return;

    const auto numVerts = static_cast<uint32_t>(vertices.size());
    const auto numIndices = static_cast<uint32_t>(indices.size());
    const auto numTris = numIndices / 3;
    const auto numPixels = static_cast<uint32_t>(r.width) * static_cast<uint32_t>(r.height);

    if (numVerts == 0)
      return;

    if (!aa_ensureBuffers(r, numVerts, numIndices, numPixels))
      return;

    // Upload
    aa_uploadBuffer(r.vertexUpload.Get(), vertices.data(),
                    static_cast<size_t>(numVerts) * sizeof(Vertex));
    aa_uploadBuffer(r.indexUpload.Get(), indices.data(),
                    static_cast<size_t>(numIndices) * sizeof(uint32_t));
    aa_uploadBuffer(r.geomUpload.Get(), geometry.data(),
                    static_cast<size_t>(numPixels) * sizeof(GeometryPixel));
    aa_uploadBuffer(r.frameUpload.Get(), frame.data(),
                    static_cast<size_t>(numPixels) * sizeof(FramePixel));
    aa_uploadBuffer(r.dLdAaFrameUpload.Get(), dL_d_aa_frame.data(),
                    static_cast<size_t>(numPixels) * 4 * sizeof(float));
    aa_uploadConstants(r, model_view_proj_4x4, numVerts, numTris);

    // コマンド記録
    r.cmdAlloc->Reset();
    r.cmdList->Reset(r.cmdAlloc.Get(), nullptr);
    auto *cmd = r.cmdList.Get();

    // クリア
    aa_transition(cmd, r.dLdFrameAdjIntDefault.Get(), r.dLdFrameAdjIntState, D3D12_RESOURCE_STATE_COPY_DEST);
    aa_transition(cmd, r.vertGradIntDefault.Get(), r.vertGradIntState, D3D12_RESOURCE_STATE_COPY_DEST);
    cmd->CopyResource(r.dLdFrameAdjIntDefault.Get(), r.dLdFrameAdjIntClear.Get());
    cmd->CopyResource(r.vertGradIntDefault.Get(), r.vertGradIntClear.Get());
    aa_transition(cmd, r.dLdFrameAdjIntDefault.Get(), r.dLdFrameAdjIntState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    aa_transition(cmd, r.vertGradIntDefault.Get(), r.vertGradIntState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // ディスパッチ
    ID3D12DescriptorHeap *heaps[] = {r.srvUavHeap.Get()};
    cmd->SetDescriptorHeaps(1, heaps);
    cmd->SetComputeRootSignature(r.bwdRS.Get());
    cmd->SetPipelineState(r.bwdPSO.Get());

    auto gpuBase = r.srvUavHeap->GetGPUDescriptorHandleForHeapStart();
    D3D12_GPU_DESCRIPTOR_HANDLE bwdBase = {
        gpuBase.ptr + static_cast<UINT64>(6) * r.descSize};
    cmd->SetComputeRootDescriptorTable(0, bwdBase);

    cmd->Dispatch(
        (static_cast<uint32_t>(r.width) + 7) / 8,
        (static_cast<uint32_t>(r.height) + 7) / 8,
        1);

    // Readback
    aa_uavBarrier(cmd, r.dLdFrameAdjIntDefault.Get());
    aa_uavBarrier(cmd, r.vertGradIntDefault.Get());
    aa_transition(cmd, r.dLdFrameAdjIntDefault.Get(), r.dLdFrameAdjIntState, D3D12_RESOURCE_STATE_COPY_SOURCE);
    aa_transition(cmd, r.vertGradIntDefault.Get(), r.vertGradIntState, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmd->CopyResource(r.dLdFrameAdjIntReadback.Get(), r.dLdFrameAdjIntDefault.Get());
    cmd->CopyResource(r.vertGradIntReadback.Get(), r.vertGradIntDefault.Get());

    cmd->Close();
    ID3D12CommandList *lists[] = {cmd};
    r.cmdQueue->ExecuteCommandLists(1, lists);
    aa_waitForGpu(r);

    // デコード: dL_d_frame = dL_d_aa_frame + adj * inv_scale
    {
      void *p = nullptr;
      const SIZE_T sz = static_cast<SIZE_T>(numPixels) * 4 * sizeof(int32_t);
      D3D12_RANGE range = {0, sz};
      r.dLdFrameAdjIntReadback->Map(0, &range, &p);
      const auto *ints = static_cast<const int32_t *>(p);

      static constexpr float kInvScale = 1.0f / 1000000.0f;
      const auto n4 = (std::min)(static_cast<size_t>(numPixels) * 4, dL_d_frame.size());
      for (size_t i = 0; i < n4; ++i)
        dL_d_frame[i] = dL_d_aa_frame[i] + static_cast<float>(ints[i]) * kInvScale;

      D3D12_RANGE empty = {0, 0};
      r.dLdFrameAdjIntReadback->Unmap(0, &empty);
    }

    // デコード: vertex_grad (シルエット成分を加算)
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
          vertex_grad[v].d_position[d] += static_cast<float>(ints[v * 16 + d]) * kInvScale;
      }

      D3D12_RANGE empty = {0, 0};
      r.vertGradIntReadback->Unmap(0, &empty);
    }
  }

} // namespace diffrast

#else // !defined(_WIN32) && !defined(_WIN64)

// ── 非 Windows: スタブ実装 ──

#include <cstring>

namespace diffrast
{

  struct AntialiasD3D12
  {
    int width = 0;
    int height = 0;
    ~AntialiasD3D12() = default;
  };

  void AntialiasD3D12Deleter::operator()(AntialiasD3D12 *p) const { delete p; }

  AntialiasD3D12UniquePtr antialias_d3d12_create(int width, int height)
  {
    auto r = AntialiasD3D12UniquePtr(new AntialiasD3D12());
    r->width = width;
    r->height = height;
    return r;
  }

  void antialias_d3d12_forward(
      AntialiasD3D12 &, std::span<const GeometryPixel>, std::span<const FramePixel>,
      std::span<const Vertex>, std::span<const uint32_t>,
      std::span<const float, 16>, std::span<FramePixel>) {}

  void antialias_d3d12_backward(
      AntialiasD3D12 &, std::span<const GeometryPixel>, std::span<const FramePixel>,
      std::span<const Vertex>, std::span<const uint32_t>,
      std::span<const float, 16>, std::span<const float>,
      std::span<float>, std::span<VertexGrad>) {}

} // namespace diffrast

#endif
