/**
 * @file rasterizer_d3d12.cpp
 * @brief D3D12 微分可能ラスタライザの実装（作成・フォワード・バックワード）
 *
 * DirectX 12 コンピュートシェーダーによる GPU ラスタライザの完全実装。
 * フォワードパスでは rasterize.hlsl（三角形並列）、バックワードパスでは
 * gradient.hlsl（ピクセル並列）をディスパッチする。
 *
 * アトミック深度テスト (InterlockedMin) と整数エンコード勾配 (InterlockedAdd)
 * により CPU 版と同等の結果を得る。
 */
#include "rasterizer_d3d12.h"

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

  // ── ヘルパ関数 ──────────────────────────────────────

  /**
   * @brief コミット済みバッファリソースを作成する
   * @param dev D3D12 デバイス
   * @param size バッファサイズ（バイト）。0 の場合は 4 に切り上げ（D3D12 制約）
   * @param heap ヒープ種別（UPLOAD / DEFAULT / READBACK など）
   * @param flags リソースフラグ（デフォルト NONE、UAV 用は ALLOW_UNORDERED_ACCESS）
   * @param state 初期リソースステート
   * @return 作成されたリソース。失敗時は nullptr
   */
  static ComPtr<ID3D12Resource> createBuffer(
      ID3D12Device *dev, UINT64 size,
      D3D12_HEAP_TYPE heap,
      D3D12_RESOURCE_FLAGS flags = D3D12_RESOURCE_FLAG_NONE,
      D3D12_RESOURCE_STATES state = D3D12_RESOURCE_STATE_COMMON)
  {
    if (size == 0)
      size = 4; // D3D12 は 0 バイトバッファを許容しない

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

  /**
   * @brief リソースステート遷移バリアを発行する
   * @param cmd コマンドリスト
   * @param res 対象リソース
   * @param cur 現在のステート（呼び出し後に next で上書きされる）
   * @param next 遷移先ステート。cur と同一の場合は何もしない
   */
  static void transition(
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

  /**
   * @brief UAV バリアを発行する（同一リソースへの読み書き同期）
   * @param cmd コマンドリスト
   * @param res 対象 UAV リソース
   */
  static void uavBarrier(ID3D12GraphicsCommandList *cmd, ID3D12Resource *res)
  {
    D3D12_RESOURCE_BARRIER b = {};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_UAV;
    b.UAV.pResource = res;
    cmd->ResourceBarrier(1, &b);
  }

  /**
   * @brief バイナリファイルを先頭から末尾まで読み込む
   * @param path ファイルパス
   * @return 読み込んだバイト列。開けない場合や空ファイルは空ベクトル
   */
  static std::vector<uint8_t> readBinaryFile(const std::string &path)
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

  /**
   * @brief CSO シェーダーファイルを複数候補パスから検索して読み込む
   * @param name ファイル名（例: "rasterize.cso"）。shaders/ からの相対パスで検索
   * @return 読み込んだバイト列。見つからない場合は空ベクトル
   */
  static std::vector<uint8_t> loadCSO(const char *name)
  {
    const std::string paths[] = {
        std::string("shaders/") + name,
        std::string("../shaders/") + name,
        std::string("../../shaders/") + name,
    };
    for (auto &p : paths)
    {
      auto data = readBinaryFile(p);
      if (!data.empty())
        return data;
    }
    return {};
  }

  /**
   * @brief デスクリプタテーブル 1 つのルートシグネチャを作成する
   * @param dev D3D12 デバイス
   * @param ranges デスクリプタレンジ配列（CBV/SRV/UAV）
   * @param numRanges レンジ数
   * @return 作成されたルートシグネチャ。失敗時は nullptr
   */
  static ComPtr<ID3D12RootSignature> createRootSig(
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

  /**
   * @brief 定数バッファレイアウト（HLSL cbuffer Constants と一致）
   *
   * 256 バイトアラインで HLSL の 1 スロットに渡す。オフセットは
   * mvp 0, res_x 64, res_y 68, num_verts 72, num_tris 76。
   */
  struct alignas(256) GpuConstants
  {
    float mvp[16];      //< offset 0:  float4x4
    uint32_t res_x;     //< offset 64: resolution.x
    uint32_t res_y;     //< offset 68: resolution.y
    uint32_t num_verts; //< offset 72: num_vertices
    uint32_t num_tris;  //< offset 76: num_triangles
    uint8_t _pad[176];  //< 80 → 256 バイトにパディング
  };
  static_assert(sizeof(GpuConstants) == 256);

  // ── デスクリプタヒープのスロット定義 ──
  // ラスタライズパス: スロット 0–5
  //   0: CBV b0  (constants)
  //   1: SRV t0  (vertices)
  //   2: SRV t1  (indices)
  //   3: UAV u0  (geometry)
  //   4: UAV u1  (frame)
  //   5: UAV u2  (depth)
  // 勾配パス: スロット 6–12
  //   6:  CBV b0  (constants)
  //   7:  SRV t0  (vertices)
  //   8:  SRV t1  (indices)
  //   9:  SRV t2  (geometry, read-only)
  //   10: SRV t3  (frame, read-only)
  //   11: SRV t4  (dL_d_frame)
  //   12: UAV u0  (vertex_grad_int)

  /**
   * @brief デスクリプタヒープの総スロット数
   *
   * ラスタライズパス: 0–5 (CBV b0, SRV t0–t1, UAV u0–u2)。
   * 勾配パス: 6–12 (CBV b0, SRV t0–t4, UAV u0)。
   */
  static constexpr UINT kDescTotal = 13;

  /**
   * @brief D3D12 ラスタライザの内部状態（デバイス・キュー・PSO・バッファ群）
   *
   * 作成は rasterizer_d3d12_create、操作は forward/backward から行う。
   * 破棄は RasterizerD3D12Deleter により .cpp 内で行う。
   */
  struct RasterizerD3D12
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
    ComPtr<ID3D12RootSignature> rasterizeRS;
    ComPtr<ID3D12RootSignature> gradientRS;
    ComPtr<ID3D12PipelineState> rasterizePSO;
    ComPtr<ID3D12PipelineState> gradientPSO;

    // デスクリプタヒープ (CBV_SRV_UAV, SHADER_VISIBLE)
    ComPtr<ID3D12DescriptorHeap> srvUavHeap;
    UINT descSize = 0;

    // 確保済みサイズ記録
    uint32_t allocVerts = 0;
    uint32_t allocIndices = 0;
    uint32_t allocPixels = 0;

    // 最後の forward で使った値（backward で参照）
    uint32_t lastNumVerts = 0;
    uint32_t lastNumTris = 0;

    // Upload バッファ（CPU→GPU ステージング）
    ComPtr<ID3D12Resource> vertexUpload;
    ComPtr<ID3D12Resource> indexUpload;
    ComPtr<ID3D12Resource> constantUpload;
    ComPtr<ID3D12Resource> dLdFrameUpload;

    // クリア用 Upload バッファ（初期化時に内容を設定し再利用）
    ComPtr<ID3D12Resource> depthClearUpload;
    ComPtr<ID3D12Resource> geomClearUpload;
    ComPtr<ID3D12Resource> frameClearUpload;
    ComPtr<ID3D12Resource> gradIntClearUpload;

    // Default バッファ（GPU 上、UAV/SRV 対応）
    ComPtr<ID3D12Resource> geomDefault;
    ComPtr<ID3D12Resource> frameDefault;
    ComPtr<ID3D12Resource> depthDefault;
    ComPtr<ID3D12Resource> gradIntDefault;

    // Readback バッファ（GPU→CPU）
    ComPtr<ID3D12Resource> geomReadback;
    ComPtr<ID3D12Resource> frameReadback;
    ComPtr<ID3D12Resource> gradIntReadback;

    // リソースステート追跡
    D3D12_RESOURCE_STATES geomState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES frameState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES depthState = D3D12_RESOURCE_STATE_COMMON;
    D3D12_RESOURCE_STATES gradIntState = D3D12_RESOURCE_STATE_COMMON;

    ~RasterizerD3D12();
  };

  /**
   * @brief D3D12 リソースを解放する
   *
   * フェンスイベントハンドルを CloseHandle。ComPtr メンバは自動 Release。
   */
  RasterizerD3D12::~RasterizerD3D12()
  {
    if (fenceEvent)
      CloseHandle(fenceEvent);
  }

  /** @brief 不完全型の unique_ptr 用。実体は .cpp で delete する */
  void RasterizerD3D12Deleter::operator()(RasterizerD3D12 *p) const
  {
    delete p;
  }

  /**
   * @brief GPU の全コマンド完了を待機する
   * @param r ラスタライザ（フェンスとイベントを使用）
   */
  static void waitForGpu(RasterizerD3D12 &r)
  {
    r.fenceValue++;
    r.cmdQueue->Signal(r.fence.Get(), r.fenceValue);
    if (r.fence->GetCompletedValue() < r.fenceValue)
    {
      r.fence->SetEventOnCompletion(r.fenceValue, r.fenceEvent);
      WaitForSingleObject(r.fenceEvent, INFINITE);
    }
  }

  /**
   * @brief ラスタライズ・勾配パス用のデスクリプタをヒープに作成する
   * @param r ラスタライザ（srvUavHeap と各バッファを使用）
   * @param numVerts 頂点数（SRV/UAV の要素数に使用）
   * @param numIndices インデックス数（SRV の要素数に使用）
   * @param numPixels ピクセル数（ジオメトリ・フレーム・深度バッファの要素数）
   */
  static void setupDescriptors(
      RasterizerD3D12 &r,
      uint32_t numVerts, uint32_t numIndices, uint32_t numPixels)
  {
    auto cpuBase = r.srvUavHeap->GetCPUDescriptorHandleForHeapStart();
    auto handle = [&](UINT idx) -> D3D12_CPU_DESCRIPTOR_HANDLE
    {
      return {cpuBase.ptr + static_cast<SIZE_T>(idx) * r.descSize};
    };
    ID3D12Device *dev = r.device.Get();

    // ── ラスタライズパス (スロット 0–5) ──

    // 0: CBV b0 (constants)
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
    // 3: UAV u0 (geometry)
    {
      D3D12_UNORDERED_ACCESS_VIEW_DESC d = {};
      d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
      d.Format = DXGI_FORMAT_UNKNOWN;
      d.Buffer.NumElements = numPixels;
      d.Buffer.StructureByteStride = sizeof(GeometryPixel);
      dev->CreateUnorderedAccessView(r.geomDefault.Get(), nullptr, &d, handle(3));
    }
    // 4: UAV u1 (frame)
    {
      D3D12_UNORDERED_ACCESS_VIEW_DESC d = {};
      d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
      d.Format = DXGI_FORMAT_UNKNOWN;
      d.Buffer.NumElements = numPixels;
      d.Buffer.StructureByteStride = sizeof(FramePixel);
      dev->CreateUnorderedAccessView(r.frameDefault.Get(), nullptr, &d, handle(4));
    }
    // 5: UAV u2 (depth)
    {
      D3D12_UNORDERED_ACCESS_VIEW_DESC d = {};
      d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
      d.Format = DXGI_FORMAT_UNKNOWN;
      d.Buffer.NumElements = numPixels;
      d.Buffer.StructureByteStride = sizeof(uint32_t);
      dev->CreateUnorderedAccessView(r.depthDefault.Get(), nullptr, &d, handle(5));
    }

    // ── 勾配パス (スロット 6–12) ──

    // 6: CBV b0 (constants)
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
    // 9: SRV t2 (geometry — read-only)
    {
      D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
      d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
      d.Format = DXGI_FORMAT_UNKNOWN;
      d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
      d.Buffer.NumElements = numPixels;
      d.Buffer.StructureByteStride = sizeof(GeometryPixel);
      dev->CreateShaderResourceView(r.geomDefault.Get(), &d, handle(9));
    }
    // 10: SRV t3 (frame — read-only)
    {
      D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
      d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
      d.Format = DXGI_FORMAT_UNKNOWN;
      d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
      d.Buffer.NumElements = numPixels;
      d.Buffer.StructureByteStride = sizeof(FramePixel);
      dev->CreateShaderResourceView(r.frameDefault.Get(), &d, handle(10));
    }
    // 11: SRV t4 (dL_d_frame — float4 per pixel)
    {
      D3D12_SHADER_RESOURCE_VIEW_DESC d = {};
      d.ViewDimension = D3D12_SRV_DIMENSION_BUFFER;
      d.Format = DXGI_FORMAT_UNKNOWN;
      d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
      d.Buffer.NumElements = numPixels;
      d.Buffer.StructureByteStride = 16; // sizeof(float4)
      dev->CreateShaderResourceView(r.dLdFrameUpload.Get(), &d, handle(11));
    }
    // 12: UAV u0 (vertex_grad_int)
    {
      D3D12_UNORDERED_ACCESS_VIEW_DESC d = {};
      d.ViewDimension = D3D12_UAV_DIMENSION_BUFFER;
      d.Format = DXGI_FORMAT_UNKNOWN;
      d.Buffer.NumElements = numVerts * 16;
      d.Buffer.StructureByteStride = sizeof(int32_t);
      dev->CreateUnorderedAccessView(r.gradIntDefault.Get(), nullptr, &d, handle(12));
    }
  }

  /**
   * @brief 頂点・インデックス・ピクセル数に応じて GPU バッファを確保する
   *
   * 既に同じサイズで確保済みの場合は何もしない。変更時は Upload/Default/Readback
   * およびクリア用バッファを再作成し、setupDescriptors を呼ぶ。
   *
   * @param r ラスタライザ
   * @param numVerts 頂点数
   * @param numIndices インデックス数
   * @param numPixels ピクセル数（width×height）
   * @return 成功時 true。デバイスエラー時 false
   */
  static bool ensureBuffers(
      RasterizerD3D12 &r,
      uint32_t numVerts, uint32_t numIndices, uint32_t numPixels)
  {
    bool changed = (!r.buffersAllocated ||
                    numVerts != r.allocVerts ||
                    numIndices != r.allocIndices ||
                    numPixels != r.allocPixels);
    if (!changed)
      return true;

    ID3D12Device *dev = r.device.Get();

    // Upload バッファ
    r.vertexUpload = createBuffer(
        dev, static_cast<UINT64>(numVerts) * sizeof(Vertex),
        D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_GENERIC_READ);
    r.indexUpload = createBuffer(
        dev, static_cast<UINT64>(numIndices) * sizeof(uint32_t),
        D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_GENERIC_READ);
    r.constantUpload = createBuffer(
        dev, 256,
        D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_GENERIC_READ);
    r.dLdFrameUpload = createBuffer(
        dev, static_cast<UINT64>(numPixels) * 16,
        D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_GENERIC_READ);

    // Default バッファ（UAV 対応）
    r.geomDefault = createBuffer(
        dev, static_cast<UINT64>(numPixels) * sizeof(GeometryPixel),
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    r.frameDefault = createBuffer(
        dev, static_cast<UINT64>(numPixels) * sizeof(FramePixel),
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    r.depthDefault = createBuffer(
        dev, static_cast<UINT64>(numPixels) * sizeof(uint32_t),
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
    r.gradIntDefault = createBuffer(
        dev, static_cast<UINT64>(numVerts) * 16 * sizeof(int32_t),
        D3D12_HEAP_TYPE_DEFAULT,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);

    // Readback バッファ
    r.geomReadback = createBuffer(
        dev, static_cast<UINT64>(numPixels) * sizeof(GeometryPixel),
        D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST);
    r.frameReadback = createBuffer(
        dev, static_cast<UINT64>(numPixels) * sizeof(FramePixel),
        D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST);
    r.gradIntReadback = createBuffer(
        dev, static_cast<UINT64>(numVerts) * 16 * sizeof(int32_t),
        D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST);

    // クリア用 Upload バッファ: depth → asuint(1.0f)
    {
      auto sz = static_cast<UINT64>(numPixels) * sizeof(uint32_t);
      r.depthClearUpload = createBuffer(
          dev, sz, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
          D3D12_RESOURCE_STATE_GENERIC_READ);
      void *p = nullptr;
      r.depthClearUpload->Map(0, nullptr, &p);
      auto *u = static_cast<uint32_t *>(p);
      const uint32_t kDepthOne = 0x3F800000u; // asuint(1.0f)
      for (uint32_t i = 0; i < numPixels; ++i)
        u[i] = kDepthOne;
      r.depthClearUpload->Unmap(0, nullptr);
    }

    // クリア用 Upload バッファ: geometry → {0, 0, 1.0f, 0}
    {
      auto sz = static_cast<UINT64>(numPixels) * sizeof(GeometryPixel);
      r.geomClearUpload = createBuffer(
          dev, sz, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
          D3D12_RESOURCE_STATE_GENERIC_READ);
      void *p = nullptr;
      r.geomClearUpload->Map(0, nullptr, &p);
      auto *gp = static_cast<GeometryPixel *>(p);
      for (uint32_t i = 0; i < numPixels; ++i)
        gp[i] = {0.f, 0.f, 1.f, 0};
      r.geomClearUpload->Unmap(0, nullptr);
    }

    // クリア用 Upload バッファ: frame → all zero
    {
      auto sz = static_cast<UINT64>(numPixels) * sizeof(FramePixel);
      r.frameClearUpload = createBuffer(
          dev, sz, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
          D3D12_RESOURCE_STATE_GENERIC_READ);
      void *p = nullptr;
      r.frameClearUpload->Map(0, nullptr, &p);
      std::memset(p, 0, static_cast<size_t>(numPixels) * sizeof(FramePixel));
      r.frameClearUpload->Unmap(0, nullptr);
    }

    // クリア用 Upload バッファ: gradInt → all zero
    {
      auto sz = static_cast<UINT64>(numVerts) * 16 * sizeof(int32_t);
      r.gradIntClearUpload = createBuffer(
          dev, sz, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE,
          D3D12_RESOURCE_STATE_GENERIC_READ);
      void *p = nullptr;
      r.gradIntClearUpload->Map(0, nullptr, &p);
      std::memset(p, 0, static_cast<size_t>(numVerts) * 16 * sizeof(int32_t));
      r.gradIntClearUpload->Unmap(0, nullptr);
    }

    // リソースステートをリセット
    r.geomState = D3D12_RESOURCE_STATE_COMMON;
    r.frameState = D3D12_RESOURCE_STATE_COMMON;
    r.depthState = D3D12_RESOURCE_STATE_COMMON;
    r.gradIntState = D3D12_RESOURCE_STATE_COMMON;

    r.allocVerts = numVerts;
    r.allocIndices = numIndices;
    r.allocPixels = numPixels;
    r.buffersAllocated = true;

    // デスクリプタを作成（スロット 0–12）
    setupDescriptors(r, numVerts, numIndices, numPixels);

    return true;
  }

  // ── rasterizer_d3d12_create ─────────────────────────

  /**
   * @brief D3D12 ラスタライザを生成する（実装）
   *
   * DXGI でアダプタを列挙し、D3D12 デバイス・コマンドキュー・フェンスを構築。
   * rasterize.cso / gradient.cso を読み、ルートシグネチャ・PSO・デスクリプタヒープを作成する。
   * シェーダーが見つからない場合は gpuReady が false のまま返す（forward/backward は no-op）。
   *
   * @param width フレーム幅（ピクセル）
   * @param height フレーム高さ（ピクセル）
   * @return 所有権を持つ unique_ptr。不要になったらスコープを抜けるか reset する
   */
  RasterizerD3D12UniquePtr rasterizer_d3d12_create(int width, int height)
  {
    auto r = RasterizerD3D12UniquePtr(new RasterizerD3D12());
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
      // WARP（ソフトウェア）フォールバック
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
    r->cmdList->Close(); // 初期状態は open なので close しておく

    // 4. フェンス
    if (FAILED(r->device->CreateFence(
            0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&r->fence))))
      return r;
    r->fenceEvent = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!r->fenceEvent)
      return r;

    // 5. CSO 読み込み
    auto rasterizeCSO = loadCSO("rasterize.cso");
    auto gradientCSO = loadCSO("gradient.cso");
    if (rasterizeCSO.empty() || gradientCSO.empty())
      return r; // シェーダーが見つからない → gpuReady = false

    // 6. ルートシグネチャ: ラスタライズ用
    //    CBV×1 (b0), SRV×2 (t0-t1), UAV×3 (u0-u2)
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

      r->rasterizeRS = createRootSig(r->device.Get(), ranges, 3);
      if (!r->rasterizeRS)
        return r;
    }

    // 7. ルートシグネチャ: 勾配用
    //    CBV×1 (b0), SRV×5 (t0-t4), UAV×1 (u0)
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

      r->gradientRS = createRootSig(r->device.Get(), ranges, 3);
      if (!r->gradientRS)
        return r;
    }

    // 8. PSO: ラスタライズ
    {
      D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
      pd.pRootSignature = r->rasterizeRS.Get();
      pd.CS.pShaderBytecode = rasterizeCSO.data();
      pd.CS.BytecodeLength = rasterizeCSO.size();
      if (FAILED(r->device->CreateComputePipelineState(
              &pd, IID_PPV_ARGS(&r->rasterizePSO))))
        return r;
    }

    // 9. PSO: 勾配
    {
      D3D12_COMPUTE_PIPELINE_STATE_DESC pd = {};
      pd.pRootSignature = r->gradientRS.Get();
      pd.CS.pShaderBytecode = gradientCSO.data();
      pd.CS.BytecodeLength = gradientCSO.size();
      if (FAILED(r->device->CreateComputePipelineState(
              &pd, IID_PPV_ARGS(&r->gradientPSO))))
        return r;
    }

    // 10. デスクリプタヒープ (CBV_SRV_UAV, SHADER_VISIBLE, 13 エントリ)
    {
      D3D12_DESCRIPTOR_HEAP_DESC hd = {};
      hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
      hd.NumDescriptors = kDescTotal;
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

  // ── rasterizer_d3d12_forward ────────────────────────

  /**
   * @brief D3D12 ラスタライザのフォワードパス（実装）
   *
   * 頂点・インデックス・MVP を GPU にアップロードし、ラスタライズ用コンピュートシェーダー
   * （rasterize.hlsl）をディスパッチ。ジオメトリ・フレームバッファを Readback して
   * out_geometry / out_frame にコピーする。
   *
   * @details
   * 処理フロー: バッファ確保 → Upload 書き込み → クリアコピー → UAV 遷移 →
   * ディスパッチ（三角形並列）→ UAV バリア → Readback コピー → CPU へ Map で読み戻し
   *
   * @param r ラスタライザ（create で得た参照）
   * @param vertices 頂点配列
   * @param indices 三角形インデックス（3 要素 × 三角形数）
   * @param model_view_proj_4x4 4×4 モデルビュー射影行列（列優先 16 要素）
   * @param out_geometry 出力用ジオメトリバッファ（size() >= width×height）
   * @param out_frame 出力用フレームバッファ（size() >= width×height）
   */
  void rasterizer_d3d12_forward(
      RasterizerD3D12 &r,
      std::span<const Vertex> vertices,
      std::span<const uint32_t> indices,
      std::span<const float, 16> model_view_proj_4x4,
      std::span<GeometryPixel> out_geometry,
      std::span<FramePixel> out_frame)
  {
    if (out_geometry.empty() || out_frame.empty())
      return;
    if (!r.gpuReady)
      return;

    const auto numVerts = static_cast<uint32_t>(vertices.size());
    const auto numIndices = static_cast<uint32_t>(indices.size());
    const auto numTris = numIndices / 3;
    const auto numPixels = static_cast<uint32_t>(r.width) * static_cast<uint32_t>(r.height);

    if (numVerts == 0 || numTris == 0)
      return;

    // 1. バッファ確保（必要時のみ再作成）
    if (!ensureBuffers(r, numVerts, numIndices, numPixels))
      return;

    // 2. Upload: 頂点・インデックス・定数を Map して書き込み
    {
      void *p = nullptr;
      r.vertexUpload->Map(0, nullptr, &p);
      std::memcpy(p, vertices.data(),
                  static_cast<size_t>(numVerts) * sizeof(Vertex));
      r.vertexUpload->Unmap(0, nullptr);
    }
    {
      void *p = nullptr;
      r.indexUpload->Map(0, nullptr, &p);
      std::memcpy(p, indices.data(),
                  static_cast<size_t>(numIndices) * sizeof(uint32_t));
      r.indexUpload->Unmap(0, nullptr);
    }
    {
      void *p = nullptr;
      r.constantUpload->Map(0, nullptr, &p);
      auto *c = static_cast<GpuConstants *>(p);
      std::memset(c, 0, sizeof(GpuConstants));
      std::memcpy(c->mvp, model_view_proj_4x4.data(), 16 * sizeof(float));
      c->res_x = static_cast<uint32_t>(r.width);
      c->res_y = static_cast<uint32_t>(r.height);
      c->num_verts = numVerts;
      c->num_tris = numTris;
      r.constantUpload->Unmap(0, nullptr);
    }

    r.lastNumVerts = numVerts;
    r.lastNumTris = numTris;

    // 3. コマンド記録
    r.cmdAlloc->Reset();
    r.cmdList->Reset(r.cmdAlloc.Get(), nullptr);
    auto *cmd = r.cmdList.Get();

    // バッファクリア: Upload → Default にコピー
    transition(cmd, r.geomDefault.Get(), r.geomState, D3D12_RESOURCE_STATE_COPY_DEST);
    transition(cmd, r.frameDefault.Get(), r.frameState, D3D12_RESOURCE_STATE_COPY_DEST);
    transition(cmd, r.depthDefault.Get(), r.depthState, D3D12_RESOURCE_STATE_COPY_DEST);

    cmd->CopyResource(r.geomDefault.Get(), r.geomClearUpload.Get());
    cmd->CopyResource(r.frameDefault.Get(), r.frameClearUpload.Get());
    cmd->CopyResource(r.depthDefault.Get(), r.depthClearUpload.Get());

    // UAV に遷移
    transition(cmd, r.geomDefault.Get(), r.geomState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    transition(cmd, r.frameDefault.Get(), r.frameState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    transition(cmd, r.depthDefault.Get(), r.depthState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // デスクリプタヒープ設定 + ディスパッチ
    ID3D12DescriptorHeap *heaps[] = {r.srvUavHeap.Get()};
    cmd->SetDescriptorHeaps(1, heaps);
    cmd->SetComputeRootSignature(r.rasterizeRS.Get());
    cmd->SetPipelineState(r.rasterizePSO.Get());

    auto gpuBase = r.srvUavHeap->GetGPUDescriptorHandleForHeapStart();
    cmd->SetComputeRootDescriptorTable(0, gpuBase); // スロット 0 から

    cmd->Dispatch((numTris + 63) / 64, 1, 1);

    // UAV バリア → COPY_SOURCE → Readback へコピー
    uavBarrier(cmd, r.geomDefault.Get());
    uavBarrier(cmd, r.frameDefault.Get());

    transition(cmd, r.geomDefault.Get(), r.geomState, D3D12_RESOURCE_STATE_COPY_SOURCE);
    transition(cmd, r.frameDefault.Get(), r.frameState, D3D12_RESOURCE_STATE_COPY_SOURCE);

    cmd->CopyResource(r.geomReadback.Get(), r.geomDefault.Get());
    cmd->CopyResource(r.frameReadback.Get(), r.frameDefault.Get());

    cmd->Close();

    // 4. 実行 + 待機
    ID3D12CommandList *lists[] = {cmd};
    r.cmdQueue->ExecuteCommandLists(1, lists);
    waitForGpu(r);

    // 5. 読み戻し: Readback → CPU
    {
      void *p = nullptr;
      const SIZE_T sz = static_cast<SIZE_T>(numPixels) * sizeof(GeometryPixel);
      D3D12_RANGE range = {0, sz};
      r.geomReadback->Map(0, &range, &p);
      std::memcpy(out_geometry.data(), p, sz);
      D3D12_RANGE empty = {0, 0};
      r.geomReadback->Unmap(0, &empty);
    }
    {
      void *p = nullptr;
      const SIZE_T sz = static_cast<SIZE_T>(numPixels) * sizeof(FramePixel);
      D3D12_RANGE range = {0, sz};
      r.frameReadback->Map(0, &range, &p);
      std::memcpy(out_frame.data(), p, sz);
      D3D12_RANGE empty = {0, 0};
      r.frameReadback->Unmap(0, &empty);
    }
  }

  // ── rasterizer_d3d12_backward ───────────────────────

  /**
   * @brief D3D12 ラスタライザのバックワードパス（実装）
   *
   * 直前に forward で使用したジオメトリ・フレーム・頂点情報を前提に、
   * dL_d_frame を GPU へアップロードし、勾配用コンピュートシェーダー（gradient.hlsl）
   * をディスパッチ。整数エンコードされた頂点勾配を Readback し、float にスケールして
   * vertex_grad に書き込む。
   *
   * @details
   * 処理フロー: dL_d_frame Upload → gradInt クリア → geometry/frame を SRV に遷移 →
   * ディスパッチ（ピクセル並列 8×8）→ Readback → int→float デコード（kInvScale）
   *
   * @param r ラスタライザ（forward 実行済みであること）
   * @param dL_d_frame 損失のフレームバッファに対する勾配（width×height×4、RGBA）
   * @param vertex_grad 出力用頂点勾配配列（加算ではなく上書き。呼び出し前にゼロ初期化推奨）
   */
  void rasterizer_d3d12_backward(
      RasterizerD3D12 &r,
      std::span<const float> dL_d_frame,
      std::span<VertexGrad> vertex_grad)
  {
    if (!r.gpuReady || !r.buffersAllocated)
      return;
    if (vertex_grad.empty() || dL_d_frame.empty())
      return;
    if (r.lastNumVerts == 0 || r.lastNumTris == 0)
      return;

    const uint32_t numVerts = r.lastNumVerts;
    const uint32_t numPixels = r.allocPixels;

    // 1. Upload: dL_d_frame を GPU へ
    {
      void *p = nullptr;
      r.dLdFrameUpload->Map(0, nullptr, &p);
      std::memcpy(p, dL_d_frame.data(),
                  static_cast<size_t>(numPixels) * 4 * sizeof(float));
      r.dLdFrameUpload->Unmap(0, nullptr);
    }

    // 2. コマンド記録
    r.cmdAlloc->Reset();
    r.cmdList->Reset(r.cmdAlloc.Get(), nullptr);
    auto *cmd = r.cmdList.Get();

    // gradInt をクリア（Upload → Default コピー）
    transition(cmd, r.gradIntDefault.Get(), r.gradIntState, D3D12_RESOURCE_STATE_COPY_DEST);
    cmd->CopyResource(r.gradIntDefault.Get(), r.gradIntClearUpload.Get());

    // geometry, frame を SRV に遷移（forward 後は COPY_SOURCE）
    transition(cmd, r.geomDefault.Get(), r.geomState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, r.frameDefault.Get(), r.frameState, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);
    transition(cmd, r.gradIntDefault.Get(), r.gradIntState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);

    // デスクリプタヒープ設定 + ディスパッチ
    ID3D12DescriptorHeap *heaps[] = {r.srvUavHeap.Get()};
    cmd->SetDescriptorHeaps(1, heaps);
    cmd->SetComputeRootSignature(r.gradientRS.Get());
    cmd->SetPipelineState(r.gradientPSO.Get());

    auto gpuBase = r.srvUavHeap->GetGPUDescriptorHandleForHeapStart();
    D3D12_GPU_DESCRIPTOR_HANDLE gradBase = {
        gpuBase.ptr + static_cast<UINT64>(6) * r.descSize};
    cmd->SetComputeRootDescriptorTable(0, gradBase); // スロット 6 から

    cmd->Dispatch(
        (static_cast<uint32_t>(r.width) + 7) / 8,
        (static_cast<uint32_t>(r.height) + 7) / 8,
        1);

    // UAV バリア → COPY_SOURCE → Readback へコピー
    uavBarrier(cmd, r.gradIntDefault.Get());
    transition(cmd, r.gradIntDefault.Get(), r.gradIntState, D3D12_RESOURCE_STATE_COPY_SOURCE);
    cmd->CopyResource(r.gradIntReadback.Get(), r.gradIntDefault.Get());

    cmd->Close();

    // 3. 実行 + 待機
    ID3D12CommandList *lists[] = {cmd};
    r.cmdQueue->ExecuteCommandLists(1, lists);
    waitForGpu(r);

    // 4. 読み戻し + int→float デコード
    {
      void *p = nullptr;
      const SIZE_T sz = static_cast<SIZE_T>(numVerts) * 16 * sizeof(int32_t);
      D3D12_RANGE range = {0, sz};
      r.gradIntReadback->Map(0, &range, &p);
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
      r.gradIntReadback->Unmap(0, &empty);
    }
  }

} // namespace diffrast

#else // !defined(_WIN32) && !defined(_WIN64)

// ── 非 Windows: スタブ実装 ────────────────────────────
#include <cstdlib>
#include <cstring>
#include <memory>

/**
 * @addtogroup StubNonWindows
 * @brief 非 Windows 環境用スタブ実装（D3D12 未使用時）
 *
 * rasterizer_d3d12_create は空のラスタライザを返し、forward/backward は何もしない。
 */

namespace diffrast
{

  /** @brief 非 Windows 用の最小 RasterizerD3D12（D3D12 リソースなし） */
  struct RasterizerD3D12
  {
    int width = 0;
    int height = 0;
    ~RasterizerD3D12() = default;
  };

  void RasterizerD3D12Deleter::operator()(RasterizerD3D12 *p) const { delete p; }

  /** @brief スタブ: 空のラスタライザを返す（GPU は使用しない） */
  RasterizerD3D12UniquePtr rasterizer_d3d12_create(int width, int height)
  {
    auto r = RasterizerD3D12UniquePtr(new RasterizerD3D12());
    r->width = width;
    r->height = height;
    return r;
  }

  /** @brief スタブ: 何も行わない */
  void rasterizer_d3d12_forward(
      RasterizerD3D12 & /*r*/,
      std::span<const Vertex> /*vertices*/,
      std::span<const uint32_t> /*indices*/,
      std::span<const float, 16> /*model_view_proj_4x4*/,
      std::span<GeometryPixel> /*out_geometry*/,
      std::span<FramePixel> /*out_frame*/)
  {
  }

  /** @brief スタブ: 何も行わない */
  void rasterizer_d3d12_backward(
      RasterizerD3D12 & /*r*/,
      std::span<const float> /*dL_d_frame*/,
      std::span<VertexGrad> /*vertex_grad*/)
  {
  }

} // namespace diffrast

#endif
