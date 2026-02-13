# DiffRasterCpp

C++ による**微分可能ラスタライザ**実装。CPU 参照実装と Direct3D 12 (D3D12) GPU 実装を備え、ラスタライズ・アンチエイリアスのフォワード/バックワードおよび **全 GPU 最適化ループ**（頂点の SGD 最適化）を提供します。

## 概要

- **微分可能ラスタライズ**: 三角形メッシュをラスタライズし、描画結果に対する勾配を逆伝播可能
- **アンチエイリアス**: フォワード/バックワード対応の AA パイプライン
- **全 GPU 最適化**: ラスタライズ → AA → MSE 損失 → 勾配 → バックワード → SGD 頂点更新を **1 本の D3D12 コマンドリスト**で N 反復実行。反復ごとの CPU–GPU 転送なし
- **CPU / GPU 両方**: 同一仕様の CPU 実装と D3D12 実装で一致検証とベンチマークが可能

## 必要環境

- **CMake** 3.16 以上
- **C++20** 対応コンパイラ
- **Eigen3**（CONFIG で検索）
- **directx-dxc**（DirectX Shader Compiler、CONFIG で検索）
- **Windows**: D3D12 実装を使用する場合は Win32 ビルド
- **テスト用**: GTest（`find_package(GTest CONFIG)`）

## ビルド

```bash
mkdir build
cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build .
```

HLSL シェーダーは DXC でオフラインコンパイルされ、`build/shaders/*.cso` が生成されます。`DXC_EXE` または `DIRECTX_DXC_TOOL` で `dxc` のパスを指定できます。

## プロジェクト構成

```
DiffRasterCpp/
├── include/           # 公開ヘッダ
│   ├── types.h        # Vertex, GeometryPixel, FramePixel, VertexGrad 等
│   ├── math_util.h    # 行列演算など
│   ├── rasterizer_cpu.h / rasterizer_d3d12.h
│   ├── antialias_cpu.h / antialias_d3d12.h
│   ├── pipeline_d3d12.h
│   └── optim_d3d12.h  # 全 GPU 最適化 API
├── src/               # ライブラリ実装
├── shaders/           # HLSL（rasterize, gradient, antialias, aa_merge, loss_mse, vertex_update）
└── tests/             # Google Test（単体・結合・CPU/GPU 一致・ベンチマーク）
```

## 全 GPU 最適化の使い方（optim_d3d12）

ターゲット画像に合わせてメッシュ頂点を MSE で最適化する典型的な流れです。

```cpp
#include "optim_d3d12.h"
#include "types.h"

// 1. 解像度でコンテキスト作成
auto optim = diffrast::optim_d3d12_create(width, height);

// 2. シーン（頂点・インデックス・MVP）を GPU にアップロード
diffrast::optim_d3d12_set_scene(*optim, vertices, indices, model_view_proj_4x4);

// 3. ターゲット画像（RGBA float）をアップロード
diffrast::optim_d3d12_set_target(*optim, target_rgba);

// 4. N 反復を GPU 上で実行（PCIe 転送なし）
float loss = diffrast::optim_d3d12_run(*optim, num_iterations, learning_rate);

// 5. 必要なら最適化後の頂点を readback
diffrast::optim_d3d12_read_vertices(*optim, out_vertices);
```

1 反復の内容: **Rasterize → AA → Merge → Loss/Grad → AA Bwd → Merge Bwd → Rast Bwd → SGD**。CPU–GPU 転送は初期アップロードと最終の損失・頂点 readback のみです。

## テスト・ベンチマーク

- **単体・結合テスト**: `ctest` または `./DiffRasterCppTests`
- **ベンチマーク**: `ctest -R Benchmark --output-on-failure` または `./DiffRasterCppBench`

ベンチマークは CPU / D3D12 のフォワード・バックワード時間を計測します。`tests/data/benchmark/nvdiffrast_optim_timing.txt` を用意すると、nvdiffrast との 3 実装比較表を出力します。

## ライセンス

リポジトリのライセンスに従ってください。
