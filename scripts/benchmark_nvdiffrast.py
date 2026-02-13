#!/usr/bin/env python3
"""benchmark_nvdiffrast.py — nvdiffrast パフォーマンスベンチマーク

大規模グリッドメッシュに対して nvdiffrast の rasterize + interpolate + antialias の
フォワード・バックワードを計測し、タイミングデータを出力する。

生成されたタイミングデータは C++ ベンチマークテスト (test_benchmark.cpp) が読み込んで
CPU / D3D12 / nvdiffrast の3実装比較表を表示する。

使い方:
    python scripts/benchmark_nvdiffrast.py

    # ウォームアップ・計測回数を変更
    python scripts/benchmark_nvdiffrast.py --warmup 10 --iters 50

出力:
    tests/data/benchmark/nvdiffrast_timing.txt

依存:
    pip install numpy torch nvdiffrast
"""

import argparse
import os
import sys

import numpy as np


# ---------------------------------------------------------------------------
# メッシュ生成（test_data.h::make_grid と同一ロジック）
# ---------------------------------------------------------------------------

def make_grid(n=4):
    """(n+1)^2 頂点、2*n^2 三角形の格子メッシュを生成する。"""
    verts_pos = []
    verts_color = []
    for j in range(n + 1):
        for i in range(n + 1):
            x = float(i) / n * 1.4 - 0.7
            y = float(j) / n * 1.4 - 0.7
            z = 0.5
            r = float(i) / n
            g = float(j) / n
            b = 0.5
            verts_pos.append([x, y, z])
            verts_color.append([r, g, b])
    pos = np.array(verts_pos, dtype=np.float32)
    color = np.array(verts_color, dtype=np.float32)

    tris = []
    for j in range(n):
        for i in range(n):
            v0 = j * (n + 1) + i
            v1 = v0 + 1
            v2 = v0 + (n + 1)
            v3 = v2 + 1
            tris.append([v0, v1, v2])
            tris.append([v1, v3, v2])
    tri = np.array(tris, dtype=np.int32)
    return pos, color, tri


# ---------------------------------------------------------------------------
# ベンチマーク構成 — GPU が実際に飽和するスケール
# ---------------------------------------------------------------------------

CONFIGS = [
    # grid_n, width, height — GPU オーバーヘッドを超えるスケール
    {"grid_n": 128,  "width": 1024, "height": 1024},   # 32K tris, 1M px
    {"grid_n": 256,  "width": 2048, "height": 2048},   # 131K tris, 4M px
    {"grid_n": 512,  "width": 2048, "height": 2048},   # 524K tris, 4M px
    {"grid_n": 512,  "width": 4096, "height": 4096},   # 524K tris, 16M px
    {"grid_n": 1024, "width": 4096, "height": 4096},   # 2M tris, 16M px
]


# ---------------------------------------------------------------------------
# nvdiffrast ベンチマーク
# ---------------------------------------------------------------------------

def benchmark_nvdiffrast(pos, color, tri, resolution, warmup, iters):
    """nvdiffrast で rasterize + interpolate + antialias の forward/backward を計測する。

    CUDA イベントでタイミングを計測。Forward = rasterize + interpolate + antialias,
    Backward = loss.backward() (全パイプライン)。
    """
    import torch
    import nvdiffrast.torch as dr

    device = "cuda"
    if not torch.cuda.is_available():
        print("  WARNING: CUDA not available.", file=sys.stderr)
        return None

    H, W = resolution
    pos_clip_np = np.hstack([pos, np.ones((pos.shape[0], 1), dtype=np.float32)])
    pos_clip = torch.tensor(pos_clip_np, dtype=torch.float32, device=device,
                            requires_grad=True)
    tri_t = torch.tensor(tri, dtype=torch.int32, device=device)
    color_t = torch.tensor(color, dtype=torch.float32, device=device)

    glctx = dr.RasterizeCudaContext()

    # ウォームアップ
    for _ in range(warmup):
        if pos_clip.grad is not None:
            pos_clip.grad.zero_()
        rast_out, _ = dr.rasterize(glctx, pos_clip[None, ...], tri_t, [H, W])
        color_out, _ = dr.interpolate(color_t[None, ...], rast_out, tri_t)
        color_aa = dr.antialias(color_out, rast_out, pos_clip[None, ...], tri_t)
        loss = color_aa.sum()
        loss.backward()
        torch.cuda.synchronize()

    # 計測
    fwd_times = []
    bwd_times = []

    for _ in range(iters):
        if pos_clip.grad is not None:
            pos_clip.grad.zero_()
        torch.cuda.synchronize()

        # Forward: rasterize + interpolate + antialias
        start_fwd = torch.cuda.Event(enable_timing=True)
        end_fwd = torch.cuda.Event(enable_timing=True)
        start_fwd.record()
        rast_out, _ = dr.rasterize(glctx, pos_clip[None, ...], tri_t, [H, W])
        color_out, _ = dr.interpolate(color_t[None, ...], rast_out, tri_t)
        color_aa = dr.antialias(color_out, rast_out, pos_clip[None, ...], tri_t)
        end_fwd.record()

        loss = color_aa.sum()

        # Backward: 全パイプライン
        start_bwd = torch.cuda.Event(enable_timing=True)
        end_bwd = torch.cuda.Event(enable_timing=True)
        start_bwd.record()
        loss.backward()
        end_bwd.record()

        torch.cuda.synchronize()

        fwd_times.append(start_fwd.elapsed_time(end_fwd))
        bwd_times.append(start_bwd.elapsed_time(end_bwd))

    result = {
        "fwd_ms": float(np.median(fwd_times)),
        "bwd_ms": float(np.median(bwd_times)),
    }
    result["total_ms"] = result["fwd_ms"] + result["bwd_ms"]
    return result


# ---------------------------------------------------------------------------
# 最適化ループベンチマーク
# ---------------------------------------------------------------------------

def benchmark_nvdiffrast_optim(pos, color, tri, resolution, warmup, iters,
                                optim_iters_per_run=10, lr=0.001):
    """nvdiffrast 最適化ループ (fwd→loss→bwd→SGD) の per-iteration 時間を計測する。"""
    import torch
    import nvdiffrast.torch as dr

    device = "cuda"
    if not torch.cuda.is_available():
        return None

    H, W = resolution
    pos_clip_np = np.hstack([pos, np.ones((pos.shape[0], 1), dtype=np.float32)])
    pos_clip_init = torch.tensor(pos_clip_np, dtype=torch.float32, device=device)
    tri_t = torch.tensor(tri, dtype=torch.int32, device=device)
    color_t = torch.tensor(color, dtype=torch.float32, device=device)

    # ターゲット: オール黒 (C++ 側と同一)
    target = torch.zeros(1, H, W, 3, dtype=torch.float32, device=device)

    glctx = dr.RasterizeCudaContext()

    def run_optim_loop(n_iters):
        pos_clip = pos_clip_init.clone().detach().requires_grad_(True)
        for _ in range(n_iters):
            if pos_clip.grad is not None:
                pos_clip.grad.zero_()
            rast_out, _ = dr.rasterize(glctx, pos_clip[None, ...], tri_t, [H, W])
            color_out, _ = dr.interpolate(color_t[None, ...], rast_out, tri_t)
            color_aa = dr.antialias(color_out, rast_out, pos_clip[None, ...], tri_t)
            loss = ((color_aa - target) ** 2).mean()
            loss.backward()
            with torch.no_grad():
                pos_clip -= lr * pos_clip.grad
        return loss.item()

    # ウォームアップ
    for _ in range(warmup):
        run_optim_loop(optim_iters_per_run)
    torch.cuda.synchronize()

    # 計測
    times = []
    for _ in range(iters):
        torch.cuda.synchronize()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        run_optim_loop(optim_iters_per_run)
        end.record()
        torch.cuda.synchronize()
        elapsed = start.elapsed_time(end)  # ms
        times.append(elapsed / optim_iters_per_run)

    return {"per_iter_ms": float(np.median(times))}


# ---------------------------------------------------------------------------
# メイン
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="nvdiffrast パフォーマンスベンチマーク"
    )
    parser.add_argument("--output-dir", default="tests/data/benchmark",
                        help="出力ディレクトリ (default: tests/data/benchmark)")
    parser.add_argument("--warmup", type=int, default=10,
                        help="ウォームアップ回数 (default: 10)")
    parser.add_argument("--iters", type=int, default=50,
                        help="計測回数 (default: 50)")
    args = parser.parse_args()

    # 依存チェック
    try:
        import torch
        import nvdiffrast.torch as dr
        print(f"PyTorch {torch.__version__}")
        print(f"CUDA available: {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"nvdiffrast: {dr.__name__}")
    except ImportError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        print("pip install torch nvdiffrast", file=sys.stderr)
        return 1

    if not torch.cuda.is_available():
        print("ERROR: CUDA is required for nvdiffrast benchmarking.", file=sys.stderr)
        return 1

    os.makedirs(args.output_dir, exist_ok=True)

    print(f"\nWarmup: {args.warmup}, Iterations: {args.iters} (median)")
    print(f"{'='*72}")
    print(f"{'Config':<28s} | {'Forward':>10s} {'Backward':>10s} {'Total':>10s}")
    print(f"{'':<28s} | {'(ms)':>10s} {'(ms)':>10s} {'(ms)':>10s}")
    print(f"{'-'*72}")

    results = []

    for cfg in CONFIGS:
        grid_n = cfg["grid_n"]
        W, H = cfg["width"], cfg["height"]

        pos, color, tri = make_grid(grid_n)
        num_tris = tri.shape[0]

        label = f"n={grid_n} {num_tris//1000}K tri {W}x{H}"
        timing = benchmark_nvdiffrast(pos, color, tri, (H, W),
                                       args.warmup, args.iters)
        if timing is None:
            print(f"{label:<28s} | {'SKIP':>10s}")
            continue

        print(f"{label:<28s} | {timing['fwd_ms']:10.2f} {timing['bwd_ms']:10.2f} {timing['total_ms']:10.2f}")
        results.append((grid_n, W, H, timing))

    # 最適化ループベンチマーク
    print(f"\n{'='*72}")
    print("  Optimization Loop Benchmark (per-iteration)")
    print(f"{'='*72}")
    print(f"{'Config':<28s} | {'Per-iter':>10s}")
    print(f"{'':<28s} | {'(ms)':>10s}")
    print(f"{'-'*72}")

    optim_results = []
    for cfg in CONFIGS:
        grid_n = cfg["grid_n"]
        W, H = cfg["width"], cfg["height"]
        pos, color, tri = make_grid(grid_n)
        num_tris = tri.shape[0]

        label = f"n={grid_n} {num_tris//1000}K tri {W}x{H}"
        timing = benchmark_nvdiffrast_optim(pos, color, tri, (H, W),
                                             args.warmup, args.iters)
        if timing is None:
            print(f"{label:<28s} | {'SKIP':>10s}")
            continue
        print(f"{label:<28s} | {timing['per_iter_ms']:10.2f}")
        optim_results.append((grid_n, W, H, timing))

    # タイミングデータ保存
    output_path = os.path.join(args.output_dir, "nvdiffrast_timing.txt")
    with open(output_path, "w") as f:
        f.write("# nvdiffrast benchmark timing data\n")
        f.write("# Generated by benchmark_nvdiffrast.py\n")
        f.write(f"# Warmup: {args.warmup}, Iterations: {args.iters}\n")
        if torch.cuda.is_available():
            f.write(f"# GPU: {torch.cuda.get_device_name(0)}\n")
        f.write("# Format: grid_n  width  height  fwd_ms  bwd_ms  total_ms\n")
        for grid_n, w, h, timing in results:
            f.write(f"{grid_n} {w} {h} "
                    f"{timing['fwd_ms']:.4f} {timing['bwd_ms']:.4f} "
                    f"{timing['total_ms']:.4f}\n")

    # 最適化ループタイミングデータ保存
    optim_path = os.path.join(args.output_dir, "nvdiffrast_optim_timing.txt")
    with open(optim_path, "w") as f:
        f.write("# nvdiffrast optimization loop benchmark timing data\n")
        f.write("# Generated by benchmark_nvdiffrast.py\n")
        f.write(f"# Warmup: {args.warmup}, Iterations: {args.iters}\n")
        if torch.cuda.is_available():
            f.write(f"# GPU: {torch.cuda.get_device_name(0)}\n")
        f.write("# Format: grid_n  width  height  per_iter_ms\n")
        for grid_n, w, h, timing in optim_results:
            f.write(f"{grid_n} {w} {h} "
                    f"{timing['per_iter_ms']:.4f}\n")

    print(f"\n{'='*72}")
    print(f"Timing data saved to: {output_path}")
    print(f"Optim timing saved to: {optim_path}")
    print("Run C++ benchmark to see comparison:")
    print("  ctest -R Benchmark --output-on-failure")
    print(f"{'='*72}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
