#!/usr/bin/env python3
"""gen_nvdiffrast_data.py — nvdiffrast 正解データ生成 (第25章 25.2.3)

nvdiffrast を実行して「正解データ」を C++ が直接読めるバイナリ形式で保存する。
生成されたファイルはリポジトリにコミットし、C++ テスト (test_nvdiffrast_compare)
が毎回読み込んで自作ラスタライザの出力と比較する。

使い方:
    # CUDA + PyTorch + nvdiffrast 環境で一度だけ実行
    python scripts/gen_nvdiffrast_data.py

    # 解像度やシナリオを指定
    python scripts/gen_nvdiffrast_data.py --resolution 32 32 --scenarios minimal

生成されるファイル (tests/data/nvdiffrast/ 以下):
    {scenario}_ref_frame.bin  — [H*W*3] float32  補間された色 (RGB)
    {scenario}_ref_rast.bin   — [H*W*4] float32  rast 出力 (u_nv, v_nv, z/w, tri_id)
    {scenario}_ref_grad.bin   — [V*4]   float32  クリップ空間頂点の勾配
    {scenario}_ref_meta.txt   — メタ情報 (解像度, 頂点数, 損失値)

依存:
    pip install numpy torch nvdiffrast

重心座標の慣習:
    nvdiffrast: A = u_nv * A0 + v_nv * A1 + (1-u_nv-v_nv) * A2
    本プロジェクト: A = (1-u-v) * A0 + u * A1 + v * A2
    変換: u_ours = v_nv, v_ours = 1 - u_nv - v_nv
    C++ テスト側で変換して比較する。
"""

import argparse
import os
import sys

import numpy as np


# ---------------------------------------------------------------------------
# テストシナリオ定義 — tests/test_data.h と完全に一致
# ---------------------------------------------------------------------------

def make_minimal():
    """test_data.h::make_minimal() と同一。"""
    pos = np.array([
        [-0.2, -0.2, 0.5],
        [ 0.2, -0.2, 0.5],
        [ 0.0,  0.2, 0.5],
    ], dtype=np.float32)
    color = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ], dtype=np.float32)
    tri = np.array([[0, 1, 2]], dtype=np.int32)
    return pos, color, tri


def make_two_triangles():
    """test_data.h::make_two_triangles() と同一。"""
    pos = np.array([
        [-0.3, -0.3, 0.8],
        [ 0.3, -0.3, 0.8],
        [ 0.0,  0.3, 0.8],
        [-0.15, -0.15, 0.3],
        [ 0.15, -0.15, 0.3],
        [ 0.0,   0.15, 0.3],
    ], dtype=np.float32)
    color = np.array([
        [1.0, 0.2, 0.2],
        [1.0, 0.2, 0.2],
        [1.0, 0.2, 0.2],
        [0.2, 0.2, 1.0],
        [0.2, 0.2, 1.0],
        [0.2, 0.2, 1.0],
    ], dtype=np.float32)
    tri = np.array([[0, 1, 2], [3, 4, 5]], dtype=np.int32)
    return pos, color, tri


def make_grid(n=4):
    """test_data.h::make_grid() と同一。"""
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
# nvdiffrast 実行
# ---------------------------------------------------------------------------

def run_nvdiffrast(pos, color, tri, resolution):
    """nvdiffrast で順方向・逆方向を実行し、正解データを返す。

    入力は identity MVP を仮定 (clip = model + w=1)。
    損失は和損失 L = color_out.sum()。
    """
    import torch
    import nvdiffrast.torch as dr

    device = "cuda"
    if not torch.cuda.is_available():
        print("  WARNING: CUDA not available. Trying OpenGL context.", file=sys.stderr)
        device = "cpu"

    pos_clip_np = np.hstack([pos, np.ones((pos.shape[0], 1), dtype=np.float32)])
    pos_clip = torch.tensor(pos_clip_np, dtype=torch.float32, device=device,
                            requires_grad=True)
    tri_t = torch.tensor(tri, dtype=torch.int32, device=device)
    color_t = torch.tensor(color, dtype=torch.float32, device=device)

    if device == "cuda":
        glctx = dr.RasterizeCudaContext()
    else:
        glctx = dr.RasterizeGLContext()

    # 順方向
    rast_out, _ = dr.rasterize(glctx, pos_clip[None, ...], tri_t, list(resolution))
    color_out, _ = dr.interpolate(color_t[None, ...], rast_out, tri_t)

    # 逆方向 (和損失)
    loss = color_out.sum()
    loss.backward()

    return {
        "rast_out": rast_out.detach().cpu().numpy()[0],       # [H, W, 4]
        "color_out": color_out.detach().cpu().numpy()[0],     # [H, W, 3]
        "grad_pos": pos_clip.grad.detach().cpu().numpy(),     # [V, 4]
        "loss_value": loss.item(),
    }


# ---------------------------------------------------------------------------
# バイナリ保存
# ---------------------------------------------------------------------------

def save_binary(path, arr):
    """numpy 配列を C 連続・little-endian の raw binary で保存する。"""
    arr = np.ascontiguousarray(arr)
    arr.tofile(path)
    return os.path.getsize(path)


def save_meta(path, **kwargs):
    """メタ情報をテキストファイルに保存する。"""
    with open(path, "w") as f:
        for k, v in kwargs.items():
            f.write(f"{k}={v}\n")


# ---------------------------------------------------------------------------
# メイン
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="nvdiffrast 正解データ生成 (第25章 25.2.3)"
    )
    parser.add_argument("--output-dir", default="tests/data/nvdiffrast",
                        help="出力ディレクトリ (default: tests/data/nvdiffrast)")
    parser.add_argument("--resolution", type=int, nargs=2, default=[32, 32],
                        metavar=("H", "W"),
                        help="解像度 H W (default: 32 32)")
    parser.add_argument("--scenarios", nargs="+",
                        default=["minimal", "two_triangles", "grid"],
                        help="生成するシナリオ")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    H, W = args.resolution

    scenario_funcs = {
        "minimal": make_minimal,
        "two_triangles": make_two_triangles,
        "grid": make_grid,
    }

    # 依存チェック
    try:
        import torch
        import nvdiffrast.torch as dr
        print(f"PyTorch {torch.__version__}, CUDA available: {torch.cuda.is_available()}, nvdiffrast: {dr.__name__}")
    except ImportError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        print("pip install torch nvdiffrast", file=sys.stderr)
        return 1

    for name in args.scenarios:
        if name not in scenario_funcs:
            print(f"ERROR: Unknown scenario '{name}'", file=sys.stderr)
            continue

        print(f"\n{'='*60}")
        print(f"  Scenario: {name}  (resolution: {H}x{W})")
        print(f"{'='*60}")

        pos, color, tri = scenario_funcs[name]()
        V = pos.shape[0]
        F = tri.shape[0]
        print(f"  Vertices: {V}, Triangles: {F}")

        # nvdiffrast 実行
        results = run_nvdiffrast(pos, color, tri, (H, W))

        # --- バイナリ保存 ---
        prefix = os.path.join(args.output_dir, name)

        # 補間された色 [H*W*3] float32
        frame_path = f"{prefix}_ref_frame.bin"
        nb = save_binary(frame_path, results["color_out"].astype(np.float32))
        print(f"  Saved: {frame_path}  ({nb} bytes, shape [{H},{W},3])")

        # rast 出力 [H*W*4] float32 (u_nv, v_nv, z/w, tri_id)
        rast_path = f"{prefix}_ref_rast.bin"
        nb = save_binary(rast_path, results["rast_out"].astype(np.float32))
        print(f"  Saved: {rast_path}  ({nb} bytes, shape [{H},{W},4])")

        # 頂点勾配 [V*4] float32 (clip空間)
        grad_path = f"{prefix}_ref_grad.bin"
        nb = save_binary(grad_path, results["grad_pos"].astype(np.float32))
        print(f"  Saved: {grad_path}  ({nb} bytes, shape [{V},4])")

        # メタ情報
        meta_path = f"{prefix}_ref_meta.txt"
        rast = results["rast_out"]
        visible = int((rast[:, :, 3] > 0).sum())
        save_meta(
            meta_path,
            height=H, width=W,
            num_vertices=V, num_triangles=F,
            loss_value=f"{results['loss_value']:.10f}",
            visible_pixels=visible,
            grad_pos_l2_norm=f"{np.linalg.norm(results['grad_pos']):.10f}",
        )
        print(f"  Saved: {meta_path}")
        print(f"  Loss: {results['loss_value']:.6f}")
        print(f"  Visible pixels: {visible}/{H*W} ({visible/(H*W)*100:.1f}%)")
        print(f"  Grad pos L2: {np.linalg.norm(results['grad_pos']):.6f}")

    print(f"\n{'='*60}")
    print("正解データの生成が完了しました。")
    print("このデータはリポジトリにコミットしてください。")
    print("C++ テストが毎回このデータを読んで比較します:")
    print("  ctest -R NvdiffrastCompare")
    print(f"{'='*60}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
