#!/usr/bin/env python3
"""
deep_motion.py -- 動画のカメラ運動を密なオプティカルフローから実測する (ffmpeg + OpenCV + numpy)。
動画本体・フレーム画像はリポジトリに置かない。出力は数値CSV/JSONのみ。

  python3 -I tools/deep_motion.py NAME=/path/video.mp4 [NAME=...] --out deep/ [--fps 10]

各フレーム対 (Δt = 1/fps) で Farneback フロー u,v を求め、画面中心基準の相似変換
    u = tx + a*xc - b*yc ,  v = ty + b*xc + a*yc          (xc,yc: 中心からの画素座標)
を、テクスチャ重み付きの Huber-IRLS で当てはめる。
  trans   : 平行移動の速さ [画面対角/秒]
  rot     : 画面の回転速度 [度/秒]  (+ = 画面上で時計回り。カメラのロールは逆符号。大きさだけ使う)
  zoom    : 拡大率 [%/秒]  (+ = 前進またはズームイン。発散成分)
  resid   : 当てはめ後の残差フロー(視差・被写体運動・モーフ)の中央値 / 全体フロー中央値
  disc    : 不連続(カット/モーフ/生成破綻)の指標 = ヒストグラム相関の低下
  cover   : 暗く低テクスチャの領域が画面を覆う割合 (遮蔽ワイプ検出)
ego = sqrt(trans^2 + (rot_rad*0.5)^2 + (zoom/100*0.5)^2) : カメラ運動の総合的な速さ (画面対角/秒)。
限界: 画面全体を支配する運動を1つの相似変換で近似するため、被写体が画面の大半を占める場面では
      カメラ運動と被写体運動を分離できない。奥行き・m・mm は推定不能。区間比較に使う。
"""
import argparse, json, os, subprocess, sys
import cv2
import numpy as np


def load(path, fps, long_side=256):
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                        "-of", "csv=p=0", path], capture_output=True, text=True, check=True).stdout.strip().split(",")
    w0, h0 = int(p[0]), int(p[1]); s = long_side / max(w0, h0)
    w, h = int(round(w0 * s / 2) * 2), int(round(h0 * s / 2) * 2)
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vf", f"fps={fps},scale={w}:{h},format=gray", "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w)


def fit_similarity(flow, wgt):
    h, w = flow.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32); xc, yc = xx - w / 2, yy - h / 2
    u, v = flow[..., 0], flow[..., 1]
    sel = wgt > 0.05
    if sel.sum() < 200:
        return None
    X, Y, U, V, Wt = xc[sel], yc[sel], u[sel], v[sel], wgt[sel]
    A = np.zeros((2 * len(X), 4), np.float32); b = np.zeros(2 * len(X), np.float32)
    A[0::2, 0] = 1; A[0::2, 2] = X; A[0::2, 3] = -Y; b[0::2] = U
    A[1::2, 1] = 1; A[1::2, 2] = Y; A[1::2, 3] = X; b[1::2] = V
    wt = np.repeat(Wt, 2).astype(np.float32)
    for _ in range(6):
        sw = np.sqrt(wt)
        p, *_ = np.linalg.lstsq(A * sw[:, None], b * sw, rcond=None)
        r = (A @ p - b).reshape(-1, 2); rm = np.hypot(r[:, 0], r[:, 1])
        k = 1.5 * (np.median(rm) + 0.05)
        hub = np.where(rm <= k, 1.0, k / np.maximum(rm, 1e-6))
        wt = np.repeat(Wt * hub, 2).astype(np.float32)
    tx, ty, a, bb = [float(x) for x in p]
    pred_u = tx + a * xc - bb * yc; pred_v = ty + bb * xc + a * yc
    res = np.hypot(u - pred_u, v - pred_v)
    return tx, ty, a, bb, res


def analyse(path, fps):
    g = load(path, fps); n, h, w = g.shape; diag = float(np.hypot(w, h))
    rows = []
    lum_prev = None
    for i in range(1, n):
        a0, a1 = g[i - 1], g[i]
        flow = cv2.calcOpticalFlowFarneback(a0, a1, None, 0.5, 3, 15, 3, 5, 1.2, 0)
        gx = cv2.Sobel(cv2.GaussianBlur(a1, (0, 0), 1.0), cv2.CV_32F, 1, 0); gy = cv2.Sobel(cv2.GaussianBlur(a1, (0, 0), 1.0), cv2.CV_32F, 0, 1)
        tex = np.clip(np.hypot(gx, gy) / 60.0, 0, 1)
        fit = fit_similarity(flow, tex)
        h0 = cv2.calcHist([a0], [0], None, [32], [0, 256]); h1 = cv2.calcHist([a1], [0], None, [32], [0, 256])
        disc = 1.0 - float(cv2.compareHist(h0, h1, cv2.HISTCMP_CORREL))
        blur = cv2.GaussianBlur(a1, (0, 0), 3)
        cover = float(((blur < 45) & (tex < 0.15)).mean())
        luma = float(a1.mean())
        if fit is None:
            rows.append(dict(t=i / fps, trans=np.nan, rot=np.nan, zoom=np.nan, resid=np.nan, flowmag=np.nan, disc=disc, cover=cover, luma=luma)); continue
        tx, ty, a, b, res = fit
        mag = np.hypot(flow[..., 0], flow[..., 1]); m = tex > 0.2
        flowmag = float(np.median(mag[m])) if m.sum() > 50 else float("nan")
        resid = float(np.median(res[m])) if m.sum() > 50 else float("nan")
        rows.append(dict(t=i / fps, trans=float(np.hypot(tx, ty)) * fps / diag, rot=float(np.degrees(b)) * fps,
                         zoom=a * fps * 100.0, resid=resid / (flowmag + 0.3), flowmag=flowmag * fps / diag,
                         disc=disc, cover=cover, luma=luma))
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("items", nargs="+"); ap.add_argument("--out", default="deep"); ap.add_argument("--fps", type=int, default=10)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    for it in a.items:
        name, path = it.split("=", 1)
        rows = analyse(path, a.fps)
        keys = ["t", "trans", "rot", "zoom", "resid", "flowmag", "disc", "cover", "luma"]
        with open(os.path.join(a.out, f"motion_{name}.csv"), "w") as f:
            f.write(",".join(keys) + "\n")
            for r in rows: f.write(",".join("" if (isinstance(r[k], float) and np.isnan(r[k])) else f"{r[k]:.4f}" for k in keys) + "\n")
        print(name, len(rows), "frames", file=sys.stderr)


if __name__ == "__main__":
    main()
