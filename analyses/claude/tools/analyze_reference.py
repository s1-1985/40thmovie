#!/usr/bin/env python3
"""
analyze_reference.py -- 参考動画の簡易定量解析 (ffmpeg + numpy のみ。動画本体はリポジトリに置かない)

  python3 -I tools/analyze_reference.py A=/path/to/a.mp4 B=/path/to/b.mp4 C=/path/to/c.mp4 --out ../reference_metrics_1s.csv

各動画を 10fps / 90x160 グレースケールに縮小し、1秒ごとに次を集計する。
  mean_luma        : 平均輝度 (0-255)  暗転・白飛び・遮蔽の検出
  frame_diff       : フレーム間平均絶対差 (0-255)  画面全体の変化量 (カメラ+被写体+粒子の総和)
  global_shift     : 位相相関で推定した画面全体の平行移動 [画面幅/秒]。カメラのパン/横移動の大まかな速さ
  shift_conf       : 位相相関のピーク値 (小さいほど平行移動で説明できない=回転/ズーム/カット/遮蔽)
  dark_frac        : 輝度<25 のフレーム割合 (暗転・遮蔽の割合)
  burst_frac       : frame_diff>40 のフレーム割合 (擬似カット/モーフ/爆発的変化)
限界: 平行移動しか推定できない。ロール・前進(ドリー)・ズームは shift_conf の低下としてしか現れない。
      奥行きや実際の m/s は推定不能。絶対値でなく区間比較に使う。
"""
import argparse
import subprocess
import sys

import numpy as np

W, H, FPS = 90, 160, 10


def load(path):
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vf", "fps=%d,scale=%d:%d,format=gray" % (FPS, W, H), "-f", "rawvideo", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, H, W).astype(np.float32)


def phase_corr(a, b):
    F = np.fft.fft2(a - a.mean()) * np.conj(np.fft.fft2(b - b.mean()))
    F /= np.abs(F) + 1e-6
    r = np.fft.ifft2(F).real
    dy, dx = np.unravel_index(r.argmax(), r.shape)
    if dy > H / 2:
        dy -= H
    if dx > W / 2:
        dx -= W
    return dx, dy, float(r.max())


def analyse(path):
    a = load(path)
    rec = []
    for i in range(1, len(a)):
        dx, dy, pk = phase_corr(a[i], a[i - 1])
        rec.append((i / FPS, a[i].mean(), np.abs(a[i] - a[i - 1]).mean(), np.hypot(dx, dy) / W * FPS, pk))
    return np.array(rec)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("videos", nargs="+", help="ラベル=パス (例 A=/x/a.mp4)")
    ap.add_argument("--out", default="reference_metrics_1s.csv")
    a = ap.parse_args()
    lines = ["video,t_start_s,mean_luma,frame_diff,global_shift_w_per_s,shift_conf,dark_frac,burst_frac"]
    for spec in a.videos:
        label, path = spec.split("=", 1)
        r = analyse(path)
        for s in range(int(r[-1, 0])):
            w = r[(r[:, 0] > s) & (r[:, 0] <= s + 1)]
            if not len(w):
                continue
            lines.append("%s,%d,%.1f,%.1f,%.2f,%.3f,%.2f,%.2f" % (label, s, w[:, 1].mean(), w[:, 2].mean(), w[:, 3].mean(), w[:, 4].mean(), (w[:, 1] < 25).mean(), (w[:, 2] > 40).mean()))
    open(a.out, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    print("wrote", a.out, len(lines) - 1, "rows")
