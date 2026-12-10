#!/usr/bin/env python3
"""deep_validate.py -- deep_motion.py の妥当性検証。カメラ軌道が既知の自作プリビズ (camera_keyframes.csv) と、
オプティカルフロー実測 (deep/motion_CLAUDE_PREVIS.csv) を比較する。
  python3 -I tools/deep_validate.py
ロール角速度(CSV, +右バンク)と測定した画面回転速度の相関、および前進速度/距離と拡大率の相関を出す。"""
import csv, numpy as np
K = list(csv.DictReader(open("camera_keyframes.csv"))); M = list(csv.DictReader(open("deep/motion_CLAUDE_PREVIS.csv")))
t = np.array([float(r["time_s"]) for r in K]); roll = np.array([float(r["roll_deg"]) for r in K])
pos = np.array([[float(r["x"]), float(r["y"]), float(r["z"])] for r in K]); tg = np.array([[float(r["target_x"]), float(r["target_y"]), float(r["target_z"])] for r in K])
tm = np.array([float(r["t"]) for r in M]); rot = np.array([float(r["rot"]) for r in M]); zoom = np.array([float(r["zoom"]) if r["zoom"] else np.nan for r in M])
def smooth(x, k=3): return np.convolve(x, np.ones(k) / k, "same")
dr = np.gradient(roll, t); dr_i = np.interp(tm, t, dr)                       # deg/s (CSV)
vel = np.gradient(pos, t, axis=0); fwd = (tg - pos) / np.linalg.norm(tg - pos, axis=1)[:, None]
vf = (vel * fwd).sum(1); dist = np.linalg.norm(tg - pos, axis=1)                  # 前進速度 / 注視点までの距離
zc = np.interp(tm, t, vf / dist * 100)                                            # 期待される拡大率 %/s
ok = ~np.isnan(zoom)
def corr(a, b): a = a - a.mean(); b = b - b.mean(); return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))
print("roll-rate (CSV) vs measured image rotation: r = %.2f  (sign-flipped: %.2f)" % (corr(smooth(dr_i), smooth(rot)), corr(-smooth(dr_i), smooth(rot))))
print("expected zoom (v_forward/target_dist) vs measured zoom: r = %.2f" % corr(smooth(zc[ok]), smooth(zoom[ok])))
print("|roll rate| CSV median %.1f deg/s p90 %.1f ; measured |rot| median %.1f p90 %.1f" % (np.median(abs(dr_i)), np.percentile(abs(dr_i), 90), np.median(abs(rot)), np.percentile(abs(rot), 90)))
