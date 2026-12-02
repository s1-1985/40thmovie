#!/usr/bin/env python3
"""
build_path.py -- カメラ軌道の「設計表」 (WAYPOINTS) から camera_keyframes.csv を生成する

設計者 (人間/AI) が編集するのは WAYPOINTS だけ。
  各ウェイポイント = (時刻[s], カメラ位置, 注視点, ロール[deg], 焦点距離[mm], 接線係数, 被写体, ビート)
  接線係数 s : 1.0=通常 / <1 でそこで減速 (溜め・ホールド) / >1 で加速 (ウィップ)
  補間 : 非一様 Catmull-Rom (Hermite)。0.125s (=3フレーム@24fps) 刻みでサンプルして CSV に書く。

実行: python3 -I tools/build_path.py  ->  ../camera_keyframes.csv
その後 python3 -I tools/check_path.py --table で幾何検証。
"""
import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
FPS = 24
STEP = 0.125

# 顔中心 (主役) ≒ (0.036, -0.115, 1.66)
HERO_FACE = (0.04, -0.11, 1.62)

# t, pos, tgt, roll, lens, s, subject, beat
WAYPOINTS = [
    # --- B0 マクロ滑り出し: 相手の手先(前景)すれすれから始まり、主役の脇腹へ抜ける ---
    (0.00, (-0.45, -1.00, 1.46), (-0.75, -0.80, 1.40), 4, 16, 0.35, "O1手先(前景マクロ)", "B0_macro_slip"),
    (0.75, (-0.38, -0.80, 1.52), (-0.10, -0.05, 1.55), 2, 16, 0.55, "H脇腹ストライプ", "B0_macro_slip"),
    # --- B1 腕の隙間を抜け、主役の横顔をかすめる ---
    (1.50, (-0.52, -0.35, 1.55), (0.03, -0.11, 1.62), 8, 17, 1.0, "H横顔(腕の隙間)", "B1_arm_gap"),
    (2.05, (-0.74, -0.52, 1.22), (0.05, -0.20, 1.00), 12, 16, 1.1, "H腰へ視線を落とす", "B1_arm_gap"),
    # --- B2 足元ダイブ: 主役の正面側(顔の向き側)を保ったまま腰→地面すれすれへ。ロールを逆に切る ---
    (2.50, (-0.60, -0.70, 0.62), (0.20, -0.20, 0.25), -8, 15, 1.2, "H足元へ下降", "B2_foot_dive"),
    (2.95, (-0.05, -0.95, 0.30), (0.30, -0.25, 0.15), -26, 14, 1.0, "H足元(ブーツ)", "B2_foot_dive"),
    (3.25, (0.62, -0.60, 0.34), (0.85, 0.05, 0.40), -32, 14, 1.0, "H足元→T1へ", "B2_foot_dive"),
    # --- 遮蔽ワイプ#1: T1の腰を半径0.39mで周回し、画面を ~0.3s 覆う (クリアランス~0.12m) ---
    (3.55, (1.06, 0.22, 0.60), (1.40, 0.40, 0.80), -34, 15, 0.5, "T1腰(遮蔽ワイプ#1)", "B2_occlusion_wipe1"),
    (3.80, (1.20, 0.07, 0.60), (1.40, 0.40, 0.80), -38, 15, 0.5, "T1腰(遮蔽ワイプ#1)", "B2_occlusion_wipe1"),
    (4.00, (1.36, 0.02, 0.58), (1.40, 0.40, 0.80), -30, 15, 0.6, "T1腰(遮蔽ワイプ#1)", "B2_occlusion_wipe1"),
    # --- B3 下から見上げて主役の顔へ到達 ---
    (4.40, (1.25, -0.65, 0.50), (0.05, -0.15, 1.40), 12, 15, 1.0, "H下から見上げ", "B3_low_arrival"),
    (4.95, (0.30, -0.95, 0.80), HERO_FACE, 34, 20, 0.8, "H顔(下から・到達)", "B3_low_arrival"),
    # --- B4 垂直スパイラル上昇→真上近く→落下 ---
    (5.35, (-0.60, -0.70, 1.95), (0.10, 0.00, 1.40), 52, 18, 1.0, "H頭部横を上昇", "B4_spiral_up"),
    (5.85, (-0.80, 0.15, 3.10), (0.20, 0.10, 0.50), 72, 16, 1.0, "H俯瞰(密度図)", "B4_overhead"),
    (6.35, (-1.45, 1.20, 2.20), (-0.50, 2.40, 1.20), 30, 15, 1.8, "O2頭上→観客席へ落下", "B4_whip_fall"),
    # --- B5 観客席回廊: 前景/中景/遠景の視差を最大化して水平に疾走 ---
    (6.85, (-1.55, 1.85, 1.30), (0.30, 2.70, 1.30), 10, 14, 1.3, "O2/観客席(視差)", "B5_corridor"),
    (7.25, (-0.55, 2.30, 1.15), (1.10, 2.95, 1.25), -8, 14, 1.0, "観客席回廊", "B5_corridor"),
    # --- 遮蔽ワイプ#2: C2 (暗色の背中) を半径0.41mで掠める (クリアランス~0.14m, ~0.3s) ---
    (7.65, (0.20, 2.54, 1.25), (0.30, 2.95, 1.30), -10, 15, 0.5, "C2背中(遮蔽ワイプ#2)", "B5_occlusion_wipe2"),
    (7.80, (0.43, 2.55, 1.25), (0.30, 2.95, 1.30), -10, 15, 0.5, "C2背中(遮蔽ワイプ#2)", "B5_occlusion_wipe2"),
    (7.95, (0.60, 2.65, 1.25), (0.30, 2.95, 1.30), -10, 15, 0.5, "C2背中(遮蔽ワイプ#2)", "B5_occlusion_wipe2"),
    # --- B6 外周を回って主役へ: 遠景の主役(再会)→最終プッシュ ---
    (8.75, (2.40, 0.25, 1.45), (0.30, -0.20, 1.55), -8, 20, 0.9, "遠景のH(横顔の再会)", "B6_reveal_return"),
    (9.40, (1.20, -1.05, 1.60), HERO_FACE, -3, 28, 0.8, "H顔へ接近", "B6_final_push"),
    (10.0, (0.27, -0.84, 1.64), HERO_FACE, 0, 35, 0.12, "H顔(正対・静止)", "B6_final_push"),
]


def hermite(P, T, s, ts, t):
    """非一様 Catmull-Rom. P: (n,d) T: 時刻 s: 接線係数"""
    n = len(T)
    i = int(np.clip(np.searchsorted(T, t, side="right") - 1, 0, n - 2))
    h = T[i + 1] - T[i]
    u = (t - T[i]) / h
    def tan(k):
        a, b = max(0, k - 1), min(n - 1, k + 1)
        return (P[b] - P[a]) / (T[b] - T[a]) * s[k] * h
    m0, m1 = tan(i), tan(i + 1)
    h00 = 2 * u ** 3 - 3 * u ** 2 + 1
    h10 = u ** 3 - 2 * u ** 2 + u
    h01 = -2 * u ** 3 + 3 * u ** 2
    h11 = u ** 3 - u ** 2
    return h00 * P[i] + h10 * m0 + h01 * P[i + 1] + h11 * m1


def main():
    T = np.array([w[0] for w in WAYPOINTS])
    P = np.array([list(w[1]) + list(w[2]) + [w[3], w[4]] for w in WAYPOINTS], float)
    S = np.array([w[5] for w in WAYPOINTS], float)
    names = [(w[6], w[7]) for w in WAYPOINTS]
    path = os.path.join(HERE, "..", "camera_keyframes.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["time_s", "frame", "x", "y", "z", "target_x", "target_y", "target_z", "roll_deg", "lens_mm", "subject", "beat"])
        n = int(round(10.0 / STEP))
        for k in range(n + 1):
            t = k * STEP
            v = hermite(P, T, S, None, t)
            idx = int(np.clip(np.searchsorted(T, t - 1e-9, side="left"), 0, len(T) - 1))
            sub, beat = names[idx]
            wr.writerow(["%.3f" % t, int(round(t * FPS))] + ["%.3f" % x for x in v[:6]] + ["%.1f" % v[6], "%.1f" % v[7], sub, beat])
    print("wrote", os.path.normpath(path))


if __name__ == "__main__":
    main()
