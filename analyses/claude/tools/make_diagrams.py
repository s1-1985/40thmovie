#!/usr/bin/env python3
"""
make_diagrams.py -- camera_keyframes.csv と previs.LAYOUT から SVG 図を生成 (numpy のみ)
出力: ../diagrams/layout_topview.svg, camera_path_topview.svg, camera_path_side.svg, timeline_curves.svg
CSV を更新したら  python3 -I tools/make_diagrams.py  で図も更新する。
"""
import importlib.util
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "diagrams")
os.makedirs(OUT, exist_ok=True)


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, rel))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


pv = _load("previs", "../previs.py")
ck = _load("check_path", "check_path.py")
rows, rec = ck.analyse(os.path.join(HERE, "..", "camera_keyframes.csv"))

FONT = "font-family=\"Noto Sans CJK JP, Hiragino Sans, Meiryo, sans-serif\""
KIT = {"stripe": "#f2c400", "stripe_b": "#f2c400", "dark": "#2b3042", "red": "#c44a3a", "white": "#d8d8d8", "black": "#111111"}
BEAT_COL = ["#e8eef9", "#fff3d6"]


def svg_open(w, h, title):
    return ['<svg xmlns="http://www.w3.org/2000/svg" width="%d" height="%d" viewBox="0 0 %d %d" %s>' % (w, h, w, h, FONT),
            "<title>%s</title>" % title, '<rect width="100%" height="100%" fill="#fbfbfa"/>']


def speed_color(v):
    # 0..5 m/s : 青(遅) -> 橙 -> 濃赤(速)  (色覚多様性に配慮し明度も変化)
    t = max(0.0, min(1.0, v / 5.0))
    stops = [(0.0, (44, 99, 168)), (0.5, (240, 170, 40)), (1.0, (150, 20, 30))]
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if t <= b:
            u = (t - a) / (b - a)
            c = [int(ca[i] + (cb[i] - ca[i]) * u) for i in range(3)]
            return "#%02x%02x%02x" % tuple(c)
    return "#961e1e"


class Top:
    def __init__(self, x0, x1, y0, y1, scale=100, pad=50):
        self.x0, self.x1, self.y0, self.y1, self.s, self.p = x0, x1, y0, y1, scale, pad
        self.w = int((x1 - x0) * scale + 2 * pad)
        self.h = int((y1 - y0) * scale + 2 * pad + 40)

    def X(self, x):
        return self.p + (x - self.x0) * self.s

    def Y(self, y):  # +Y を上へ
        return self.p + 20 + (self.y1 - y) * self.s


def draw_layout(t, L):
    # グリッド 1m
    for gx in range(int(math.ceil(t.x0)), int(t.x1) + 1):
        L.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#e3e3e0" stroke-width="1"/>' % (t.X(gx), t.Y(t.y0), t.X(gx), t.Y(t.y1)))
        L.append('<text x="%.1f" y="%.1f" font-size="10" fill="#888" text-anchor="middle">%d</text>' % (t.X(gx), t.Y(t.y0) + 14, gx))
    for gy in range(int(math.ceil(t.y0)), int(t.y1) + 1):
        L.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#e3e3e0" stroke-width="1"/>' % (t.X(t.x0), t.Y(gy), t.X(t.x1), t.Y(gy)))
        L.append('<text x="%.1f" y="%.1f" font-size="10" fill="#888" text-anchor="end">%d</text>' % (t.X(t.x0) - 4, t.Y(gy) + 3, gy))
    # 主役からの距離リング
    for r in (1, 2, 3):
        L.append('<circle cx="%.1f" cy="%.1f" r="%.1f" fill="none" stroke="#b9c3d6" stroke-dasharray="3 4"/>' % (t.X(0), t.Y(0), r * t.s))
        L.append('<text x="%.1f" y="%.1f" font-size="9" fill="#7a88a6">%dm</text>' % (t.X(0) + r * t.s * 0.71 + 2, t.Y(0) - r * t.s * 0.71, r))
    # 人物
    everyone = list(pv.LAYOUT.items()) + [(m["id"], m) for m in pv.MOBS]
    for pid, p in everyone:
        x, y = p["feet"]
        col = KIT.get(p["kit"], "#888")
        L.append('<circle cx="%.1f" cy="%.1f" r="%.1f" fill="%s" stroke="#222" stroke-width="1.2" opacity="0.95"/>' % (t.X(x), t.Y(y), p["r"] * t.s, col))
        fx, fy = p["face"]
        L.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#111" stroke-width="2.2"/>' % (t.X(x), t.Y(y), t.X(x + fx * 0.45), t.Y(y + fy * 0.45)))
        for a, b in p["arms"]:
            L.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="5" stroke-linecap="round" opacity="0.85"/><line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#222" stroke-width="1" stroke-linecap="round"/>'
                     % (t.X(a[0]), t.Y(a[1]), t.X(b[0]), t.Y(b[1]), col, t.X(a[0]), t.Y(a[1]), t.X(b[0]), t.Y(b[1])))
        lab = pid
        if pid in t.show_ids:
            L.append('<text x="%.1f" y="%.1f" font-size="11" font-weight="700" fill="#111" text-anchor="middle" stroke="#fff" stroke-width="3" paint-order="stroke">%s</text>' % (t.X(x), t.Y(y) - p["r"] * t.s - 5, lab))


def layout_svg():
    t = Top(-3.6, 4.6, -3.0, 4.4, 100, 50)
    t.show_ids = set(pv.LAYOUT.keys())
    L = svg_open(t.w, t.h, "空間配置図 (上面図)")
    L.append('<text x="14" y="20" font-size="14" font-weight="700" fill="#222">空間配置図 (上面, メートル / Z-up / 主役の足元=原点)</text>')
    draw_layout(t, L)
    # 観客席方向
    L.append('<text x="%.1f" y="%.1f" font-size="11" fill="#555" text-anchor="middle">▲ +Y: 観客席 (y=9.5〜15m の弧、段差つき。この図の外)</text>' % (t.X(0.5), t.Y(t.y1) + 6))
    # 凡例
    lx, ly = t.X(t.x0) + 6, t.Y(t.y0) - 6
    L.append('<text x="%.1f" y="%.1f" font-size="10" fill="#333">黄黒=縞の衣装 / 暗色・赤・白=相手/第三者 / 線=向き / 太線=腕 / 点線=主役からの距離</text>' % (lx, ly + 28))
    L.append("</svg>")
    open(os.path.join(OUT, "layout_topview.svg"), "w", encoding="utf-8").write("\n".join(L))


def path_svg():
    t = Top(-3.6, 4.6, -3.0, 4.4, 100, 50)
    t.show_ids = {"H", "O1", "O2", "T1", "T2", "C2"}
    L = svg_open(t.w, t.h, "カメラ軌道 上面図")
    L.append('<text x="14" y="20" font-size="14" font-weight="700" fill="#222">カメラ軌道 (上面) — 色=並進速度 m/s、数字=秒、細線=注視方向</text>')
    draw_layout(t, L)
    # 軌道 (速度で色分け)
    for a, b in zip(rec[:-1], rec[1:]):
        L.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="3.4" stroke-linecap="round"/>' % (t.X(a["pos"][0]), t.Y(a["pos"][1]), t.X(b["pos"][0]), t.Y(b["pos"][1]), speed_color(b["speed"])))
    # 注視線 (0.5s ごと)
    for o in rec[::12]:
        d = o["tgt"] - o["pos"]
        n = math.hypot(d[0], d[1])
        if n < 1e-6:
            continue
        L_len = min(0.55, n)
        L.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="#444" stroke-width="1" opacity="0.7"/>' % (t.X(o["pos"][0]), t.Y(o["pos"][1]), t.X(o["pos"][0] + d[0] / n * L_len), t.Y(o["pos"][1] + d[1] / n * L_len)))
    # 時刻ラベル
    for o in rec[::12]:
        L.append('<circle cx="%.1f" cy="%.1f" r="3.2" fill="#fff" stroke="#111"/>' % (t.X(o["pos"][0]), t.Y(o["pos"][1])))
        L.append('<text x="%.1f" y="%.1f" font-size="10" font-weight="700" fill="#111" stroke="#fff" stroke-width="2.5" paint-order="stroke">%g</text>' % (t.X(o["pos"][0]) + 5, t.Y(o["pos"][1]) - 5, o["t"]))
    # 特記
    def mark(tsec, text, dx=8, dy=-14):
        o = rec[int(round(tsec * pv.FPS))]
        L.append('<text x="%.1f" y="%.1f" font-size="11" font-weight="700" fill="#b02a00" stroke="#fff" stroke-width="3" paint-order="stroke">%s</text>' % (t.X(o["pos"][0]) + dx, t.Y(o["pos"][1]) + dy, text))
    mark(0.0, "START(前景マクロ)", -20, 22)
    mark(3.75, "遮蔽ワイプ#1", 8, 18)
    mark(7.8, "遮蔽ワイプ#2", -30, 20)
    mark(10.0, "END(顔・正対)", 8, 20)
    mark(5.85, "頂点 z=3.1m", 8, -6)
    # 速度凡例
    lx, ly = t.X(t.x1) - 170, t.Y(t.y0) - 6
    for i in range(6):
        L.append('<rect x="%.1f" y="%.1f" width="26" height="9" fill="%s"/>' % (lx + i * 26, ly - 8, speed_color(i)))
        L.append('<text x="%.1f" y="%.1f" font-size="9" fill="#333">%d</text>' % (lx + i * 26 + 9, ly + 14, i))
    L.append('<text x="%.1f" y="%.1f" font-size="9" fill="#333">m/s</text>' % (lx + 160, ly + 14))
    L.append("</svg>")
    open(os.path.join(OUT, "camera_path_topview.svg"), "w", encoding="utf-8").write("\n".join(L))


def side_svg():
    W, H = 900, 520
    L = svg_open(W, H, "カメラ軌道 側面図")
    L.append('<text x="14" y="20" font-size="14" font-weight="700" fill="#222">カメラ軌道 側面 (左: X–Z 正面から / 右: Y–Z 側面から)  色=速度</text>')
    panels = [("X–Z (正面から見る)", 0, 0, 4.6, -3.6), ("Y–Z (+X側から見る)", 1, 1, 4.4, -3.0)]
    s = 70
    for title, idx, col_i, hi, lo in panels:
        ox = 50 + col_i * 440
        oy = 460
        L.append('<text x="%d" y="38" font-size="12" font-weight="700" fill="#333">%s</text>' % (ox, title))
        L.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#8a8" stroke-width="2"/>' % (ox, oy, ox + (hi - lo) * s * 0.5 + 340, oy))
        for z in range(0, 4):
            L.append('<line x1="%d" y1="%d" x2="%d" y2="%d" stroke="#e3e3e0"/><text x="%d" y="%d" font-size="9" fill="#888" text-anchor="end">z=%d</text>' % (ox, oy - z * s, ox + 360, oy - z * s, ox - 4, oy - z * s + 3, z))
        def PX(v):
            return ox + (v - lo) / (hi - lo) * 360
        def PY(z):
            return oy - z * s
        # 人物シルエット (主役=黄黒)
        for pid, p in list(pv.LAYOUT.items()):
            v = p["feet"][idx]
            L.append('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" rx="6" fill="%s" stroke="#222" opacity="0.8"/>' % (PX(v - p["r"]), PY(p["h"]), 2 * p["r"] / (hi - lo) * 360, p["h"] * s, KIT.get(p["kit"], "#888")))
            L.append('<text x="%.1f" y="%.1f" font-size="9" fill="#111" text-anchor="middle">%s</text>' % (PX(v), PY(0) + 12, pid))
        for a, b in zip(rec[:-1], rec[1:]):
            L.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" stroke="%s" stroke-width="3" stroke-linecap="round"/>' % (PX(a["pos"][idx]), PY(a["pos"][2]), PX(b["pos"][idx]), PY(b["pos"][2]), speed_color(b["speed"])))
        for o in rec[::12]:
            L.append('<circle cx="%.1f" cy="%.1f" r="2.6" fill="#fff" stroke="#111"/><text x="%.1f" y="%.1f" font-size="9" font-weight="700" fill="#111" stroke="#fff" stroke-width="2.5" paint-order="stroke">%g</text>' % (PX(o["pos"][idx]), PY(o["pos"][2]), PX(o["pos"][idx]) + 4, PY(o["pos"][2]) - 4, o["t"]))
    L.append("</svg>")
    open(os.path.join(OUT, "camera_path_side.svg"), "w", encoding="utf-8").write("\n".join(L))


BEATS = [(0.0, 1.5, "B0 マクロ滑り出し"), (1.5, 2.6, "B1 腕の隙間"), (2.6, 4.0, "B2 足元ダイブ+遮蔽#1"), (4.0, 5.0, "B3 下から到達"),
         (5.0, 6.35, "B4 上昇→俯瞰"), (6.35, 7.55, "B5 回廊"), (7.55, 8.0, "遮蔽#2"), (8.0, 10.0, "B6 再会→最終プッシュ")]


def curves_svg():
    W = 980
    panels = [
        ("並進速度 [m/s]", lambda o: o["speed"], (0, 6), "#c05a00"),
        ("カメラ高さ z [m]", lambda o: o["pos"][2], (0, 3.5), "#2c63a8"),
        ("ロール [deg]", lambda o: o["roll"], (-60, 90), "#6a3d9a"),
        ("焦点距離 [mm]", lambda o: o["lens"], (10, 40), "#1b7a5a"),
        ("主役の顔の画面占有 (縦比%, 画面内のみ)", lambda o: (o["face_size"] * 100 if o["face_in"] and o["face_size"] < 1.0 else 0), (0, 60), "#b0224a"),
        ("近接遮蔽率 (1.5m以内の物体が覆う割合)", lambda o: o["near15"], (0, 1), "#333333"),
    ]
    ph, top, left, right = 92, 46, 70, 20
    H = top + len(panels) * ph + 30
    L = svg_open(W, H, "時間曲線")
    L.append('<text x="14" y="20" font-size="14" font-weight="700" fill="#222">10秒の時間曲線 (24fps, 240f) — 上段ラベル=ビート</text>')
    pw = W - left - right
    def PX(t):
        return left + t / 10.0 * pw
    for i, (a, b, name) in enumerate(BEATS):
        L.append('<rect x="%.1f" y="%d" width="%.1f" height="%d" fill="%s"/>' % (PX(a), top - 14, PX(b) - PX(a), len(panels) * ph + 14, BEAT_COL[i % 2]))
        L.append('<text x="%.1f" y="%d" font-size="9" fill="#445" text-anchor="middle">%s</text>' % ((PX(a) + PX(b)) / 2, top - 3, name))
    for k, (title, fn, (lo, hi), col) in enumerate(panels):
        y0 = top + k * ph + 8
        h = ph - 22
        def PY(v):
            return y0 + h - (v - lo) / (hi - lo) * h
        L.append('<text x="%d" y="%.1f" font-size="10" fill="#333">%s</text>' % (left, y0 - 1, title))
        L.append('<rect x="%d" y="%.1f" width="%d" height="%.1f" fill="none" stroke="#bbb"/>' % (left, y0, pw, h))
        pts = " ".join("%.1f,%.1f" % (PX(o["t"]), PY(max(lo, min(hi, fn(o))))) for o in rec)
        L.append('<polyline points="%s" fill="none" stroke="%s" stroke-width="1.8"/>' % (pts, col))
        for v in (lo, (lo + hi) / 2, hi):
            L.append('<text x="%d" y="%.1f" font-size="9" fill="#777" text-anchor="end">%g</text>' % (left - 4, PY(v) + 3, v))
    for sec in range(0, 11):
        L.append('<text x="%.1f" y="%d" font-size="10" fill="#555" text-anchor="middle">%ds</text>' % (PX(sec), top + len(panels) * ph + 14, sec))
    L.append("</svg>")
    open(os.path.join(OUT, "timeline_curves.svg"), "w", encoding="utf-8").write("\n".join(L))


if __name__ == "__main__":
    layout_svg()
    path_svg()
    side_svg()
    curves_svg()
    print("diagrams ->", os.path.normpath(OUT))
