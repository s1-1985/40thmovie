#!/usr/bin/env python3
"""
check_path.py -- camera_keyframes.csv の幾何検証 (bpy 不要, numpy のみ)

検証項目 (quality_checks.md の合格条件と対応)
  Q1 貫通: カメラ位置と全障害物(人体カプセル/腕/地面)の最小距離
  Q2 速度/加速度: カメラ並進速度 [m/s]、加速度 [m/s^2]、角速度 [deg/s]、ロール変化率 [deg/s]
  Q3 主役の顔: 顔球の画面内占有(縦比)・画面内か・視線(顔→カメラ)角
  Q4 近接遮蔽: 16x9 グリッドのレイキャストで「1.5m以内の物体が画面を覆う割合」
  Q5 主役の可視: 主役ボディが画面に入る割合
  Q6 奥行き層: 画面内で 0-1m / 1-3m / 3-8m / 8m+ の各層に属するレイの割合 (視差の厚み)

使い方: python3 -I tools/check_path.py [--csv ../camera_keyframes.csv] [--report out.md] [--table]
"""
import argparse
import importlib.util
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("previs", os.path.join(HERE, "..", "previs.py"))
pv = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pv)

GX, GY = 32, 18


def capsule_to_spheres(a, b, r, step=None):
    a, b = np.array(a, float), np.array(b, float)
    L = np.linalg.norm(b - a)
    n = max(2, int(L / (step or max(r * 0.6, 0.05))) + 1)
    return [(a + (b - a) * i / (n - 1), r) for i in range(n)]


def build_spheres():
    S, ids = [], []
    for o in pv.obstacles():
        for c, r in capsule_to_spheres(o[1], o[2], o[3]):
            S.append(np.append(c, r))
            ids.append(o[4])
    return np.array(S), ids


def seg_dist(p, a, b):
    p, a, b = np.array(p, float), np.array(a, float), np.array(b, float)
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1)
    return np.linalg.norm(p - (a + t * ab))


def clearance(pos):
    best, who = 9e9, ""
    for o in pv.obstacles():
        d = seg_dist(pos, o[1], o[2]) - o[3]
        if d < best:
            best, who = d, o[4]
    best_g = pos[2]
    if best_g < best:
        best, who = best_g, "ground"
    return best, who


def rays_for(pos, tgt, roll, lens):
    r, u, f = pv.basis(pos, tgt, roll)
    hf, vf = pv.fov_deg(lens)
    th, tv = math.tan(math.radians(hf / 2)), math.tan(math.radians(vf / 2))
    xs = (np.arange(GX) + 0.5) / GX * 2 - 1
    ys = 1 - (np.arange(GY) + 0.5) / GY * 2
    X, Y = np.meshgrid(xs * th, ys * tv)
    d = (np.array(f)[None, None, :] + X[..., None] * np.array(r) + Y[..., None] * np.array(u)).reshape(-1, 3)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    return d


def cast(pos, dirs, S, ids):
    """各レイの最近ヒット距離と ID (球群)。ヒット無しは inf, ''。ground はz=0平面。"""
    o = np.array(pos)[None, :]
    c = S[:, :3][None, :, :]
    r = S[:, 3][None, :]
    oc = o[:, None, :] - c
    b = np.einsum("ijk,rk->rj", oc, dirs) if False else (dirs[:, None, :] * oc).sum(-1)
    cc = (oc * oc).sum(-1)[0][None, :] - r ** 2
    disc = b ** 2 - cc
    t = np.where(disc > 0, -b - np.sqrt(np.maximum(disc, 0)), np.inf)
    t = np.where(t > 0, t, np.inf)
    j = t.argmin(axis=1)
    tm = t[np.arange(len(dirs)), j]
    who = np.array([ids[k] if np.isfinite(v) else "" for k, v in zip(j, tm)])
    # 地面
    with np.errstate(divide="ignore", invalid="ignore"):
        tg = np.where(dirs[:, 2] < -1e-6, -pos[2] / dirs[:, 2], np.inf)
    tg = np.where(tg > 0, tg, np.inf)
    gm = tg < tm
    tm = np.where(gm, tg, tm)
    who = np.where(gm, "ground", who)
    return tm, who


def project_face(pos, tgt, roll, lens, center, fr):
    """顔球の画面位置 (正規化 -1..1) と縦サイズ比 (画面高さに対する顔の高さ)。"""
    r, u, f = pv.basis(pos, tgt, roll)
    v = np.array(center) - np.array(pos)
    z = float(np.dot(v, f))
    if z <= 0.01:
        return None
    x = float(np.dot(v, r)) / z
    y = float(np.dot(v, u)) / z
    hf, vf = pv.fov_deg(lens)
    tv = math.tan(math.radians(vf / 2))
    th = math.tan(math.radians(hf / 2))
    size = (pv.HERO_FACE_H / z) / (2 * tv)
    return x / th, y / tv, size, z


def analyse(csv_path):
    rows = pv.load_keyframes(csv_path)
    S, ids = build_spheres()
    hero_face = np.array(pv.hero_face_center())
    face_dir = np.array([*pv.LAYOUT["H"]["face"], 0.0])
    out = []
    prev = None
    for fr in range(0, pv.FRAMES + 1):
        s = pv.sample_camera(rows, fr)
        pos = np.array(s["pos"])
        rec = dict(fr=fr, t=fr / pv.FPS, pos=pos, tgt=np.array(s["tgt"]), roll=s["roll"], lens=s["lens"])
        cl, who = clearance(pos)
        rec["clear"], rec["clear_who"] = cl, who
        if prev is not None:
            rec["speed"] = float(np.linalg.norm(pos - prev["pos"]) * pv.FPS)
            rec["roll_rate"] = (s["roll"] - prev["roll"]) * pv.FPS
            f0 = prev["tgt"] - prev["pos"]
            f1 = rec["tgt"] - pos
            ang = math.degrees(math.acos(max(-1, min(1, np.dot(f0, f1) / np.linalg.norm(f0) / np.linalg.norm(f1)))))
            rec["ang_rate"] = ang * pv.FPS
        else:
            rec["speed"] = rec["roll_rate"] = rec["ang_rate"] = 0.0
        dirs = rays_for(pos, rec["tgt"], s["roll"], s["lens"])
        tm, w = cast(pos, dirs, S, ids)
        n = len(tm)
        rec["near15"] = float(np.mean((tm < 1.5) & ~np.array([x.startswith("H") for x in w])))
        rec["hero_cov"] = float(np.mean([x.startswith("H") for x in w]))
        far = np.where(np.isfinite(tm), tm, 99.0)
        rec["l0"] = float(np.mean(far < 1)); rec["l1"] = float(np.mean((far >= 1) & (far < 3)))
        rec["l2"] = float(np.mean((far >= 3) & (far < 8))); rec["l3"] = float(np.mean(far >= 8))
        pf = project_face(pos, rec["tgt"], s["roll"], s["lens"], hero_face, fr)
        if pf:
            x, y, size, z = pf
            rec["face_x"], rec["face_y"], rec["face_size"], rec["face_dist"] = x, y, size, z
            rec["face_in"] = abs(x) < 0.95 and abs(y) < 0.95
            vec = pos - hero_face
            rec["face_view_deg"] = math.degrees(math.acos(max(-1, min(1, np.dot(vec / np.linalg.norm(vec), face_dir)))))
        else:
            rec["face_in"] = False
            rec["face_size"] = 0.0
            rec["face_dist"] = float("nan")
            rec["face_view_deg"] = float("nan")
        out.append(rec)
        prev = rec
    # 加速度
    for i in range(2, len(out)):
        out[i]["acc"] = (out[i]["speed"] - out[i - 1]["speed"]) * pv.FPS
    out[0]["acc"] = out[1]["acc"] = 0.0
    return rows, out


def summarize(out):
    L = []
    clear = min(o["clear"] for o in out)
    worst = min(out, key=lambda o: o["clear"])
    sp = np.array([o["speed"] for o in out])
    L.append("min_clearance_m=%.3f (t=%.2fs vs %s)" % (clear, worst["t"], worst["clear_who"]))
    L.append("speed_m_s: mean=%.2f median=%.2f p90=%.2f max=%.2f min=%.2f" % (sp.mean(), np.median(sp), np.percentile(sp, 90), sp.max(), sp.min()))
    L.append("accel_max_m_s2=%.1f" % max(abs(o["acc"]) for o in out))
    L.append("roll_range_deg=[%.0f, %.0f]  roll_rate_max=%.0f deg/s" % (min(o["roll"] for o in out), max(o["roll"] for o in out), max(abs(o["roll_rate"]) for o in out)))
    L.append("lens_range_mm=[%.0f, %.0f]" % (min(o["lens"] for o in out), max(o["lens"] for o in out)))
    L.append("ang_rate_max_deg_s=%.0f (全体) / %.0f (遮蔽ワイプ外)" % (max(o["ang_rate"] for o in out), max([o["ang_rate"] for o in out if o["near15"] < 0.5] or [0])))
    L.append("z_range_m=[%.2f, %.2f]" % (min(o["pos"][2] for o in out), max(o["pos"][2] for o in out)))
    big = [o for o in out if o["face_in"] and o["face_size"] >= 0.30]
    L.append("hero_face_size>=30%%: %.2fs total (first t=%.2f)" % (len(big) / pv.FPS, big[0]["t"] if big else -1))
    fin = [o for o in out if o["t"] >= 9.2]
    L.append("final 0.8s face_size mean=%.2f face_in=%d/%d view_deg mean=%.0f" % (
        np.mean([o["face_size"] for o in fin]), sum(o["face_in"] for o in fin), len(fin), np.nanmean([o["face_view_deg"] for o in fin])))
    occ = [o for o in out if o["near15"] >= 0.7]
    L.append("full-occlusion frames (near<1.5m covers >=70%%): %d (%.2fs)" % (len(occ), len(occ) / pv.FPS))
    if occ:
        # 連続区間
        segs, s0, p = [], occ[0]["t"], occ[0]["t"]
        for o in occ[1:]:
            if o["t"] - p > 1.5 / pv.FPS:
                segs.append((s0, p)); s0 = o["t"]
            p = o["t"]
        segs.append((s0, p))
        L.append("  segments: " + ", ".join("%.2f-%.2fs" % s for s in segs))
    L.append("mean near<1.5m coverage=%.2f ; mean hero coverage=%.3f" % (np.mean([o["near15"] for o in out]), np.mean([o["hero_cov"] for o in out])))
    L.append("depth layers mean (0-1m,1-3m,3-8m,8m+) = %.2f %.2f %.2f %.2f" % tuple(np.mean([o[k] for o in out]) for k in ("l0", "l1", "l2", "l3")))
    return L


def table(out, step=6):
    h = "t_s | pos(x,y,z) | speed m/s | roll | lens | clear m (who) | near<1.5 | hero% | face% | in | view_deg"
    L = [h, "-" * len(h)]
    for o in out[::step]:
        vd = o["face_view_deg"]
        L.append("%4.2f | %5.2f %5.2f %5.2f | %5.2f | %4.0f | %3.0f | %5.2f %-5s | %4.2f | %4.1f | %4.1f | %s | %4.0f" % (
            o["t"], o["pos"][0], o["pos"][1], o["pos"][2], o["speed"], o["roll"], o["lens"], o["clear"], o["clear_who"][:5],
            o["near15"], o["hero_cov"] * 100, o["face_size"] * 100, "Y" if o["face_in"] else "-", -1 if math.isnan(vd) else vd))
    return L


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=os.path.join(HERE, "..", "camera_keyframes.csv"))
    ap.add_argument("--table", action="store_true")
    ap.add_argument("--report", default=None)
    a = ap.parse_args()
    rows, out = analyse(a.csv)
    lines = summarize(out)
    if a.table:
        lines += [""] + table(out)
    txt = "\n".join(lines)
    print(txt)
    if a.report:
        open(a.report, "w", encoding="utf-8").write(txt + "\n")
