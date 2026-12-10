#!/usr/bin/env python3
"""deep_report.py -- deep_motion.py の出力 (deep/motion_*.csv) から集計表・イベント・図を作る。
  python3 -I tools/deep_report.py --dir deep
本編区間: 参考動画のエンドカード(静止)を除外 (A<70s, B<43s, C<52s)。"""
import argparse, csv, glob, json, os
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

BODY = {"A": 70.0, "B": 43.0, "C": 52.0}
REF = ["A", "B", "C"]


def load(d, n):
    r = list(csv.DictReader(open(os.path.join(d, f"motion_{n}.csv"))))
    D = {k: np.array([float(x[k]) if x[k] else np.nan for x in r]) for k in r[0]}
    if n in BODY:
        m = D["t"] < BODY[n]; D = {k: v[m] for k, v in D.items()}
    return D


def ego(D): return np.sqrt(D["trans"] ** 2 + (np.radians(D["rot"]) * 0.5) ** 2 + (D["zoom"] / 100 * 0.5) ** 2)


def runs(mask, t, minlen, gap=0.0):
    out, s = [], None
    for i, m in enumerate(mask):
        if m and s is None: s = i
        if s is not None and (not m or i == len(mask) - 1):
            e = i if not m else i + 1
            out.append([t[s], t[e - 1] + 0.1]); s = None
    merged = []
    for a, b in out:
        if merged and a - merged[-1][1] <= gap: merged[-1][1] = b
        else: merged.append([a, b])
    return [(a, b) for a, b in merged if b - a >= minlen]


def classify(D):
    """各フレームを 5 モードに分類: rest / roll(回転支配) / dolly(前進支配) / lateral(平行移動支配) / burst(ego>0.3)"""
    k = np.ones(10) / 10  # 1秒の移動平均で分類のちらつきを抑える
    e = np.convolve(np.nan_to_num(ego(D)), k, "same"); z = np.convolve(np.nan_to_num(D["zoom"]), k, "same"); r = np.convolve(np.nan_to_num(D["rot"]), k, "same"); tr = np.convolve(np.nan_to_num(D["trans"]), k, "same")
    mode = np.empty(len(e), object)
    for i in range(len(e)):
        if e[i] > 0.30: mode[i] = "burst"
        elif e[i] < 0.06: mode[i] = "rest"
        else:
            c = {"dolly": abs(z[i]) / 100 * 0.5, "roll": abs(np.radians(r[i])) * 0.5, "lateral": tr[i]}
            mode[i] = max(c, key=c.get)
    return mode


def summarize(D):
    t = D["t"]; e = ego(D); ok = ~np.isnan(e); z = np.nan_to_num(D["zoom"]); r = np.nan_to_num(D["rot"])
    mode = classify(D)
    seglens = []; cur = mode[0]; n = 1
    for m in mode[1:]:
        if m == cur: n += 1
        else: seglens.append(n * 0.1); cur = m; n = 1
    cum = np.cumsum(r) * 0.1; w = 50
    w = min(w, len(cum) - 1)
    net5 = max((abs(cum[i + w] - cum[i]) for i in range(0, max(1, len(cum) - w), 5)), default=float("nan"))
    cov = runs(D["cover"] > 0.35, t, 0.3, gap=1.0)
    return {
        "dur_s": round(float(t[-1]), 1),
        "ego_p10": round(float(np.nanpercentile(e[ok], 10)), 3), "ego_p50": round(float(np.nanpercentile(e[ok], 50)), 3), "ego_p90": round(float(np.nanpercentile(e[ok], 90)), 3),
        "ego_p90_over_p10": round(float(np.nanpercentile(e[ok], 90) / max(np.nanpercentile(e[ok], 10), 1e-3)), 1),
        "abs_rot_med_deg_s": round(float(np.nanmedian(abs(r))), 1), "abs_rot_p90_deg_s": round(float(np.nanpercentile(abs(r), 90)), 1),
        "net_rot_5s_max_deg": round(float(net5), 0),
        "zoom_med_pct_s": round(float(np.nanmedian(z)), 1), "zoom_p90_pct_s": round(float(np.nanpercentile(z, 90)), 0),
        "forward_share": round(float(np.mean(z > 10)), 2), "backward_share": round(float(np.mean(z < -10)), 2),
        "disc_per_min": round(float(np.sum(D["disc"] > 0.3) / (t[-1] / 60)), 1),
        "wipes_per_min": round(len(cov) / (t[-1] / 60), 1), "wipe_events": [(round(a, 1), round(b, 1)) for a, b in cov],
        "mode_share": {k: round(float(np.mean(mode == k)), 2) for k in ["rest", "dolly", "roll", "lateral", "burst"]},
        "mode_seg_median_s": round(float(np.median(seglens)), 1) if seglens else None,
    }


def agg_half_second(D):
    t = D["t"]; out = []
    for s in np.arange(0, t[-1], 0.5):
        m = (t >= s) & (t < s + 0.5)
        if m.sum() == 0: continue
        out.append((s, np.nanmedian(ego(D)[m]), np.nanmedian(D["zoom"][m]), np.nanmedian(D["rot"][m]), np.nanmedian(D["trans"][m]), np.nanmax(D["cover"][m])))
    return out


def plots(data, outdir):
    fig, axes = plt.subplots(4, 1, figsize=(11, 9), sharex=False)
    for ax, key, ttl in zip(axes, ["ego", "zoom", "rot", "cover"], ["ego speed (screen diag/s)", "zoom rate (%/s, + = forward)", "image rotation (deg/s)", "dark cover fraction (wipe)"]):
        for n, c in zip(REF, ["#d1495b", "#00798c", "#edae49"]):
            D = data[n]; y = ego(D) if key == "ego" else D[key]
            ax.plot(D["t"], np.convolve(np.nan_to_num(y), np.ones(3) / 3, "same"), lw=0.9, color=c, label=n)
        ax.set_ylabel(ttl, fontsize=8); ax.grid(alpha=0.25)
    axes[0].legend(ncol=3, fontsize=8); axes[-1].set_xlabel("time [s] (end card removed)")
    fig.suptitle("Reference videos A/B/C: camera motion measured by dense optical flow", fontsize=10); fig.tight_layout()
    fig.savefig(os.path.join(outdir, "ref_motion_timeseries.svg")); plt.close(fig)
    names = ["A", "B", "C", "CLAUDE_PREVIS", "M1", "M3", "M4", "M6", "M7", "PX_PASS", "HF_GROK"]
    names = [n for n in names if n in data]
    S = {n: summarize(data[n]) for n in names}
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6))
    for ax, (k, ttl) in zip(axes, [("zoom_med_pct_s", "median forward zoom (%/s)"), ("backward_share", "share of time moving backward"), ("abs_rot_p90_deg_s", "p90 |rotation| (deg/s)"), ("ego_p10", "ego p10 (never-rest level)")]):
        cols = ["#2a9d8f" if n in REF else ("#e76f51" if n.startswith("M") or n == "CLAUDE_PREVIS" else "#8d99ae") for n in names]
        ax.bar(range(len(names)), [S[n][k] for n in names], color=cols); ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=60, fontsize=7); ax.set_title(ttl, fontsize=8)
    fig.suptitle("green = reference, orange = Muse / Claude previs, grey = photo pipeline", fontsize=9); fig.tight_layout()
    fig.savefig(os.path.join(outdir, "ref_vs_previs_metrics.svg")); plt.close(fig)
    return S


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="deep"); a = ap.parse_args()
    names = [os.path.basename(p)[7:-4] for p in sorted(glob.glob(os.path.join(a.dir, "motion_*.csv")))]
    data = {n: load(a.dir, n) for n in names}
    S = plots(data, a.dir)
    json.dump({n: summarize(data[n]) for n in names}, open(os.path.join(a.dir, "summary.json"), "w"), ensure_ascii=False, indent=1)
    with open(os.path.join(a.dir, "reference_motion_0p5s.csv"), "w") as f:
        f.write("video,t_s,ego,zoom_pct_s,rot_deg_s,trans_diag_s,cover_max\n")
        for n in REF:
            for r in agg_half_second(data[n]): f.write(f"{n},{r[0]:.1f}," + ",".join(f"{x:.3f}" for x in r[1:]) + "\n")
    print(json.dumps({n: S[n] for n in S}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
