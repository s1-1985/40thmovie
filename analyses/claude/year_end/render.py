#!/usr/bin/env python3
"""年末動画の本編(曲の38秒〜3分40秒)を書き出す。

使い方: python3 render.py <素材> <manifest.csv> <selection.csv> <曲.mp3> <出力.mp4>
         [--blurred ぼかし済みフォルダ] [--lift lift.json] [--seconds 20]
selection.csv の decision=use の行を sequence の順に、1打点に1枚ずつ出す。
必要なもの: Pillow, numpy, opencv-python-headless, ffmpeg。
"""
import argparse, csv, json, subprocess, sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

W, H, FPS, START, END = 1920, 1080, 30, 38.0, 220.0


def grade(a, lift=0.0):
    """色かぶりと明暗を整える。lift(0〜1)は逆光で顔が暗い写真の暗部の持ち上げ量(lift.py が出す)。"""
    a = a.astype(np.float32)
    # 弱いホワイトバランス。芝の緑に引っ張られないよう無彩色に近い画素を基準にし、効きは半分にする
    mx, mn = a.max(2), a.min(2)
    gray = (mx - mn < .15 * mx) & (mx > 80) & (mx < 245)
    if gray.mean() > .02:
        m = a[gray].mean(0)
        a *= np.clip(1 + .5 * (m.mean() / m - 1), .98, 1.02)
    # 明暗の調整は輝度にだけかけ、RGBの比率(色相)は保つ。色ごとにかけると芝が黄色くなる
    lum = a.mean(2)
    lo, hi = np.percentile(lum, (0.6, 99.3))
    y = np.clip((lum - lo * .8) * (248 / max(hi - lo * .8, 120)) / 255, 0, 1)
    y = y ** np.clip(np.log(.47) / np.log(max(np.median(y), .05)), .8, 1.2)
    y = y + .144 * y * (1 - y) * (2 * y - 1)
    y = y + lift * y * (1 - y) ** 4
    x = a * (y / np.maximum(lum, 1))[..., None]
    g = x.mean(2, keepdims=True)
    return (np.clip(g + (x - g) * 1.07, 0, 1) * 255).astype(np.uint8)


def compose(path, lift=0.0):
    """1枚を 1920x1080 にする。写真は切らずに全体を見せ、余りは同じ写真のぼかしで埋める。"""
    rgb = np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))
    img = grade(rgb, lift)[:, :, ::-1].copy()
    ih, iw = img.shape[:2]
    k = min(W / iw, H / ih)
    fw, fh = min(W, round(iw * k)), min(H, round(ih * k))
    fg = cv2.resize(img, (fw, fh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    if W - fw <= 4 and H - fh <= 4:  # ほぼ16:9
        return cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_CUBIC)
    c = max(W / iw, H / ih)
    bg = cv2.resize(img, (max(W, round(iw * c)), max(H, round(ih * c))), interpolation=cv2.INTER_AREA)
    y, x = (bg.shape[0] - H) // 2, (bg.shape[1] - W) // 2
    bg = (cv2.GaussianBlur(bg[y:y + H, x:x + W], (0, 0), 28) * .55).astype(np.uint8)
    y, x = (H - fh) // 2, (W - fw) // 2
    bg[y:y + fh, x:x + fw] = fg
    return bg


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    for n in ("src", "manifest", "selection", "music", "out"):
        ap.add_argument(n, type=Path)
    ap.add_argument("--blurred", type=Path, help="同じファイル名のぼかし済み画像を優先する")
    ap.add_argument("--lift", type=Path, help="lift.py の出力(逆光の写真ごとの持ち上げ量)")
    ap.add_argument("--seconds", type=float, help="先頭の何秒だけ書き出すか(確認用)")
    a = ap.parse_args()
    lift = json.loads(a.lift.read_text()) if a.lift else {}

    names = {r["id"].zfill(4): r["filename"] for r in read_csv(a.manifest)}
    use = [r for r in read_csv(a.selection) if r["decision"].strip().lower() == "use"]
    use.sort(key=lambda r: (float(r["sequence"]), r["id"]))
    kicks = [float(r["time_sec"]) for r in read_csv(Path(__file__).with_name("beat.csv"))]
    kicks = [t for t in kicks if START <= t < END]
    if not use:
        sys.exit("decision=use の行が無い")
    ids = [r["id"].zfill(4) for r in use]
    unknown = [i for i in ids if i not in names]
    if unknown:
        sys.exit(f"manifest に無い番号: {unknown[:10]}")
    print(f"打点 {len(kicks)} / 写真 {len(ids)}")
    if len(ids) > len(kicks):
        sys.exit(f"写真が {len(ids) - len(kicks)} 枚多い。spare に回すこと")

    # 写真が足りない場合は、打点を均等に間引いて1枚を長く見せる
    starts = [kicks[i * len(kicks) // len(ids)] for i in range(len(ids))]
    starts[0] = START
    frames = [round((t - START) * FPS) for t in starts] + [round((END - START) * FPS)]
    total = round(min(a.seconds or END, END - START) * FPS)
    dur = total / FPS

    ff = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}",
         "-r", str(FPS), "-i", "-", "-ss", str(START), "-t", str(dur), "-i", str(a.music),
         "-c:v", "libx264", "-preset", "medium", "-crf", "19", "-pix_fmt", "yuv420p",
         "-c:a", "aac", "-b:a", "256k", "-shortest", str(a.out)], stdin=subprocess.PIPE)
    for k, pid in enumerate(ids):
        if frames[k] >= total:
            break
        path = a.src / names[pid]
        if a.blurred and (a.blurred / names[pid]).exists():
            path = a.blurred / names[pid]
        base = compose(path, lift.get(pid, 0.0))
        for f in range(min(frames[k + 1], total) - frames[k]):
            u = f / FPS
            z = 1 + .06 * np.exp(-u / .07) + .012 * u  # 打点で軽く寄る
            M = np.float32([[z, 0, (1 - z) * W / 2], [0, z, (1 - z) * H / 2]])
            ff.stdin.write(cv2.warpAffine(base, M, (W, H), borderMode=cv2.BORDER_REFLECT).tobytes())
    ff.stdin.close()
    if ff.wait():
        sys.exit("ffmpeg が失敗した")


if __name__ == "__main__":
    main()
