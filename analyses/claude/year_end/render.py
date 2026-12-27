#!/usr/bin/env python3
"""年末動画の本編(曲の38秒〜3分40秒)を書き出す。

使い方: python3 render.py <素材> <manifest.csv> <selection.csv> <曲.mp3> <出力.mp4>
         [--blurred ぼかし済みフォルダ] [--seconds 20]
selection.csv の decision=use の行を sequence の順に、1打点に1枚ずつ出す。
必要なもの: Pillow, numpy, opencv-python-headless, ffmpeg。insightface があれば顔を避けて切り抜く。
"""
import argparse, csv, subprocess, sys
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


def face_finder():
    try:
        from insightface.app import FaceAnalysis
        app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection"], providers=["CPUExecutionProvider"])
        app.prepare(ctx_id=-1, det_size=(640, 640))
        return lambda bgr: [f.bbox for f in app.get(bgr)]
    except Exception as e:
        print(f"注意: 顔検出なしで切り抜く({type(e).__name__})。頭が切れていないか確認すること", file=sys.stderr)
        return lambda bgr: []


def grade(a):
    a = a.astype(np.float32)
    m = a.reshape(-1, 3).mean(0)
    a *= np.clip(m.mean() / m, 0.92, 1.09)  # 弱いホワイトバランス
    lo, hi = np.percentile(a.mean(2), (0.6, 99.3))
    x = np.clip((a - lo * .8) * (248 / max(hi - lo * .8, 120)) / 255, 0, 1)
    x = x ** np.clip(np.log(.47) / np.log(max(np.median(x.mean(2)), .05)), .8, 1.2)
    x = x + .144 * x * (1 - x) * (2 * x - 1)
    g = x.mean(2, keepdims=True)
    return (np.clip(g + (x - g) * 1.07, 0, 1) * 255).astype(np.uint8)


def compose(path, faces_of):
    """1枚を 1920x1080 にする。"""
    rgb = np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))
    if max(rgb.shape) > 2800:
        k = 2800 / max(rgb.shape)
        rgb = cv2.resize(rgb, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    img = grade(rgb)[:, :, ::-1].copy()
    ih, iw = img.shape[:2]
    faces = faces_of(img)
    if iw / ih < 1.15:  # 縦・正方形は全体を見せ、左右はぼかした背景
        bg = cv2.resize(img, (W, max(int(ih * W / iw), H)), interpolation=cv2.INTER_AREA)
        y = (bg.shape[0] - H) // 2
        bg = (cv2.GaussianBlur(bg[y:y + H], (0, 0), 28) * .55).astype(np.uint8)
        fg = cv2.resize(img, (int(iw * H / ih), H), interpolation=cv2.INTER_AREA)
        x = (W - fg.shape[1]) // 2
        bg[:, x:x + fg.shape[1]] = fg
        return bg
    w = min(iw, ih * W / H)
    h = w * H / W
    cx, cy = iw / 2, ih * .47
    if faces:
        big = max(faces, key=lambda b: b[2] - b[0])
        fh = big[3] - big[1]
        cx = (big[0] + big[2]) / 2
        top = min(b[1] for b in faces) - fh * .9
        cy = min(ih / 2, max(top, 0) + h / 2)
    x = min(max(cx - w / 2, 0), iw - w)
    y = min(max(cy - h / 2, 0), ih - h)
    M = np.float32([[W / w, 0, -x * W / w], [0, H / h, -y * H / h]])
    return cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_AREA if w > W else cv2.INTER_CUBIC)


def read_csv(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    ap = argparse.ArgumentParser()
    for n in ("src", "manifest", "selection", "music", "out"):
        ap.add_argument(n, type=Path)
    ap.add_argument("--blurred", type=Path, help="同じファイル名のぼかし済み画像を優先する")
    ap.add_argument("--seconds", type=float, help="先頭の何秒だけ書き出すか(確認用)")
    a = ap.parse_args()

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

    faces_of = face_finder()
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
        base = compose(path, faces_of)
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
