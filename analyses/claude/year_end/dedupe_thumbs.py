#!/usr/bin/env python3
"""pack_all.py の縮小版ZIPから、連写などの似た写真を1枚に間引いて詰め直す。

使い方: python3 dedupe_thumbs.py <thumbs_*.zipのあるフォルダ> <manifest.csv> <空の出力フォルダ>
同じ行事フォルダ内で撮影順に見て、直前のまとまりと見た目が近い写真を同じ組にする。
組ごとに一番鮮明な1枚を残す。番号は変えない。出力は rep_NN.zip と groups.csv。
"""
import csv
import io
import sys
import zipfile
from datetime import datetime
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image

LONG, QUALITY, PART = 720, 72, 8 * 1024 * 1024
NEAR, GAP = 14, 20          # 64bitの見た目の差 / 撮影間隔(秒)


def when(text):
    try:
        return datetime.strptime(text, "%Y:%m:%d %H:%M:%S").timestamp()
    except ValueError:
        return None


def features(data):
    im = Image.open(io.BytesIO(data)).convert("L")
    small = np.asarray(im.resize((9, 8), Image.LANCZOS), np.int16)
    bits = (small[:, 1:] > small[:, :-1]).ravel()
    g = np.asarray(im.resize((450, round(450 * im.height / im.width))), np.float32)
    lap = 4 * g[1:-1, 1:-1] - g[:-2, 1:-1] - g[2:, 1:-1] - g[1:-1, :-2] - g[1:-1, 2:]
    return bits, float(lap.var())


def main(src, manifest, out):
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    if any(out.glob("*.zip")):
        sys.exit("出力先に古いZIPがある。空のフォルダを指定する")
    with open(manifest, encoding="utf-8-sig") as f:
        rows = {r["id"]: r for r in csv.DictReader(f)}
    where = {}
    for z in sorted(src.glob("thumbs_*.zip")):
        with zipfile.ZipFile(z) as f:
            for n in f.namelist():
                if n.endswith(".jpg"):
                    where[n[:-4]] = z
    missing = sorted(set(rows) - set(where))
    if missing:
        sys.exit(f"ZIPにない番号が {len(missing)} 件ある")
    info, opened = {}, {}
    for i, z in sorted(where.items(), key=lambda x: str(x[1])):
        if z not in opened:
            opened = {z: zipfile.ZipFile(z)}
        info[i] = features(opened[z].read(f"{i}.jpg"))

    def key(i):
        r = rows[i]
        return str(PurePosixPath(r["path"]).parent), when(r["taken"]) or 0, r["path"]

    groups, last = [], None
    for i in sorted(rows, key=key):
        folder, t, _ = key(i)
        if last and folder == last[0] and (not t or not last[1] or t - last[1] <= GAP) \
                and any((info[i][0] != info[j][0]).sum() <= NEAR for j in groups[-1][-4:]):
            groups[-1].append(i)
        else:
            groups.append([i])
        last = (folder, t)
    best = {max(g, key=lambda i: info[i][1]): g for g in groups}

    n, size, zout, cur, opened = 0, 0, None, None, None
    for i in sorted(best):
        if where[i] != cur:
            cur, opened = where[i], zipfile.ZipFile(where[i])
        im = Image.open(io.BytesIO(opened.read(f"{i}.jpg"))).convert("RGB")
        im.thumbnail((LONG, LONG), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=QUALITY)
        data = buf.getvalue()
        if zout is None or size + len(data) > PART:
            if zout:
                zout.close()
            n, size = n + 1, 0
            zout = zipfile.ZipFile(out / f"rep_{n:02d}.zip", "w", zipfile.ZIP_STORED)
        zout.writestr(f"{i}.jpg", data)
        size += len(data) + 200
    if zout:
        zout.close()
    with open(out / "groups.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "count", "members"])
        for i in sorted(best):
            w.writerow([i, len(best[i]), " ".join(best[i])])
    print(f"入力 {len(rows)} 残した {len(best)} ZIP {n}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
