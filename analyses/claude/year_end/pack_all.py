#!/usr/bin/env python3
"""写真フォルダ全体を、受け渡し用の小さなZIPに詰める。元の写真は変更しない。

1回目(全写真の縮小版):
    python3 pack_all.py <写真フォルダ> <出力フォルダ>
    -> thumbs_NN.zip と manifest.csv (thumbs_01.zip の中にも入る)
2回目(選んだ写真の大きい版):
    python3 pack_all.py <写真フォルダ> <出力フォルダ> --pick <ids.txt> --manifest <manifest.csv>
    -> photos_NN.zip
"""
import argparse
import csv
import hashlib
import io
import sys
import zipfile
from pathlib import Path

from PIL import Image, ImageOps

try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
PART = 8 * 1024 * 1024


class Parts:
    def __init__(self, out, stem):
        self.out, self.stem, self.n, self.size, self.z = out, stem, 0, 0, None

    def add(self, name, data):
        if self.z is None or self.size + len(data) > PART:
            self.close()
            self.n += 1
            self.size = 0
            self.z = zipfile.ZipFile(self.out / f"{self.stem}_{self.n:02d}.zip", "w", zipfile.ZIP_STORED)
        self.z.writestr(name, data)
        self.size += len(data) + 200

    def close(self):
        if self.z:
            self.z.close()
            self.z = None


def shrink(path, long_side, quality):
    with Image.open(path) as src:
        taken = src.getexif().get_ifd(0x8769).get(36867, "") or src.getexif().get(306, "")
        im = ImageOps.exif_transpose(src).convert("RGB")
    w, h = im.size
    im.thumbnail((long_side, long_side), Image.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return buf.getvalue(), w, h, str(taken)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("src", type=Path)
    a.add_argument("out", type=Path)
    a.add_argument("--pick", type=Path)
    a.add_argument("--manifest", type=Path)
    x = a.parse_args()
    if not x.src.is_dir():
        sys.exit(f"写真フォルダがない: {x.src}")
    if x.out.resolve().is_relative_to(x.src.resolve()):
        sys.exit("出力先は写真フォルダの外にする")
    x.out.mkdir(parents=True, exist_ok=True)
    if any(x.out.glob("*.zip")):
        sys.exit("出力先に古いZIPがある。空のフォルダを指定する")
    bad = []

    if x.pick:
        if not x.manifest:
            sys.exit("--pick には --manifest が必要")
        with open(x.manifest, encoding="utf-8-sig") as f:
            paths = {r["id"]: r["path"] for r in csv.DictReader(f)}
        ids = x.pick.read_text().split()
        parts = Parts(x.out, "photos")
        for i in ids:
            try:
                parts.add(f"{i}.jpg", shrink(x.src / paths[i], 2560, 88)[0])
            except Exception as e:
                bad.append(f"{i}: {e}")
        parts.close()
        print(f"詰めた {len(ids) - len(bad)} / {len(ids)} ZIP {parts.n}")
    else:
        files = sorted(p for p in x.src.rglob("*") if p.is_file() and p.suffix.lower() in EXT)
        parts, seen, rows, dup = Parts(x.out, "thumbs"), set(), [], 0
        for p in files:
            rel = p.relative_to(x.src).as_posix()
            try:
                digest = hashlib.md5(p.read_bytes()).hexdigest()
                if digest in seen:
                    dup += 1
                    continue
                data, w, h, taken = shrink(p, 900, 74)
                seen.add(digest)
            except Exception as e:
                bad.append(f"{rel}: {e}")
                continue
            i = f"{len(rows) + 1:04d}"
            rows.append({"id": i, "path": rel, "width": w, "height": h, "taken": taken})
            parts.add(f"{i}.jpg", data)
        text = io.StringIO()
        writer = csv.DictWriter(text, ["id", "path", "width", "height", "taken"])
        writer.writeheader()
        writer.writerows(rows)
        (x.out / "manifest.csv").write_text(text.getvalue(), encoding="utf-8")
        parts.close()
        if parts.n:
            with zipfile.ZipFile(x.out / "thumbs_01.zip", "a", zipfile.ZIP_DEFLATED) as z:
                z.writestr("manifest.csv", text.getvalue())
        print(f"画像 {len(files)} 詰めた {len(rows)} 完全重複 {dup} 失敗 {len(bad)} ZIP {parts.n}")
    for b in bad:
        print("失敗:", b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
