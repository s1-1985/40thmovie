#!/usr/bin/env python3
"""Pack the selected originals into small zip parts for transfer.

usage: pack.py <photo_dir> <manifest.csv> <selection.csv> <out_dir>

Copies only the rows marked use/spare. Each copy is rotated by EXIF, limited to
2560 px on the long side and named <id>.jpg. Originals are not modified.
"""
import csv, io, sys, zipfile
from pathlib import Path
from PIL import Image, ImageOps

LONG, QUALITY, PART = 2560, 88, 8 * 1024 * 1024


def rows(p):
    with open(p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    src, manifest, selection, out = map(Path, sys.argv[1:5])
    names = {r["id"].zfill(4): r["filename"] for r in rows(manifest)}
    ids = [r["id"].zfill(4) for r in rows(selection) if r["decision"] in ("use", "spare")]
    out.mkdir(parents=True, exist_ok=True)
    part, size, z, missing = 0, 0, None, []
    for i in ids:
        p = src / names.get(i, "")
        if not p.is_file():
            missing.append(i)
            continue
        im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        im.thumbnail((LONG, LONG), Image.LANCZOS)
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=QUALITY)
        data = buf.getvalue()
        if z is None or size + len(data) > PART:
            if z:
                z.close()
            part += 1
            size = 0
            z = zipfile.ZipFile(out / f"photos_{part:02d}.zip", "w", zipfile.ZIP_STORED)
        z.writestr(f"{i}.jpg", data)
        size += len(data) + 200
    if z:
        z.close()
    print(f"packed {len(ids) - len(missing)} of {len(ids)} into {part} zips; missing: {missing}")
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
