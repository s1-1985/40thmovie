#!/usr/bin/env python3
"""selection.csv の並び順どおりに、写真を並べた絵コンテ画像を作る。
使い方: python3 storyboard.py <素材フォルダ> manifest.csv events.csv selection.csv <出力フォルダ>
beat.csv はこのファイルと同じ場所に置く。必要: Pillow"""
import csv, subprocess, sys
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageOps

CW, CH, LH, COLS, ROWS = 384, 288, 62, 5, 5


def read(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def font(size):
    try:
        path = subprocess.run(["fc-match", "-f", "%{file}", ":lang=ja"], capture_output=True, text=True).stdout
        return ImageFont.truetype(path, size)
    except OSError:
        print("日本語フォントが無い。行事名は表示されない")
        return ImageFont.load_default(size)


src, man, ev, sel, out = map(Path, sys.argv[1:6])
files = {r["id"]: r for r in read(man)}
events = {r["event_id"]: r for r in read(ev)}
beats = [float(r["time_sec"]) for r in read(Path(__file__).with_name("beat.csv"))]
use = sorted((r for r in read(sel) if r["decision"] == "use"), key=lambda r: int(r["sequence"]))
if len(use) > len(beats):
    sys.exit("写真が打点より多い")
out.mkdir(parents=True, exist_ok=True)
big, small = font(24), font(19)
per = COLS * ROWS
for page in range(0, len(use), per):
    sheet = Image.new("RGB", (CW * COLS, (CH + LH) * ROWS), "white")
    d = ImageDraw.Draw(sheet)
    for i, r in enumerate(use[page:page + per]):
        x, y = i % COLS * CW, i // COLS * (CH + LH)
        m = files[r["id"]]
        e = events[m["event_id"]]
        t = beats[int(r["sequence"]) - 1]
        d.text((x + 6, y + 4), f"{r['sequence']}  {int(t // 60)}:{t % 60:04.1f}  [{r['id']}]", font=big, fill="black")
        d.text((x + 6, y + 34), f"{e['date'][4:6]}/{e['date'][6:]} {e['name'].split('_FC')[0]}"[:19], font=small, fill="#b00")
        with Image.open(src / m["filename"]) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((CW - 8, CH - 4))
            sheet.paste(im, (x + (CW - im.width) // 2, y + LH + (CH - im.height) // 2))
    sheet.save(out / f"story_{page // per + 1:02d}.jpg", quality=85)
print(f"{len(use)}枚 -> {(len(use) + per - 1) // per}ページ")
