#!/usr/bin/env python3
"""
make_storyboard_sheet.py -- キーフレーム 10 枚をプロキシでレンダし、注釈つき絵コンテ画像 preview/storyboard_keyframes.png を作る。
  bpy の入った Python で実行:  python tools/make_storyboard_sheet.py   (pip install bpy 済みの環境)
  Blender 本体なら:  blender -b -P previs.py -- --stills 0,36,... --out /tmp/kf  のあと、PIL 部分だけ使う。
実写素材は使わない (プロキシ人体のみ)。
"""
import csv, os, subprocess, sys, tempfile
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
KEYS = [  # (sec, ラベル, 一言)
    (0.0, "K1 マクロ滑り出し", "前景=相手の手先 / 85%占有"),
    (1.5, "K2 腕の隙間", "主役の横顔が隙間に現れる"),
    (2.75, "K3 足元ダイブ", "ロール -15° / 低アングル"),
    (3.75, "K4 遮蔽ワイプ#1", "T1の腰が画面全体を覆う"),
    (4.95, "K5 下から到達", "顔を見上げ / ロール+35°"),
    (5.85, "K6 俯瞰", "z=3.1m ロール+72° 密度図"),
    (6.9, "K7 観客席回廊", "前景/中景/遠景の視差"),
    (7.8, "K8 遮蔽ワイプ#2", "暗色の背中をかすめる"),
    (8.75, "K9 横顔の再会", "遠景の主役 / 20→35mmへ伸長"),
    (10.0, "K10 正対・静止", "顔の縦比≈55% / ロール0°"),
]
pyexe = sys.executable
tmp = tempfile.mkdtemp()
frames = ",".join(str(int(round(k[0] * 24))) for k in KEYS)
subprocess.run([pyexe, os.path.join(ROOT, "previs.py"), "--stills", frames, "--out", os.path.join(tmp, "kf"), "--res", "640x360"], check=True)
rows = {int(r["frame"]): r for r in csv.DictReader(open(os.path.join(ROOT, "camera_keyframes.csv")))}
W, H, PAD, TXT = 640, 360, 8, 58
cols = 2
n = len(KEYS)
sheet = Image.new("RGB", (cols * (W + PAD) + PAD, (n + 1) // cols * (H + TXT + PAD) + PAD), (245, 245, 242))
font = ImageFont.truetype("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", 17) if os.path.exists("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc") else ImageFont.load_default()
d = ImageDraw.Draw(sheet)
for i, (sec, lab, memo) in enumerate(KEYS):
    fr = int(round(sec * 24))
    im = Image.open(os.path.join(tmp, "kf_%04d.png" % fr)).convert("RGB")
    x = PAD + (i % cols) * (W + PAD)
    y = PAD + (i // cols) * (H + TXT + PAD)
    sheet.paste(im, (x, y))
    dd = ImageDraw.Draw(sheet)
    # 16:9 の三分割ガイド
    for k in (1, 2):
        dd.line((x + W * k // 3, y, x + W * k // 3, y + H), fill=(255, 255, 255, 90), width=1)
        dd.line((x, y + H * k // 3, x + W, y + H * k // 3), fill=(255, 255, 255, 90), width=1)
    r = rows.get(fr) or min(rows.values(), key=lambda q: abs(int(q["frame"]) - fr))
    dd.text((x + 2, y + H + 2), "%s  t=%.2fs f%d" % (lab, sec, fr), fill=(20, 20, 20), font=font)
    dd.text((x + 2, y + H + 22), "%s | %smm roll%s°" % (memo, r["lens_mm"], r["roll_deg"]), fill=(60, 60, 60), font=font)
out = os.path.join(ROOT, "preview", "storyboard_keyframes.png")
sheet.save(out, optimize=True)
print("wrote", os.path.normpath(out))
