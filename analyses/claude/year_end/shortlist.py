#!/usr/bin/env python3
"""年末動画: 全素材を計測し、似た連写を間引いて候補の一覧画像を作る。

使い方: python3 shortlist.py <年末動画のローカルコピー> <出力先> [--target 600]
元のファイルは読むだけで、変更も削除もしない。必要なもの: Pillow, numpy(動画は ffmpeg/ffprobe)。
"""
import argparse, csv, hashlib, io, json, random, re, subprocess, sys, unicodedata
from collections import Counter, defaultdict
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

try:  # HEIC は任意
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

PHOTO = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif"}
VIDEO = {".mp4", ".mov", ".m4v", ".3gp", ".avi"}
# オーナー指定: ファイル名に行事名が無い写真の、日付ごとの行事名
OWNER_EVENTS = {"20260505": "サッカーフェス", "20261213": "クリスマス会"}
FIELDS = ["id", "filename", "event_id", "captured_at", "media_type", "duration_sec", "width",
          "height", "sharpness", "duplicate_group", "contact_sheet_id", "candidate", "note"]


def event_of(name):
    """ファイル名 → (行事の日付, 行事名)。行事名が無いカメラ名は ('YYYYMMDD', '')。"""
    stem = unicodedata.normalize("NFKC", Path(name).stem)
    if re.match(r"IMG_\d", stem, re.I):  # オーナー指定: IMG_ の名前はすべて5月のフェス
        return "20260505", ""
    m = re.match(r"(20\d{6})_(\d{6})(.*)$", stem)
    day, rest = (m.group(1), m.group(3)) if m else ("", stem)
    rest = re.sub(r"(_\d{1,4}| ?\(\d+\)|~\d+)+$", "", rest).strip(" _-")
    d = re.match(r"(20\d\d)[_.\-]?(\d{1,2})[_.\-]?(\d{1,2})", rest)
    if d:
        day = "%s%02d%02d" % (d.group(1), int(d.group(2)), int(d.group(3)))
        rest = re.sub(r"^[\d_.,\-]+", "", rest[d.end():]).strip()
    if not m and not d:
        rest = ""
    return day, rest


def captured_of(name, img):
    if img is not None:
        try:
            v = img.getexif().get_ifd(0x8769).get(36867)
            if v:
                return datetime.strptime(str(v)[:19], "%Y:%m:%d %H:%M:%S").isoformat()
        except Exception:
            pass
    m = re.match(r"(20\d{6})_(\d{6})", name)
    if m:
        try:  # LINE 保存分は登録時刻の場合がある
            return datetime.strptime(m.group(1) + m.group(2), "%Y%m%d%H%M%S").isoformat()
        except ValueError:
            pass
    return ""


def dct_hash(gray):
    a = np.asarray(gray.resize((32, 32), Image.LANCZOS), np.float32)
    k = np.arange(32)
    c = np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / 64)
    low = (c @ a @ c.T)[:8, :8].ravel()
    return low > np.median(low[1:])


def sharpness(gray):
    """ボケた背景に引きずられないよう、鮮明な区画の上位2つを使う。"""
    g = gray.copy()
    g.thumbnail((1024, 1024), Image.LANCZOS)
    a = np.asarray(g, np.float32)
    lap = a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:] - 4 * a[1:-1, 1:-1]
    tiles = [t.var() for row in np.array_split(lap, 4) for t in np.array_split(row, 4, 1)]
    return float(np.mean(sorted(tiles)[-2:]))


def video_frame(path):
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                              "-of", "csv=p=0", str(path)], capture_output=True, text=True, timeout=60)
        dur = float(out.stdout.strip())
        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(dur / 2), "-i", str(path),
                              "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-"],
                             capture_output=True, timeout=120).stdout
        return dur, Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        return 0.0, None


def measure(job):
    pid, path, thumbs = job
    path = Path(path)
    r = dict.fromkeys(FIELDS, "")
    r.update(id=pid, filename=path.name, candidate=0, duration_sec=0)
    r["media_type"] = "video" if path.suffix.lower() in VIDEO else "photo"
    try:
        if r["media_type"] == "video":
            dur, img = video_frame(path)
            r["duration_sec"] = round(dur, 2)
            if img is None:
                raise ValueError("動画を読めない")
            r["captured_at"] = captured_of(path.name, None)
        else:
            src = Image.open(path)
            r["captured_at"] = captured_of(path.name, src)
            img = ImageOps.exif_transpose(src).convert("RGB")
        r["width"], r["height"] = img.size
        gray = img.convert("L")
        r["sharpness"] = round(sharpness(gray), 1)
        small = img.copy()
        small.thumbnail((472, 312), Image.LANCZOS)
        small.save(Path(thumbs) / f"{pid}.jpg", quality=85)
        hist = np.histogramdd(np.asarray(small).reshape(-1, 3), bins=4, range=[(0, 256)] * 3)[0].ravel()
        r["_hash"] = dct_hash(gray)
        r["_hist"] = hist / hist.sum()
        r["_md5"] = hashlib.md5(path.read_bytes()).hexdigest()
    except Exception as e:
        r["note"] = f"unreadable: {type(e).__name__}"
    return r


def load_ids(src):
    """_index.csv があればその番号を使う(Muse の一覧画像と番号を揃えるため)。"""
    f = src / "_index.csv"
    if not f.exists():
        return {}
    rows = list(csv.DictReader(f.open(encoding="utf-8-sig")))
    if not rows:
        return {}
    num = next((k for k in rows[0] if "番号" in k or k.lower() == "id"), None)
    name = next((k for k in rows[0] if "ファイル名" in k or k.lower() == "filename"), None)
    if not num or not name:
        sys.exit(f"_index.csv の列名を読めない: {list(rows[0])}")
    return {unicodedata.normalize("NFC", r[name]): r[num].strip().zfill(4) for r in rows}


def quality(r):
    return r["sharpness"] * min(1.0, (r["width"] * r["height"]) / 2.0e6) ** 0.5


def norm(t):
    return re.sub(r"\s", "", unicodedata.normalize("NFKC", t))


def load_overrides(path):
    """オーナー指定の振り分け。列: id, date, name, action(move か exclude)。個人名を含むので素材側に置く。"""
    if not path or not path.exists():
        return {}
    rows = csv.DictReader(path.open(encoding="utf-8-sig"))
    return {r["id"].strip().zfill(4): r for r in rows if r["id"].strip()}


def target_of(rule, named):
    """日付と行事名(部分一致)から、振り分け先をちょうど1つ特定する。"""
    day, want = rule["date"].strip(), norm(rule["name"])
    names = set(named.get(day, ())) | ({OWNER_EVENTS[day]} if day in OWNER_EVENTS else set())
    hit = [n for n in names if norm(n) == want] or [n for n in names if want and want in norm(n)]
    if len(hit) != 1:
        sys.exit(f"振り分け先を特定できない: id={rule['id']} {day} {rule['name']} 候補={sorted(names)}")
    return day, hit[0]


def group_duplicates(rows):
    """同じ行事の中で、構図と色がほぼ同じものをまとめる。"""
    by_event = defaultdict(list)
    for r in rows:
        if "_hash" in r and r["media_type"] == "photo" and r["event_id"]:
            by_event[r["event_id"]].append(r)
    n = 0
    for items in by_event.values():
        items.sort(key=quality, reverse=True)
        heads = []
        for r in items:
            for h in heads:
                d = int((r["_hash"] ^ h["_hash"]).sum())
                sim = float(np.minimum(r["_hist"], h["_hist"]).sum())
                if r["_md5"] == h["_md5"] or (d <= 12 and sim >= 0.80):
                    r["duplicate_group"] = h["duplicate_group"]
                    r["note"] = f"similar to {h['id']}"
                    break
            else:
                n += 1
                r["duplicate_group"] = f"D{n:04d}"
                heads.append(r)


def pick_candidates(rows, target):
    heads = [r for r in rows if r["media_type"] == "photo" and r["duplicate_group"]
             and not r["note"].startswith("similar")]
    by_event = defaultdict(list)
    for r in heads:
        by_event[r["event_id"]].append(r)
    for key, items in by_event.items():  # 行事の中央値より極端に不鮮明なものは先に外す
        med = float(np.median([r["sharpness"] for r in items]))
        for r in items:
            if len(items) >= 4 and r["sharpness"] < 0.15 * med:
                r["note"] = "blurred"
        by_event[key] = [r for r in items if r["note"] != "blurred"]
    ratio = min(1.0, target / max(sum(map(len, by_event.values())), 1))
    for items in by_event.values():
        items.sort(key=quality, reverse=True)
        keep = max(min(8, len(items)), round(len(items) * ratio))  # 小さい行事は8枚まで残す
        for i, r in enumerate(items):
            r["candidate"] = int(i < keep)
            if i >= keep:
                r["note"] = "low sharpness in event"


def sheet(items, path, per_row=5):
    w, h, top = 480, 320, 40
    rows = (len(items) + per_row - 1) // per_row
    im = Image.new("RGB", (w * per_row, (h + top) * rows), "white")
    d = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=30)
    for i, (r, thumbs) in enumerate(items):
        x, y = (i % per_row) * w, (i // per_row) * (h + top)
        label = r["id"] + (" VIDEO %ds" % round(float(r["duration_sec"])) if r["media_type"] == "video" else "")
        d.text((x + 8, y + 4), label, fill="black", font=font)  # 番号は写真の外
        t = Image.open(thumbs / f"{r['id']}.jpg")
        im.paste(t, (x + (w - t.width) // 2, y + top + (h - t.height) // 2))
    im.save(path, quality=88)


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--target", type=int, default=600)
    ap.add_argument("--jobs", type=int, default=2)
    ap.add_argument("--overrides", type=Path, help="省略時は素材フォルダの overrides.csv")
    a = ap.parse_args()
    src, out = a.src.resolve(), a.out.resolve()
    if out == src:
        sys.exit("出力先は素材フォルダと別にする")
    thumbs = out / "thumbs"
    for d in (thumbs, out / "sheets", out / "test"):
        d.mkdir(parents=True, exist_ok=True)

    ids = load_ids(src)
    files = sorted(p for p in src.iterdir() if p.is_file() and p.suffix.lower() in PHOTO | VIDEO)
    if ids:
        missing = [p.name for p in files if unicodedata.normalize("NFC", p.name) not in ids]
        listed = [p for p in files if p.name not in missing]
        jobs = [(ids[unicodedata.normalize("NFC", p.name)], str(p), str(thumbs)) for p in listed]
    else:
        missing, jobs = [], [(f"{i:04d}", str(p), str(thumbs)) for i, p in enumerate(files, 1)]
    if not jobs:
        sys.exit("対象ファイルが無い")
    with Pool(a.jobs) as pool:
        rows = pool.map(measure, jobs, chunksize=4)

    # 行事の割り当て。カメラ名のままのファイルは、同じ日に行事が1つだけならそこへ入れる
    parsed = {r["id"]: event_of(r["filename"]) for r in rows}
    named = defaultdict(set)
    for day, name in parsed.values():
        if name:
            named[day].add(name)
    overrides = load_overrides(a.overrides or src / "overrides.csv")
    if a.overrides and not a.overrides.exists():
        sys.exit(f"overrides が無い: {a.overrides}")
    unknown = sorted(set(overrides) - {r["id"] for r in rows})
    if unknown:
        sys.exit(f"overrides の番号が素材に無い: {unknown}")
    keys, excluded = {}, set()
    for r in rows:
        day, name = parsed[r["id"]]
        if not name:
            if len(named.get(day, ())) == 1 and (day != "20261213"):
                name = next(iter(named[day]))
            else:
                name = OWNER_EVENTS.get(day, "")
        keys[r["id"]] = (day or "99999999", name)
        rule = overrides.get(r["id"])
        if rule:
            action = rule["action"].strip().lower()
            if action == "exclude":
                excluded.add(r["id"])
                del keys[r["id"]]
            elif action == "move":
                keys[r["id"]] = target_of(rule, named)
            else:
                sys.exit(f"action は move か exclude: id={r['id']}")
    codes = {k: f"E{i:03d}" for i, k in enumerate(sorted(set(keys.values())), 1)}
    for r in rows:
        r["event_id"] = codes.get(keys.get(r["id"]), "")
        if r["id"] in excluded:  # どの行事にも数えない
            r["note"] = "excluded by owner"

    group_duplicates(rows)
    pick_candidates(rows, a.target)
    rows.sort(key=lambda r: (r["event_id"], r["captured_at"], r["id"]))

    cands = [r for r in rows if r["candidate"]]
    videos = [r for r in rows if r["media_type"] == "video" and "_hash" in r]
    for prefix, items in (("photo", cands), ("video", videos)):
        for n, start in enumerate(range(0, len(items), 25), 1):
            part = items[start:start + 25]
            sid = f"{prefix}_{n:03d}"
            for r in part:
                r["contact_sheet_id"] = sid
            sheet([(r, thumbs) for r in part], out / "sheets" / f"{sid}.jpg")

    # 分類テスト用: 行事がばらけるように抜き出す
    rnd = random.Random(1)
    pool_rows = rnd.sample(cands, min(75, len(cands)))
    for name, part, per_row in (("sheet_25", pool_rows[:25], 5), ("sheet_50", pool_rows[25:75], 10)):
        if part:
            part = sorted(part, key=lambda r: (r["event_id"], r["id"]))
            sheet([(r, thumbs) for r in part], out / "test" / f"{name}.jpg", per_row)
    write_csv(out / "test" / "manifest.csv", pool_rows)
    write_csv(out / "manifest.csv", rows)
    with open(out / "events.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["event_id", "date", "name", "files", "candidates"])
        total, cand = Counter(r["event_id"] for r in rows), Counter(r["event_id"] for r in cands)
        for (day, name), code in codes.items():
            w.writerow([code, day, name, total[code], cand[code]])

    photos = [r for r in rows if r["media_type"] == "photo" and "_hash" in r]
    moved = len(overrides) - len(excluded)
    report = {
        "files": len(rows), "photos": len(photos), "videos": len(videos),
        "unreadable": sum(r["note"].startswith("unreadable") for r in rows),
        "not_in_index": len(missing), "events": len(codes),
        "moved_by_owner": moved, "excluded_by_owner": len(excluded),
        "similar_dropped": sum(r["note"].startswith("similar") for r in rows),
        "low_sharpness_dropped": sum(r["note"].startswith("low") for r in rows),
        "blurred_dropped": sum(r["note"] == "blurred" for r in rows),
        "candidates": len(cands), "portrait_candidates": sum(r["height"] > r["width"] for r in cands),
        "width_3000_or_more": sum(r["width"] >= 3000 for r in photos),
    }
    (out / "report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
