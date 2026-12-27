#!/usr/bin/env python3
"""manifest.csv と events.csv から並び順の下書き selection.csv を作る(画像は見ない)。
使い方: python3 -I draft.py manifest.csv events.csv selection.csv
行事は日付順、行事内は撮影順。枚数は必須行事を固定し、残りをファイル数の平方根で配る。"""
import csv, math, sys, unicodedata

USE, SPARE = 300, 30
MUST = [("0103", "初蹴り・初詣", 10), ("0301", "卒団式", 8), ("0505", "サッカーフェス", 16),
        ("0704", "わんぱく", 10), ("0718", "菅平", 18), ("0823", "片品", 16),
        ("1108", "全日本", 8), ("1114", "わんぱく", 16), ("1213", "クリスマス会", 12)]


def read(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


def spread(rows, k):
    """撮影順に k 区間に分け、各区間で一番鮮明な1枚を取る。"""
    n = len(rows)
    return [max(rows[i * n // k:(i + 1) * n // k], key=lambda r: float(r["sharpness"])) for i in range(k)]


man, ev = read(sys.argv[1]), read(sys.argv[2])
when = lambda r: (r["captured_at"], r["id"])
cand = {}
for r in man:
    if r["candidate"] == "1" and r["media_type"] == "photo":
        cand.setdefault(r["event_id"], []).append(r)
for v in cand.values():
    v.sort(key=when)
norm = lambda t: unicodedata.normalize("NFKC", t)
quota, fixed = {}, set()
for day, word, k in MUST:
    hit = [e for e in ev if e["date"].endswith(day) and norm(word) in norm(e["name"])]
    if not hit:
        print("見つからない必須行事:", day, word)
        continue
    total = sum(len(cand.get(e["event_id"], [])) for e in hit)
    for e in hit:
        have = len(cand.get(e["event_id"], []))
        quota[e["event_id"]] = min(have, max(1, round(k * have / total))) if have else 0
        fixed.add(e["event_id"])
# 残りの行事。日付だけの小さいグループ(4枚未満)は使わない
rest = [e for e in ev if e["event_id"] not in fixed and cand.get(e["event_id"])
        and (e["name"] or int(e["files"]) >= 4)]
weight = {e["event_id"]: math.sqrt(int(e["files"])) for e in rest}
for i in weight:
    quota[i] = 1
left = USE - sum(quota.values())
if left < 0:
    sys.exit("行事が多すぎて1件1枚も配れない")
while left:
    open_ = [i for i in weight if quota[i] < len(cand[i])]
    if not open_:
        break
    best = max(open_, key=lambda i: (weight[i] / (quota[i] + 0.5), i))
    quota[best] += 1
    left -= 1
order = sorted((e for e in ev if quota.get(e["event_id"])), key=lambda e: (e["date"], e["event_id"]))
out, seq, used = [], 0, set()
for n, e in enumerate(order, 1):
    for r in sorted(spread(cand[e["event_id"]], quota[e["event_id"]]), key=when):
        seq += 1
        used.add(r["id"])
        out.append([r["id"], "", "", "", "use", "draft", n, seq])
spare = sorted((r for e in order for r in cand[e["event_id"]] if r["id"] not in used),
               key=lambda r: (r["event_id"] not in fixed, -float(r["sharpness"])))
out += [[r["id"], "", "", "", "spare", "draft", "", ""] for r in spare[:SPARE]]
w = csv.writer(open(sys.argv[3], "w", encoding="utf-8", newline=""))
w.writerow("id,category,confidence,review,decision,reason,event_order,sequence".split(","))
w.writerows(out)
print(f"use {seq} / spare {len(out) - seq} / 行事 {len(order)}")
names = {e["event_id"]: e for e in ev}
for e in order:
    k = quota[e["event_id"]]
    print(f"{e['date'][4:6]}/{e['date'][6:]} {e['name'].split('_FC')[0][:24]}:{k}", end=" | ")
