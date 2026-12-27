#!/usr/bin/env python3
"""逆光で顔が暗い写真を見つけ、render.py --lift に渡す持ち上げ量を出す。

使い方: lift.py <写真フォルダ> <selection.csv> <lift.json> [--models <insightfaceの置き場所>]
必要なもの: numpy, opencv-python-headless, insightface, onnxruntime
出力は写真IDと量だけで、顔のデータは残さない。出力は Git に入れない。
"""
import argparse, csv, json
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis


def main():
    ap = argparse.ArgumentParser()
    for n in ("src", "selection", "out"):
        ap.add_argument(n, type=Path)
    ap.add_argument("--models", default="~/.insightface")
    a = ap.parse_args()
    app = FaceAnalysis(name="buffalo_l", root=a.models, allowed_modules=["detection"], providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(960, 960), det_thresh=0.5)
    out = {}
    with a.selection.open(encoding="utf-8-sig") as f:
        ids = [r["id"] for r in csv.DictReader(f) if r["decision"] == "use"]
    for i in ids:
        path = next(a.src.glob(i + ".*"), None)
        if path is None:
            raise SystemExit(f"写真がない: {i}")
        im = cv2.imread(str(path))
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) / 255
        faces = []
        for face in app.get(im):
            x0, y0, x1, y1 = [max(0, int(t)) for t in face.bbox]
            if y1 - y0 > .02 * im.shape[0] and x1 > x0:
                faces.append(np.median(gray[y0:y1, x0:x1]))
        # 顔の明るさの中央値が .32 未満なら持ち上げる(.20 で最大)。夜の写真は対象外
        if faces and np.median(gray) > .25:
            s = float(np.clip((.32 - np.median(faces)) / .12, 0, 1))
            if s > 0:
                out[i] = round(s, 2)
    a.out.write_text(json.dumps(out))
    print(f"{len(out)} / {len(ids)}")


if __name__ == "__main__":
    main()
