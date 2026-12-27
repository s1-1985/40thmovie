"""指定した枠の顔を楕円でやわらかくぼかす。元の写真は書き換えない。

使い方: python3 blur.py <写真フォルダ> <blur_boxes.json> <出力フォルダ>
blur_boxes.json: {"boxes": {"写真番号": [[x0,y0,x1,y1], ...]}} (元画像の画素)
出力にはぼかした写真だけを置く。render.py の --blurred にそのまま渡せる。
枠は目で選ぶ。顔検出はボールや靴も顔と判定するので、自動では適用しない。
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np


def soft_blur(im, box):
    x0, y0, x1, y1 = box
    x0 = max(0, x0)
    bh = y1 - y0
    bw = max(x1 - x0, int(.75 * bh))
    mask = np.zeros(im.shape[:2], np.float32)
    cv2.ellipse(mask, (int((x0 + x1) / 2), int((y0 + y1) / 2)),
                (int(bw * 1.25 / 2), int(bh * 1.2 / 2)), 0, 0, 360, 1, -1)
    mask = cv2.GaussianBlur(mask, (0, 0), max(2, bw * .07))[..., None]
    soft = cv2.GaussianBlur(im, (0, 0), max(3, bw * .17))
    return (im * (1 - mask) + soft * mask + .5).astype(np.uint8)


def main(src, boxes_file, out):
    src, out = Path(src), Path(out)
    if src.resolve() == out.resolve():
        sys.exit("出力先は写真フォルダと別にする")
    out.mkdir(parents=True, exist_ok=True)
    boxes = json.loads(Path(boxes_file).read_text())["boxes"]
    for pid, faces in boxes.items():
        im = cv2.imread(str(src / f"{pid}.jpg"))
        if im is None:
            sys.exit(f"写真が読めない: {pid}.jpg")
        for box in faces:
            im = soft_blur(im, box)
        cv2.imwrite(str(out / f"{pid}.jpg"), im, [cv2.IMWRITE_JPEG_QUALITY, 93])
    print(f"ぼかした写真 {len(boxes)}")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
