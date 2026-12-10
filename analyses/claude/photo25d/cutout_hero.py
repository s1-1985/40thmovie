#!/usr/bin/env python3
"""Cut one player (the "hero") out of a photo as an RGBA PNG.

The hero is the detected face whose torso area holds the most team-jersey colour
(yellow by default), or the face nearest --pick x,y.  Two passes of BiRefNet
(ONNX, as shipped by rembg): pass 1 on the whole photo finds the hero's region,
pass 2 re-runs on a crop around it for finer hair and hand edges.  Only the
connected region that holds the hero's face and torso is kept, so other people
in the photo are dropped.

usage: cutout_hero.py photo.jpg out_dir --seg birefnet.onnx --models insightface_root
       [--pick x,y] [--hue 18,38]
writes out_dir/<name>.png (RGBA, cropped) and out_dir/<name>.json (box, flags)
"""
import argparse, json, os
import numpy as np, cv2, onnxruntime as ort
from insightface.app import FaceAnalysis

ap = argparse.ArgumentParser()
ap.add_argument("photo"); ap.add_argument("out")
ap.add_argument("--seg", required=True); ap.add_argument("--models", required=True)
ap.add_argument("--pick", help="x,y near the hero's face, overrides the jersey rule")
ap.add_argument("--hue", default="18,38", help="OpenCV hue range of the team colour")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
name = os.path.splitext(os.path.basename(a.photo))[0]
img = cv2.imread(a.photo); H, W = img.shape[:2]

so = ort.SessionOptions()   # BiRefNet needs ~14 GB with the default CPU arena; these keep it near 5 GB
so.enable_cpu_mem_arena = False; so.enable_mem_pattern = False
so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
sess = ort.InferenceSession(a.seg, so, providers=["CPUExecutionProvider"])
def seg(bgr):
    h, w = bgr.shape[:2]
    x = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (1024, 1024), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    x = (x - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
    y = sess.run(None, {"input_image": x.transpose(2, 0, 1)[None].astype(np.float32)})[0][0, 0]
    y = 1 / (1 + np.exp(-y))
    return cv2.resize(y, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)

# --- find the hero's face
fa = FaceAnalysis(name="buffalo_l", root=a.models, allowed_modules=["detection"], providers=["CPUExecutionProvider"])
fa.prepare(ctx_id=-1, det_size=(640, 640), det_thresh=0.35)
faces = fa.get(img)
hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
h0, h1 = map(int, a.hue.split(","))
team = ((hsv[..., 0] >= h0) & (hsv[..., 0] <= h1) & (hsv[..., 1] > 110) & (hsv[..., 2] > 110))
def torso(f):
    x0, y0, x1, y1 = f.bbox; fw, fh = x1 - x0, y1 - y0; cx = (x0 + x1) / 2
    return (int(max(0, cx - fw)), int(min(H, y1 + 0.4 * fh)), int(min(W, cx + fw)), int(min(H, y1 + 2.6 * fh)))
rows = []
for f in faces:
    tx0, ty0, tx1, ty1 = torso(f)
    rows.append(dict(face=[int(v) for v in f.bbox], team=float(team[ty0:ty1, tx0:tx1].mean()) if ty1 > ty0 else 0.0))
if not faces:
    raise SystemExit("no face found; pass --pick")
if a.pick:
    px, py = map(float, a.pick.split(","))
    k = int(np.argmin([np.hypot((f.bbox[0] + f.bbox[2]) / 2 - px, (f.bbox[1] + f.bbox[3]) / 2 - py) for f in faces]))
else:
    k = int(np.argmax([r["team"] for r in rows]))
F = faces[k]; fx, fy = (F.bbox[0] + F.bbox[2]) / 2, (F.bbox[1] + F.bbox[3]) / 2
tx0, ty0, tx1, ty1 = torso(F)
seeds = [(int(fx), int(fy)), ((tx0 + tx1) // 2, min(H - 1, (ty0 + ty1) // 2))]

def keep(mask_bin):
    n, lab = cv2.connectedComponents(mask_bin.astype(np.uint8), connectivity=8)
    ids = {lab[y, x] for x, y in seeds if 0 <= y < H and 0 <= x < W and lab[y, x] > 0}
    return np.isin(lab, list(ids)) if ids else np.zeros_like(mask_bin, bool)

# --- pass 1: whole photo
m1 = keep(seg(img) > 0.5)
ys, xs = np.nonzero(m1)
if len(xs) == 0:
    raise SystemExit("hero region not found")
bx0, by0, bx1, by1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
mx, my = int(0.12 * (bx1 - bx0)), int(0.06 * (by1 - by0))
cx0, cy0, cx1, cy1 = max(0, bx0 - mx), max(0, by0 - my), min(W, bx1 + mx), min(H, by1 + my)

# --- pass 2: crop around the hero
al = np.zeros((H, W), np.float32)
al[cy0:cy1, cx0:cx1] = seg(img[cy0:cy1, cx0:cx1])
region = keep(al > 0.5)
region = cv2.dilate(region.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
al *= region
ys, xs = np.nonzero(al > 0.02)
x0, y0, x1, y1 = xs.min(), ys.min(), xs.max() + 1, ys.max() + 1
rgba = np.dstack([img[y0:y1, x0:x1], (al[y0:y1, x0:x1] * 255).round().astype(np.uint8)])
cv2.imwrite(os.path.join(a.out, name + ".png"), rgba)
edge = 3
info = dict(photo=os.path.basename(a.photo), size=[W, H], box=[int(x0), int(y0), int(x1), int(y1)],
            face_h=int(F.bbox[3] - F.bbox[1]), hero_h=int(y1 - y0),
            cut_bottom=bool(y1 >= H - edge), cut_top=bool(y0 <= edge),
            cut_left=bool(x0 <= edge), cut_right=bool(x1 >= W - edge),
            faces=len(faces), picked=k, team_score=round(rows[k]["team"], 3))
json.dump(info, open(os.path.join(a.out, name + ".json"), "w"), indent=1)
print(json.dumps(info))
