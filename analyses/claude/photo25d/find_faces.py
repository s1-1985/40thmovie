"""find_faces.py photo.jpg work/z.npy cfg.json out_cfg.json [--models DIR] [--min_px 40]
Detect every face in the photo (InsightFace buffalo_l detector, runs locally) and write them into a copy of cfg.json:
  faces   : [[cx, cy, rx, ry], ...] ellipses in photo px (face + hair, slightly enlarged), left to right, max 8
  faces_m : [[x, depth, z], ...]    the same faces in metres (camera axes, depth from z.npy median inside the box)
These drive the multi-face mask render (px_cam.py ... mask) and face_paste_all.py."""
import sys, json, argparse, numpy as np, cv2
ap = argparse.ArgumentParser(); ap.add_argument("photo"); ap.add_argument("z"); ap.add_argument("cfg"); ap.add_argument("out")
ap.add_argument("--models", default=None); ap.add_argument("--min_px", type=int, default=40)
a = ap.parse_args()
from insightface.app import FaceAnalysis
kw = {"root": a.models} if a.models else {}
app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"], allowed_modules=["detection"], **kw)
app.prepare(ctx_id=-1, det_size=(640, 640))
im = cv2.imread(a.photo); H, W = im.shape[:2]; z = np.load(a.z); C = json.load(open(a.cfg)); F = C["F"]
fs = [f for f in app.get(im) if f.det_score >= 0.5 and f.bbox[3] - f.bbox[1] >= a.min_px]
fs = sorted(fs, key=lambda f: f.bbox[0])[:8]
faces, faces_m = [], []
for f in fs:
    x0, y0, x1, y1 = [int(v) for v in f.bbox]
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2 - int(0.08 * (y1 - y0))      # shift up a little to include the hairline
    faces.append([cx, cy, int(0.62 * (x1 - x0)), int(0.68 * (y1 - y0))])
    zz = float(np.median(z[max(0, y0):y1, max(0, x0):x1]))
    faces_m.append([round((cx - W / 2) / F * zz, 3), round(zz, 3), round(-(cy - H / 2) / F * zz, 3)])
    print("face", faces[-1], "->", faces_m[-1], "score", round(float(f.det_score), 2))
C["faces"], C["faces_m"] = faces, faces_m
json.dump(C, open(a.out, "w"))
