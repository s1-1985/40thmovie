#!/usr/bin/env python3
"""face_swap_video.py — put the real children's faces back onto an AI-generated video (identity restore).

Usage:
  face_swap_video.py --photo photo.jpg --video ai.mp4 --out out.mp4 --models MODELS_DIR --swapper inswapper_128.onnx
                     [--min_cos 0.15] [--min_px 24] [--report report.json]

The AI video model invents a "similar" child; this step swaps each generated face for the matching child of the
source photo. Matching: within each frame, faces are assigned one-to-one to the photo's children by ArcFace cosine (Hungarian),
and a face is swapped only if its cosine is >= --min_cos (below that it is treated as a person the AI added and left alone). The swap is
InsightFace inswapper_128 (128 px face model, non-commercial licence), pasted back with its own soft mask.

Caveat: inswapper itself is driven by the ArcFace embedding, so ArcFace scores after the swap are inflated and
must not be used as the only check. Judge by eye (shape, skin, hair edge, flicker) as well.
Nothing leaves this machine.
"""
import argparse, json, cv2, numpy as np
import insightface
from scipy.optimize import linear_sum_assignment
from insightface.app import FaceAnalysis

ap = argparse.ArgumentParser()
ap.add_argument("--photo", required=True); ap.add_argument("--video", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--models", required=True); ap.add_argument("--swapper", required=True)
ap.add_argument("--min_cos", type=float, default=0.15); ap.add_argument("--min_px", type=int, default=24)
ap.add_argument("--report")
ap.add_argument("--force", help="swap every detected face to this photo child (P0, P1, ... left to right), "
                "for a video whose people are fictional and have no match in the photo")
a = ap.parse_args()

app = FaceAnalysis(name="buffalo_l", root=a.models, providers=["CPUExecutionProvider"]); app.prepare(ctx_id=-1, det_size=(640, 640))
sw = insightface.model_zoo.get_model(a.swapper, providers=["CPUExecutionProvider"])
ref = [f for f in app.get(cv2.imread(a.photo)) if f.bbox[3] - f.bbox[1] >= 40]
ref.sort(key=lambda f: f.bbox[0])
R = np.stack([f.normed_embedding for f in ref])

cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS) or 24
W, H = int(cap.get(3)), int(cap.get(4))
vw = cv2.VideoWriter(a.out + ".tmp.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
rows = []; i = 0
while True:
    ok, fr = cap.read()
    if not ok: break
    out = fr.copy()
    fs = [f for f in app.get(fr) if f.bbox[3] - f.bbox[1] >= a.min_px]
    if fs and a.force:
        k = int(a.force.lstrip("P"))
        for f in fs:
            c = float(f.normed_embedding @ R[k])
            rows.append(dict(frame=i, person=a.force, cos_before=round(c, 3), h=int(f.bbox[3] - f.bbox[1])))
            out = sw.get(out, f, ref[k], paste_back=True)
    elif fs:   # one photo child per detected face in a frame (Hungarian on cosine), so two faces never get the same child
        Cm = np.stack([f.normed_embedding for f in fs]) @ R.T
        ri, ci = linear_sum_assignment(-Cm)
        for fi, k in zip(ri, ci):
            f = fs[fi]; c = float(Cm[fi, k])
            rows.append(dict(frame=i, person=f"P{k}", cos_before=round(c, 3), h=int(f.bbox[3] - f.bbox[1])))
            if c >= a.min_cos:
                out = sw.get(out, f, ref[k], paste_back=True)
    vw.write(out); i += 1
vw.release()
import subprocess
subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", a.out + ".tmp.mp4", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", a.out], check=True)
import os; os.remove(a.out + ".tmp.mp4")
if a.report:
    json.dump(dict(frames=i, ref_faces=len(ref), detections=rows), open(a.report, "w"))
print("frames", i, "ref faces", len(ref), "detections", len(rows), "frames with a face", len({r["frame"] for r in rows}))
