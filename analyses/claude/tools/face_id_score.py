#!/usr/bin/env python3
"""face_id_score.py — how faithfully a shot keeps the faces of the source photo (ArcFace cosine similarity).

Usage:
  face_id_score.py --photo photo.jpg --out result_dir NAME=frames_dir [NAME=frames_dir ...] [--step 2]

1. Detects every face in the source photo (InsightFace buffalo_l: RetinaFace detector + ArcFace R100 embedding),
   keeps faces >= --min_px tall, and numbers them P0, P1, ... left to right. These are the reference identities.
2. For each frame (every --step-th png in each frames_dir), detects faces and matches each to the reference
   identity with the highest cosine similarity.
3. Writes per-face rows (frames.csv) and a per-version / per-person summary (summary.json):
   median and 10th-percentile cosine, share of detections >= --same (default 0.45), number of detections,
   and "unmatched" detections (best cosine < --unknown, i.e. a face that matches nobody in the photo:
   a drifted face or a person the AI invented).
   The photo itself also gives an impostor baseline: cosine between different children in the same photo.
4. Shape: ArcFace scores identity, not geometry (a face stretched sideways can still score high). So each face also
   gets a proportion from its 5 landmarks, eye distance / (eye-midpoint to mouth-midpoint distance), divided by the
   same proportion in the photo ("shape_ratio"; 1.0 = same proportions, >1.15 = wider/flatter, <0.85 = narrower).
   Head turns also change it, so read it together with the camera angle.

Nothing leaves this machine. Model weights (non-commercial research licence) are downloaded once by insightface.
"""
import argparse, glob, json, os, csv
import numpy as np, cv2


def load_app(root, det=640):
    from insightface.app import FaceAnalysis
    app = FaceAnalysis(name="buffalo_l", root=root, providers=["CPUExecutionProvider"],
                       allowed_modules=["detection", "recognition"])
    app.prepare(ctx_id=-1, det_size=(det, det))
    return app


def faces(app, im, min_px, min_score=0.5):
    out = []
    for f in app.get(im):
        x0, y0, x1, y1 = f.bbox
        if f.det_score < min_score or (y1 - y0) < min_px: continue
        e = f.normed_embedding.astype(np.float32)
        k = f.kps; eye = np.linalg.norm(k[0] - k[1]); em = np.linalg.norm((k[0] + k[1]) / 2 - (k[3] + k[4]) / 2)
        out.append(dict(box=[int(x0), int(y0), int(x1), int(y1)], score=float(f.det_score), emb=e, prop=float(eye / max(em, 1e-3))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--photo", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--models", default=os.path.expanduser("~/.insightface"))
    ap.add_argument("--step", type=int, default=2); ap.add_argument("--min_px", type=int, default=40)
    ap.add_argument("--frame_min_px", type=int, default=30)
    ap.add_argument("--same", type=float, default=0.45); ap.add_argument("--unknown", type=float, default=0.25)
    ap.add_argument("versions", nargs="+")
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    app = load_app(a.models)
    ref = sorted(faces(app, cv2.imread(a.photo), a.min_px), key=lambda f: f["box"][0])
    R = np.stack([f["emb"] for f in ref]); RP = np.array([f["prop"] for f in ref]); names = [f"P{i}" for i in range(len(ref))]
    imp = R @ R.T; iu = np.triu_indices(len(ref), 1)
    summary = {"photo_faces": {n: {"box": f["box"], "h_px": f["box"][3] - f["box"][1]} for n, f in zip(names, ref)},
               "impostor_cos_between_children": {"max": round(float(imp[iu].max()), 3) if len(iu[0]) else None,
                                                 "median": round(float(np.median(imp[iu])), 3) if len(iu[0]) else None},
               "versions": {}}
    rows = []
    for v in a.versions:
        name, d = v.split("=", 1)
        fs = sorted(glob.glob(os.path.join(d, "f*.png")))[::a.step]
        per = {n: [] for n in names}; shp = {n: [] for n in names}; unmatched = 0; nf = 0
        for fi, p in enumerate(fs):
            im = cv2.imread(p)
            for f in faces(app, im, a.frame_min_px):
                c = R @ f["emb"]; k = int(np.argmax(c)); nf += 1
                sr = f["prop"] / RP[k]
                rows.append([name, os.path.basename(p), names[k], round(float(c[k]), 4), round(float(sr), 3), f["box"][3] - f["box"][1], *f["box"]])
                if c[k] < a.unknown: unmatched += 1
                else: per[names[k]].append(float(c[k])); shp[names[k]].append(float(sr))
        vs = {"frames": len(fs), "detections": nf, "unmatched": unmatched, "people": {}}
        for n in names:
            x = np.array(per[n])
            if len(x) == 0: continue
            vs["people"][n] = {"n": int(len(x)), "median": round(float(np.median(x)), 3),
                               "p10": round(float(np.percentile(x, 10)), 3),
                               "same_share": round(float(np.mean(x >= a.same)), 2),
                               "shape_med": round(float(np.median(shp[n])), 2),
                               "shape_off_share": round(float(np.mean(np.abs(np.array(shp[n]) - 1) > 0.15)), 2)}
        summary["versions"][name] = vs
        print(name, json.dumps(vs))
    with open(os.path.join(a.out, "frames.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["version", "frame", "match", "cos", "shape_ratio", "face_h_px", "x0", "y0", "x1", "y1"]); w.writerows(rows)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1, ensure_ascii=False)
    print("impostor", summary["impostor_cos_between_children"])


if __name__ == "__main__":
    main()
