"""face_paste_all.py cfg.json W H fx.mp4 pxdir maskdir outdir [full_deg 6] [zero_deg 13] [strict 1]
Like face_paste_cfg.py, but for every face listed in cfg["faces"] / cfg["faces_m"] (find_faces.py).
The mask render (px_cam.py ... mask, with "faces" in the cfg) draws face i in grey level 30*(i+1).
For each face and frame: weight from the angle between the photo's ray and the current camera ray to that face
(full below full_deg, zero at zero_deg), local ECC affine alignment of the original (parallax) face onto the
AI-repaired face, colour matched, feathered and blended. Prints per-face counts of frames pasted.
strict=1 (default): skip a face in a frame when the ECC alignment fails or is rejected. A failure means the parallax
face no longer looks like the AI face (usually because the parallax face is smeared or stretched at that angle);
pasting it then brings the smear back even though an identity score rises."""
import cv2, numpy as np, subprocess, os, math, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import campath as CP
C = json.load(open(sys.argv[1])); PW, PH = int(sys.argv[2]), int(sys.argv[3]); P = CP.setup(C, PW, PH)
fxv, pxd, mkd, od = sys.argv[4:8]
A_FULL = float(sys.argv[8]) if len(sys.argv) > 8 else 6.0; A_ZERO = float(sys.argv[9]) if len(sys.argv) > 9 else 13.0
STRICT = int(sys.argv[10]) if len(sys.argv) > 10 else 1
fxd = od + "_fx"; os.makedirs(fxd, exist_ok=True); os.makedirs(od, exist_ok=True)
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", fxv, "-vf", "scale=960:640", f"{fxd}/f%03d.png"], check=True)
FR = P["FR"]; nfx = len(os.listdir(fxd)); FM = [np.array(p, float) for p in C["faces_m"]]
stats = {i: {"full": 0, "part": 0, "ecc_fail": 0} for i in range(len(FM))}

def angle(face, t):
    p = CP.path(C, P, t)[0]; a = face / np.linalg.norm(face); b = face - p
    if b[1] <= 0: return 90.0
    b /= np.linalg.norm(b); return math.degrees(math.acos(max(-1, min(1, float(a @ b)))))

for f in range(FR):
    t = f / (FR - 1); fi = min(nfx, 1 + round(f * (nfx - 1) / (FR - 1)))
    par0 = cv2.imread(f"{pxd}/f{f:03d}.png"); fx = cv2.imread(f"{fxd}/f{fi:03d}.png").astype(np.float32)
    grey = cv2.imread(f"{mkd}/f{f:03d}.png")[..., 0].astype(np.int32)
    out = fx.copy()
    for i, face in enumerate(FM):
        ang = angle(face, t); w = 1.0 if ang < A_FULL else max(0.0, 1 - (ang - A_FULL) / (A_ZERO - A_FULL))
        m = (np.abs(grey - 30 * (i + 1)) <= 9).astype(np.uint8)
        m = cv2.erode(m, np.ones((3, 9), np.uint8)).astype(np.float32)
        if w <= 0 or m.sum() < 300: continue
        par = par0
        ys, xs = np.where(m > 0.5); x0, x1 = max(0, xs.min() - 40), min(959, xs.max() + 40); y0, y1 = max(0, ys.min() - 40), min(639, ys.max() + 40)
        A = cv2.cvtColor(fx[y0:y1, x0:x1].astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        B = cv2.cvtColor(par[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY).astype(np.float32)
        Wm = np.eye(2, 3, dtype=np.float32)
        try:
            _, Wm = cv2.findTransformECC(A, B, Wm, cv2.MOTION_AFFINE, (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5), None, 5)
            if np.abs(Wm[:, :2] - np.eye(2)).max() > 0.08 or np.abs(Wm[:, 2]).max() > 15: raise ValueError
            T = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], np.float32); Wf = (T @ np.vstack([Wm, [0, 0, 1]]) @ np.linalg.inv(T))[:2]
            par = cv2.warpAffine(par, Wf, (960, 640), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
            m = cv2.warpAffine(m, Wf, (960, 640), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
        except Exception:
            stats[i]["ecc_fail"] += 1
            if STRICT: continue
        sel = m > 0.5
        g = np.clip((fx[sel].mean(0) + 1) / (par[sel].mean(0) + 1), 0.85, 1.15)
        pc = np.clip(par.astype(np.float32) * (0.5 + 0.5 * g), 0, 255)
        a = cv2.GaussianBlur(m, (0, 0), 4)[..., None] * w
        out = out * (1 - a) + pc * a
        stats[i]["full" if w >= 1 else "part"] += 1
    cv2.imwrite(f"{od}/f{f:03d}.png", out.astype(np.uint8))
for i, s in stats.items():
    print(f"face {i} {C['faces'][i]}: full {s['full']} partial {s['part']} ecc_fail {s['ecc_fail']} / {FR}")
