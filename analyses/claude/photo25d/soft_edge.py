"""soft_edge.py full_dir bg_dir matte_dir out_dir [--sigma 1.6] [--shrink 1]

The people are a cut-out mesh, so their outline is a staircase of dropped quads (visible as a saw-tooth edge,
worst where the depth jumps). Render the shot three times with px_cam.py (PX_PASS=full, bg, matte) and composite
  out = bg + (full - bg) * a,   a = blur(erode(matte))
so the outline becomes a soft alpha edge instead of hard steps. Faces and bodies inside the outline are untouched.
"""
import sys, os, glob, argparse, numpy as np, cv2
ap = argparse.ArgumentParser(); ap.add_argument("full"); ap.add_argument("bg"); ap.add_argument("matte"); ap.add_argument("out")
ap.add_argument("--sigma", type=float, default=1.6); ap.add_argument("--shrink", type=int, default=1)
a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
for f in sorted(glob.glob(f"{a.full}/f*.png")):
    n = os.path.basename(f)
    full = cv2.imread(f).astype(np.float32); bg = cv2.imread(f"{a.bg}/{n}").astype(np.float32)
    m = cv2.imread(f"{a.matte}/{n}", cv2.IMREAD_GRAYSCALE)
    if a.shrink: m = cv2.erode(m, np.ones((2 * a.shrink + 1,) * 2, np.uint8))
    al = cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), a.sigma)[..., None]
    cv2.imwrite(f"{a.out}/{n}", np.clip(bg + (full - bg) * al, 0, 255).astype(np.uint8))
