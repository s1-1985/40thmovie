"""join_occl.py A_dir B_dir out.mp4 [xf_frames=5] [grade=1]
Occlusion cut: the last xf frames of shot A (frame filled by a jersey) dissolve into the first xf frames of shot B
(also filled by a jersey). Shot B is colour-graded toward shot A (LAB mean/std over whole shots)."""
import sys, os, glob, cv2, numpy as np, subprocess
A = sorted(glob.glob(sys.argv[1] + "/f*.png")); B = sorted(glob.glob(sys.argv[2] + "/f*.png")); out = sys.argv[3]
XF = int(sys.argv[4]) if len(sys.argv) > 4 else 5; GRADE = int(sys.argv[5]) if len(sys.argv) > 5 else 1
def lab_stats(fs):
    L = np.concatenate([cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2LAB).reshape(-1, 3)[::37] for f in fs[::6]]).astype(np.float32)
    return L.mean(0), L.std(0) + 1e-3
ma, sa = lab_stats(A); mb, sb = lab_stats(B)
def grade(im):
    if not GRADE: return im
    L = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
    g = (L - mb) / sb * sa + ma
    L = L + 0.7 * (g - L)                     # 70% toward A: keeps some of B's own light
    return cv2.cvtColor(np.clip(L, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)
od = out + "_frames"; os.makedirs(od, exist_ok=True); n = 0
for f in A[:-XF]:
    cv2.imwrite(f"{od}/f{n:04d}.png", cv2.imread(f)); n += 1
for k in range(XF):
    w = (k + 1) / (XF + 1); w = w * w * (3 - 2 * w)
    a = cv2.imread(A[len(A) - XF + k]).astype(np.float32); b = grade(cv2.imread(B[k])).astype(np.float32)
    cv2.imwrite(f"{od}/f{n:04d}.png", (a * (1 - w) + b * w).astype(np.uint8)); n += 1
for f in B[XF:]:
    cv2.imwrite(f"{od}/f{n:04d}.png", grade(cv2.imread(f))); n += 1
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "24", "-i", f"{od}/f%04d.png", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", out], check=True)
print("frames", n, "cut at", len(A) - XF, "..", len(A))
