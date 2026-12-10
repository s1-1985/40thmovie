"""join_occl_n.py out.mp4 XF GRADE dir1 [slide:]dir2 [[slide:]dir3 ...]
N-shot version of join_occl.py. Two kinds of cut:
- dissolve (default): shot k ends and shot k+1 starts with the frame filled by a jersey; the last XF frames of
  shot k dissolve into the first XF frames of shot k+1 (smoothstep weights).
- slide (prefix the next dir with "slide:" or "slideR:"): shot k+1 was rendered with its first subject removed
  (cfg drop_px), so it starts on the open scene. The last frame of shot k (jersey filling the frame) slides out to
  the left ("slide:", camera moving right) or right ("slideR:") over the first 2*XF frames of shot k+1, with
  horizontal motion blur. Nothing is rendered edge-on, so the AI repair has no side view to invent.
GRADE=1 grades every shot 2..N 70% toward shot 1 (LAB mean/std over the whole shot), so the sequence reads as one day.
Prints the cut ranges (frame numbers in the output) so they can be checked by eye."""
import sys, os, glob, cv2, numpy as np, subprocess
out, XF, GRADE = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
modes = [a.split(":")[0] if ":" in a else "dissolve" for a in sys.argv[4:]]
shots = [sorted(glob.glob(a.split(":")[-1] + "/f*.png")) for a in sys.argv[4:]]
assert len(shots) >= 2 and all(len(s) > 2 * XF for s in shots)

def lab_stats(fs):
    L = np.concatenate([cv2.cvtColor(cv2.imread(f), cv2.COLOR_BGR2LAB).reshape(-1, 3)[::37] for f in fs[::6]]).astype(np.float32)
    return L.mean(0), L.std(0) + 1e-3

ref = lab_stats(shots[0])
stats = [ref] + [lab_stats(s) for s in shots[1:]]

def load(i, f):
    im = cv2.imread(f)
    if not GRADE or i == 0: return im
    (ma, sa), (mb, sb) = ref, stats[i]
    L = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = L + 0.7 * ((L - mb) / sb * sa + ma - L)
    return cv2.cvtColor(np.clip(L, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR)

od = out + "_frames"; os.makedirs(od, exist_ok=True); n = 0; cuts = []
def put(im):
    global n
    cv2.imwrite(f"{od}/f{n:04d}.png", im); n += 1
def slide(layer, k, n, sign):
    u = (k + 1) / (n + 1); e = u * u * (3 - 2 * u); W = layer.shape[1]
    dx = int(round(sign * e * W)); v = abs(sign * W * (6 * u * (1 - u)) / (n + 1))   # px per frame
    M = np.float32([[1, 0, dx], [0, 1, 0]])
    a = cv2.warpAffine(np.full(layer.shape[:2], 255, np.uint8), M, (W, layer.shape[0]))
    im = cv2.warpAffine(layer, M, (W, layer.shape[0]))
    kl = max(1, int(v * 0.5)) | 1
    if kl > 1:
        ker = np.ones((1, kl), np.float32) / kl; im = cv2.filter2D(im, -1, ker); a = cv2.filter2D(a, -1, ker)
    return im, a.astype(np.float32)[..., None] / 255
for i, s in enumerate(shots):
    nxt_mode = modes[i + 1] if i < len(shots) - 1 else None
    start = XF if (i > 0 and modes[i] == "dissolve") else 0
    end = len(s) - XF if nxt_mode == "dissolve" else len(s)
    if i > 0 and modes[i] != "dissolve":
        cuts.append(n); last = load(i - 1, shots[i - 1][-1]); sign = -1 if modes[i] == "slide" else 1
        for k in range(2 * XF):
            b = load(i, s[k]).astype(np.float32); im, a = slide(last, k, 2 * XF, sign)
            put((b * (1 - a) + im.astype(np.float32) * a).astype(np.uint8))
        start = 2 * XF
    for f in s[start:end]: put(load(i, f))
    if nxt_mode == "dissolve":
        cuts.append(n)
        nxt = shots[i + 1]
        for k in range(XF):
            w = (k + 1) / (XF + 1); w = w * w * (3 - 2 * w)
            a = load(i, s[len(s) - XF + k]).astype(np.float32); b = load(i + 1, nxt[k]).astype(np.float32)
            put((a * (1 - w) + b * w).astype(np.uint8))
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "24", "-i", f"{od}/f%04d.png",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", out], check=True)
print("frames", n, "seconds", round(n / 24, 2), "cuts start at", cuts, "modes", modes[1:])
