"""Photo/painting -> rough-sketch illustration -> layers.
Outputs: sketch.png (the illustration = what the front camera must show),
L0.png = rough ink lines (front), L1..LK = flat colour sheets (continuous boards, light in front),
figmask.png, meta.json.  usage: sketch_layers.py src.png outdir K"""
import sys, os, json, numpy as np, cv2
src, out, K = sys.argv[1], sys.argv[2], int(sys.argv[3]); os.makedirs(out, exist_ok=True)
rng = np.random.default_rng(7)
img = cv2.imread(src)[:, :, ::-1].copy(); H, W = img.shape[:2]
bg = np.median(np.concatenate([img[:8].reshape(-1, 3), img[-8:].reshape(-1, 3)]), 0)
lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(np.float32)
bglab = cv2.cvtColor(bg.reshape(1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)[0, 0]
fig = (np.linalg.norm(lab-bglab, axis=2) > 14).astype(np.uint8)
fig = cv2.morphologyEx(fig, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
n, cc, st, _ = cv2.connectedComponentsWithStats(fig); keep = np.zeros_like(fig)
for i in range(1, n):
    if st[i, 4] > 1500: keep[cc == i] = 1
ff = keep.copy(); m2 = np.zeros((H+2, W+2), np.uint8); cv2.floodFill(ff, m2, (0, 0), 2); fig = ((keep == 1) | (ff == 0)).astype(np.uint8)
F = fig > 0
# ---- flat colours (posterise): smooth, k-means, majority filter, fill with cluster colour
sm = img.copy()
for _ in range(4): sm = cv2.bilateralFilter(sm, 9, 40, 9)
sl = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB).astype(np.float32)
X = sl[F]; crit = (cv2.TERM_CRITERIA_EPS+cv2.TERM_CRITERIA_MAX_ITER, 60, 0.3)
_, lbl, cen = cv2.kmeans(X, K, None, crit, 6, cv2.KMEANS_PP_CENTERS)
L = np.full((H, W), -1, np.int32); L[F] = lbl[:, 0]
for _ in range(3):
    v = np.stack([cv2.GaussianBlur((L == k).astype(np.float32), (0, 0), 4) for k in range(K)]); L = np.where(F, v.argmax(0), -1)
for k in range(K):
    n, cc, st, _ = cv2.connectedComponentsWithStats((L == k).astype(np.uint8))
    for i in range(1, n):
        if st[i, 4] < 900:
            m = cc == i; ring = (cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & ~m
            nb = L[ring]; nb = nb[nb >= 0]
            if len(nb): L[m] = np.bincount(nb).argmax()
cols = np.array([np.median(img[L == k], 0) if (L == k).any() else [0, 0, 0] for k in range(K)])
cols = np.clip(cols*1.04+4, 0, 255)                     # slightly lighter, poster-like
# pencil texture inside colour areas (diagonal hatching, subtle)
yy, xx = np.mgrid[0:H, 0:W]
hatch = (np.sin((xx+yy)*0.55 + rng.normal(0, 1, (H, W))*0.6) > 0.75).astype(np.float32)
hatch = cv2.GaussianBlur(hatch, (0, 0), 0.7)
# ---- rough ink lines: XDoG on the luminance + a second, jittered pass
g = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)/255
def xdog(g, s=1.2, k=1.6, p=22, eps=-0.02, phi=12):
    a = cv2.GaussianBlur(g, (0, 0), s); b = cv2.GaussianBlur(g, (0, 0), s*k); d = (1+p)*a - p*b
    return np.where(d >= eps, 1.0, 1+np.tanh(phi*(d-eps)))
ln = 1 - xdog(g)                                          # 1 = ink
edge = cv2.morphologyEx(((L[..., None] != np.roll(L, 1, 1)[..., None]) | (L[..., None] != np.roll(L, 1, 0)[..., None]))[..., 0].astype(np.uint8)*255, cv2.MORPH_DILATE, np.ones((2, 2), np.uint8))/255.0
sil = cv2.morphologyEx(F.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(np.float32)
ink = np.clip(ln*0.95 + edge*0.55 + sil*0.9, 0, 1) * F
# jittered second stroke -> sketchy double lines
dx = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 12)*28
dy = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 12)*28
ink2 = cv2.remap(ink.astype(np.float32), (xx+dx).astype(np.float32), (yy+dy).astype(np.float32), cv2.INTER_LINEAR)
ink = np.clip(np.maximum(ink, ink2*0.55), 0, 1)
ink = np.where(ink > 0.18, ink, 0).astype(np.float32)
inkc = np.array([38, 32, 34], np.float32)
# ---- the illustration (front view target)
flat = np.zeros((H, W, 3), np.float32); bgf = np.array(bg, np.float32)
for k in range(K): flat[L == k] = cols[k]
flat = flat*(1-0.10*hatch[..., None])
illu = np.where(F[..., None], flat, bgf)
illu = illu*(1-ink[..., None]) + inkc*ink[..., None]
cv2.imwrite(f"{out}/sketch.png", np.clip(illu, 0, 255).astype(np.uint8)[:, :, ::-1])
# ---- layers. Colour sheets: brightest in front; each grows only under layers in front of it -> continuous boards
order = np.argsort(-cv2.cvtColor(cols.reshape(1, -1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB)[0, :, 0].astype(int))
rank = np.empty(K, int); rank[order] = np.arange(K)
R = np.where(L >= 0, rank[np.maximum(L, 0)], 99)
meta = []
la = (ink*255).astype(np.uint8)
cv2.imwrite(f"{out}/L0.png", np.dstack([np.tile(inkc.astype(np.uint8), (H, W, 1)), la])[:, :, [2, 1, 0, 3]])
meta.append({"file": "L0.png", "kind": "ink"})
se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
for r, k in enumerate(order):
    own = R == r; allowed = R <= r
    gm = own.astype(np.uint8)
    for _ in range(6): gm = cv2.dilate(gm, se) & allowed.astype(np.uint8)
    sh = cv2.morphologyEx(gm, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (45, 45))) > 0
    f2 = sh.astype(np.uint8).copy(); m2 = np.zeros((H+2, W+2), np.uint8); cv2.floodFill(f2, m2, (0, 0), 2)
    sh = ((sh | (f2 == 0)) & allowed) | own
    n, cc, st, _ = cv2.connectedComponentsWithStats(sh.astype(np.uint8)); kp = np.zeros_like(sh)
    for i in range(1, n):
        if st[i, 4] >= 400: kp |= cc == i
    sh = kp | own
    colimg = np.dstack([np.full((H, W), c, np.float32) for c in cols[k]])*(1-0.10*hatch[..., None])
    a = cv2.GaussianBlur((sh*255).astype(np.uint8), (3, 3), 0)
    cv2.imwrite(f"{out}/L{r+1}.png", np.dstack([np.clip(colimg, 0, 255).astype(np.uint8), a])[:, :, [2, 1, 0, 3]])
    meta.append({"file": f"L{r+1}.png", "kind": "colour", "rgb": [int(c) for c in cols[k]], "own_px": int(own.sum()), "sheet_px": int(sh.sum())})
cv2.imwrite(f"{out}/figmask.png", fig*255)
json.dump({"W": W, "H": H, "bg": [float(c) for c in bg], "layers": meta}, open(f"{out}/meta.json", "w"), indent=1)
print(json.dumps(meta))
