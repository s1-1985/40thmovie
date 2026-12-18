"""Split a flat artwork on a plain background into K colour/part layers (RGBA PNGs).
usage: split_layers.py src.png outdir K"""
import sys, os, json, numpy as np, cv2
src, out, K = sys.argv[1], sys.argv[2], int(sys.argv[3]); os.makedirs(out, exist_ok=True)
img = cv2.imread(src)[:, :, ::-1].astype(np.float32)
H, W = img.shape[:2]
bg = np.median(np.concatenate([img[:8].reshape(-1,3), img[-8:].reshape(-1,3)]), 0)
lab = cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
bglab = cv2.cvtColor(bg.reshape(1,1,3).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)[0,0]
d = np.linalg.norm(lab - bglab, axis=2)
fig = (d > 14).astype(np.uint8)
fig = cv2.morphologyEx(fig, cv2.MORPH_CLOSE, np.ones((5,5),np.uint8))
n, cc, st, _ = cv2.connectedComponentsWithStats(fig)
keep = np.zeros_like(fig)
for i in range(1, n):
    if st[i, 4] > 1500: keep[cc == i] = 1
fig = keep
# k-means on Lab of figure pixels
X = lab[fig > 0]
crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
_, lbl, cen = cv2.kmeans(X, K, None, crit, 5, cv2.KMEANS_PP_CENTERS)
L = np.full((H, W), -1, np.int32); L[fig > 0] = lbl[:, 0]
# majority smoothing -> fewer, larger parts (avoid mosaic)
for _ in range(3):
    votes = np.stack([cv2.blur((L == k).astype(np.float32), (9, 9)) for k in range(K)])
    L2 = votes.argmax(0); L = np.where(fig > 0, L2, -1)
# merge small islands into the surrounding label
for k in range(K):
    n, cc, st, _ = cv2.connectedComponentsWithStats((L == k).astype(np.uint8))
    for i in range(1, n):
        if st[i, 4] < 1500:
            m = cc == i; ring = cv2.dilate(m.astype(np.uint8), np.ones((5,5),np.uint8)).astype(bool) & ~m
            nb = L[ring]; nb = nb[nb >= 0]
            if len(nb): L[m] = np.bincount(nb).argmax()
# order: brightest first = front, so the darker base layers can become continuous sheets under them
order = np.argsort(-cen[:, 0]) if os.environ.get("ORDER", "light_front") == "light_front" else np.argsort(cen[:, 0])
rank_of = np.empty(K, int); rank_of[order] = np.arange(K)
R = np.where(L >= 0, rank_of[np.maximum(L, 0)], 99)          # owner rank per pixel (99 = background)
rgb = img.astype(np.uint8)
SHEET_K = int(os.environ.get("SHEET_K", 45))

def pushpull(col, w):
    """fill colours where w==0 from nearby w>0 pixels (multi-scale normalised blur)"""
    out = col.copy(); have = w > 0
    for sg in (4, 10, 25, 60, 150):
        num = cv2.GaussianBlur(col*w[..., None], (0, 0), sg); den = cv2.GaussianBlur(w, (0, 0), sg)[..., None]
        fill = (~have) & (den[..., 0] > 1e-4)
        out[fill] = (num/np.maximum(den, 1e-6))[fill]; have = have | fill
    return out

meta = []
for r, k in enumerate(order):
    own = (R == r)
    allowed = (R <= r)                                          # own pixels or pixels covered by layers in front
    # one continuous sheet: close gaps between own pieces, fill holes, but only under front layers
    # grow the layer underneath the front layers (geodesic dilation inside `allowed`): hidden from the front,
    # but at an angle it reads as one continuous board instead of scattered pieces
    g = own.astype(np.uint8); se = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
    for _ in range(int(os.environ.get("GROW_IT", 6))):
        g = cv2.dilate(g, se) & allowed.astype(np.uint8)
    sh = cv2.morphologyEx(g, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (SHEET_K, SHEET_K))) > 0
    ff = sh.astype(np.uint8).copy(); h_, w_ = ff.shape; m2 = np.zeros((h_+2, w_+2), np.uint8)
    cv2.floodFill(ff, m2, (0, 0), 2); holes = ff == 0
    sh = (sh | holes) & allowed | own
    # drop tiny detached bits of the sheet (they read as mosaic)
    n, cc, st, _ = cv2.connectedComponentsWithStats(sh.astype(np.uint8))
    keep = np.zeros_like(sh)
    for i in range(1, n):
        if st[i, 4] >= 400: keep |= cc == i
    sh = keep | (own & (cv2.dilate(keep.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0))
    # colour: original pixels where the layer owns them (plus a thin ring), smooth fill under the front layers
    ring = (cv2.dilate(own.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & fig.astype(bool)
    col = pushpull(rgb.astype(np.float32), own.astype(np.float32))
    col = np.where(own[..., None], rgb, col).astype(np.uint8)
    a = ((sh | (ring & allowed)) * 255).astype(np.uint8)
    a = cv2.GaussianBlur(a, (3, 3), 0)
    cv2.imwrite(f"{out}/L{r}.png", np.dstack([col, a])[:, :, [2, 1, 0, 3]])
    meta.append({"file": f"L{r}.png", "lab_L": float(cen[k, 0]), "own_px": int(own.sum()), "sheet_px": int(sh.sum())})
fm = fig.astype(np.uint8)*255; cv2.imwrite(f"{out}/figmask.png", fm)
json.dump({"W": W, "H": H, "bg": bg.tolist(), "layers": meta}, open(f"{out}/meta.json", "w"), indent=1)
print(json.dumps(meta))
