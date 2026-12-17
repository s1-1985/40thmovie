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
        if st[i, 4] < 250:
            m = cc == i; ring = cv2.dilate(m.astype(np.uint8), np.ones((5,5),np.uint8)).astype(bool) & ~m
            nb = L[ring]; nb = nb[nb >= 0]
            if len(nb): L[m] = np.bincount(nb).argmax()
# order: darkest first = front
order = np.argsort(cen[:, 0])
meta = []
rgb = img.astype(np.uint8)
for rank, k in enumerate(order):
    m = (L == k).astype(np.uint8) * 255
    # every layer carries the original pixels, so a slight dilation hides seams
    # without changing what the front view shows (front layers cover the overlap)
    a = cv2.dilate(m, np.ones((5, 5), np.uint8)) & (fig.astype(np.uint8)*255)
    a = cv2.GaussianBlur(a, (3, 3), 0)
    rgba = np.dstack([rgb, a])
    cv2.imwrite(f"{out}/L{rank}.png", rgba[:, :, [2,1,0,3]])
    meta.append({"file": f"L{rank}.png", "lab_L": float(cen[k,0]), "px": int((m>0).sum())})
fm = fig.astype(np.uint8)*255; cv2.imwrite(f"{out}/figmask.png", fm)
json.dump({"W": W, "H": H, "bg": bg.tolist(), "layers": meta}, open(f"{out}/meta.json", "w"), indent=1)
print(json.dumps(meta))
