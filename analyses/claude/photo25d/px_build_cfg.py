"""photo + disparity + cfg.json -> layers. Usage: px_build_cfg.py photo.jpg disp.npy cfg.json outdir
cfg: hero_box [x0,y0,x1,y1] (torso, px), hero_dist m, far_dist m, fg_thr (0.07), minf_frac (0.34)"""
import sys, json, numpy as np, cv2
from scipy.ndimage import minimum_filter1d, gaussian_filter
photo = cv2.imread(sys.argv[1]); disp = np.load(sys.argv[2]); C = json.load(open(sys.argv[3])); out = sys.argv[4]
H, W = disp.shape
bg = gaussian_filter(minimum_filter1d(disp, size=int(W * C.get("minf_frac", 0.34)), axis=1, mode="nearest"), 12)
fg = cv2.morphologyEx(((disp - bg) > C.get("fg_thr", 0.07)).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
n, lab, st, _ = cv2.connectedComponentsWithStats(fg)
keep = np.zeros_like(fg)
for i in range(1, n):
    if st[i, cv2.CC_STAT_AREA] > 1500 * (W * H) / (1280 * 853): keep[lab == i] = 1
fg = cv2.dilate(keep, np.ones((7, 7), np.uint8))
x0, y0, x1, y1 = C["hero_box"]
dh = float(np.median(disp[y0:y1, x0:x1])); dfar = float(np.percentile(disp[: int(H * 0.3)], 15))
D, Df = C["hero_dist"], C["far_dist"]
b = (1 / D - 1 / Df) / (dh - dfar); a = 1 / Df - b * dfar
z = 1.0 / np.maximum(a + b * disp, 1 / 80.0); zbg = 1.0 / np.maximum(a + b * bg, 1 / 80.0)
print("hero disp", round(dh, 3), "far disp", round(dfar, 3), "fg px", int(fg.sum()), "z near/far", round(float(z.min()), 2), round(float(z.max()), 1))
np.save(f"{out}/z.npy", z.astype(np.float32)); np.save(f"{out}/zbg.npy", zbg.astype(np.float32)); np.save(f"{out}/fg.npy", fg)
vis = photo.copy(); vis[fg == 0] = (vis[fg == 0] * 0.35).astype(np.uint8)
cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 0, 255), 3)
if "face" in C: cv2.ellipse(vis, tuple(C["face"][:2]), tuple(C["face"][2:4]), 0, 0, 360, (0, 255, 0), 3)
cv2.imwrite(f"{out}/fg_vis.png", cv2.resize(vis, (W // 2, H // 2)))
