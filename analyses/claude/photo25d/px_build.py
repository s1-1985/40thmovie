"""photo + disparity -> layers for 2.5D parallax. Usage: px_build.py photo.jpg disp.npy outdir"""
import sys, numpy as np, cv2
from scipy.ndimage import minimum_filter1d, gaussian_filter
photo = cv2.imread(sys.argv[1]); disp = np.load(sys.argv[2]); out = sys.argv[3]
H, W = disp.shape
# --- background disparity model: ground/fence without people (horizontal min filter removes narrow upright subjects)
bg = minimum_filter1d(disp, size=int(W * 0.34), axis=1, mode="nearest")
bg = gaussian_filter(bg, 12)
fg_raw = (disp - bg) > 0.07
fg = cv2.morphologyEx(fg_raw.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
n, lab, st, _ = cv2.connectedComponentsWithStats(fg)
keep = np.zeros_like(fg)
for i in range(1, n):
    if st[i, cv2.CC_STAT_AREA] > 1500: keep[lab == i] = 1
fg = cv2.dilate(keep, np.ones((7, 7), np.uint8))
mask_inpaint = cv2.dilate(fg, np.ones((21, 21), np.uint8))
# --- metric depth: 1/z = a + b*disp, anchored on hero (10.8 m) and far fence (25 m)
hero = disp[300:600, 560:720]; far = disp[200:330, 30:250]
dh, dfar = float(np.median(hero)), float(np.percentile(disp[60:330, :], 15))
b = (1/10.8 - 1/25.0) / (dh - dfar); a = 1/25.0 - b * dfar
z = 1.0 / np.maximum(a + b * disp, 1/60.0)
zbg = 1.0 / np.maximum(a + b * bg, 1/60.0)
print("hero disp", dh, "far disp", dfar, "ball z", float(np.median(z[690:780, 410:510])), "fg px", int(fg.sum()))
# --- inpaint the background plate behind the foreground subjects
plate = cv2.inpaint(photo, mask_inpaint * 255, 9, cv2.INPAINT_TELEA)
cv2.imwrite(f"{out}/fg_mask.png", fg * 255); cv2.imwrite(f"{out}/plate.png", plate)
np.save(f"{out}/z.npy", z.astype(np.float32)); np.save(f"{out}/zbg.npy", zbg.astype(np.float32)); np.save(f"{out}/fg.npy", fg)
vis = photo.copy(); vis[fg == 0] = (vis[fg == 0] * 0.35).astype(np.uint8); cv2.imwrite(f"{out}/fg_vis.png", cv2.resize(vis, (640, 427)))
cv2.imwrite(f"{out}/plate_vis.png", cv2.resize(plate, (640, 427)))
