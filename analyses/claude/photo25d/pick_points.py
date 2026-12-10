"""pick_points.py cfg.json z.npy W H -> writes c1_m / c2_m (metres) from c1_px / c2_px using the depth map"""
import sys, json, numpy as np
cp, zp, W, H = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
C = json.load(open(cp)); z = np.load(zp); F = C["F"]
for k in ("c1", "c2"):
    if k + "_px" not in C: continue
    x, y = C[k + "_px"]; zz = float(np.median(z[y-15:y+15, x-15:x+15]))
    C[k + "_m"] = [round((x - W/2)/F*zz, 3), round(zz, 3), round(-(y - H/2)/F*zz, 3)]
    print(k, C[k + "_px"], "->", C[k + "_m"])
json.dump(C, open(cp, "w"))
