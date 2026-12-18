"""Find where to put stack B (full size, rotated THB about the vertical axis) so that
A's front camera does not see B over A's face and B's front camera does not see A over B's face.
usage: place_cross.py A_dir B_dir faceA(x0,y0,x1,y1) faceB(...) -> prints JSON"""
import sys, json, math, numpy as np, cv2
A, B = sys.argv[1], sys.argv[2]
fA = [int(v) for v in sys.argv[3].split(",")]; fB = [int(v) for v in sys.argv[4].split(",")]
W, H = 1280, 720; WI = 3.5556; HI = WI*H/W; D = 50/36*WI; PITCH = 0.08
def pts(d, step=6):
    m = cv2.imread(f"{d}/figmask.png", 0) > 0; ys, xs = np.nonzero(m[::step, ::step]); return xs*step, ys*step
def world(xs, ys, C, th, i=3, N=7):
    n = np.array([math.sin(th), -math.cos(th), 0]); r = np.array([math.cos(th), math.sin(th), 0]); z = np.array([0, 0, 1])
    off = (i-(N-1)/2)*PITCH; k = (D+off)/D
    return C - n*off + np.outer((xs/W-0.5)*WI*k, r) + np.outer((0.5-ys/H)*HI*k, z)
def proj(P, C, th):
    n = np.array([math.sin(th), -math.cos(th), 0]); r = np.array([math.cos(th), math.sin(th), 0])
    cam = C + n*D; rel = P - cam; dep = rel@(-n); ok = dep > 0.05
    px = W/2 + (rel@r)/dep*D/WI*W; py = H/2 - rel[:, 2]/dep*D/WI*W
    return px[ok], py[ok]
def hits(px, py, box, pad=30):
    x0, y0, x1, y1 = box; return int(((px > x0-pad) & (px < x1+pad) & (py > y0-pad) & (py < y1+pad)).sum())
ax, ay = pts(A); bx, by = pts(B)
best = []
for thd in (80, -80, 75, -75, 70, -70):
    th = math.radians(thd)
    for xb in np.linspace(-2.2, 2.2, 45):
        for yb in np.linspace(-1.6, 1.6, 33):
            CB = np.array([xb, yb, 0.0])
            hb = 0
            for i in (0, 3, 6):
                Pb = world(bx, by, CB, th, i); px, py = proj(Pb, np.zeros(3), 0.0); hb += hits(px, py, fA)
            if hb: continue
            ha = 0
            for i in (0, 3, 6):
                Pa = world(ax, ay, np.zeros(3), 0.0, i); px, py = proj(Pa, CB, th); ha += hits(px, py, fB)
            if ha: continue
            best.append((math.hypot(xb, yb), thd, float(xb), float(yb)))
best.sort(); print(json.dumps(best[:8]))
