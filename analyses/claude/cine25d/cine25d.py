"""Cinematic single-shot 2.5D test: relit plate + graded hero with rim light + depth particles + DOF + motion blur + grade.
usage: cine25d.py WD OUT.mp4 NAME"""
import sys, os, subprocess, numpy as np, cv2
wd, outmp4, name = sys.argv[1], sys.argv[2], sys.argv[3]
src = open(os.path.join(os.path.dirname(__file__), "proto25d.py")).read().split("\nshots = ")[0]
sys.argv = ["x", wd, outmp4, name]; exec(src)          # build(), render(), W,H,FPS, srgb2lin, lin2srgb
cine = f"{wd}/inp/{name}_cine.png"
P = build(name)
w, h = P["w"], P["h"]
plate = cv2.resize(cv2.imread(cine)[:, :, ::-1], (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)/255
pl_lin = srgb2lin(plate)
mean_pl = pl_lin.reshape(-1, 3).mean(0)

def grade_fg(tex, z):
    """match a foreground card (premult linear) to the relit plate: colour balance, contrast, warm rim from upper right."""
    a = tex[..., 3:4]; c = tex[..., :3]/np.maximum(a, 1e-4)
    m = a[..., 0] > 0.5
    if m.sum() < 50: return tex
    cm = c[m].mean(0)
    c = c*(mean_pl/np.maximum(cm, 1e-4))**0.55              # pull colour balance toward the plate
    c = c*0.93                                               # subjects sit a little darker than the backlit plate
    # rim light: alpha edge facing the sun (upper right)
    a8 = (a[..., 0]*255).astype(np.uint8)
    sh = np.zeros_like(a8); dx, dy = int(0.006*w)+2, int(0.006*w)+2
    sh[dy:, :-dx] = a8[:-dy, dx:]                              # mask shifted toward lower-left
    rim = np.clip(a[..., 0] - sh.astype(np.float32)/255, 0, 1)
    rim = cv2.GaussianBlur(rim, (0, 0), 2.0)[..., None]
    c = c + rim*np.array([1.6, 1.05, 0.55])*0.55
    return np.dstack([c*a, a]).astype(np.float32)

hero_a = [t for z, t, pad in P["layers"] if abs(z-4.0) < 1e-6][0][..., 3]
yy_, xx_ = np.nonzero(hero_a > 0.5); hy0, hy1, hx0, hx1 = yy_.min(), yy_.max(), xx_.min(), xx_.max()
layers = []
# relit plate split into depth bands from its own depth estimate
dc = cv2.resize(np.load(f"{wd}/dep_{name}_cine.npy").astype(np.float32), (w, h))
ys_, xs_ = np.nonzero(P["layers"][-1][1][..., 3] > 0.5) if False else (None, None)
feet_row = int(hy1)
d_ref = float(np.median(dc[feet_row]))
qs = np.quantile(dc, [0.45, 0.65, 0.82, 0.93])
edges = list(qs) + [dc.max()+1]
for i in range(len(qs)):
    m = ((dc >= edges[i]) & (dc < edges[i+1])) if i < len(qs)-1 else (dc >= edges[i])
    m = cv2.GaussianBlur(cv2.dilate(m.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(np.float32), (0, 0), 4)
    zb = float(np.clip(4.0*d_ref/max(np.median(dc[m > 0.5]), 1e-3), 1.6, 40))
    if zb < 4.0:
        rows = np.clip((np.arange(h)[:, None] - (feet_row - 6))/12.0, 0, 1).astype(np.float32)
        m = m*rows
    qw, qh = int(w*0.2), int(h*0.2)
    t = cv2.copyMakeBorder(pl_lin, qh, qh, qw, qw, cv2.BORDER_REFLECT); a = cv2.copyMakeBorder(m, qh, qh, qw, qw, cv2.BORDER_REPLICATE)
    layers.append((zb, np.dstack([t*a[..., None], a]).astype(np.float32), (qw, qh)))
    print("band", i, round(zb, 1))
for z, tex, pad in P["layers"]:
    if z > 4.5 and pad[0] <= w*0.3: continue   # old-plate ground bands no longer match the relit plate
    if pad[0] > w*0.3:                      # the far plate -> replace with relit plate (same padding)
        pw, ph = pad
        t = cv2.copyMakeBorder(pl_lin, ph, ph, pw, pw, cv2.BORDER_REFLECT)
        tex = np.dstack([t, np.ones(t.shape[:2], np.float32)]).astype(np.float32); z = 45.0
    else:
        tex = grade_fg(tex, z)
    layers.append((z, tex, pad))

sh = np.zeros((h, w), np.float32)
cx, fw = int((hx0+hx1)/2), int((hx1-hx0)*0.55)
cv2.ellipse(sh, (cx, int(hy1)-4), (fw, max(6, fw//6)), 0, 0, 360, 1.0, -1)
sh = cv2.GaussianBlur(sh, (0, 0), fw*0.25)*0.55
layers.append((4.02, np.dstack([np.zeros((h, w, 3), np.float32), sh]).astype(np.float32), (0, 0)))
# depth particles: dust specks / bokeh discs on cards at several depths (strong parallax cue)
rng = np.random.default_rng(7)
def dust_card(z, n, rmin, rmax, soft, gain):
    cw, ch = int(w*1.6), int(h*1.6)
    t = np.zeros((ch, cw), np.float32)
    for _ in range(n):
        x, y = rng.integers(0, cw), rng.integers(0, ch); r = rng.uniform(rmin, rmax)
        cv2.circle(t, (int(x), int(y)), max(1, int(r)), float(rng.uniform(0.3, 1.0)), -1, cv2.LINE_AA)
    t = cv2.GaussianBlur(t, (0, 0), soft)
    t = t/max(t.max(), 1e-4)*gain
    col = np.array([1.0, 0.78, 0.45], np.float32)
    return (z, np.dstack([t[..., None]*col, t*0.9]).astype(np.float32), (int(w*0.3), int(h*0.3)))
layers += [dust_card(30, 260, 1, 3, 1.0, 0.55), dust_card(9, 120, 2, 5, 1.5, 0.6), dust_card(2.2, 28, 10, 26, 7, 0.45)]
layers.sort(key=lambda L: -L[0])
P["layers"] = layers

# render with focus on the hero (z=4): per-layer blur by circle of confusion, sub-frame motion blur
def render_dof(cam, tgt, roll, zoom, focus=4.0, ap=9.0):
    w_, h_ = P["w"], P["h"]; fpx = w_; s = W/w_*1.06*zoom
    R = look_R(cam, tgt, roll); c = np.array(cam, float); acc = np.zeros((H, W, 4), np.float32)
    for z, tex, (pw, ph) in P["layers"]:
        X = np.array([-w_/2-pw, w_/2+pw, w_/2+pw, -w_/2-pw])*z/fpx; Y = np.array([-h_/2-ph, -h_/2-ph, h_/2+ph, h_/2+ph])*z/fpx
        Pc = (np.stack([X, Y, np.full(4, z)], 1) - c) @ R.T
        if (Pc[:, 2] <= 0.05).any(): continue
        u = Pc[:, 0]/Pc[:, 2]*fpx; v = Pc[:, 1]/Pc[:, 2]*fpx
        dst = np.float32(np.stack([W/2+u*s, H/2+v*s], 1)); tw, th = tex.shape[1], tex.shape[0]
        M = cv2.getPerspectiveTransform(np.float32([[0, 0], [tw, 0], [tw, th], [0, th]]), dst)
        wp = cv2.warpPerspective(tex, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        dz = Pc[:, 2].mean(); coc = ap*abs(1/focus - 1/dz)*focus
        if coc > 0.6: wp = cv2.GaussianBlur(wp, (0, 0), coc)
        acc = wp + acc*(1-wp[..., 3:4])
    return acc[..., :3]

def post(fr, t):
    x = fr
    # haze / backlight bloom from upper right
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    g = np.exp(-(((xx-W*0.92)/(W*0.45))**2 + ((yy+H*0.1)/(H*0.6))**2))[..., None]
    x = x + g*np.array([0.30, 0.17, 0.06])*(0.9+0.1*np.sin(t*2))
    br = cv2.GaussianBlur(np.clip(x-0.8, 0, None), (0, 0), 25); x = x + br*0.6
    # filmic tone + teal shadows / warm highlights
    x = x/(1+x*0.35)
    lum = (x*np.array([0.2126, 0.7152, 0.0722])).sum(-1, keepdims=True)
    x = x + (1-np.clip(lum*3, 0, 1))*np.array([-0.01, 0.006, 0.02])
    vig = 1 - 0.38*(((xx-W/2)/(W/2))**2 + ((yy-H/2)/(H/2))**2)[..., None]
    x = x*np.clip(vig, 0, 1)
    s = np.clip(lin2srgb(np.clip(x, 0, None)), 0, 1)
    s = s + np.random.default_rng(int(t*1000)).normal(0, 0.012, (H, W, 1)).astype(np.float32)
    bar = int(H*0.07); s[:bar] = 0; s[-bar:] = 0               # thin cinema bars
    return np.clip(s, 0, 1)

def img2w(x, y): return np.array([(x/w-0.5)*4.0, (y/h-0.5)*h/w*4.0, 4.0])
Tbody = img2w((hx0+hx1)/2, (hy0+hy1)/2); Tface = img2w((hx0+hx1)/2, hy0+0.22*(hy1-hy0))
N = int(6.0*FPS); SUB = int(os.environ.get("SUB", 3)); STEP = int(os.environ.get("STEP", 1))
FR = f"{wd}/frc_{name}"; os.makedirs(FR, exist_ok=True)
SIDE = float(os.environ.get("SIDE", 1))
def cam_at(t):  # t in 0..1 ; low side dolly that swings round and pushes in
    e = t*t*(3-2*t)
    k = max(0.0, (t-0.88)/0.12)                    # final accelerating push into the hero (transition)
    cam = (Tbody[0]+SIDE*(-1.0+1.3*e), Tbody[1]+0.35-0.45*e, -0.4+1.9*e**1.5 + 1.1*k*k)
    tgt = Tbody*(1-e) + Tface*e
    return cam, tgt, np.radians(SIDE*(-4+6*e) + SIDE*6*k*k), 0.92+0.1*e
for j in range(0, N, STEP):
    acc = 0
    for k in range(SUB):
        t = (j + k/SUB - 0.33)/(N-1); t = min(max(t, 0), 1)
        cm, tg, rl, zm = cam_at(t)
        acc = acc + render_dof(cm, tg, rl, zm, focus=max(4.0-cm[2], 0.8))
    cv2.imwrite(f"{FR}/f{j:04d}.png", (post(acc/SUB, j/FPS)*255+0.5).astype(np.uint8)[:, :, ::-1])
subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", f"{FR}/f%04d.png", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", outmp4], check=True)
print("done", N)
