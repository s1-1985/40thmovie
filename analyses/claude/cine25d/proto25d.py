"""2.5D photo fly-through prototype, rendered by homography compositing (no 3D renderer).
per photo: hero (BiRefNet cut) + background depth bands (Depth Anything V2) -> fronto-parallel cards
camera pushes forward with lateral drift and roll; shots joined by a push into the hero + dissolve.
usage: proto25d.py workdir out.mp4 name1 name2 ..."""
import sys, os, json, numpy as np, cv2, subprocess
wd, outmp4, names = sys.argv[1], sys.argv[2], sys.argv[3:]
W, H, FPS = 1280, 720, 24
def srgb2lin(x): return np.where(x <= 0.04045, x/12.92, ((x+0.055)/1.055)**2.4)
def lin2srgb(x): return np.where(x <= 0.0031308, x*12.92, 1.055*np.power(np.clip(x, 0, None), 1/2.4)-0.055)

def build(name):
    src = [f for f in os.listdir(f"{wd}/src") if f.startswith(name+".")][0]
    img = cv2.imread(f"{wd}/src/{src}")[:, :, ::-1].astype(np.float32)/255; h, w = img.shape[:2]
    disp = np.load(f"{wd}/dep_{name}.npy").astype(np.float32)          # 1 = near
    meta = json.load(open(f"{wd}/cut/{name}.json")); x0, y0, x1, y1 = meta["box"]
    cut = cv2.imread(f"{wd}/cut/{name}.png", cv2.IMREAD_UNCHANGED)
    hero = np.zeros((h, w), np.float32); hero[y0:y0+cut.shape[0], x0:x0+cut.shape[1]] = cut[:, :, 3]/255
    hm = hero > 0.5
    dh = np.median(disp[hm]); bg = ~cv2.dilate(hm.astype(np.uint8), np.ones((9, 9), np.uint8)).astype(bool)
    q1, q2 = np.quantile(disp[bg], [0.45, 0.8])
    band = np.where(disp >= q2, 0, np.where(disp >= q1, 1, 2))      # 0 near,1 mid,2 far
    hmd = cv2.dilate(hm.astype(np.uint8), np.ones((31, 31), np.uint8)).astype(bool)
    def clean(m):
        n_, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
        keep = np.zeros_like(m)
        for i in range(1, n_):
            x_, y_, bw, bh, ar = st[i]
            edge = x_ == 0 or x_ + bw >= w
            if ar < 0.03*h*w or (edge and bw < 0.12*w): continue   # drop depth-estimate slivers
            keep |= lab == i
        return keep
    INP = os.path.exists(f"{wd}/inp/{name}.png")
    kept = {b: clean((band == b) if INP else ((band == b) & ~hmd)) for b in (0, 1)}
    ZH = 4.0
    def z_of(d): return float(np.clip(ZH*dh/max(d, 1e-3), ZH*1.15, 45))
    layers = []
    # far: whole photo, everything nearer inpainted (at 1/4 res, then blended in)
    ip = f"{wd}/inp/{name}.png"
    if os.path.exists(ip):   # AI-inpainted clean plate (hero removed)
        img_far = cv2.resize(cv2.imread(ip)[:, :, ::-1], (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)/255
        hole = np.zeros((h, w), np.uint8)   # clean plate used as-is
    else:
        img_far = img
        hole = (hm | kept[0] | kept[1]).astype(np.uint8)
    hole = cv2.dilate(hole, np.ones((15, 15), np.uint8))
    # push-pull fill from the surroundings only (no smear lines), plus matching grain
    known = (1-hole).astype(np.float32); acc_c = np.zeros_like(img); acc_w = np.zeros((h, w), np.float32)
    for sg in (6, 16, 40, 100, 250):
        k = cv2.GaussianBlur(known, (0, 0), sg); cimg = cv2.GaussianBlur(img_far*known[..., None], (0, 0), sg)
        est = cimg/np.maximum(k, 1e-4)[..., None]; wgt = np.clip(k*4, 0, 1)*(1-acc_w)
        acc_c += est*wgt[..., None]; acc_w += wgt
    fill = acc_c/np.maximum(acc_w, 1e-4)[..., None]
    rng = np.random.default_rng(1); hi = img_far - cv2.GaussianBlur(img_far, (0, 0), 3)
    fill = fill + cv2.GaussianBlur(rng.normal(0, hi[known > 0].std(), (h, w)).astype(np.float32), (0, 0), 0.8)[..., None]
    hb = cv2.GaussianBlur(hole.astype(np.float32), (0, 0), 6)[..., None]
    far = img_far*(1-hb) + fill*hb
    zf = z_of(np.median(disp[band == 2])) if (band == 2).any() else 40
    pw, ph = int(w*0.5), int(h*0.5)
    farp = cv2.copyMakeBorder(cv2.GaussianBlur(far, (0, 0), 2.0), ph, ph, pw, pw, cv2.BORDER_REFLECT)
    layers.append((max(zf, 25.0), farp, np.ones(farp.shape[:2], np.float32), (pw, ph)))
    for b, blur in ((1, 1.2), (0, 0.6)):
        m = kept[b]
        if m.sum() < 500: continue
        a = cv2.GaussianBlur(cv2.dilate(m.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(np.float32), (0, 0), 1.5)
        qw, qh = int(w*0.2), int(h*0.2)
        cpad = cv2.copyMakeBorder(cv2.GaussianBlur(img_far, (0, 0), blur), qh, qh, qw, qw, cv2.BORDER_REFLECT)
        apad = cv2.copyMakeBorder(a, qh, qh, qw, qw, cv2.BORDER_REPLICATE)
        layers.append((z_of(np.median(disp[m & ~hm]) if (m & ~hm).any() else np.median(disp[m])), cpad, apad, (qw, qh)))
    # foreground objects (ball, other players): stand out from the per-row ground depth; own cards from the original photo
    if INP:
        r_ = float(np.ptp(disp))
        rowg = cv2.GaussianBlur(np.percentile(disp, 35, axis=1).astype(np.float32).reshape(-1, 1), (1, 0), 15).ravel()
        obj = cv2.morphologyEx(((disp - rowg[:, None]) > 0.07*r_).astype(np.uint8), cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
        obj[hmd] = 0
        n_, lab, st, _ = cv2.connectedComponentsWithStats(obj, 8)
        for k in range(1, n_):
            if st[k][4] < 0.002*h*w: continue
            m = lab == k
            a = cv2.GaussianBlur(cv2.dilate(m.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32), (0, 0), 1.2)
            layers.append((z_of(np.median(disp[m])), img, a, (0, 0)))
    layers.append((ZH, img, hero, (0, 0)))
    layers.sort(key=lambda L: -L[0])
    # hero centre (for the final push target), in normalised image coords
    ys, xs = np.nonzero(hm); hc = ((xs.mean()/w-0.5), (ys.mean()/h-0.5))
    return dict(w=w, h=h, layers=[(z, np.dstack([srgb2lin(c)*a[..., None], a]).astype(np.float32), pad) for z, c, a, pad in layers], hc=hc,
                ztxt=[round(z, 1) for z, _, _, _ in layers])

def ease(t): return t*t*(3-2*t)
def look_R(cam, tgt, roll):
    f = np.array(tgt, float)-np.array(cam, float); f /= np.linalg.norm(f)
    r = np.cross([0, 1, 0], f); r /= np.linalg.norm(r); u = np.cross(f, r)
    cr, sr = np.cos(roll), np.sin(roll); r2 = r*cr + u*sr; u2 = -r*sr + u*cr
    return np.stack([r2, u2, f])            # rows: camera x(right), y(down-ish), z(forward)
def render(P, cam, tgt, roll, zoom=1.0):
    w, h = P["w"], P["h"]; fpx = w*1.0
    s = W/w*1.06*zoom
    R = look_R(cam, tgt, roll); c = np.array(cam, float)
    acc = np.zeros((H, W, 4), np.float32)
    for z, tex, (pw, ph) in P["layers"]:
        X = np.array([-w/2-pw, w/2+pw, w/2+pw, -w/2-pw])*z/fpx; Y = np.array([-h/2-ph, -h/2-ph, h/2+ph, h/2+ph])*z/fpx
        Pw = np.stack([X, Y, np.full(4, z)], 1) - c
        Pc = Pw @ R.T
        if (Pc[:, 2] <= 0.05).any(): continue
        u = Pc[:, 0]/Pc[:, 2]*fpx; v = Pc[:, 1]/Pc[:, 2]*fpx
        dst = np.float32(np.stack([W/2+u*s, H/2+v*s], 1)); tw, th = tex.shape[1], tex.shape[0]; src = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]])
        M = cv2.getPerspectiveTransform(src, dst)
        wp = cv2.warpPerspective(tex, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        acc = wp + acc*(1-wp[..., 3:4])
    return acc[..., :3]

shots = [build(n) for n in names]
for n, P in zip(names, shots): print(n, "layer depths", P["ztxt"])
SH, TR = int(4.0*FPS), 10
frames = []
for i, P in enumerate(shots):
    side = 1 if i % 2 == 0 else -1
    hx, hy = P["hc"]; fpx = P["w"]
    T = np.array([hx*P["w"]*4.0/fpx, hy*P["h"]*4.0/fpx, 4.0])        # hero centre in world
    T0 = np.array([0.0, 0.0, 4.0])
    seq = []
    for f in range(SH+TR):
        if f < SH:
            e = ease(f/(SH-1))
            # arc around the hero: big lateral move, camera keeps turning toward the hero, slow push
            cam = (side*(-0.65+1.3*e), -0.12+0.2*e, 0.5*e)
            tgt = T0*(1-0.6-0.4*e) + T*(0.6+0.4*e)
            roll = np.radians(side*(-3+6*e)); zoom = 1.0+0.08*e
        else:
            k = (f-SH+1)/TR; e2 = k*k
            cam = (side*0.65*(1-e2) + T[0]*0.9*e2, 0.10*(1-e2)+T[1]*0.9*e2, 0.4+3.0*e2)
            tgt = T; roll = np.radians(side*(3+8*e2)); zoom = 1.08
        seq.append(render(P, cam, tgt, roll, zoom))
    frames.append(seq)
out = []
for i, seq in enumerate(frames):
    body = seq[:SH] if i == 0 else seq[TR:SH]
    if i > 0:  # dissolve: previous push-in tail over this shot's head
        prev = frames[i-1][SH:SH+TR]
        for k in range(TR):
            a = ease((k+1)/(TR+1)); out.append(prev[k]*(1-a) + seq[k]*a)
    out.extend(body)
out.extend(frames[-1][SH:SH+4])
os.makedirs(f"{wd}/fr", exist_ok=True)
for j, fr in enumerate(out):
    cv2.imwrite(f"{wd}/fr/f{j:04d}.png", (np.clip(lin2srgb(fr), 0, 1)*255+0.5).astype(np.uint8)[:, :, ::-1])
subprocess.run(["ffmpeg", "-v", "error", "-y", "-framerate", str(FPS), "-i", f"{wd}/fr/f%04d.png", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", outmp4], check=True)
print("frames", len(out))
