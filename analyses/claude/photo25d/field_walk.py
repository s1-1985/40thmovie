#!/usr/bin/env python3
"""Place player cutouts on one procedural football field and fly a camera
slowly along it ("six years on one field").

Each cutout is a billboard: an upright card that always faces the camera, so it
is never seen edge-on and never looks thin.  Its height in metres comes from the
plan (grade -> typical height), its feet stand on the grass with a soft contact
shadow.  A cutout whose legs are cut off in the photo stands
right beside the camera path, so it only enters the frame from the side when the
photo stands behind a low pitch-side board ("board": {"w":1.8,"h":0.75}) that
hides the cut line, and "base_y" lifts the card so the head is at standing height.

usage: field_walk.py plan.json out.mp4 [--w 1280 --h 720 --fps 24 --ss 2]
plan.json: {"seconds": 24, "speed": 2.4, "cam_h": 1.05,
            "cutouts": [{"png": "...", "height": 1.15, "x": -2.2, "z": 7.0,
                         "label": "1年生", "base_y": 0, "board": null}, ...]}
"""
import argparse, json, math, subprocess
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("plan"); ap.add_argument("out")
ap.add_argument("--w", type=int, default=1280); ap.add_argument("--h", type=int, default=720)
ap.add_argument("--fps", type=int, default=24); ap.add_argument("--ss", type=int, default=2)
ap.add_argument("--font", default="/usr/share/fonts/opentype/ipafont-gothic/ipag.ttf")
ap.add_argument("--frames", help="a,b: render only frames a..b-1 (for previews)")
a = ap.parse_args()
P = json.load(open(a.plan))
W, H = a.w * a.ss, a.h * a.ss
HFOV = math.radians(P.get("hfov", 62.0))
f = (W / 2) / math.tan(HFOV / 2)
N = int(P["seconds"] * a.fps)
rng = np.random.default_rng(7)

# ---------- textures
T = 1024
grain = cv2.GaussianBlur(rng.normal(0, 1, (T, T)).astype(np.float32), (0, 0), 1.2)
grain += 0.5 * cv2.resize(cv2.GaussianBlur(rng.normal(0, 1, (T // 16, T // 16)).astype(np.float32), (0, 0), 1.5), (T, T))
grain /= grain.std()
GRASS_A = np.array([62, 128, 52], np.float32)[::-1]   # BGR
GRASS_B = np.array([74, 145, 60], np.float32)[::-1]
SKY_TOP = np.array([235, 190, 140], np.float32)      # BGR (light blue)
SKY_HOR = np.array([245, 235, 225], np.float32)
FOG = np.array([215, 222, 210], np.float32)

def smooth(t):  # 0..1 ease
    t = min(max(t, 0.0), 1.0); return t * t * (3 - 2 * t)

def cam_at(t):
    """camera position and yaw for time t (s); slow forward drift with a gentle weave"""
    sp = P.get("speed", 2.4)
    # ease in for the first 2 s and out for the last 3 s so the move starts and settles softly
    T_ = P["seconds"]; ti, to = 2.0, 3.0
    vmax = 1.0
    def dist(tt):
        if tt < ti: return sp * tt * tt / (2 * ti)
        d = sp * ti / 2
        if tt < T_ - to: return d + sp * (tt - ti)
        d += sp * (T_ - to - ti); u = tt - (T_ - to)
        return d + sp * (u - u * u / (2 * to))
    z = dist(t)
    x = P.get("weave", 0.6) * math.sin(2 * math.pi * z / P.get("weave_len", 22.0))
    dz = 0.05; x2 = P.get("weave", 0.6) * math.sin(2 * math.pi * (z + dz) / P.get("weave_len", 22.0))
    yaw = math.atan2(x2 - x, dz) * 0.8
    return np.array([x, P.get("cam_h", 1.05), z]), yaw

def basis(yaw, pitch):
    cy, sy, cp, sp_ = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    fwd = np.array([sy * cp, sp_, cy * cp]); right = np.array([cy, 0, -sy])
    up = np.cross(fwd, right)
    return right, up, fwd

def project(Pw, C, R, U, F):
    d = Pw - C; zc = d @ F
    return np.array([W / 2 + f * (d @ R) / zc, H / 2 - f * (d @ U) / zc]), zc

xs, ys = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)

def background(C, R, U, F):
    dx = (xs - W / 2) / f; dy = -(ys - H / 2) / f
    D = F[None, None] + dx[..., None] * R[None, None] + dy[..., None] * U[None, None]
    img = np.zeros((H, W, 3), np.float32)
    down = D[..., 1] < -1e-4
    s = np.where(down, -C[1] / np.where(down, D[..., 1], -1), 0)
    gx = C[0] + s * D[..., 0]; gz = C[2] + s * D[..., 2]
    # grass: mowing stripes every 5 m along the field, fine grain, field lines
    stripe = (np.floor(gz / 5.0) % 2)[..., None]
    col = GRASS_A * (1 - stripe) + GRASS_B * stripe
    u = ((gx * 160) % T).astype(np.int32); v = ((gz * 160) % T).astype(np.int32)
    g = grain[v, u][..., None]
    fade = np.exp(-s / 25.0)[..., None]                       # grain fades with distance (no aliasing)
    col = col * (1 + 0.10 * g * fade)
    line = np.zeros_like(gx)
    for lx in (-11.0, 11.0):
        line = np.maximum(line, np.clip(1 - np.abs(gx - lx) / 0.06, 0, 1))
    for lz in P.get("cross_lines", [30.0]):
        line = np.maximum(line, np.clip(1 - np.abs(gz - lz) / 0.06, 0, 1))
    if "circle_z" in P:
        r = np.hypot(gx, gz - P["circle_z"])
        line = np.maximum(line, np.clip(1 - np.abs(r - 4.5) / 0.06, 0, 1))
    col = col * (1 - 0.85 * line[..., None]) + 235 * 0.85 * line[..., None]
    fogk = (1 - np.exp(-s / 70.0))[..., None]
    col = col * (1 - fogk) + FOG * fogk
    # sky with a distant tree line
    el = np.arctan2(D[..., 1], np.hypot(D[..., 0], D[..., 2]))
    az = np.arctan2(D[..., 0], D[..., 2])
    sky = SKY_HOR + (SKY_TOP - SKY_HOR) * np.clip(el / 0.5, 0, 1)[..., None]
    tree_h = 0.035 + 0.012 * np.sin(az * 23) + 0.008 * np.sin(az * 57 + 1) + 0.004 * np.sin(az * 131)
    tree = (el < tree_h) & ~down
    sky = np.where(tree[..., None], np.array([70, 105, 80], np.float32) * 0.75 + FOG * 0.25, sky)
    img = np.where(down[..., None], col, sky)
    return img

def load_cut(c):
    im = cv2.imread(c["png"], cv2.IMREAD_UNCHANGED).astype(np.float32)
    rgb, al = im[..., :3], im[..., 3:] / 255
    if c.get("normalize", True):          # light auto-levels on the player only (prototype colour pass)
        m = al[..., 0] > 0.5
        for ch in range(3):
            lo, hi = np.percentile(rgb[..., ch][m], [1, 99.5])
            st = (rgb[..., ch] - lo) * 255 / max(hi - lo, 1)
            rgb[..., ch] = 0.5 * rgb[..., ch] + 0.5 * st.clip(0, 255)
    # premultiply, and pull a dark matte line in by one pixel (kills light fringes)
    al = cv2.erode(al, np.ones((3, 3), np.uint8))[..., None] if al.ndim == 3 else al
    al = cv2.GaussianBlur(al, (0, 0), 0.8)[..., None]
    return rgb * al, al

cuts = []
for c in P["cutouts"]:
    rgb, al = load_cut(c)
    cuts.append(dict(c, rgb=rgb, al=al, aspect=rgb.shape[1] / rgb.shape[0]))
    if c.get("board"):   # low board 0.3 m in front of the player, facing down the field
        b = c["board"]; bw_, bh_ = int(b["w"] * 200), int(b["h"] * 200)
        tex = np.zeros((bh_, bw_, 3), np.float32); tex[:] = (25, 25, 25)
        sw = max(4, bw_ // 12)
        for k in range(0, bw_, 2 * sw): tex[:, k:k + sw] = (20, 200, 240)
        tex[:int(bh_ * 0.12)] = (240, 240, 240)
        cuts.append(dict(kind="board", x=c["x"], z=c["z"] - 0.3, w=b["w"], h=b["h"], rgb=tex,
                         al=np.ones((bh_, bw_, 1), np.float32)))

font = ImageFont.truetype(a.font, int(34 * a.ss))
pitch = math.radians(P.get("pitch_deg", -4.0))
proc = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{a.w}x{a.h}",
                         "-r", str(a.fps), "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", a.out],
                        stdin=subprocess.PIPE)
fr = range(N) if not a.frames else range(*map(int, a.frames.split(",")))
for i in fr:
    t = i / a.fps
    C, yaw = cam_at(t)
    R, U, F = basis(yaw, pitch)
    img = background(C, R, U, F)
    order = sorted(cuts, key=lambda c: -((np.array([c["x"], 0, c["z"]]) - C) @ F))
    label = None
    for c in order:
        if c.get("kind") == "board":
            q = [np.array([c["x"] + sx * c["w"] / 2, yy, c["z"]]) for sx, yy in ((-1, 0), (1, 0), (1, c["h"]), (-1, c["h"]))]
            if min((qq - C) @ F for qq in q) < 0.25: continue
            dstq = np.float32([project(qq, C, R, U, F)[0] for qq in q])
            hb, wb = c["rgb"].shape[:2]
            Mq = cv2.getPerspectiveTransform(np.float32([[0, hb], [wb, hb], [wb, 0], [0, 0]]), dstq)
            rgb = cv2.warpPerspective(c["rgb"], Mq, (W, H), flags=cv2.INTER_LINEAR)
            al = cv2.warpPerspective(c["al"][..., 0], Mq, (W, H), flags=cv2.INTER_LINEAR)[..., None]
            img = img * (1 - al) + rgb * al
            continue
        foot = np.array([c["x"], c.get("base_y", 0.0), c["z"]])
        dvec = np.array([c["x"], 0.0, c["z"]]) - C; zc = dvec @ F
        if zc < 0.25: continue
        # billboard faces the camera: its width axis is perpendicular to the camera->card line in the ground plane
        to = np.array([dvec[0], 0, dvec[2]]); to /= np.linalg.norm(to)
        side = np.array([to[2], 0, -to[0]])
        hgt = c["height"]; wid = hgt * c["aspect"]
        p_bl, _ = project(foot - side * wid / 2, C, R, U, F)
        p_br, _ = project(foot + side * wid / 2, C, R, U, F)
        p_tl, _ = project(foot - side * wid / 2 + np.array([0, hgt, 0]), C, R, U, F)
        h0, w0 = c["rgb"].shape[:2]
        src = np.float32([[0, h0], [w0, h0], [0, 0]]); dst = np.float32([p_bl, p_br, p_tl])
        bw = abs(p_br[0] - p_bl[0])
        if bw < 2 or max(p_bl[0], p_br[0]) < -50 or min(p_bl[0], p_br[0]) > W + 50: continue
        M = cv2.getAffineTransform(src, dst)
        # contact shadow: a soft ellipse on the ground around the feet
        if not c.get("base_y"):
            ctr, _ = project(foot + np.array([0.15, 0, 0.12]), C, R, U, F)
            ax_, _ = project(foot + np.array([0.15, 0, 0.12]) + side * wid * 0.42, C, R, U, F)
            ay_, _ = project(foot + np.array([0.15, 0, 0.12]) + to * 0.35, C, R, U, F)
            rx = max(1, int(np.hypot(*(ax_ - ctr)))); ry = max(1, int(abs(ay_[1] - ctr[1])) + 1)
            sh = np.zeros((H, W), np.float32)
            cv2.ellipse(sh, (int(ctr[0]), int(ctr[1])), (rx, ry), 0, 0, 360, 1.0, -1)
            sh = cv2.GaussianBlur(sh, (0, 0), max(1.0, rx * 0.25))
            img *= (1 - 0.45 * sh)[..., None]
        interp = cv2.INTER_AREA if bw < w0 else cv2.INTER_CUBIC
        rgb = cv2.warpAffine(c["rgb"], M, (W, H), flags=interp, borderValue=0)
        al = cv2.warpAffine(c["al"][..., 0], M, (W, H), flags=interp, borderValue=0)[..., None].clip(0, 1)
        dist = np.linalg.norm(dvec)
        fogk = 1 - math.exp(-dist / 70.0)
        rgb = rgb * (1 - fogk) + FOG * al * fogk
        img = img * (1 - al) + rgb
        if c.get("label") and 3.0 < dist < 14.0:
            label = (c["label"], smooth((14.0 - dist) / 3.0) * smooth((dist - 3.0) / 2.0))
    out = cv2.resize(img.clip(0, 255).astype(np.uint8), (a.w, a.h), interpolation=cv2.INTER_AREA)
    if label and label[1] > 0.01:
        pil = Image.fromarray(out[..., ::-1]); ov = Image.new("RGBA", pil.size, (0, 0, 0, 0))
        dr = ImageDraw.Draw(ov); fnt = ImageFont.truetype(a.font, 34)
        dr.text((48, a.h - 80), label[0], font=fnt, fill=(255, 255, 255, int(230 * label[1])),
                stroke_width=2, stroke_fill=(0, 0, 0, int(120 * label[1])))
        out = np.asarray(Image.alpha_composite(pil.convert("RGBA"), ov).convert("RGB"))[..., ::-1].copy()
    proc.stdin.write(out.tobytes())
proc.stdin.close(); proc.wait()
print("wrote", a.out, len(fr), "frames")
