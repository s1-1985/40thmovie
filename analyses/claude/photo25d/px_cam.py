"""2.5D parallax render driven by cfg.json. px_cam.py photo dir cfg.json outdir [mask]"""
import sys, os, math, numpy as np, cv2, bpy
from scipy.ndimage import gaussian_filter
photo, d, cfgp, out = sys.argv[1:5]; MASKMODE = len(sys.argv) > 5
PASS = os.environ.get("PX_PASS", "full")   # full | bg (background plate only) | matte (people white on black): soft_edge.py composites them
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json; C = json.load(open(cfgp))
import os; os.makedirs(out, exist_ok=True)
img = cv2.imread(photo); H, W = img.shape[:2]; F = float(C.get('F', 4800.0))
z = np.load(f"{d}/z.npy"); zbg = np.load(f"{d}/zbg.npy"); fg = np.load(f"{d}/fg.npy")
plate = cv2.imread(f"{d}/plate.png")
for (dx, dy) in C.get("drop_px", []):   # remove the subject at this pixel (e.g. the first hero of a CHAIN, replaced by a slide wipe)
    _, l0 = cv2.connectedComponents(fg.astype(np.uint8)); k = l0[dy, dx]
    if k: fg = np.where(l0 == k, 0, fg)
# fg depth: flatten toward per-subject median to avoid wobble
n, lab = cv2.connectedComponents(fg.astype(np.uint8))
zf = z.copy()
if C.get("flat", "component") == "local":   # people overlapping in the photo at different depths stay separate
    from scipy.ndimage import median_filter
    zs = cv2.resize(np.where(fg > 0, z, np.nan).astype(np.float32), (W // 4, H // 4), interpolation=cv2.INTER_NEAREST)
    loc = cv2.resize(median_filter(np.where(np.isnan(zs), 1e3, zs), size=15), (W, H), interpolation=cv2.INTER_LINEAR)
    m = (fg > 0) & (loc < 500); zf[m] = loc[m] + 0.5 * (z[m] - loc[m])
else:
    for i in range(1, n):
        m = lab == i; med = np.median(z[m]); zf[m] = med + 0.5 * (z[m] - med)
zf = gaussian_filter(zf, 1.5)
fge = cv2.erode(fg.astype(np.uint8), np.ones((5, 5), np.uint8))
def tex(name, arr):
    p = f"{out}/{name}.png"; cv2.imwrite(p, arr)
    im = bpy.data.images.load(p); im.colorspace_settings.name = "sRGB"
    m = bpy.data.materials.new(name); m.use_nodes = True
    t = m.node_tree.nodes.new("ShaderNodeTexImage"); t.image = im; t.interpolation = "Linear"
    m.node_tree.links.new(t.outputs[0], m.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    return m
def mesh(name, zz, valid, mat, step=3, jump=0.10):
    ys, xs = np.mgrid[0:H:step, 0:W:step]; h, w = ys.shape
    Z = zz[ys, xs]; X = (xs - W / 2) / F * Z; Y = -(ys - H / 2) / F * Z
    verts = np.stack([X, Z, Y], -1).reshape(-1, 3)
    idx = np.arange(h * w).reshape(h, w)
    a, b, c, e = idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]
    v = valid[ys, xs]; ok = v[:-1, :-1] & v[:-1, 1:] & v[1:, 1:] & v[1:, :-1]
    zs = np.stack([Z[:-1, :-1], Z[:-1, 1:], Z[1:, 1:], Z[1:, :-1]]); rng = (zs.max(0) - zs.min(0)) / zs.mean(0)
    ok &= rng < jump
    faces = np.stack([a[ok], b[ok], c[ok], e[ok]], -1)
    me = bpy.data.meshes.new(name); me.from_pydata(verts.tolist(), [], faces.tolist()); me.update()
    uv = me.uv_layers.new(); li = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", li)
    uvs = np.stack([(xs.reshape(-1)[li]) / W, 1 - (ys.reshape(-1)[li]) / H], -1).astype(np.float32)
    uv.data.foreach_set("uv", uvs.reshape(-1))
    ob = bpy.data.objects.new(name, me); bpy.context.collection.objects.link(ob); me.materials.append(mat)
bpy.ops.wm.read_factory_settings(use_empty=True)
P = int(C.get('pad', 900))
def bgpad():
    pl = cv2.copyMakeBorder(plate, P, P, P, P, cv2.BORDER_REFLECT)
    zb = cv2.copyMakeBorder(zbg.astype(np.float32), P, P, P, P, cv2.BORDER_REPLICATE)
    m = np.zeros(pl.shape[:2], np.float32); m[P:-P, P:-P] = 1
    m = cv2.GaussianBlur(1 - m, (0, 0), 60)[..., None]
    pl = (pl * (1 - m) + cv2.GaussianBlur(pl, (0, 0), 25) * m).astype(np.uint8)
    Hp, Wp = pl.shape[:2]; step = 6
    ys, xs = np.mgrid[0:Hp:step, 0:Wp:step]; h, w = ys.shape
    Z = zb[ys, xs]; X = (xs - P - W / 2) / F * Z; Y = -(ys - P - H / 2) / F * Z
    verts = np.stack([X, Z, Y], -1).reshape(-1, 3)
    idx = np.arange(h * w).reshape(h, w)
    faces = np.stack([idx[:-1, :-1], idx[:-1, 1:], idx[1:, 1:], idx[1:, :-1]], -1).reshape(-1, 4)
    me = bpy.data.meshes.new("bg"); me.from_pydata(verts.tolist(), [], faces.tolist()); me.update()
    uv = me.uv_layers.new(); li = np.empty(len(me.loops), np.int32); me.loops.foreach_get("vertex_index", li)
    uvs = np.stack([(xs.reshape(-1)[li]) / Wp, 1 - (ys.reshape(-1)[li]) / Hp], -1).astype(np.float32)
    uv.data.foreach_set("uv", uvs.reshape(-1))
    ob = bpy.data.objects.new("bg", me); bpy.context.collection.objects.link(ob); me.materials.append(tex("plate", np.zeros_like(pl) if (MASKMODE or PASS == "matte") else pl))
bgpad()
if MASKMODE:
    MASK = np.zeros_like(img)
    if "faces" in C:   # every face, each in its own grey level 30*(i+1) so face_paste_all.py can tell them apart
        for i, (fx_, fy_, rx_, ry_) in enumerate(C["faces"]):
            cv2.ellipse(MASK, (fx_, fy_), (rx_, ry_), 0, 0, 360, (30 * (i + 1),) * 3, -1)
    else:
        fx_, fy_, rx_, ry_ = C["face"]; cv2.ellipse(MASK, (fx_, fy_), (rx_, ry_), 0, 0, 360, (255, 255, 255), -1)
if PASS != "bg":
    mesh("fg", zf, fge.astype(bool), tex("photo", MASK if MASKMODE else (np.full_like(img, 255) if PASS == "matte" else img)), step=2, jump=0.06)
sc = bpy.context.scene; sc.render.engine = "BLENDER_WORKBENCH"
sh = sc.display.shading; sh.light = "FLAT"; sh.color_type = "TEXTURE"; sh.show_object_outline = False
try: sc.display.render_aa = "8"
except Exception: pass
sc.view_settings.view_transform = "Standard"
sc.render.resolution_x, sc.render.resolution_y = 960, 640

from mathutils import Matrix, Vector
cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); bpy.context.collection.objects.link(cam); sc.camera = cam
cam.data.sensor_width = 36; cam.data.clip_start = 0.05; cam.data.clip_end = 200
FR = 144; sc.frame_start, sc.frame_end = 1, FR
import campath as CP
P = CP.setup(C, W, H); FR = P["FR"]
def path(t): return CP.path(C, P, t)
for f in range(FR):
    t = f/(FR-1)
    p, tgt, roll, y = path(t)
    Zl = P['Zl']
    fwd = tgt-p; fwd/=np.linalg.norm(fwd)
    right = np.cross(fwd,[0,0,1]); right/=np.linalg.norm(right); up=np.cross(right,fwd)
    r2 = right*math.cos(roll)+up*math.sin(roll); u2 = -right*math.sin(roll)+up*math.cos(roll)
    M = Matrix(((r2[0],u2[0],-fwd[0]),(r2[1],u2[1],-fwd[1]),(r2[2],u2[2],-fwd[2]))).to_4x4(); M.translation = Vector(p)
    cam.matrix_world = M
    base = F*36.0/W
    cam.data.lens = 1.12*max(80.0, min(base, 1.15*base*(1 - y/Zl)))
    cam.data.lens *= C.get('zoom', 1.0)**t
    if C['move'] in ('EMERGE', 'CHAIN'): cam.data.lens = C.get('lens0', 60.0) + (C.get('lens1', 135.0)-C.get('lens0', 60.0))*CP.sm(t/0.6)   # push-zoom: lens grows at a constant rate so the background also flows forward
    sc.render.filepath = f"{out}/f{f:03d}.png"; bpy.ops.render.render(write_still=True)
