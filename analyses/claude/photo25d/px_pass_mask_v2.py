"""2.5D parallax render. px_render.py photo dir variant outdir  (variant: arc|push)"""
import sys, math, numpy as np, cv2, bpy
from scipy.ndimage import gaussian_filter
photo, d, variant, out = sys.argv[1:5]
import os; os.makedirs(out, exist_ok=True)
img = cv2.imread(photo); H, W = img.shape[:2]; F = 4800.0
z = np.load(f"{d}/z.npy"); zbg = np.load(f"{d}/zbg.npy"); fg = np.load(f"{d}/fg.npy")
plate = cv2.imread(f"{d}/plate.png")
# fg depth: flatten toward per-subject median to avoid wobble
n, lab = cv2.connectedComponents(fg.astype(np.uint8))
zf = z.copy()
for i in range(1, n):
    m = lab == i; med = np.median(z[m]); zf[m] = med + 0.5 * (z[m] - med)
zf = gaussian_filter(zf, 1.5)
MASK = np.zeros_like(img); cv2.ellipse(MASK,(641,140),(48,72),0,0,360,(255,255,255),-1)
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
P = 480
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
    ob = bpy.data.objects.new("bg", me); bpy.context.collection.objects.link(ob); me.materials.append(tex("plate", np.zeros_like(pl)))
bgpad()
mesh("fg", zf, fge.astype(bool), tex("photo", MASK), step=2, jump=0.06)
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
def sm(x): x=min(max(x,0),1); return x*x*(3-2*x)
for f in range(FR):
    t = f/(FR-1)
    from scipy.interpolate import PchipInterpolator
    y = float(PchipInterpolator([0,0.25,0.5,0.75,1.0],[0,3.3,6.9,10.4,13.4])(t))
    x = 0.85*sm(y/7.0) - 0.2*sm((y-11.0)/3.0)
    z = 0.50*sm(y/8.0) - 0.25*sm((y-11.0)/3.0)
    p = np.array([x, y, z])
    g = sm((y-5.5)/6.5)
    hero = np.array([0.05, 10.8, 0.45*sm(y/5.0)]); far = np.array([0.3, 24.0, 0.15])
    tgt = hero*(1-g) + far*g
    fwd = tgt-p; fwd/=np.linalg.norm(fwd)
    roll = math.radians(14.0*sm(t/0.7))
    right = np.cross(fwd,[0,0,1]); right/=np.linalg.norm(right); up=np.cross(right,fwd)
    r2 = right*math.cos(roll)+up*math.sin(roll); u2 = -right*math.sin(roll)+up*math.cos(roll)
    M = Matrix(((r2[0],u2[0],-fwd[0]),(r2[1],u2[1],-fwd[1]),(r2[2],u2[2],-fwd[2]))).to_4x4(); M.translation = Vector(p)
    cam.matrix_world = M
    cam.data.lens = max(58.0, 6.9*(21.5-y)) if y>0 else 135.0*1.0
    cam.data.lens = 1.12*max(80.0, min(135.0, 7.2*(21.5-y)))
    sc.render.filepath = f"{out}/f{f:03d}.png"; bpy.ops.render.render(write_still=True)
