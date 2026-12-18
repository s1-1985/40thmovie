"""Layered-artwork orbit transition (Blender, Cycles).
Picture A = stack of colour/part layers at a constant pitch, built so camera 1 (front) sees the original exactly.
Picture B = smaller layered stack hidden behind A's opaque parts, facing the orbit angle THB.
Camera: hold A front -> orbit around the stack's central vertical axis (layers separate, B appears in the gaps/behind)
-> dolly into B until camera 2 sees B exactly -> hold.
usage: layer_orbit.py A_dir B_dir out_dir [--check]"""
import bpy, sys, os, json, math, numpy as np
from mathutils import Vector
argv = sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else sys.argv[1:]
A_DIR, B_DIR, OUT = argv[0], argv[1], argv[2]; CHECK = "--check" in argv
P = dict(W_IMG=3.5556, FOCAL=50.0, SENSOR=36.0, PITCH=0.08, THB=35.0, SB=0.16,
         BX=None, BZ=None, BY=0.62, F_HOLD1=24, F_ORBIT=48, F_DOLLY=40, F_HOLD2=32, FPS=24)
for a in argv:
    if "=" in a: k, v = a.split("="); P[k] = float(v)
os.makedirs(OUT, exist_ok=True)
metaA = json.load(open(f"{A_DIR}/meta.json")); metaB = json.load(open(f"{B_DIR}/meta.json"))
W, H = metaA["W"], metaA["H"]; WI = P["W_IMG"]; HI = WI*H/W
D1 = P["FOCAL"]/P["SENSOR"]*WI
srgb2lin = lambda c: ((c/255+0.055)/1.055)**2.4 if c/255 > 0.04045 else c/255/12.92
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
sc.render.engine = "CYCLES"; sc.cycles.samples = int(P.get("SAMPLES", 8)); sc.cycles.use_denoising = False
sc.cycles.transparent_max_bounces = 64; sc.cycles.max_bounces = 0
sc.view_settings.view_transform = "Standard"; sc.view_settings.look = "None"
sc.render.resolution_x, sc.render.resolution_y = W, H; sc.render.fps = int(P["FPS"])
sc.render.filter_size = 0.75
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True
bgc = [srgb2lin(c) for c in metaA["bg"]]
w.node_tree.nodes["Background"].inputs[0].default_value = (*bgc, 1); w.node_tree.nodes["Background"].inputs[1].default_value = 1

def layer_plane(path, name):
    img = bpy.data.images.load(path); img.colorspace_settings.name = "sRGB"; img.alpha_mode = "STRAIGHT"
    bpy.ops.mesh.primitive_plane_add(size=1); ob = bpy.context.object; ob.name = name
    ob.rotation_euler = (math.radians(90), 0, 0)          # XZ plane, normal -Y
    m = bpy.data.materials.new(name); m.use_nodes = True; nt = m.node_tree; n = nt.nodes; l = nt.links
    for x in list(n):
        if x.type != "OUTPUT_MATERIAL": n.remove(x)
    tex = n.new("ShaderNodeTexImage"); tex.image = img; tex.interpolation = "Linear"
    em = n.new("ShaderNodeEmission"); tr = n.new("ShaderNodeBsdfTransparent"); mix = n.new("ShaderNodeMixShader")
    l.new(tex.outputs["Color"], em.inputs["Color"]); l.new(tex.outputs["Alpha"], mix.inputs["Fac"])
    l.new(tr.outputs[0], mix.inputs[1]); l.new(em.outputs[0], mix.inputs[2])
    l.new(mix.outputs[0], n["Material Output"].inputs["Surface"]); ob.data.materials.append(m)
    return ob

def build_stack(d, meta, center, normal_ang, scale, cam_dist, tag):
    """stack centred at `center`, facing direction rotated by normal_ang (deg) about Z from -Y.
    Layer 0 (front) nearest the camera. Each layer is shifted along the view ray of its own
    reference camera (distance cam_dist*scale) and scaled so that camera sees the flat picture."""
    N = len(meta["layers"]); c = (N-1)/2; a = math.radians(normal_ang)
    nrm = Vector((math.sin(a), -math.cos(a), 0))           # points toward the reference camera
    Dref = cam_dist
    obs = []
    for i, L in enumerate(meta["layers"]):
        off = (i - c)*P["PITCH"]*scale                       # >0 = farther from camera
        k = (Dref + off)/Dref
        ob = layer_plane(f"{d}/{L['file']}", f"{tag}{i}")
        ob.scale = (WI*scale*k, HI*scale*k, 1)
        ob.location = Vector(center) - nrm*off
        ob.rotation_euler = (math.radians(90), 0, a)
        obs.append(ob)
    return obs, nrm

# --- A at origin, reference camera 1 at distance D1 on -Y
build_stack(A_DIR, metaA, (0, 0, 0), 0.0, 1.0, D1, "A")
# --- place B: hidden behind A's opaque figure from camera 1, near the edge that the orbit reveals
import cv2
figA = cv2.imread(f"{A_DIR}/figmask.png", 0) > 0
figB = cv2.imread(f"{B_DIR}/figmask.png", 0) > 0
SB, THB, BY = P["SB"], math.radians(P["THB"]), P["BY"]
ys, xs = np.nonzero(figB); bw = (xs.max()-xs.min())/W*WI*SB*math.cos(THB); bh = (ys.max()-ys.min())/H*HI*SB
bcx = ((xs.max()+xs.min())/2/W-0.5)*WI*SB; bcz = -((ys.max()+ys.min())/2/H-0.5)*HI*SB
if P["BX"] is None:
    er = cv2.erode(figA.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    pr = D1/(D1+BY); best = None
    for zz in np.linspace(-HI/2, HI/2, 60):
        for xx in np.linspace(-WI/2, WI/2, 120):
            # footprint of B's figure as seen from camera 1 (projected to the y=0 picture plane)
            x0, x1 = (xx+bcx*math.cos(THB)-bw/2)*pr, (xx+bcx*math.cos(THB)+bw/2)*pr
            z1, z0 = (zz+bcz+bh/2)*pr, (zz+bcz-bh/2)*pr
            px0, px1 = int((x0/WI+0.5)*W), int((x1/WI+0.5)*W); py0, py1 = int((0.5-z1/HI)*H), int((0.5-z0/HI)*H)
            if px0 < 0 or py0 < 0 or px1 >= W or py1 >= H: continue
            if er[py0:py1, px0:px1].all():
                score = xx  # prefer the right edge (revealed by a rightward orbit)
                if best is None or score > best[0]: best = (score, xx, zz)
    if best is None: raise SystemExit("no hidden placement for B; lower SB")
    P["BX"], P["BZ"] = best[1], best[2]
PB = (P["BX"], BY, P["BZ"])
D2 = D1*SB
_, nB = build_stack(B_DIR, metaB, PB, P["THB"], SB, D2, "B")
cam2 = Vector(PB) + nB*D2
print("B at", PB, "cam2", tuple(round(v, 3) for v in cam2), "D1", round(D1, 3))

# --- camera animation
cd = bpy.data.cameras.new("cam"); cd.lens = P["FOCAL"]; cd.sensor_width = P["SENSOR"]; cd.sensor_fit = "HORIZONTAL"
cd.clip_start = 0.01
cam = bpy.data.objects.new("cam", cd); sc.collection.objects.link(cam); sc.camera = cam
def look(pos, tgt):
    d = Vector(tgt) - Vector(pos); return d.to_track_quat("-Z", "Y").to_euler()
f1 = int(P["F_HOLD1"]); f2 = f1+int(P["F_ORBIT"]); f3 = f2+int(P["F_DOLLY"]); f4 = f3+int(P["F_HOLD2"])
ease = lambda t: t*t*(3-2*t)
TH_ORB = THB
orbit_end = Vector((D1*math.sin(TH_ORB), -D1*math.cos(TH_ORB), 0))
frames = []
for f in range(0, f4):
    if f < f1: pos, tgt = Vector((0, -D1, 0)), Vector((0, 0, 0))
    elif f < f2:
        t = ease((f-f1)/(f2-f1)); th = TH_ORB*t
        pos, tgt = Vector((D1*math.sin(th), -D1*math.cos(th), 0)), Vector((0, 0, 0))
    elif f < f3:
        t = ease((f-f2)/(f3-f2))
        pos = orbit_end.lerp(cam2, t); tgt = Vector((0, 0, 0)).lerp(Vector(PB), t)
        # keep looking along the B normal at the end so B is exactly front-on
        if t > 0: tgt = pos + ((Vector((0,0,0))-orbit_end).normalized().lerp(-nB, t)).normalized()
    else: pos, tgt = cam2, Vector(PB)
    cam.location = pos; cam.rotation_euler = look(pos, tgt if f >= f3 or f < f2 else tgt)
    cam.keyframe_insert("location", frame=f); cam.keyframe_insert("rotation_euler", frame=f)
sc.frame_start, sc.frame_end = 0, f4-1
for fc in cam.animation_data.action.fcurves if hasattr(cam.animation_data.action, "fcurves") else []:
    for k in fc.keyframe_points: k.interpolation = "LINEAR"
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(f"{OUT}/layer_orbit.blend"))
sc.render.filepath = f"{OUT}/f"; sc.render.image_settings.file_format = "PNG"
if CHECK:
    for f in (0, f1+int(P["F_ORBIT"]*0.5), f2, f2+int(P["F_DOLLY"]*0.5), f4-1):
        sc.frame_set(f); sc.render.filepath = f"{OUT}/chk_{f:03d}.png"; bpy.ops.render.render(write_still=True)
else:
    bpy.ops.render.render(animation=True)
json.dump({k: v for k, v in P.items()}, open(f"{OUT}/params.json", "w"))
