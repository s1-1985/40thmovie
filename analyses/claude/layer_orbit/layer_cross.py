"""Layered-artwork CROSS transition: A and B are full-size layer stacks sharing one space, B turned ~80 deg.\n(v1 docstring follows)\nLayered-artwork orbit transition (Blender, Cycles).
Picture A = stack of colour/part layers at a constant pitch, built so camera 1 (front) sees the original exactly.
Picture B = smaller layered stack hidden behind A's opaque parts, facing the orbit angle THB.
Camera: hold A front -> orbit around the stack's central vertical axis (layers separate, B appears in the gaps/behind)
-> dolly into B until camera 2 sees B exactly -> hold.
usage: layer_orbit.py A_dir B_dir out_dir [--check]"""
import bpy, sys, os, json, math, numpy as np
from mathutils import Vector
argv = sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else sys.argv[1:]
A_DIR, B_DIR, OUT = argv[0], argv[1], argv[2]; CHECK = "--check" in argv
P = dict(W_IMG=3.5556, FOCAL=50.0, SENSOR=36.0, PITCH=0.08, THB=80.0, SB=1.0,
         BX=-0.6, BZ=0.0, BY=-0.4, F_HOLD1=24, F_ORBIT=48, F_DOLLY=30, F_HOLD2=30, FPS=24)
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
# --- B: full-size stack crossing A, rotated THB about the vertical axis (placement from place_cross.py)
PB = (P.get("BX", -0.6), P.get("BY", -0.4), P.get("BZ", 0.0))
_, nB = build_stack(B_DIR, metaB, PB, P["THB"], 1.0, D1, "B")
cam2 = Vector(PB) + nB*D1
print("B at", PB, "cam2", tuple(round(v, 3) for v in cam2), "D1", round(D1, 3))

# --- camera animation
cd = bpy.data.cameras.new("cam"); cd.lens = P["FOCAL"]; cd.sensor_width = P["SENSOR"]; cd.sensor_fit = "HORIZONTAL"
cd.clip_start = 0.01
cam = bpy.data.objects.new("cam", cd); sc.collection.objects.link(cam); sc.camera = cam
def look(pos, tgt):
    d = Vector(tgt) - Vector(pos); return d.to_track_quat("-Z", "Y").to_euler()
f1 = int(P["F_HOLD1"]); f2 = f1+int(P["F_ORBIT"]); f3 = f2+int(P["F_DOLLY"]); f4 = f3+int(P["F_HOLD2"])
ease = lambda t: t*t*(3-2*t)
TH = math.radians(P["THB"]); RMAX = P.get("RMAX", 1.35)
for f in range(0, f4):
    if f < f1:
        pos, tgt = Vector((0, -D1, 0)), Vector((0, 0, 0))
    elif f < f2:   # orbit around the vertical axis through the centre of A's layer stack, pulling back a little
        t = ease((f-f1)/(f2-f1)); th = TH*t; r = D1*(1+(RMAX-1)*math.sin(math.pi*t/1.0 if t < 1 else 0)*0+ (RMAX-1)*t)
        pos, tgt = Vector((r*math.sin(th), -r*math.cos(th), 0)), Vector((0, 0, 0))
    elif f < f3:   # zoom: push in to the exact front of B
        t = ease((f-f2)/(f3-f2)); p0 = Vector((RMAX*D1*math.sin(TH), -RMAX*D1*math.cos(TH), 0))
        pos = p0.lerp(cam2, t); tgt = Vector((0, 0, 0)).lerp(Vector(PB), t)
    else:
        pos, tgt = cam2, Vector(PB)
    cam.location = pos; cam.rotation_euler = look(pos, tgt)
    cam.keyframe_insert("location", frame=f); cam.keyframe_insert("rotation_euler", frame=f)
sc.frame_start, sc.frame_end = 0, f4-1
for fc in cam.animation_data.action.fcurves if hasattr(cam.animation_data.action, "fcurves") else []:
    for k in fc.keyframe_points: k.interpolation = "LINEAR"
bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(f"{OUT}/layer_cross.blend"))
sc.render.filepath = f"{OUT}/f"; sc.render.image_settings.file_format = "PNG"
if CHECK:
    for f in (0, f1+int(P["F_ORBIT"]*0.25), f1+int(P["F_ORBIT"]*0.5), f1+int(P["F_ORBIT"]*0.75), f2, f4-1):
        sc.frame_set(f); sc.render.filepath = f"{OUT}/chk_{f:03d}.png"; bpy.ops.render.render(write_still=True)
else:
    bpy.ops.render.render(animation=True)
json.dump({k: v for k, v in P.items()}, open(f"{OUT}/params.json", "w"))
