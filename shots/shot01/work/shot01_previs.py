#!/usr/bin/env python3
"""
40thmovie Ver.5 integrated previs - Blender 4.2.9 headless, Workbench only.

Implements integration/previs-v5/master_instructions.md on the base of
analyses/muse/previs.py (reworked, not merged with other AIs' code):
- vertical-stripe kits, child-scale players (design heights 1.35-1.50 m)
- scenes matched to the photos: A duel / B control+press / C run /
  D #10 shield / E huddle ring (no invented centre person)
- camera: waypoints sampled independently (PCHIP) for position, target,
  roll and lens; per-frame quaternion = look_at @ roll-about-view-axis,
  sign-continuous, baked to all 240 frames so render == evaluated CSV
- Gemini speed grammar per beat (enter -> decelerate -> hold -> exit ->
  settle), measured per frame, never a global periodic time warp
- subjects on an independent clock: subtle whole-body rock (feet stay
  planted), air particles drift slowly; ground particles stay put
- Claude-style verification transplanted to THIS scene: capsule surface
  clearance on the evaluated path (with substeps), 32x18 ray sampling for
  near/mid/far layers, hero & occlusion occupancy, projected-bbox
  occupancy for face/ball macros

Usage:
  blender --background --python previs.py -- --stills     # Gate 1 stills
  blender --background --python previs.py -- --diagnose   # CSV diagnostics
  blender --background --python previs.py -- --preview    # 384x216 mp4
  blender --background --python previs.py                 # 640x360 mp4 (Gate 3, owner approval)
  blender --background --python previs.py -- --export-waypoints waypoints.json

Renderer: BLENDER_WORKBENCH only. Cycles/EEVEE are never selected.
Units: metres, Z-up, main travel +X. Frames 1..240, t=(f-1)/24.
"""

import bpy
import json
import math
import os
import sys
from mathutils import Vector, Quaternion

FPS = 24
FRAMES = 240
HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()

# ---------------------------------------------------------------------------
# Waypoints: (t_s, pos, target, roll_deg, lens_mm, beat)
# Single source of truth. Everything else (CSV, SVG, storyboard numbers)
# is generated from this table.
# ---------------------------------------------------------------------------
WAYPOINTS = [
    # A face beat 0.00-1.30: slow arc across the hero's front (SE -> E)
    (0.00, (0.68, -0.44, 1.22), (0.16, 0.04, 1.26), -10, 21, "A_FACE"),
    (0.60, (0.76, -0.14, 1.30), (0.16, 0.02, 1.30),  -7, 24, "A_FACE"),
    (1.00, (0.88, -0.42, 1.16), (0.14, 0.00, 1.22), -12, 25, "A_DESCEND"),
    (1.30, (0.94, -0.46, 0.90), (0.30, -0.20, 0.55), -20, 22, "A_DESCEND"),
    # A->B transition: drop past feet/ball, accelerate east
    (1.55, (1.05, -0.55, 0.78), (2.60, -1.08, 0.10), -24, 20, "AB_DROP"),
    (1.80, (1.70, -0.95, 0.55), (2.20, -1.02, 0.08), -14, 20, "AB_SWING"),
    (2.10, (2.60, -1.09, 0.24), (3.15, -1.22, 0.11),  -4, 22, "B_BALL_GLIDE"),
    # B face beat 2.10-3.40: rise from the ball, drift across the front
    (2.22, (2.85, -1.18, 0.55), (3.10, -1.35, 0.45),  -2, 23, "B_RISE_LOW"),
    (2.35, (3.10, -1.28, 0.78), (3.02, -1.47, 0.82),   0, 24, "B_RISE"),
    (2.70, (3.66, -1.44, 1.21), (3.05, -1.48, 1.21),   4, 26, "B_FACE"),
    (3.05, (3.62, -1.28, 1.22), (3.05, -1.48, 1.21),   6, 26, "B_FACE"),
    (3.50, (3.48, -1.01, 1.21), (3.05, -1.48, 1.21),   5, 26, "B_FACE"),
    # B->C transition: under the presser's raised arm (wipe 1)
    (3.58, (3.72, -1.22, 1.05), (3.05, -1.48, 1.21),  12, 22, "BC_LOOKBACK"),
    (3.85, (4.01, -1.08, 0.94), (4.55, 0.55, 1.22),  20, 18, "BC_APPROACH"),
    (4.05, (4.15, -0.65, 0.98), (5.81, 1.46, 1.29),  30, 18, "BC_UNDER_ARM"),
    (4.20, (4.58, -0.54, 1.13), (5.81, 1.46, 1.29),  24, 20, "BC_WIPE_EXIT"),
    (4.42, (5.45,  0.35, 1.22), (5.81, 1.46, 1.29),  14, 24, "C_APPROACH"),
    # C face beat 4.30-5.60: alongside the run, drift across the front
    (4.70, (6.46,  1.35, 1.30), (5.81, 1.46, 1.29),  10, 27, "C_FACE"),
    (5.65, (6.32,  1.89, 1.31), (5.81, 1.46, 1.29),   4, 27, "C_FACE"),
    # C->D transition: overhead climb with the single roll reversal, dive
    (5.95, (6.55,  1.30, 1.90), (7.60, 0.30, 0.55),  -8, 22, "CD_RISE"),
    (6.25, (6.90,  0.80, 2.15), (8.95, -0.95, 0.11), -30, 18, "CD_OVERHEAD"),
    (6.55, (7.35,  0.30, 2.32), (8.95, -0.95, 0.11), -52, 18, "CD_PEAK"),
    (6.85, (7.75, -0.25, 1.45), (8.95, -0.95, 0.11), -34, 20, "D_DIVE"),
    # D face beat 6.75-8.05: ball graze at the feet, rise to the face, drift
    (7.20, (8.68, -0.84, 0.26), (9.10, -0.98, 0.12), -10, 22, "D_BALL_GRAZE"),
    (7.45, (9.30, -1.34, 0.68), (9.30, -1.00, 0.30),   0, 24, "D_RISE"),
    (7.70, (9.35, -1.05, 1.30), (8.71, -0.88, 1.31),   6, 27, "D_FACE"),
    (8.15, (8.95, -1.55, 1.28), (8.71, -0.88, 1.31),   2, 27, "D_FACE"),
    # D->E transition: sleeve wipe 2 past the late joiner, huddle release
    (8.40, (9.50, -1.25, 1.20), (10.55, -0.70, 1.00),  10, 26, "DE_TURN1"),
    (8.65, (10.05, -0.88, 1.24), (10.99, -0.39, 0.95),  14, 24, "DE_TURN2"),
    (8.90, (10.95, -0.52, 1.16), (10.99, -0.39, 0.95),  17, 22, "DE_WIPE2"),
    (9.10, (11.50, -0.55, 1.85), (12.20, 0.60, 0.95),  10, 24, "DE_EXIT"),
    (9.45, (11.55, 0.70, 2.55), (12.20, 0.60, 0.95),   6, 26, "E_APPROACH"),
    (9.75, (12.62, 1.66, 2.62), (12.20, 0.60, 0.95),   2, 24, "E_OVER"),
    (10.00, (12.80, 1.74, 2.65), (12.20, 0.60, 0.95),   0, 24, "E_SETTLE"),
]

# ---------------------------------------------------------------------------
# PCHIP (Fritsch-Carlson monotone cubic) - pure python, no overshoot,
# so interpolated paths do not bulge into bodies between waypoints.
# ---------------------------------------------------------------------------
def _pchip_slopes(x, y):
    n = len(x)
    h = [x[i + 1] - x[i] for i in range(n - 1)]
    d = [(y[i + 1] - y[i]) / h[i] for i in range(n - 1)]
    m = [0.0] * n
    m[0], m[-1] = d[0], d[-1]
    for i in range(1, n - 1):
        if d[i - 1] * d[i] <= 0:
            m[i] = 0.0
        else:
            w1 = 2 * h[i] + h[i - 1]
            w2 = h[i] + 2 * h[i - 1]
            m[i] = (w1 + w2) / (w1 / d[i - 1] + w2 / d[i])
    return m

def pchip(x, y, m, t):
    if t <= x[0]:
        return y[0]
    if t >= x[-1]:
        return y[-1]
    i = 0
    while i < len(x) - 2 and t > x[i + 1]:
        i += 1
    h = x[i + 1] - x[i]
    s = (t - x[i]) / h
    s2, s3 = s * s, s * s * s
    h00 = 2 * s3 - 3 * s2 + 1
    h10 = s3 - 2 * s2 + s
    h01 = -2 * s3 + 3 * s2
    h11 = s3 - s2
    return h00 * y[i] + h10 * h * m[i] + h01 * y[i + 1] + h11 * h * m[i + 1]

class Channel:
    def __init__(self, xs, ys):
        self.x, self.y = xs, ys
        self.m = _pchip_slopes(xs, ys)
    def __call__(self, t):
        return pchip(self.x, self.y, self.m, t)

def build_channels(wps=None):
    wps = WAYPOINTS if wps is None else wps
    ts = [w[0] for w in wps]
    ch = {}
    for axis in range(3):
        ch[f"p{axis}"] = Channel(ts, [w[1][axis] for w in wps])
        ch[f"t{axis}"] = Channel(ts, [w[2][axis] for w in wps])
    ch["roll"] = Channel(ts, [float(w[3]) for w in wps])
    ch["lens"] = Channel(ts, [float(w[4]) for w in wps])
    return ch

def sample_camera(ch, t):
    pos = Vector((ch["p0"](t), ch["p1"](t), ch["p2"](t)))
    tgt = Vector((ch["t0"](t), ch["t1"](t), ch["t2"](t)))
    roll = math.radians(ch["roll"](t))
    lens = ch["lens"](t)
    return pos, tgt, roll, lens

def frame_quaternion(pos, tgt, roll_rad, prev_q=None, prev_up=None):
    """Look-at with a relaxed up vector: each frame the up is pulled 35%
    from the previous frame's up toward the fixed world-up look-at up.
    Pure fixed-up look-at snaps when the view crosses its reference
    planes; pure parallel transport accumulates ~180 deg of twist in
    the A->B dive. The relaxed up keeps the horizon sane (roll stays
    the authored roll) while bounding per-frame rotation changes.
    Roll is applied about the view axis only."""
    fwd = (tgt - pos).normalized()
    # up reference from the world-Z projection (NOT to_track_quat's Y
    # reference, which snaps when the view swings through north - the
    # B->C gaze swing crosses exactly that pole)
    up_ref = Vector((0, 0, 1)) - fwd * fwd.z
    if up_ref.length < 1e-4:
        up_fixed = prev_up if prev_up is not None else Vector((0, 1, 0))
    else:
        up_fixed = up_ref.normalized()
    if prev_up is None:
        up = up_fixed
    else:
        up = (prev_up * 0.65 + up_fixed * 0.35)
        if up.length < 1e-4 or abs(fwd.dot(up.normalized())) > 0.995:
            up = prev_up
        else:
            up = up.normalized()
    right = fwd.cross(up)
    if right.length < 1e-4:
        right = fwd.cross(Vector((0, 1, 0)))
    right.normalize()
    up2 = right.cross(fwd).normalized()
    from mathutils import Matrix
    m = Matrix((right, up2, -fwd)).transposed()
    q = m.to_quaternion()
    q = q @ Quaternion((0, 0, 1), roll_rad)
    if prev_q is not None and q.dot(prev_q) < 0:
        q = -q
    return q, up2

# ---------------------------------------------------------------------------
# Materials (Workbench reads diffuse_color)
# ---------------------------------------------------------------------------
M = {}
def mat(name, color):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*color, 1.0)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.9
    return m

def build_materials():
    M["skin"] = mat("Skin", (0.78, 0.55, 0.40))
    M["hair"] = mat("Hair", (0.07, 0.05, 0.04))
    M["face"] = mat("FaceFeatures", (0.05, 0.04, 0.04))
    M["stripe_y"] = mat("StripeYellow", (0.95, 0.74, 0.04))
    M["stripe_b"] = mat("StripeBlack", (0.05, 0.05, 0.06))
    M["shorts"] = mat("ShortsBlack", (0.06, 0.06, 0.07))
    M["sock_y"] = mat("SockYellow", (0.93, 0.72, 0.05))
    M["opp_blue"] = mat("OppLightBlue", (0.35, 0.65, 0.95))
    M["opp_blue_d"] = mat("OppBlueShorts", (0.10, 0.25, 0.70))
    M["opp_purple"] = mat("OppPurple", (0.62, 0.30, 0.75))
    M["opp_white"] = mat("OppWhite", (0.88, 0.88, 0.90))
    M["boot"] = mat("Boot", (0.09, 0.08, 0.08))
    M["ball"] = mat("BallWhite", (0.92, 0.92, 0.92))
    M["ball_p"] = mat("BallPatch", (0.10, 0.10, 0.35))
    M["pitch"] = mat("Pitch", (0.35, 0.42, 0.22))       # dry daytime ground
    M["pitch2"] = mat("PitchDark", (0.30, 0.37, 0.19))
    M["line"] = mat("PitchLine", (0.88, 0.88, 0.86))
    M["mote"] = mat("MoteLight", (1.0, 0.96, 0.82))
    M["mote_gold"] = mat("MoteGold", (1.0, 0.83, 0.35))
    M["mote_blue"] = mat("MotePaleBlue", (0.78, 0.87, 1.0))
    M["sweat"] = mat("Sweat", (0.85, 0.92, 1.0))
    M["grass_p"] = mat("GrassParticle", (0.40, 0.62, 0.22))
    M["dirt_p"] = mat("DirtParticle", (0.50, 0.38, 0.22))

# ---------------------------------------------------------------------------
# Geometry helpers. Every collider-relevant part also registers a capsule
# (a, b, radius, owner) in world space for the clearance diagnostics.
# ---------------------------------------------------------------------------
CAPSULES = []   # (Vector a, Vector b, radius, owner_name)
BALLS = []      # (Vector centre, radius, name)
HEADS = []      # (name, world centre, radius, root object)
FACE_INFO = {}  # name -> (world head centre, radius, world forward)

def _to_world(root, p):
    return root.matrix_world @ Vector(p) if False else \
        Vector(root.location) + _rot_z(root.rotation_euler.z) @ Vector(p)

def _rot_z(a):
    from mathutils import Matrix
    return Matrix.Rotation(a, 4, "Z")

def seg(root, p1, p2, r, material, name):
    a, b = Vector(p1), Vector(p2)
    mid = (a + b) / 2
    d = b - a
    bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=r, depth=d.length, location=mid)
    o = bpy.context.active_object
    o.name = name
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = d.to_track_quat("Z", "Y")
    if material:
        o.data.materials.append(material)
    o.parent = root
    bpy.context.view_layer.update()
    CAPSULES.append((_to_world(root, a), _to_world(root, b), r, name))
    return o

def ball(root, loc, r, name):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=loc, segments=18, ring_count=12)
    o = bpy.context.active_object
    o.name = name
    o.data.materials.append(M["ball"])
    for dx, dy in ((r * 0.8, 0), (-r * 0.55, r * 0.55)):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=r * 0.40, location=(loc[0] + dx, loc[1] + dy, loc[2] + r * 0.5), segments=10, ring_count=8)
        p = bpy.context.active_object
        p.data.materials.append(M["ball_p"])
        p.parent = root
    o.parent = root
    BALLS.append((_to_world(root, loc), r, name))
    return o

# ---------------------------------------------------------------------------
# Player: joints are authored for a ~1.77 m figure, then uniformly scaled
# per player to child design heights (1.35-1.50 m). Torso is a cylinder
# whose side faces get VERTICAL stripe materials by face angle.
# ---------------------------------------------------------------------------
BASE = {
    "pelvis": (0, 0, 0.98), "neck": (0.03, 0, 1.46), "head": (0.05, 0, 1.65),
    "shL": (0, -0.23, 1.42), "elL": (-0.05, -0.48, 1.18), "wrL": (0.05, -0.62, 0.95),
    "shR": (0, 0.23, 1.42), "elR": (-0.05, 0.48, 1.18), "wrR": (0.05, 0.62, 0.95),
    "hipL": (0, -0.11, 0.94), "kneeL": (0.10, -0.14, 0.50), "ankL": (0.05, -0.15, 0.06),
    "hipR": (0, 0.11, 0.94), "kneeR": (-0.08, 0.14, 0.50), "ankR": (-0.02, 0.15, 0.06),
}

def striped_torso(root, pelvis, neck, kit, name, radius=0.150):
    a, b = Vector(pelvis), Vector(neck)
    mid = (a + b) / 2
    d = b - a
    bpy.ops.mesh.primitive_cylinder_add(vertices=28, radius=radius, depth=d.length * 1.06, location=mid)
    o = bpy.context.active_object
    o.name = name
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = d.to_track_quat("Z", "Y")
    if kit == "hero":
        o.data.materials.append(M["stripe_b"])
        o.data.materials.append(M["stripe_y"])
        # vertical stripes: material by the face's angle around the local Z
        for poly in o.data.polygons:
            c = poly.center
            if abs(c.z) > d.length * 0.52:  # caps
                poly.material_index = 0
                continue
            ang = math.atan2(c.y, c.x)
            idx = int((ang + math.pi) / (2 * math.pi) * 9) % 2
            poly.material_index = idx
    else:
        o.data.materials.append(kit)
    o.parent = root
    bpy.context.view_layer.update()
    CAPSULES.append((_to_world(root, a), _to_world(root, b), radius, name))
    return o

PLAYERS = []  # (root, phase)

def player(name, pos, yaw_deg, kit, pose=None, scale=0.82):
    j = {k: tuple(v * scale for v in val) for k, val in BASE.items()}
    if pose:
        for k, val in pose.items():
            j[k] = tuple(v * scale for v in val)
    root = bpy.data.objects.new(name, None)
    root.location = pos
    root.rotation_euler = (0, 0, math.radians(yaw_deg))
    bpy.context.collection.objects.link(root)
    bpy.context.view_layer.update()

    striped_torso(root, j["pelvis"], j["neck"], kit, f"{name}_torso", radius=0.150 * scale + 0.01)
    # head, hair, nose (nose keeps facing readable on the proxy)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.115 * scale + 0.02, location=j["head"], segments=14, ring_count=10)
    head = bpy.context.active_object
    head.name = f"{name}_head"
    head.data.materials.append(M["skin"])
    head.parent = root
    hr = 0.115 * scale + 0.02
    bpy.ops.mesh.primitive_uv_sphere_add(radius=hr * 1.02, location=(j["head"][0] - 0.015 * scale, j["head"][1], j["head"][2] + 0.028 * scale), segments=12, ring_count=8)
    hair = bpy.context.active_object
    hair.scale = (1, 1, 0.78)
    hair.name = f"{name}_hair"
    hair.data.materials.append(M["hair"])
    hair.parent = root
    if name == "S_hero":
        hair.scale = (1.06, 1.06, 0.98)
        hair.location.z += 0.012 * scale
    elif name == "B_hero":
        hair.scale = (1, 1, 0.95)
    elif name == "C_hero":
        hair.location.x += 0.02
        hair.scale = (1, 1, 0.82)
    elif name == "D_hero":
        hair.location.y += 0.015
        hair.scale = (1, 1, 0.88)
    bpy.ops.mesh.primitive_cone_add(vertices=8, radius1=0.026, radius2=0.004, depth=0.065,
        location=(j["head"][0] + hr * 0.92, j["head"][1], j["head"][2] - 0.008),
        rotation=(0, math.radians(90), 0))
    nose = bpy.context.active_object
    nose.name = f"{name}_nose"
    nose.data.materials.append(M["skin"])
    nose.parent = root
    # eyes and mouth: lightweight dark features so the face direction and
    # the face itself read clearly on the proxy (owner requirement)
    hx, hy, hz = j["head"]
    for sgn, sname in ((1, "L"), (-1, "R")):
        bpy.ops.mesh.primitive_cube_add(size=0.030,
            location=(hx + hr * 0.80, hy + sgn * hr * 0.40, hz + hr * 0.14))
        eye = bpy.context.active_object
        eye.scale = (0.35, 0.65, 1.0)
        eye.name = f"{name}_eye{sname}"
        eye.data.materials.append(M["face"])
        eye.parent = root
    bpy.ops.mesh.primitive_cube_add(size=0.026,
        location=(hx + hr * 0.90, hy, hz - hr * 0.42))
    mouth = bpy.context.active_object
    mouth.scale = (0.35, 1.25, 0.42)
    mouth.name = f"{name}_mouth"
    mouth.data.materials.append(M["face"])
    mouth.parent = root
    # simple ears (ChatGPT review: needed for the cheek/temple/ear macro)
    for sgn, sname in ((1, "EarL"), (-1, "EarR")):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.034 * scale + 0.006,
            location=(hx - hr * 0.06, hy + sgn * hr * 0.94, hz + hr * 0.02),
            segments=10, ring_count=8)
        ear = bpy.context.active_object
        ear.scale = (0.75, 0.38, 1.0)
        ear.name = f"{name}_{sname}"
        ear.data.materials.append(M["skin"])
        ear.parent = root
    seg(root, j["neck"], j["head"], 0.05 * scale + 0.008, M["skin"], f"{name}_neck")
    sock = M["sock_y"] if kit == "hero" else M["opp_white"]
    shorts = M["shorts"]
    for s in ("L", "R"):
        upper = (M["stripe_y"] if kit == "hero" else kit)
        seg(root, j[f"sh{s}"], j[f"el{s}"], 0.052 * scale + 0.008, upper, f"{name}_uarm{s}")
        seg(root, j[f"el{s}"], j[f"wr{s}"], 0.045 * scale + 0.008, M["skin"], f"{name}_farm{s}")
        seg(root, j[f"hip{s}"], j[f"knee{s}"], 0.075 * scale + 0.008, shorts, f"{name}_thigh{s}")
        seg(root, j[f"knee{s}"], j[f"ank{s}"], 0.055 * scale + 0.008, sock, f"{name}_shin{s}")
        seg(root, j[f"ank{s}"], (j[f"ank{s}"][0] + 0.15 * scale, j[f"ank{s}"][1], 0.030), 0.042, M["boot"], f"{name}_boot{s}")
    bpy.context.view_layer.update()
    HEADS.append((name, _to_world(root, j["head"]), hr, root))
    _fwd = Vector((math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg)), 0))
    FACE_INFO[name] = (_to_world(root, j["head"]), hr, _fwd)
    PLAYERS.append((root, len(PLAYERS) * 1.7))
    return root

# Poses (unscaled joint overrides) -------------------------------------------
POSE_DUEL_HERO = {
    "pelvis": (0.06, 0, 0.94), "neck": (0.16, 0, 1.40), "head": (0.22, 0, 1.56),
    "shL": (0.14, -0.23, 1.36), "elL": (0.02, -0.52, 1.10), "wrL": (0.28, -0.60, 0.92),
    "shR": (0.14, 0.23, 1.36), "elR": (0.38, 0.44, 1.16), "wrR": (0.52, 0.30, 0.94),
    "kneeL": (0.26, -0.15, 0.48), "ankL": (0.18, -0.16, 0.05),
    "kneeR": (-0.16, 0.15, 0.46), "ankR": (-0.30, 0.17, 0.05),
}
POSE_DUEL_OPP = {
    "pelvis": (-0.04, 0, 0.95), "neck": (-0.12, 0, 1.41), "head": (-0.17, 0, 1.57),
    "shL": (-0.10, -0.23, 1.37), "elL": (-0.34, -0.42, 1.14), "wrL": (-0.48, -0.26, 0.95),
    "shR": (-0.10, 0.23, 1.37), "elR": (0.10, 0.50, 1.20), "wrR": (0.30, 0.58, 1.02),
    "kneeL": (-0.24, -0.16, 0.47), "ankL": (-0.34, -0.18, 0.05),
    "kneeR": (0.22, 0.16, 0.49), "ankR": (0.30, 0.18, 0.05),
}
POSE_CONTROL_HERO = {
    "pelvis": (0, 0, 0.88), "neck": (0.14, 0, 1.32), "head": (0.20, 0, 1.49),
    "shL": (0.12, -0.23, 1.28), "elL": (0.02, -0.55, 1.14), "wrL": (-0.10, -0.78, 0.96),
    "shR": (0.12, 0.23, 1.28), "elR": (0.30, 0.46, 1.06), "wrR": (0.18, 0.62, 0.88),
    "kneeL": (0.30, -0.13, 0.44), "ankL": (0.36, -0.14, 0.05),
    "kneeR": (-0.10, 0.14, 0.42), "ankR": (0.16, 0.16, 0.05),
}
POSE_PRESS_OPP = {  # raised right arm = the gap arm (world-checked)
    "pelvis": (0, 0, 0.96), "neck": (-0.04, 0, 1.44), "head": (-0.06, 0, 1.62),
    "shL": (-0.02, -0.23, 1.40), "elL": (-0.20, -0.44, 1.16), "wrL": (-0.06, -0.60, 0.94),
    "shR": (-0.02, 0.23, 1.40), "elR": (0.16, 0.52, 1.52), "wrR": (0.38, 0.66, 1.38),
    "kneeL": (0.20, -0.15, 0.48), "ankL": (0.28, -0.17, 0.05),
    "kneeR": (-0.18, 0.15, 0.47), "ankR": (-0.30, 0.17, 0.05),
}
POSE_RUN_HERO = {  # mid-stride: torso pitched, arms pumping, legs split
    "pelvis": (0.05, 0, 0.92), "neck": (0.20, 0, 1.38), "head": (0.26, 0, 1.55),
    "shL": (0.18, -0.23, 1.34), "elL": (0.38, -0.40, 1.16), "wrL": (0.30, -0.30, 0.98),
    "shR": (0.18, 0.23, 1.34), "elR": (-0.02, 0.44, 1.14), "wrR": (0.10, 0.34, 0.96),
    "kneeL": (0.42, -0.14, 0.46), "ankL": (0.30, -0.15, 0.05),
    "kneeR": (-0.34, 0.15, 0.52), "ankR": (-0.52, 0.17, 0.22),
}
POSE_PHOTO_RUN = {  # sample-photo faithful: R leg folded up behind, L leg
    # reaching down-forward to plant, R fist at chest, L arm out for balance
    "pelvis": (0.02, 0, 0.86), "neck": (0.17, 0, 1.32), "head": (0.23, 0, 1.48),
    "shL": (0.12, -0.23, 1.30), "elL": (0.36, -0.30, 1.08), "wrL": (0.20, -0.04, 1.20),
    "shR": (0.10, 0.23, 1.30), "elR": (-0.08, 0.48, 1.12), "wrR": (-0.30, 0.70, 0.96),
    "kneeL": (-0.26, -0.22, 0.54), "ankL": (-0.10, -0.34, 0.80),
    "kneeR": (0.26, 0.16, 0.50), "ankR": (0.52, 0.20, 0.05),
}
POSE_SHIELD_HERO = {  # side-on, back to the opponent, ball protected
    "pelvis": (0, 0, 0.92), "neck": (0.08, 0, 1.40), "head": (0.14, 0, 1.57),
    "shL": (0.06, -0.23, 1.36), "elL": (-0.14, -0.54, 1.18), "wrL": (-0.02, -0.74, 1.00),
    "shR": (0.06, 0.23, 1.36), "elR": (0.24, 0.52, 1.16), "wrR": (0.08, 0.72, 0.98),
    "kneeL": (0.24, -0.16, 0.46), "ankL": (0.30, -0.18, 0.05),
    "kneeR": (-0.14, 0.16, 0.45), "ankR": (-0.24, 0.19, 0.05),
}
POSE_HUDDLE = {  # bowed inward, arms forward-down onto neighbours' shoulders
    "pelvis": (0, 0, 0.90), "neck": (0.14, 0, 1.32), "head": (0.20, 0, 1.47),
    "shL": (0.12, -0.23, 1.28), "elL": (0.30, -0.34, 1.12), "wrL": (0.44, -0.30, 1.02),
    "shR": (0.12, 0.23, 1.28), "elR": (0.30, 0.34, 1.12), "wrR": (0.44, 0.30, 1.02),
    "kneeL": (0.12, -0.14, 0.47), "ankL": (0.10, -0.15, 0.05),
    "kneeR": (-0.10, 0.15, 0.47), "ankR": (-0.12, 0.16, 0.05),
}

# ---------------------------------------------------------------------------
def build_world():
    build_materials()
    # Daytime dry ground: two-tone slabs + sparse line markings + low
    # background hints (trees/fence as flat dark shapes, no stadium).
    for i, x in enumerate(range(-4, 19, 2)):
        bpy.ops.mesh.primitive_cube_add(location=(x + 1, 0, -0.02))
        o = bpy.context.active_object
        o.name = f"Ground_{i}"
        o.dimensions = (2.0, 13.0, 0.04)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        o.data.materials.append(M["pitch"] if i % 2 == 0 else M["pitch2"])
    for loc, dims in [((6.5, 0, 0.005), (0.08, 13.0, 0.01)),
                      ((2.0, -3.6, 0.005), (9.0, 0.08, 0.01)),
                      ((11.0, 3.4, 0.005), (6.0, 0.08, 0.01))]:
        bpy.ops.mesh.primitive_cube_add(location=loc)
        o = bpy.context.active_object
        o.name = "PitchLine"
        o.dimensions = dims
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        o.data.materials.append(M["line"])
    for i, (x, z) in enumerate([(-3, 1.6), (2, 2.2), (8, 1.8), (15, 2.4)]):
        bpy.ops.mesh.primitive_cube_add(location=(x, 7.5, z / 2))
        o = bpy.context.active_object
        o.name = f"Backdrop_{i}"
        o.dimensions = (3.5, 0.3, z)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        o.data.materials.append(M["pitch2"])
    # simple fence rails behind the play area (photos: outdoor ground, fence)
    for rz in (0.95, 1.55):
        bpy.ops.mesh.primitive_cube_add(location=(6.0, 7.35, rz))
        o = bpy.context.active_object
        o.name = "FenceRail"
        o.dimensions = (19.0, 0.05, 0.05)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        o.data.materials.append(M["line"])
    # distant tree-line ring so upward rays meet a far layer, not bare sky
    import math as _mb
    for i in range(10):
        ang = _mb.radians(i * 36 + 10)
        bx, by = 6 + 17 * _mb.cos(ang), 17 * _mb.sin(ang)
        bpy.ops.mesh.primitive_cube_add(location=(bx, by, 2.5), rotation=(0, 0, -ang))
        o = bpy.context.active_object
        o.name = f"Treeline_{i}"
        o.dimensions = (11.0, 0.4, 5.0)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        o.data.materials.append(M["pitch2"])

    world = bpy.data.objects.new("World", None)
    bpy.context.collection.objects.link(world)

    # Shot 01 cast (Issue #11): hero runs toward -X toward the blue-white
    # ball; the light-blue opponent is a supporting figure at the back-left,
    # never the subject. Layout reference (private): photos 233606 / 233561.
    player("S_hero", (0, 0, 0), 168, "hero", POSE_PHOTO_RUN, scale=0.84)
    player("S_opp", (-0.38, 1.42, 0), -44, M["opp_blue"], POSE_DUEL_OPP, scale=0.85)
    ball(world, (-1.03, 0.22, 0.11), 0.11, "S_ball")
    # blue pentagon patches on the ball (storyboard ball is blue-white)
    for dx, dy, dz in [(0, 0, 0.104), (-0.072, 0.058, 0.058), (0.078, -0.052, 0.052)]:
        bpy.ops.mesh.primitive_cylinder_add(vertices=5, radius=0.047, depth=0.006,
                                            location=(-1.05 + dx, 0.05 + dy, 0.11 + dz))
        o = bpy.context.active_object
        o.name = "S_ball_patch"
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        o.data.materials.append(M["opp_blue_d"])

    build_particles(world)
    # sun for any Eevee inspection; Workbench uses STUDIO shading
    bpy.ops.object.light_add(type="SUN", location=(4, -3, 8))
    sun = bpy.context.active_object
    sun.data.energy = 2.5
    sun.rotation_euler = (math.radians(50), 0, math.radians(30))
    bpy.context.scene.world.color = (0.35, 0.45, 0.55)

def build_particles(world):
    """Shot 01 placement: dirt/grass low near the ball and the hero's feet;
    sweat around the hero's face; light streaks thin along the -X travel
    corridor. All effects are 3D objects in the same scene (Issue #11)."""
    import random
    random.seed(11)
    air = bpy.data.objects.new("AirParticles", None)
    bpy.context.collection.objects.link(air)
    def mote(parent, loc, dims, material, rot=(0, 0, 0)):
        bpy.ops.mesh.primitive_cube_add(location=loc, rotation=rot)
        o = bpy.context.active_object
        o.name = "P_mote"
        o.dimensions = dims
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        o.data.materials.append(material)
        o.parent = parent
        return o
    # dirt / grass near the ball and feet (z < 0.35)
    for _ in range(26):
        cx, cy = random.choice([(-1.05, 0.05), (0.0, 0.0), (-0.4, -0.3)])
        mote(air, (cx + random.uniform(-0.7, 0.7), cy + random.uniform(-0.6, 0.6),
                   random.uniform(0.03, 0.30)),
             (0.02, 0.006, random.uniform(0.03, 0.09)),
             random.choice([M["grass_p"], M["dirt_p"]]))
    # sweat around the hero's face / hair (never covering the face beat:
    # small, offset to the sides of the head at (-0.02, 0.01, 1.31))
    for _ in range(18):
        mote(air, (-0.02 + random.uniform(-0.38, 0.38), 0.01 + random.uniform(-0.30, 0.30),
                   random.uniform(1.06, 1.62)),
             (0.005, 0.005, random.uniform(0.008, 0.02)), M["sweat"])
    # light streaks along the travel corridor (-X), gold / white / pale blue
    for i in range(14):
        mote(air, (random.uniform(-3.4, -0.6), random.uniform(0.1, 1.0),
                   random.uniform(0.40, 1.25)),
             (random.uniform(0.10, 0.35), 0.010, 0.010),
             [M["mote_gold"], M["mote"], M["mote_blue"]][i % 3])

def apply_micro_motion():
    """Whole-body rock of +/-1.2 deg on a slow independent cycle.
    Rotation is about the ground origin of each root, so feet stay
    planted; heads move ~0.03 m over several seconds (ultra-slow)."""
    for root, phase in PLAYERS:
        root.rotation_mode = "XYZ"
        base_yaw = root.rotation_euler.z
        for f, ang in ((1, 0.0), (80, 1.1), (160, -0.9), (240, 0.2)):
            root.rotation_euler = (math.radians(ang * math.sin(phase + f / 60.0)), 0, base_yaw)
            root.keyframe_insert("rotation_euler", frame=f)
        root.rotation_euler = (0, 0, base_yaw)

# ---------------------------------------------------------------------------
# Camera: independent PCHIP channels, per-frame baked quaternions
# ---------------------------------------------------------------------------
def build_camera():
    ch = build_channels()
    data = bpy.data.cameras.new("Camera")
    data.sensor_width = 36
    data.sensor_fit = "HORIZONTAL"
    data.clip_start = 0.04
    data.clip_end = 200
    cam = bpy.data.objects.new("Camera", data)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    cam.rotation_mode = "QUATERNION"
    prev_q, prev_up = None, None
    for f in range(1, FRAMES + 1):
        t = (f - 1) / FPS
        pos, tgt, roll, lens = sample_camera(ch, t)
        q, prev_up = frame_quaternion(pos, tgt, roll, prev_q, prev_up)
        prev_q = q
        cam.location = pos
        cam.rotation_quaternion = q
        cam.keyframe_insert("location", frame=f)
        cam.keyframe_insert("rotation_quaternion", frame=f)
        data.lens = lens
        data.keyframe_insert("lens", frame=f)
    # baked keys: linear interpolation is exact because every frame is keyed
    for owner in (cam, data):
        if owner.animation_data and owner.animation_data.action:
            for fc in owner.animation_data.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
    return cam

# ---------------------------------------------------------------------------
# Shot 01 video phase (Issue #11): continuous 5 s / 120 f through the
# approved still compositions. (t, pos, target, roll_deg, lens, beat)
# ---------------------------------------------------------------------------
FRAMES01 = 120
WAYPOINTS01 = [
    (0.00, (-2.42, 0.16, 0.62), (0.02, 0.10, 0.72), -3, 21, "01 layout"),
    (0.65, (-2.30, -0.28, 0.66), (0.00, 0.05, 0.80), -3, 21, "01 drift"),
    (1.05, (-1.58, -0.78, 0.30), (-0.35, 0.02, 0.42), -5, 21, "02 approach"),
    (1.25, (-1.75, -0.42, 0.24), (0.05, 0.00, 0.60), -6, 20, "02 ball graze"),
    (1.55, (-1.45, -0.30, 0.26), (-0.10, 0.00, 0.75), -3, 20, "03 rise start"),
    (1.85, (-1.35, -0.55, 0.45), (0.00, 0.00, 0.72), 2, 17, "03 climb"),
    (2.05, (-1.07, -0.20, 1.32), (-0.13, 0.02, 1.30), 3, 26, "04 face arrive"),
    (2.70, (-1.00, -0.10, 1.33), (-0.13, 0.02, 1.30), 3, 26, "04 face"),
    (3.35, (-0.93, 0.06, 1.33), (-0.14, 0.02, 1.29), 4, 26, "04 face end"),
    (3.70, (-0.78, -0.30, 1.28), (-0.10, -0.18, 1.18), 5, 24, "05 shoulder pass"),
    (4.00, (-0.62, -0.52, 1.22), (-0.08, -0.30, 1.05), 6, 22, "05 arm mass, head out top-left"),
    (4.30, (-0.60, -0.58, 1.18), (-0.33, -1.06, 0.95), 5, 21, "06 gaze swings S"),
    (4.65, (-0.85, -0.60, 1.16), (-1.75, -0.75, 0.85), 3, 21, "06 opening"),
    (5.00, (-1.55, -0.55, 1.14), (-4.20, -0.35, 0.78), 2, 22, "06 open end"),
]


WAYPOINTS01_REV1 = [
    (0.00, (-2.42, 0.16, 0.62), (0.02, 0.10, 0.72), -3, 21, "01 layout"),
    (0.65, (-2.30, -0.28, 0.66), (0.00, 0.05, 0.80), -3, 21, "01 drift"),
    (1.05, (-1.58, -0.78, 0.30), (-0.35, 0.02, 0.42), -5, 21, "02 approach"),
    (1.25, (-1.75, -0.42, 0.24), (0.05, 0.00, 0.60), -6, 20, "02 ball graze"),
    (1.55, (-1.45, -0.30, 0.26), (-0.10, 0.00, 0.75), -3, 20, "03 rise start"),
    (1.85, (-1.35, -0.55, 0.45), (0.00, 0.00, 0.72), 2, 17, "03 climb"),
    (2.05, (-0.88, -0.40, 1.28), (-0.12, 0.02, 1.29), 3, 26, "04 face arrive"),
    (2.60, (-0.72, -0.30, 1.34), (-0.10, 0.02, 1.31), 3, 26, "04 face"),
    (3.35, (-0.75, 0.30, 1.25), (0.05, 0.00, 1.15), 6, 24, "04 face drift end"),
    (3.60, (-0.64, 0.36, 1.26), (-0.16, 0.03, 1.26), 10, 20, "05 lookback start"),
    (3.90, (-0.52, 0.30, 1.24), (-0.27, -1.28, 1.10), 14, 16, "05 graze"),
    (4.25, (-0.42, 0.10, 0.95), (-3.20, -0.55, 0.80), 6, 16, "06 exit mid"),
    (4.60, (-1.02, -0.42, 1.02), (-3.90, -0.32, 0.80), 5, 20, "06 opening"),
    (5.00, (-1.55, -0.55, 1.05), (-4.20, -0.20, 0.80), 5, 22, "06 opening end"),
]

def swing_metrics(wps, centre, label):
    """Camera swing around the hero's face. Beat window [2.05, 3.35] and
    exit window [3.35, 4.25] reported separately: position azimuth around
    the head centre (travel / deviation from the face forward axis /
    which sides of the face axis the camera visits)."""
    ch = build_channels(wps)
    fwd_az = math.degrees(math.atan2(FACE_FWD.y, FACE_FWD.x))
    def window(t0, t1):
        azs = []
        t = t0
        while t <= t1 + 1e-6:
            pos, _tgt, _r, _l = sample_camera(ch, t)
            rel = pos - centre
            azs.append(math.degrees(math.atan2(rel.y, rel.x)))
            t += 1.0 / 240.0
        un = [azs[0]]
        for a in azs[1:]:
            prev = un[-1]
            while a - prev > 180: a -= 360
            while a - prev < -180: a += 360
            un.append(a)
        travel = sum(abs(b - a) for a, b in zip(un, un[1:]))
        dev = [((a - fwd_az + 180) % 360) - 180 for a in azs]
        sides = sorted({"S" if d > 0 else "N" for d in dev})
        return travel, min(abs(d) for d in dev), max(abs(d) for d in dev), sides
    for name, (t0, t1) in (("beat", (2.05, 3.35)), ("exit", (3.35, 4.25))):
        tr, d0, d1, sides = window(t0, t1)
        print(f"[swing:{label}:{name}] cam azimuth travel {tr:.0f} deg, "
              f"deviation from face axis {d0:.0f}..{d1:.0f} deg, sides {sides}")

def build_camera01():
    ch = build_channels(WAYPOINTS01)
    data = bpy.data.cameras.new("Camera")
    data.sensor_width = 36
    data.sensor_fit = "HORIZONTAL"
    data.clip_start = 0.04
    data.clip_end = 200
    cam = bpy.data.objects.new("Camera", data)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    cam.rotation_mode = "QUATERNION"
    prev_q, prev_up = None, None
    for f in range(1, FRAMES01 + 1):
        t = (f - 1) / FPS
        pos, tgt, roll, lens = sample_camera(ch, t)
        q, prev_up = frame_quaternion(pos, tgt, roll, prev_q, prev_up)
        prev_q = q
        cam.location = pos
        cam.rotation_quaternion = q
        cam.keyframe_insert("location", frame=f)
        cam.keyframe_insert("rotation_quaternion", frame=f)
        data.lens = lens
        data.keyframe_insert("lens", frame=f)
    for owner in (cam, data):
        if owner.animation_data and owner.animation_data.action:
            for fc in owner.animation_data.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"
    bpy.context.scene.frame_end = FRAMES01
    return cam

def diagnose01(out_dir):
    """Light diagnostics for Shot 01: capsule clearance (with substeps),
    camera speed / angular velocity, and the hero's recognisable-face time
    (same metric as Ver.5: <=1.15 m, within 55 deg of face forward,
    head >= 26% of frame height)."""
    import csv as _csv
    ch = build_channels(WAYPOINTS01)
    rows = []
    prev_pos, prev_q, prev_up = None, None, None
    min_clr, min_who, min_f = 1e9, "", 0
    speeds = []
    face_n, run, run_max = 0, 0, 0
    centre, hr, fwd = FACE_INFO["S_hero"]
    globals()["FACE_FWD"] = fwd
    swing_metrics(WAYPOINTS01_REV1, centre, "rev1")
    swing_metrics(WAYPOINTS01, centre, "rev2")
    for f in range(1, FRAMES01 + 1):
        t = (f - 1) / FPS
        pos, tgt, roll, lens = sample_camera(ch, t)
        q, prev_up = frame_quaternion(pos, tgt, roll, prev_q, prev_up)
        clr, who = clearance_at(pos)
        for s in (0.25, 0.5, 0.75):
            p2, _t2, _r2, _l2 = sample_camera(ch, min(t + s / FPS, 5.0))
            c2, w2 = clearance_at(p2)
            if c2 < clr:
                clr, who = c2, w2
        if clr < min_clr:
            min_clr, min_who, min_f = clr, who, f
        speed = (pos - prev_pos).length * FPS if prev_pos is not None else 0.0
        speeds.append(speed)
        angvel = math.degrees(prev_q.rotation_difference(q).angle) * FPS if prev_q is not None else 0.0
        vfov = 2 * math.atan(10.125 / lens)
        to_cam = pos - centre
        dist = to_cam.length
        is_face = (dist <= 1.15 and to_cam.normalized().dot(fwd) >= 0.574
                   and 2 * math.atan(hr / dist) / vfov >= 0.26)
        if is_face:
            face_n += 1
            run += 1
            run_max = max(run_max, run)
        else:
            run = 0
        rows.append({"frame": f, "t": round(t, 3), "speed": round(speed, 3),
                     "angvel_dps": round(angvel, 1), "clearance": round(clr, 3),
                     "clear_who": who, "face": int(is_face)})
        prev_pos, prev_q = pos, q
    with open(os.path.join(out_dir, "shot01_camera.csv"), "w", newline="") as fh:
        w = _csv.writer(fh)
        w.writerow(["frame", "t", "pos_x", "pos_y", "pos_z", "tgt_x", "tgt_y",
                    "tgt_z", "roll_deg", "lens_mm"])
        for f in range(1, FRAMES01 + 1):
            t = (f - 1) / FPS
            pos, tgt, roll, lens = sample_camera(ch, t)
            w.writerow([f, round(t, 3), round(pos.x, 3), round(pos.y, 3),
                        round(pos.z, 3), round(tgt.x, 3), round(tgt.y, 3),
                        round(tgt.z, 3), round(math.degrees(roll), 1),
                        round(lens, 1)])
    with open(os.path.join(out_dir, "shot01_diagnostics.csv"), "w", newline="") as fh:
        w = _csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    sp = sorted(speeds[1:])
    p10 = sp[int(0.10 * (len(sp) - 1))]
    p90 = sp[int(0.90 * (len(sp) - 1))]
    print(f"[diag01] min clearance {min_clr:.3f} m @f{min_f} ({min_who})")
    print(f"[diag01] speed p10 {p10:.2f} / p90 {p90:.2f} / max {max(sp):.2f} m/s, "
          f"end speed {speeds[-1]:.2f} m/s")
    print(f"[diag01] face time {face_n / FPS:.2f} s, longest run {run_max / FPS:.2f} s")
    print(f"[diag01] max angvel {max(r['angvel_dps'] for r in rows):.0f} deg/s")

# ---------------------------------------------------------------------------
# Diagnostics (Claude's method, transplanted to this scene)
# ---------------------------------------------------------------------------
def _seg_point_dist(p, a, b):
    ab = b - a
    L2 = ab.length_squared
    if L2 == 0:
        return (p - a).length
    t = max(0.0, min(1.0, (p - a).dot(ab) / L2))
    return (p - (a + ab * t)).length

def clearance_at(pos):
    best, who = 1e9, ""
    for a, b, r, name in CAPSULES:
        d = _seg_point_dist(pos, a, b) - r
        if d < best:
            best, who = d, name
    for c, r, name in BALLS:
        d = (pos - c).length - r
        if d < best:
            best, who = d, name
    return best, who

def projected_height_fraction(obj, cam_obj, scene):
    """Screen-height fraction of an object's bounding box (Q05 measure)."""
    from bpy_extras.object_utils import world_to_camera_view
    deps = bpy.context.evaluated_depsgraph_get()
    ev = obj.evaluated_get(deps)
    pts = [ev.matrix_world @ Vector(c) for c in ev.bound_box]
    ys = []
    for p in pts:
        v = world_to_camera_view(scene, cam_obj, p)
        ys.append(v.y)
    return max(ys) - min(ys)

RAY_W, RAY_H = 32, 18
def ray_sample(cam_obj, scene, frame):
    """Cast a 32x18 grid through the frustum; classify hits by owner and
    distance band. Returns dict of shares (fractions of all rays)."""
    deps = bpy.context.evaluated_depsgraph_get()
    ev = cam_obj.evaluated_get(deps)
    mw = ev.matrix_world
    origin = mw.translation
    counts = {"near_body": 0, "near_other": 0, "mid": 0, "far": 0, "sky": 0,
              "hero": 0, "head": 0, "ball": 0, "ground": 0, "particle": 0, "fg": 0}
    total = RAY_W * RAY_H
    data = cam_obj.data
    # frustum corners in camera space at the far plane approximation:
    # use NDC grid -> direction via camera frame
    import mathutils
    inv = mw.inverted()
    for iy in range(RAY_H):
        for ix in range(RAY_W):
            ndc_x = (ix + 0.5) / RAY_W * 2 - 1
            ndc_y = (iy + 0.5) / RAY_H * 2 - 1
            # direction from focal geometry (horizontal fit)
            aspect = scene.render.resolution_x / scene.render.resolution_y
            tan_h = 18.0 / data.lens  # half sensor width 18mm
            tan_v = tan_h / aspect
            d_cam = Vector((ndc_x * tan_h, ndc_y * tan_v, -1)).normalized()
            d_world = (mw.to_3x3() @ d_cam).normalized()
            hit, loc, _n, _i, obj, _m = scene.ray_cast(deps, origin, d_world, distance=100)
            if not hit:
                counts["sky"] += 1
                continue
            dist = (loc - origin).length
            name = obj.name if obj else ""
            if "ball" in name:
                counts["ball"] += 1
            if "_head" in name:
                counts["head"] += 1
            if "hero" in name:
                counts["hero"] += 1
            if "Ground" in name or "PitchLine" in name:
                counts["ground"] += 1
            if name.startswith("P_mote"):
                counts["particle"] += 1
            if dist < 0.8:
                counts["near_body" if ("hero" in name or "opp" in name or "mate" in name) else "near_other"] += 1
                if any(k in name for k in ("hero", "opp", "mate", "gate", "ball")) or name.startswith("P_mote"):
                    counts["fg"] += 1
            elif dist < 3.0:
                counts["mid"] += 1
            else:
                counts["far"] += 1
    return {k: v / total for k, v in counts.items()}

def diagnose(out_dir):
    scene = bpy.context.scene
    ch = build_channels()
    cam = scene.camera
    rows = []
    prev_pos, prev_vel = None, None
    prev_q, prev_up = None, None
    macro_checks = []
    for f in range(1, FRAMES + 1):
        t = (f - 1) / FPS
        scene.frame_set(f)
        pos, tgt, roll, lens = sample_camera(ch, t)
        q, prev_up = frame_quaternion(pos, tgt, roll, prev_q, prev_up)
        # clearance with 3 substeps to the next frame (frame-interval check)
        clr, who = clearance_at(pos)
        for s in (0.25, 0.5, 0.75):
            p2, _t2, _r2, _l2 = sample_camera(ch, min(t + s / FPS, 10.0))
            c2, w2 = clearance_at(p2)
            if c2 < clr:
                clr, who = c2, w2
        vel = (pos - prev_pos) * FPS if prev_pos is not None else Vector((0, 0, 0))
        speed = vel.length
        accel = (vel - prev_vel).length * FPS if prev_vel is not None else 0.0
        angvel = 0.0
        if prev_q is not None:
            angvel = math.degrees(prev_q.rotation_difference(q).angle) * FPS
        rays = ray_sample(cam, scene, f) if (f % 4 == 1 or f in (93, 94, 95, 96, 97, 98, 210, 211, 212, 213, 214, 215)) else None
        rows.append({
            "frame": f, "t": round(t, 3),
            "x": round(pos.x, 3), "y": round(pos.y, 3), "z": round(pos.z, 3),
            "tx": round(tgt.x, 3), "ty": round(tgt.y, 3), "tz": round(tgt.z, 3),
            "roll_deg": round(math.degrees(roll), 1), "lens": round(lens, 1),
            "speed": round(speed, 3), "accel": round(accel, 3), "angvel_dps": round(angvel, 1),
            "clearance": round(clr, 3), "clear_who": who,
            "occ_near": round(rays["near_body"] + rays["near_other"], 3) if rays else "",
            "occ_fg": round(rays["fg"], 3) if rays else "",
            "occ_mid": round(rays["mid"], 3) if rays else "",
            "occ_far": round(rays["far"], 3) if rays else "",
            "occ_sky": round(rays["sky"], 3) if rays else "",
            "occ_hero": round(rays["hero"], 3) if rays else "",
            "occ_head": round(rays["head"], 3) if rays else "",
            "occ_ball": round(rays["ball"], 3) if rays else "",
        })
        prev_pos, prev_vel, prev_q = pos, vel, q
    # Face-recognisability time per hero (owner requirement: ~5 s total,
    # 4 beats of 1.0-1.4 s). A frame counts when the hero's face is within
    # 1.15 m, seen from within 55 deg of the face forward, and the head
    # projects to at least 26% of frame height.
    face_counts = {}
    run_now, run_max = {}, {}
    face_union = 0
    for f in range(1, FRAMES + 1):
        t = (f - 1) / FPS
        pos, tgt, roll, lens = sample_camera(ch, t)
        vfov = 2 * math.atan(10.125 / lens)
        any_face = False
        for hero in ("A_hero", "B_hero", "C_hero", "D_hero"):
            centre, hr, fwd = FACE_INFO[hero]
            to_cam = pos - centre
            dist = to_cam.length
            if dist > 1.15 or dist < 1e-6:
                continue
            if to_cam.normalized().dot(fwd) < 0.574:
                continue
            frac = 2 * math.atan(hr / dist) / vfov
            if frac >= 0.26:
                face_counts[hero] = face_counts.get(hero, 0) + 1
                any_face = True
                run_now[hero] = run_now.get(hero, 0) + 1
                run_max[hero] = max(run_max.get(hero, 0), run_now[hero])
            else:
                run_now[hero] = 0
        for hero in ("A_hero", "B_hero", "C_hero", "D_hero"):
            centre, hr, fwd = FACE_INFO[hero]
            if (pos - centre).length > 1.15:
                run_now[hero] = 0
        if any_face:
            face_union += 1
    # Q05 projected occupancy at macro beats
    for mf, obj_name, label in (
        (16, "A_hero_head", "A_hero_face_height_frac@f16"),
        (51, "B_ball", "B_ball_height_frac@f51"),
        (70, "B_hero_head", "B_hero_face_height_frac@f70"),
        (121, "C_hero_head", "C_hero_face_height_frac@f121"),
        (170, "D_ball", "D_ball_height_frac@f170"),
        (187, "D_hero_head", "D_hero_face_height_frac@f187"),
    ):
        scene.frame_set(mf)
        o = bpy.data.objects.get(obj_name)
        if o:
            macro_checks.append((label, round(projected_height_fraction(o, cam, scene), 3)))

    import csv
    with open(os.path.join(out_dir, "camera_evaluated.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(out_dir, "diagnostics.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["metric", "value"])
        speeds = sorted(r["speed"] for r in rows[1:])
        def pct(v, p):
            return v[min(len(v) - 1, int(len(v) * p))]
        clr_all = min(rows, key=lambda r: r["clearance"])
        w.writerow(["min_clearance_m", clr_all["clearance"]])
        w.writerow(["min_clearance_frame", clr_all["frame"]])
        w.writerow(["min_clearance_who", clr_all["clear_who"]])
        w.writerow(["speed_p10", round(pct(speeds, 0.10), 3)])
        w.writerow(["speed_p50", round(pct(speeds, 0.50), 3)])
        w.writerow(["speed_p90", round(pct(speeds, 0.90), 3)])
        w.writerow(["speed_max", round(speeds[-1], 3)])
        w.writerow(["speed_p90_over_p10", round(pct(speeds, 0.90) / max(pct(speeds, 0.10), 1e-6), 2)])
        w.writerow(["max_angvel_dps", max(r["angvel_dps"] for r in rows)])
        w.writerow(["min_z", min(r["z"] for r in rows)])
        w.writerow(["max_z", max(r["z"] for r in rows)])
        occ = [r for r in rows if r["occ_fg"] != ""]
        for zname, zlo, zhi in (("wipe1", 90, 105), ("wipe2", 205, 220)):
            zone = [r for r in occ if zlo <= r["frame"] <= zhi]
            if zone:
                wipe = max(zone, key=lambda r: r["occ_fg"])
                w.writerow([f"max_fg_occlusion_{zname}", wipe["occ_fg"]])
                w.writerow([f"max_fg_occlusion_{zname}_frame", wipe["frame"]])
        for k, v in macro_checks:
            w.writerow([k, v])
        for hero in ("A_hero", "B_hero", "C_hero", "D_hero"):
            w.writerow([f"face_time_{hero}_s", round(face_counts.get(hero, 0) / FPS, 2)])
        w.writerow(["face_time_total_s", round(face_union / FPS, 2)])
        for hero in ("A_hero", "B_hero", "C_hero", "D_hero"):
            w.writerow([f"face_run_max_{hero}_s", round(run_max.get(hero, 0) / FPS, 2)])
    print("[diag] diagnostics written")
    for r in rows:
        if r["clearance"] < 0.05:
            print(f"[diag] WARNING clearance {r['clearance']} at frame {r['frame']} ({r['clear_who']})")
    print(f"[diag] min clearance {clr_all['clearance']} m @f{clr_all['frame']} ({clr_all['clear_who']})")

# ---------------------------------------------------------------------------
def setup_scene(res_x, res_y, out_path):
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = FRAMES
    scene.render.fps = FPS
    scene.render.resolution_x = res_x
    scene.render.resolution_y = res_y
    scene.render.resolution_percentage = 100
    scene.render.engine = "BLENDER_WORKBENCH"
    sh = scene.display.shading
    sh.light = "STUDIO"
    sh.color_type = "MATERIAL"
    sh.show_shadows = False
    sh.show_cavity = False
    scene.display.render_aa = "FXAA"
    scene.render.image_settings.file_format = "FFMPEG"
    scene.render.ffmpeg.format = "MPEG4"
    scene.render.ffmpeg.codec = "H264"
    scene.render.ffmpeg.constant_rate_factor = "HIGH"
    scene.render.filepath = out_path

def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if "--export-waypoints" in argv:
        out = argv[argv.index("--export-waypoints") + 1]
        data = {"fps": FPS, "frames": FRAMES,
                "waypoints": [{"t": w[0], "pos": w[1], "target": w[2],
                               "roll_deg": w[3], "lens_mm": w[4], "beat": w[5]} for w in WAYPOINTS]}
        with open(out, "w") as fh:
            json.dump(data, fh, indent=1)
        print(f"[v5] waypoints exported: {out}")
        return
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.outliner.orphans_purge(do_recursive=True)
    build_world()
    apply_micro_motion()
    if any(a in argv for a in ("--video01", "--video01-magenta", "--video01-bg",
                               "--diagnose01")):
        build_camera01()
        bpy.context.scene.frame_end = FRAMES01
        if "--diagnose01" in argv:
            setup_scene(384, 216, os.path.join(HERE, "shot01_normal.mp4"))
            bpy.context.scene.frame_end = FRAMES01
            bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, "shot01.blend"))
            diagnose01(HERE)
            return
        if "--video01-magenta" in argv:
            bpy.context.scene.view_settings.view_transform = "Standard"
            bpy.context.scene.display.shading.light = "FLAT"
            bpy.context.scene.display.shading.color_type = "MATERIAL"
            mag = mat("MagentaKey", (1.0, 0.0, 1.0))
            for ob in bpy.data.objects:
                if ob.name.startswith(("Backdrop_", "Treeline_")) and ob.data.materials:
                    ob.data.materials[0] = mag
            if bpy.context.scene.world:
                bpy.context.scene.world.color = (1.0, 0.0, 1.0)
            setup_scene(384, 216, os.path.join(HERE, "shot01_magenta.mp4"))
            bpy.context.scene.display.shading.light = "FLAT"
            bpy.context.scene.frame_end = FRAMES01
            bpy.ops.render.render(animation=True)
            print("[s01] magenta video done")
            return
        if "--video01-bg" in argv:
            for ob in bpy.data.objects:
                if ob.name.startswith(("S_", "P_")):
                    ob.hide_render = True
            setup_scene(384, 216, os.path.join(HERE, "shot01_nextbg.mp4"))
            bpy.context.scene.frame_end = FRAMES01
            bpy.ops.render.render(animation=True)
            print("[s01] next-shot background video done")
            return
        setup_scene(384, 216, os.path.join(HERE, "shot01_normal.mp4"))
        bpy.context.scene.frame_end = FRAMES01
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, "shot01.blend"))
        bpy.ops.render.render(animation=True)
        print("[s01] normal video done")
        return
    build_camera()
    blend_path = os.path.join(HERE, "previs_v5.blend")
    if "--diagnose" in argv:
        setup_scene(384, 216, os.path.join(HERE, "previs_v5_preview.mp4"))
        bpy.ops.wm.save_as_mainfile(filepath=blend_path)
        diagnose(HERE)
        return
    if "--stills" in argv:
        setup_scene(384, 216, os.path.join(HERE, "previs_v5_preview.mp4"))
        bpy.ops.wm.save_as_mainfile(filepath=blend_path)
        scene = bpy.context.scene
        scene.render.image_settings.file_format = "PNG"
        frames = list(range(1, 241, 12)) + [16, 30, 51, 66, 70, 90, 94, 95, 96, 97, 110, 121, 134, 149, 158, 170, 180, 187, 193, 205, 211, 212, 213, 229]
        for f in sorted(set(frames)):
            scene.frame_set(f)
            scene.render.filepath = os.path.join(HERE, f"still_{f:03d}.png")
            bpy.ops.render.render(write_still=True)
        print(f"[v5] stills done: {len(set(frames))}")
        return
    if "--frames12" in argv:
        setup_scene(384, 216, os.path.join(HERE, "previs_v5_preview.mp4"))
        bpy.ops.wm.save_as_mainfile(filepath=blend_path)
        scene = bpy.context.scene
        scene.render.image_settings.file_format = "PNG"
        for f in (8, 24, 36, 42, 48, 54, 60, 66, 77, 90, 94, 96, 98, 102, 121, 151, 169, 186, 205, 211, 213, 215, 219, 223, 229, 235, 239):
            scene.frame_set(f)
            scene.render.filepath = os.path.join(HERE, f"sb_{f:03d}.png")
            bpy.ops.render.render(write_still=True)
        print("[v5] frames12 done")
        return
    if "--targets01" in argv:
        setup_scene(384, 216, os.path.join(HERE, "shot01_preview.mp4"))
        scene = bpy.context.scene
        scene.render.image_settings.file_format = "PNG"
        cam = bpy.data.objects["Camera"]
        cam.animation_data_clear()
        cam.rotation_mode = "QUATERNION"
        def shot(fname, pos, tgt, roll, lens):
            q, _u = frame_quaternion(Vector(pos), Vector(tgt),
                                     math.radians(roll))
            cam.location = Vector(pos)
            cam.rotation_quaternion = q
            cam.data.lens = lens
            scene.render.filepath = os.path.join(HERE, fname)
            bpy.ops.render.render(write_still=True)
        HEAD01 = (-0.189, 0.040, 1.243)
        # T1: photo occupancy - hero fills most of the frame height,
        # ball front-left fully in frame, opponent at the left edge
        shot("s01_t1.png", (-2.05, -0.06, 0.50), (0.02, 0.04, 0.42), -3, 20)
        # T2: ball + spike macro; opponent's legs hidden behind the ball
        shot("s01_t2.png", (-1.40, -0.39, 0.17), (-0.86, 0.04, 0.12), -3, 20)
        # T3: face close-up at the photo angle (kept from v1)
        shot("s01_t3.png", (-0.625, -0.025, 1.183), HEAD01, 2, 26)
        # T4: gaze leads forward; cheek/ear/head-roundness crosses the
        # LEFT frame edge only - centre opens to the depth.
        # a = just before, b = closest approach, c = just after
        shot("s01_t4a.png", (-0.42, -0.36, 1.24), (0.99, 1.05, 1.17), 3, 22)
        shot("s01_t4b.png", (-0.332, -0.249, 1.225), (1.20, 1.037, 1.15), 3, 22)
        shot("s01_t4c.png", (-0.26, -0.22, 1.22), (1.55, 0.625, 1.16), 3, 22)
        # T5: just after - his arm sweeps centre to the left edge,
        # the travel direction opens beyond
        T5 = ((0.30, -0.50, 1.08), (-3.55, -0.45, 0.50), 0, 20)
        shot("s01_t5.png", *T5)
        # provisional next shot in 3 approach stages (same viewpoint,
        # current subjects hidden, anonymous player grounded in depth)
        nxt = player("N_next", (-7.09, 0.80, 0), -10, M["opp_white"],
                     POSE_PHOTO_RUN, scale=0.85)
        for ob in bpy.data.objects:
            if ob.name.startswith(("S_", "P_")):
                ob.hide_render = True
        for i, p in enumerate(((-7.09, 0.80, 0), (-4.62, 0.37, 0),
                               (-2.85, 0.06, 0)), 1):
            nxt.location = p
            bpy.context.view_layer.update()
            shot(f"s01_t5_nextbg{i}.png", *T5)
        for ob in bpy.data.objects:
            if ob.name.startswith(("S_", "P_")):
                ob.hide_render = False
            if ob.name.startswith("N_next"):
                ob.hide_render = True
        # magenta variant of T5 (key opening; FLAT + Standard)
        bpy.context.scene.view_settings.view_transform = "Standard"
        bpy.context.scene.display.shading.light = "FLAT"
        bpy.context.scene.display.shading.color_type = "MATERIAL"
        mag = mat("MagentaKey", (1.0, 0.0, 1.0))
        for o in bpy.data.objects:
            if o.name.startswith(("Backdrop_", "Treeline_")) and o.data.materials:
                o.data.materials[0] = mag
        scene.world.color = (1.0, 0.0, 1.0)
        shot("s01_t5_magenta.png", *T5)
        print("[shot01] target stills v2 done")
        return
    if "--stills01" in argv:
        setup_scene(384, 216, os.path.join(HERE, "shot01_preview.mp4"))
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(HERE, "shot01.blend"))
        scene = bpy.context.scene
        scene.render.image_settings.file_format = "PNG"
        cam = bpy.data.objects["Camera"]
        cam.animation_data_clear()
        cam.rotation_mode = "QUATERNION"
        STILLS = [
            ("f01", (-2.42, 0.16, 0.62), (0.02, 0.10, 0.72), -3, 21),
            ("f02", (-1.75, -0.42, 0.24), (0.05, 0.0, 0.60), -6, 20),
            ("x1",  (-1.45, -0.30, 0.26), (-0.10, 0.0, 0.75), -3, 20),
            ("f03", (-1.35, -0.55, 0.45), (0.0, 0.0, 0.72), 2, 17),
            ("f04", (-1.00, -0.10, 1.33), (-0.13, 0.02, 1.30), 3, 26),
            ("x2",  (-0.80, -0.08, 1.32), (-0.22, 0.0, 1.27), 6, 22),
            ("f05", (-0.62, -0.52, 1.22), (-0.08, -0.30, 1.05), 6, 22),
            ("x3",  (-0.61, -0.55, 1.20), (-0.20, -0.68, 1.00), 5, 21),
            ("f06", (-0.85, -0.60, 1.16), (-1.75, -0.75, 0.85), 3, 21),
        ]
        prev_q, prev_up = None, None
        for name, pos, tgt, roll, lens in STILLS:
            q, up = frame_quaternion(Vector(pos), Vector(tgt),
                                     math.radians(roll), prev_q, prev_up)
            prev_q, prev_up = q, up
            cam.location = Vector(pos)
            cam.rotation_quaternion = q
            cam.data.lens = lens
            scene.render.filepath = os.path.join(HERE, f"s01_{name}.png")
            bpy.ops.render.render(write_still=True)
        # magenta variant of the exit frame: far background only is keyed;
        # FLAT shading so the key colour has no shading variation (Issue #11)
        bpy.context.scene.view_settings.view_transform = "Standard"
        bpy.context.scene.display.shading.light = "FLAT"
        bpy.context.scene.display.shading.color_type = "MATERIAL"
        mag = mat("MagentaKey", (1.0, 0.0, 1.0))
        for o in bpy.data.objects:
            if o.name.startswith(("Backdrop_", "Treeline_")) and o.data.materials:
                o.data.materials[0] = mag
        scene.world.color = (1.0, 0.0, 1.0)
        name, pos, tgt, roll, lens = STILLS[-1]
        q, up = frame_quaternion(Vector(pos), Vector(tgt),
                                 math.radians(roll), prev_q, prev_up)
        cam.location = Vector(pos)
        cam.rotation_quaternion = q
        cam.data.lens = lens
        scene.render.filepath = os.path.join(HERE, "s01_f06_magenta.png")
        bpy.ops.render.render(write_still=True)
        print("[shot01] stills done")
        return
    if "--preview" in argv:
        setup_scene(384, 216, os.path.join(HERE, "previs_v5_preview.mp4"))
    else:
        setup_scene(640, 360, os.path.join(HERE, "previs_v5.mp4"))
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    bpy.ops.render.render(animation=True)
    print(f"[v5] rendered: {bpy.context.scene.render.filepath}")

if __name__ == "__main__":
    main()
