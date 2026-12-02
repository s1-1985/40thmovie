#!/usr/bin/env python3
"""
40thmovie / Muse analysis - 10 second one-take previs (Blender 4.2, headless)

Reference grammar transferred from the analysed vertical bullet-time videos
(frozen crowd, camera-only motion, extreme close passes, occlusion wipes,
roll, height dives) onto a dense cluster of soccer photo scenes.

Protagonist: yellow/black striped player. The world (players, balls,
particles) is essentially frozen; only the camera travels.

Usage:
  blender --background --python previs.py                # 640x360 mp4
  blender --background --python previs.py -- --preview   # 384x216 mp4
  blender --background --python previs.py -- --stills    # key beat PNGs
  blender --background --python previs.py -- --export-csv camera_keyframes.csv

Renderer: BLENDER_WORKBENCH only. Cycles is never used (project rule).
Coordinates: metres, Z-up. Pitch on XY, camera travels mainly +X.
Scenes: A duel (0,0) / B dribble (3.2,-1.2) / C header (5.6,1.4) /
        D shot (8.6,-0.8) / E huddle (12.2,0.6)
"""

import bpy
import math
import os
import sys
from mathutils import Vector

FPS = 24
FRAMES = 240  # 10.0 s
HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()

# --------------------------------------------------------------------------
# Camera keys: (frame, pos, target, roll_deg, lens_mm, subject, beat)
# This table is the single source of truth; camera_keyframes.csv is
# generated from it with --export-csv.
# --------------------------------------------------------------------------
KEYS = [
    (1,   (0.78, -0.20, 1.55), (0.22, 0.00, 1.56),  -6, 24, "A_hero_face",  "OPEN_FACE_MACRO"),
    (13,  (0.84, -0.02, 1.52), (0.22, 0.00, 1.56), -10, 24, "A_hero_face",  "OPEN_FACE_MACRO"),
    (25,  (0.62, -0.48, 1.32), (0.05, -0.10, 1.25), -16, 24, "A_hero_side", "SLIDE_ALONG_BODY"),
    (37,  (1.15, -0.95, 0.80), (2.90, -1.15, 0.25), -22, 26, "B_ball", "SWING_OUT_AND_DROP"),
    (49,  (1.70, -0.85, 0.42), (3.10, -1.18, 0.18), -12, 26, "B_ball", "LOW_APPROACH"),
    (61,  (2.45, -0.55, 0.20), (3.25, -1.20, 0.11),   4, 24, "B_ball", "GROUND_SKIM"),
    (73,  (3.05, -1.05, 0.16), (3.45, -1.25, 0.25),  10, 24, "B_ball_boot", "BALL_MACRO"),
    (85,  (3.90, -1.05, 0.60), (4.50, -0.60, 1.15),  18, 26, "B2_arm_gap", "RISE_TO_ARM_GAP"),
    (97,  (4.48, -0.88, 1.02), (4.55, -0.55, 1.30),  30, 28, "B2_arm_gap", "UNDER_ARM_PASS"),
    (103, (5.15, 0.35, 1.50),  (5.70, 1.40, 1.82),  26, 27, "C_hero_face", "GAP_EXIT_GAZE_DOWN"),
    (109, (5.55, 0.72, 1.55),  (5.70, 1.40, 1.82),  20, 26, "C_hero_face", "APPROACH_C_FACE"),
    (121, (6.32, 1.12, 1.76),  (5.70, 1.40, 1.82),   8, 24, "C_hero_face", "C_FACE_MACRO"),
    (133, (6.55, 1.30, 2.05),  (7.20, 0.60, 1.00),  -8, 26, "C_heads_top", "CLIMB_OVER_HEADS"),
    (145, (6.90, 0.90, 2.15),  (9.25, -0.80, 0.15), -28, 28, "D_ball", "OVERHEAD_PEAK"),
    (157, (7.35, 0.55, 1.35),  (9.25, -0.80, 0.15), -26, 26, "D_ball", "DIVE_TO_D"),
    (169, (8.15, -0.15, 0.55), (9.25, -0.80, 0.15), -14, 24, "D_ball", "DIVE_LOW"),
    (181, (8.85, -0.55, 0.18), (9.35, -0.82, 0.30),  -4, 24, "D_ball_boot", "BALL_MACRO_2"),
    (193, (9.70, -0.20, 1.00), (8.75, -0.80, 1.58),  10, 26, "D_hero_face", "LOOKBACK_D_FACE"),
    (205, (10.50, 0.10, 1.50), (11.80, 0.55, 1.20),  14, 28, "E_huddle", "PULL_TO_E"),
    (217, (11.30, 0.02, 1.98), (12.20, 0.60, 1.25),   6, 30, "E_huddle", "HUDDLE_APPROACH_HIGH"),
    (229, (12.02, 1.30, 2.12), (12.20, 0.60, 1.25),   2, 30, "E_huddle", "OVER_HUDDLE"),
    (240, (12.75, 2.15, 2.20), (12.20, 0.55, 1.15),   0, 32, "E_huddle", "RELEASE_SETTLE"),
]

# Joint positions of the camera per key (used by diagnostics)
FIGURE_HEADS = []   # filled while building players: (name, world Vector)


# --------------------------------------------------------------------------
# Materials (Workbench reads diffuse_color)
# --------------------------------------------------------------------------
def mat(name, color, emission=None, estr=2.0):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*color, 1.0)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*color, 1.0)
    bsdf.inputs["Roughness"].default_value = 0.85
    if emission is not None:
        bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
        bsdf.inputs["Emission Strength"].default_value = estr
    return m


M = {}


def build_materials():
    M["skin"] = mat("Skin", (0.78, 0.55, 0.40))
    M["hair"] = mat("Hair", (0.08, 0.06, 0.05))
    M["stripe_y"] = mat("StripeYellow", (0.95, 0.75, 0.05))
    M["stripe_b"] = mat("StripeBlack", (0.05, 0.05, 0.06))
    M["shorts_b"] = mat("ShortsBlack", (0.06, 0.06, 0.07))
    M["opp_green"] = mat("OppGreenBib", (0.10, 0.65, 0.25))
    M["opp_white"] = mat("OppWhite", (0.88, 0.88, 0.90))
    M["opp_red"] = mat("OppRed", (0.75, 0.12, 0.12))
    M["opp_blue"] = mat("OppBlue", (0.12, 0.25, 0.80))
    M["mate_y"] = mat("MateYellowPlain", (0.92, 0.72, 0.08))
    M["boot"] = mat("Boot", (0.10, 0.08, 0.08))
    M["ball"] = mat("BallWhite", (0.92, 0.92, 0.92))
    M["ball_p"] = mat("BallPatch", (0.08, 0.08, 0.10))
    M["pitch"] = mat("Pitch", (0.10, 0.38, 0.14))
    M["pitch2"] = mat("PitchDark", (0.08, 0.30, 0.11))
    M["line"] = mat("PitchLine", (0.90, 0.90, 0.90))
    M["mote"] = mat("MoteLight", (1.0, 0.95, 0.80), emission=(1.0, 0.95, 0.8), estr=1.2)
    M["grass_p"] = mat("GrassParticle", (0.35, 0.70, 0.25))
    M["dirt_p"] = mat("DirtParticle", (0.42, 0.30, 0.16))


# --------------------------------------------------------------------------
# Primitives
# --------------------------------------------------------------------------
def seg(parent, p1, p2, r, material, name="seg"):
    """Cylinder between two joint points (local space of parent)."""
    a, b = Vector(p1), Vector(p2)
    mid = (a + b) / 2
    d = b - a
    length = d.length
    bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=r, depth=length, location=mid)
    o = bpy.context.active_object
    o.name = name
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = d.to_track_quat("Z", "Y")
    if material:
        o.data.materials.append(material)
    o.parent = parent
    return o


def ball(parent, loc, r, name="ball"):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=r, location=loc, segments=18, ring_count=12)
    o = bpy.context.active_object
    o.name = name
    o.data.materials.append(M["ball"])
    # two dark patches suggest a match ball without modelling panels
    for dx, dy in ((r * 0.75, 0), (-r * 0.6, r * 0.5)):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=r * 0.42, location=(loc[0] + dx, loc[1] + dy, loc[2] + r * 0.55), segments=10, ring_count=8)
        p = bpy.context.active_object
        p.data.materials.append(M["ball_p"])
        p.parent = parent
    o.parent = parent
    return o


# --------------------------------------------------------------------------
# Player built from joints. Local space: facing +X, side axis Y, ground z=0.
# joints: dict overriding BASE_JOINTS. kind: hero (stripes) / plain material.
# --------------------------------------------------------------------------
BASE = {
    "pelvis": (0, 0, 0.98), "neck": (0.03, 0, 1.46), "head": (0.05, 0, 1.65),
    "shL": (0, -0.23, 1.42), "elL": (-0.05, -0.48, 1.18), "wrL": (0.05, -0.62, 0.95),
    "shR": (0, 0.23, 1.42), "elR": (-0.05, 0.48, 1.18), "wrR": (0.05, 0.62, 0.95),
    "hipL": (0, -0.11, 0.94), "kneeL": (0.10, -0.14, 0.50), "ankL": (0.05, -0.15, 0.06),
    "hipR": (0, 0.11, 0.94), "kneeR": (-0.08, 0.14, 0.50), "ankR": (-0.02, 0.15, 0.06),
}


def player(name, pos, yaw_deg, kit, pose=None, airborne=0.0):
    j = dict(BASE)
    if pose:
        j.update(pose)
    root = bpy.data.objects.new(name, None)
    root.location = (pos[0], pos[1], airborne)
    root.rotation_euler = (0, 0, math.radians(yaw_deg))
    bpy.context.collection.objects.link(root)

    torso_mats = [M["stripe_b"], M["stripe_y"], M["stripe_b"]] if kit == "hero" else [kit, kit, kit]
    p, n = Vector(j["pelvis"]), Vector(j["neck"])
    for i in range(3):  # torso in 3 bands (stripes for the hero)
        a = p.lerp(n, i / 3)
        b = p.lerp(n, (i + 1) / 3)
        seg(root, a, b, 0.145, torso_mats[i], f"{name}_torso{i}")
    # head + hair cap
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.115, location=j["head"], segments=14, ring_count=10)
    head = bpy.context.active_object
    head.name = f"{name}_head"
    head.data.materials.append(M["skin"])
    head.parent = root
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.118, location=(j["head"][0] - 0.015, j["head"][1], j["head"][2] + 0.028), segments=12, ring_count=8)
    hair = bpy.context.active_object
    hair.scale = (1, 1, 0.78)
    hair.data.materials.append(M["hair"])
    hair.parent = root
    # nose bump: makes the facing direction readable on the featureless proxy
    bpy.ops.mesh.primitive_cone_add(
        vertices=8, radius1=0.028, radius2=0.004, depth=0.07,
        location=(j["head"][0] + 0.115, j["head"][1], j["head"][2] - 0.01),
        rotation=(0, math.radians(90), 0))
    nose = bpy.context.active_object
    nose.name = f"{name}_nose"
    nose.data.materials.append(M["skin"])
    nose.parent = root
    seg(root, j["neck"], j["head"], 0.05, M["skin"], f"{name}_neck")
    for s in ("L", "R"):
        upper = torso_mats[1] if kit == "hero" else kit
        seg(root, j[f"sh{s}"], j[f"el{s}"], 0.052, upper, f"{name}_uarm{s}")
        seg(root, j[f"el{s}"], j[f"wr{s}"], 0.045, M["skin"], f"{name}_farm{s}")
        seg(root, j[f"hip{s}"], j[f"knee{s}"], 0.075, M["shorts_b"] if kit == "hero" else kit, f"{name}_thigh{s}")
        seg(root, j[f"knee{s}"], j[f"ank{s}"], 0.055, M["skin"], f"{name}_shin{s}")
        seg(root, j[f"ank{s}"], (j[f"ank{s}"][0] + 0.16, j[f"ank{s}"][1], 0.035), 0.045, M["boot"], f"{name}_boot{s}")
    # register head world position for camera diagnostics
    hw = root.matrix_world @ Vector(j["head"]) if False else Vector(pos) + Vector((0, 0, airborne + j["head"][2]))
    FIGURE_HEADS.append((name, hw))
    return root


# Poses (joint overrides) ----------------------------------------------------
POSE_DUEL_HERO = {  # leaning in, right shoulder forward, arms battling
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
POSE_DRIBBLE_HERO = {  # low over the ball, left arm out for balance
    "pelvis": (0, 0, 0.88), "neck": (0.14, 0, 1.32), "head": (0.20, 0, 1.49),
    "shL": (0.12, -0.23, 1.28), "elL": (0.02, -0.55, 1.14), "wrL": (-0.10, -0.78, 0.96),
    "shR": (0.12, 0.23, 1.28), "elR": (0.30, 0.46, 1.06), "wrR": (0.18, 0.62, 0.88),
    "kneeL": (0.30, -0.13, 0.44), "ankL": (0.36, -0.14, 0.05),
    "kneeR": (-0.10, 0.14, 0.42), "ankR": (0.16, 0.16, 0.05),
}
POSE_SLIDE_OPP = {  # B2: upright press, right arm raised/open = the gap arm
    "pelvis": (0, 0, 0.96), "neck": (-0.04, 0, 1.44), "head": (-0.06, 0, 1.62),
    "shL": (-0.02, -0.23, 1.40), "elL": (-0.20, -0.44, 1.16), "wrL": (-0.06, -0.60, 0.94),
    "shR": (-0.02, 0.23, 1.40), "elR": (0.16, 0.52, 1.52), "wrR": (0.38, 0.66, 1.38),
    "kneeL": (0.20, -0.15, 0.48), "ankL": (0.28, -0.17, 0.05),
    "kneeR": (-0.18, 0.15, 0.47), "ankR": (-0.30, 0.17, 0.05),
}
POSE_HEADER_HERO = {  # airborne, neck extended up to the ball
    "pelvis": (0, 0, 1.02), "neck": (0.06, 0, 1.52), "head": (0.10, 0, 1.72),
    "shL": (0.04, -0.23, 1.48), "elL": (-0.16, -0.48, 1.30), "wrL": (-0.28, -0.60, 1.08),
    "shR": (0.04, 0.23, 1.48), "elR": (0.24, 0.50, 1.34), "wrR": (0.40, 0.60, 1.16),
    "kneeL": (0.24, -0.14, 0.55), "ankL": (0.10, -0.15, 0.12),
    "kneeR": (-0.20, 0.15, 0.58), "ankR": (-0.34, 0.17, 0.16),
}
POSE_HEADER_OPP = dict(POSE_HEADER_HERO, **{
    "head": (0.02, 0, 1.70), "neck": (0.0, 0, 1.50),
    "elL": (0.22, -0.50, 1.32), "wrL": (0.36, -0.62, 1.14),
    "elR": (-0.18, 0.48, 1.30), "wrR": (-0.30, 0.60, 1.10),
})
POSE_SHOT_HERO = {  # right leg swung back, body torqued, arms wide
    "pelvis": (0, 0, 0.93), "neck": (0.10, 0, 1.40), "head": (0.15, 0, 1.58),
    "shL": (0.08, -0.23, 1.36), "elL": (-0.10, -0.54, 1.24), "wrL": (-0.26, -0.72, 1.10),
    "shR": (0.08, 0.23, 1.36), "elR": (0.28, 0.52, 1.22), "wrR": (0.44, 0.66, 1.06),
    "kneeL": (0.16, -0.13, 0.46), "ankL": (0.20, -0.14, 0.05),
    "kneeR": (-0.42, 0.16, 0.62), "ankR": (-0.62, 0.18, 0.34),
}
POSE_GK_OPP = {  # set position, arms half open
    "pelvis": (0, 0, 0.90), "neck": (-0.06, 0, 1.36), "head": (-0.08, 0, 1.54),
    "shL": (-0.04, -0.23, 1.32), "elL": (0.12, -0.50, 1.10), "wrL": (0.30, -0.58, 0.92),
    "shR": (-0.04, 0.23, 1.32), "elR": (0.12, 0.50, 1.10), "wrR": (0.30, 0.58, 0.92),
    "kneeL": (0.14, -0.20, 0.44), "ankL": (0.16, -0.24, 0.05),
    "kneeR": (0.14, 0.20, 0.44), "ankR": (0.16, 0.24, 0.05),
}


def build_world():
    build_materials()
    # Pitch: two-tone slabs + line markings
    for i, x in enumerate(range(-4, 18, 2)):
        bpy.ops.mesh.primitive_cube_add(location=(x + 1, 0, -0.02))
        o = bpy.context.active_object
        o.dimensions = (2.0, 12.0, 0.04)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        o.data.materials.append(M["pitch"] if i % 2 == 0 else M["pitch2"])
    for loc, dims in [((6.5, 0, 0.005), (0.08, 12.0, 0.01)),
                      ((2.0, -3.4, 0.005), (9.0, 0.08, 0.01)),
                      ((11.0, 3.2, 0.005), (6.0, 0.08, 0.01))]:
        bpy.ops.mesh.primitive_cube_add(location=loc)
        o = bpy.context.active_object
        o.dimensions = dims
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        o.data.materials.append(M["line"])

    world_root = bpy.data.objects.new("World", None)
    bpy.context.collection.objects.link(world_root)

    # Scene A - duel at origin. Hero faces +X, opponent faces -X, shoulders in.
    player("A_hero", (0, 0, 0), 0, "hero", POSE_DUEL_HERO)
    player("A_opp", (0.62, 0.42, 0), 180, M["opp_green"], POSE_DUEL_OPP)
    ball(world_root, (0.48, -0.42, 0.11), 0.11, "A_ball")
    # Scene B - dribble. Hero low over ball; B2 pressing with open right arm.
    player("B_hero", (3.05, -1.55, 0), 25, "hero", POSE_DRIBBLE_HERO)
    player("B_opp", (4.35, -0.30, 0), 205, M["opp_white"], POSE_SLIDE_OPP)
    ball(world_root, (3.28, -1.22, 0.11), 0.11, "B_ball")
    # Scene C - header contest, both airborne, ball above between the heads.
    player("C_hero", (5.60, 1.40, 0), 10, "hero", POSE_HEADER_HERO, airborne=0.10)
    player("C_opp", (6.05, 1.95, 0), 190, M["opp_red"], POSE_HEADER_OPP, airborne=0.08)
    ball(world_root, (5.80, 1.62, 2.02), 0.11, "C_ball")
    # Scene D - shot. Hero wound up; keeper set beyond the ball.
    player("D_hero", (8.60, -0.80, 0), 5, "hero", POSE_SHOT_HERO)
    player("D_opp_gk", (10.05, -0.55, 0), 180, M["opp_blue"], POSE_GK_OPP)
    ball(world_root, (9.28, -0.81, 0.11), 0.11, "D_ball")
    # Scene E - huddle ring of team-mates around a central hero (backs out).
    player("E_hero", (12.20, 0.60, 0), -90, "hero", None)
    for i, (dx, dy, yaw) in enumerate([(-0.85, 0.0, 0), (0.85, 0.0, 180), (0.0, -0.85, -90),
                                       (0.0, 0.85, 90), (-0.62, -0.62, -45), (0.62, 0.62, 135)]):
        player(f"E_mate{i}", (12.20 + dx, 0.60 + dy, 0), yaw, M["mate_y"], None)

    # Particles: frozen motes (light/sweat), grass and dirt near the balls.
    import random
    random.seed(40)
    proto = None
    for i in range(240):
        x = random.uniform(-1.5, 14.5)
        y = random.uniform(-3.2, 3.6)
        z = random.uniform(0.05, 2.7)
        bpy.ops.mesh.primitive_cube_add(location=(x, y, z))
        o = bpy.context.active_object
        kind = random.random()
        o.dimensions = (random.uniform(0.008, 0.02), random.uniform(0.008, 0.02), random.uniform(0.03, 0.10))
        o.rotation_euler = (random.uniform(0, 3.1), random.uniform(0, 3.1), random.uniform(0, 3.1))
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        o.data.materials.append(M["mote"] if kind < 0.6 else (M["grass_p"] if kind < 0.82 else M["dirt_p"]))
        o.parent = world_root
    # A few long light streaks along the travel corridor
    for (x, y, z, rz) in [(0.8, 0.9, 1.1, 0.6), (2.2, -0.4, 0.5, 0.2), (4.6, 0.6, 1.6, 0.9),
                          (6.8, 0.4, 1.8, 0.4), (9.0, 0.2, 0.7, 0.7), (11.2, 1.2, 1.9, 0.3)]:
        bpy.ops.mesh.primitive_cube_add(location=(x, y, z), rotation=(0, 0, rz))
        o = bpy.context.active_object
        o.dimensions = (0.006, 0.006, 0.55)
        bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
        o.data.materials.append(M["mote"])
        o.parent = world_root

    # Lights (Workbench shading uses scene lights in STUDIO mode only via
    # shading settings; lights still matter if the file is opened in Eevee)
    bpy.ops.object.light_add(type="SUN", location=(4, -3, 8))
    sun = bpy.context.active_object
    sun.data.energy = 2.5
    sun.rotation_euler = (math.radians(50), 0, math.radians(30))
    bpy.context.scene.world.color = (0.012, 0.02, 0.035)


# --------------------------------------------------------------------------
# Camera
# --------------------------------------------------------------------------
def look_euler(cam_pos, target, roll_deg):
    direction = Vector(target) - Vector(cam_pos)
    rot = direction.to_track_quat("-Z", "Y").to_euler()
    # apply roll around the view axis (local Z)
    roll = math.radians(roll_deg)
    q = rot.to_quaternion()
    from mathutils import Quaternion
    qr = Quaternion((math.cos(roll / 2), 0, 0, math.sin(roll / 2)))
    return (q @ qr).to_euler()


def build_camera():
    data = bpy.data.cameras.new("Camera")
    data.clip_start = 0.05
    data.clip_end = 200
    cam = bpy.data.objects.new("Camera", data)
    bpy.context.collection.objects.link(cam)
    bpy.context.scene.camera = cam
    for frame, pos, tgt, roll, lens, _s, _b in KEYS:
        cam.location = pos
        cam.rotation_euler = look_euler(pos, tgt, roll)
        cam.keyframe_insert("location", frame=frame)
        cam.keyframe_insert("rotation_euler", frame=frame)
        data.lens = lens
        data.keyframe_insert("lens", frame=frame)
    for action_owner in (cam.animation_data.action, data.animation_data.action if data.animation_data else None):
        if not action_owner:
            continue
        for fc in action_owner.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "BEZIER"
                kp.handle_left_type = "AUTO_CLAMPED"
                kp.handle_right_type = "AUTO_CLAMPED"
    return cam


def diagnostics():
    """Sample the evaluated camera path; report min distance to heads."""
    scene = bpy.context.scene
    deps = bpy.context.evaluated_depsgraph_get()
    cam = scene.camera
    worst = []
    for f in range(1, FRAMES + 1):
        scene.frame_set(f)
        ev = cam.evaluated_get(deps)
        cp = ev.matrix_world.translation
        for name, hw in FIGURE_HEADS:
            d = (cp - hw).length
            worst.append((d, f, name))
    worst.sort()
    print("[diag] closest camera-to-head approaches:")
    for d, f, name in worst[:6]:
        print(f"[diag]   frame {f:3d}  {name:10s}  {d:.3f} m")
    print(f"[diag] min over all frames/heads: {worst[0][0]:.3f} m (frame {worst[0][1]})")


# --------------------------------------------------------------------------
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
    if "--export-csv" in argv:
        out = argv[argv.index("--export-csv") + 1]
        with open(out, "w") as fh:
            fh.write("time_s,frame,x,y,z,target_x,target_y,target_z,roll_deg,lens_mm,subject,beat\n")
            for frame, pos, tgt, roll, lens, subj, beat in KEYS:
                fh.write(f"{(frame-1)/FPS:.3f},{frame},{pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f},"
                         f"{tgt[0]:.2f},{tgt[1]:.2f},{tgt[2]:.2f},{roll},{lens},{subj},{beat}\n")
        print(f"[previs] csv exported: {out}")
        return

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.outliner.orphans_purge(do_recursive=True)
    build_world()
    build_camera()

    blend_path = os.path.join(HERE, "previs.blend")
    if "--stills" in argv:
        setup_scene(640, 360, os.path.join(HERE, "previs.mp4"))
        bpy.ops.wm.save_as_mainfile(filepath=blend_path)
        diagnostics()
        scene = bpy.context.scene
        scene.render.image_settings.file_format = "PNG"
        for f in (1, 25, 61, 85, 91, 97, 103, 121, 145, 181, 193, 205, 217, 240):
            scene.frame_set(f)
            scene.render.filepath = os.path.join(HERE, f"still_{f:03d}.png")
            bpy.ops.render.render(write_still=True)
            print(f"[previs] still frame {f} done")
        return

    if "--preview" in argv:
        setup_scene(384, 216, os.path.join(HERE, "previs_preview.mp4"))
    else:
        setup_scene(640, 360, os.path.join(HERE, "previs.mp4"))
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    diagnostics()
    bpy.ops.render.render(animation=True)
    print(f"[previs] rendered: {bpy.context.scene.render.filepath}")


if __name__ == "__main__":
    main()
