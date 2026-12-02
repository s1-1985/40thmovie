#!/usr/bin/env python3
"""
Muse Linux / Blender 4.x Previs Generator for 40thmovie (Gemini Branch)
Generates 9:16 vertical pre-visualization scenes replicating the camera trajectories,
dutch angles, speed-ramps (bullet-time slow-mo + whip acceleration), and dense props/particles
analyzed from the 3 reference videos.

Usage:
  blender --background --python previs_generator.py -- --preset video_1_underwater_office --output ./out
"""

import argparse
import math
import os
import random
import sys
import bpy
from mathutils import Vector, Euler


PRESETS = {
    "video_1_underwater_office": {
        "seed": 1062,
        "duration_sec": 56.0,
        "cycles": 4,
        "lens_mm": 15.0,
        "roll_max_deg": 28.0,
        "speed_warp_amp": 0.032,
        "particle_count": 220,
        "world_color": (0.04, 0.16, 0.19, 1.0),
        "key_light_color": (0.65, 0.92, 1.00),
        "accent_color": (0.85, 0.96, 1.00, 1.0),
        "theme": "underwater_office",
    },
    "video_2_spark_hall": {
        "seed": 1061,
        "duration_sec": 47.8,
        "cycles": 4,
        "lens_mm": 14.0,
        "roll_max_deg": 34.0,
        "speed_warp_amp": 0.034,
        "particle_count": 300,
        "world_color": (0.12, 0.08, 0.04, 1.0),
        "key_light_color": (1.00, 0.78, 0.42),
        "accent_color": (1.00, 0.68, 0.18, 1.0),
        "theme": "spark_hall",
    },
    "video_3_retro_parlor": {
        "seed": 1060,
        "duration_sec": 73.8,
        "cycles": 5,
        "lens_mm": 15.5,
        "roll_max_deg": 30.0,
        "speed_warp_amp": 0.026,
        "particle_count": 200,
        "world_color": (0.14, 0.07, 0.05, 1.0),
        "key_light_color": (1.00, 0.82, 0.58),
        "accent_color": (0.95, 0.58, 0.22, 1.0),
        "theme": "retro_parlor",
    },
}


def parse_args():
    argv = sys.argv
    custom_argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    parser = argparse.ArgumentParser(description="40thmovie Gemini Previs Generator")
    parser.add_argument("--preset", choices=PRESETS.keys(), default="video_1_underwater_office")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--frames", type=int, default=0, help="Override total frames (0 = use preset duration)")
    parser.add_argument("--width", type=int, default=1080)
    parser.add_argument("--height", type=int, default=1920)
    parser.add_argument("--scale", type=int, default=50, help="Render resolution percentage")
    parser.add_argument("--output", type=str, default="./out_previs")
    parser.add_argument("--render", action="store_true", help="Render PNG sequence after saving .blend")
    return parser.parse_args(custom_argv)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def get_collection(name):
    if name in bpy.data.collections:
        return bpy.data.collections[name]
    col = bpy.data.collections.new(name)
    bpy.context.scene.collection.children.link(col)
    return col


def link_only(obj, col):
    for c in list(obj.users_collection):
        c.objects.unlink(obj)
    col.objects.link(obj)


def make_mat(name, color, roughness=0.45, metallic=0.05, emission=0.0):
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        bsdf.inputs["Base Color"].default_value = color
        bsdf.inputs["Roughness"].default_value = roughness
        bsdf.inputs["Metallic"].default_value = metallic
        if emission > 0.0 and "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = color
            bsdf.inputs["Emission Strength"].default_value = emission
    return mat


def warp_time(t, cycles, amp):
    """Monotonic non-linear time warp producing slow-motion valleys and fast dash peaks."""
    return t - amp * math.sin(math.tau * cycles * t)


def build_environment_and_actors(cfg, rng):
    stage_col = get_collection("01_Stage_Props")
    actor_col = get_collection("02_Actors_Crowd")
    fx_col = get_collection("03_Particles_FX")

    mat_floor = make_mat("Mat_Floor", (0.12, 0.13, 0.14, 1.0), roughness=0.65)
    mat_wood = make_mat("Mat_Furniture", (0.36, 0.22, 0.13, 1.0), roughness=0.40)
    mat_crt = make_mat("Mat_BeigeProp", (0.76, 0.72, 0.60, 1.0), roughness=0.35)
    mat_screen = make_mat("Mat_ScreenGlow", (0.25, 0.65, 0.75, 1.0), emission=2.2)
    mat_actor_a = make_mat("Mat_LeadActor", (0.18, 0.24, 0.42, 1.0), roughness=0.45)
    mat_actor_b = make_mat("Mat_SubActor", (0.68, 0.58, 0.46, 1.0), roughness=0.45)
    mat_mob = make_mat("Mat_CrowdMob", (0.22, 0.22, 0.26, 1.0), roughness=0.55)
    mat_fx = make_mat("Mat_ParticleFX", cfg["accent_color"], roughness=0.15, emission=4.0)
    mat_paper = make_mat("Mat_FlyingPaper", (0.92, 0.92, 0.90, 1.0), roughness=0.50, emission=0.4)

    # Floor & Back Wall
    bpy.ops.mesh.primitive_plane_add(size=18.0, location=(0.0, 1.5, 0.0))
    floor = bpy.context.active_object
    floor.name = "Env_Floor"
    floor.data.materials.append(mat_floor)
    link_only(floor, stage_col)

    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 5.8, 2.2))
    wall = bpy.context.active_object
    wall.name = "Env_BackWall"
    wall.scale = (14.0, 0.25, 4.4)
    wall.data.materials.append(mat_floor)
    link_only(wall, stage_col)

    # Theme-specific hero props (desks, CRT monitors, counter/mics, parlor tables/lamps)
    theme = cfg["theme"]
    if theme == "underwater_office":
        desks = [
            ("Desk_Center", (0.0, 1.6, 0.38), (1.8, 0.9, 0.76)),
            ("Desk_Left", (-1.9, 2.4, 0.38), (1.5, 0.9, 0.76)),
            ("Desk_Right", (1.9, 2.2, 0.38), (1.5, 0.9, 0.76)),
        ]
        for name, loc, scl in desks:
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=loc)
            d = bpy.context.active_object
            d.name = name
            d.scale = scl
            d.data.materials.append(mat_crt)
            link_only(d, stage_col)

            # CRT Monitor on each desk
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(loc[0], loc[1] + 0.1, 0.96))
            m = bpy.context.active_object
            m.name = f"{name}_CRT"
            m.scale = (0.42, 0.38, 0.38)
            m.data.materials.append(mat_screen)
            link_only(m, stage_col)

    elif theme == "spark_hall":
        # Long conference counter + tabletop microphones
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 1.5, 0.42))
        counter = bpy.context.active_object
        counter.name = "Hall_MainCounter"
        counter.scale = (5.4, 1.0, 0.84)
        counter.data.materials.append(mat_wood)
        link_only(counter, stage_col)

        for idx, mx in enumerate([-1.6, -0.5, 0.6, 1.7]):
            bpy.ops.mesh.primitive_cylinder_add(radius=0.04, depth=0.32, location=(mx, 1.2, 1.00))
            mic = bpy.context.active_object
            mic.name = f"Hall_Mic_{idx:02d}"
            mic.data.materials.append(mat_crt)
            link_only(mic, stage_col)

    else:  # retro_parlor
        tables = [
            ("Parlor_Table_Center", (0.0, 1.4, 0.32), 0.55),
            ("Parlor_Table_Left", (-1.6, 2.2, 0.32), 0.50),
            ("Parlor_Table_Right", (1.6, 2.0, 0.32), 0.50),
        ]
        for name, loc, rad in tables:
            bpy.ops.mesh.primitive_cylinder_add(radius=rad, depth=0.64, location=loc)
            t = bpy.context.active_object
            t.name = name
            t.data.materials.append(mat_wood)
            link_only(t, stage_col)

            # Glass lamp / teacup proxy on table
            bpy.ops.mesh.primitive_cone_add(radius1=0.16, radius2=0.07, depth=0.28, location=(loc[0], loc[1], 0.78))
            lamp = bpy.context.active_object
            lamp.name = f"{name}_Lamp"
            lamp.data.materials.append(mat_screen)
            link_only(lamp, stage_col)

    # Actors & Crowd Proxies (Torso + Head + Extended Punching Arm proxy)
    actor_specs = [
        ("Actor_Lead_1", (-0.75, 1.75, 0.0), mat_actor_a),
        ("Actor_Lead_2", (0.75, 1.85, 0.0), mat_actor_b),
        ("Actor_Lead_3", (0.05, 2.75, 0.0), mat_actor_a),
        ("Mob_01", (-2.10, 3.20, 0.0), mat_mob),
        ("Mob_02", (2.10, 3.10, 0.0), mat_mob),
        ("Mob_03", (-1.50, -0.35, 0.0), mat_mob),
        ("Mob_04", (1.55, -0.25, 0.0), mat_mob),
        ("Mob_05", (-0.90, 4.10, 0.0), mat_mob),
        ("Mob_06", (1.10, 4.20, 0.0), mat_mob),
    ]
    actors = []
    for name, base_loc, mat in actor_specs:
        bpy.ops.object.empty_add(type="PLAIN_AXES", location=base_loc)
        root = bpy.context.active_object
        root.name = name
        link_only(root, actor_col)

        # Torso
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 0.0, 1.05))
        body = bpy.context.active_object
        body.name = f"{name}_Body"
        body.scale = (0.44, 0.28, 0.72)
        body.data.materials.append(mat)
        body.parent = root
        link_only(body, actor_col)

        # Head
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.14, location=(0.0, 0.0, 1.56))
        head = bpy.context.active_object
        head.name = f"{name}_Head"
        head.data.materials.append(mat)
        head.parent = root
        link_only(head, actor_col)

        # Extended Fist/Arm proxy for near-miss framing
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.24, -0.32, 1.28))
        arm = bpy.context.active_object
        arm.name = f"{name}_Fist"
        arm.scale = (0.14, 0.48, 0.14)
        arm.data.materials.append(mat_crt)
        arm.parent = root
        link_only(arm, actor_col)

        actors.append(root)

    # Floating Particles (Bubbles / Sparks / Droplets & Flying Papers)
    particles = []
    for i in range(cfg["particle_count"]):
        is_paper = (i % 5 == 0)
        px = rng.uniform(-3.2, 3.2)
        py = rng.uniform(-1.8, 4.6)
        pz = rng.uniform(0.20, 3.10)
        if is_paper:
            bpy.ops.mesh.primitive_plane_add(size=0.22, location=(px, py, pz))
            p = bpy.context.active_object
            p.name = f"FX_Paper_{i:03d}"
            p.scale = (1.0, 1.4, 1.0)
            p.data.materials.append(mat_paper)
        else:
            bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=1, radius=0.028, location=(px, py, pz))
            p = bpy.context.active_object
            p.name = f"FX_SparkOrDrop_{i:03d}"
            if theme == "spark_hall":
                p.scale = (0.5, 3.2, 0.5)  # radial streak proxy
            p.data.materials.append(mat_fx)
        link_only(p, fx_col)
        particles.append((p, Vector((px, py, pz)), rng.uniform(0.5, 1.8), rng.uniform(0.0, math.tau), is_paper))

    return actors, particles


def setup_lighting(cfg):
    light_col = get_collection("04_Lighting")
    world = bpy.data.worlds.new("Previs_World")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = cfg["world_color"]
        bg.inputs["Strength"].default_value = 0.9

    bpy.ops.object.light_add(type="AREA", location=(0.0, 1.8, 3.9))
    top_light = bpy.context.active_object
    top_light.name = "Key_TopCeiling"
    top_light.data.energy = 850.0
    top_light.data.size = 4.2
    top_light.data.color = cfg["key_light_color"]
    link_only(top_light, light_col)

    bpy.ops.object.light_add(type="POINT", location=(0.0, 2.2, 1.5))
    burst_light = bpy.context.active_object
    burst_light.name = "Burst_CenterFlare"
    burst_light.data.energy = 420.0
    burst_light.data.color = cfg["key_light_color"]
    link_only(burst_light, light_col)


def animate_scene(scene, cfg, actors, particles):
    cam_col = get_collection("00_Camera")
    bpy.ops.object.camera_add(location=(0.0, -2.1, 1.25))
    cam = bpy.context.active_object
    cam.name = "Previs_MainCam_9x16"
    cam.data.lens = cfg["lens_mm"]
    cam.data.clip_start = 0.02
    cam.data.clip_end = 100.0
    link_only(cam, cam_col)
    scene.camera = cam

    f_start = scene.frame_start
    f_end = scene.frame_end
    span = max(1, f_end - f_start)
    cycles = cfg["cycles"]
    amp = cfg["speed_warp_amp"]
    roll_max = math.radians(cfg["roll_max_deg"])

    # Dense keyframe sampling with non-linear speed warp (bullet-time + whip dash)
    step_cam = max(2, span // 180)
    for step in range(0, span + 1, step_cam):
        f = f_start + step
        t_raw = step / span
        tau = warp_time(t_raw, cycles, amp)
        phase = math.tau * cycles * tau

        # Weaving S-curve + low-pass dive + high-angle pullout trajectory
        cx = 0.85 * math.sin(phase) + 0.25 * math.cos(2.0 * phase)
        cy = 0.45 - 2.35 * math.cos(phase) + 0.55 * math.sin(0.5 * phase)
        cz = 1.32 + 0.72 * math.sin(phase - 0.6) - 0.28 * math.cos(2.0 * phase)
        cz = max(0.35, cz)

        cam.location = Vector((cx, cy, cz))

        # Look target shifts smoothly between foreground action and crowd center
        target = Vector((
            0.35 * math.cos(phase),
            1.85 + 0.45 * math.sin(phase),
            1.18 + 0.22 * math.cos(phase),
        ))
        direction = (target - cam.location).normalized()
        quat = direction.to_track_quat("-Z", "Y")
        eul = quat.to_euler("XYZ")

        # Apply dynamic Dutch angle roll
        dutch_roll = roll_max * math.sin(phase + 0.4)
        cam.rotation_euler = Euler((eul.x, eul.y + dutch_roll, eul.z), "XYZ")
        cam.keyframe_insert(data_path="location", frame=f)
        cam.keyframe_insert(data_path="rotation_euler", frame=f)

    if cam.animation_data and cam.animation_data.action:
        for fc in cam.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "BEZIER"
                kp.handle_left_type = "AUTO_CLAMPED"
                kp.handle_right_type = "AUTO_CLAMPED"

    # Animate Actors & Crowd with matching time-warp
    step_act = max(3, span // 120)
    for idx, actor in enumerate(actors):
        base = actor.location.copy()
        for step in range(0, span + 1, step_act):
            f = f_start + step
            tau = warp_time(step / span, cycles, amp)
            p = math.tau * cycles * tau + idx * 0.9
            actor.location = base + Vector((
                0.22 * math.sin(p),
                0.18 * math.cos(1.3 * p),
                0.14 * abs(math.sin(1.7 * p)) if cfg["theme"] == "underwater_office" else 0.04 * abs(math.sin(2.0 * p)),
            ))
            actor.rotation_euler = Euler((
                math.radians(8.0 * math.sin(p)),
                math.radians(10.0 * math.cos(p)),
                math.radians(24.0 * math.sin(0.8 * p + idx)),
            ), "XYZ")
            actor.keyframe_insert(data_path="location", frame=f)
            actor.keyframe_insert(data_path="rotation_euler", frame=f)

    # Animate Floating Particles / Sparks / Papers
    step_fx = max(4, span // 90)
    for p_obj, base_p, spd, ph, is_paper in particles:
        for step in range(0, span + 1, step_fx):
            f = f_start + step
            tau = warp_time(step / span, cycles, amp) * spd
            if cfg["theme"] == "spark_hall" and not is_paper:
                # Radial burst expansion from (0, 2.2, 1.5)
                center = Vector((0.0, 2.2, 1.5))
                radial = (base_p - center)
                burst_factor = 0.3 + ((tau * 1.5 + ph / math.tau) % 1.0) * 1.8
                p_obj.location = center + radial * burst_factor
            else:
                p_obj.location = base_p + Vector((
                    0.35 * math.sin(math.tau * tau + ph),
                    0.35 * math.cos(math.tau * tau + ph),
                    0.40 * math.sin(math.tau * 1.2 * tau + ph),
                ))
            if is_paper:
                p_obj.rotation_euler = Euler((tau * 4.0 + ph, tau * 3.0, tau * 5.0), "XYZ")
                p_obj.keyframe_insert(data_path="rotation_euler", frame=f)
            p_obj.keyframe_insert(data_path="location", frame=f)


def configure_render(scene, args, cfg):
    total_frames = args.frames if args.frames > 0 else int(round(cfg["duration_sec"] * args.fps))
    scene.render.fps = args.fps
    scene.frame_start = 1
    scene.frame_end = total_frames
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = args.scale

    engines = {e.identifier for e in bpy.types.RenderSettings.bl_rna.properties["engine"].enum_items}
    scene.render.engine = "BLENDER_EEVEE_NEXT" if "BLENDER_EEVEE_NEXT" in engines else "BLENDER_EEVEE"
    scene.render.use_motion_blur = True
    scene.render.motion_blur_shutter = 0.5

    os.makedirs(args.output, exist_ok=True)
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = os.path.join(args.output, f"{args.preset}_")


def main():
    args = parse_args()
    cfg = PRESETS[args.preset]
    rng = random.Random(cfg["seed"])

    clear_scene()
    scene = bpy.context.scene
    configure_render(scene, args, cfg)
    actors, particles = build_environment_and_actors(cfg, rng)
    setup_lighting(cfg)
    animate_scene(scene, cfg, actors, particles)

    blend_path = os.path.join(args.output, f"{args.preset}_previs.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend_path)
    print(f"[SUCCESS] Saved Blender previs scene: {blend_path} (frames: 1..{scene.frame_end})")

    if args.render:
        bpy.ops.render.render(animation=True)
        print(f"[SUCCESS] Rendered animation frames to: {args.output}")


if __name__ == "__main__":
    main()
