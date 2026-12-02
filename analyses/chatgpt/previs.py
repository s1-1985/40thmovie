"""V5 camera/layout previs skeleton. Run in Blender headless.
Not render-tested. Proxy bodies are NOT reconstructed reference people.
blender -b --python previs.py -- --mode checks --out /tmp/v5_checks
Requires camera_keyframes.csv and scene_layout.csv adjacent to this file.
Use Workbench only; no automatic Cycles fallback.
"""
import argparse
import bisect
import csv
import math
import random
import sys
from pathlib import Path

import bpy
from mathutils import Vector, Quaternion

HERE = Path(__file__).resolve().parent
FPS = 24
END = 240
P = argparse.ArgumentParser()
P.add_argument("--mode", choices=["setup", "checks", "animatic", "full"], default="setup")
P.add_argument("--out", default="out_v5")
args = P.parse_args(sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else [])
out = Path(args.out).resolve()
out.mkdir(parents=True, exist_ok=True)
keys = list(csv.DictReader((HERE / "camera_keyframes.csv").open(encoding="utf-8")))
layout = list(csv.DictReader((HERE / "scene_layout.csv").open(encoding="utf-8")))
frames = [int(k["frame"]) for k in keys]
assert frames[0] == 1 and frames[-1] == END
assert frames == sorted(set(frames))
assert all((int(k["frame"])-1)/FPS - 1e-5 <= float(k["time_s"]) <=
           (int(k["frame"])-1)/FPS + 1e-5 for k in keys)

def curve(values, f):
    """Shape-preserving cubic Hermite per scalar; continuous derivative.
    No guarantee of swept-volume clearance. Validate every rendered frame.
    """
    if f <= frames[0]:
        return values[0]
    if f >= frames[-1]:
        return values[-1]
    n = len(values)
    delta = [(values[i+1]-values[i])/(frames[i+1]-frames[i]) for i in range(n-1)]
    m = [0.0]*n
    for i in range(1, n-1):
        d0, d1 = delta[i-1], delta[i]
        if d0*d1 > 0:
            h0, h1 = frames[i]-frames[i-1], frames[i+1]-frames[i]
            w0, w1 = 2*h1+h0, h1+2*h0
            m[i] = (w0+w1)/(w0/d0+w1/d1)
    i = bisect.bisect_right(frames, f)-1
    h = frames[i+1]-frames[i]
    t = (f-frames[i])/h
    return ((2*t**3-3*t*t+1)*values[i]+(t**3-2*t*t+t)*h*m[i]
            +(-2*t**3+3*t*t)*values[i+1]+(t**3-t*t)*h*m[i+1])

def channel(name, f):
    return curve([float(k[name]) for k in keys], f)

def vec(prefix, f):
    return Vector([channel(prefix+a, f) for a in "xyz"])

# A new in-memory scene; original files are not modified.
bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)
scene = bpy.context.scene
scene.render.engine = "BLENDER_WORKBENCH"
scene.render.resolution_x = 640 if args.mode == "full" else 384
scene.render.resolution_y = 360 if args.mode == "full" else 216
scene.render.resolution_percentage = 100
scene.render.fps = FPS
scene.render.fps_base = 1.0
scene.frame_start = 1
scene.frame_end = END
scene.render.image_settings.file_format = "PNG"
scene.render.image_settings.color_mode = "RGB"
shading = scene.display.shading
shading.color_type = "MATERIAL"
shading.light = "STUDIO"
shading.show_shadows = False
shading.show_cavity = False
shading.background_type = "WORLD"
scene.world.color = (0.12, 0.16, 0.20)

def mat(name, rgb):
    m = bpy.data.materials.new(name)
    m.diffuse_color = (*rgb, 1.0)
    return m

yellow = mat("team yellow", (0.90, 0.69, 0.05))
black = mat("team black", (0.035, 0.04, 0.045))
purple = mat("opponent placeholder; match source later", (0.50, 0.18, 0.55))
skin = mat("proxy skin", (0.65, 0.42, 0.27))
hair = mat("proxy hair", (0.08, 0.055, 0.04))
white = mat("ball", (0.9, 0.9, 0.86))
grass = mat("field", (0.24, 0.38, 0.13))
gold = mat("light proxy gold", (1.0, 0.63, 0.11))
blue = mat("light proxy blue", (0.35, 0.78, 1.0))
dirt = mat("soil", (0.30, 0.16, 0.07))

def set_mat(o, material):
    o.data.materials.append(material)
    return o

def sphere(name, p, scale, material, parent=None):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, location=p)
    o = bpy.context.object
    o.name = name
    o.scale = scale
    if parent:
        o.parent = parent
    return set_mat(o, material)

def rod(name, a, b, r, material, parent=None):
    a, b = Vector(a), Vector(b)
    d = b-a
    bpy.ops.mesh.primitive_cylinder_add(vertices=10, radius=r,
        depth=d.length, location=(a+b)/2)
    o = bpy.context.object
    o.name = name
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = d.to_track_quat("Z", "Y")
    if parent:
        o.parent = parent
    return set_mat(o, material)

def pose_rod(o, a, b, base_length, f):
    a, b = Vector(a), Vector(b)
    d = b-a
    o.location = (a+b)/2
    q = d.to_track_quat("Z", "Y")
    if o.rotation_quaternion.dot(q) < 0:
        q.negate()
    o.rotation_quaternion = q
    o.scale.z = d.length/base_length
    for prop in ("location", "rotation_quaternion", "scale"):
        o.keyframe_insert(data_path=prop, frame=f)

def shirt(root, main):
    # A tapered elliptical torso with vertical stripe material bands.
    verts = []
    N = 24
    for z, rx, ry in ((0.70, .13, .085), (1.13, .19, .095)):
        verts.extend([(rx*math.cos(2*math.pi*i/N),
                       ry*math.sin(2*math.pi*i/N), z) for i in range(N)])
    faces = [(i,(i+1)%N,(i+1)%N+N,i+N) for i in range(N)]
    faces += [tuple(reversed(range(N))), tuple(range(N,2*N))]
    mesh = bpy.data.meshes.new(root.name+" torso")
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(root.name+" torso", mesh)
    scene.collection.objects.link(obj)
    obj.parent = root
    mesh.materials.append(yellow if main else purple)
    mesh.materials.append(black if main else purple)
    for i,p in enumerate(mesh.polygons):
        p.material_index = (i//2)%2 if i<N else 0
    return obj

def person(row):
    ident = row["id"]
    h = float(row["height_m"])
    role = row["role"]
    main = role != "opponent"
    root = bpy.data.objects.new(ident, None)
    scene.collection.objects.link(root)
    root.location = [float(row[a]) for a in "xyz"]
    yaw = float(row["yaw_deg"])
    if role == "huddle":
        # Face the centre, rather than relying on arbitrary ring label yaw.
        yaw = math.degrees(math.atan2(-root.location.x, root.location.y-9.68))
    root.rotation_euler.z = math.radians(yaw)
    root.scale = (h/1.43,)*3
    shirt(root, main)
    cloth = yellow if main else purple
    sphere(ident+" pelvis",(0,0,.70),(.145,.09,.11),black,root)
    sphere(ident+" head",(0,-.012,1.33),(.090,.082,.115),skin,root)
    sphere(ident+" hair",(0,.006,1.395),(.093,.084,.066),hair,root)
    sphere(ident+" nose",(0,-.094,1.32),(.022,.020,.030),skin,root)
    # Starting pose placeholders. Replace by photo-matched rig before approval.
    for s in (-1,1):
        hip = (s*.085,0,.71)
        knee = (s*.13,-.15 if s==1 else .11,.43)
        ankle = (s*.145,-.20 if s==1 else .20,.085)
        rod(ident+" thigh",hip,knee,.060,black,root)
        sphere(ident+" knee",knee,(.051,.051,.051),skin,root)
        rod(ident+" shin",knee,ankle,.043,cloth,root)
        sphere(ident+" shoe",(ankle[0],ankle[1]-.055,.052),(.054,.105,.050),black,root)
        shoulder=(s*.175,0,1.095)
        reach = .34 if (ident=="B_main" and s==1) or role=="huddle" else .12
        elbow=(s*(.18+reach*.6),-.035,.98)
        wrist=(s*(.18+reach),-.075,.85 if role!="huddle" else 1.08)
        upper=rod(ident+" sleeve",shoulder,elbow,.041,cloth,root)
        fore=rod(ident+" forearm",elbow,wrist,.033,skin,root)
        hand=sphere(ident+" hand",wrist,(.036,.034,.045),skin,root)
        lu=(Vector(elbow)-Vector(shoulder)).length
        lf=(Vector(wrist)-Vector(elbow)).length
        for f, amt in ((1,0),(120,0.025),(240,0.055)):
            e=Vector(elbow)+Vector((0,-amt*.4,amt*.15))
            w=Vector(wrist)+Vector((0,-amt,amt*.3))
            pose_rod(upper,shoulder,e,lu,f)
            pose_rod(fore,e,w,lf,f)
            hand.location=w
            hand.keyframe_insert(data_path="location",frame=f)

bpy.ops.mesh.primitive_plane_add(size=40,location=(0,5,0))
set_mat(bpy.context.object,grass)
for row in layout:
    if row["role"]=="ball":
        p=Vector([float(row[a]) for a in "xyz"])
        o=sphere(row["id"],p,(.10,)*3,white)
        o.rotation_euler=(0,0,0)
        o.keyframe_insert(data_path="rotation_euler",frame=1)
        o.rotation_euler=(.25,.1,0)
        o.keyframe_insert(data_path="rotation_euler",frame=END)
    else:
        person(row)

# Low-cost world-space cues: soil near ground, sweat near bodies, and long thin
# gold/blue marker streaks. Not finished particles or real lighting.
rng=random.Random(40)
for cy in (1.35,2.95,4.78,5.66,7.04,7.60,9.68):
    for i in range(10):
        p=Vector((rng.uniform(-.9,.9),cy+rng.uniform(-.55,.55),rng.uniform(.07,.35)))
        o=sphere("soil",p,(.012,.009,.007),dirt)
        o.keyframe_insert(data_path="location",frame=1)
        o.location.z+=.025
        o.keyframe_insert(data_path="location",frame=END)
    for i in range(6):
        p=Vector((rng.uniform(-1,1),cy+rng.uniform(-.5,.5),rng.uniform(.95,1.55)))
        o=sphere("sweat proxy",p,(.008,)*3,blue)
        o.keyframe_insert(data_path="location",frame=1)
        o.location.z-=.04
        o.keyframe_insert(data_path="location",frame=END)
for cy in (1.8,4.2,6.0,8.15):
    for i in range(14):
        a=Vector((rng.uniform(-1.35,1.35),cy+rng.uniform(-.35,.35),rng.uniform(.2,2.1)))
        b=a+Vector((rng.uniform(-.04,.04),rng.uniform(.09,.30),rng.uniform(-.04,.04)))
        rod("light cue",a,b,.004,gold if i%3 else blue)

bpy.ops.object.camera_add()
cam=bpy.context.object
scene.camera=cam
cam.rotation_mode="QUATERNION"
cam.data.sensor_width=36
cam.data.sensor_fit="HORIZONTAL"
cam.data.clip_start=.03
cam.data.clip_end=100
previous_q=None
previous_p=None
with (out/"camera_preflight.csv").open("w",newline="",encoding="utf-8") as fp:
    w=csv.writer(fp)
    w.writerow(["frame","time_s","x","y","z","speed_m_s","roll_deg","lens_mm"])
    for f in range(1,END+1):
        p=vec("",f)
        target=vec("target_",f)
        direction=target-p
        assert p.z>.03 and direction.length>.01, (f,p,target)
        q=direction.to_track_quat("-Z","Y")
        q=q @ Quaternion((0,0,1),math.radians(channel("roll_deg",f)))
        if previous_q is not None and q.dot(previous_q)<0:
            q.negate()
        cam.location=p
        cam.rotation_quaternion=q
        cam.data.lens=channel("lens_mm",f)
        cam.keyframe_insert(data_path="location",frame=f)
        cam.keyframe_insert(data_path="rotation_quaternion",frame=f)
        cam.data.keyframe_insert(data_path="lens",frame=f)
        w.writerow([f,(f-1)/FPS,*p,0 if previous_p is None else (p-previous_p).length*FPS,
                    channel("roll_deg",f),cam.data.lens])
        previous_q=q.copy()
        previous_p=p.copy()

scene.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=str(out/"v5_proxy.blend"))
if args.mode!="setup":
    if args.mode=="checks":
        render_frames=sorted(set(frames+[max(1,f-2) for f in (35,85,151,208)]+
            [min(END,f+2) for f in (35,85,151,208)]))
    elif args.mode=="animatic":
        render_frames=list(range(1,END+1,4))
    else:
        render_frames=list(range(1,END+1))
    for f in render_frames:
        scene.frame_set(f)
        scene.render.filepath=str(out/f"frame_{f:04d}.png")
        bpy.ops.render.render(write_still=True)
print("Proxy only. Verify pose, composition and swept clearance before approval.")
