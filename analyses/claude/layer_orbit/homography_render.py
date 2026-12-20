"""Render a scene of textured emission planes WITHOUT a 3D renderer.
A flat picture plane seen by a pinhole camera is an exact homography, so each layer
= warpPerspective of its PNG; layers are composited far->near in linear light.
Reads plane corners and camera from a .blend (bpy only for reading).
usage: python homography_render.py scene.blend out_dir f0 f1 [step]"""
import sys, os, time, numpy as np, cv2, bpy
from mathutils import Vector
from bpy_extras.object_utils import world_to_camera_view
argv = sys.argv[sys.argv.index("--")+1:] if "--" in sys.argv else sys.argv[1:]
blend, out, f0, f1 = argv[0], argv[1], int(argv[2]), int(argv[3]); step = int(argv[4]) if len(argv) > 4 else 1
os.makedirs(out, exist_ok=True)
bpy.ops.wm.open_mainfile(filepath=blend); sc = bpy.context.scene; cam = sc.camera
W, H = sc.render.resolution_x, sc.render.resolution_y
bg = np.array(sc.world.node_tree.nodes["Background"].inputs[0].default_value[:3], np.float32)  # linear
planes = []
for ob in sc.objects:
    if ob.type != "MESH" or not ob.data.materials: continue
    img = [n for n in ob.data.materials[0].node_tree.nodes if n.type == "TEX_IMAGE"][0].image
    a = cv2.imread(bpy.path.abspath(img.filepath), cv2.IMREAD_UNCHANGED)
    rgb = a[:, :, 2::-1].astype(np.float32)/255; al = a[:, :, 3].astype(np.float32)/255
    lin = np.where(rgb <= 0.04045, rgb/12.92, ((rgb+0.055)/1.055)**2.4)
    planes.append((ob, np.dstack([lin*al[..., None], al]).astype(np.float32)))  # premultiplied
def srgb(x): return np.where(x <= 0.0031308, x*12.92, 1.055*np.power(np.clip(x, 0, None), 1/2.4)-0.055)
for f in range(f0, f1+1, step):
    t = time.time(); sc.frame_set(f); cp = cam.matrix_world.translation
    acc = np.dstack([np.tile(bg, (H, W, 1)), np.ones((H, W))]).astype(np.float32)
    lst = []
    for ob, tex in planes:
        vs = [ob.matrix_world @ Vector(c) for c in ((-.5, -.5, 0), (.5, -.5, 0), (.5, .5, 0), (-.5, .5, 0))]
        cc = [world_to_camera_view(sc, cam, v) for v in vs]
        if min(c.z for c in cc) <= 0.01: continue
        dst = np.float32([[c.x*W, (1-c.y)*H] for c in cc])
        h, w = tex.shape[:2]; src = np.float32([[0, h], [w, h], [w, 0], [0, 0]])
        Hm = cv2.getPerspectiveTransform(src, dst)
        lst.append(((sum(vs, Vector())/4 - cp).length, Hm, tex))
    for d, Hm, tex in sorted(lst, key=lambda x: -x[0]):        # far -> near (painter)
        wp = cv2.warpPerspective(tex, Hm, (W, H), flags=cv2.INTER_LINEAR, borderValue=0)
        acc[..., :3] = wp[..., :3] + acc[..., :3]*(1-wp[..., 3:4])
    o = (np.clip(srgb(acc[..., :3]), 0, 1)*255+0.5).astype(np.uint8)
    cv2.imwrite(f"{out}/h{f:04d}.png", o[:, :, ::-1]); print(f, round(time.time()-t, 2), "s")
