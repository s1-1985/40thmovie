#!/usr/bin/env python3
"""
previs.py  --  10秒プリビズ (Claude 担当案)  Blender 用スクリプト

使い方 (Muse の headless Blender):
    blender -b -P previs.py -- --csv camera_keyframes.csv --out //out/previs_lo --res 960x540 --engine workbench
    # 静止画チェック (数フレームだけ):
    blender -b -P previs.py -- --stills 0,36,72,108,144,180,216,240 --out //out/still --res 480x270
    # 画像素材 (許諾済みの切り抜きPNG) を使う場合:
    blender -b -P previs.py -- --assets /path/to/cutouts   (ファイル名規約は muse_instructions.md 参照)

pip の bpy (Blender as a Python module) でも `import previs` ではなく
`python previs.py --csv ...` として同じ引数で動く。

設計方針
  * 座標は Blender 標準 (Z-up, メートル)。主役選手の足元が原点、顔は -Y 側 (カメラ開始側) を向く。
  * カメラ軌道の唯一の正本は camera_keyframes.csv (0.125s 刻み)。本スクリプトは
    CSV を Catmull-Rom で毎フレームに補間し、位置・注視点・ロール・焦点距離を直接キー付けする。
  * Workbench 専用 (Cycles/EEVEE は使わない)。人物は「実写切り抜きカード」または
    プロキシ (縞の胴体=主役) を置く。画像が無い環境でもそのまま動く。
  * bpy が無い環境でも、LAYOUT / load_keyframes / sample_camera はそのまま import できる
    (tools/check_path.py が幾何検証に利用)。

検証状況: bpy 5.3.0 (pip) + Python 3.13 で CSV 読み込み・シーン構築・Workbench 静止画/PNG 連番出力を実行確認。
          Muse 環境の Blender バージョン差 (特に 3.x/4.x の API 差) は未検証。冒頭の try/except で吸収してある。
"""
import csv
import math
import os
import sys

try:
    import bpy  # type: ignore
    import bmesh  # type: ignore
    from mathutils import Matrix, Vector  # type: ignore
    HAVE_BPY = True
except Exception:  # pragma: no cover
    HAVE_BPY = False

FPS = 24
FRAMES = 240            # 10.0 s  (frame 0..240 を key。レンダは 1..240 の 240 フレーム)
ASPECT = (16, 9)
SENSOR_W = 36.0         # mm (Blender 既定。lens_mm は 35mm 判換算の水平画角基準)

# ----------------------------------------------------------------------------
# 空間配置 (メートル, Z-up). camera_keyframes.csv と tools/check_path.py が同じ値を使う
# ----------------------------------------------------------------------------
def _unit2(v):
    n = math.hypot(*v)
    return (v[0] / n, v[1] / n)

LAYOUT = {
    # id: dict(feet=(x,y), face=向き(2D), h=身長, kit=衣装, arms=[(肩xyz, 手先xyz), ...])
    "H": dict(feet=(0.00, 0.00), face=_unit2((0.30, -0.95)), h=1.80, r=0.28, kit="stripe",
              role="主役 (黄黒ストライプ)",
              arms=[((-0.30, 0.02, 1.48), (-0.45, -0.40, 1.25)),
                    ((0.30, -0.02, 1.48), (0.52, -0.45, 1.55))]),
    "O1": dict(feet=(-1.15, -1.25), face=_unit2((0.65, 0.75)), h=1.85, r=0.27, kit="dark",
               role="相手 (腕を伸ばす = 開始時の前景マクロ)",
               arms=[((-1.05, -1.15, 1.50), (-0.75, -0.80, 1.40)),
                     ((-1.35, -1.20, 1.50), (-1.60, -1.00, 1.10))]),
    "O2": dict(feet=(-1.90, 0.90), face=_unit2((-0.5, -0.85)), h=1.80, r=0.27, kit="red",
               role="相手 (背を向ける = 遮蔽物)", arms=[((-1.8, 0.8, 1.45), (-1.5, 0.4, 1.2))]),
    "T1": dict(feet=(1.40, 0.40), face=_unit2((-0.85, -0.5)), h=1.78, r=0.27, kit="stripe_b",
               role="味方 (高さ0.9m腰部で遮蔽ワイプ)", arms=[((1.25, 0.30, 1.45), (0.80, -0.10, 1.60))]),
    "T2": dict(feet=(3.30, 2.40), face=_unit2((-0.7, -0.7)), h=1.75, r=0.27, kit="stripe_b",
               role="味方 (外周)", arms=[]),
    # 回廊 (B5) の視差を作る前景/中景の人物
    "C1": dict(feet=(-1.10, 3.10), face=_unit2((0.3, -1.0)), h=1.80, r=0.27, kit="dark",
               role="回廊・奥列", arms=[]),
    "C2": dict(feet=(0.30, 2.95), face=_unit2((0.0, -1.0)), h=1.84, r=0.27, kit="dark",
               role="回廊・遮蔽ワイプ#2 (暗色の背中)", arms=[((0.15, 2.9, 1.5), (0.0, 2.45, 1.7))]),
    "C3": dict(feet=(1.60, 3.20), face=_unit2((-0.2, -1.0)), h=1.78, r=0.27, kit="red",
               role="回廊・奥列", arms=[]),
    "C4": dict(feet=(0.90, 1.60), face=_unit2((-0.5, -0.8)), h=1.76, r=0.27, kit="white",
               role="回廊・内側の列", arms=[((0.8, 1.5, 1.45), (0.5, 1.1, 1.3))]),
    "R":  dict(feet=(3.40, -1.60), face=_unit2((-0.9, 0.4)), h=1.78, r=0.27, kit="black",
               role="審判/第三者 (外周)", arms=[]),
}

# 中景のモブ (半径 3.2〜6.5m、固定乱数で再現可能)
def _mob(seed=7, n=9):
    import random
    rnd = random.Random(seed)
    out = []
    for i in range(n):
        ang = rnd.uniform(0, 2 * math.pi)
        rad = rnd.uniform(3.4, 6.5)
        x, y = rad * math.cos(ang), rad * math.sin(ang)
        # 近すぎ/経路上は避ける
        if any(math.hypot(x - p["feet"][0], y - p["feet"][1]) < 1.2 for p in LAYOUT.values()):
            continue
        out.append(dict(id="M%d" % (i + 1), feet=(x, y), face=_unit2((-x, -y)), h=rnd.uniform(1.65, 1.88),
                        r=0.27, kit=rnd.choice(["stripe_b", "dark", "red", "white"]), arms=[]))
    return out

MOBS = _mob()

FACE_R = 0.11                     # 顔 (頭部) 球の半径 [m]
HERO_FACE_H = 0.24                # 顔の縦サイズ (顎〜額) [m]

def hero_face_center():
    f = LAYOUT["H"]["face"]
    return (0.12 * f[0], 0.12 * f[1], 1.66)

def obstacles():
    """カメラ貫通チェック用の障害物。('cap', a, b, r, id) = 線分カプセル。"""
    obs = []
    for pid, p in list(LAYOUT.items()) + [(m["id"], m) for m in MOBS]:
        x, y = p["feet"]
        obs.append(("cap", (x, y, 0.0), (x, y, p["h"] - 0.12), p["r"], pid))
        for k, (a, b) in enumerate(p["arms"]):
            obs.append(("cap", a, b, 0.07, "%s.arm%d" % (pid, k)))
    return obs

# ----------------------------------------------------------------------------
# CSV と補間 (純 Python)
# ----------------------------------------------------------------------------
KEY_COLS = ["time_s", "frame", "x", "y", "z", "target_x", "target_y", "target_z",
            "roll_deg", "lens_mm", "subject", "beat"]

def load_keyframes(path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(dict(t=float(r["time_s"]), frame=int(r["frame"]),
                             pos=(float(r["x"]), float(r["y"]), float(r["z"])),
                             tgt=(float(r["target_x"]), float(r["target_y"]), float(r["target_z"])),
                             roll=float(r["roll_deg"]), lens=float(r["lens_mm"]),
                             subject=r["subject"], beat=r["beat"]))
    return rows

def _cr(p0, p1, p2, p3, u):
    """一様 Catmull-Rom (スカラー or タプル)。"""
    def f(a, b, c, d):
        return 0.5 * ((2 * b) + (-a + c) * u + (2 * a - 5 * b + 4 * c - d) * u * u + (-a + 3 * b - 3 * c + d) * u ** 3)
    if isinstance(p1, (tuple, list)):
        return tuple(f(p0[i], p1[i], p2[i], p3[i]) for i in range(len(p1)))
    return f(p0, p1, p2, p3)

def sample_camera(rows, frame):
    """frame (float 可) におけるカメラ状態 dict(pos,tgt,roll,lens)。"""
    t = frame / FPS
    dt = rows[1]["t"] - rows[0]["t"]
    i = int(max(0, min(len(rows) - 2, math.floor((t - rows[0]["t"]) / dt))))
    u = (t - rows[i]["t"]) / dt
    g = lambda k: rows[max(0, min(len(rows) - 1, k))]
    out = {}
    for key in ("pos", "tgt", "roll", "lens"):
        out[key] = _cr(g(i - 1)[key], g(i)[key], g(i + 1)[key], g(i + 2)[key], u)
    return out

def basis(pos, tgt, roll_deg):
    """カメラ基底 (right, up, forward)。roll>0 = 右へバンク (画面は反時計回りに傾く)。"""
    f = [tgt[i] - pos[i] for i in range(3)]
    n = math.sqrt(sum(c * c for c in f)) or 1e-9
    f = [c / n for c in f]
    z = (0.0, 0.0, 1.0)
    r = [f[1] * z[2] - f[2] * z[1], f[2] * z[0] - f[0] * z[2], f[0] * z[1] - f[1] * z[0]]
    rn = math.sqrt(sum(c * c for c in r))
    if rn < 1e-6:                       # 真上/真下: 補助軸
        r = [1.0, 0.0, 0.0]
    else:
        r = [c / rn for c in r]
    u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]]
    th = math.radians(roll_deg)
    c, s = math.cos(th), math.sin(th)
    r2 = [r[i] * c - u[i] * s for i in range(3)]
    u2 = [u[i] * c + r[i] * s for i in range(3)]
    return r2, u2, f

def fov_deg(lens_mm):
    h = 2 * math.degrees(math.atan(SENSOR_W / 2 / lens_mm))
    v = 2 * math.degrees(math.atan(math.tan(math.radians(h / 2)) * ASPECT[1] / ASPECT[0]))
    return h, v

# ----------------------------------------------------------------------------
# ここから Blender 依存
# ----------------------------------------------------------------------------
KIT_COL = {
    "skin": (0.80, 0.62, 0.50, 1), "dark": (0.06, 0.07, 0.10, 1), "red": (0.55, 0.08, 0.08, 1),
    "white": (0.85, 0.85, 0.85, 1), "black": (0.02, 0.02, 0.02, 1), "yellow": (1.0, 0.80, 0.0, 1),
    "stripe_b": (0.95, 0.75, 0.05, 1), "ground": (0.16, 0.30, 0.14, 1), "line": (0.9, 0.9, 0.9, 1),
    "crowd": (0.35, 0.30, 0.30, 1), "dust": (0.95, 0.92, 0.85, 1), "stand": (0.18, 0.18, 0.22, 1),
}

CARDS = []   # (card object, feet xy)  --billboard で毎フレーム カメラ方向へ向ける

def billboard_cards(rows, objs=None):
    """切り抜きカードを毎フレームカメラへ向ける (Z軸回りのみ)。
    背面映写の回避・本人の顔の正対維持のための措置。俯瞰(ピッチ<-60°)ではカードは斜めに見える点に注意。"""
    prev = {}
    for fr in range(0, FRAMES + 1):
        cp = sample_camera(rows, fr)["pos"]
        for ob, feet in (objs or CARDS):
            a = math.atan2(cp[1] - feet[1], cp[0] - feet[0]) + math.pi / 2
            if ob.name in prev:                      # 角度の巻き戻り防止 (unwrap)
                while a - prev[ob.name] > math.pi:
                    a -= 2 * math.pi
                while a - prev[ob.name] < -math.pi:
                    a += 2 * math.pi
            prev[ob.name] = a
            ob.rotation_euler = (0, 0, a)
            ob.keyframe_insert("rotation_euler", frame=fr)

def _mat(name, col):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.diffuse_color = col
    return m

def _add_mesh_obj(name, bm, mat=None, coll=None):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    (coll or bpy.context.scene.collection).objects.link(ob)
    if mat:
        ob.data.materials.append(mat)
    return ob

def _cyl(bm, a, b, r, seg=10, cap=True):
    a, b = Vector(a), Vector(b)
    d = b - a
    mid = (a + b) / 2
    dn = d.normalized()
    up = "X" if abs(dn.y) > 0.9 else "Y"          # 追跡軸と up 軸が一致する縮退を避ける
    rot = dn.to_track_quat("Z", up).to_matrix().to_4x4()
    M = Matrix.Translation(mid) @ rot
    bmesh.ops.create_cone(bm, cap_ends=cap, cap_tris=False, segments=seg, radius1=r, radius2=r,
                          depth=d.length, matrix=M)

def _sphere(bm, c, r, sub=2):
    bmesh.ops.create_uvsphere(bm, u_segments=12, v_segments=8, radius=r, matrix=Matrix.Translation(c))

def build_person(pid, p, coll, assets=None):
    """プロキシ人物 (縞=黄黒の胴体)。assets に切り抜き PNG があればカードに差し替え。"""
    x, y = p["feet"]
    h = p["h"]
    kit = p["kit"]
    ob_list = []
    # 実写切り抜きカード
    if assets:
        for cand in (pid, pid.rstrip("0123456789")):
            path = os.path.join(assets, cand + ".png")
            if os.path.exists(path):
                return [_card(pid, path, (x, y), p["face"], h, coll)]
    # プロキシ: 脚(2) + 胴(縞) + 頭 + 腕
    skin = _mat("skin", KIT_COL["skin"])
    dark = _mat("dark", KIT_COL["dark"])
    yel = _mat("yellow", KIT_COL["yellow"])
    base = {"stripe": None, "stripe_b": None}.get(kit, _mat("kit_" + kit, KIT_COL.get(kit, KIT_COL["dark"])))
    # 脚
    bm = bmesh.new()
    for s in (-0.10, 0.10):
        fx, fy = p["face"]
        ox, oy = -fy * s, fx * s
        _cyl(bm, (x + ox, y + oy, 0.02), (x + ox, y + oy, 0.92), 0.085)
    ob_list.append(_add_mesh_obj(pid + "_legs", bm, dark if kit.startswith("stripe") else (base or dark), coll))
    # 胴 (縞: 8 段)
    n = 8 if kit.startswith("stripe") else 1
    z0, z1 = 0.92, h - 0.30
    for k in range(n):
        bm = bmesh.new()
        za = z0 + (z1 - z0) * k / n
        zb = z0 + (z1 - z0) * (k + 1) / n
        _cyl(bm, (x, y, za), (x, y, zb), p["r"] * 0.92, seg=14)
        mat = (yel if k % 2 == 0 else dark) if kit.startswith("stripe") else base
        ob_list.append(_add_mesh_obj("%s_torso%d" % (pid, k), bm, mat, coll))
    # 頭
    bm = bmesh.new()
    hc = hero_face_center() if pid == "H" else (x + 0.10 * p["face"][0], y + 0.10 * p["face"][1], h - 0.14)
    if pid != "H":
        pass
    _sphere(bm, Vector(hc), FACE_R + 0.02)
    ob_list.append(_add_mesh_obj(pid + "_head", bm, skin, coll))
    # 目と鼻 (顔の向きの確認用。切り抜き画像では不要)
    fx, fy = p["face"]
    bm = bmesh.new()
    for sgn in (-1, 1):
        _sphere(bm, Vector((hc[0] + fx * 0.115 - fy * 0.045 * sgn, hc[1] + fy * 0.115 + fx * 0.045 * sgn, hc[2] + 0.03)), 0.017)
    _sphere(bm, Vector((hc[0] + fx * 0.135, hc[1] + fy * 0.135, hc[2] - 0.01)), 0.02)
    ob_list.append(_add_mesh_obj(pid + "_facefeat", bm, dark, coll))
    # 腕
    for k, (a, b) in enumerate(p["arms"]):
        bm = bmesh.new()
        _cyl(bm, a, b, 0.065)
        m = (yel if kit.startswith("stripe") else (base or dark))
        ob_list.append(_add_mesh_obj("%s_arm%d" % (pid, k), bm, m, coll))
        bm = bmesh.new()
        _sphere(bm, Vector(b), 0.07)
        ob_list.append(_add_mesh_obj("%s_hand%d" % (pid, k), bm, skin, coll))
    return ob_list

def _card(pid, path, feet, face, h, coll):
    """切り抜き PNG をカード (ビルボード) として配置。高さ h に合わせ、縦横比は画像から。"""
    img = bpy.data.images.load(path)
    w = h * img.size[0] / max(1, img.size[1])
    bm = bmesh.new()
    v = [bm.verts.new(c) for c in ((-w / 2, 0, 0), (w / 2, 0, 0), (w / 2, 0, h), (-w / 2, 0, h))]
    f = bm.faces.new(v)
    uv = bm.loops.layers.uv.new("UV")
    for loop, uvc in zip(f.loops, ((0, 0), (1, 0), (1, 1), (0, 1))):
        loop[uv].uv = uvc
    ob = _add_mesh_obj("card_" + pid, bm, None, coll)
    m = bpy.data.materials.new("mat_" + pid)
    m.use_nodes = True
    nt = m.node_tree
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    bsdf = nt.nodes.get("Principled BSDF")
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
    # 透過カード (アルファ付き切り抜き)。Blender のバージョン差を吸収
    for attr, val in (("blend_method", "BLEND"), ("surface_render_method", "BLENDED")):
        try:
            setattr(m, attr, val)
        except Exception:
            pass
    m.use_backface_culling = False
    m.show_transparent_back = False
    ob.data.materials.append(m)
    ob.location = (feet[0], feet[1], 0)
    ob.rotation_euler = (0, 0, math.atan2(face[1], face[0]) + math.pi / 2)
    CARDS.append((ob, feet))
    return ob

def build_scene(assets=None, seed=3):
    import random
    rnd = random.Random(seed)
    sc = bpy.context.scene
    coll = sc.collection
    # 地面 + ライン (視差の手がかり)
    bm = bmesh.new()
    bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=40)
    _add_mesh_obj("ground", bm, _mat("ground", KIT_COL["ground"]), coll)
    bm = bmesh.new()
    for i in range(-8, 9):
        _cyl(bm, (-18, i * 2.0, 0.005), (18, i * 2.0, 0.005), 0.04, seg=4)
    for i in range(-8, 9):
        _cyl(bm, (i * 2.0, -18, 0.005), (i * 2.0, 18, 0.005), 0.04, seg=4)
    _add_mesh_obj("lines", bm, _mat("line", KIT_COL["line"]), coll)
    # 人物
    for pid, p in LAYOUT.items():
        build_person(pid, p, coll, assets)
    for m in MOBS:
        build_person(m["id"], m, coll, assets)
    # 観客席 (背景の高密度 = 奥行きの層): +Y 側の弧、段々状。カード 140 枚
    crowd = bmesh.new()
    for i in range(140):
        ang = math.radians(rnd.uniform(25, 155))
        rad = rnd.uniform(9.5, 15.0)
        tier = int((rad - 9.5) / 1.8)
        z = 0.8 + tier * 0.7
        x, y = rad * math.cos(ang), rad * math.sin(ang)
        w, hh = 0.5, rnd.uniform(0.9, 1.3)
        a = ang + math.pi
        cx, cy = math.cos(a + math.pi / 2) * w / 2, math.sin(a + math.pi / 2) * w / 2
        vs = [crowd.verts.new(c) for c in ((x - cx, y - cy, z), (x + cx, y + cy, z),
                                           (x + cx, y + cy, z + hh), (x - cx, y - cy, z + hh))]
        crowd.faces.new(vs)
    _add_mesh_obj("crowd", crowd, _mat("crowd", KIT_COL["crowd"]), coll)
    bm = bmesh.new()
    for tier in range(4):
        bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((0, 12.2 + tier * 1.8, 0.35 + tier * 0.7))
                              @ Matrix.Diagonal((40, 1.8, 0.7, 1)))
    _add_mesh_obj("stand", bm, _mat("stand", KIT_COL["stand"]), coll)
    # 浮遊粒子 2 層 (土・水滴・芝)。ゆっくり漂わせる (人物が超スローなので粒子も遅い)
    for layer, (n, rad, drift) in enumerate(((420, 0.012, 0.05), (36, 0.035, 0.09))):
        bm = bmesh.new()
        for _ in range(n):
            c = Vector((rnd.uniform(-4.5, 4.5), rnd.uniform(-4.0, 4.0), rnd.uniform(0.1, 3.4)))
            bmesh.ops.create_icosphere(bm, subdivisions=1, radius=rad * rnd.uniform(0.6, 1.6),
                                       matrix=Matrix.Translation(c))
        ob = _add_mesh_obj("particles_%d" % layer, bm, _mat("dust", KIT_COL["dust"]), coll)
        ob.location = (0, 0, 0)
        ob.keyframe_insert("location", frame=0)
        ob.location = (drift * 0.8 * FRAMES / FPS, drift * FRAMES / FPS, 0.05 * FRAMES / FPS)
        ob.keyframe_insert("location", frame=FRAMES)
        for fc in (ob.animation_data.action.fcurves if hasattr(ob.animation_data.action, "fcurves") else []):
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"

def make_camera(rows, sc):
    cam_data = bpy.data.cameras.new("PrevisCam")
    cam_data.sensor_width = SENSOR_W
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.clip_start = 0.02
    cam_data.clip_end = 120
    cam = bpy.data.objects.new("PrevisCam", cam_data)
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.rotation_mode = "QUATERNION"
    # 被写界深度 (Workbench でも有効)。開口はやや浅く
    cam_data.dof.use_dof = True
    cam_data.dof.aperture_fstop = 2.8
    prev_q = None
    for fr in range(0, FRAMES + 1):
        s = sample_camera(rows, fr)
        pos, tgt = s["pos"], s["tgt"]
        r, u, f = basis(pos, tgt, s["roll"])
        m = Matrix(((r[0], u[0], -f[0]), (r[1], u[1], -f[1]), (r[2], u[2], -f[2])))
        q = m.to_quaternion()
        if prev_q is not None and q.dot(prev_q) < 0:
            q.negate()
        prev_q = q
        cam.location = pos
        cam.rotation_quaternion = q
        cam_data.lens = s["lens"]
        cam_data.dof.focus_distance = max(0.1, math.dist(pos, tgt))
        cam.keyframe_insert("location", frame=fr)
        cam.keyframe_insert("rotation_quaternion", frame=fr)
        cam_data.keyframe_insert("lens", frame=fr)
        cam_data.dof.keyframe_insert("focus_distance", frame=fr)
    return cam

def setup_render(sc, res, out, engine="workbench", video=False):
    w, h = [int(v) for v in res.lower().split("x")]
    sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = w, h, 100
    sc.render.fps = FPS
    sc.frame_start, sc.frame_end = 1, FRAMES
    sc.render.engine = "BLENDER_WORKBENCH"      # Cycles は使用禁止
    d = sc.display
    d.shading.light = "FLAT"
    # TEXTURE: 切り抜きカードは画像テクスチャ、プロキシはマテリアル色(ビューポート色)で表示される
    d.shading.color_type = "TEXTURE"
    d.shading.show_cavity = True
    d.shading.cavity_type = "BOTH"
    d.shading.show_object_outline = False
    sc.display.render_aa = "8"
    try:
        sc.world.color = (0.03, 0.03, 0.05)
    except Exception:
        pass
    sc.render.filepath = out
    if video:
        try:
            try:
                sc.render.image_settings.media_type = "VIDEO"   # Blender 5.x
            except Exception:
                pass
            sc.render.image_settings.file_format = "FFMPEG"
            sc.render.ffmpeg.format = "MPEG4"
            sc.render.ffmpeg.codec = "H264"
            sc.render.ffmpeg.constant_rate_factor = "MEDIUM"
        except Exception as e:  # pragma: no cover
            print("[previs] ffmpeg 出力に失敗。PNG 連番にフォールバック:", e)
            sc.render.image_settings.file_format = "PNG"
    else:
        sc.render.image_settings.file_format = "PNG"

def main(argv):
    import argparse
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--csv", default=os.path.join(here, "camera_keyframes.csv"))
    ap.add_argument("--out", default=os.path.join(here, "preview", "previs"))
    ap.add_argument("--res", default="960x540")
    ap.add_argument("--assets", default=None, help="切り抜きPNGのフォルダ (任意)")
    ap.add_argument("--stills", default=None, help="カンマ区切りフレーム番号。指定時は静止画のみ")
    ap.add_argument("--billboard", action="store_true", help="切り抜きカードを常にカメラ方向へ向ける (--assets 時に推奨)")
    ap.add_argument("--video", action="store_true", help="Blender の ffmpeg で mp4 を直接出力")
    ap.add_argument("--save-blend", default=None)
    a = ap.parse_args(argv)
    if not HAVE_BPY:
        print("bpy が見つからない。Blender の -P で実行するか pip の bpy を入れる。")
        return 2
    rows = load_keyframes(a.csv)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.world = bpy.data.worlds.new("W")
    build_scene(a.assets)
    make_camera(rows, sc)
    if a.billboard and CARDS:
        billboard_cards(rows)
    setup_render(sc, a.res, a.out, video=a.video)
    if a.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=a.save_blend)
    if a.stills:
        for fr in [int(v) for v in a.stills.split(",")]:
            sc.frame_set(fr)
            sc.render.filepath = "%s_%04d.png" % (a.out, fr)
            bpy.ops.render.render(write_still=True)
            print("[previs] still", sc.render.filepath)
    else:
        bpy.ops.render.render(animation=True)
    return 0

if __name__ == "__main__":
    av = sys.argv
    sys.exit(main(av[av.index("--") + 1:] if "--" in av else av[1:]))
