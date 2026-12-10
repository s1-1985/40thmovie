"""Camera path shared by px_cam.py (render) and face_paste_cfg.py. Units: metres, photo camera at origin, +y forward, +z up."""
import math, numpy as np
from scipy.interpolate import PchipInterpolator
def sm(x): x=min(max(x,0),1); return x*x*(3-2*x)
def setup(C, W, H):
    F = float(C.get("F", 4800.0)); D = C["hero_dist"]; fx_, fy_ = C["face"][:2]
    bx0, by0, bx1, by1 = C["hero_box"]; cx, cy = (bx0+bx1)/2, (by0+by1)/2
    return dict(F=F, D=D, s=C.get("side", 1), hx=(fx_ - W/2)/F*D, fz=-(fy_ - H/2)/F*D, cxm=(cx - W/2)/F*D, czm=-(cy - H/2)/F*D,
                Zl=0.86*C["far_dist"], FR=int(round(C.get("dur", 6.0)*24)), W=W, H=H)
def path(C, P, t):
    D, s, hx, fz = P["D"], P["s"], P["hx"], P["fz"]
    if C["move"] == "PASS":
        e = C.get("end", 1.24)
        y = float(PchipInterpolator([0,.25,.5,.75,1],[0,.305*D,.639*D,.963*D,e*D])(t))
        lat = C.get("lat", 0.8)
        x = (hx + s*lat)*sm(y/(.648*D)) - s*0.2*sm((y-1.019*D)/(.278*D))
        z = 1.1*fz*sm(y/(.74*D)) - 0.25*sm((y-1.019*D)/(.278*D))
        g = sm((y-.509*D)/(.602*D))
        tgt = np.array([hx, D, fz*sm(y/(.463*D))])*(1-g) + np.array([hx+s*0.25, 0.96*C["far_dist"], 0.15])*g
        roll = s*14.0*sm(t/0.7)
    elif C["move"] == "SWAY":  # "living photo": small closed loop around the photo position, framing pinned at the hero's depth
        # amplitude A (m) chosen so the far background moves sway_frac of the frame width over the loop, relative to the pinned plane
        fov = 2*math.atan(P["W"]/2/P["F"]); zb = C["far_dist"]
        A = C.get("sway_m") or C.get("sway_frac", 0.05)*fov/(2*(1/D - 1/zb))
        ph = 2*math.pi*(t + C.get("phase", 0.0))
        x = A*math.sin(ph); z = C.get("sway_z", 0.35)*A*math.sin(2*ph)        # figure-8: mostly sideways, a little up/down
        y = C.get("push", 0.0)*D*0.5*(1 - math.cos(ph))                        # optional breathing push-in (fraction of D)
        tgt = np.array([C.get("pin_x", 0.0), D, C.get("pin_z", 0.0)])
        roll = C.get("roll", 0.0)*math.sin(ph)
        return np.array([x, y, z]), tgt, math.radians(roll), 0.0
    elif C["move"] == "CHAIN":  # emerge from chest c1, then fly to c2 and either dive into it ("dive") or slow to a stop on a face ("face")
        c1 = np.array(C["c1_m"]); c2 = np.array(C["c2_m"]); mode = C.get("c2_mode", "dive")
        P0 = c1 - np.array([0, C.get("gap", 0.35), 0])
        P1 = c1 + np.array([s*C.get("lat", 0.9), 0.3, 0.25])
        E = c2 - np.array([0, C.get("c2_gap", 0.45 if mode == "dive" else 2.2), 0])
        L1 = np.linalg.norm(P1-P0); L2 = np.linalg.norm(E-P1); a1 = L1/(L1+L2)
        prof = [0,.25,.6,1] if mode == "dive" else [0,.38,.86,1]
        a = float(PchipInterpolator([0,.3,.7,1], prof)(t))
        pos = np.array([float(PchipInterpolator([0, a1, 1], [P0[k], P1[k], E[k]])(a)) for k in range(3)])
        x, y, z = pos
        g = 1.0 if C.get("drop_px") else sm(t/0.4)   # first hero removed (slide wipe): look ahead from frame 0
        look2 = c2 + np.array([0, 0, C.get("look_up", 0.35 if mode == "dive" else 0.0)])   # watch the face while approaching
        if mode == "dive": look2 = look2*(1-sm((t-0.78)/0.17)) + c2*sm((t-0.78)/0.17)       # drop to the chest for the dive
        tgt = c1*(1-g) + look2*g
        roll = s*6.0*(1-sm(t/0.5))
    elif C["move"] == "EMERGE":  # start 'gap' m in front of the hero's chest (frame filled by the jersey), slide past his side and fly on
        gap = C.get("gap", 0.4); ch = np.array([P["cxm"], D, P["czm"]])
        y = D - gap + (gap + C.get("run", 3.0))*float(PchipInterpolator([0,.15,.5,1],[0,.08,.45,1])(t))
        x = ch[0] + s*0.9*sm(t/0.45)
        z = ch[2] + 0.30*sm(t/0.5)
        g = sm(t/0.35)
        tgt = ch*(1-g) + np.array([hx+s*0.3, 0.96*C["far_dist"], 0.2])*g
        roll = s*8.0*(1-sm(t/0.6))
    else:  # PUSH: steady approach, last 40% decelerates to about half speed; stops at stop*D from the face
        td = C.get("dive_t", 1.0); tt = min(t, td)/td if td < 1 else t
        st = C.get("stop", 0.5)
        y = float(PchipInterpolator([0,.3,.6,.8,1],[0,.24,.47,.57,.62])(tt))*D*(1-st)/0.62
        k = y/D
        x = hx*k*0.9; z = fz*k*0.9
        tgt = np.array([hx*sm(tt/.5), D, fz*sm(tt/.5)])
        roll = s*10.0*sm(tt/0.8)
        if t > td:  # dive: accelerate into the chest so the jersey fills the frame (occlusion for the cut)
            u = (t-td)/(1-td); w = u*u
            ch = np.array([P['cxm'], D, P['czm']]); end = ch - np.array([0, C.get("dive_gap", 0.45), 0])
            p0 = np.array([x, y, z]); x, y, z = p0 + w*(end-p0)
            tgt = tgt*(1-sm(u)) + ch*sm(u)
    return np.array([x, y, z]), tgt, math.radians(roll), y
def view_angle(C, P, t):
    """angle (deg) between the photo's viewing ray to the face and the current camera->face ray (0 = original view)."""
    p, _, _, _ = path(C, P, t); face = np.array([P["hx"], P["D"], P["fz"]])
    a = face / np.linalg.norm(face); b = face - p
    if b[1] <= 0: return 90.0
    b /= np.linalg.norm(b); return math.degrees(math.acos(max(-1, min(1, float(a @ b)))))
