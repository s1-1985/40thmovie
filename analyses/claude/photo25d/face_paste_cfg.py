"""face_paste_cfg.py cfg.json W H fx.mp4 pxdir maskdir outdir [align 0/1] [trim px/deg] [full_deg 6] [zero_deg 13]
Paste original-photo face (parallax render) back onto AI-repaired video, with local ECC alignment."""
import cv2, numpy as np, subprocess, os, math, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import campath as CP
from scipy.interpolate import PchipInterpolator
C = json.load(open(sys.argv[1])); PW, PH = int(sys.argv[2]), int(sys.argv[3]); P = CP.setup(C, PW, PH)
fxv, pxd, mkd, od = sys.argv[4:8]; ALIGN = int(sys.argv[8]) if len(sys.argv) > 8 else 1
TRIM = float(sys.argv[9]) if len(sys.argv) > 9 else 3.0; A_FULL = float(sys.argv[10]) if len(sys.argv) > 10 else 6.0; A_ZERO = float(sys.argv[11]) if len(sys.argv) > 11 else 13.0; SIDE = P['s'] if C['move'] == 'PASS' else 0
fxd = od + "_fx"; os.makedirs(fxd, exist_ok=True); os.makedirs(od, exist_ok=True)
subprocess.run(["ffmpeg","-y","-loglevel","error","-i",fxv,"-vf","scale=960:640",f"{fxd}/f%03d.png"])
FR=P['FR']; ws=[]; shifts=[]
nfx=len(os.listdir(fxd))
for f in range(FR):
    t=f/(FR-1); ang=CP.view_angle(C, P, t)
    w=1.0 if ang<A_FULL else max(0.0,1-(ang-A_FULL)/(A_ZERO-A_FULL)); ws.append(w)
    fi=min(nfx, 1+round(f*(nfx-1)/(FR-1)))
    par=cv2.imread(f"{pxd}/f{f:03d}.png"); fx=cv2.imread(f"{fxd}/f{fi:03d}.png")
    m=cv2.erode(cv2.imread(f"{mkd}/f{f:03d}.png")[...,0],np.ones((3,13),np.uint8)).astype(np.float32)/255
    if TRIM and SIDE:
        k=int(round(4+TRIM*min(ang,20)))
        sh=np.zeros_like(m)
        if SIDE>0: sh[:,:-k]=m[:,k:]          # camera passes on the right: trim the right edge
        else: sh[:,k:]=m[:,:-k]               # camera passes on the left: trim the left edge
        m=np.minimum(m,sh)
    if w>0 and ALIGN and (m>0.5).sum()>400:
        ys,xs=np.where(m>0.5); x0,x1=max(0,xs.min()-40),min(959,xs.max()+40); y0,y1=max(0,ys.min()-40),min(639,ys.max()+40)
        A=cv2.cvtColor(fx[y0:y1,x0:x1],cv2.COLOR_BGR2GRAY).astype(np.float32)
        B=cv2.cvtColor(par[y0:y1,x0:x1],cv2.COLOR_BGR2GRAY).astype(np.float32)
        Wm=np.eye(2,3,dtype=np.float32)
        try:
            _,Wm=cv2.findTransformECC(A,B,Wm,cv2.MOTION_AFFINE,(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,100,1e-5),None,5)
            if np.abs(Wm[:,:2]-np.eye(2)).max()>0.08 or np.abs(Wm[:,2]).max()>15: raise ValueError
            T=np.array([[1,0,x0],[0,1,y0],[0,0,1]],np.float32); Wf=(T@np.vstack([Wm,[0,0,1]])@np.linalg.inv(T))[:2]
            par=cv2.warpAffine(par,Wf,(960,640),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE)
            m=cv2.warpAffine(m,Wf,(960,640),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP)
            shifts.append(float(np.hypot(*Wm[:,2])))
        except Exception: shifts.append(-1)
    a=cv2.GaussianBlur(m,(0,0),5)*w
    sel=m>0.5
    if sel.sum()>400 and w>0:
        g=np.clip((fx[sel].mean(0)+1)/(par[sel].mean(0)+1),0.85,1.15)
        par=np.clip(par.astype(np.float32)*(0.5+0.5*g),0,255)
    out=fx.astype(np.float32)*(1-a[...,None])+par.astype(np.float32)*a[...,None]
    cv2.imwrite(f"{od}/f{f:03d}.png",out.astype(np.uint8))
print("fx frames",nfx,"weights>0:",sum(w>0 for w in ws),"full:",sum(w>=1 for w in ws),
      "ecc ok:",sum(s>=0 for s in shifts),"fail:",sum(s<0 for s in shifts),"shift med px:",round(float(np.median([s for s in shifts if s>=0] or [0])),2))
