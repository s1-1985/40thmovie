import cv2, numpy as np, subprocess, os, math
from scipy.interpolate import PchipInterpolator
os.makedirs("out/fxf",exist_ok=True); os.makedirs("out/fpb",exist_ok=True)
subprocess.run(["ffmpeg","-y","-loglevel","error","-i","out/fx_pass.mp4","out/fxf/f%03d.png"])
def sm(x): x=min(max(x,0),1); return x*x*(3-2*x)
yk=PchipInterpolator([0,0.30,0.55,0.75,1.0],[0,5.5,9.3,11.6,13.4])
FR=144; ws=[]
for f in range(FR):
    t=f/(FR-1); y=float(yk(t)); x=0.85*sm(y/7.0)-0.2*sm((y-11.0)/3.0)
    ang=math.degrees(math.atan2(abs(x-0.05),10.8-y)) if y<10.8 else 90+ (y-10.8)*10
    w=1.0 if ang<6 else max(0.0,1-(ang-6)/7)
    ws.append(w)
    par=cv2.imread(f"out/px_pass/f{f:03d}.png"); fx=cv2.imread(f"out/fxf/f{f+1:03d}.png")
    m=cv2.erode(cv2.imread(f"out/px_mask/f{f:03d}.png")[...,0],np.ones((3,13),np.uint8)).astype(np.float32)/255
    a=cv2.GaussianBlur(m,(0,0),5)*w
    # match local colour: scale parallax face towards fx mean inside mask
    sel=m>0.5
    if sel.sum()>400 and w>0:
        g=(fx[sel].mean(0)+1)/(par[sel].mean(0)+1); g=np.clip(g,0.85,1.15)
        par=np.clip(par.astype(np.float32)*(0.5+0.5*g),0,255)
    out=fx.astype(np.float32)*(1-a[...,None])+par.astype(np.float32)*a[...,None]
    cv2.imwrite(f"out/fpb/f{f:03d}.png",out.astype(np.uint8))
print("weights>0 frames:",sum(1 for w in ws if w>0), "full:",sum(1 for w in ws if w>=1))
