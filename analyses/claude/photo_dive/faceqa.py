"""Face check against the source photo: usage faceqa.py WORK PNGDIR OUT.jpg [FPS_SCALE]. For each scene, takes the sharpest large frame of the main face and prints
magnification, shape error after the best similarity fit (percent of face height) and brightness; writes photo | frame pairs."""
import sys,glob,os,cv2,numpy as np
W,D,O=sys.argv[1:4]; sys.path.insert(0,W+"/code"); import scenes as sc
ONLY=sys.argv[4] if len(sys.argv)>4 else sc.ORDER
from insightface.app import FaceAnalysis
app=FaceAnalysis("buffalo_l",root=os.environ.get("MODELS",W+"/../models"),providers=["CPUExecutionProvider"],allowed_modules=["detection","landmark_2d_106","recognition"]); app.prepare(ctx_id=-1,det_size=(640,640))
def crop(im,f,H=420):
    x0,y0,x1,y1=f.bbox; cx,cy=(x0+x1)/2,(y0+y1)/2-(y1-y0)*.12; s=(y1-y0)*.95; k=H/(2*s); return cv2.warpAffine(im,np.array([[k,0,H/2-cx*k],[0,k,H/2-cy*k]]),(H,H),flags=cv2.INTER_CUBIC)
def lum(im,f):
    x0,y0,x1,y1=[max(0,int(v)) for v in f.bbox]; w,h=x1-x0,y1-y0; p=im[y0+h//4:y1-h//5,x0+w//4:x1-w//4]; 
    if p.size==0: return 0.,0.
    p=cv2.cvtColor(p,cv2.COLOR_BGR2GRAY); return p.mean(),(p>235).mean()*100
ts={}
for k in sc.KEYS: ts.setdefault(k[1],[]).append(k[0])
o=list(sc.ORDER); rows=[]
for i,s in enumerate(o):
    if s not in ONLY: continue
    src=cv2.imread(f"{W}/src/{s}.jpg"); F=app.get(src); a=ts[s][0]; b=ts[o[i+1]][0] if i+1<len(o) else ts[s][-1]+.05; best=[]
    for f in range(int(a*24)+6,int(b*24)-6,3):
        p=f"{D}/{f:04d}.png"
        if not os.path.exists(p): continue
        im=cv2.imread(p); r=im.shape[0]/720.
        for x in app.get(im):
            h=(x.bbox[3]-x.bbox[1])/r
            if h<110: continue
            m=max(F,key=lambda y:float(y.normed_embedding@x.normed_embedding)); c=float(m.normed_embedding@x.normed_embedding)
            if c<.5: continue
            A,_=cv2.estimateAffinePartial2D(m.landmark_2d_106.astype(np.float32),x.landmark_2d_106.astype(np.float32),method=cv2.LMEDS); q=m.landmark_2d_106@A[:,:2].T+A[:,2]; e=np.linalg.norm(q-x.landmark_2d_106,axis=1)/(h*r)*100
            best.append((h,f,c,np.hypot(A[0,0],A[1,0])/r,e.mean(),e.max(),*lum(im,x),p,x,m))
    if not best: print(s,"no face"); continue
    b0=max(best,key=lambda t:t[0]*(t[2]>.7)); print(f"{s} t={b0[1]/24:.2f} face {b0[0]:.0f}px id {b0[2]:.2f} mag {b0[3]:.2f} shape mean {b0[4]:.1f}% max {b0[5]:.1f}% | brightness {b0[6]:.0f} (photo {lum(src,b0[10])[0]:.0f}) clipped {b0[7]:.0f}% | worst shape over scene {max(t[4] for t in best):.1f}%",flush=True)
    rows.append(np.hstack([crop(src,b0[10]),crop(cv2.imread(b0[8]),b0[9])]))
if rows: cv2.imwrite(O,np.vstack(rows),[1,92])
