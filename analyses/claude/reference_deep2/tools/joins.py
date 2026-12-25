"""frame-pair discontinuity at native fps: DIS flow warp residual + histogram change. joins.py NAME path"""
import os; REF=os.environ.get("REFDIR","ref"); WK=os.environ.get("REFWORK","work")   # videos as REF/NAME.mp4, results in WK
import sys,subprocess,numpy as np,cv2
n,p=sys.argv[1:3]; W,H=(144,256) if len(sys.argv)<4 else tuple(int(v) for v in sys.argv[3].split("x"))
raw=subprocess.run(["ffmpeg","-v","error","-i",p,"-vf",f"scale={W}:{H}","-f","rawvideo","-pix_fmt","bgr24","-"],capture_output=True).stdout
F=np.frombuffer(raw,np.uint8).reshape(-1,H,W,3); G=[cv2.cvtColor(f,cv2.COLOR_BGR2GRAY) for f in F]
dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); yy,xx=np.mgrid[:H,:W].astype(np.float32); out=[]
for i in range(1,len(F)):
    fl=dis.calc(G[i],G[i-1],None); w=cv2.remap(F[i-1],xx+fl[...,0],yy+fl[...,1],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    r=np.abs(w.astype(np.float32)-F[i]).mean(); d=np.abs(F[i-1].astype(np.float32)-F[i]).mean()
    h0=cv2.calcHist([F[i-1]],[0,1,2],None,[8,8,8],[0,256]*3); h1=cv2.calcHist([F[i]],[0,1,2],None,[8,8,8],[0,256]*3)
    out.append((i/30,r,d,1-cv2.compareHist(h0,h1,cv2.HISTCMP_CORREL),np.median(np.hypot(fl[...,0],fl[...,1]))/np.hypot(W,H)*30))
a=np.array(out); np.save(f"{WK}/joins_{n}.npy",a)
med=np.array([np.median(a[max(0,i-15):i+16,1]) for i in range(len(a))]); s=a[:,1]/(med+1)
idx=[i for i in np.argsort(-s)[:22]]; print(n,len(F),"spikes:",sorted([(round(a[i,0],3),round(s[i],1),round(a[i,2],0),round(a[i,3],2)) for i in idx if s[i]>1.8]))
