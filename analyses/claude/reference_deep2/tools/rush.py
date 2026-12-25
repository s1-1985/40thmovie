"""Per frame at 30fps: global similarity motion + share of the picture taken by things rushing past the lens (bright or dark).
near.py NAME npyname W H  -> work/near_NAME.csv ; t, ego, zoom %/s, rot deg/s, trans diag/s, med flow, near share, bright share of near, sharpness"""
import os; REF=os.environ.get("REFDIR","ref"); WK=os.environ.get("REFWORK","work")   # videos as REF/NAME.mp4, results in WK
import sys,numpy as np,cv2
o,n=sys.argv[1:3]; W,H=int(sys.argv[3]),int(sys.argv[4]); a=np.load(f"{WK}/{n}.npy",mmap_mode="r"); cv2.setNumThreads(1); D=np.hypot(W,H); st=int(sys.argv[5]) if len(sys.argv)>5 else 1; fps=30/st
G=[cv2.cvtColor(cv2.resize(a[i],(W,H),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY) for i in range(0,len(a),st)]
dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); yy,xx=np.mgrid[:H,:W].astype(np.float32); X,Y=xx-W/2,yy-H/2; out=[]
s=(slice(None,None,3),slice(None,None,3)); x,y=X[s].ravel(),Y[s].ravel(); A=np.zeros((2*len(x),4),np.float32); A[0::2,0]=1; A[0::2,2]=x; A[0::2,3]=-y; A[1::2,1]=1; A[1::2,2]=y; A[1::2,3]=x
for i in range(1,len(G)):
    f=dis.calc(G[i-1],G[i],None); g=cv2.GaussianBlur(G[i],(0,0),1); tx=np.clip(np.hypot(cv2.Sobel(g,cv2.CV_32F,1,0),cv2.Sobel(g,cv2.CV_32F,0,1))/60,0.02,1)[s].ravel(); b=np.stack([f[...,0][s].ravel(),f[...,1][s].ravel()],1).ravel(); w=np.repeat(tx,2)
    for _ in range(6):
        sw=np.sqrt(w); p=np.linalg.solve((A*w[:,None]).T@A+1e-6*np.eye(4),(A*w[:,None]).T@b); r=(A@p-b).reshape(-1,2); rm=np.hypot(r[:,0],r[:,1]); k=1.5*(np.median(rm)+.03); w=np.repeat(tx*np.where(rm<=k,1,k/np.maximum(rm,1e-6)),2)
    sp=np.hypot(f[...,0],f[...,1])*fps/D; tr=np.hypot(p[0],p[1])*fps/D; ro=np.degrees(p[3])*fps; z=p[2]*fps*100; nr=sp>.45; med=np.median(sp)
    out.append((i/fps,np.sqrt(tr**2+(np.radians(ro)*.5)**2+(z/200)**2),z,ro,tr,med,nr.mean(),(G[i][nr]>110).mean() if nr.any() else 0,cv2.Laplacian(G[i],cv2.CV_32F).std()))
np.savetxt(f"{WK}/near_{o}.csv",np.array(out),delimiter=",",header="t,ego,zoom,rot,trans,medflow,near,nearbright,sharp",comments="",fmt="%.4f"); print(o,len(out))
