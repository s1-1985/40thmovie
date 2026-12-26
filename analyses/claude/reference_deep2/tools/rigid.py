"""Is the world frozen?  For frame pairs dt apart inside one shot: SIFT matches -> one fundamental matrix (MAGSAC). Share of matches that obey a single rigid camera motion.
usage: rigid.py NAME WxH dt_frames step f0:f1 [f0:f1 ...]"""
import os; REF=os.environ.get("REFDIR","ref"); WK=os.environ.get("REFWORK","work")   # videos as REF/NAME.mp4, results in WK
import sys,subprocess,numpy as np,cv2
n=sys.argv[1]; W,H=[int(v) for v in sys.argv[2].split("x")]; dt,st=int(sys.argv[3]),int(sys.argv[4]); cv2.setNumThreads(1); cv2.setRNGSeed(1)
raw=subprocess.run(["ffmpeg","-v","error","-i",f"{REF}/{n}.mp4","-vf",f"scale={W}:{H},format=gray","-f","rawvideo","-"],capture_output=True).stdout
G=np.frombuffer(raw,np.uint8).reshape(-1,H,W); S=cv2.SIFT_create(2500,contrastThreshold=.02); M=np.full((H,W),255,np.uint8)
if W<H: M[int(.22*H):int(.34*H),int(.60*W):]=0; M[int(.64*H):int(.77*H),:int(.42*W)]=0          # watermark positions
C={}
def kp(f):
    if f not in C: C[f]=S.detectAndCompute(G[f],M)
    return C[f]
R=[]
for s in sys.argv[5:]:
    a,b=[int(v) for v in s.split(":")]
    for f in range(a,b-dt,st):
        k0,d0=kp(f); k1,d1=kp(f+dt)
        if d0 is None or d1 is None or len(k0)<60 or len(k1)<60: continue
        m=[p for p,q in cv2.BFMatcher().knnMatch(d0,d1,k=2) if p.distance<.75*q.distance]
        if len(m)<50: continue
        p0=np.float32([k0[x.queryIdx].pt for x in m]); p1=np.float32([k1[x.trainIdx].pt for x in m]); d=np.linalg.norm(p1-p0,axis=1)
        F,i=cv2.findFundamentalMat(p0,p1,cv2.USAC_MAGSAC,1.5,.999,5000); 
        if F is None: continue
        Hm,j=cv2.findHomography(p0,p1,cv2.USAC_MAGSAC,1.5); R.append((f/30,len(m),i.mean(),0 if j is None else j.mean(),np.median(d)))
        for q in [q for q in C if q<f-1]: C.pop(q)
R=np.array(R); np.save(f"{WK}/rigid_{n}.npy",R)
print(n,"pairs",len(R),"matches/pair",int(np.median(R[:,1])),"| one rigid motion: median %.2f p10 %.2f | plane only: median %.2f | median displacement %.0f px"%(np.median(R[:,2]),np.percentile(R[:,2],10),np.median(R[:,3]),np.median(R[:,4])))
