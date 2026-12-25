"""brightness, colour and sharpness against real depth in shot set A (depth from SfM, metres)"""
import os; REF=os.environ.get("REFDIR","ref"); WK=os.environ.get("REFWORK","work")   # videos as REF/NAME.mp4, results in WK
import json,numpy as np,cv2,pycolmap,glob,os
T=json.load(open(WK+"/traj.json")); B=WK+"/sfm/"; bins=[.2,.35,.5,.7,1,1.4,2,2.8,4,6]; allr=[]
lin=lambda a:np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
for tag in T:
    q=max([pycolmap.Reconstruction(d) for d in glob.glob(B+tag+"/sp/*") if os.path.exists(d+"/images.bin")],key=lambda q:q.num_reg_images()); ims=sorted(q.images.values(),key=lambda i:i.name); P=np.array(T[tag]["P"]); C=np.array([i.projection_center() for i in ims]); s=np.median(np.linalg.norm(np.diff(P,axis=0),axis=1)/np.maximum(np.linalg.norm(np.diff(C,axis=0),axis=1),1e-9)); R=[]
    for im in ims[::2]:
        x=cv2.imread(B+tag+"/im/"+im.name).astype(np.float32)/255; L=cv2.GaussianBlur((lin(x)*np.array([.0722,.7152,.2126])).sum(2),(0,0),6); hs=cv2.cvtColor(x,cv2.COLOR_BGR2HSV); g=cv2.cvtColor(x,cv2.COLOR_BGR2GRAY); lap=np.sqrt(cv2.GaussianBlur((g-cv2.GaussianBlur(g,(0,0),2))**2,(0,0),8))/(np.sqrt(cv2.GaussianBlur((g-cv2.GaussianBlur(g,(0,0),8))**2,(0,0),8))+.01)
        for p in im.points2D:
            if p.has_point3D():
                z=(im.cam_from_world()*q.points3D[p.point3D_id].xyz)[2]*s; u,v=int(min(p.xy[0],719)),int(min(p.xy[1],1279)); R.append((z,L[v,u],hs[v,u,1],lap[v,u]))
    R=np.array(R); allr.append(R); print(tag," ".join("%.2f-%.2fm L=%.3f n=%d"%(a,b,np.median(R[(R[:,0]>=a)&(R[:,0]<b),1]),((R[:,0]>=a)&(R[:,0]<b)).sum()) for a,b in zip(bins[:-1],bins[1:]) if ((R[:,0]>=a)&(R[:,0]<b)).sum()>150))
R=np.vstack(allr); print("ALL"); 
for a,b in zip(bins[:-1],bins[1:]):
    m=(R[:,0]>=a)&(R[:,0]<b); print("  %.2f-%.2f m: median luminance %.3f, p90 %.3f, saturation %.2f, fine-detail %.2f n=%d"%(a,b,np.median(R[m,1]),np.percentile(R[m,1],90),np.median(R[m,2]),np.median(R[m,3]),m.sum()))
m=(R[:,0]>.3)&(R[:,0]<5); print("log-log slope brightness vs distance %.2f (flash would be about -2)"%np.polyfit(np.log(R[m,0]),np.log(R[m,1]+1e-4),1)[0])
