"""metric camera path from the SfM models. scale: head (chin to crown) = 0.23 m"""
import os; REF=os.environ.get("REFDIR","ref"); WK=os.environ.get("REFWORK","work")   # videos as REF/NAME.mp4, results in WK
import pycolmap,numpy as np,glob,os,json
from scipy.spatial.transform import Rotation as Ro
B=WK+"/sfm/"
HEAD={"A1":[(12,(70,320,380,650),665),(204,(95,265,260,415),250)],"A2":[(422,(227,450,677,900),617)],"A3":[(620,(107,565,357,815),472)],"A4":[(1200,(497,683,613,850),240),(1020,(50,333,417,1160),1075)],"A5":[(1404,(243,267,443,483),283)],"A6":[(1980,(440,640,590,835),217)]}
def best(tag):
    r=[pycolmap.Reconstruction(d) for d in glob.glob(B+tag+"/sp/*") if os.path.exists(d+"/images.bin")]; return max(r,key=lambda q:q.num_reg_images()) if r else None
out={}
for tag in ["A1","A2","A3","A4","A5","A6"]:
    q=best(tag); cam=list(q.cameras.values())[0]; f=cam.params[0]; im=sorted(q.images.values(),key=lambda i:i.name); fr=np.array([int(i.name[:5]) for i in im]); t=fr/30
    C=np.array([i.projection_center() for i in im]); R=np.array([i.cam_from_world().rotation.matrix().T for i in im]) # columns = right, down, forward in world
    X=np.array([p.xyz for p in q.points3D.values()]); er=np.array([p.error for p in q.points3D.values()]); tl=np.array([p.track.length() for p in q.points3D.values()]); X=X[(er<2)&(tl>=3)]
    sc=[]
    for hf,(x0,y0,x1,y1),h in HEAD[tag]:
        k=np.argmin(abs(fr-hf)); T=im[k]; pts=[(p.xy,q.points3D[p.point3D_id].xyz) for p in T.points2D if p.has_point3D()]; z=[(T.cam_from_world()*x)[2] for u,x in pts if x0<=u[0]<=x1 and y0<=u[1]<=y1]
        if len(z)>=4: zs=np.median(z); sc.append(.23*f/h/zs); print(tag,"frame",fr[k],"face pts",len(z),"m per unit %.3f  face distance %.2f m"%(sc[-1],.23*f/h))
    s=np.median(sc); P=C*s; X=X*s
    dt=np.gradient(t); V=np.gradient(P,axis=0)/dt[:,None]; sp=np.linalg.norm(V,axis=1); fw=np.einsum("ij,ij->i",V,R[:,:,2]); lat=np.einsum("ij,ij->i",V,R[:,:,0]); ver=-np.einsum("ij,ij->i",V,R[:,:,1])
    w=np.array([np.degrees(np.linalg.norm(Ro.from_matrix(R[max(0,i-1)].T@R[min(len(R)-1,i+1)]).as_rotvec()))/(t[min(len(R)-1,i+1)]-t[max(0,i-1)]) for i in range(len(R))])
    rv=[Ro.from_matrix(R[i].T@R[min(i+1,len(R)-1)]).as_rotvec() for i in range(len(R))]; pit,yaw,rol=np.degrees(np.sum(rv,0)); 
    near=[]                                                            # nearest solid thing in view: 2nd percentile of depth of visible points
    for i in range(len(im)):
        Y=(X-P[i])@R[i]; v=(Y[:,2]>.02)&(abs(Y[:,0]/Y[:,2])<360/f)&(abs(Y[:,1]/Y[:,2])<640/f); z=Y[v,2]; near.append(np.percentile(z,[2,50,95]) if v.sum()>20 else [np.nan]*3)
    near=np.array(near); L=np.sum(np.linalg.norm(np.diff(P,axis=0),axis=1))
    out[tag]=dict(t=t.tolist(),P=P.tolist(),R=R.tolist(),speed=sp.tolist(),fwd=fw.tolist(),near=near.tolist(),turn=w.tolist(),f=f)
    print("  %s %.1f-%.1fs vfov %.0f path %.1f m, end-to-end %.1f m | speed p10 %.2f p50 %.2f p90 %.2f m/s ratio %.1f | forward share %.2f, sideways %.2f, up/down %.2f | turn p50 %.0f p90 %.0f deg/s net pitch %.0f yaw %.0f roll %.0f | depth in view near %.2f median %.1f far %.1f m"%(tag,t[0],t[-1],2*np.degrees(np.arctan(640/f)),L,np.linalg.norm(P[-1]-P[0]),*np.percentile(sp,[10,50,90]),np.percentile(sp,90)/np.percentile(sp,10),np.sum(np.maximum(fw,0))/np.sum(sp),np.sum(abs(lat))/np.sum(sp),np.sum(abs(ver))/np.sum(sp),np.median(w),np.percentile(w,90),pit,yaw,rol,*np.nanmedian(near,0)))
    k=max(1,int(round(1/np.median(np.diff(t))))); print("   speed each s:",[round(float(np.mean(sp[i:i+k])),2) for i in range(0,len(sp),k)]); print("   nearest each s:",[round(float(np.nanmin(near[i:i+k,0])),2) for i in range(0,len(sp),k)])
json.dump(out,open(WK+"/traj.json","w"))
