import sys,importlib.util,numpy as np
p=sys.argv[1]; sp=importlib.util.spec_from_file_location("scenes",p); sc=importlib.util.module_from_spec(sp); sp.loader.exec_module(sc)
CP,CR,TE=sc.campath(); fps=30; t=np.arange(0,TE,1/fps); P=CP(t); R=CR(t).as_matrix(); V=np.gradient(P,1/fps,axis=0); sp_=np.linalg.norm(V,axis=1); fwd=np.einsum("ij,ij->i",V,R[:,:,2]); W=np.array([np.degrees(np.linalg.norm(__import__("scipy.spatial.transform",fromlist=["Rotation"]).Rotation.from_matrix(R[i].T@R[i+1]).as_rotvec()))*fps for i in range(len(t)-1)]+[0])
print("speed m/s p10 %.2f p50 %.2f p90 %.2f max %.2f ratio p90/p10 %.1f"%(*np.percentile(sp_,[10,50,90]),sp_.max(),np.percentile(sp_,90)/np.percentile(sp_,10))); print("forward part of velocity: mean %.2f"%(np.mean(fwd/np.maximum(sp_,1e-6)))); print("turn rate deg/s p50 %.0f p90 %.0f"%(np.percentile(W,50),np.percentile(W,90)))
for a in np.arange(0,TE,.5): i=int(a*fps); print("%.1f:%.2f"%(a,sp_[i]),end=" ")
print()
