import sys,importlib.util,numpy as np
HEAD={"A":("hero",790,235),"D":("mid",885,185),"E":("hero",1250,190),"B":("hero",775,265),"C":("hero",700,205),"F":("hero",1158,140)}
for w in sys.argv[1:]:
    sp=importlib.util.spec_from_file_location("s",w+"/code/scenes.py"); sc=importlib.util.module_from_spec(sp); sp.loader.exec_module(sc); CP,CR,TE=sc.campath(); K=sc.KEYS; print(w)
    for s,(k,x,y) in HEAD.items():
        ts=[q[0] for q in K if q[1]==s]; i=[n for n,q in enumerate(K) if q[1]==s][-1]; t1=K[i+1][0] if i+1<len(K) else TE; W,H=sc.SIZE[s]; z=sc.SC[s]["z"][k]; h=sc.ray(x,y,W,H)*z; best=(0,)
        for t in np.arange(ts[0],t1,1/24):
            p,R=sc.local(s,CP(t),CR(t).as_matrix()); q=R.T@(h-p)
            if q[2]>.12 and abs(q[0]/q[2])<.5543 and abs(q[1]/q[2])<.312*.864:
                v=(h-p)/np.linalg.norm(h-p); off=np.degrees(np.arccos(np.clip(v@(h/np.linalg.norm(h)),-1,1))); m=(z/q[2])*(1280/1568)*(1568/W)
                if m>best[0]: best=(m,t,q[2],off)
        hold=0
        print("   %s closest with the face in frame: x%.2f of the photo's pixels at %.2fs, distance %.2f m, %.0f deg off the photo's own view"%(s,*best))
