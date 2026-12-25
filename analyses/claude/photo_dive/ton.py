"""Find, per scene, the frame at which the next photo is fully hidden behind the player; it is switched on there."""
import sys,json; ONLY=sys.argv[2] if len(sys.argv)>2 else "ADEBCF"; W=sys.argv[1]; sys.argv=["",W,"0:1:1","1","/tmp/none_ton","0.5"]; exec(open(W+"/code/render.py").read().split('if __name__==')[0])
K=[k for k in sc.KEYS]; out={}
for s in ONLY:
    ts=[k[0] for k in K if k[1]==s]; te=[k[0] for k in K if k[1]==s and isinstance(k[3],str)][0]; best=None; L=[]
    for f in range(int((ts[0]+.4*(te-ts[0]))*FPS)+1,int(te*FPS)+1,2):
        t=f/FPS; P,R=state(t); im=[]
        for h in(True,False): HIDE[0]=h; F_=draw(s,P,R,(0,0),2.,0.,0); im.append(np.frombuffer(F_.color_attachments[0].read(),"f2").reshape(OH,OW,4)[...,:3].astype(np.float32))
        L.append((float((np.abs(im[0]-im[1]).sum(2)>.03).mean()*100),t))
    m=min(L)[0]; c=[t for v,t in L if v<=m+.02]; out[s]=c[len(c)//2]; print(s,"min visible %.2f%%"%m,"at",round(out[s],2),"hidden frames",len(c))
json.dump(out,open(W+"/ton_%s.json"%ONLY,"w"))
