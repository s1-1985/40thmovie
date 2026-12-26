"""share of the picture taken by things closer than given distances, straight from the renderer.  cover.py WORK [render file]"""
import sys,numpy as np
W=sys.argv[1]; src=open(W+"/code/render.py").read(); sys.argv=["",W,"0:1:1","1","/tmp/none_cov","0.25"]
src=src.replace("o=k; }\"\"\"\nprog","o=vec4(k.a*step(z,T.x),k.a*step(z,T.y),k.a*step(z,T.z),k.a)*isitem; }\"\"\"\nprog").replace("uniform float coc,zf,rim,near0,gain;","uniform float coc,zf,rim,near0,gain,isitem; uniform vec3 T;",1)
exec(src.split('if __name__==')[0]); TH=[.15,.2,.3,.4,.5,.6,.8,1.0,1.5,2.0,2.5,3.5]
import types
_r=ctx
def shares(t):
    s=cur(t); TNOW[0]=t; P,R=state(t); out=[]
    p,Rl=sc.local(s,P,R)
    for k in range(0,12,3):
        q=SCN[s]; F_=FB[0]; F_.use(); ctx.clear(0,0,0,1); ctx.enable(moderngl.BLEND); ctx.disable(moderngl.DEPTH_TEST|moderngl.CULL_FACE); ctx.blend_func=(moderngl.ONE,moderngl.ONE_MINUS_SRC_ALPHA)
        U=dict(c=tuple(p),lens=(0,0),zf=2.,fx=2*FO/OW,fy=2*FO/OH)
        for a,b in U.items():
            if a in prog: prog[a].value=b
        prog["R"].value=tuple(Rl.T.flatten()); prog["T"].value=tuple(TH[k:k+3]); prog["isitem"].value=1.
        for a,b in dict(coc=0.,rim=0.,near0=1.,gain=1.,fog=(0,1),sun=(0,0,1),wb=(1,1,1),texel=(0,0)).items():
            if a in prog: prog[a].value=b
        for o in sorted(q.items,key=lambda o:-np.dot(Rl[:,2],o["c"]-p)):
            if np.dot(Rl[:,2],o["c"]-p)<-.4: continue
            o["t"].use(0); o["va"].render()
        im=np.frombuffer(F_.color_attachments[0].read(),"f2").reshape(OH,OW,4); b=int(OH*.068); out+=[float(np.clip(im[b:-b,:,j],0,1).mean()) for j in range(3)]
    return out
T_=np.arange(0,TE,1/12); S=np.array([shares(t) for t in T_]); np.save(W+"/cover.npy",np.c_[T_,S])
near=[np.interp(.02,s,TH) if s[-1]>.02 else 9 for s in S]; g=lambda th:S[:,TH.index(th)]
ev=lambda x,th:int(np.sum((x[1:]>=th)&(x[:-1]<th))+(x[0]>=th))
print(W,"nearest solid thing (2%% of picture): p25 %.2f p50 %.2f p75 %.2f m | time with something within 0.6 m covering >10%%: %.0f%% | times/min within 1.0 m covers >=40%%: %.1f, >=70%%: %.1f | within 0.6 m >=40%%: %.1f | empty (nothing within 2.5 m over 3%%) %.0f%% of time"%(*np.percentile(near,[25,50,75]),100*(g(.6)>.1).mean(),ev(g(1.),.4)/TE*60,ev(g(1.),.7)/TE*60,ev(g(.6),.4)/TE*60,100*(g(2.5)<.03).mean()))
print("  cover<1.0m each 0.5s:"," ".join("%d"%round(100*g(1.)[(T_>=a)&(T_<a+.5)].max()) for a in np.arange(0,TE,.5)))
