"""Render frames of the photo dive (linear-light .npy).  usage: render.py WORK f0:f1:step SAMPLES OUTDIR [SCALE]   SAMPLES must be 16, 8 or another value for the lens/shutter accumulation"""
import sys,os,time,numpy as np,cv2
W0=sys.argv[1]; sys.path.insert(0,W0+"/code"); import scenes as sc; from objs import OBJ; import moderngl
from scipy import ndimage as ndi
f0,f1,step=[int(v) for v in sys.argv[2].split(":")]; N=int(sys.argv[3]); out=sys.argv[4]; scale=float(sys.argv[5]) if len(sys.argv)>5 else 1.0
FPS=24; OW,OH=int(1280*scale)//2*2,int(720*scale)//2*2; FO=sc.F*OW/sc.PW; os.makedirs(out,exist_ok=True)
ctx=moderngl.create_standalone_context(backend="egl")
VS="""#version 330
in vec3 p; in vec2 uv; uniform mat3 R; uniform vec3 c; uniform vec2 lens; uniform float zf,fx,fy; out vec2 t; out float z; out vec3 wp;
void main(){ vec3 q=transpose(R)*(p-c); z=q.z; t=uv; wp=p; vec2 s=q.xy-lens; s+=lens*q.z/zf; gl_Position=vec4(s.x*fx,-s.y*fy,(q.z*1.0002-0.04),q.z); }"""
FS="""#version 330
in vec2 t; in float z; in vec3 wp; out vec4 o; uniform sampler2D tx; uniform float coc,zf,rim,near0,gain; uniform vec2 fog,texel; uniform vec3 c,sun,wb;
void main(){ float b=log2(1.0+coc*abs(1.0/max(z,.05)-1.0/zf)); vec4 k=texture(tx,t,b);
 if(rim>0.0){ float a2=texture(tx,t+vec2(5.,-5.)*texel,1.0).a; float e=clamp(k.a-a2,0.,1.); k.rgb+=e*rim*vec3(1.5,.95,.5)*(0.25+k.rgb*2.2); }
 k.rgb*=gain*wb; vec3 d=normalize(wp-c); float s=pow(max(dot(d,normalize(sun)),0.),5.); vec3 fc=mix(vec3(.42,.36,.33),vec3(1.7,1.02,.52),s); float g=fog.x*(1.-exp(-max(z-1.5,0.)*3./fog.y))*(.55+1.1*s);
 k.rgb=mix(k.rgb,fc*k.a,clamp(g,0.,.8)); float n=near0>0.?smoothstep(.05,.14,z):1.; k*=n; if(k.a<.004) discard; o=k; }"""
prog=ctx.program(VS,FS)
PV="""#version 330
in vec3 p; in vec3 ofs; in vec4 col; uniform mat3 R; uniform vec3 c; uniform vec2 lens; uniform float zf,fx,fy,coc; out vec4 k; out vec2 u;
void main(){ vec3 q=transpose(R)*(p-c); float cr=0.55*coc*abs(1.0-q.z/zf)/1.0; float l0=max(length(ofs.xy),1e-5); float k0=ofs.z>0.?1.+cr/l0*.7:sqrt(1.+cr*cr*2./(l0*l0)); q.xy+=ofs.xy*k0; vec2 s=q.xy-lens+lens*q.z/zf; u=vec2(gl_VertexID%4==0||gl_VertexID%4==3?-1:1,gl_VertexID%4<2?-1:1); k=col; k*=smoothstep(.06,.25,q.z)/(k0*k0); if(ofs.z>0.) u=vec2(0); gl_Position=vec4(s.x*fx,-s.y*fy,(q.z*1.0002-0.04),q.z);} """
PF="""#version 330
in vec4 k; in vec2 u; out vec4 o; void main(){ float a=exp(-dot(u,u)*2.5); o=k*a; }"""
pp=ctx.program(PV,PF)
SV="#version 330\nin vec2 v; out vec2 u; void main(){u=v*.5+.5; gl_Position=vec4(v,0,1);}"
add=ctx.program(SV,"#version 330\nin vec2 u; out vec4 o; uniform sampler2D tx; uniform float w; void main(){o=vec4(texture(tx,u).rgb*w,1.);}")
WF="""#version 330
in vec2 t; out vec4 o; uniform sampler2D win; uniform vec2 res; uniform vec4 b; uniform vec3 paper;
void main(){ vec2 e=abs(t-.5); if(e.x<b.x&&e.y<b.y) o=vec4(texture(win,gl_FragCoord.xy/res).rgb,1.); else o=vec4(paper,1.); }"""
wp_=ctx.program(VS,WF)
quad=ctx.buffer(np.array([-1,-1,1,-1,-1,1,1,1],"f4").tobytes()); va=ctx.vertex_array(add,[(quad,"2f","v")])
def lin(a): return np.where(a<=.04045,a/12.92,((a+.055)/1.055)**2.4)
def tex(rgb,a=None):
    h,w=rgb.shape[:2]; a=np.ones((h,w)) if a is None else a; q=np.dstack([lin(rgb.astype(np.float32)/255)*a[...,None],a]).astype(np.float16); t=ctx.texture((w,h),4,q.tobytes(),dtype="f2"); t.build_mipmaps(); t.filter=(moderngl.LINEAR_MIPMAP_LINEAR,moderngl.LINEAR); t.anisotropy=8.; t.repeat_x=t.repeat_y=False; return t
def mesh(X,U,ok=None):
    h,w=X.shape[:2]; i=np.arange(h*w).reshape(h,w); q=np.stack([i[:-1,:-1],i[:-1,1:],i[1:,:-1],i[1:,:-1],i[:-1,1:],i[1:,1:]],-1).reshape(-1,6)
    if ok is not None: k=(ok[:-1,:-1]|ok[:-1,1:]|ok[1:,:-1]|ok[1:,1:]).reshape(-1); q=q[k]
    vb=ctx.buffer(np.dstack([X,U]).astype("f4").tobytes()); ib=ctx.buffer(q.astype("i4").tobytes()); return ctx.vertex_array(prog,[(vb,"3f 2f","p","uv")],ib)
LOOK={"A":dict(bg=.74,fg=1.02,wb=(1.12,.97,.78)),"D":dict(bg=.52,fg=.47,wb=(1.08,.97,.83)),"E":dict(bg=.70,fg=.82,wb=(1.04,.97,.88)),"B":dict(bg=.42,fg=.66,wb=(1.15,.98,.76)),"C":dict(bg=.76,fg=1.18,wb=(1.14,.97,.78)),"F":dict(bg=.46,fg=.41,wb=(1.12,.97,.80)),"G":dict(bg=.44,fg=1.16,wb=(1.08,.97,.86))}
class Scene: pass
def fine(rgb,a,u):                                             # finer texture for the small sources: Lanczos + light sharpening, no invented detail
    if u==1: return rgb,a
    h,w=a.shape; r=cv2.resize(rgb,(w*u,h*u),interpolation=cv2.INTER_LANCZOS4).astype(np.float32); r=np.clip(r+.45*(r-cv2.GaussianBlur(r,(0,0),1.6)),0,255).astype(np.uint8); return r,np.clip(cv2.resize(a,(w*u,h*u),interpolation=cv2.INTER_CUBIC),0,1)
def softpad(big,px,py,W,H):                                     # outside the photo: melt the mirrored border into soft blur so no mirrored object is readable
    h,w=big.shape[:2]; yy,xx=np.mgrid[:h,:w].astype(np.float32); d=np.maximum.reduce([px-xx,xx-(px+W),py-yy]); a=np.clip(d/60,0,1)[...,None]; q=cv2.resize(big,(w//8,h//8),interpolation=cv2.INTER_AREA); b=cv2.resize(cv2.GaussianBlur(q,(0,0),7),(w,h)); g=cv2.resize(cv2.GaussianBlur(q,(0,0),22),(w,h)); c=np.clip((d-60)/260,0,1)[...,None]; return (big*(1-a)+(b*(1-c)+g*c)*a).astype(np.uint8)
def ground_shadow(s,pl,W,H):
    sh=np.zeros((H,W),np.float32)
    for k in OBJ[s]:
        d=np.load(f"{W0}/prep/{s}_{k}.npz"); m=d["m"]; x0,y0,x1,y1=d["box"]; ys=np.nonzero(m.any(1))[0]; yb=ys.max(); hh=ys.max()-ys.min()
        if y0+yb>=H-3: continue
        e=np.zeros_like(sh); top=int(max(0,yb-(.09*hh if k!="ball" else .35*hh))); seg=m.copy(); seg[:top]=0; e[y0:y1,x0:x1]=seg; sw=hh*(.035 if k!="ball" else .12); e=cv2.GaussianBlur(np.roll(e,int(sw*.7),0),(0,0),sigmaX=sw*1.8,sigmaY=sw*.55); sh=np.maximum(sh,np.clip(e*1.5,0,1))
    yb=sc.SC[s]["yb"] or 0; sh[:yb]=0
    return np.clip(pl*(1-.55*sh[...,None]),0,255).astype(np.uint8)
def load(s):
    q=Scene(); q.s=s; c=sc.SC[s]; pl=cv2.imread(f"{W0}/prep/{s}_plate.png")[:,:,::-1]; H,W=pl.shape[:2]; px,py=int(W*.45),int(H*.45); pl=ground_shadow(s,pl,W,H)
    if s=="B": x=pl.astype(np.float32); x=np.clip((x-46)*1.16,0,255); pl=x.astype(np.uint8)
    big=cv2.copyMakeBorder(pl,py,py,px,px,cv2.BORDER_REFLECT_101); big=softpad(big,px,py,W,H); q.items=[]; BH,BW=big.shape[:2]; tp=tex(big)
    def grid(y0,y1,n,zfun):
        ys=np.linspace(y0,y1,n); xs=np.linspace(-px,W+px,90); X,Y=np.meshgrid(xs,ys); Z=zfun(X,Y); k=sc.PW/W/sc.F; return np.dstack([(X-W/2)*k*Z,(Y-H/2)*k*Z,Z]),np.dstack([(X+px)/BW,(Y+py)/BH])
    yb=c["yb"] if c["yb"] else -py+2 if c["yh"]<-py else c["yh"]+18
    q.bg=[]
    if c["yb"]:
        zb=float(sc.zg(s,yb)); X,U=grid(-py,yb,8,lambda X,Y:np.full(X.shape,zb)); q.bg.append(mesh(X,U))
    X,U=grid(yb,H+py,220,lambda X,Y:sc.zg(s,Y)); q.bg.append(mesh(X,U))
    if not c["yb"]:
        zt=float(sc.zg(s,yb)); X,U=grid(-py,yb,4,lambda X,Y:np.full(X.shape,zt)); q.bg.append(mesh(X,U))
    q.tp=tp
    for k in OBJ[s]:
        d=np.load(f"{W0}/prep/{s}_{k}.npz"); x0,y0,x1,y1=d["box"]; a=d["a"].astype(np.float32)/255; h,w=a.shape; m=d["m"].astype(np.float32); n_,lab,st_,_=cv2.connectedComponentsWithStats((a>.02).astype(np.uint8)); a=a*(np.isin(lab,[i for i in range(1,n_) if st_[i,4]>.06*st_[1:,4].max()])); z=c["z"][k]; rgb=d["rgb"]
        if s=="B": rgb=np.clip((rgb.astype(np.float32)-46)*1.16,0,255).astype(np.uint8)
        bw=np.sqrt(m.sum()/max(h,w)*min(h,w)); T=(.20 if s in "BC" and k=="hero" else .34)*min(w,h*.42)*z/sc.F
        dt=cv2.distanceTransform((np.pad(m,1)>.5).astype(np.uint8),cv2.DIST_L2,5)[1:-1,1:-1]
        if k=="ball":
            r=min(w,(m.sum()/np.pi)**.5*1.0); yy,xx=np.mgrid[:h,:w]; ys,xs=np.nonzero(m); cx,cy=(xs.min()+xs.max())/2,ys.min()+(xs.max()-xs.min())/2; r=(xs.max()-xs.min())/2; dl=-np.sqrt(np.clip(r*r-(xx-cx)**2-(yy-cy)**2,0,None))*z/sc.F
        else:
            dd=d["disp"]; v=dd[m>.5]; lo,md,hi=np.percentile(v,[4,50,96]); n=np.clip((dd-md)/max(hi-lo,1e-3),-.6,.6); er=cv2.erode(m,np.ones((5,5)),borderType=cv2.BORDER_REPLICATE); g=lambda i:cv2.GaussianBlur(i.astype(np.float32),(0,0),6); n=g(n*er)/np.maximum(g(er),1e-3); R=max(8,.07*min(w,h)); e=np.clip(dt/R,0,1); dl=-n*T-(np.sqrt(1-(1-e)**2)-1)*T*.18; dl=cv2.GaussianBlur(dl.astype(np.float32),(0,0),3); ins=cv2.erode(m,np.ones((9,9)),borderType=cv2.BORDER_REPLICATE)>.5; iy,ix=ndi.distance_transform_edt(~ins,return_distances=False,return_indices=True); dl=cv2.GaussianBlur(dl[iy,ix],(0,0),2); fx0,fy0,fx1,fy1=d["face"]
            if fy1>fy0:                                                # keep the face (and hair) close to a plane: no stretching of features off axis
                fh=fy1-fy0; yy,xx=np.mgrid[:h,:w].astype(np.float32); rr=np.hypot((xx+x0-(fx0+fx1)/2)/(.95*fh),(yy+y0-(fy0+fy1)/2+.12*fh)/(1.05*fh)); fwt=np.clip((1.35-rr)/.6,0,1); fwt=fwt*fwt*(3-2*fwt); ins_=(rr<.6)&(m>.5); mu=dl[ins_].mean(); dl=dl*(1-fwt)+(mu+.30*(dl-mu))*fwt
        st=5; ys=np.unique(np.r_[np.arange(0,h-1,st),h-1]); xs=np.unique(np.r_[np.arange(0,w-1,st),w-1]); X,Y=np.meshgrid(xs,ys); Z=z+dl[Y,X]; kk=sc.PW/W/sc.F; P=np.dstack([(X+x0-W/2)*kk*Z,(Y+y0-H/2)*kk*Z,Z]); al=cv2.dilate(a,np.ones((9,9)))
        q.items.append(dict(k=k,z=z,c=np.array([((x0+x1)/2-W/2)*kk*z,((y0+y1)/2-H/2)*kk*z,z]),fc=np.array([((d["face"][0]+d["face"][2])/2-W/2)*kk*z,((d["face"][1]+d["face"][3])/2-H/2)*kk*z,z]),va=mesh(P,np.dstack([(X+.5)/w,(Y+.5)/h]),al[Y,X]>.003),t=tex(*fine(rgb,a,1 if s in "EG" else 2)),texel=(1/w,1/h)))
    q.pan=sc.panel(s)
    if q.pan:
        p=q.pan; b=.055; hw,hh=p["w"]/2*(1+2*b),p["h"]/2+p["w"]*b; g=np.array([[-hw,-hh],[hw,-hh],[-hw,hh],[hw,hh]]); P=np.array([p["c"]+p["R"]@np.array([x,y,0]) for x,y in g]); U=np.array([[0,0],[1,0],[0,1],[1,1]])
        p["va"]=ctx.vertex_array(wp_,[(ctx.buffer(np.hstack([P,U]).astype("f4").tobytes()),"3f 2f","p","uv")]); p["b"]=(p["w"]/2/(2*hw),p["h"]/2/(2*hh),0,0)
    rng=np.random.default_rng(ord(s)); n=420; pts=np.stack([rng.uniform(-2.6,2.6,n),rng.uniform(-1.8,.9,n),rng.uniform(.15,7,n)],1); sz=rng.uniform(.0014,.0042,n)*(1+pts[:,2]*.2); br=rng.uniform(.2,.95,n)*np.clip(pts[:,2]/1.2,.25,1); V=[]
    for p,z,e in zip(pts,sz,br):
        for ox,oy in((-1,-1),(1,-1),(1,1),(-1,1)): V.append([*p,ox*z,oy*z,0,1.5*e,1.05*e,.55*e,0])
    I=[]
    B={"A":(790,1000,2.9,120),"B":(690,835,2.75,170),"C":(470,800,2.65,330),"D":(860,1000,2.25,200),"E":(1350,1330,2.4,60),"F":(588,940,2.55,200),"G":(900,1590,2.6,0)}[s]; o0=sc.ray(B[0],B[1],W,H)*B[2]; gc={"A":(.10,.15,.035),"B":(.05,.06,.05),"C":(.07,.09,.04),"D":(.36,.26,.13),"E":(.34,.25,.12),"F":(.10,.13,.06),"G":(.1,.1,.1)}[s]
    for _ in range(B[3]):                                             # turf kicked up by the ball, hanging in the air
        th=rng.uniform(-np.pi,np.pi); r=abs(rng.normal(0,.55)); p=o0+np.array([np.cos(th)*r,-abs(rng.normal(0,.26))*(.3+r),np.sin(th)*r*.7-.1]); L=rng.uniform(.003,.010); w_=rng.uniform(.0012,.0030); an=rng.uniform(0,np.pi); ca,sa=np.cos(an),np.sin(an); e=rng.uniform(.6,1.6)
        for ox,oy in((-1,-1),(1,-1),(1,1),(-1,1)): V.append([*p,ox*L*ca-oy*w_*sa,ox*L*sa+oy*w_*ca,1,gc[0]*e,gc[1]*e,gc[2]*e,1])
    V=np.array(V,"f4"); m_=len(V)//4; i=np.arange(m_)[:,None]*4+np.array([0,1,2,0,2,3]); q.part=ctx.vertex_array(pp,[(ctx.buffer(V.tobytes()),"3f 3f 4f","p","ofs","col")],ctx.buffer(i.astype("i4").tobytes()))
    return q
SCN={s:load(s) for s in sc.ORDER}
def fb(): t=ctx.texture((OW,OH),4,dtype="f2"); t.filter=(moderngl.LINEAR,moderngl.LINEAR); return ctx.framebuffer([t],ctx.depth_renderbuffer((OW,OH)))
FB=[fb() for _ in range(3)]; act=ctx.texture((OW,OH),4,dtype="f4"); ACC=ctx.framebuffer([act]); SUN=(.75,-.62,.75)
TON=__import__("json").load(open(W0+"/ton.json")) if os.path.exists(W0+"/ton.json") else {}
TNOW=[0.]; HIDE=[False]
def draw(s,P,R,lens,zf,ap,level):
    q=SCN[s]; p,Rl=sc.local(s,P,R); pan=q.pan; show=False
    if pan and level<2 and not HIDE[0] and TNOW[0]>=TON.get(s,-1):
        v=Rl.T@(pan["c"]-p)
        if v[2]>.03: draw(pan["to"],P,R,lens,zf,ap,level+1); show=True
    F_=FB[level]; F_.use(); ctx.clear(.3,.27,.25,1); ctx.enable(moderngl.BLEND|moderngl.DEPTH_TEST); ctx.disable(moderngl.CULL_FACE); ctx.blend_func=(moderngl.ONE,moderngl.ONE_MINUS_SRC_ALPHA)
    U=dict(R=tuple(Rl.flatten()),c=tuple(p),lens=tuple(lens),zf=zf,fx=2*FO/OW,fy=2*FO/OH)
    for pr in(prog,wp_,pp):
        for k,v in U.items():
            if k in pr: pr[k].value=v if k!="R" else tuple(Rl.T.flatten())
    prog["coc"].value=2*ap*sc.F*(1/np.sqrt(N))*.9; prog["fog"].value=sc.SC[s]["fog"]; prog["sun"].value=SUN; prog["gain"].value=LOOK[s]["bg"]; prog["wb"].value=LOOK[s]["wb"]
    pp["coc"].value=ap; prog["rim"].value=0; prog["near0"].value=0; prog["texel"].value=(0,0); q.tp.use(0)
    for v in q.bg: v.render()
    F_.depth_mask=True; ctx.depth_func="<="; F_.clear(depth=1.0,color_mask=(False,)*4) if False else None
    ctx.depth_func="1" if False else "<="
    L=[(np.dot(Rl[:,2],o["c"]-p),0,o) for o in q.items]+([(np.dot(Rl[:,2],pan["c"]-p),1,pan)] if show else []); L.sort(key=lambda a:-a[0])
    ctx.disable(moderngl.DEPTH_TEST)
    for z,ty,o in L:
        if ty: FB[level+1].color_attachments[0].use(1); wp_["win"].value=1; wp_["res"].value=(OW,OH); wp_["b"].value=o["b"]; wp_["paper"].value=(.92,.86,.76); o["va"].render(moderngl.TRIANGLE_STRIP)
        else:
            if z<-.4: continue
            prog["rim"].value=.6; prog["gain"].value=LOOK[s]["fg"]; prog["wb"].value=tuple(1+(v-1)*.7 for v in LOOK[s]["wb"]); prog["near0"].value=1; prog["texel"].value=o["texel"]; o["t"].use(0); ctx.enable(moderngl.DEPTH_TEST); F_.depth_mask=True; o["va"].render(); ctx.disable(moderngl.DEPTH_TEST)
    ctx.enable(moderngl.DEPTH_TEST); F_.depth_mask=False; q.part.render(); F_.depth_mask=True; return F_
CP,CR,TE=sc.campath(); TK=[(k[0],k[1],k[2]) for k in sc.KEYS]
def state(t): t=min(max(t,0),TE); return CP(t),CR(t).as_matrix()
def scene_at(P):
    s="A"
    for a in sc.ORDER[1:]:
        p,_=sc.local(a,P,np.eye(3))
        if p[2]>=0 and np.hypot(p[0],p[1])<1.5: s=a
    return s
def cur(t):                                                           # switch when the camera passes the photographer's position of the next photo
    s="A"
    for k in sc.KEYS:
        if k[1]!=s and t>=k[0]-1e-6: s=k[1]
    return s
STR=next(k for k in (7,5,3,1) if np.gcd(k,N)==1); hal=[]
for i in range(N): r=np.sqrt((i+.5)/N); a=i*2.399963; hal.append((r*np.cos(a),r*np.sin(a)))
def focus(t,s,P,R):
    p,Rl=sc.local(s,P,R); hz=[o for o in SCN[s].items if o["k"] in("hero","mid")][0]; z=float(np.dot(Rl[:,2],hz["fc"]-p)); pan=SCN[s].pan
    if pan:
        zp=float(np.dot(Rl[:,2],pan["c"]-p)); w=np.clip((1.05-z)/.75,0,1); z=max(z,.5)*(1-w)+max(zp,.6)*w
        # near the panel, focus runs ahead to the hero of the next photo
        if zp<1.9: q=SCN[pan["to"]]; h=[o for o in q.items if o["k"] in("hero","mid")][0]; pn,Rn=sc.local(pan["to"],P,R); zn=float(np.dot(Rn[:,2],h["fc"]-pn)); k=np.clip((1.9-zp)/.9,0,1); z=z*(1-k)+zn*k
    return max(z,.45)
if __name__=="__main__":
    t0=time.time()
    for f in range(f0,f1,step):
        t=f/FPS; s=cur(t); TNOW[0]=t; ACC.use(); ctx.clear(0,0,0,0)
        for i in range(N):
            ti=t+(((i*STR)%N+.5)/N-.5)*.6/FPS; P,R=state(ti); zf=focus(ti,s,P,R); ap=.011; F_=draw(s,P,R,(hal[i][0]*ap,hal[i][1]*ap),zf,ap,0)
            ACC.use(); ctx.disable(moderngl.DEPTH_TEST); ctx.enable(moderngl.BLEND); ctx.blend_func=(moderngl.ONE,moderngl.ONE); F_.color_attachments[0].use(0); add["tx"].value=0; add["w"].value=1/N; va.render(moderngl.TRIANGLE_STRIP)
        im=np.frombuffer(act.read(),"f4").reshape(OH,OW,4)[::-1,:,:3]; np.save(f"{out}/{f:04d}.npy",im.astype(np.float16))
    print("frames",len(range(f0,f1,step)),round((time.time()-t0)/max(1,len(range(f0,f1,step))),2),"s/frame")
