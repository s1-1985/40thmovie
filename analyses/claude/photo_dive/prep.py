"""Per photo: hair-level matte, clean plate (LaMa), depth, and the part of a body hidden behind someone else.  usage: prep.py WORK SCENE [plate]"""
import sys,time,os,numpy as np,cv2
W,s=sys.argv[1:3]; sys.path.insert(0,W+"/code"); os.environ["NUMBA_NUM_THREADS"]="1"
from objs import OBJ
import json, onnxruntime as ort, torch; torch.set_num_threads(1)
from pymatting import estimate_foreground_ml
FACE=json.load(open(W+"/faces.json"))[s]
t0=time.time(); log=lambda *a:print(s,round(time.time()-t0),*a,flush=True)
im=cv2.imread(f"{W}/src/{s}.jpg"); H,Wd=im.shape[:2]; names=list(OBJ[s]); M={k:cv2.imread(f"{W}/seg/{s}_{k}.png",0)>0 for k in names}
el=lambda k:cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)); dil=lambda m,k:cv2.dilate(m.astype(np.uint8),el(k))>0; ero=lambda m,k:cv2.erode(m.astype(np.uint8),el(k),borderType=cv2.BORDER_REPLICATE)>0
so=ort.SessionOptions(); so.intra_op_num_threads=1; L=ort.InferenceSession(W+"/m/lama.onnx",so,providers=["CPUExecutionProvider"]); inn=[i.name for i in L.get_inputs()]
def lama(img,m,box,only=None):
    x0,y0,x1,y1=box; c=img[y0:y1,x0:x1]; mm=m[y0:y1,x0:x1]
    if not mm.any(): return
    a=cv2.resize(c,(512,512),interpolation=cv2.INTER_AREA)[:,:,::-1].astype(np.float32).transpose(2,0,1)[None]/255; b=(cv2.resize(mm.astype(np.float32),(512,512),interpolation=cv2.INTER_LINEAR)>0.01).astype(np.float32)[None,None]
    o=L.run(None,{inn[0]:a,inn[1]:b})[0][0].transpose(1,2,0)[:,:,::-1]; o=o*255 if o.max()<2 else o
    o=cv2.resize(np.clip(o,0,255),(x1-x0,y1-y0),interpolation=cv2.INTER_CUBIC); w=cv2.GaussianBlur(mm.astype(np.float32),(0,0),2)[...,None]; w=np.maximum(w,mm[...,None])
    if only is not None: w=w*cv2.GaussianBlur(dil(only,9)[y0:y1,x0:x1].astype(np.float32),(0,0),3)[...,None]
    img[y0:y1,x0:x1]=np.clip(c*(1-w)+o*w,0,255).astype(np.uint8)
def fill(img,m):
    out=img.copy(); lama(out,m,(0,0,Wd,H)); n,lab,st,_=cv2.connectedComponentsWithStats(m.astype(np.uint8)); coarse=out.copy()
    for c in sorted(range(1,n),key=lambda c:st[c,4]):               # finer second pass: square crop round each hole
        x,y,w,h,ar=st[c]; r=int(min(H,max(w,h)*1.25)); r=max(r,256)
        if ar<200 or w>0.62*Wd: continue
        cx,cy=x+w//2,y+h//2; x0=int(np.clip(cx-r//2,0,Wd-r)); y0=int(np.clip(cy-r//2,0,H-r)); lama(out,m,(x0,y0,x0+r,y0+r),lab==c)
    # grain/grass detail: copy high-pass from the nearest unmasked pixels on the same row
    f=img.astype(np.float32); hp=f-cv2.GaussianBlur(f,(0,0),5); ok=~dil(m,9); idx=np.arange(Wd)
    src=np.zeros((H,Wd),int)
    for y in range(H):
        g=np.nonzero(ok[y])[0]
        if len(g)<40: src[y]=-1; continue
        src[y]=g[(idx*1+ (y//24)*37)%len(g)]
    good=src>=0; add=np.where(good[...,None],hp[np.arange(H)[:,None],np.maximum(src,0)],0); w=cv2.GaussianBlur(m.astype(np.float32),(0,0),3)[...,None]*m[...,None]
    w[:{'A':0,'B':800,'C':430,'D':610,'E':480,'F':690,'G':345}[s]]=0
    return np.clip(out+add*w*0.8,0,255).astype(np.uint8)
def hairband(k,r):                                                  # wide band round the hair: loose strands live outside the hard mask
    z=np.zeros((H,Wd),bool)
    if k not in FACE: return z
    x0,y0,x1,y1=FACE[k]; h=y1-y0; w=x1-x0; b=np.zeros_like(z); b[int(max(0,y0-h)):int(y0+.72*h),int(max(0,x0-w*.95)):int(x1+w*.95)]=True
    return dil(M[k],2*int(r*h)+1)&b
def vit(c,t):                                                      # ViTMatte (local), c rgb 0..1, t trimap 0/.5/1
    global VM
    if VM is None:
        from transformers import VitMatteForImageMatting; VM=VitMatteForImageMatting.from_pretrained("hustvl/vitmatte-base-composition-1k",local_files_only=True).eval()
    h,w=t.shape; ph,pw=(-h)%32,(-w)%32; x=np.dstack([(c-.5)/.5,t]).astype(np.float32); x=np.pad(x,((0,ph),(0,pw),(0,0)),mode="edge")
    with torch.no_grad(): a=VM(torch.tensor(x.transpose(2,0,1)[None])).alphas[0,0].numpy()
    return np.clip(a[:h,:w],0,1)
VM=None
allm=np.zeros((H,Wd),bool)
for k in names: allm|=dil(M[k],27 if s in 'EG' else 31 if (s,k)==("A","opp") else 19)|hairband(k,.26)
if s=="C": allm[215:700,0:34]=True
if s=="B": allm|=dil(M["opp"],41)
if s=="G": allm[1420:1600,2270:2400]=True
if s=="D": allm[915:1005,890:990]=True; allm[425:485,650:695]=True; allm[535:605,1190:1265]=True
PP=f"{W}/prep/{s}_plate.png"
if "plate" in sys.argv or not os.path.exists(PP): cv2.imwrite(PP,fill(im,allm))
plate=cv2.imread(PP); log("plate")
DP=f"{W}/prep/{s}_disp.npy"
if not os.path.exists(DP):
    from transformers import DepthAnythingForDepthEstimation
    dm=DepthAnythingForDepthEstimation.from_pretrained("depth-anything/Depth-Anything-V2-Large-hf").eval()
    def depth(img):
        x=cv2.resize(img[:,:,::-1],(1036,700),interpolation=cv2.INTER_AREA).astype(np.float32)/255; x=(x-[.485,.456,.406])/[.229,.224,.225]
        with torch.no_grad(): d=dm(torch.tensor(x.transpose(2,0,1)[None],dtype=torch.float32)).predicted_depth[0].numpy()
        return cv2.resize(d,(Wd,H),interpolation=cv2.INTER_CUBIC)
    d=depth(im); np.save(f"{W}/prep/{s}_disp.npy",d.astype(np.float32)); np.save(f"{W}/prep/{s}_pdisp.npy",depth(plate).astype(np.float32)); log("depth")
d=np.load(DP)
for i,k in enumerate(names):
    occ=np.zeros((H,Wd),bool)
    for j in names[i+1:]: occ|=M[j]
    near=occ&dil(M[k],17); base=im
    x,y,w,h=cv2.boundingRect(M[k].astype(np.uint8)); p=60 if near.sum()>150 or k in FACE else 24
    x0,y0,x1,y1=max(0,x-p),max(0,y-p),min(Wd,x+w+p),min(H,y+h+p)
    ext=np.zeros((H,Wd),bool)
    if near.sum()>150:                                             # continue the body behind whoever stands in front
        base=im.copy(); lama(base,dil(occ,9),(0,0,Wd,H)); lama(base,dil(occ,9),(max(0,min(x0,Wd-512)),max(0,min((y0+y1)//2-256,H-512)),max(0,min(x0,Wd-512))+512,max(0,min((y0+y1)//2-256,H-512))+512)) if False else None
        ext=dil(M[k],91)&occ
        clo=cv2.morphologyEx(M[k].astype(np.uint8),cv2.MORPH_CLOSE,el(121))>0; ext&=clo|dil(M[k],31)
    m=M[k]
    if ext.any(): m=cv2.morphologyEx((m|ext).astype(np.uint8),cv2.MORPH_CLOSE,el(19))>0
    big_=(s,k)==("A","opp"); a_,b_=(27,33) if big_ else ((15,19) if s in "EG" else (9,11) if h>300 else (5,7))
    tri=np.full((H,Wd),0.5); tri[ero(m,a_)]=1; tri[~dil(m,b_)]=0; hb=hairband(k,.20)
    if k in FACE:                                                  # hair: unknown well inside and outside the outline
        fh=FACE[k][3]-FACE[k][1]; inn_=ero(m,2*int(.09*fh)+1); tri[hb&~inn_]=.5
    tri[occ&~dil(m,3)]=0
    if ext.any(): tri[dil(ext,25)&m]=1
    c=base[y0:y1,x0:x1,::-1].astype(np.float64)/255; tc=tri[y0:y1,x0:x1]; f=min(1.0,900/max(c.shape[:2])); cs=cv2.resize(c,None,fx=f,fy=f,interpolation=cv2.INTER_AREA) if f<1 else c; ts=cv2.resize(tc,(cs.shape[1],cs.shape[0]),interpolation=cv2.INTER_NEAREST)
    al=vit(cs,ts); al=cv2.resize(al,(c.shape[1],c.shape[0]),interpolation=cv2.INTER_CUBIC) if f<1 else al
    if k in FACE:                                                  # head once more, upscaled so single strands are resolved
        X0,Y0,X1,Y1=FACE[k]; fw,fh=X1-X0,Y1-Y0; hx0,hy0,hx1,hy1=int(max(x0,X0-fw*1.1)),int(max(y0,Y0-fh)),int(min(x1,X1+fw*1.1)),int(min(y1,Y1+fh*.35)); g=min(3.0,840/max(hx1-hx0,hy1-hy0)); hc=c[hy0-y0:hy1-y0,hx0-x0:hx1-x0]; ht=tc[hy0-y0:hy1-y0,hx0-x0:hx1-x0]; sz=(int(hc.shape[1]*g),int(hc.shape[0]*g))
        ha=vit(np.clip(cv2.resize(hc,sz,interpolation=cv2.INTER_CUBIC if g>1 else cv2.INTER_AREA),0,1),cv2.resize(ht,sz,interpolation=cv2.INTER_NEAREST)); ha=cv2.resize(ha,(hc.shape[1],hc.shape[0]),interpolation=cv2.INTER_AREA if g>1 else cv2.INTER_CUBIC); yy,xx=np.mgrid[:hc.shape[0],:hc.shape[1]]; r=.12*fh; q=np.clip(np.minimum.reduce([np.full(yy.shape,1e3) if hx0==x0 else xx,np.full(yy.shape,1e3) if hx1==x1 else hc.shape[1]-1-xx,hc.shape[0]-1-yy])/r,0,1); v=al[hy0-y0:hy1-y0,hx0-x0:hx1-x0]; v[:]=v*(1-q)+ha*q
    al=np.clip(al,0,1).astype(np.float64); al[tc==1]=1; al[tc==0]=0
    al=np.clip((al-.03)/.94,0,1); e=ext[y0:y1,x0:x1]; seam=(occ&dil(m,9))[y0:y1,x0:x1]; al=np.where(e|(seam&(al>0)),1,al)
    if e.any(): al=np.where(e,np.minimum(1,cv2.GaussianBlur((al>.5).astype(np.float32),(0,0),2.5)*1.6),al)
    fg=estimate_foreground_ml(c,al.astype(np.float64)); 
    if s in 'ABC' and k=='hero': al=np.clip((al-.20)/.60,0,1)     # soft photos: tighten the uncertain hair rim
    dd=d[y0:y1,x0:x1]; mm=m[y0:y1,x0:x1]
    np.savez_compressed(f"{W}/prep/{s}_{k}.npz",rgb=(np.clip(fg,0,1)*255).astype(np.uint8),a=(al*255).astype(np.uint8),box=np.array([x0,y0,x1,y1]),disp=dd.astype(np.float32),m=mm|e,face=np.array(FACE.get(k,[0,0,0,0]),float)); log(k,"ext",int(e.sum()))
