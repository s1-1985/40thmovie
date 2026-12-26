"""Stand-in material for photo_dive: textured dummies in the same boxes, a textured pitch and backdrop. No photo is used.  standin.py WORK"""
import sys,os,numpy as np,cv2
W=sys.argv[1]; sys.path.insert(0,W+"/code"); from objs import OBJ; import scenes as sc
os.makedirs(W+"/prep",exist_ok=True); rng=np.random.default_rng(3)
def noise(h,w,s,seed): r=np.random.default_rng(seed); n=sum(cv2.resize(r.normal(0,1,(max(2,int(h/k)),max(2,int(w/k)))).astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC)*k**.5 for k in s); return n/n.std()
TEAM={"hero":((225,190,40),(30,30,30)),"mid":((225,190,40),(30,30,30)),"opp":((40,70,170),(230,230,235))}
def figure(h,w,seed,cols):
    S=4 if max(h,w)<500 else 2; a=np.zeros((h,w),np.uint8); rgb=np.zeros((h,w,3),np.float32); P=lambda x,y:(int(x*w),int(y*h)); u=min(h,w*1.9)/8.0; skin=(205,150,115)
    part=[]
    def limb(p,q,t,c): m=np.zeros((h,w),np.uint8); cv2.line(m,P(*p),P(*q),255,max(3,int(t*u)),cv2.LINE_AA); part.append((m,c))
    f=1 if seed%2 else -1; X=lambda x:.5+f*(x-.5)
    limb((X(.50),.52),(X(.30),.72),.95,cols[1]); limb((X(.30),.72),(X(.14),.92),.62,(240,240,240)); limb((X(.50),.38),(X(.24),.42),.60,skin)
    limb((X(.52),.52),(X(.66),.74),1.0,cols[1]); limb((X(.66),.74),(X(.60),.96),.66,(240,240,240))
    m=np.zeros((h,w),np.uint8); cv2.fillPoly(m,[np.array([P(X(.38),.20),P(X(.66),.20),P(X(.64),.54),P(X(.40),.54)])],255,cv2.LINE_AA); m=cv2.GaussianBlur(m,(0,0),max(1,.1*u)); m=((m>110)*255).astype(np.uint8); part.append((m,"stripe"))
    limb((X(.62),.26),(X(.80),.40),.62,cols[0]); limb((X(.80),.40),(X(.90),.28),.46,skin)
    m=np.zeros((h,w),np.uint8); cv2.ellipse(m,P(X(.53),.105),(int(.62*u),int(.80*u)),0,0,360,255,-1,cv2.LINE_AA); part.append((m,"face"))
    tx=noise(h,w,(3,9,27),seed); yy,xx=np.mgrid[:h,:w]
    for m,c in part:
        k=(m>127); 
        if c=="stripe": col=np.where(((xx+yy*.15)//max(4,int(.42*u))%2==0)[...,None],np.array(cols[0]),np.array(cols[1]))
        elif c=="face":
            col=np.broadcast_to(np.array(skin,float),(h,w,3)).copy(); cx,cy=P(X(.53),.105); col[(yy<cy-.28*u)]=(45,32,26)
            for dx in(-.24,.24): col[(xx-cx-dx*u)**2+(yy-cy)**2<(.10*u)**2]=(20,20,20)
            col[(abs(xx-cx)<.22*u)&(abs(yy-cy-.40*u)<.05*u)]=(130,50,50)
        else: col=np.broadcast_to(np.array(c,float),(h,w,3))
        rgb[k]=(col*(1+.13*tx[...,None]))[k]; a=np.maximum(a,m)
    a=cv2.GaussianBlur(a,(0,0),1.0); return np.clip(rgb,0,255).astype(np.uint8),a
for s in sc.ORDER:
    WW,H=sc.SIZE[s]; c=sc.SC[s]; yb=c["yb"] or max(c["yh"]+18,0); y=np.arange(H); z=np.where(y>yb,sc.zg(s,np.maximum(y,yb)),60.); g=np.zeros((H,WW,3),np.float32)
    n1,n2=noise(H,WW,(3,8),ord(s)),noise(H,WW,(20,60,160),ord(s)+1); xx,yy=np.meshgrid(np.arange(WW),y); Zm=np.broadcast_to(z[:,None],(H,WW)); xw=(xx-WW/2)/sc.F*Zm
    grass=np.stack([70+0*xx,112+0*xx,48+0*xx],2)*(1+.10*n1[...,None]*np.clip(3/Zm,.15,1)[...,None]+.10*n2[...,None])*(1+.10*np.sign(np.sin(xw*1.6)))[...,None]; line=(abs((xw+1.3)%7-3.5)<.06)|(abs(Zm%6-3)<.05*Zm/4); grass[line]=225
    back=np.stack([150+0*xx,165+0*xx,178+0*xx],2)*(1+.10*n2[...,None]+.05*n1[...,None]); tr=(yy>yb-150-40*n2); back[tr]=(np.array([58,78,52])*(1+.25*n1[...,None]+.2*n2[...,None]))[tr]
    g=np.where((yy>yb)[...,None],grass,back); cv2.imwrite(f"{W}/prep/{s}_plate.png",np.clip(g,0,255).astype(np.uint8)[:,:,::-1])
    for i,(k,(b,_,_)) in enumerate(OBJ[s].items()):
        x0,y0,x1,y1=[int(v) for v in b]; x1,y1=min(x1,WW),min(y1,H); h,w=y1-y0,x1-x0
        if k=="ball": yy2,xx2=np.mgrid[:h,:w]; r=min(h,w)/2-2; a=(((xx2-w/2)**2+(yy2-h/2)**2<r*r)*255).astype(np.uint8); rgb=np.full((h,w,3),235,np.uint8); rgb[((xx2//max(6,w//5)+yy2//max(6,h//5))%3==0)]=40
        else: rgb,a=figure(h,w,ord(s)+i,TEAM.get(k,((225,190,40),(30,30,30)) if k[0] in "LRCm" else TEAM["opp"]))
        dt=cv2.distanceTransform((a>127).astype(np.uint8),cv2.DIST_L2,5); np.savez_compressed(f"{W}/prep/{s}_{k}.npz",rgb=rgb,a=a,box=np.array([x0,y0,x1,y1]),disp=cv2.GaussianBlur(dt,(0,0),5).astype(np.float32),m=a>127)
print("ok")
