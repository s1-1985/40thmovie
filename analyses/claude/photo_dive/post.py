"""Grade .npy frames to PNG: bloom, film curve, split tone, vignette, grain, bars.  usage: post.py SRC DST [i/n]"""
import sys,glob,os,numpy as np,cv2
src,dst=sys.argv[1:3]; os.makedirs(dst,exist_ok=True); part=[int(v) for v in sys.argv[3].split("/")] if len(sys.argv)>3 else (0,1)
def grade(x,seed):
    h,w=x.shape[:2]; x=np.maximum(x.astype(np.float32),0); lum=x@np.array([.2126,.7152,.0722],np.float32); hi=x*np.clip((lum-.62)/.8,0,1)[...,None]; q=cv2.resize(hi,(w//4,h//4),interpolation=cv2.INTER_AREA); b=cv2.GaussianBlur(q,(0,0),w/4*.012)*.55+cv2.GaussianBlur(q,(0,0),w/4*.05)*.45; x=x+cv2.resize(b,(w,h))*np.array([1.05,.85,.62],np.float32)*.55
    yy,xx=np.mgrid[:h,:w].astype(np.float32); u,v=xx/w,yy/h; gl=np.exp(-(((u-1.02)/.55)**2+((v+.08)/.6)**2)); x=x+gl[...,None]*np.array([.16,.085,.03],np.float32)*(1-.5*np.clip((seed-515)/50,0,1))
    x=np.maximum(x*1.30-.012,0); x=(x*(2.51*x+.03))/(x*(2.43*x+.59)+.14); x=np.clip(x,0,1)**(1/2.2); x=x+.22*x*(1-x)*(2*x-1)*1.6
    l=x.mean(2,keepdims=True); x=x+(1-l)**2*np.array([-.022,.002,.022],np.float32)+l**2*np.array([.025,.006,-.03],np.float32); x=l+(x-l)*1.02; vg=1-.36*np.clip(((u-.5)**2*1.1+(v-.5)**2*1.3)*2.1,0,1)**1.3; x=x*vg[...,None]
    g=np.random.default_rng(seed).normal(0,1,(h,w)).astype(np.float32); g=cv2.GaussianBlur(g,(0,0),.7); x=x+g[...,None]*.014; b=int(h*.068); x[:b]=0; x[-b:]=0; return (np.clip(x,0,1)*255+.5).astype(np.uint8)
fs=sorted(glob.glob(src+"/*.npy"))
for i,f in enumerate(fs):
    if i%part[1]==part[0]: n=os.path.basename(f)[:-4]; cv2.imwrite(f"{dst}/{n}.png",grade(np.load(f),int(n))[:,:,::-1])
