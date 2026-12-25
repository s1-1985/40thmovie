"""Scene C: the player's hand is hidden behind the opponent's fist. Finish the arm with the player's own other hand, mirrored (no invented pixels)."""
import sys,os,shutil,cv2,numpy as np
W=sys.argv[1]; A_,B_=f"{W}/prep/C_hero.npz",f"{W}/prep/C_hero_nohand.npz"
if not os.path.exists(B_): shutil.copy(A_,B_)
d=dict(np.load(f"{W}/prep/C_hero_nohand.npz")); X0,Y0,X1,Y1=d["box"]; rgb=d["rgb"].astype(np.float32); a=d["a"].astype(np.float32)/255; h,w=a.shape
yy,xx=np.mgrid[:h,:w].astype(np.float32); xx+=X0; yy+=Y0
q=np.clip((yy-354)/44,0,1); lo,hi=844+8*q,877-3*q; keep=np.clip(xx-lo+.5,0,1)*np.clip(hi-xx+.5,0,1); zone=(yy>352)&(xx>843)&(xx<900); a[zone]=np.minimum(a,keep)[zone]; a[(yy>376)&(xx>830)&(xx<843)]=0; a[(yy>392)&(xx>830)]=0
sx0,sy0,sx1,sy1=552,304,606,360; s=rgb[sy0-Y0:sy1-Y0,sx0-X0:sx1-X0][:,::-1].copy(); sa=a[sy0-Y0:sy1-Y0,sx0-X0:sx1-X0][:,::-1].copy(); H,Wd=sa.shape
skin=lambda p:(p[...,0]>p[...,1]*1.12)&(p[...,1]>p[...,2]*1.0); sa*=cv2.GaussianBlur((cv2.morphologyEx((skin(s)&(sa>.3)).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5)))).astype(np.float32),(0,0),.7)
n,lab,st,_=cv2.connectedComponentsWithStats((sa>.4).astype(np.uint8)); big=lab==1+st[1:,4].argmax(); sa*=cv2.dilate(big.astype(np.uint8),np.ones((3,3)))
ref=rgb[366-Y0:380-Y0,854-X0:872-X0].reshape(-1,3).mean(0); ys,xs=np.nonzero(sa>.95); g=(ref/s[ys,xs].mean(0))**.65; s=s*g; lim=ref*1.10; s=np.where(s>lim*.85,lim*.85+(s-lim*.85)*.35,s); s=np.clip(s,0,255)
src=(sx1-1-572,318-sy0); dst=(862-X0,379-Y0); M=cv2.getRotationMatrix2D(src,-14,1.18); M[:,2]+=np.array(dst)-np.array(src)
hc=cv2.warpAffine(s,M,(w,h),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE); ha=np.clip(cv2.warpAffine(sa,M,(w,h),flags=cv2.INTER_CUBIC),0,1)*np.clip((yy-372)/10,0,1)*(xx>831)
rgb=np.where((a>.02)[...,None],rgb*(1-ha[...,None])+hc*ha[...,None],hc); arm=(yy>350)&(xx>843)&(xx<900); a2=np.maximum(a,ha); a=np.where(arm|(ha>0),a2,a)
rgb[~((a>0)|True)]=0; keep_rgb=d["rgb"].astype(np.float32); out=np.where(((yy>345)&(xx>830)&(xx<905))[...,None],rgb,keep_rgb)
d["rgb"]=np.clip(out,0,255).astype(np.uint8); d["a"]=(a*255).astype(np.uint8); m=d["m"].copy(); r=(yy>352)&(xx>800); m[r]=(a>.5)[r]; d["m"]=m; np.savez_compressed(f"{W}/prep/C_hero.npz",**d)
A=a[...,None]; v=(np.clip(out,0,255)[:,:,::-1]*A+np.array([110,150,130.])*(1-A)).astype(np.uint8)[290-Y0:450-Y0,760-X0:920-X0]; cv2.imwrite(f"{W}/hand3.jpg",cv2.resize(v,(720,720),interpolation=cv2.INTER_CUBIC))
