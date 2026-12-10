import sys, numpy as np, cv2
photo=cv2.imread(sys.argv[1]); d=sys.argv[2]; fg=np.load(f"{d}/fg.npy").astype(np.uint8)
H,W=fg.shape; m=cv2.dilate(fg,np.ones((25,25),np.uint8))
s=4; sm=cv2.resize(photo,(W//s,H//s),interpolation=cv2.INTER_AREA); mm=cv2.resize(m,(W//s,H//s),interpolation=cv2.INTER_NEAREST)
f=cv2.inpaint(sm,mm*255,15,cv2.INPAINT_NS)
# horizontal-biased smoothing of the filled region so it reads as soft out-of-focus background
f=cv2.GaussianBlur(f,(0,0),sigmaX=7,sigmaY=3)
f=cv2.resize(f,(W,H),interpolation=cv2.INTER_CUBIC)
a=cv2.GaussianBlur(m.astype(np.float32),(0,0),4)[...,None]
out=(photo*(1-a)+f*a).astype(np.uint8); cv2.imwrite(f"{d}/plate.png",out)
