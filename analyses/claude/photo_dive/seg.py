"""Cut every person and ball out of each photo with SAM 2.1 (boxes and points in objs.py).  usage: seg.py WORK [SCENES]"""
import sys,time,numpy as np,cv2,torch
sys.path.insert(0,sys.argv[1]+"/code"); from objs import OBJ
from transformers import Sam2Model
W=sys.argv[1]; torch.set_num_threads(4); m=Sam2Model.from_pretrained("facebook/sam2.1-hiera-large").eval()
for s,ob in OBJ.items():
    if len(sys.argv)>2 and s not in sys.argv[2]: continue
    t=time.time(); base=cv2.imread(f"{W}/src/{s}.jpg"); H,Wd=base.shape[:2]; vis=base.copy(); rng=np.random.default_rng(3)
    x=cv2.resize(base[:,:,::-1],(1024,1024),interpolation=cv2.INTER_AREA).astype(np.float32)/255; x=(x-[.485,.456,.406])/[.229,.224,.225]
    sc=np.array([1024/Wd,1024/H])
    with torch.no_grad(): emb=m.get_image_embeddings(torch.tensor(x.transpose(2,0,1)[None],dtype=torch.float32))
    for k,(box,pos,neg) in ob.items():
        b=(np.array(box).reshape(2,2)*sc).reshape(1,1,4); p=(np.array(pos+neg)*sc)[None,None]; l=np.array([1]*len(pos)+[0]*len(neg))[None,None]
        with torch.no_grad(): o=m(image_embeddings=emb,input_boxes=torch.tensor(b,dtype=torch.float32),input_points=torch.tensor(p,dtype=torch.float32),input_labels=torch.tensor(l,dtype=torch.int32),multimask_output=False)
        lo=cv2.resize(o.pred_masks[0,0,0].numpy().astype(np.float32),(Wd,H),interpolation=cv2.INTER_CUBIC)
        ma=(lo>0).astype(np.uint8); nc,lab,st,_=cv2.connectedComponentsWithStats(ma)
        for c in range(1,nc):
            if st[c,4]<0.01*ma.sum(): ma[lab==c]=0
        cv2.imwrite(f"{W}/seg/{s}_{k}.png",ma*255); col=rng.integers(60,255,3); vis[ma>0]=(vis[ma>0]*.5+col*.5).astype(np.uint8)
        cs,_=cv2.findContours(ma,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(vis,cs,-1,(255,255,255),2)
        print(s,k,int(ma.sum()),round(float(o.iou_scores.flatten()[0]),3))
    cv2.imwrite(f"{W}/seg/{s}_vis.jpg",cv2.resize(vis,(784,523))); print(s,round(time.time()-t,1),"s",flush=True)
if len(sys.argv)<3: v=[cv2.imread(f'{W}/seg/{c}_vis.jpg') for c in 'ABCD']; cv2.imwrite(f'{W}/seg/all.jpg',np.vstack([np.hstack(v[:2]),np.hstack(v[2:])]))
