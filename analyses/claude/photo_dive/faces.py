"""Assign the detected faces to the cut-out players: WORK/faces.json = {scene: {player: [x0,y0,x1,y1]}}. Usage: faces.py WORK MODELS_ROOT (insightface buffalo_l)."""
import sys,cv2,json; W,MR=sys.argv[1:3]; sys.path.insert(0,W+"/code"); from objs import OBJ
from insightface.app import FaceAnalysis
app=FaceAnalysis("buffalo_l",root=MR,providers=["CPUExecutionProvider"],allowed_modules=["detection"]); app.prepare(ctx_id=-1,det_size=(1024,1024),det_thresh=.4)
out={}
for s in OBJ:
    im=cv2.imread(f"{W}/src/{s}.jpg"); out[s]={}
    for f in app.get(im):
        b=f.bbox; cx,cy=int((b[0]+b[2])/2),int((b[1]+b[3])/2)
        for k in reversed(list(OBJ[s])):
            if cv2.imread(f"{W}/seg/{s}_{k}.png",0)[min(cy,im.shape[0]-1),min(cx,im.shape[1]-1)]>0:
                if k not in out[s] or b[3]-b[1]>out[s][k][3]-out[s][k][1]: out[s][k]=[round(float(v)) for v in b]
                break
json.dump(out,open(W+"/faces.json","w"))
