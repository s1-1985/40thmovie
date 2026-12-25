import os; REF=os.environ.get("REFDIR","ref"); WK=os.environ.get("REFWORK","work")   # videos as REF/NAME.mp4, results in WK
import sys,subprocess,numpy as np
n,W,H=sys.argv[1],int(sys.argv[2]),int(sys.argv[3])
raw=subprocess.run(["ffmpeg","-v","error","-i",f"{REF}/{n}.mp4","-vf",f"scale={W}:{H}:flags=area","-f","rawvideo","-pix_fmt","bgr24","-"],capture_output=True).stdout
a=np.frombuffer(raw,np.uint8).reshape(-1,H,W,3); np.save(f"{WK}/{n}.npy",a); print(n,a.shape)
