import os; REF=os.environ.get("REFDIR","ref"); WK=os.environ.get("REFWORK","work")   # videos as REF/NAME.mp4, results in WK
import numpy as np,subprocess,librosa
from scipy.signal import find_peaks
END={"A":69.8,"B":43.0,"C":51.8}; rng=np.random.default_rng(0); sm=lambda x,n:np.convolve(x,np.ones(n)/n,"same")
CUT={"A":[13.733,18.633,33.6,43.2,55.6],"B":[29.05],"C":[7.133,15.133]}
import sys
for n in (sys.argv[1:] or "ABC"):
    y=np.frombuffer(subprocess.run(["ffmpeg","-v","error","-i",f"{REF}/{n}.mp4","-ac","1","-ar","22050","-f","f32le","-"],capture_output=True).stdout,np.float32)
    S=np.abs(librosa.stft(y,n_fft=2048,hop_length=512))**2; at=librosa.frames_to_time(np.arange(S.shape[1]),sr=22050,hop_length=512); fr=librosa.fft_frequencies(sr=22050,n_fft=2048)
    # noise floor per band = 30th percentile over neighbouring bins: tonal peaks (music) drop out, wind-like noise (whoosh) stays
    bands=[(150,300),(300,600),(600,1200),(1200,2400),(2400,4800)]; N=np.mean([10*np.log10(np.percentile(S[(fr>=a)&(fr<b)],30,axis=0)+1e-9) for a,b in bands],0); N=sm(N,9); Nd=N-np.array([np.median(N[max(0,i-130):i+130]) for i in range(len(N))])
    wk,_=find_peaks(Nd,prominence=3.0,distance=20); wt=at[wk]; wt=wt[(wt>.5)&(wt<END[n])]
    d=np.genfromtxt(f"{WK}/near_{n}.csv",delimiter=",",names=True); t=d["t"]; near=d["near"].copy()
    for c in CUT[n]: e=abs(t-c)<.07; near[e]=np.interp(t[e],t[~e],near[~e])
    ns=sm(near,7); pk,pr=find_peaks(ns,prominence=.10,distance=12); pt=t[pk]; pt=pt[(pt>.5)&(pt<END[n])]
    def hit(p,w,tol): return np.mean([np.min(abs(w-q))<=tol for q in p])
    print(n,"whoosh peaks",len(wt),np.round(wt,1)); print("  pass peaks",len(pt),[(round(float(q),1),round(float(ns[np.argmin(abs(t-q))]),2)) for q in pt])
    for tol in (.25,.4):
        h=hit(pt,wt,tol); null=[hit((pt+rng.uniform(1.5,END[n]-1.5))%END[n],wt,tol) for _ in range(5000)]; h2=hit(wt,pt,tol); null2=[hit((wt+rng.uniform(1.5,END[n]-1.5))%END[n],pt,tol) for _ in range(5000)]
        print("  passes with a whoosh within %.2fs: %.0f%% (chance %.0f%%, p=%.3f) | whooshes with a pass: %.0f%% (chance %.0f%%, p=%.3f)"%(tol,100*h,100*np.mean(null),np.mean(np.array(null)>=h),100*h2,100*np.mean(null2),np.mean(np.array(null2)>=h2)))
    dd=[min(wt-q,key=abs) for q in pt]; dd=[x for x in dd if abs(x)<.5]; print("  lag sound-minus-pass median %.2f"%np.median(dd) if dd else "")
    M=librosa.power_to_db(librosa.feature.melspectrogram(S=S,sr=22050,n_mels=64)); g=np.arange(1.2,END[n]-1.2,.05); nv=[np.abs(M[:,(at>=q+.05)&(at<q+1)].mean(1)-M[:,(at>=q-1)&(at<q-.05)].mean(1)).mean() for q in g]; nv=np.array(nv)
    for c in CUT[n]:
        if 1.2<c<END[n]-1.2:
            l=nv[abs(g-c)<=.15].max(); print("  sound change at cut %.2f: %.1f dB, percentile %.0f"%(c,l,100*(nv<l).mean()),end="")
    pk2,_=find_peaks(nv,prominence=1.2,distance=30); print("\n  biggest section changes",sorted([(round(float(g[i]),2),round(float(nv[i]),1)) for i in sorted(pk2,key=lambda i:-nv[i])[:8]]))
