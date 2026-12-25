"""Scene geometry (seen from the photographer's position each scene is pixel-identical to the photo) and the flight path."""
import numpy as np
HF=58.0; PW=1568.; F=PW/2/np.tan(np.radians(HF/2))
# yh horizon row; yf/z0 reference foot row and its distance; g stretches the far ground; yb row where ground meets the backdrop; z per object
SC={
"A":dict(yh=-150,yf=1035,z0=3.0,g=1.1,yb=None,zmax=60,z=dict(hero=3.0,opp=1.25),fog=(.16,30),panel=dict(px=(752,575),z=6.4,w=1.05,roll=-27,yaw=8,pitch=-9,to="D")),
"D":dict(yh=400,yf=975,z0=3.3,g=2.2,yb=596,zmax=45,z=dict(R1=2.85,C1=2.62,mid=3.3,L2=2.6,opp=2.65,L1=2.4,C0=2.45,ball=2.3),fog=(.09,45),panel=dict(px=(872,430),z=7.0,w=1.05,roll=-30,yaw=10,pitch=0,to="E")),
"E":dict(yh=250,yf=1650,z0=2.4,g=1.15,yb=690,zmax=40,z=dict(hero=2.4),fog=(.12,30),panel=dict(px=(1395,800),z=6.5,w=1.35,roll=-24,yaw=17,pitch=-7,to="B")),
"B":dict(yh=406,yf=815,z0=3.0,g=5.5,yb=768,zmax=40,z=dict(hero=3.0,ball=2.9,opp=1.45),fog=(.08,30),panel=dict(px=(806,235),z=5.35,w=.72,roll=-31,yaw=12,pitch=16,to="C")),
"C":dict(yh=348,yf=785,z0=3.0,g=2.0,yb=405,zmax=42,z=dict(far=20,hero=3.0,ball=2.75,opp=1.55),fog=(.16,40),panel=dict(px=(640,430),z=6.4,w=1.05,roll=-26,yaw=-14,pitch=0,to="F")),
"F":dict(yh=330,yf=872,z0=3.0,g=1.8,yb=640,zmax=42,z=dict(hero=3.0,ball=2.6),fog=(.16,40),panel=None)}
ORDER="ADEBCF"
SIZE={"A":(1568,1046),"B":(1567,1045),"C":(1565,1046),"D":(1570,1042),"E":(2000,1333),"F":(1565,1046)}
def ray(x,y,W,H): return np.array([(x-W/2)/F*PW/W,(y-H/2)/F*PW/W,1.0])
def zg(s,y):
    c=SC[s]; y=np.maximum(np.asarray(y,float),c["yh"]+1); r=(c["yf"]-c["yh"])/(y-c["yh"]); return np.minimum(c["z0"]*np.where(r>1,r**c["g"],r),c["zmax"])
def rot(yaw,pitch,roll):
    a,b,c=np.radians([yaw,pitch,roll]); Ry=np.array([[np.cos(a),0,np.sin(a)],[0,1,0],[-np.sin(a),0,np.cos(a)]]); Rx=np.array([[1,0,0],[0,np.cos(b),-np.sin(b)],[0,np.sin(b),np.cos(b)]]); Rz=np.array([[np.cos(c),-np.sin(c),0],[np.sin(c),np.cos(c),0],[0,0,1]])
    return Ry@Rx@Rz                                   # columns: right, down, forward
def panel(s):
    p=SC[s]["panel"]
    if not p: return None
    W,H=SIZE[s]; c=ray(*p["px"],W,H)*p["z"]; R=rot(p["yaw"],p["pitch"],p["roll"]); nW,nH=SIZE[p["to"]]
    return dict(c=c,R=R,w=p["w"],h=p["w"]*nH/nW,d=F/PW*p["w"],to=p["to"])
G={"A":(np.eye(3),np.zeros(3))}
for a in ORDER[:-1]:
    p=panel(a); R=p["R"]; t=p["c"]-R@np.array([0,0,p["d"]]); Rg,tg=G[a]; G[p["to"]]=(Rg@R,Rg@t+tg)
# t, scene, position, look-at (photo px, depth), roll.  "P" = look at the next photo.  Position None = the photographer's own spot.
KEYS=[
(0.0,"A",(.33,-.17,.80),(1000,330,3),4),
(0.9,"A",(.13,-.24,.98),(830,320,3),2),
(1.9,"A",(-.02,-.40,1.62),(790,300,3),-2),
(2.7,"A",(-.24,-.50,2.10),(760,290,3),-7),
(3.35,"A",(-.62,-.38,3.0),"P",-15),
(4.2,"D",None,None,0),
(5.1,"D",(.13,-.14,.72),(800,420,3),5),
(6.0,"D",(.12,-.44,1.45),(850,260,3.3),4),
(6.75,"D",(.04,-.62,2.02),(880,215,3.3),-4),
(7.4,"D",(-.32,-.56,3.0),"P",-14),
(8.2,"E",None,None,0),
(9.0,"E",(.09,-.16,.62),(1290,480,2.4),4),
(9.9,"E",(.16,-.36,1.18),(1265,370,2.4),2),
(10.6,"E",(-.06,-.36,1.62),(1240,400,2.4),-6),
(11.25,"E",(-.30,-.12,2.6),"P",-13),
(12.05,"B",None,None,0),
(12.8,"B",(.02,.06,.80),(765,470,3),6),
(13.6,"B",(-.05,-.04,1.50),(765,360,3),8),
(14.3,"B",(-.33,-.16,2.12),(760,330,3),-6),
(14.8,"B",(-.55,-.22,2.95),"P",-16),
(15.45,"C",None,None,0),
(16.3,"C",(-.06,-.22,.80),(790,380,3),5),
(17.2,"C",(-.12,-.44,1.55),(710,270,3),2),
(17.85,"C",(.05,-.46,1.92),(700,262,3),7),
(18.5,"C",(.50,-.42,2.85),"P",10),
(19.45,"F",None,None,0),
(20.2,"F",(-.06,.12,.72),(990,350,3),-6),
(21.0,"F",(.14,-.12,1.22),(1110,250,3),-3),
(22.2,"F",(.48,-.48,1.62),(1150,190,3),1),
(23.5,"F",(.62,-.66,1.90),(1158,160,3),0),
(24.8,"F",(.68,-.70,2.06),(1160,150,3),-1)]
def campath():
    from scipy.interpolate import PchipInterpolator,CubicHermiteSpline
    from scipy.spatial.transform import Rotation as Ro, RotationSpline
    T=[];P=[];Q=[]
    for t,s,p,lk,r in KEYS:
        W,H=SIZE[s]; Rg,tg=G[s]
        if p is None: p=np.zeros(3); R=np.eye(3)
        else:
            p=np.array(p,float); tgt=panel(s)["c"] if lk=="P" else ray(lk[0],lk[1],W,H)*lk[2]; f=tgt-p; f/=np.linalg.norm(f); x=np.cross([0,1,0],f); x/=np.linalg.norm(x); R=np.stack([x,np.cross(f,x),f],1)@rot(0,0,r)
        T.append(t);P.append(Rg@p+tg);Q.append(Rg@R)
    T=np.array(T);P=np.array(P); v=np.zeros_like(P)              # Catmull-Rom tangents, limited so the camera never overshoots a pass
    for i in range(1,len(T)-1):
        a=(P[i]-P[i-1])/(T[i]-T[i-1]); b=(P[i+1]-P[i])/(T[i+1]-T[i]); h0,h1=T[i]-T[i-1],T[i+1]-T[i]; m=(a*h1+b*h0)/(h0+h1); lim=2.0*min(np.linalg.norm(a),np.linalg.norm(b)); n=np.linalg.norm(m); v[i]=m*min(1,lim/max(n,1e-9))
    v[0]=(P[1]-P[0])/(T[1]-T[0])*.8
    return CubicHermiteSpline(T,P,v),RotationSpline(T,Ro.from_matrix(np.array(Q))),T[-1]
def local(s,P,R): Rg,tg=G[s]; return Rg.T@(P-tg),Rg.T@R
