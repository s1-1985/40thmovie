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
"F":dict(yh=330,yf=872,z0=3.0,g=1.8,yb=640,zmax=42,z=dict(hero=3.0,ball=2.6),fog=(.16,40),panel=dict(px=(1140,440),z=6.2,w=.95,roll=25,yaw=17,pitch=0,to="G")),
"G":dict(yh=243,yf=2372,z0=2.4,g=1.0,yb=338,zmax=45,z=dict(far=30,fball=29,pole2=4.3,hero=2.4,mate=3.3,pole=1.7),fog=(.10,45),panel=None)}
ORDER="ADEBCFG"
SIZE={"A":(1568,1046),"B":(1567,1045),"C":(1565,1046),"D":(1570,1042),"E":(2000,1333),"F":(1565,1046),"G":(2400,1600)}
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
(0.0,"A",(.33,-.17,1.03),(1020,330,3),6),
(0.7,"A",(.12,-.24,1.10),(830,320,3),2),
(1.55,"A",(-.02,-.40,1.55),(790,290,3),-2),
(2.25,"A",(-.22,-.50,1.98),(765,275,3),-7),
(2.9,"A",(-.62,-.38,3.0),"P",-15),
(3.7,"D",None,None,0),
(4.6,"D",(.13,-.14,.72),(800,420,3),5),
(5.5,"D",(.12,-.44,1.45),(850,260,3.3),4),
(6.2,"D",(.04,-.62,1.92),(880,200,3.3),-4),
(6.85,"D",(-.32,-.56,3.0),"P",-14),
(7.6,"E",None,None,0),
(8.4,"E",(.09,-.16,.62),(1290,480,2.4),4),
(9.25,"E",(.14,-.38,1.08),(1255,345,2.4),2),
(9.9,"E",(-.06,-.38,1.45),(1235,350,2.4),-6),
(10.5,"E",(-.30,-.12,2.6),"P",-13),
(11.25,"B",None,None,0),
(11.95,"B",(.345,-.19,1.20),(1150,350,3),7),
(12.4,"B",(.09,-.19,1.38),(830,330,3),8),
(13.1,"B",(-.13,-.24,1.86),(770,285,3),-2),
(13.75,"B",(-.55,-.22,2.95),"P",-16),
(14.4,"C",None,None,0),
(15.15,"C",(.305,-.25,1.33),(1072,310,3),-8),
(15.65,"C",(.05,-.34,1.46),(760,265,3),-4),
(16.4,"C",(.05,-.46,1.82),(705,245,3),6),
(17.05,"C",(.50,-.42,2.85),"P",10),
(17.9,"F",None,None,0),
(18.7,"F",(.10,.02,.78),(1010,330,3),-7),
(19.5,"F",(.42,-.36,1.42),(1130,170,3),-3),
(20.1,"F",(.50,-.52,1.76),(1135,120,3),5),
(20.75,"F",(.16,-.40,2.95),"P",14),
(21.6,"G",None,None,0),
(22.4,"G",(.20,-.02,.46),(1000,550,2.4),-6),
(23.2,"G",(.13,-.13,.80),(975,480,2.4),-3),
(24.1,"G",(.01,-.165,.98),(948,456,2.4),0),
(25.3,"G",(-.052,-.185,1.10),(937,450,2.4),1),
(26.4,"G",(-.0645,-.206,1.18),(932,448,2.4),0)]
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
