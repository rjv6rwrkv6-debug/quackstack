"""Models for this film: the crab barber, the fur, the thing under the fur, the barbershop."""
import os,sys,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
import meshes as q
from meshes import M,ID,ell,cap,smin,mc,join,move,box,lathe,sphere,norm,flat,MOUTH
KEEP=('ball','puff','crown','trunk','apple');W_=(255,255,255.)
for k in list(M):
    if k not in KEEP: del M[k]
# --- crab (blue, wide, with a barber's moustache). Local size: about 1 wide without the arms
BL=np.array([44,150,222.]);BD=np.array([28,112,190.]);BC=np.array([226,244,250.])
def cb(p):
    d=ell(p,(0,.37,0),(.40,.245,.27));d=smin(d,ell(p,(0,.47,-.02),(.30,.17,.21)),.06)
    for s in(-1,1): d=smin(d,cap(p,(s*.36,.42,.0),(s*.45,.50,-.02),.055,.018),.03)
    return d
def cbc(V,N):
    r=np.sqrt((V[:,0]/.30)**2+((V[:,1]-.22)/.13)**2);t=np.where(V[:,2]>0,np.clip((1-r)/.06,0,1),0)[:,None];C=BL*(1-t)+BC*t
    for x,y,rr in((-.19,.575,.045),(.21,.555,.055),(.02,.62,.05),(-.30,.47,.03),(.31,.45,.028)): h=(np.hypot(V[:,0]-x,(V[:,1]-y))<rr)[:,None]&(V[:,2:3]>-.1);C=np.where(h,BD,C)
    return C
M['crab']=mc(cb,(-.55,.05,-.36),(.55,.72,.36),.0105,cbc)
M['cleg']=mc(lambda p:smin(cap(p,(0,0,0),(.17,.05,0),.05,.042),cap(p,(.17,.05,0),(.25,-.19,0),.042,.014),.02),(-.08,-.24,-.08),(.32,.14,.08),.0085,BL)
M['seg']=mc(lambda p:cap(p,(0,0,0),(0,1,0),.16,.16),(-.2,-.2,-.2),(.2,1.2,.2),.035,BL)
def clawA(p):
    d=ell(p,(0,.14,0),(.125,.16,.085));f=smin(cap(p,(.05,.22,0),(.105,.36,0),.068,.055),cap(p,(.105,.36,0),(.015,.475,0),.055,.014),.03);return smin(d,f,.04)
cc=lambda V,N:np.where((V[:,1:2]>.405),BC,BL)
M['clawA']=mc(clawA,(-.17,-.06,-.12),(.20,.53,.12),.0085,cc)
M['clawB']=mc(lambda p:smin(cap(p,(0,0,0),(-.06,.13,0),.055,.045),cap(p,(-.06,.13,0),(.015,.245,0),.045,.012),.03),(-.14,-.08,-.08),(.09,.29,.08),.0075,lambda V,N:np.where(V[:,1:2]>.185,BC,BL))
M['segw']=mc(lambda p:cap(p,(0,0,0),(0,1,0),.16,.16),(-.2,-.2,-.2),(.2,1.2,.2),.035,(255,186,190))
M['stalk']=lathe([(.036,0),(.030,.5),(.034,1)],14,BL)
def mst(p):
    p=p*np.array([1,1,1.]);x=np.abs(p[:,0]);P=np.stack([x,p[:,1],p[:,2]],1);d=cap(P,(.02,0,.01),(.12,-.035,0),.045,.042);d=smin(d,cap(P,(.12,-.035,0),(.215,.01,-.03),.042,.026),.02);return smin(d,cap(P,(.215,.01,-.03),(.225,.085,-.035),.026,.008),.015)
M['must']=mc(mst,(-.28,-.10,-.10),(.28,.12,.08),.0065,W_)
def brd(p):
    d=smin(cap(p,(0,-.02,0),(0,-.24,.05),.15,.10),cap(p,(0,-.22,.05),(.05,-.52,.10),.10,.012),.05);
    for s in(-1,1): d=smin(d,cap(p,(s*.10,-.02,0),(s*.11,-.30,.05),.08,.012),.03)
    return np.maximum(d,np.abs(p[:,2]-.03)-.10)
M['beard']=mc(brd,(-.24,-.56,-.12),(.24,.16,.18),.009,W_)
M['blob']=sphere((0,0,0),1,W_,40,26)
def cone(a,b,r,C,n=8):
    a=np.array(a,float);b=np.array(b,float);d=norm(b-a);L=np.linalg.norm(b-a);v,t=lathe([(r,0),(r*.62,L*.45),(r*.08,L)],n,C);u=norm(np.cross(d,[.3,.2,.9]));w=np.cross(u,d);R=np.stack([u,d,w],1);v=v.copy();v[:,:3]=v[:,:3]@R.T+a
    for k in(3,6): v[:,k:k+3]=v[:,k:k+3]@R.T
    return v,t
# --- fur: one lock, along +y, bending to -z. Its light follows the whole coat, not the single lock
def lock():
    f=lambda p:smin(smin(cap(p,(0,.0,0),(0,.42,-.03),.26,.20),cap(p,(0,.42,-.03),(0,1.,-.24),.20,.012),.06),smin(cap(p,(.08,.1,0),(.24,.70,-.10),.16,.010),cap(p,(-.08,.1,0),(-.23,.62,-.08),.16,.010),.03),.03)
    v,t=mc(f,(-.42,-.3,-.45),(.42,1.1,.32),.066,lambda V,N:W_*(.74+.26*np.clip(V[:,1:2]/.8,0,1)));v=v.copy();n=v[:,3:6]*.55+np.array([0,.8,0]);v[:,3:6]=norm(n);return v,t
M['lock']=lock()
# coat body with a room inside it: unit is the radius of the body
FU=np.array([255,132,40.]);FD=np.array([214,92,30.])
RX,RY,RZ=.33,.43,-.10   # half width and height of the hole, depth where it ends
def coreh(p):
    d=np.linalg.norm(p,axis=1)-1;b=np.stack([np.abs(p[:,0])-RX,np.abs(p[:,1]+.06)-RY,-(p[:,2]-RZ)],1).max(1);return np.maximum(d,-b)
def corec(V,N):
    r=np.linalg.norm(V,axis=1);s=np.sin(V[:,0]*31+np.sin(V[:,1]*17))+np.sin(V[:,1]*27+V[:,2]*21);C=np.where((s>1.15)[:,None],FD,FD*1.10);st=(np.sin(V[:,0]*48)>0)|(V[:,2]>.8*0+.5);P=np.where((np.sin(V[:,0]*44+V[:,2]*44)>0)[:,None],np.array([255,214,120.]),np.array([250,190,92.]));P=np.where((V[:,1]<-.06-RY+.03)[:,None],np.array([150,92,60.]),P);return np.where((r<.975)[:,None],P,np.clip(C,0,255))
M['coreh']=mc(coreh,(-1.05,)*3,(1.05,)*3,.0165,corec);M['core']=mc(lambda p:np.linalg.norm(p,axis=1)-1,(-1.08,)*3,(1.08,)*3,.06,FD)
# door: origin at the hinge (left edge, centre height), panel 1 x 1.3
DW,DH=.62,.82
M['dfr']=join(box((-DW/2-.035,0,0),(.07,DH+.14,.16),(255,246,226)),box((DW/2+.035,0,0),(.07,DH+.14,.16),(255,246,226)),box((0,DH/2+.035,0),(DW+.14,.07,.16),(255,246,226)),box((0,-DH/2-.03,.02),(DW+.14,.06,.22),(186,120,72)))
M['door']=join(box((DW/2,0,0),(DW,DH,.05),(44,178,140)),*[box((DW/2+x*.14,y,.022),(.20,h,.03),(66,204,162)) for x in(-1,1) for y,h in((.20,.30),(-.19,.32))],sphere((DW-.07,-.01,.055),(.032,.032,.032),(255,214,72),14,10))
M['plate']=join(box((0,0,0),(.05,.05,.05),(255,214,72)))
# --- what is under the fur
PK=np.array([255,186,190.]);PL=np.array([255,220,214.])
def crit(p):
    d=ell(p,(0,.30,0),(.235,.27,.205));d=smin(d,ell(p,(0,.50,.01),(.215,.19,.195)),.08)
    for s in(-1,1): d=smin(d,cap(p,(s*.10,.09,.04),(s*.115,.035,.10),.07,.055),.03);d=smin(d,cap(p,(s*.19,.62,-.01),(s*.27,.71,-.02),.055,.035),.03)
    return d
def critc(V,N):
    r=np.sqrt((V[:,0]/.15)**2+((V[:,1]-.27)/.17)**2);t=np.where(V[:,2]>.02,np.clip((1-r)/.08,0,1),0)[:,None];return PK*(1-t)+PL*t
M['crit']=mc(crit,(-.36,-.05,-.27),(.36,.80,.27),.0085,critc)
# --- the shop
WZ=-3.4;P=[];TC=[(150,222,206),(160,230,214),(142,214,199)];g=np.random.default_rng(2)
P.append(box((0,3.6,WZ-.12),(16,9,.2),(118,190,176)))
for j in range(15):
    for i in range(-12,13): P.append(box((i*.46+(.23 if j%2 else 0),.46+j*.46,WZ),(.435,.435,.05),TC[g.integers(3)]))
P+=[box((0,.16,WZ+.08),(16,.36,.14),(250,240,220))]
M['wall']=join(*P);P=[]
for j in range(13):
    for i in range(-10,10): P.append(box((i*.62+.31,-.05,WZ+.31+j*.62),(.605,.1,.605),(250,240,222) if (i+j)%2 else (74,92,128)))
P.append(box((0,-.09,.6),(14,.1,9),(60,66,96)));M['floor']=join(*P)
def mirror():
    a=sphere((0,0,0),(1.05,1.05,.05),(196,236,250),48,14);r=mc(lambda p:np.sqrt((np.hypot(p[:,0],p[:,1])-1.06)**2+p[:,2]**2)-.075,(-1.2,-1.2,-.12),(1.2,1.2,.12),.035,(255,196,60))
    s=[flat([[x-.09,-.75,.055],[x+.09,-.75,.055],[x+.55,.75,.055],[x+.37,.75,.055]],[[0,1,2,3]],(236,250,255)) for x in(-.45,-.12)];return join(a,r,*s)
M['mirror']=mirror()
def pole():
    n=150;m=170;a=np.arange(n)/n*2*np.pi;h=np.linspace(-.75,.75,m*2);v,t=lathe([(.17,y) for y in h],n,(255,255,255));v=v.copy();f=((np.arctan2(v[:,2],v[:,0])/(2*np.pi)*2+v[:,1]*1.35)%1);v[:,9:12]=np.where((f<.27)[:,None],np.array([240,66,70.]),np.where(((f>.5)&(f<.77))[:,None],np.array([50,110,220.]),np.array([255,255,255.])));return v,t
M['pole']=pole();M['pcap']=join(*[move(lathe([(.001,0),(.22,0),(.23,.05),(.20,.12),(.12,.20),(.001,.23)],26,(232,238,248)),(0,.75,0),(1,1,1)),move(lathe([(.001,0),(.22,0),(.23,.05),(.20,.12),(.12,.20),(.001,.23)],26,(232,238,248)),(0,-.75,0),rx=np.pi)])
P=[box((0,0,.2),(1.5,.08,.42),(214,140,82))]
for x,c,h,r in((-.55,(240,96,120),.42,.10),(-.25,(255,206,70),.30,.12),(.08,(110,120,230),.46,.09),(.42,(84,200,140),.34,.12)): P+=[move(lathe([(.001,0),(r,0),(r,h*.62),(r*.4,h*.78),(r*.4,h),(.001,h)],18,c),(x,.04,.2)),move(lathe([(.001,0),(r*.5,0),(r*.5,.07),(.001,.07)],14,(255,250,240)),(x,.04+h,.2))]
M['shelf']=join(*P)
rb=lambda p,c,s,r:(lambda e:np.linalg.norm(np.maximum(e,0),axis=1)+np.minimum(e.max(1),0)-r)(np.abs(p-np.array(c))-np.array(s)+r)
RC=(206,46,70.)
M['seat']=mc(lambda p:rb(p,(0,.60,.05),(.78,.15,.66),.12),(-.9,.4,-.75),(.9,.8,.85),.034,RC)
M['sback']=join(mc(lambda p:rb(p,(0,1.42,-.66),(.70,.80,.13),.12),(-.8,.55,-.85),(.8,2.3,-.45),.034,RC),mc(lambda p:rb(p,(0,2.40,-.66),(.36,.17,.12),.11),(-.45,2.15,-.85),(.45,2.65,-.45),.03,(232,72,92.)))
CH=(222,230,244)
M['chrome']=join(lathe([(.001,0),(.62,0),(.64,.05),(.55,.10),(.18,.15),(.13,.24),(.13,.46),(.001,.46)],36,CH),*[box((s*.86,.78,.02),(.10,.08,1.2),CH) for s in(-1,1)],*[box((s*.86,.95,.05),(.20,.10,.95),(74,60,78)) for s in(-1,1)],box((0,.24,.92),(.95,.06,.34),CH),box((-.3,.36,.80),(.07,.30,.07),CH),box((.3,.36,.80),(.07,.30,.07),CH))
M['cone']=join(box((0,.025,0),(.52,.05,.52),(255,112,30)),lathe([(.20,.05),(.155,.20),(.150,.20),(.105,.38),(.100,.38),(.045,.60),(.001,.61)],28,(255,112,30)),lathe([(.158,.205),(.107,.375)],28,(255,255,255)))
M['tooth']=cone((0,0,0),(0,1,0),.32,(255,252,240),10);M['foot']=mc(lambda p:np.maximum(ell(p,(0,.0,.10),(.16,.13,.24)),-p[:,1]-.05),(-.2,-.08,-.2),(.2,.16,.38),.013,PK)
M['lamp']=sphere((0,0,0),(1,1,1),(255,240,170),16,10)
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<256
