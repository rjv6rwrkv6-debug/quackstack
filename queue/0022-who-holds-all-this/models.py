"""Models for this film: a mouse, a cat, a polar bear, an elephant, a whale, a bucket and a bee. All built from formulas, feet at y=0, facing +z."""
import os,sys,glob,math,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
from meshes import M,ID,ell,cap,smin,mc,join,move,box,lathe,sphere,norm,rotx,roty,rotz
FONT=(glob.glob('/usr/share/fonts/**/ArchivoBlack-Regular.ttf',recursive=True)+['/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'])[0]
W_=np.array([255,255,255.]);A=lambda *c:np.array(c,float);pi=math.pi
st=lambda a,b,x:(lambda u:u*u*(3-2*u))(np.clip((x-a)/(b-a),0,1))
mixc=lambda a,b,t:a*(1-np.reshape(t,(-1,1)))+b*np.reshape(t,(-1,1))
def surf(f,V,z0):   # the z at which a line along z leaves the body
    V=np.asarray(V,float);lo=np.zeros(len(V));hi=np.full(len(V),float(z0))
    for _ in range(26): m=(lo+hi)/2;q=f(np.c_[V,m])<0;lo=np.where(q,m,lo);hi=np.where(q,hi,m)
    return lo
def decal(f,cy,curve,col,z0,off=.008,nr=36,na=140,ink=(52,14,40),edge=.86):
    a=np.linspace(0,2*pi,na,endpoint=False);C=np.array([curve(x) for x in a]);V=[];K=[]
    for r in np.linspace(0,1,nr):
        for i in range(na): x,y=C[i]*r;V.append((x,cy+y));K.append(ink if r>edge else col(x,y))
    V=np.array(V);P=np.c_[V,surf(f,V,z0)+off];T=[]
    for i in range(nr-1):
        for j in range(na): a0=i*na+j;a1=i*na+(j+1)%na;T+=[[a0,a0+na,a1+na],[a0,a1+na,a1]]
    N=np.tile(A(0,0,1),(len(P),1));return np.concatenate([P,N,N,np.array(K,float)],1).astype(np.float32),np.array(T,np.int32)
DK=(110,18,44);TG=(255,120,138);TT=(255,252,240)
def teeth(w,h,n):   # clenched teeth, a rounded box
    c=lambda a:(w*np.sign(math.cos(a))*abs(math.cos(a))**.6,h*np.sign(math.sin(a))*abs(math.sin(a))**.7)
    def k(x,y): g=abs(((x/w*n+.5)%1)-.5);return (70,24,52) if g<.055 or abs(y+.012*math.sin(x/w*9))<h*.10 else TT
    return c,k
def hole(w,h,tongue=.35):
    return (lambda a:(w*math.cos(a)*(1-.10*math.sin(a)),h*math.sin(a))),(lambda x,y:TG if (x/w/.75)**2+((y+h)/h/(.35+tongue))**2<1 else DK)
def tubemesh(P,r,col,seg=18):
    P=np.asarray(P,float);n=len(P);r=np.broadcast_to(np.asarray(r,float),(n,));t=norm(np.gradient(P,axis=0));u=np.zeros_like(P);v0=np.array([.03,.4,.9])
    for i in range(n): v0=v0-t[i]*(v0@t[i]);v0=v0/(np.linalg.norm(v0)+1e-9);u[i]=v0
    w=np.cross(t,u);a=np.linspace(0,2*np.pi,seg,endpoint=False);N=np.cos(a)[None,:,None]*u[:,None]+np.sin(a)[None,:,None]*w[:,None];V=(P[:,None]+N*r[:,None,None]).reshape(-1,3);N=N.reshape(-1,3);col=np.array(col,float);K=col.reshape(-1,3) if col.ndim==3 else np.repeat(col,seg,0) if col.ndim==2 else np.tile(col,(n*seg,1))
    i=np.arange(n-1)[:,None]*seg;j=np.arange(seg)[None];k=(j+1)%seg;a0=(i+j).ravel();a1=(i+k).ravel();T=np.concatenate([np.stack([a0,a1,a1+seg],1),np.stack([a0,a1+seg,a0+seg],1)])
    b=len(V);V=np.concatenate([V,P[:1],P[-1:]]);N=np.concatenate([N,-t[:1],t[-1:]]);K=np.concatenate([K,K[:1],K[-1:]]);jj=np.arange(seg);kk=(jj+1)%seg
    T=np.concatenate([T,np.stack([np.full(seg,b),kk,jj],1),np.stack([np.full(seg,b+1),(n-1)*seg+jj,(n-1)*seg+kk],1)]);return np.concatenate([V,N,N,K],1).astype(np.float32),T.astype(np.int32)
def cone(a,b,r,C=(255,253,240),n=12):
    a=A(*a);b=A(*b);d=norm(b-a);L=np.linalg.norm(b-a);v,t=lathe([(r,0),(r*.88,L*.3),(r*.58,L*.65),(r*.05,L)],n,C);u=norm(np.cross(d,[.3,.2,.9]));w=np.cross(u,d);R=np.stack([u,d,w],1);v=v.copy();v[:,:3]=v[:,:3]@R.T+a
    for k in(3,6): v[:,k:k+3]=v[:,k:k+3]@R.T
    return v,t
for k in list(M):
    if k not in('ball','puff'): del M[k]
M['blob']=sphere((0,0,0),1,W_,40,26)
M['lid']=mc(lambda p:np.maximum(np.linalg.norm(p,axis=1)-1.06,-p[:,1]),(-1.2,-.1,-1.2),(1.2,1.2,1.2),.07,W_)
# ---- the mouse, about 1.1 high without ears
MB=A(120,205,255);MP=A(255,150,175);ML=A(226,246,255)
def mhead(p): return smin(ell(p,(0,0,0),(.35,.31,.30)),ell(p,(0,-.09,.20),(.21,.15,.20)),.09)
M['mhead']=mc(mhead,(-.5,-.45,-.45),(.5,.45,.55),.016,lambda V,N:mixc(np.tile(MB,(len(V),1)),ML,st(.24,.17,np.hypot(V[:,0],(V[:,1]+.12)*1.2))*(V[:,2]>.1)))
M['mear']=mc(lambda p:np.maximum(ell(p,(0,.25,0),(.31,.32,.09)),-ell(p,(0,.25,.10),(.23,.24,.06))),(-.4,-.15,-.15),(.4,.65,.15),.016,lambda V,N:mixc(np.tile(MB,(len(V),1)),MP,(V[:,2]>.0)*st(.255,.235,np.hypot(V[:,0],V[:,1]-.25))))
M['mbody']=mc(lambda p:smin(ell(p,(0,.36,0),(.25,.27,.23)),ell(p,(0,.56,0),(.16,.20,.15)),.08),(-.35,.0,-.35),(.35,.85,.35),.016,lambda V,N:mixc(np.tile(MB,(len(V),1)),ML,st(.19,.13,np.hypot(V[:,0],(V[:,1]-.36)*.8))*(V[:,2]>0)))
M['mfoot']=mc(lambda p:smin(ell(p,(0,.05,.07),(.11,.06,.17)),ell(p,(0,.07,-.02),(.08,.07,.08)),.04),(-.18,-.06,-.18),(.18,.2,.32),.014,MP)
M['mnose']=sphere((0,0,0),(.062,.05,.05),(255,90,130),16,12)
for n,(c,k,y) in dict(mscr=(*hole(.155,.125,.3),-.17),mo=(*hole(.055,.06),-.19)).items(): M[n]=decal(mhead,y,c,k,.7,.006)
# ---- the cat: dark violet, yellow eyes. Head with a real mouth in NC steps
CV=A(92,54,160);CL=A(214,176,250);NC=6
def mouthc(o): return -.30-.10*o,.40+.12*o,.03+.40*o
def chead(o):
    def f(p):
        d=smin(ell(p,(0,.05,-.05),(.92,.76,.76)),ell(p,(0,-.24-.12*o,.30),(.60+.05*o,.36+.18*o,.52)),.16)
        for g in(-1,1): d=smin(d,ell(p,(g*.72,-.18,.05),(.30,.30,.36)),.12)
        for g in(-1,1): d=smin(d,np.maximum(cap(p*A(1,1,1.5),(g*.55,.48,-.05),(g*.80,1.13,-.05),.34,.03),-ell(p,(g*.70,.80,.19),(.15,.30,.12))),.05)
        return d
    return f
def cat(o):
    f=chead(o);cy,a,b=mouthc(o);g=lambda p:ell(p,(0,cy,.85),(a,b,.95))
    def col(V,N):
        C=np.tile(CV,(len(V),1));C=mixc(C,CL,st(.50,.40,np.hypot(V[:,0]/1.15,(V[:,1]+.30+.1*o)/(.9+.3*o)))*st(.2,.35,V[:,2]))
        C=mixc(C,A(60,30,112),(np.abs(V[:,0])<.36)*(V[:,1]>.38)*(np.sin(V[:,0]*24+1.57)>.45)*(V[:,2]>-.2));C=mixc(C,A(255,140,180),sum(st(1.12,1.02,np.linalg.norm((V-A(q*.70,.80,.19))/A(.15,.30,.12),axis=1)) for q in(-1,1)))
        return mixc(C,mixc(np.tile(A(205,30,76),(len(V),1)),A(60,4,40),st(.66,.10,V[:,2])),st(.05,.02,g(V))*(V[:,2]>-.05)*(o>.02))
    return mc(lambda p:-smin(-f(p),g(p),.05) if o>.02 else f(p),(-1.2,-1.1,-1.),(1.2,1.35,1.1),.034,col)
for i in range(NC): M['ct%d'%i]=cat(i/(NC-1.))
for i in range(NC):
    o=i/(NC-1.);cy,a,b=mouthc(o);q=[]
    if o>.1:
        zf=lambda x,y:float(surf(chead(o),[(x,y)],2)[0])-.09
        for g in(-1,1):
            for x,l,r in((.26,.34,.085),(.12,.13,.05),(.02,.10,.04)):
                y=cy+b*math.sqrt(1-(x/a)**2)+.02;q.append(cone((g*x,y,zf(g*x,y+.03)),(g*x,y-min(l,b*1.5),zf(g*x,y+.03)+.03),r))
            for x,l,r in((.24,.22,.07),(.10,.10,.045)):
                y=cy-b*math.sqrt(1-(x/a)**2)-.02;q.append(cone((g*x,y,zf(g*x,y-.03)),(g*x,y+min(l,b),zf(g*x,y-.03)+.02),r))
        M['cf%d'%i]=join(*q)
M['ctong']=mc(lambda p:ell(p,(0,0,0),(.27,.10,.42)),(-.35,-.2,-.5),(.35,.2,.5),.024,A(255,110,140))
M['cbody']=mc(lambda p:smin(ell(p,(0,.62,-.12),(.62,.62,.52)),ell(p,(0,1.12,0),(.44,.46,.40)),.2),(-.8,-.1,-.8),(.8,1.75,.6),.034,lambda V,N:mixc(np.tile(CV,(len(V),1)),CL,st(.36,.26,np.hypot(V[:,0],(V[:,1]-.95)*.6))*(V[:,2]>0)))
M['cpaw']=join(mc(lambda p:np.minimum.reduce([smin(ell(p,(0,.09,0),(.20,.14,.20)),ell(p,(x,.08,.17),(.085,.10,.11)),.04) for x in(-.12,0,.12)]),(-.3,-.1,-.3),(.3,.3,.36),.02,CL))
M['claw']=join(*[cone((x,.06,.24),(x,-.22,.30),.035,(255,250,230),8) for x in(-.12,0,.12)])
# ---- the polar bear
BW=A(250,252,255);BB=A(190,214,240)
def bhead(p):
    d=smin(ell(p,(0,0,0),(.86,.72,.66)),ell(p,(0,-.20,.42),(.46,.33,.44)),.16)
    for g in(-1,1): d=smin(d,np.maximum(ell(p,(g*.66,.52,-.05),(.25,.25,.16)),-ell(p,(g*.66,.52,.12),(.15,.15,.10))),.06)
    return d
M['bhead']=mc(bhead,(-1.05,-.85,-.8),(1.05,.9,1.0),.032,lambda V,N:mixc(mixc(np.tile(BW,(len(V),1)),A(255,170,190),sum(st(1.1,1.,np.linalg.norm((V-A(q*.66,.52,.12))/A(.15,.15,.10),axis=1)) for q in(-1,1))),A(40,34,60),st(1.08,1.,np.linalg.norm((V-A(0,-.04,.82))/A(.19,.12,.13),axis=1))))
M['bbody']=mc(lambda p:smin(ell(p,(0,1.05,0),(1.05,.95,.85)),ell(p,(0,1.75,0),(.80,.62,.66)),.25),(-1.2,-.05,-1.),(1.2,2.5,1.),.045,lambda V,N:mixc(np.tile(BW,(len(V),1)),BB,st(.72,.58,np.hypot(V[:,0],(V[:,1]-1.05)*.95))*(V[:,2]>0)))
M['bfoot']=mc(lambda p:np.minimum.reduce([smin(ell(p,(0,.14,0),(.36,.20,.36)),ell(p,(x,.13,.30),(.12,.13,.14)),.05) for x in(-.2,0,.2)]),(-.5,-.12,-.5),(.5,.45,.55),.032,BW)
M['bhand']=mc(lambda p:np.minimum.reduce([smin(ell(p,(0,.0,0),(.26,.24,.20)),ell(p,(x,.20,.05),(.09,.12,.10)),.05) for x in(-.16,0,.16)]),(-.4,-.35,-.35),(.4,.45,.35),.028,BW)
M['bteeth']=decal(bhead,-.36,*teeth(.30,.115,4),1.3,.01,edge=.84)
M['bo']=decal(bhead,-.38,*hole(.10,.09),1.3,.01)
def frizz(n,r0,r1,s,seed=3):
    g=np.random.default_rng(seed);q=[]
    for i in range(n):
        d=norm(g.normal(size=3)*A(1,.8,.35)+A(0,.35,0));q.append(cone(d*r0,d*(r1*g.uniform(.8,1.2)),s,(255,255,255),7))
    return join(*q)
M['frizz']=frizz(70,.5,1.06,.10);M['frizzb']=frizz(80,.7,1.28,.11,5)
# ---- the elephant, hot pink, on one foot
EP=A(255,120,176);EL=A(255,176,206);ED=A(214,70,138)
def ehead(p): return smin(smin(ell(p,(0,.08,0),(.98,.92,.80)),ell(p,(0,-.30,.36),(.62,.46,.44)),.2),ell(p,(0,-.12,.74),(.34,.32,.26)),.12)
M['ehead']=mc(ehead,(-1.15,-1.,-1.),(1.15,1.15,1.15),.042,EP)
def ear(p):
    b=p[:,2]-.18*(p[:,0]-.2)**2+.10*np.sin(p[:,1]*3);q=np.c_[p[:,0],p[:,1],b];return smin(ell(q,(.85,.15,0),(.86,.98,.11)),ell(q,(.70,-.55,0),(.50,.62,.10)),.15)
M['ear']=mc(ear,(-.15,-1.35,-.4),(1.85,1.3,.7),.042,lambda V,N:mixc(np.tile(EP,(len(V),1)),A(255,196,150),st(.12,.24,-np.maximum(np.hypot((V[:,0]-.85)/.86,(V[:,1]-.05)/1.08)-1,-9)*.9)*(N[:,2]>.2)))
M['ebody']=mc(lambda p:smin(ell(p,(0,1.95,0),(1.30,1.22,1.05)),ell(p,(0,2.75,0),(.95,.70,.8)),.3),(-1.5,.6,-1.3),(1.5,3.6,1.3),.055,lambda V,N:mixc(np.tile(EP,(len(V),1)),EL,st(.95,.80,np.hypot(V[:,0],(V[:,1]-1.95)*.95))*(V[:,2]>0)))
def efoot(p): return np.maximum(smin(ell(p,(0,.30,0),(.52,.42,.54)),cap(p,(0,.4,0),(0,.9,0),.42,.40),.1),-p[:,1])
M['efoot']=join(mc(efoot,(-.65,-.06,-.65),(.65,1.4,.65),.04,EP),*[sphere((x,.10,.44-abs(x)*.35),(.15,.13,.12),(255,240,214),14,10) for x in(-.30,0,.30)])
M['tusk']=cone((0,0,0),(0,-.42,.42),.13,(255,250,226),14)
M['eo']=decal(ehead,-.66,*hole(.17,.11),1.3,.02)
# ---- the whale, upright, belly to the front, tail down. Nose at y=8
WN=A(44,70,190);WB=A(236,244,255)
_wy=np.array([.0,.6,1.2,2.2,3.4,4.6,5.6,6.4,7.1,7.6,7.9,8.02]);_wr=np.array([.24,.30,.42,.80,1.28,1.66,1.82,1.80,1.56,1.14,.66,.05])
from scipy.interpolate import PchipInterpolator
wr=PchipInterpolator(_wy,_wr)
MY=6.35
mline=lambda x:MY-.50*np.clip(np.abs(x)/1.5,0,1)**2+.05
def whale():
    y=np.concatenate([np.linspace(0,5.5,90),np.linspace(5.52,6.5,90),np.linspace(6.53,8.015,60)]);v,t=lathe([(float(wr(a)),a) for a in y],220,W_);v[:,2]*=.88
    X,Y,Z=v[:,0],v[:,1],v[:,2];an=np.arctan2(Z/.88,X);r=np.hypot(X,Z/.88);front=np.sin(an)
    be=st(-.02,.02,front-.30-.12*np.sin(Y*1.1)-.9*np.clip(1.6-Y,0,1)*.3)*(Y<mline(X))*(Y>1.0);C=mixc(np.tile(WN,(len(v),1)),WB,be)
    gr=be*(np.sin(an*34)>.62)*(Y<mline(X)-.34)*(Y>2.3);C=mixc(C,A(150,176,232),gr);C=mixc(C,A(40,20,64),(np.abs(Y-mline(X))<.045)*(front>.12)*1.)
    g=np.random.default_rng(2)
    for _ in range(26): a=g.uniform(pi*1.02,pi*2-.02) if g.random()<.4 else g.choice([.05,.15,pi-.05,pi-.18]);yy=g.uniform(2.4,7.6);C=mixc(C,A(86,120,232),(np.hypot((an-a+pi)%(2*pi)-pi,(Y-yy)*.8)<g.uniform(.05,.13))*(1-be)*.8)
    v[:,9:12]=C;return v,t
M['whale']=whale()
M['fin']=mc(lambda p:smin(cap(p*A(1,1,1.9),(0,0,0),(1.0,-.55,0),.34,.36),cap(p*A(1,1,1.9),(1.0,-.55,0),(1.75,-1.25,0),.34,.10),.15),(-.45,-1.6,-.35),(2.0,.5,.35),.05,WN)
M['fluke']=join(*[mc(lambda p,g=g:smin(cap(p*A(1,1,1.8),(0,0,0),(g*.75,.42,0),.28,.30),cap(p*A(1,1,1.8),(g*.75,.42,0),(g*1.42,.98,0),.28,.06),.12),(-1.7,-.4,-.3),(1.7,1.2,.3),.045,WN) for g in(-1,1)])
# ---- the bucket, rim at y=0
RD=A(255,64,66)
def bk(p): return RD if not(-.62<p[1]<-.40) else W_
M['bucket']=lathe([(.001,-1.15),(.70,-1.15),(.745,-1.),(.80,-.8),(.843,-.63),(.848,-.61),(.905,-.41),(.91,-.39),(.98,-.1),(1.0,-.05),(1.07,-.05),(1.09,0),(1.06,.05),(.99,.05),(.96,-.02),(.001,-.02)],44,lambda p:(110,214,255) if p[1]==-.02 else (214,30,50) if p[0]>1.0 else tuple(bk(p)))
M['ringk']=mc(lambda p:np.sqrt((np.hypot(p[:,0],p[:,1])-.17)**2+p[:,2]**2)-.05,(-.3,-.3,-.1),(.3,.3,.1),.018,A(226,232,246))
M['knot']=mc(lambda p:np.minimum(ell(p,(0,0,0),(.20,.16,.18)),smin(ell(p,(.09,.09,0),(.13,.10,.15)),ell(p,(-.09,-.09,0),(.13,.10,.15)),.02)),(-.3,-.3,-.3),(.3,.3,.3),.022,A(255,206,84))
# ---- a bee
M['bee']=mc(lambda p:ell(p,(0,0,0),(.17,.15,.22)),(-.25,-.25,-.3),(.25,.25,.3),.014,lambda V,N:mixc(np.tile(A(255,206,30),(len(V),1)),A(40,26,50),(np.sin(V[:,2]*30+.5)>.35)*(V[:,2]<.08)*1.))
M['bwing']=sphere((.0,.16,0),(.10,.17,.02),(226,246,255),16,12)
# ---- bones, seen when the lightning hits
def skull(p):
    d=smin(ell(p,(0,.10,0),(.62,.55,.5)),ell(p,(0,-.36,.05),(.36,.26,.4)),.12)
    for g in(-1,1): d=np.maximum(d,-ell(p,(g*.24,.05,.45),(.17,.18,.4)))
    return np.maximum(d,-ell(p,(0,-.20,.5),(.07,.09,.3)))
M['skull']=mc(skull,(-.75,-.75,-.6),(.75,.75,.6),.03,lambda V,N:mixc(np.tile(W_,(len(V),1)),A(30,20,60),(V[:,2]<.30)*(np.hypot(np.abs(V[:,0])-.24,V[:,1]-.05)<.2)+(np.abs(V[:,1]+.42)<.02)*1.+(np.abs(V[:,1]+.42)<.10)*(np.sin(V[:,0]*44)>.85)))
NT=70
for i in range(NT): M['tube%d'%i]=tubemesh([[0,0,0],[0,.5,0],[0,1,0]],1,W_)
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<256
if __name__=='__main__':
    for k,(v,t) in M.items():
        if k[:4]!='tube': print(k,len(v),len(t),end=' | ')
