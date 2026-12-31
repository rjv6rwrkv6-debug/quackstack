"""Models for this film: a white hen, three eggs that come apart along a zigzag, a nest, and what is inside: a red dinosaur, a spider with eight eyes, a yeti with one.
Every egg is 2.4 high and 1 wide in its own units and stands on y=0. Creatures sit in the lower half of their shell, facing +z."""
import os,sys,glob,math,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
from meshes import M,ID,ell,cap,smin,mc,join,move,box,lathe,sphere,norm,rotx,roty,rotz,fix
FONT=(glob.glob('/usr/share/fonts/**/ArchivoBlack-Regular.ttf',recursive=True)+['/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'])[0]
W_=np.array([255,255,255.]);A=lambda *c:np.array(c,float);pi=math.pi
st=lambda a,b,x:(lambda u:u*u*(3-2*u))(np.clip((x-a)/(b-a),0,1))
mixc=lambda a,b,t:a*(1-np.reshape(t,(-1,1)))+b*np.reshape(t,(-1,1))
def surf(f,V,z0):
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
def tubemesh(P,r,col,seg=16):
    P=np.asarray(P,float);n=len(P);r=np.broadcast_to(np.asarray(r,float),(n,));t=norm(np.gradient(P,axis=0));u=np.zeros_like(P);v0=np.array([.03,.4,.9])
    for i in range(n): v0=v0-t[i]*(v0@t[i]);v0=v0/(np.linalg.norm(v0)+1e-9);u[i]=v0
    w=np.cross(t,u);a=np.linspace(0,2*np.pi,seg,endpoint=False);N=np.cos(a)[None,:,None]*u[:,None]+np.sin(a)[None,:,None]*w[:,None];V=(P[:,None]+N*r[:,None,None]).reshape(-1,3);N=N.reshape(-1,3);col=np.array(col,float);K=np.repeat(col,seg,0) if col.ndim==2 else np.tile(col,(n*seg,1))
    i=np.arange(n-1)[:,None]*seg;j=np.arange(seg)[None];k=(j+1)%seg;a0=(i+j).ravel();a1=(i+k).ravel();T=np.concatenate([np.stack([a0,a1,a1+seg],1),np.stack([a0,a1+seg,a0+seg],1)])
    b=len(V);V=np.concatenate([V,P[:1],P[-1:]]);N=np.concatenate([N,-t[:1],t[-1:]]);K=np.concatenate([K,K[:1],K[-1:]]);jj=np.arange(seg);kk=(jj+1)%seg
    T=np.concatenate([T,np.stack([np.full(seg,b),kk,jj],1),np.stack([np.full(seg,b+1),(n-1)*seg+jj,(n-1)*seg+kk],1)]);return np.concatenate([V,N,N,K],1).astype(np.float32),T.astype(np.int32)
def cone(a,b,r,C=(255,253,240),n=12):
    a=A(*a);b=A(*b);d=norm(b-a);L=np.linalg.norm(b-a);v,t=lathe([(r,0),(r*.88,L*.3),(r*.58,L*.65),(r*.05,L)],n,C);u=norm(np.cross(d,[.3,.2,.9]));w=np.cross(u,d);R=np.stack([u,d,w],1);v=v.copy();v[:,:3]=v[:,:3]@R.T+a
    for k in(3,6): v[:,k:k+3]=v[:,k:k+3]@R.T
    return v,t
for k in list(M):
    if k not in('ball','puff'): del M[k]
M['blob']=sphere((0,0,0),1,W_,40,26);M['box']=box((0,0,0),(1,1,1),W_)
M['lid']=mc(lambda p:np.maximum(np.linalg.norm(p,axis=1)-1.06,-p[:,1]),(-1.2,-.1,-1.2),(1.2,1.2,1.2),.07,W_)
M['heart']=mc(lambda p:np.minimum(cap(p,(-.30,.28,0),(0,-.50,0),.36,.06),cap(p,(.30,.28,0),(0,-.50,0),.36,.06)),(-.8,-.8,-.45),(.8,.8,.45),.045,(255,70,110))
# ---------------- eggs ----------------
HE=2.4;YC=1.30;NTH=11;SEG=NTH*32
def prof(ph): return np.sin(ph)*(1+.10*np.cos(ph)),HE/2-HE/2*np.cos(ph)
def cutline():
    g=np.random.default_rng(3);k=[YC+(.17 if i%2 else -.15)*g.uniform(.65,1.25) for i in range(2*NTH)];x=np.arange(SEG)/16;i=x.astype(int);f=x-i;k=np.array(k);y=k[i%(2*NTH)]*(1-f)+k[(i+1)%(2*NTH)]*f;return np.arccos(1-2*y/HE)
PC=cutline()
def vn(p,s):
    r=np.random.default_rng(s).random((16,16,16));q=p%16;i=np.floor(q).astype(int);f=q-i;f=f*f*(3-2*f);o=0
    for a in(0,1):
        for b in(0,1):
            for c in(0,1): o=o+r[(i[:,0]+a)%16,(i[:,1]+b)%16,(i[:,2]+c)%16]*(f[:,0] if a else 1-f[:,0])*(f[:,1] if b else 1-f[:,1])*(f[:,2] if c else 1-f[:,2])
    return o
fb=lambda p,s:sum(vn(p*2**k+k*3.3,s+k)*.5**k for k in range(5))/1.94
def earth(P):
    n=(P-A(0,1.2,0))/A(1,1.2,1);l=fb(n*1.25+3.1,7);b=fb(n*3+2,40);w=fb(n*A(2.0,4.,2.0)+9,20)
    C=mixc(np.tile(A(28,96,206),(len(P),1)),A(50,150,240),st(.42,.50,l));C=mixc(C,A(255,226,150),st(.505,.510,l));g=mixc(np.tile(A(70,190,80),(len(P),1)),A(140,220,80),st(.47,.53,b));C=mixc(C,g,st(.522,.528,l))
    return mixc(C,A(255,255,255),st(.60,.615,w))
def spots(P):
    g=np.random.default_rng(8);C=np.tile(A(255,64,140),(len(P),1));a=np.arange(60)
    for i in a: # even spread
        y=1-2*(i+.5)/60;r=math.sqrt(1-y*y);th=i*2.39996;c=A(r*math.cos(th),1.2+1.2*y,r*math.sin(th));s=g.uniform(.09,.20);C=mixc(C,A(255,232,120),st(s+.008,s-.014,np.linalg.norm(P-c,axis=1)))
    return C
def zig(P):
    a=np.arctan2(P[:,0],P[:,2]);z=np.abs(((a/(2*pi)*9)%1)-.5)*2;v=(P[:,1]+z*.20)/.40%1;C=np.tile(A(0,186,186),(len(P),1));C=mixc(C,A(0,120,150),st(.0,.02,v)*st(.40,.38,v));return mixc(C,A(255,244,210),st(.62,.64,v)*st(.82,.80,v))
def shellpart(col,lo,hi,n,n2=16):
    """lo, hi: angle from the bottom, per column"""
    a=np.arange(SEG)/SEG*2*pi;out=[]
    def sheet(k,n,C,flip):
        u=np.linspace(0,1,n)[:,None];ph=lo[None]*(1-u)+hi[None]*u;r,y=prof(ph);d=1e-3;r2,y2=prof(ph+d);r1,y1=prof(ph-d);nr=(y2-y1);ny=-(r2-r1);P=np.stack([r*np.sin(a),y,r*np.cos(a)],-1).reshape(-1,3);N=norm(np.stack([nr*np.sin(a),ny,nr*np.cos(a)],-1).reshape(-1,3));P=P-N*k
        i=np.arange(n-1)[:,None]*SEG;j=np.arange(SEG)[None];q=(j+1)%SEG;a0=(i+j).ravel();a1=(i+q).ravel();T=np.concatenate([np.stack([a0,a1,a1+SEG],1),np.stack([a0,a1+SEG,a0+SEG],1)]);K=C(P) if callable(C) else np.tile(A(*C),(len(P),1));s=-1 if flip else 1
        return P,N*s,K,T
    for k,m,C,fl in((0,n,col,0),(.055,n2,(255,244,226),1)):
        P,N,K,T=sheet(k,m,C,fl);c=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]);sg=np.einsum('ij,ij->i',c,N[T].mean(1)).sum();T=T if sg>0 else T[:,::-1];out.append((np.concatenate([P,N,N,K],1).astype(np.float32),T.astype(np.int32)))
    # the broken edge
    for e in(0,-1):
        ph=(lo if e==0 else hi)
        if ph.std()<1e-6: continue
        p0=out[0][0][:SEG,:3] if e==0 else out[0][0][-SEG:,:3];p1=out[1][0][:SEG,:3] if e==0 else out[1][0][-SEG:,:3];P=np.concatenate([p0,p1]).astype(float);n=A(0,-1 if e==0 else 1,0);N=np.tile(n,(2*SEG,1));j=np.arange(SEG);q=(j+1)%SEG;T=np.concatenate([np.stack([j,q,q+SEG],1),np.stack([j,q+SEG,j+SEG],1)]);c=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]])@n
        if c.sum()<0: T=T[:,::-1]
        out.append((np.concatenate([P,N,N,np.tile(A(255,250,238),(2*SEG,1))],1).astype(np.float32),T.astype(np.int32)))
    return join(*out)
z0=np.full(SEG,.004);z1=np.full(SEG,pi-.004)
for k,C in enumerate((earth,spots,zig)): M['bot%d'%k]=shellpart(C,z0,PC,100);M['top%d'%k]=shellpart(C,PC,z1,190);M['egg%d'%k]=shellpart(C,z0,z1,270)
def crackmesh(up):
    g=np.random.default_rng(5 if up else 9);L=[]
    for th in np.linspace(-1.35,1.35,7):
        j=int(round(th/(2*pi)*SEG))%SEG;j=int(round(j/16))*16%SEG;a=j/SEG*2*pi;ph=PC[j];P=[]
        for i in range(g.integers(4,7)):
            r,y=prof(ph);P.append((r*1.004*math.sin(a),y,r*1.004*math.cos(a)));ph+=(1 if up else -1)*g.uniform(.08,.15);a+=g.uniform(.05,.13)*(1 if i%2 else -1)
        L.append(tubemesh(P,np.linspace(.024,.004,len(P)),(64,20,50),6))
    return join(*L)
M['crt']=crackmesh(1);M['crb']=crackmesh(0)
def nest():
    g=np.random.default_rng(2);L=[]
    for i in range(330):
        a=g.uniform(0,2*pi);h=g.uniform(-.12,.46);r=.86+.30*h+g.uniform(0,.38);da=g.uniform(.22,.5);tl=g.uniform(-.13,.13);P=[((r+.05*abs(u))*math.sin(a+u*da),h+tl*u-.04*u*u,(r+.05*abs(u))*math.cos(a+u*da)) for u in np.linspace(-1,1,5)]
        c=[(240,190,90),(214,154,62),(255,218,130),(190,128,50)][g.integers(4)];L.append(tubemesh(P,.036,c,5))
    return join(*L)
M['nest']=nest()
# ---------------- mouths: a hole in the body, painted inside, with teeth round it ----------------
def mouthed(body,c,r,k=.06):
    f1=lambda p:-smin(-body(p),ell(p,c,r),k)
    return f1
def paint(f0,c,r,skin):
    def col(V,N):
        C=skin(V,N);g=ell(V,c,r);return mixc(C,mixc(np.tile(A(214,34,84),(len(V),1)),A(58,4,40),st(c[2]-.05,c[2]-r[2]*.55,V[:,2])),st(.045,.015,g))
    return col
def fangs(body,c,r,ups,downs,w):
    q=[];bz=lambda x,y:float(surf(body,[(x,y)],3.)[0])
    for lst,sg in((ups,1),(downs,-1)):
        for x,l in lst:
            for g in((-1,1) if x else (1,)): y=c[1]+sg*r[1]*math.sqrt(max(0,1-(x/r[0])**2));z=bz(g*x,y+sg*.05);q.append(cone((g*x,y+sg*.05,z-.10),(g*x*.97,y-sg*l,z+.02),w*(.6+l)))
    return join(*q)
# ---- 0: the dinosaur
RD=A(255,86,40);RB=A(255,214,130);RK=A(196,30,50)
def dino(p):
    d=smin(ell(p,(0,2.42,-.12),(.90,.74,.80)),ell(p,(0,2.02,.42),(.84,.56,.72)),.28);d=smin(d,ell(p,(0,1.15,-.10),(.74,.85,.66)),.25)
    for g in(-1,1): d=smin(d,ell(p,(g*.42,2.70,.42),(.30,.24,.26)),.10);d=np.maximum(d,-ell(p,(g*.22,2.36,1.10),(.07,.055,.12)))
    return d
def dskin(V,N):
    C=np.tile(RD,(len(V),1));C=mixc(C,RB,st(.60,.50,np.hypot(V[:,0]/.95,(V[:,1]-1.2)/.95))*(V[:,2]>0));C=mixc(C,RB,st(1.72,1.62,V[:,1]+.25*np.abs(V[:,0]))*(V[:,2]>.35));s=(np.sin(V[:,1]*11+np.abs(V[:,0])*5)>.45)*(np.abs(V[:,0])>.58)*(V[:,2]<.55);return mixc(C,RK,s*1.)
DM=((0,1.82,1.10),(.66,.50,.86))
M['cr0c']=mc(dino,(-1.1,.3,-1.1),(1.1,3.3,1.4),.04,dskin);M['cr0o']=mc(mouthed(dino,*DM),(-1.1,.3,-1.1),(1.1,3.3,1.4),.036,paint(dino,*DM,dskin))
M['te0']=fangs(dino,*DM,[(.12,.20),(.32,.28),(.52,.20)],[(.0,.16),(.24,.20),(.46,.18)],.20)
M['fin0']=join(*[cone((0,y,z),(0,y+dy,z+dz),.17,(255,190,60)) for y,z,dy,dz in((2.95,-.55,.15,-.42),(2.5,-.85,.0,-.45),(2.0,-.75,-.05,-.42))])
M['claw0']=join(sphere((0,0,0),(.15,.14,.14),RD,16,10),*[cone((x,.06,.04),(x*1.6,.26,.12),.055,n=8) for x in(-.07,.07)])
# ---- 1: the spider
SP=A(82,48,190);SL=A(150,255,60);SF=A(130,90,240)
_t=lambda p:.030*np.sin(p[:,0]*19+p[:,1]*7)*np.sin(p[:,1]*17-p[:,2]*6)*np.sin(p[:,2]*18+p[:,0]*5)*2.2
def spid(p): return smin(ell(p,(0,2.18,0),(1.08,.86,.92)),ell(p,(0,1.15,-.05),(.76,.80,.70)),.30)-_t(p)
def sskin(V,N):
    C=np.tile(SP,(len(V),1));C=mixc(C,SF,(np.sin(V[:,0]*19+V[:,1]*7)*np.sin(V[:,1]*17-V[:,2]*6)>.35)*1.);return mixc(C,SL,(np.sin(V[:,1]*9)>.62)*(V[:,1]<1.55)*(V[:,2]>-.2)*1.)
SM_=((0,1.72,.92),(.56,.40,.62))
M['cr1c']=mc(spid,(-1.3,.3,-1.1),(1.3,3.2,1.1),.04,sskin);M['cr1o']=mc(mouthed(spid,*SM_),(-1.3,.3,-1.1),(1.3,3.2,1.1),.036,paint(spid,*SM_,sskin))
M['te1']=fangs(spid,*SM_,[(.25,.52),(.46,.18)],[(.0,.12),(.18,.16),(.38,.14)],.22)
# ---- 2: the yeti with one eye
YW=A(236,246,255);YB=A(120,190,250)
_y=lambda p:.055*np.maximum(0,np.sin(p[:,0]*9+np.sin(p[:,1]*6)))*np.maximum(0,np.sin(p[:,1]*8+p[:,2]*3+p[:,0]*2))
def yeti(p): return smin(ell(p,(0,2.15,0),(1.14,1.02,.94)),ell(p,(0,1.15,-.05),(.80,.80,.72)),.30)-_y(p)*1.4
def yskin(V,N):
    C=mixc(np.tile(YW,(len(V),1)),A(186,216,250),(_y(V)>.016)*1.);return mixc(C,YB,st(1.02,.96,np.minimum(np.hypot(V[:,0]/.80,(V[:,1]-2.35)/.62),np.hypot(V[:,0]/.98,(V[:,1]-1.62)/.62)))*(V[:,2]>.2))
YM=((0,1.52,.98),(.80,.44,.66))
M['cr2c']=mc(yeti,(-1.35,.3,-1.15),(1.35,3.4,1.2),.042,yskin);M['cr2o']=mc(mouthed(yeti,*YM),(-1.35,.3,-1.15),(1.35,3.4,1.2),.038,paint(yeti,*YM,yskin))
M['te2']=fangs(yeti,*YM,[(.14,.16),(.36,.18)],[(.58,.52),(.30,.18),(.0,.14)],.24)
def horn(L,r,bend,n=26,c0=(255,150,50),c1=(255,240,190)):
    u=np.linspace(0,1,n);P=np.c_[bend*u*u,L*u,u*0];K=mixc(np.tile(A(*c0),(n,1)),A(*c1),st(0,.7,u));K=np.where((np.sin(u*30)>.8)[:,None]*(u<.7)[:,None],K*.86,K);return tubemesh(P,r*(1-u**1.4)+.015,K,20)
M['yhorn']=horn(1.0,.24,.0-.42);M['yclaw']=join(sphere((0,0,0),(.38,.36,.34),YW,20,14),*[cone((x,.22,.10),(x*1.5,.66,.24),.12,(70,50,110),10) for x in(-.22,0,.22)])
TT=(255,252,240)
def grin(w,h): return (lambda a:(w*math.cos(a),h*math.sin(a)*(.5 if math.sin(a)>0 else 1.)-h*.0+.30*h*2*(math.cos(a)**2))),(lambda x,y:(255,120,138) if y<-h*.35 else (110,18,44))
def smile(w,h): return (lambda a:(w*math.cos(a),h*math.sin(a)*.55-h*.9*(1-math.cos(a)**2)+h*.4)),(lambda x,y:(60,18,44))
def wob(w,h): return (lambda a:(w*np.sign(math.cos(a))*abs(math.cos(a))**.6,h*np.sign(math.sin(a))*abs(math.sin(a))**.7+.045*math.sin(math.cos(a)*9))),(lambda x,y:(70,24,52) if abs(((x/w*4+.5)%1)-.5)<.07 else TT)
for k,(f,cy,w) in enumerate(((dino,1.92,.40),(spid,1.72,.40),(yeti,1.62,.52))):
    M['gr%d'%k]=decal(f,cy,*grin(w,.22 if k<2 else .26),2.,.012);M['wo%d'%k]=decal(f,cy-.02,*wob(w*.95,.10),2.,.012,edge=.80)
# ---- the hen. Feet of her body at y=0 (she sits)
HW=A(255,252,246);HS=A(226,220,240)
def hbody(p):
    d=smin(ell(p,(0,.50,-.05),(.80,.56,.84)),ell(p,(0,.95,.30),(.46,.52,.42)),.25)
    for x,y,z in((-.20,1.15,-1.05),(.20,1.15,-1.05),(0,1.30,-.98),(-.34,.92,-1.05),(.34,.92,-1.05)): d=smin(d,cap(p,(x*.6,.62,-.55),(x,y,z),.20,.09),.08)
    return d+.018*np.sin(np.arctan2(p[:,0],p[:,2])*17)*st(.55,.15,p[:,1])
M['hbody']=mc(hbody,(-1.05,-.15,-1.35),(1.05,1.65,1.0),.036,lambda V,N:mixc(np.tile(HW,(len(V),1)),HS,(np.sin(V[:,1]*22+np.sin(np.arctan2(V[:,0],V[:,2])*12)*1.6)>.78)*(V[:,2]>-.2)*(V[:,1]<.95)*1.))
M['hhead']=mc(lambda p:ell(p,(0,.06,0),(.47,.48,.45)),(-.6,-.6,-.6),(.6,.7,.6),.032,HW)
M['comb']=join(*[sphere((0,y,z),(.075,r,r*.85),(240,36,52),16,12) for y,z,r in((.56,.24,.15),(.68,.02,.19),(.58,-.21,.15))])
M['wat']=join(*[sphere((g*.09,-.30,.44),(.075,.15,.06),(240,36,52),14,10) for g in(-1,1)])
M['bku']=mc(lambda p:np.maximum(cap(p,(0,.0,0),(0,-.03,.36),.17,.035),-p[:,1]-.03),(-.3,-.2,-.25),(.3,.3,.5),.018,(255,168,40));M['bkl']=mc(lambda p:np.maximum(cap(p,(0,.0,0),(0,.0,.28),.15,.04),p[:,1]),(-.3,-.3,-.25),(.3,.2,.45),.018,(240,140,30))
def hwing(p):
    d=ell(p,(0,-.30,-.04),(.10,.38,.26))
    for z in(-.24,-.08,.09): d=smin(d,cap(p,(0,-.40,z*.6),(0,-.80,z),.10,.06),.05)
    return d
M['hwing']=mc(hwing,(-.25,-1.,-.5),(.25,.2,.4),.026,HW)
M['hleg']=join(tubemesh([(0,.2,0),(0,-.35,0),(0,-.62,.04)],.07,(255,160,40),10),*[tubemesh([(0,-.60,0),(x*.6,-.62,.20),(x,-.70,.42)],[.07,.06,.04],(255,160,40),8) for x in(-.24,0,.24)],tubemesh([(0,-.60,0),(0,-.66,-.24)],[.06,.035],(255,160,40),8))
M['shard']=(lambda v:v)(box((0,0,0),(1,.8,.16),W_))
NT=60
for i in range(NT): M['tube%d'%i]=tubemesh([[0,0,0],[0,.5,0],[0,1,0]],1,W_)
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<250
if __name__=='__main__':
    for k,(v,t) in M.items():
        if k[:4]!='tube': print(k,len(v),len(t),end=' | ')
