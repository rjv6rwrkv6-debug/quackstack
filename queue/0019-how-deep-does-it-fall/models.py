"""Models for this film: an office dog, a round lift that is a yo-yo, lobster claws, a spider, and what waits at the bottom. All built from formulas, facing +z."""
import os,sys,glob,math,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
from meshes import M,ID,ell,cap,smin,mc,join,move,box,lathe,sphere,norm,rotx,roty,rotz
FONT=(glob.glob('/usr/share/fonts/**/ArchivoBlack-Regular.ttf',recursive=True)+['/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'])[0]
for k in list(M):
    if k not in('ball','puff'): del M[k]
W_=np.array([255,255,255.]);A=lambda *c:np.array(c,float);pi=math.pi
st=lambda a,b,x:(lambda u:u*u*(3-2*u))(np.clip((x-a)/(b-a),0,1))
mixc=lambda a,b,t:a*(1-np.reshape(t,(-1,1)))+b*np.reshape(t,(-1,1))
til=lambda c,V:np.tile(np.asarray(c,float),(len(V),1))
M['blob']=sphere((0,0,0),1,W_,40,26)
M['lid']=mc(lambda p:np.maximum(np.linalg.norm(p,axis=1)-1.06,-p[:,1]),(-1.2,-.1,-1.2),(1.2,1.2,1.2),.07,W_)
# ---- a mouth painted on a face: rings of points inside a closed curve, pushed on to the surface
def decal(f,cy,curve,col,z0,off=.008,nr=22,na=140,ink=(52,14,40),edge=.90):
    a=np.linspace(0,2*pi,na,endpoint=False);C=np.array([curve(x) for x in a]);V=[];K=[]
    for r in np.linspace(0,1,nr):
        for i in range(na):
            x,y=C[i]*r;V.append((x,cy+y));K.append(ink if r>edge else col(x,y))
    V=np.array(V);lo=np.zeros(len(V));hi=np.full(len(V),z0)
    for _ in range(26):
        m=(lo+hi)/2;s=f(np.c_[V,m])<0;lo=np.where(s,m,lo);hi=np.where(s,hi,m)
    P=np.c_[V,lo+off];T=[]
    for i in range(nr-1):
        for j in range(na): a0=i*na+j;a1=i*na+(j+1)%na;T+=[[a0,a0+na,a1+na],[a0,a1+na,a1]]
    N=np.tile(A(0,0,1),(len(P),1));return np.concatenate([P,N,N,np.array(K,float)],1).astype(np.float32),np.array(T,np.int32)
DK=(104,14,44);TG=(255,120,138);TT=(255,252,240)
def grin(w,h,up,n,sharp=0):
    c=lambda a:(w*math.cos(a),h*math.sin(a)*(1 if math.sin(a)<0 else .45)+up*(math.cos(a)**2))
    def k(x,y):
        yy=y-up*(x/w)**2;f=(x/w*n+.5)%1;g=abs(f-.5)
        if sharp: z=(2*abs(f-.5)-.5)*h*.9-h*.25;return TT if abs(yy-z)>h*.10 else (70,24,52)
        return (70,24,52) if g<.045 or abs(yy+h*.22)<h*.055 else TT
    return c,k
def hole(w,h,tongue=.35,teeth=0.,low=0.):
    c=lambda a:(w*math.cos(a)*(1+.12*math.sin(a)),h*math.sin(a))
    def k(x,y):
        if teeth and y>h*(1-teeth): return (70,24,52) if min(abs(x),abs(abs(x)-w*.42))<w*.025 else TT
        if low and y<-h*(1-low) and abs(x)<w*.6: return (70,24,52) if min(abs(x),abs(abs(x)-w*.3))<w*.02 else TT
        return TG if (x/w/.72)**2+((y+h*.75)/h/(.30+tongue))**2<1 else DK
    return c,k
def bz(a,b,c,n): u=np.linspace(0,1,n)[:,None];return A(*a)*(1-u)**2+2*A(*b)*u*(1-u)+A(*c)*u*u
def tubemesh(P,r,col,seg=18):
    P=np.asarray(P,float);n=len(P);r=np.broadcast_to(np.asarray(r,float),(n,));t=norm(np.gradient(P,axis=0));u=np.zeros_like(P);v0=np.array([.03,.02,1.])
    for i in range(n): v0=v0-t[i]*(v0@t[i]);v0=v0/(np.linalg.norm(v0)+1e-9);u[i]=v0
    w=np.cross(t,u);a=np.linspace(0,2*np.pi,seg,endpoint=False);N=np.cos(a)[None,:,None]*u[:,None]+np.sin(a)[None,:,None]*w[:,None];V=(P[:,None]+N*r[:,None,None]).reshape(-1,3);N=N.reshape(-1,3);col=np.array(col,float);K=np.repeat(col,seg,0) if col.ndim==2 else np.tile(col,(n*seg,1))
    i=np.arange(n-1)[:,None]*seg;j=np.arange(seg)[None];k=(j+1)%seg;a0=(i+j).ravel();a1=(i+k).ravel();T=np.concatenate([np.stack([a0,a1,a1+seg],1),np.stack([a0,a1+seg,a0+seg],1)])
    b=len(V);V=np.concatenate([V,P[:1],P[-1:]]);N=np.concatenate([N,-t[:1],t[-1:]]);K=np.concatenate([K,K[:1],K[-1:]]);jj=np.arange(seg);kk=(jj+1)%seg
    T=np.concatenate([T,np.stack([np.full(seg,b),kk,jj],1),np.stack([np.full(seg,b+1),(n-1)*seg+jj,(n-1)*seg+kk],1)]);return np.concatenate([V,N,N,K],1).astype(np.float32),T.astype(np.int32)
# ---- the dog, 1.95 high. Head has its own origin; shirt, tie, trousers
TA=A(242,166,84);CR=A(255,241,216);BR=A(132,66,44);SHI=A(250,250,255);NV=A(52,58,112);TIE=A(40,120,246)
def dh(p): return smin(smin(ell(p,(0,.05,0),(.50,.45,.43)),ell(p,(0,-.17,.29),(.32,.21,.27)),.12),ell(p,(0,-.20,.05),(.40,.24,.30)),.10)
def dhs(p):
    q=p.copy();d=smin(ell(q,(0,.07,0),(.50,.44,.43)),ell(q,(0,-.07,.30),(.31,.17,.27)),.12);d=smin(d,ell(q,(0,-.38,.14),(.36,.36,.29)),.12);return smin(d,ell(q,(0,-.60,.20),(.24,.16,.20)),.08)
def dhc(sc):
    def f(V,N):
        m=(V[:,0]/.35)**2+((V[:,1]+(.20 if not sc else .36))/(.24 if not sc else .46))**2;b=(V[:,0]/(.075+.05*np.clip(V[:,1],0,1)))**2+((V[:,1]-.22)/.34)**2;C=mixc(til(TA,V),CR,st(1.06,.94,np.minimum(m,b))*(V[:,2]>.05));return C
    return f
M['dh']=mc(dh,(-.6,-.55,-.52),(.6,.6,.68),.0125,dhc(0));M['dhs']=mc(dhs,(-.6,-.88,-.52),(.6,.6,.70),.0125,dhc(1))
M['nose']=mc(lambda p:smin(ell(p,(0,.01,0),(.088,.055,.055)),ell(p,(0,-.02,.0),(.05,.05,.05)),.02),(-.12,-.1,-.09),(.12,.1,.09),.009,A(48,24,44))
M['db']=mc(lambda p:smin(ell(p,(0,.66,0),(.31,.36,.25)),ell(p,(0,.42,0),(.29,.22,.25)),.10),(-.42,.1,-.36),(.42,1.12,.36),.0125,lambda V,N:mixc(til(SHI,V),NV,st(.468,.456,V[:,1])))
M['belt']=mc(lambda p:np.maximum(smin(ell(p,(0,.66,0),(.31,.36,.25)),ell(p,(0,.42,0),(.29,.22,.25)),.10)-.016,np.abs(p[:,1]-.46)-.032),(-.4,.38,-.36),(.4,.55,.36),.011,A(110,54,44))
M['shoe']=mc(lambda p:np.maximum(smin(ell(p,(0,.05,-.01),(.095,.095,.11)),ell(p,(0,.04,.11),(.098,.075,.12)),.04),-p[:,1]),(-.13,-.02,-.16),(.13,.18,.27),.0105,A(64,34,52))
M['paw']=mc(lambda p:smin(smin(ell(p,(0,0,0),(.105,.095,.10)),cap(p,(-.055,.045,.05),(-.06,.075,.07),.045,.042),.02),smin(cap(p,(.055,.045,.05),(.06,.075,.07),.045,.042),cap(p,(0,.06,.06),(0,.095,.075),.045,.042),.015),.02),(-.17,-.14,-.14),(.17,.18,.17),.0105,TA)
M['knot']=mc(lambda p:ell(p,(0,0,0),(.060,.055,.045)),(-.09,-.08,-.07),(.09,.08,.07),.010,TIE)
for n,(f,cy,(c,k)) in dict(mscr=(dhs,-.405,hole(.245,.285,.35,.20,.0)),mo=(dh,-.27,hole(.065,.055,.2)),mgrit=(dh,-.255,grin(.215,.10,.02,4.5)),mgrin=(dh,-.245,grin(.235,.115,.075,4.5)),mflat=(dh,-.27,(lambda a:(.13*math.cos(a),.016*math.sin(a)-.02*math.cos(a)**2),lambda x,y:(52,14,40)))).items(): M[n]=decal(f,cy,c,k,.75,.008)
# ---- the lift: a round red cabin, radius 1.56, open at the front. Behind it the other half of the yo-yo and the axle
RD=A(236,34,44);RD2=A(190,18,44);YL=A(255,206,54);TEAL=A(34,150,160);TE2=A(22,112,132)
def dbl(P): # sharp corners for the lathe
    o=[]
    for a,b in zip(P,P[1:]):
        a=np.array(a,float);b=np.array(b,float);e=min(.012,.2*np.linalg.norm(b-a))/max(np.linalg.norm(b-a),1e-9);o+=[a,a+(b-a)*e,a+(b-a)*(1-e)]
    return o+[np.array(P[-1],float)]
def cabc(q):
    r,y=q
    if r<1.335 and y>-.52 and y<.445: return TEAL
    return YL if (y>.425 and 1.36<r<1.42) else RD
def cab():
    P=dbl([(.001,-.66),(.95,-.66),(1.30,-.55),(1.50,-.32),(1.56,-.05),(1.56,.28),(1.53,.42),(1.47,.46),(1.425,.46),(1.415,.46),(1.365,.46),(1.355,.46),(1.32,.44),(1.30,.38),(1.29,.0),(1.27,-.30),(1.15,-.42),(.001,-.44)])
    m=move(lathe(P,120,cabc),rx=pi/2);v=m[0];r=np.hypot(v[:,0],v[:,1]);ins=(r<1.10)&(v[:,2]>-.5)
    return m
M['cab']=cab()
M['cabb']=join(move(lathe(dbl([(.001,-.92),(.95,-.92),(1.40,-1.02),(1.56,-1.35),(1.50,-1.75),(1.25,-1.95),(.8,-2.02),(.001,-2.02)]),90,lambda q:RD2),rx=pi/2),move(lathe([(.20,-1.0),(.20,-.6)],24,A(150,150,170)),rx=pi/2))
def inner():
    P=[]
    for x in(-.80,-.40,0,.40,.80): h=math.sqrt(1.14**2-x*x);P.append(box((x,0,-.425),(.030,2*h,.02),TE2))
    P+=[box((0,-.38,-.40),(2.1,.055,.05),YL)]+[box((x,-.38,-.42),(.05,.12,.06),YL) for x in(-.8,0,.8)]
    P+=[box((-.92,.16,-.385),(.24,.52,.05),(226,232,240))]
    for i in range(3):
        for j in range(2): P.append(move(lathe([(.001,.03),(.036,.03),(.036,0)],14,(255,206,54) if (i,j)!=(0,1) else (255,70,70)),(-.965+.09*j,.0+.13*i,-.355),rx=pi/2))
    return join(*P)
M['inner']=inner()
M['floor']=mc(lambda p:np.maximum(np.maximum(np.hypot(p[:,0],p[:,1])-1.287,p[:,1]+1.0),np.abs(p[:,2]+.02)-.40),(-1.3,-1.33,-.46),(1.3,-.95,.42),.021,lambda V,N:np.where((((np.floor(V[:,0]*4+.01)+np.floor(V[:,2]*4))%2)<.5)[:,None],A(66,40,84),A(96,62,116)))
M['lamp']=lathe([(.001,-.05),(.15,-.05),(.17,0),(.17,.03),(.001,.03)],24,W_)
M['disc']=move(lathe([(.001,.0),(1.27,.0)],70,W_),rx=pi/2)
# ---- the mug the whole shaft is in
MG=A(255,196,38)
def mug():
    b=lathe(dbl([(.001,0),(.185,0),(.205,.02),(.215,.46),(.205,.475),(.192,.46),(.185,.30),(.001,.28)]),44,lambda q:MG if q[0]>.196 or q[1]<.1 else A(120,40,20) if q[1]<.33 else MG*.82)
    a=np.linspace(-.5*pi,.5*pi,18);return join(b,tubemesh(np.c_[.205+.125*np.cos(a),.24+.13*np.sin(a),0*a],.030,MG,12))
M['mug']=mug()
# ---- lobster claw along +x, about 2.4 long
BL=A(38,92,240);BL2=A(110,186,255)
def cc(V,N): return mixc(til(BL,V),BL2,st(.35,.65,np.sin(V[:,0]*5+1)*np.sin(V[:,1]*7+V[:,2]*5))*.8)
def teeth(p,d,y0,sg):  # little saw edge
    return d
def c1(p):
    d=smin(ell(p,(.55,-.02,0),(.72,.52,.34)),cap(p,(.95,-.22,0),(2.05,-.06,0),.27,.07),.16)
    for i in range(4): d=smin(d,ell(p,(1.15+i*.23,-.06+.02*i,0),(.085,.10,.09)),.03)
    return smin(d,cap(p,(-.35,0,0),(0,0,0),.22,.28),.08)
def c2(p):
    d=smin(cap(p,(0,.05,0),(.62,.22,0),.25,.19),cap(p,(.62,.22,0),(1.30,-.06,0),.19,.05),.1)
    for i in range(3): d=smin(d,ell(p,(.42+i*.25,.02-.03*i,0),(.085,.10,.09)),.03)
    return d
M['claw1']=mc(c1,(-.7,-.7,-.45),(2.25,.65,.45),.030,cc);M['claw2']=mc(c2,(-.35,-.35,-.35),(1.45,.55,.35),.026,cc)
# ---- spider
SP=A(92,44,150);SP2=A(150,240,70)
def sh_(p):
    d=smin(ell(p,(0,0,0),(.88,.70,.62)),ell(p,(0,-.24,.26),(.66,.40,.46)),.12);return d
def fuzz(f,a=.016): return lambda p:f(p)+a*np.sin(p[:,0]*31+1)*np.sin(p[:,1]*29)*np.sin(p[:,2]*33+2)
M['sph']=mc(fuzz(sh_),(-1.,-.85,-.75),(1.,.85,.9),.024,SP)
M['spa']=mc(fuzz(lambda p:ell(p,(0,0,0),(1.25,1.05,1.0)),.03),(-1.4,-1.2,-1.15),(1.4,1.2,1.15),.036,lambda V,N:mixc(til(SP*.86,V),SP2,st(.60,.75,np.sin(V[:,1]*8+np.abs(V[:,0])*5))*(V[:,1]>-.2)))
M['fang']=mc(lambda p:smin(cap(p,(0,.10,0),(0,-.12,.03),.12,.085),cap(p,(0,-.12,.03),(-.03,-.34,-.02),.085,.012),.04),(-.18,-.42,-.18),(.18,.28,.2),.014,lambda V,N:mixc(til(SP*.8,V),A(255,250,226),st(-.02,-.06,V[:,1])))
M['msp']=decal(sh_,-.26,*grin(.52,.23,.13,5.5,1),1.1,.03)
# ---- what waits at the bottom: two halves of a bowl with teeth. Mouth radius about 3.2, opening upwards
FI=A(20,86,112);FI2=A(40,150,160);MO=A(190,24,84);MO2=A(66,6,48);IV=A(255,246,214)
RIM=(3.35,2.55)
def bowl(p):
    o=ell(p,(0,-.35,0),(3.95,3.5,3.15));i=ell(p,(0,.05,0),(3.18,2.9,2.40));d=np.maximum(o,-i);d=np.maximum(d,p[:,1]-.12)
    a=np.linspace(0,2*pi,9);return d
def bowlc(V,N):
    i=ell(V,(0,.05,0),(3.18,2.9,2.40));ins=st(.10,.02,i)*(V[:,1]<.1);b=st(.55,.75,np.sin(V[:,0]*2.6+1)*np.sin(V[:,1]*2.8)*np.sin(V[:,2]*2.7+.5)*1.6);C=mixc(mixc(til(FI,V),FI2,b),FI2*1.12,st(-.10,.05,V[:,1])*(ins<.5))
    return mixc(C,mixc(til(MO2,V),MO,st(-2.6,-.1,V[:,1])),ins)
def half(sg):
    f=lambda p:np.maximum(bowl(p),-sg*p[:,2]-.55);m=mc(f,(-4.1,-4.0,-3.3),(4.1,.25,3.3),.085,bowlc);P=[m];g=np.random.default_rng(5 if sg>0 else 9);n=11
    for i in range(n):
        a=(i+.5)/n*pi;x=RIM[0]*math.cos(a);z=sg*RIM[1]*math.sin(a);h=(1.25 if i%2 else .85)*g.uniform(.9,1.12)*(1.18 if 2<i<8 else .95);w=.34*h**.5
        t=lathe([(w*(1-u)**.8+.004,h*u) for u in np.linspace(0,1,9)],14,IV);P.append(move(t,(x,-.02,z),rx=-sg*.16*math.sin(a),rz=.14*math.cos(a)))
    return join(*P)
M['jawf']=half(1);M['jawb']=half(-1)
M['tong']=mc(lambda p:ell(p,(0,0,0),(1.9,.55,1.5))+.10*np.exp(-(p[:,0]/.14)**2),(-2.1,-.8,-1.7),(2.1,.8,1.7),.06,A(255,96,130))
M['fbody']=mc(lambda p:ell(p,(0,0,0),(4.0,4.2,3.2)),(-4.2,-4.4,-3.4),(4.2,4.4,3.4),.15,FI)
NT=48
for i in range(NT): M['tube%d'%i]=tubemesh([[0,0,0],[0,.5,0],[0,1,0]],1,W_)
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<256
