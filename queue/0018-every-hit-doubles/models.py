"""Models for this film: the hamster, the bull, two frying pans, and a planet with a tennis court at its pole. All built from formulas, facing +z."""
import os,sys,glob,math,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
from meshes import M,ID,ell,cap,smin,mc,join,move,box,lathe,sphere,norm,rotx,roty,rotz
FONT=(glob.glob('/usr/share/fonts/**/ArchivoBlack-Regular.ttf',recursive=True)+['/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'])[0]
for k in list(M):
    if k not in('ball','puff'): del M[k]
W_=np.array([255,255,255.]);A=lambda *c:np.array(c,float);pi=math.pi
st=lambda a,b,x:(lambda u:u*u*(3-2*u))(np.clip((x-a)/(b-a),0,1))
mixc=lambda a,b,t:a*(1-np.reshape(t,(-1,1)))+b*np.reshape(t,(-1,1))
M['blob']=sphere((0,0,0),1,W_,40,26)
M['lid']=mc(lambda p:np.maximum(np.linalg.norm(p,axis=1)-1.06,-p[:,1]),(-1.2,-.1,-1.2),(1.2,1.2,1.2),.07,W_)
# ---- a mouth painted on a face: rings of points inside a closed curve, pushed on to the surface
def decal(f,cy,curve,col,z0,off=.008,nr=16,na=120,ink=(52,14,40),edge=.88):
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
DK=(110,18,44);TG=(255,120,138);TT=(255,252,240)
def grin(w,h,up,n):   # a wide grin full of teeth
    c=lambda a:(w*math.cos(a),h*math.sin(a)*(1 if math.sin(a)<0 else .45)+up*(math.cos(a)**2))
    def k(x,y):
        yy=y-up*(x/w)**2;g=abs(((x/w*n+.5)%1)-.5);return (70,24,52) if g<.045 or abs(yy+h*.22)<h*.055 else TT
    return c,k
def hole(w,h,tongue=.35,teeth=0.):
    c=lambda a:(w*math.cos(a)*(1+.12*math.sin(a)),h*math.sin(a))
    def k(x,y):
        if teeth and y>h*(1-teeth) and abs(x)<w*.62: return (70,24,52) if abs(x)<w*.03 else TT
        return TG if (x/w/.75)**2+((y+h)/h/(.35+tongue))**2<1 else DK
    return c,k
# ---- hamster, 1.05 high
YH=A(255,196,84);YD=A(240,150,50);CR=A(255,248,230);PK=A(255,140,150);BL=A(44,96,236)
def hb(p):
    d=smin(ell(p,(0,.40,0),(.400,.37,.350)),ell(p,(0,.70,.01),(.350,.30,.315)),.16)
    for s in(-1,1): d=smin(d,ell(p,(s*.17,.555,.20),(.165,.13,.14)),.05)
    return d
def hbc(V,N):
    f=V[:,2]>.0;face=np.minimum((V[:,0]/.25)**2+((V[:,1]-.55)/.155)**2,((V[:,0]/.275)**2+((V[:,1]-.31)/.26)**2));face=np.minimum(face,(V[:,0]/.045)**2+((V[:,1]-.80)/.20)**2)
    C=mixc(YH,CR,np.where(f,st(1.08,.94,face),0));back=(V[:,2]<0)*st(.055,.040,np.abs(V[:,0]))*st(.98,.9,V[:,1])*st(.12,.2,V[:,1]);C=mixc(C,YD,back)
    for s in(-1,1): C=mixc(C,YD,st(.075,.062,np.linalg.norm(V-A(s*.36,.62,-.10),axis=1)))
    return C
M['hb']=mc(hb,(-.48,.0,-.42),(.48,1.06,.42),.0095,hbc)
M['hband']=mc(lambda p:np.maximum(hb(p)-.022,np.abs(p[:,1]-.865-.10*p[:,2])-.043),(-.45,.70,-.42),(.45,1.0,.42),.0085,BL)
M['hear']=mc(lambda p:np.maximum(ell(p,(0,.05,0),(.105,.115,.055)),-ell(p,(0,.055,.065),(.065,.075,.045))),(-.13,-.09,-.08),(.13,.19,.08),.0065,lambda V,N:np.where((ell(V,(0,.055,.065),(.065,.075,.045))<.008)[:,None],PK,YH))
M['hfoot']=mc(lambda p:np.maximum(smin(ell(p,(0,.03,.05),(.075,.055,.115)),ell(p,(0,.03,.13),(.085,.045,.05)),.02),-p[:,1]),(-.12,-.02,-.1),(.12,.12,.22),.0075,PK)
M['hhand']=mc(lambda p:smin(ell(p,(0,0,0),(.070,.070,.065)),cap(p,(.045,.0,.03),(.06,.045,.05),.026,.022),.02),(-.1,-.1,-.1),(.12,.12,.12),.0075,CR)
M['hnose']=mc(lambda p:ell(p,(0,0,0),(.040,.028,.03)),(-.06,-.05,-.05),(.06,.05,.05),.005,A(240,84,110))
M['hteeth']=join(box((-.0225,0,0),(.040,.066,.02),CR),box((.0225,0,0),(.040,.066,.02),CR))
for n,(c,k) in dict(ho=hole(.055,.050),hopen=hole(.125,.105,.35,.30),hgrit=grin(.125,.075,.012,3.5),hsmile=grin(.115,.060,.035,3.5)).items(): M[n]=decal(hb,.500 if n!='ho' else .52,c,k,.6,.006)
# ---- bull, 3.1 high
TE=A(40,84,112);TL=A(74,132,156);MZ=A(255,206,176);IV=A(255,240,206)
def bb(p):
    d=smin(ell(p,(0,1.62,-.02),(.98,.66,.60)),ell(p,(0,.98,.02),(.62,.52,.50)),.30)
    for s in(-1,1): d=smin(d,ell(p,(s*.34,1.62,.34),(.40,.30,.24)),.06)
    return smin(d,ell(p,(0,2.02,-.18),(.52,.42,.42)),.2)
def bbc(V,N):
    b=(V[:,0]/.40)**2+((V[:,1]-1.0)/.42)**2;return mixc(np.tile(TE,(len(V),1)),TL,(V[:,2]>.1)*st(1.06,.94,b))
M['bb']=mc(bb,(-1.12,.38,-.72),(1.12,2.55,.72),.024,bbc)
M['bshort']=mc(lambda p:np.maximum(smin(bb(p),ell(p,(0,.70,0),(.56,.32,.46)),.1)-.028,np.abs(p[:,1]-.66)-.22),(-.8,.3,-.7),(.8,1.0,.7),.022,A(255,204,40))
def bh(p):
    d=smin(ell(p,(0,.08,0),(.50,.44,.43)),ell(p,(0,-.24,.33),(.455,.30,.33)),.12)
    return smin(d,ell(p,(0,.34,.14),(.36,.17,.26)),.08)
def bhc(V,N):
    m=st(.030,.012,ell(V,(0,-.27,.38),(.47,.285,.32)));C=mixc(np.tile(TE,(len(V),1)),MZ,m);return mixc(C,TL,st(.17,.14,np.hypot(V[:,0]*1.4,V[:,1]-.36))*(V[:,2]>.1))
M['bh']=mc(bh,(-.62,-.66,-.55),(.62,.62,.80),.0165,bhc)
def bz(a,b,c,n): u=np.linspace(0,1,n)[:,None];return A(*a)*(1-u)**2+2*A(*b)*u*(1-u)+A(*c)*u*u
def tubemesh(P,r,col,seg=18):
    P=np.asarray(P,float);n=len(P);r=np.broadcast_to(np.asarray(r,float),(n,));t=norm(np.gradient(P,axis=0));u=np.zeros_like(P);v0=np.array([.03,.02,1.])
    for i in range(n): v0=v0-t[i]*(v0@t[i]);v0=v0/(np.linalg.norm(v0)+1e-9);u[i]=v0
    w=np.cross(t,u);a=np.linspace(0,2*np.pi,seg,endpoint=False);N=np.cos(a)[None,:,None]*u[:,None]+np.sin(a)[None,:,None]*w[:,None];V=(P[:,None]+N*r[:,None,None]).reshape(-1,3);N=N.reshape(-1,3);col=np.array(col,float);K=np.repeat(col,seg,0) if col.ndim==2 else np.tile(col,(n*seg,1))
    i=np.arange(n-1)[:,None]*seg;j=np.arange(seg)[None];k=(j+1)%seg;a0=(i+j).ravel();a1=(i+k).ravel();T=np.concatenate([np.stack([a0,a1,a1+seg],1),np.stack([a0,a1+seg,a0+seg],1)])
    b=len(V);V=np.concatenate([V,P[:1],P[-1:]]);N=np.concatenate([N,-t[:1],t[-1:]]);K=np.concatenate([K,K[:1],K[-1:]]);jj=np.arange(seg);kk=(jj+1)%seg
    T=np.concatenate([T,np.stack([np.full(seg,b),kk,jj],1),np.stack([np.full(seg,b+1),(n-1)*seg+jj,(n-1)*seg+kk],1)]);return np.concatenate([V,N,N,K],1).astype(np.float32),T.astype(np.int32)
def horn():
    P=bz((.30,.24,-.02),(1.12,.20,-.02),(.98,.96,.14),40);u=np.linspace(0,1,40);return tubemesh(P,.135*(1-u)**.55+.012,mixc(IV,A(70,44,60),st(.72,.80,u)),20)
M['horn']=horn()
M['bear']=mc(lambda p:np.maximum(ell(p,(.18,0,0),(.21,.10,.07)),-ell(p,(.20,-.01,.07),(.14,.055,.05))),(-.05,-.13,-.1),(.42,.13,.1),.0125,lambda V,N:np.where((ell(V,(.20,-.01,.07),(.14,.055,.05))<.014)[:,None],MZ,TE))
a=np.linspace(-.25*pi,1.25*pi,40);M['bring']=tubemesh(np.c_[.115*np.cos(a),-.115*np.sin(a),0*a],.026,A(255,214,60),14)
M['fist']=mc(lambda p:smin(smin(ell(p,(0,0,0),(.20,.185,.19)),cap(p,(-.12,-.04,.12),(.12,-.04,.12),.085,.085),.05),cap(p,(.13,.05,.05),(.05,.10,.17),.06,.055),.03),(-.28,-.26,-.26),(.30,.26,.30),.017,TL)
M['wrist']=lathe([(.001,-.09),(.185,-.09),(.21,-.06),(.21,.06),(.185,.09),(.001,.09)],24,A(255,250,244))
M['hoof']=mc(lambda p:np.maximum(smin(ell(p,(0,.06,.05),(.24,.22,.29)),ell(p,(0,.2,-.02),(.2,.16,.2)),.05),-p[:,1]),(-.3,-.03,-.3),(.3,.42,.42),.02,A(64,42,60))
for n,(c,k) in dict(bgrin=grin(.33,.135,.075,6.5),bo=hole(.085,.075,.1),broar=hole(.27,.150,.35,.34),bflat=(lambda a:(.20*math.cos(a),.020*math.sin(a)-.03*math.cos(a)**2),lambda x,y:(52,14,40))).items(): M[n]=decal(bh,-.375,c,k,1.0,.010)
# ---- frying pan: radius 1, the inside looks at +z, the handle goes down
def pan():
    b=lathe([(.001,.0),(.80,.0),(.88,.04),(.99,.27),(1.05,.28),(1.05,.24),(.93,-.06),(.82,-.10),(.001,-.10)],56,lambda q:(120,124,146) if q[1]>=0 and q[0]<.9 else (72,72,96))
    b=move(b,rx=pi/2);h=tubemesh(np.c_[np.zeros(12),np.linspace(-.95,-2.45,12),np.linspace(.12,.24,12)],.115+.03*np.sin(np.linspace(0,pi,12)),mixc(A(72,72,96),A(226,48,56),st(.18,.2,np.linspace(0,1,12))),16);return join(b,h)
M['pan']=pan()
# ---- the planet, radius 1, court at +y
def field(P,seed,f0,o=5):
    g=np.random.default_rng(seed);s=np.zeros(len(P));am=1.
    for i in range(o):
        K=norm(g.normal(size=(26,3)))*f0*1.9**i;ph=g.random(26)*6.283;s+=am*np.sin(P@K.T+ph).sum(1)/5.1;am*=.55
    return s
def paint(P,fine=1):   # P: points on the unit sphere
    n=field(P,31,2.3);sh=st(.02,.10,n);C=mixc(np.tile(A(24,92,214),(len(P),1)),A(44,140,240),st(-.55,.02,n));L=mixc(np.tile(A(74,186,84),(len(P),1)),A(140,214,92),st(-.1,.2,field(P,7,6.)));L=mixc(L,A(250,214,130),st(.75,.95,n));C=mixc(C,L,sh)
    d=np.arccos(np.clip(P[:,1],-1,1))+.05*field(P,9,7.,3);C=mixc(C,A(255,220,140),st(.60,.565,d));m=field(P*1.,15,24.,3);C=mixc(C,mixc(np.tile(A(214,78,50),(len(P),1)),A(232,102,62),st(-.1,.1,m)),st(.535,.50,d))
    C=mixc(C,W_,st(.10,.02,np.arccos(np.clip(-P[:,1],-1,1))-.36+.05*field(P,3,9.,3)))
    c=field(P*A(1,1.7,1),77,3.1);d2=np.arccos(np.clip(P[:,1],-1,1));return mixc(C,W_,st(.42,.52,c)*.95*st(.42,.52,d2))
def globe(nu,nv):
    v,t=sphere((0,0,0),1,W_,nu,nv);v[:,9:]=paint(v[:,:3].astype(float));return v,t
M['earth']=globe(640,360)
def sphmesh(X,Z,h,col):   # a grid on the unit sphere round the pole, given as arc coordinates
    r=np.hypot(X,Z)+1e-9;P=np.stack([np.sin(r)*X/r,np.cos(r),np.sin(r)*Z/r],-1);n,m=X.shape;N=P.reshape(-1,3);P=N*(1+h);i=np.arange(n-1)[:,None]*m;j=np.arange(m-1)[None];a=(i+j).ravel();T=np.concatenate([np.stack([a,a+m,a+m+1],1),np.stack([a,a+m+1,a+1],1)])
    c=np.cross(P[T[0,1]]-P[T[0,0]],P[T[0,2]]-P[T[0,0]]);T=T if c@N[T[0,0]]>0 else T[:,::-1]
    return np.concatenate([P,N,N,np.broadcast_to(col,(len(P),3))],1).astype(np.float32),T.astype(np.int32)
RW=60.   # radius of the world in the unit of the players
def strip(x0,z0,x1,z1,w):
    n=max(2,int(max(abs(x1-x0),abs(z1-z0))/.4)+1);u=np.linspace(0,1,n);d=norm(A(x1-x0,z1-z0));q=A(-d[1],d[0])*w/2;X=np.stack([x0+(x1-x0)*u-q[0],x0+(x1-x0)*u+q[0]],1);Z=np.stack([z0+(z1-z0)*u-q[1],z0+(z1-z0)*u+q[1]],1);return sphmesh(X/RW,Z/RW,.00028,A(255,246,232))
w=.13;M['lines']=join(*[strip(*q,w) for q in((-2.6,-5,-2.6,5),(2.6,-5,2.6,5),(-2.66,-5,2.66,-5),(-2.66,5,2.66,5),(-2.6,-2.9,2.6,-2.9),(-2.6,2.9,2.6,2.9),(0,-2.9,0,2.9))])
g=np.random.default_rng(4);M['rocks']=join(*[move(sphere((0,0,0),(1,.7,.9),(188+g.uniform(-20,20),66,50),9,6),(0,0,0),s) if 0 else move(sphere((0,0,0),(s,s*.7,s*.9),(178+g.uniform(-22,22),62,48),9,6),(r*math.cos(a)/1,RW*math.cos(r/RW)-RW,r*math.sin(a)),ry=0) for a,r,s in((g.random()*6.28,g.uniform(6.4,17),g.uniform(.06,.32)) for _ in range(90))])
def net():
    P=[]
    for x in np.linspace(-2.9,2.9,30): P.append(box((x,.38,0),(.022,.70,.012),(255,240,226)))
    for y in np.linspace(.08,.68,6): P.append(box((0,y,0),(5.8,.022,.012),(255,240,226)))
    P.append(box((0,.76,0),(5.86,.11,.04),W_))
    for s in(-1,1): P.append(move(lathe([(.001,-.1),(.06,-.1),(.06,.92),(.001,.96)],12,A(44,96,236)),(s*2.95,0,0)))
    return join(*P)
M['net']=net()
NT=40
for i in range(NT): M['tube%d'%i]=tubemesh([[0,0,0],[0,.5,0],[0,1,0]],1,W_)
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<256
if __name__=='__main__':
    for k,(v,t) in M.items(): print(k,len(v),len(t),end=' | ')
