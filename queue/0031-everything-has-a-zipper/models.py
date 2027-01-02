"""Models for this film: a world in which everything is a suit with a zipper.
suit() turns any distance function into a hollow shell with a slit and golden teeth; unzip(name,ys,A) opens it down to the height ys (the shell, the teeth and whatever sits on it move by the same rule).
Everybody stands on y=0 and faces +z."""
import os,sys,glob,math,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
from meshes import M,ID,ell,cap,smin,mc,join,move,box,lathe,sphere,norm,rotx,roty,rotz,fix,flat,gable,duck_sdf,duck_col
FONT=(glob.glob('/usr/share/fonts/**/ArchivoBlack-Regular.ttf',recursive=True)+['/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'])[0]
W_=np.array([255,255,255.]);A=lambda *c:np.array(c,float);pi=math.pi
st=lambda a,b,x:(lambda u:u*u*(3-2*u))(np.clip((x-a)/(b-a),0,1))
mixc=lambda a,b,t:a*(1-np.reshape(t,(-1,1)))+b*np.reshape(t,(-1,1))
def surf(f,V,z0):
    V=np.asarray(V,float);lo=np.zeros(len(V));hi=np.full(len(V),float(z0))
    for _ in range(26): m=(lo+hi)/2;q=f(np.c_[V,m])<0;lo=np.where(q,m,lo);hi=np.where(q,hi,m)
    return lo
def decal(f,cy,curve,col,z0,off=.008,nr=30,na=120,ink=(52,14,40),edge=.86,cx=0.):
    a=np.linspace(0,2*pi,na,endpoint=False);C=np.array([curve(x) for x in a]);V=[];K=[]
    for r in np.linspace(0,1,nr):
        for i in range(na): x,y=C[i]*r;V.append((cx+x,cy+y));K.append(ink if r>edge else col(x,y))
    V=np.array(V);P=np.c_[V,surf(f,V,z0)+off];T=[]
    for i in range(nr-1):
        for j in range(na): a0=i*na+j;a1=i*na+(j+1)%na;T+=[[a0,a0+na,a1+na],[a0,a1+na,a1]]
    N=np.tile(A(0,0,1),(len(P),1));return np.concatenate([P,N,N,np.array(K,float)],1).astype(np.float32),np.array(T,np.int32)
def tubemesh(P,r,col,seg=16):
    P=np.asarray(P,float);n=len(P);r=np.broadcast_to(np.asarray(r,float),(n,));t=norm(np.gradient(P,axis=0));u=np.zeros_like(P);v0=np.array([.03,.4,.9])
    for i in range(n): v0=v0-t[i]*(v0@t[i]);v0=v0/(np.linalg.norm(v0)+1e-9);u[i]=v0
    w=np.cross(t,u);a=np.linspace(0,2*np.pi,seg,endpoint=False);N=np.cos(a)[None,:,None]*u[:,None]+np.sin(a)[None,:,None]*w[:,None];V=(P[:,None]+N*r[:,None,None]).reshape(-1,3);N=N.reshape(-1,3);col=np.array(col,float);K=col.reshape(-1,3) if col.ndim==3 else np.repeat(col,seg,0) if col.ndim==2 else np.tile(col,(n*seg,1))
    i=np.arange(n-1)[:,None]*seg;j=np.arange(seg)[None];k=(j+1)%seg;a0=(i+j).ravel();a1=(i+k).ravel();T=np.concatenate([np.stack([a0,a1,a1+seg],1),np.stack([a0,a1+seg,a0+seg],1)])
    b=len(V);V=np.concatenate([V,P[:1],P[-1:]]);N=np.concatenate([N,-t[:1],t[-1:]]);K=np.concatenate([K,K[:1],K[-1:]]);jj=np.arange(seg);kk=(jj+1)%seg
    T=np.concatenate([T,np.stack([np.full(seg,b),kk,jj],1),np.stack([np.full(seg,b+1),(n-1)*seg+jj,(n-1)*seg+kk],1)]);return np.concatenate([V,N,N,K],1).astype(np.float32),T.astype(np.int32)
def mline(f,cy,w,fy,rr=.024,z0=1.2,col=(60,16,44)):
    x=np.linspace(-w,w,34);y=cy+np.array([fy(a/w) for a in x]);P=np.c_[x,y,surf(f,np.c_[x,y],z0)+.006];return tubemesh(P,rr*np.clip(1.15-np.abs(np.linspace(-1,1,34))**6*.6,.3,1.2),col,10)
def rbox(p,c,h,r): q=np.abs(p-A(*c))-(A(*h)-r);return np.linalg.norm(np.maximum(q,0),axis=1)+np.minimum(q.max(1),0)-r
_g=np.random.default_rng(8);_n=_g.random((64,64))
def vn(x,y):
    i=np.floor(x).astype(int);j=np.floor(y).astype(int);f=x-i;g=y-j;f=f*f*(3-2*f);g=g*g*(3-2*g);q=lambda a,b:_n[a%64,b%64];return (q(i,j)*(1-f)+q(i+1,j)*f)*(1-g)+(q(i,j+1)*(1-f)+q(i+1,j+1)*f)*g
def grid(nu,nv,pos,nor,col):
    u,v=np.meshgrid(np.linspace(0,1,nu),np.linspace(0,1,nv),indexing='ij');u=u.ravel();v=v.ravel();P=pos(u,v);N=nor(u,v);C=col(u,v,P);i=np.arange(nu-1)[:,None]*nv;j=np.arange(nv-1)[None];a=(i+j).ravel();T=np.concatenate([np.stack([a,a+nv,a+nv+1],1),np.stack([a,a+nv+1,a+1],1)]);g=(np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]])*N[T[:,0]]).sum()
    if g<0: T=T[:,::-1]
    return np.concatenate([P,N,N,C],1).astype(np.float32),T.astype(np.int32)
def smile(w,h): return (lambda a:(w*math.cos(a),(h*math.sin(a) if math.sin(a)<0 else h*.12*math.sin(a))+h*.35*math.cos(a)**2)),(lambda x,y:(255,110,130) if y<-h*.45 else (110,18,44))
def oval(w,h): return (lambda a:(w*math.cos(a),h*math.sin(a))),(lambda x,y:(255,96,120) if y<-h*.35 else (96,12,40))
def wob(w,h): return (lambda a:(w*np.sign(math.cos(a))*abs(math.cos(a))**.6,h*np.sign(math.sin(a))*abs(math.sin(a))**.7+.03*math.sin(math.cos(a)*9))),(lambda x,y:(70,24,52) if abs(((x/w*4+.5)%1)-.5)<.07 else (255,252,240))
for k in list(M):
    if k not in('duck','billu','billl','tongue','throat','ball','wing','foot','leg','puff'): del M[k]
M['blob']=sphere((0,0,0),1,W_,40,26)
M['lid']=mc(lambda p:np.maximum(np.linalg.norm(p,axis=1)-1.06,-p[:,1]),(-1.2,-.1,-1.2),(1.2,1.2,1.2),.07,W_)
def rb(p,h,r): q=np.abs(p)-(A(*h)-r);return np.linalg.norm(np.maximum(q,0),axis=1)+np.minimum(q.max(1),0)-r
GOLD=(255,206,70);LIN=A(96,20,52)
# ---------------- a suit with a zipper ----------------
SUIT={}
def suit(name,f,lo,hi,step,col,yt,yb,th=.10,side=1,sl=None,tooth=.085,k=.5,lin=LIN,z0=3.):
    """slit at x=0 from yb up to yt on the side z*side>0. SUIT[name]=(vertices, triangles, yt, yb, slit, reach, side)"""
    sl=sl or step*1.7
    def g(p): q=np.maximum(f(p),-(f(p)+th));s_=np.maximum(np.maximum(np.abs(p[:,0])-sl,p[:,1]-yt),np.maximum(yb-p[:,1],-side*p[:,2]));return np.maximum(q,-s_)
    def c(V,N):
        d=f(V);C=col(V,N) if callable(col) else np.tile(np.array(col,float),(len(V),1));t=(side*V[:,2]>0)*st(sl*2.6,sl*2.3,np.abs(V[:,0]))*(V[:,1]<yt+sl)*(V[:,1]>yb-sl);C=mixc(C,A(86,40,96),t);return mixc(C,np.array(lin,float),st(-.25*th,-.45*th,d))
    v,t=mc(g,lo,hi,step,c);P=[(v,t)];n=int((yt-yb)/tooth);ys=yb+(np.arange(n)+.5)*(yt-yb)/n
    def sz(x,y): lo_=0.;hi_=z0;fs=lambda z:f(A([x,y,side*z]))[0];return bis(fs,hi_)
    for i,y in enumerate(ys):
        s_=1 if i%2 else -1;x=s_*(sl+tooth*.18);z=sz(x,y);P.append(box((x,y,side*(z+.01)),(tooth*.95,tooth*.60,tooth*.8),GOLD))
    v,t=join(*P);SUIT[name]=(v,t,yt,yb,sl,k,side);M[name]=(v,t)
def bis(fs,hi):
    # outermost crossing along z
    z=np.linspace(hi,0,160);q=np.array([fs(a) for a in z]);i=int(np.argmax(q<0));a,b=z[max(0,i-1)],z[i]
    for _ in range(14):
        m=(a+b)/2
        if fs(m)<0: b=m
        else: a=m
    return b
def gap(y,ys,yt,A_,sl,top=0):
    """half width of the opening at height y; top: the upper end is free, so it is a V instead of a lens"""
    y=np.asarray(y,float);L=max(1e-3,yt-ys);v=np.clip((y-ys)/L,0,1);return -sl*.85*(1-st(0,.1,v)*(y<yt+.02))+A_*(np.sin(pi*v)**.65 if not top else np.sin(pi/2*v)**.8)*((y<=yt) if not top else 1)
def unzip(name,ys,A_,top=0):
    v,t,yt,yb,sl,k,side=SUIT[name];V=v.copy();x,y,z=v[:,:3].T.astype(float);w=np.exp(-(np.abs(x)/k)**2)*st(-.05,.15,side*z);g=gap(y,ys,yt,A_,sl,top)*(y>yb-sl*1.2)*(y<yt+sl*1.2);V[:,0]+=(np.sign(x)*g*w);V[:,2]+=side*np.maximum(g,0)*.25*w;return V.astype(np.float32),t
# the slider: a little housing with a big ring tab. Hangs down from y=0
M['slid']=join(box((0,0,.03),(.20,.22,.13),(255,190,40)),box((0,.02,.11),(.10,.10,.06),(255,226,120)))
M['tab']=mc(lambda p:np.maximum(np.maximum(cap(p*A(1,1,1),(0,-.06,0),(0,-.42,0),.085,.135),np.abs(p[:,2])-.035),-cap(p,(0,-.40,0),(0,-.43,0),.062)),(-.2,-.62,-.08),(.2,.08,.08),.013,(255,208,60))
# ---------------- the monster ----------------
PG=A(176,62,226);PD=A(120,32,176);PL_=A(255,176,120)
def mon(p):
    d=smin(ell(p,(0,1.45,0),(1.28,1.25,1.02)),ell(p,(0,2.95,.10),(1.34,1.12,1.04)),.36)
    for s in(-1,1):
        for(x,y,X,Y,r) in((1.0,1.0,1.44,.78,.20),(1.10,1.45,1.52,1.36,.20),(1.12,2.5,1.66,2.34,.22),(1.14,2.95,1.70,2.98,.22)): d=smin(d,cap(p,(s*x,y,-.05),(s*X,Y,-.08),r,.02),.06)
    for x,X,Y in((-.42,-.62,4.28),(-.15,-.22,4.52),(.15,.20,4.56),(.42,.60,4.30)): d=smin(d,cap(p,(x,3.85,.0),(X,Y,.0),.17,.015),.06)
    return d
MO=((0,2.66,1.02),(.98,.70,.80))
def mono(p): return -smin(-mon(p),ell(p,*MO),.07)
def monc(V,N):
    x,y,z=V.T;C=np.tile(PG,(len(V),1));C=mixc(C,PL_,st(.72,.64,np.hypot(x/1.15,(y-1.15)/1.05)+.03*np.sin(np.arctan2(y-1.1,x)*16))*(z>0))
    for a,b,r in((-1.0,2.0,.20),(-1.2,3.1,.17),(1.05,1.95,.18),(1.2,3.25,.16),(.95,3.72,.13),(-.95,3.75,.15),(0,4.02,.14)): C=mixc(C,PD,st(r,r-.03,np.hypot(x-a,y-b)))
    i=mixc(np.tile(A(232,44,84),(len(V),1)),A(70,6,38),st(.95,.45,z));return mixc(C,i,st(.05,.012,ell(V,*MO)))
suit('mon',mono,(-1.85,.10,-1.2),(1.85,4.7,1.35),.040,monc,1.72,.42,th=.13,tooth=.13,k=.62)
def teeth():
    o=[];c,r=MO
    for n,s in((6,1),(5,-1)):
        for i in range(n):
            u=(i+.5)/n*2-1;x=u*r[0]*.80;y=c[1]+s*r[1]*math.sqrt(1-(x/r[0])**2)*.99;l=(.36 if s>0 else .30)*(1.25 if abs(u)>.5 and abs(u)<.8 else 1);z=float(bis(lambda q:mon(A([x,y+s*.05,q]))[0],2.))-.10;o.append(move(mc(lambda p:cap(p,(0,s*.1,0),(0,-s*l,0),.135,.025),(-.18,-.55,-.18),(.18,.55,.18),.026,(255,252,232)),(x,y,z)))
    return join(*o)
M['mteeth']=teeth();M['mtong']=mc(lambda p:ell(p,(0,0,0),(.50,.16,.62)),(-.6,-.25,-.7),(.6,.25,.7),.035,(255,112,140))
def horn(s): P=bzz((s*.80,3.62,0),(s*1.25,3.80,0),(s*1.72,3.95,.05),(s*1.62,4.62,.10),16);return tubemesh(P,np.linspace(.25,.02,16),[(255,190,60) if i%4<2 else (255,232,150) for i in range(16)],16)
def bzz(a,b,c,d,n): u=np.linspace(0,1,n)[:,None];a,b,c,d=(np.array(q,float) for q in(a,b,c,d));return a*(1-u)**3+3*b*u*(1-u)**2+3*c*u*u*(1-u)+d*u**3
M['mhorn']=join(horn(-1),horn(1))
def foot_(p):
    d=ell(p,(0,.20,.10),(.40,.27,.48))
    for x in(-.25,0,.25): d=smin(d,ell(p,(x,.15,.50-abs(x)*.25),(.16,.16,.20)),.05)
    return np.maximum(d,-p[:,1])
M['mfoot']=mc(foot_,(-.5,-.03,-.45),(.5,.55,.8),.024,W_)
M['claws']=join(*[move(sphere((0,0,0),(.06,.07,.13),(255,246,214),12,8),(x,.15,.70-abs(x)*.25)) for x in(-.25,0,.25)])
def hand(p):   # along +y
    d=ell(p,(0,.10,0),(.25,.25,.18))
    for a in(-.55,-.05,.45): d=smin(d,cap(p,(.16*math.sin(a),.16,0),(.42*math.sin(a),.14+.34*math.cos(a),.02),.10,.085),.04)
    return smin(d,cap(p,(.12,.05,.05),(.32,.12,.12),.09,.08),.04)
M['hand']=mc(hand,(-.45,-.2,-.3),(.5,.65,.3),.024,W_)
M['hclaw']=join(*[move(mc(lambda p:cap(p,(0,0,0),(0,.24,.03),.07,.012),(-.1,-.1,-.1),(.1,.3,.1),.02,(255,246,214)),(.42*math.sin(a),.20+.34*math.cos(a),.05),rz=-a) for a in(-.55,-.05,.45)])
# ---------------- what was in it: a bunny in his underwear ----------------
BW=A(255,248,240);BP=A(255,160,186)
def bun(p):
    d=smin(ell(p,(0,.42,0),(.34,.36,.28)),ell(p,(0,.98,.03),(.42,.37,.36)),.06)
    for s in(-1,1):
        d=smin(d,np.maximum(cap(p,(s*.17,1.25,-.02),(s*.27,1.92,-.06),.12,.125),np.abs(p[:,2]+.04)-.08),.05)
        d=smin(d,cap(p,(s*.16,.16,0),(s*.17,.06,.06),.13,.10),.05);d=smin(d,ell(p,(s*.18,.05,.13),(.13,.08,.22)),.04)
    d=smin(d,ell(p,(0,.30,-.30),(.13,.13,.13)),.03);return np.maximum(d,-p[:,1])
def bunc(V,N):
    x,y,z=V.T;C=np.tile(BW,(len(V),1))
    for s in(-1,1): C=mixc(C,BP,(z>-.05)*(N[:,2]>.2)*st(.075,.05,np.abs((s*x-.17)-(y-1.25)*.15))*(y>1.36)*(y<1.92));C=mixc(C,BP,st(.085,.06,np.hypot(s*x-.28,(y-.88)*1.3))*(z>.1))
    sh=st(.13,.14,y+.05*np.abs(x))*st(.43,.42,y);C=mixc(C,A(60,130,255),sh);C=mixc(C,A(255,232,80),sh*st(.040,.030,np.hypot((x*6+.5*np.floor(y*9))%1-.5,(y*9)%1-.5)/6.5));return mixc(C,W_,st(.395,.40,y)*st(.44,.435,y))
M['bun']=mc(bun,(-.55,-.03,-.5),(.55,2.1,.45),.0165,bunc)
M['bnose']=sphere((0,.93,.395),(.055,.04,.035),(255,110,150),14,10);M['bteeth']=box((0,.78,.375),(.13,.10,.04),(255,255,250))
# ---------------- what was in the flower: a hippo in a swimsuit ----------------
HG=A(255,142,160);HD=A(236,96,128)
def hip(p):
    d=smin(ell(p,(0,1.55,0),(1.34,1.22,1.08)),ell(p,(0,3.02,.02),(.92,.82,.80)),.22);d=smin(d,ell(p,(0,2.72,.72),(1.04,.60,.72)),.14)
    for s in(-1,1):
        d=smin(d,ell(p,(s*.46,2.98,1.24),(.26,.20,.20)),.08);d=smin(d,np.maximum(cap(p,(s*.62,3.62,-.05),(s*.80,3.92,-.05),.19,.16),np.abs(p[:,2]+.05)-.13),.06);d=smin(d,cap(p,(s*.62,.60,.05),(s*.62,.22,.10),.44,.42),.12)
    return np.maximum(d,-p[:,1])
def hipc(V,N):
    x,y,z=V.T;C=np.tile(HG,(len(V),1));C=mixc(C,A(255,196,200),st(1.,.9,np.sqrt((x/1.02)**2+((y-2.72)/.58)**2))*(z>.55))
    for s in(-1,1): C=mixc(C,A(120,24,64),st(.10,.075,np.hypot(s*x-.44,(y-3.02)*1.2))*(z>1.1));C=mixc(C,HD,(z>-.02)*(y>3.68)*st(.12,.09,np.hypot(s*x-.73,y-3.80)))
    b=2.16+.10*np.abs(x)-.25*(np.abs(x)<.3);su=st(.72,.74,y)*st(b+.02,b,y);C=mixc(C,np.where((((y*2.9)%1)<.5)[:,None],A(40,80,220),A(255,255,255)),su);return C
M['hip']=mc(hip,(-1.6,-.03,-1.25),(1.6,4.2,1.6),.040,hipc)
M['hteeth']=join(*[move(mc(lambda p:rb(p,(.10,.13,.07),.05),(-.14,-.18,-.12),(.14,.18,.12),.02,(255,250,232)),(s*.36,2.40,1.30)) for s in(-1,1)])
# ---------------- the flower, 1.5 high, its face is a ball at y=1.15 ----------------
def petals(n,r,l,w,c): return join(*[move(sphere((0,0,0),(w,l,.045),c,14,10),(math.sin(a)*r,math.cos(a)*r,-.10),rz=-a) for a in np.arange(n)*2*pi/n])
M['petal']=petals(10,.50,.26,.155,(255,255,255))
M['stem']=join(tubemesh(bzz((0,0,0),(.10,.4,0),(-.08,.7,0),(0,1.1,-.10),14),.065,(80,180,70),10),*[move(sphere((0,0,0),(.27,.085,.05),(104,206,84),16,8),(s*.25,.34+.1*s,0),rz=s*.5) for s in(-1,1)])
suit('flo',lambda p:np.linalg.norm(p/A(1,1,.72),axis=1)*.9-.36,(-.5,-.5,-.4),(.5,.5,.4),.0155,(255,206,50),.335,-.335,th=.045,tooth=.075,k=.20,z0=1.)
# ---------------- the sun and what was in it ----------------
def sun(p):
    d=np.linalg.norm(p,axis=1)-1
    for i in range(12): a=(i+.5)*pi/6;q=A(math.sin(a),math.cos(a),0);d=smin(d,cap(p,q*.92,q*1.42,.21,.03),.05)
    return d
def sunc(V,N): r=np.hypot(V[:,0],V[:,1]);C=mixc(np.tile(A(255,172,36),(len(V),1)),A(246,92,34),st(1.0,1.08,r));return mixc(C,A(255,104,84),sum(st(.16,.12,np.hypot(s*V[:,0]-.58,(V[:,1]+.12)*1.3)) for s in(-1,1))*(V[:,2]>0))
suit('sun',sun,(-1.5,-1.5,-1.1),(1.5,1.5,1.1),.032,sunc,.90,-.90,th=.09,tooth=.115,k=.60,z0=2.)
def moonc(V):
    C=np.tile(A(246,244,220),(len(V),1));n=norm(V)
    for c,r in(((-.75,.35,.55),.20),((.80,-.35,.5),.20),((-.3,-.86,.4),.19),((-.86,-.25,.42),.12),((.45,-.72,.5),.11),((.86,.2,.4),.12)): a=np.arccos(np.clip(n@norm(A(*c)),-1,1))/r;C=mixc(C,A(206,208,206),st(1.,.9,a))
    return C
M['moon']=sphere((0,0,0),1,W_,90,60);v,t=M['moon'];v[:,9:12]=moonc(v[:,:3].astype(float))
def capm():
    n=44;P=bzz((0,.62,-.10),(.02,1.55,-.10),(-.75,1.72,0),(-1.10,1.02,.25),n);u=np.linspace(0,1,n);r=.74*(1-u)**.72+.04;K=np.array([(74,92,230) if int(q*6.0)%2==0 else (150,214,255) for q in u],float);return join(tubemesh(P,r,K,30),tubemesh([(.76*math.cos(a),.62,.74*math.sin(a)-.04) for a in np.linspace(0,2*pi,50)],.11,(255,255,255),12),sphere((-1.12,.92,.27),.18,(255,255,255),20,14))
M['cap']=capm()
# ---------------- what was in the sky ----------------
OG=A(255,132,40)
def gia(p):
    d=smin(ell(p,(0,3.0,0),(2.3,2.25,1.6)),ell(p,(0,.0,0),(2.9,2.0,1.6)),.7)
    for s in(-1,1): d=smin(d,np.maximum(cap(p,(s*1.9,4.0,0),(s*2.75,4.65,0),.42,.22),np.abs(p[:,2])-.30),.12)
    return d
def giac(V,N):
    x,y,z=V.T;C=np.tile(OG,(len(V),1))
    for a,b,r in((-1.6,3.9,.26),(1.75,3.5,.24),(-1.95,2.6,.20),(1.5,4.4,.18),(-.9,4.85,.2)): C=mixc(C,A(224,84,30),st(r,r-.04,np.hypot(x-a,y-b)))
    for s in(-1,1): C=mixc(C,A(255,90,110),st(.48,.34,np.hypot(s*x-1.45,(y-1.95)*1.35))*(z>.3))
    su=st(.72,.68,y-.35*np.abs(x)**.8+.35);C=mixc(C,W_,su);return mixc(C,A(255,70,120),su*st(.16,.13,np.hypot((x*1.25+.5*np.floor(y*1.25))%1-.5,(y*1.25)%1-.5)/1.25))
M['gia']=mc(gia,(-3.1,-1.9,-1.8),(3.1,5.4,1.8),.065,giac)
M['curl']=join(lathe([(.001,-.55),(.30,-.55),(.30,.55),(.001,.55)],24,(255,110,190)),*[lathe([(.30,y-.05),(.34,y),(.30,y+.05)],24,(255,180,220)) for y in(-.4,-.13,.13,.4)])
M['iris']=(lambda a:(lambda P,K:fix(P,np.tile(A(0,0,1),(len(P),1)),np.tile(A(0,0,1),(len(P),1)),K,np.array([[0,i+1,(i+1)%60+1] for i in range(60)])))(np.r_[[(0,0,0)],np.c_[np.cos(a),np.sin(a),0*a]],np.tile(A(60,210,120),(61,1))))(np.arange(60)*2*pi/60)
# ---------------- mouths ----------------
for k,f,cy,c,z,e in(('b_o',bun,.80,oval(.085,.095),1.,.78),('b_aah',bun,.79,oval(.15,.17),1.,.84),('b_grin',bun,.80,smile(.17,.13),1.,.82),('g_o',gia,1.45,oval(.34,.36),3.,.86),('g_aah',gia,1.40,oval(.80,.72),3.,.9),('s_grin',lambda p:np.linalg.norm(p,axis=1)-1,-.36,smile(.34,.26),2.,.86),('s_o',lambda p:np.linalg.norm(p,axis=1)-1,-.40,oval(.17,.20),2.,.82),('h_o',hip,2.50,oval(.26,.20),3.,.84)): M[k]=decal(f,cy,*c,z,.014,edge=e,nr=34,na=160)
M['b_wav']=mline(bun,.80,.13,lambda u:.022*math.sin(u*9),.017,1.);M['h_line']=mline(hip,2.50,.42,lambda u:.06*math.sin(u*8),.035,3.);M['m_line']=mline(lambda p:np.linalg.norm(p,axis=1)-1,-.36,.20,lambda u:.03*math.sin(u*8),.035,2.)
# ---------------- the duck as a suit: the zipper is on his back ----------------
suit('dkz',duck_sdf,(-.40,.0,-.52),(.40,1.13,.42),.0115,lambda V,N:duck_col(V,N),.93,.53,th=.035,side=-1,tooth=.05,k=.15,z0=1.)
_zb=lambda y:-bis(lambda q:duck_sdf(A([0,y,-q]))[0],1.)
DZ=[(y,_zb(y)) for y in np.linspace(.90,.60,9)]
M['dteeth']=join(*[box(((.018 if i%2 else -.018),y,z-.004),(.045,.030,.035),GOLD) for i,(y,z) in enumerate((q,_zb(q)) for q in np.linspace(.90,.60,9))],tubemesh([(0,y,z+.012) for y,z in DZ],.035,(86,40,96),8))
# ---------------- the ground: felt patches sewn together; a tree, a bush ----------------
def ground():
    R_=60.;n=420;x=np.linspace(-17,17,n);z=np.linspace(-20,9,int(n*.8));X,Z=np.meshgrid(x,z,indexing='ij');Y=np.sqrt(R_**2-X**2-Z**2)-R_;u=X+.25*Z;w=Z*.9-.2*X;S=3.1;i=np.floor(u/S);j=np.floor(w/S+.5*(i%2));pu=(u/S)%1;pw=(w/S+.5*(i%2))%1;e=np.minimum(np.minimum(pu,1-pu),np.minimum(pw,1-pw))*S;h=(np.sin(i*12.9+j*78.2)*43758.5)%1;C=np.stack([np.interp(h,[0,.33,.66,1],q) for q in([86,112,70,140],[196,214,182,220],[84,92,96,84])],-1)
    al=np.where(np.minimum(pu,1-pu)<np.minimum(pw,1-pw),pw,pu)*S;dash=((al*3.0)%1<.58)&(np.abs(e-.16)<.030);C=np.where((e<.035)[...,None],A(40,110,60),C);C=np.where(dash[...,None],A(236,255,190),C)
    P=np.stack([X,Y-.0,Z],-1).reshape(-1,3);N=norm(np.stack([X,Y+R_,Z],-1).reshape(-1,3));ny=len(z);a=(np.arange(n-1)[:,None]*ny+np.arange(ny-1)[None]).ravel();T=np.concatenate([np.stack([a,a+1,a+ny+1],1),np.stack([a,a+ny+1,a+ny],1)]);g=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]])
    if g[:,1].sum()<0: T=T[:,::-1]
    return np.concatenate([P,N,N,C.reshape(-1,3)],1).astype(np.float32),T.astype(np.int32)
M['earth']=ground()
def crown(p):
    d=ell(p,(0,2.9,0),(1.15,1.05,.9))
    for a in np.arange(7)*2*pi/7: d=smin(d,np.linalg.norm(p-A(1.0*math.cos(a),2.85+.85*math.sin(a),.05),axis=1)-.52,.10)
    return d
M['crown']=mc(crown,(-1.8,1.2,-1.1),(1.8,4.5,1.1),.055,lambda V,N:mixc(np.tile(A(40,170,110),(len(V),1)),A(90,210,120),st(.1,-.1,np.sin(V[:,0]*4)+np.sin(V[:,1]*4+1)-.7)))
M['trunk']=tubemesh([(0,-.1,0),(0,.8,0),(0,2.2,0)],[.34,.24,.20],(176,104,70),14)
def tree_zip(): return join(*[box(((.05 if i%2 else -.05),y,bis(lambda q:crown(A([0,y,q]))[0],2.)+.02),(.13,.08,.1),GOLD) for i,y in enumerate(np.linspace(3.7,2.1,15))])
M['tzip']=tree_zip()
M['bush']=mc(lambda p:np.maximum(smin(smin(ell(p,(0,.3,0),(.9,.62,.6)),ell(p,(-.7,.2,.1),(.55,.45,.5)),.1),ell(p,(.7,.2,.1),(.6,.5,.5)),.1),-p[:,1]-.1),(-1.4,-.15,-.8),(1.4,1.1,.8),.045,(56,182,120))
NT=34
for i in range(NT): M['tube%d'%i]=tubemesh([[0,0,0],[0,.5,0],[0,1,0]],1,W_)
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<250
if __name__=='__main__':
    for k,(v,t) in M.items():
        if k[:4]!='tube': print(k,len(v),len(t),end=' | ')
