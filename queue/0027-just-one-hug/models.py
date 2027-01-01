"""Models for this film: a cactus who wants a hug and a world of balloons (a twisted dog, an elephant, trees, a bouncy castle, a sun, the planet itself), and the spiky thing in the sky.
Everybody stands on y=0 and faces +z."""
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
def decal(f,cy,curve,col,z0,off=.008,nr=30,na=120,ink=(52,14,40),edge=.86):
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
    w=np.cross(t,u);a=np.linspace(0,2*np.pi,seg,endpoint=False);N=np.cos(a)[None,:,None]*u[:,None]+np.sin(a)[None,:,None]*w[:,None];V=(P[:,None]+N*r[:,None,None]).reshape(-1,3);N=N.reshape(-1,3);col=np.array(col,float);K=col.reshape(-1,3) if col.ndim==3 else np.repeat(col,seg,0) if col.ndim==2 else np.tile(col,(n*seg,1))
    i=np.arange(n-1)[:,None]*seg;j=np.arange(seg)[None];k=(j+1)%seg;a0=(i+j).ravel();a1=(i+k).ravel();T=np.concatenate([np.stack([a0,a1,a1+seg],1),np.stack([a0,a1+seg,a0+seg],1)])
    b=len(V);V=np.concatenate([V,P[:1],P[-1:]]);N=np.concatenate([N,-t[:1],t[-1:]]);K=np.concatenate([K,K[:1],K[-1:]]);jj=np.arange(seg);kk=(jj+1)%seg
    T=np.concatenate([T,np.stack([np.full(seg,b),kk,jj],1),np.stack([np.full(seg,b+1),(n-1)*seg+jj,(n-1)*seg+kk],1)]);return np.concatenate([V,N,N,K],1).astype(np.float32),T.astype(np.int32)
def spikes(P,D,L,r,C=(255,246,214),n=6,tip=None):
    """cones at P along D, all in one mesh"""
    P=np.asarray(P,float);D=norm(np.asarray(D,float));m=len(P);L=np.broadcast_to(np.asarray(L,float),(m,));r=np.broadcast_to(np.asarray(r,float),(m,));h=np.where(np.abs(D[:,1:2])<.9,A(0,1,0)[None],A(1,0,0)[None]);u=norm(np.cross(D,h));w=np.cross(D,u);a=np.arange(n)*2*pi/n
    N=np.cos(a)[None,:,None]*u[:,None]+np.sin(a)[None,:,None]*w[:,None];B=P[:,None]+N*r[:,None,None];E=P[:,None]+N*r[:,None,None]*.06+(D*L[:,None])[:,None];NN=norm(N+D[:,None]*(r/L)[:,None,None]);V=np.concatenate([B,E],1).reshape(-1,3);N2=np.concatenate([NN,NN],1).reshape(-1,3);C=np.asarray(C,float);tip=C if tip is None else np.asarray(tip,float)
    K=np.tile(np.concatenate([np.tile(C,(n,1)),np.tile(tip,(n,1))]),(m,1));j=np.arange(n);k=(j+1)%n;T=np.concatenate([np.stack([j,k,k+n],1),np.stack([j,k+n,j+n],1),np.stack([np.full(n-2,n),n+np.arange(1,n-1),n+np.arange(2,n)],1)]);p=V[:2*n];c=np.cross(p[T[0,1]]-p[T[0,0]],p[T[0,2]]-p[T[0,0]])@N2[0]
    if c<0: T=T[:,::-1]
    T=(T[None]+np.arange(m)[:,None,None]*2*n).reshape(-1,3);return np.concatenate([V,N2,N2,K],1).astype(np.float32),T.astype(np.int32)
def knot(c,d,s,C):   # the tied end of a balloon
    v,t=lathe([(.001,-.1),(.30,0),(.34,.16),(.20,.30),(.30,.42),(.62,.80),(.50,.84),(.001,.60)],18,C);d=norm(A(*d));h=A(1,0,0) if abs(d[0])<.8 else A(0,0,1);u=norm(np.cross(d,h));w=np.cross(u,d);R=np.stack([u,d,w],1);v=v.copy();v[:,:3]=(v[:,:3]*s)@R.T+A(*c)
    for k in(3,6): v[:,k:k+3]=v[:,k:k+3]@R.T
    return v,t
def rot(m,R,c):
    v,t=m;v=v.copy();c=A(*c);v[:,:3]=(v[:,:3]-c)@R.T+c
    for k in(3,6): v[:,k:k+3]=v[:,k:k+3]@R.T
    return v,t
for k in list(M):
    if k not in('ball','puff'): del M[k]
M['blob']=sphere((0,0,0),1,W_,40,26)
M['lid']=mc(lambda p:np.maximum(np.linalg.norm(p,axis=1)-1.06,-p[:,1]),(-1.2,-.1,-1.2),(1.2,1.2,1.2),.07,W_)
M['heart']=mc(lambda p:np.minimum(cap(p,(-.30,.28,0),(0,-.50,0),.36,.06),cap(p,(.30,.28,0),(0,-.50,0),.36,.06)),(-.8,-.8,-.45),(.8,.8,.45),.045,(255,70,110))
def scrap():   # a torn piece of rubber, bent
    g=np.random.default_rng(1);n=9;a=np.arange(n)*2*pi/n;r=g.uniform(.5,1.,n);V=[(0,0,0)]+[(r[i]*math.cos(a[i]),r[i]*.7*math.sin(a[i]),.35*(r[i]*math.cos(a[i]))**2) for i in range(n)];T=[[0,i+1,(i+1)%n+1] for i in range(n)];V=A(*V) if 0 else np.array(V);o=[]
    for s in(1,-1):
        N=np.tile(A(0,0,s),(len(V),1));t=np.array(T) if s>0 else np.array(T)[:,::-1];O=norm(V*A(1,1,0)+A(1e-4,0,s*.3));o.append((np.concatenate([V+A(0,0,s*.02),N,O,np.tile(W_,(len(V),1))],1).astype(np.float32),t.astype(np.int32)))
    return join(*o)
M['scrap']=scrap()
# ---------------- the cactus ----------------
CG=A(74,200,92);CD=A(28,146,84);CL_=A(150,232,110)
def cbody(p):
    a=np.arctan2(p[:,0],p[:,2]);fr=1-st(.75,1.25,np.abs(a));rb=.045*np.cos(11*a)*(1-.85*fr);d=cap(p,(0,.86,0),(0,1.92,0),.62,.56);return d-rb*st(.0,.35,np.hypot(p[:,0],p[:,2]))
def ccol(V,N):
    a=np.arctan2(V[:,0],V[:,2]);fr=1-st(.75,1.25,np.abs(a));c=np.cos(11*a);C=mixc(np.tile(CG,(len(V),1)),CD,st(-.35,-.8,c)*(1-fr));C=mixc(C,CL_,st(.66,.58,np.hypot(V[:,0]/.62,(V[:,1]-1.0)/.95))*(V[:,2]>0)*.55);return C
M['cbody']=mc(cbody,(-.8,.1,-.8),(.8,2.7,.8),.032,ccol)
def cspin():
    P=[];D=[]
    for j in range(11):
        a=j*2*pi/11
        for i,y in enumerate(np.linspace(.42,2.30,8)):
            y=y+.11*(j%2);af=abs((a+pi)%(2*pi)-pi)
            if af<.72 and y>1.02: continue
            p=A(math.sin(a),0,math.cos(a));e=(y-1.92)/.56 if y>1.92 else (y-.86)/.62 if y<.86 else 0.;e=max(-.95,min(.95,e));r=(.56 if y>1.92 else .62-.06*(y-.86)/1.06 if y>.86 else .62)*math.sqrt(1-e*e);d=p*math.sqrt(1-e*e)+A(0,e,0)
            for s in(-.35,.35): q=norm(d+s*np.cross(d,A(0,1,0)+p*.3)+A(0,.12*s,0));P.append(p*r+A(0,y,0));D.append(q)
    return spikes(P,D,.30,.035)
M['cspin']=cspin()
M['cfoot']=mc(lambda p:np.maximum(ell(p,(0,.10,.08),(.22,.17,.30)),-p[:,1]),(-.3,-.05,-.3),(.3,.35,.45),.03,CD)
def flower():
    o=[]
    for i in range(6): a=i*pi/3;o.append(sphere((.17*math.cos(a),.05,.17*math.sin(a)),(.13,.06,.13),(255,92,160),14,9))
    return join(*o,sphere((0,.08,0),(.10,.08,.10),(255,226,70),14,9))
M['flower']=flower()
TT=(255,252,240)
def smile(w,h): return (lambda a:(w*math.cos(a),(h*math.sin(a) if math.sin(a)<0 else h*.12*math.sin(a))+h*.35*math.cos(a)**2)),(lambda x,y:(255,110,130) if y<-h*.45 else (110,18,44))
def sadm(w,h): return (lambda a:(w*math.cos(a),h*math.sin(a)*.42-h*1.5*math.cos(a)**2+.035*math.sin(math.cos(a)*10))),(lambda x,y:(60,18,44))
def oval(w,h): return (lambda a:(w*math.cos(a),h*math.sin(a))),(lambda x,y:(255,96,120) if y<-h*.35 else (96,12,40))
def wob(w,h): return (lambda a:(w*np.sign(math.cos(a))*abs(math.cos(a))**.6,h*np.sign(math.sin(a))*abs(math.sin(a))**.7+.03*math.sin(math.cos(a)*9))),(lambda x,y:(70,24,52) if abs(((x/w*4+.5)%1)-.5)<.07 else TT)
for k,c,e in(('c_hope',smile(.17,.15),.80),('c_joy',smile(.27,.34),.88),('c_sad',sadm(.17,.065),.5),('c_gasp',oval(.13,.16),.80),('c_scr',oval(.24,.34),.88),('c_wob',wob(.24,.085),.76),('c_bliss',sadm(.17,-.065),.5)): M[k]=decal(cbody,1.40,*c,1.2,.012,edge=e)
# ---------------- balloon people. White where the film gives the colour ----------------
def sau(a,b,r): a=A(*a);b=A(*b);L=np.linalg.norm(b-a);m=(a+b)/2;d=(b-a)/L;v,t=sphere((0,0,0),(r,L/2+r*.55,r),W_,26,18);h=A(1,0,0) if abs(d[0])<.8 else A(0,0,1);u=norm(np.cross(d,h));w=np.cross(u,d);R=np.stack([u,d,w],1);v=v.copy();v[:,:3]=v[:,:3]@R.T+m;v[:,3:6]=v[:,3:6]@R.T;v[:,6:9]=v[:,6:9]@R.T;return v,t
M['dbody']=join(*[sau((g*.19,.14,z),(g*.17,.58,z*.92),.155) for g in(-1,1) for z in(-.62,.36)],sau((0,.74,-.50),(0,.76,.26),.225),sau((0,.84,.36),(0,1.16,.46),.165),sau((0,.84,-.70),(0,1.22,-.92),.115),knot((0,1.30,-.97),(0,1,-.35),.14,W_))
M['dhead']=join(sau((0,1.34,.50),(0,1.42,1.16),.215),*[sau((g*.17,1.42,.42),(g*.34,1.86,.26),.135) for g in(-1,1)],sphere((0,1.47,1.43),(.10,.085,.08),A(30,20,40),16,10))
M['djaw']=join(sau((0,1.20,.56),(0,1.20,1.02),.135),sphere((0,1.29,.84),(.095,.05,.27),A(255,90,120),16,10))
M['dmouth']=sphere((0,1.28,.62),(.17,.17,.20),A(110,12,44),18,12)
M['ebody']=join(sphere((0,1.50,-.1),(1.02,.98,1.22),W_,44,30),*[sau((g*.56,.20,z),(g*.52,.95,z*.9),.33) for g in(-1,1) for z in(-.80,.56)],knot((0,1.45,-1.30),(0,-.1,-1),.34,W_))
M['ehead']=join(sphere((0,2.15,1.12),(.74,.72,.66),W_,40,26),*[rot(sphere((g*.98,2.22,.92),(.60,.66,.13),W_,34,20),roty(-g*.45),(g*.55,2.2,.95)) for g in(-1,1)])
M['crown']=join(sphere((0,2.25,0),(.95,1.05,.95),W_,40,26),knot((0,1.24,0),(0,-1,0),.26,W_));M['trunk']=sau((0,.05,0),(0,1.10,0),.16)
M['cloud']=join(*[sphere((x,y,z),r,W_,30,20) for x,y,z,r in((-.85,0,0,.55),(0,.22,.05,.78),(.88,.02,0,.58),(.35,-.18,.25,.5),(-.40,-.2,.2,.48))])
def castle():
    R_=A(255,92,92);Y_=A(255,214,60);o=[]
    for x in(-1.5,1.5):
        for z in(-.8,.8): o.append(sau((x,.1,z),(x,2.7,z),.52));o[-1][0][:,9:]=R_;c=lathe([(.001,1.25),(.10,1.18),(.62,.22),(.66,.08),(.55,0),(.001,0)],28,Y_);o.append(move(c,(x,2.95,z)))
    for i in range(5):
        y=.35+i*.42
        for z in(-.7,.7): w=sau((-1.3,y,z),(1.3,y,z),.27);w[0][:,9:]=A(90,150,255) if i%2 else A(250,250,255);o.append(w)
    return join(*o)
M['castle']=castle()
M['sun']=join(sphere((0,0,0),1,W_,54,36),*[sau((1.12*math.cos(a),1.12*math.sin(a),0),(1.55*math.cos(a),1.55*math.sin(a),0),.17) for a in np.arange(12)*pi/6+.26],knot((0,-1.0,0),(0,-1,0),.30,W_))
PK=A(255,92,158);PK2=A(255,150,196)
def planet(w):
    nr,ns=230,300;u=np.linspace(.0005,1,nr);th=pi*u**1.5*.9995;a=np.arange(ns)*2*pi/ns;V=np.stack([np.sin(th)[:,None]*np.sin(a),np.tile(np.cos(th)[:,None],(1,ns)),np.sin(th)[:,None]*np.cos(a)],-1).reshape(-1,3)
    C=np.tile(PK,(len(V),1));g=np.arange(220);y=1-2*(g+.5)/220;r=np.sqrt(1-y*y);q=np.stack([r*np.cos(g*2.39996),y,r*np.sin(g*2.39996)],1);d=np.full(len(V),9.);
    for c in q: d=np.minimum(d,np.linalg.norm(V-c,axis=1))
    C=mixc(C,PK2,st(.050,.045,d));N=V.copy()
    if w:
        q=V*5.;n=(np.sin(q[:,0]*2.1+2*np.sin(q[:,1]*1.3))*np.sin(q[:,1]*2.6+1.7*np.sin(q[:,2]*1.1))+np.sin(q[:,2]*2.9+q[:,0]*1.2)*.6);V=V*(1+w*.16*n)[:,None]
    i=np.arange(nr-1)[:,None]*ns;j=np.arange(ns)[None];k=(j+1)%ns;a0=(i+j).ravel();a1=(i+k).ravel();T=np.concatenate([np.stack([a0,a1,a1+ns],1),np.stack([a0,a1+ns,a0+ns],1)])
    if w: c=np.cross(V[T[:,1]]-V[T[:,0]],V[T[:,2]]-V[T[:,0]]);N=np.zeros_like(V);[np.add.at(N,T[:,z],c) for z in range(3)];N=norm(N);N=N*np.sign((N*V).sum(1))[:,None]
    return join(fix(V,N,N,C,T),knot((0,-.99,0),(0,-1,0),.22,PK))
M['pl0']=planet(0);M['pl1']=planet(.5);M['pl2']=planet(1.)
# ---------------- the thing in the sky. Radius 1, centre at the origin ----------------
UP=A(132,60,214);UF=A(176,110,250)
def ub(p): return ell(p,(0,0,0),(1,.97,.95))
def uskin(V,N): return mixc(np.tile(UP,(len(V),1)),UF,st(.78,.70,np.hypot(V[:,0]/.95,(V[:,1]+.05)/.85))*(V[:,2]>0))
UM=((0,-.28,.95),(.60,.36,.62))
def uo(p): return -smin(-ub(p),ell(p,*UM),.05)
def upaint(V,N):
    C=uskin(V,N);g=ell(V,*UM);return mixc(C,mixc(np.tile(A(226,40,92),(len(V),1)),A(70,4,46),st(.90,.55,V[:,2])),st(.040,.012,g))
M['uc']=mc(ub,(-1.1,)*3,(1.1,)*3,.036,uskin);M['uo']=mc(uo,(-1.1,)*3,(1.1,)*3,.030,upaint)
def uspin():
    n=150;i=np.arange(n);y=1-2*(i+.5)/n;r=np.sqrt(1-y*y);P=np.stack([r*np.cos(i*2.39996),y,r*np.sin(i*2.39996)],1);k=(P[:,2]>.50)&(np.hypot(P[:,0]/1.02,P[:,1]/.88)<1);P=P[~k];g=np.random.default_rng(3);return spikes(P*.95,P,g.uniform(.34,.62,len(P)),.085,(150,84,232),8,(255,206,250))
M['uspin']=uspin()
def uteeth():
    P=[];D=[];L=[];c,r=UM
    for x,l,s in((-.44,.14,1),(-.28,.26,1),(-.10,.18,1),(.10,.18,1),(.28,.26,1),(.44,.14,1),(-.34,.16,-1),(-.17,.20,-1),(0,.14,-1),(.17,.20,-1),(.34,.16,-1)):
        y=c[1]+s*r[1]*math.sqrt(1-(x/r[0])**2);z=float(surf(ub,[(x,y+s*.03)],2.)[0]);P.append((x,y+s*.03,z-.06));D.append((0,-s,.12));L.append(l)
    return spikes(P,D,L,.085,(255,252,240),10)
M['uteeth']=uteeth()
for k,c,e in(('u_shy',smile(.15,.11),.74),('u_joy',smile(.34,.34),.90),('u_grr',sadm(.34,.06),.5),('u_gasp',oval(.12,.13),.8)): M[k]=decal(ub,-.26,*c,2.,.012,edge=e)
M['uhand']=join(sphere((0,0,0),(.24,.22,.18),UF,20,14),*[sau((x*.7,.12,.02),(x*1.25,.34,.04),.085) for x in(-.20,0,.20)]);M['uhand'][0][:,9:]=UF
def mline(f,cy,w,fy,rr=.024,z0=1.2):   # a mouth that is only a line
    x=np.linspace(-w,w,34);y=cy+np.array([fy(a/w) for a in x]);P=np.c_[x,y,surf(f,np.c_[x,y],z0)+.006];return tubemesh(P,rr*np.clip(1.15-np.abs(np.linspace(-1,1,34))**6*.6,.3,1.2),(60,16,44),10)
M['c_sad']=mline(cbody,1.36,.17,lambda u:.06-.13*u*u+.022*math.sin(u*9))
M['c_bliss']=mline(cbody,1.36,.17,lambda u:-.06+.13*u*u)
M['u_grr']=mline(ub,-.28,.34,lambda u:.05-.12*u*u,.03,2.)
NT=60
for i in range(NT): M['tube%d'%i]=tubemesh([[0,0,0],[0,.5,0],[0,1,0]],1,W_)
for i in range(12): M['spk%d'%i]=spikes([(0,0,0)],[(0,1,0)],1,.1)
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<250
if __name__=='__main__':
    for k,(v,t) in M.items():
        if k[:4]!='tube' and k[:3]!='spk': print(k,len(v),len(t),end=' | ')
