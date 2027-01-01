"""Models for this film: a world where everything is cake (a cow, a house, trees, a car, the sun, the ground itself), a pig who is not, and the one who holds the knife.
Everybody stands on y=0 and faces +z. cut(name, sdf, mesh, palette) splits any model at its own plane z=0: name_f and name_b, each with a cake face on the cut."""
import os,sys,glob,math,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
from meshes import M,ID,ell,cap,smin,mc,join,move,box,lathe,sphere,norm,rotx,roty,rotz,fix,flat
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
# ---------------- cake ----------------
_g=np.random.default_rng(8);_n=_g.random((64,64))
def vn(x,y):
    i=np.floor(x).astype(int);j=np.floor(y).astype(int);f=x-i;g=y-j;f=f*f*(3-2*f);g=g*g*(3-2*g);q=lambda a,b:_n[a%64,b%64];return (q(i,j)*(1-f)+q(i+1,j)*f)*(1-g)+(q(i,j+1)*(1-f)+q(i+1,j+1)*f)*g
CREAM=A(255,248,228);JAM=A(226,30,70)
def cake(x,y,pal,h,cr=.20,tx=1.):
    """colour of a cut face: sponges of the palette, height h each, cream (every second time jam) between them, crumbs and holes"""
    yy=y/h+.07*np.sin(x*3.1+1)+.04*np.sin(x*7.7);k=np.floor(yy).astype(int);u=yy-k;pal=np.array(pal,float);C=pal[k%len(pal)].copy();s=.5/h
    n=vn(x*26*tx,y*26*tx);n2=vn(x*11*tx+5,y*11*tx+9);C*=(.95+.11*n2)[:,None];C=mixc(C,C*.78,st(.72,.80,n));C=mixc(C,np.minimum(255,C*1.12+8),st(.30,.20,n));e=st(1-cr-.02,1-cr+.02,u);C=mixc(C,np.where((k%2==0)[:,None],CREAM,mixc(np.tile(CREAM,(len(x),1)),JAM,st(1-cr*.62-.02,1-cr*.62+.02,u))),e);return C
def clip(V,T,d):
    """the part of a mesh where d<0. V: n x 12"""
    V=V.astype(float);ins=d<0;c=ins[T].sum(1);keep=[T[c==3]];new=[];b=len(V);tr=[]
    for t in T[(c==1)|(c==2)]:
        poly=[]
        for i in range(3):
            a,e=t[i],t[(i+1)%3]
            if ins[a]: poly.append(('v',a))
            if ins[a]!=ins[e]: w=d[a]/(d[a]-d[e]);new.append(V[a]*(1-w)+V[e]*w);poly.append(('v',b));b+=1
        ix=[p[1] for p in poly];tr+=[[ix[0],ix[i],ix[i+1]] for i in range(1,len(ix)-1)]
    V=np.concatenate([V,np.array(new)]) if new else V;T=np.concatenate(keep+[np.array(tr)]) if tr else keep[0];u,i=np.unique(T,return_inverse=True);return V[u].astype(np.float32),i.reshape(-1,3).astype(np.int32)
def face(f,lo,hi,pal,h,step,rim,rw=.055,cr=.2):
    """the cake face of f in the plane z=0, looking along +z"""
    x=np.arange(lo[0],hi[0]+step,step);y=np.arange(lo[1],hi[1]+step,step);X,Y=np.meshgrid(x,y,indexing='ij');P=np.stack([X.ravel(),Y.ravel(),np.zeros(X.size)],1);d=f(P);C=mixc(cake(P[:,0],P[:,1]-lo[1],pal,h,cr),A(*rim),st(-rw-.008,-rw+.008,d));n=len(y);i=np.arange(len(x)-1)[:,None]*n;j=np.arange(n-1)[None];a=(i+j).ravel()
    T=np.concatenate([np.stack([a,a+n,a+n+1],1),np.stack([a,a+n+1,a+1],1)]);N=np.tile(A(0,0,1),(len(P),1));V=np.concatenate([P,N,N,C],1);return clip(V,T,d+.004)
def flipz(m): v,t=m;v=v.copy();v[:,5]*=-1;v[:,8]*=-1;return v,t[:,::-1]
HALF={}
def cut(name,f,lo,hi,step,col,pal,h=.3,rim=(255,250,240),fs=.022,cr=.2):
    """a whole model and its two halves"""
    m=mc(f,lo,hi,step,col);M[name]=m;c=face(f,lo,hi,pal,h,fs,rim,cr=cr)
    M[name+'_b']=clip(m[0],m[1],m[0][:,2]+1e-6);M[name+'_f']=clip(m[0],m[1],-m[0][:,2]+1e-6);M[name+'_cb']=c;M[name+'_cf']=flipz(c)
for k in list(M):
    if k not in('ball','puff'): del M[k]
M['blob']=sphere((0,0,0),1,W_,40,26)
M['lid']=mc(lambda p:np.maximum(np.linalg.norm(p,axis=1)-1.06,-p[:,1]),(-1.2,-.1,-1.2),(1.2,1.2,1.2),.07,W_)
M['crumb']=flat([[-1,-.8,-.9],[1,-.9,-.7],[.8,-.7,1],[-.9,-.9,.8],[-.7,.9,-.8],[.9,.8,-.9],[.7,1,.8],[-.8,.8,.9]],[[0,1,2,3],[4,7,6,5],[0,4,5,1],[1,5,6,2],[2,6,7,3],[3,7,4,0]],(255,255,255))
# cow: her face looks along +z, the cut goes through her belly
def cow(p):
    d=ell(p,(0,1.22,-.15),(.74,.66,1.12));d=smin(d,cap(p,(0,1.45,.65),(0,1.95,1.02),.40,.34),.18);h=smin(ell(p,(0,2.08,1.12),(.56,.52,.48)),ell(p,(0,1.84,1.50),(.43,.29,.30)),.10);d=smin(d,h,.08)
    for s in(-1,1):
        for z in(-.78,.52): d=smin(d,cap(p,(s*.40,1.0,z),(s*.42,.13,z),.20,.18),.08)
        d=smin(d,ell(p,(s*.72,2.20,1.00),(.27,.13,.10)),.05);d=smin(d,cap(p,(s*.33,2.45,1.02),(s*.46,2.78,1.04),.10,.045),.02)
    d=smin(d,cap(p,(0,1.5,-1.15),(0,.95,-1.48),.06,.055),.05);return np.maximum(smin(d,ell(p,(0,.85,-1.5),(.12,.19,.12)),.05),-p[:,1])
def cowc(V,N):
    C=np.tile(A(255,252,246),(len(V),1));s=np.sin(V[:,0]*3.1+1.2)*np.sin(V[:,1]*3.3+.4)+np.sin(V[:,2]*3.4+.9)*.9;C=mixc(C,A(70,52,74),st(.42,.47,s)*(V[:,2]<1.9)*(V[:,1]>.45));C=mixc(C,A(255,168,182),st(.02,-.02,ell(V,(0,1.80,1.56),(.47,.30,.34))-.02));C=mixc(C,A(74,54,70),st(.27,.24,V[:,1]));C=mixc(C,A(250,226,160),((V[:,1]>2.56))*1.);return C
cut('cow',cow,(-1.1,-.02,-1.75),(1.1,2.95,2.0),.040,cowc,[(255,150,176),(255,196,206)],.30,cr=.24)
M['cowmouth']=mline(cow,1.74,.20,lambda u:-.03+.06*u*u,.022,2.4)
def house(p):
    b=rbox(p,(0,.85,0),(1.25,.90,1.15),.06);y=p[:,1]-1.55;r=np.maximum(np.abs(p[:,0])*.80+y*.60-.98,np.maximum(np.abs(p[:,2])-1.38,-y))-.05;r=np.maximum(r,-(y+.02));c=rbox(p,(.72,2.55,-.30),(.20,.62,.24),.04);return np.maximum(np.minimum(np.minimum(b,r),c),-p[:,1])
def housec(V,N):
    C=np.tile(A(255,238,206),(len(V),1));x,y,z=V.T;rf=(y>1.50);C=mixc(C,A(240,70,66),rf*1.);sc=np.abs(((x*1.0+.5*np.floor(y*3.2))%1.)-.5);C=mixc(C,A(206,44,54),rf*(N[:,2]<.8)*st(.10,.03,np.abs((y*3.2)%1.-.12-.5*sc)));C=mixc(C,A(255,238,206),(rf&(z>1.2)&(np.abs(N[:,2])>.8)&(np.abs(x)*.80+(y-1.55)*.60<.84))*1.)
    C=mixc(C,A(214,120,92),((np.abs(x-.72)<.26)&(y>2.3)&(z<.05)&(z>-.6)&(np.abs(N[:,1])<1.1)&(np.abs(x)*.8+(y-1.55)*.6>1.05))*1.)
    fr=z>1.1;q=lambda cx,cy,w,h:np.maximum(np.abs(x-cx)-w,np.abs(y-cy)-h)
    for cx,cy,w,h,k in((-.45,.55,.36,.62,(70,150,220)),(.55,.95,.34,.34,(120,214,250))): C=mixc(C,W_,fr*st(.085,.07,q(cx,cy,w,h)));C=mixc(C,A(*k),fr*st(.02,0,q(cx,cy,w,h)))
    C=mixc(C,W_,fr*((np.abs(x-.55)<.03)|(np.abs(y-.95)<.03))*(q(.55,.95,.34,.34)<0));C=mixc(C,A(255,220,70),fr*(np.hypot(x+.20,y-.55)<.06));return C
RAIN=[(255,92,92),(255,158,66),(255,222,84),(120,214,104),(92,170,250),(176,120,240)]
cut('house',house,(-1.75,-.02,-1.55),(1.75,3.3,1.55),.036,housec,RAIN,.47,cr=.14)
def tree(p): return np.maximum(smin(smin(ell(p,(0,2.35,0),(1.0,.98,.95)),smin(ell(p,(-.62,1.95,.1),(.62,.58,.6)),ell(p,(.62,2.0,-.05),(.64,.6,.6)),.1),.12),cap(p,(0,0,0),(0,1.5,0),.30,.20),.08),-p[:,1])
def treec(V,N): return mixc(mixc(np.tile(A(64,186,96),(len(V),1)),A(120,220,110),st(.3,.5,np.sin(V[:,0]*7)+np.sin(V[:,1]*6+1)+np.sin(V[:,2]*7+2)-.9)),A(168,104,66),st(1.45,1.40,V[:,1])*(np.hypot(V[:,0],V[:,2])<.42))
cut('tree',tree,(-1.4,-.02,-1.2),(1.4,3.5,1.2),.046,treec,[(112,62,40),(140,80,50)],.34,cr=.26)
def mush(p):
    c=np.maximum(ell(p,(0,1.35,0),(1.25,1.15,1.2)),-(p[:,1]-1.30+.10*np.hypot(p[:,0],p[:,2])));return np.maximum(smin(c-.04,cap(p,(0,0,0),(0,1.4,0),.48,.36),.08),-p[:,1])
def mushc(V,N):
    C=np.tile(A(255,86,120),(len(V),1));n=norm(V-A(0,1.35,0))
    for q in((0,.8,.6),(-.7,.45,.55),(.72,.5,.5),(.25,.2,.97),(-.3,.95,-.1),(-.95,.2,.0),(.6,.75,-.3),(.95,.15,-.2)): C=mixc(C,W_,st(.24,.21,np.linalg.norm(n-norm(A(*q)),axis=1)))
    return mixc(C,A(255,240,220),st(1.24,1.20,V[:,1]))
cut('mush',mush,(-1.4,-.02,-1.4),(1.4,2.65,1.4),.044,mushc,[(190,24,50),(214,40,62)],.33,cr=.28)
def pine(p):
    r=np.hypot(p[:,0],p[:,2]);d=cap(p,(0,0,0),(0,.8,0),.24,.22)
    for y,w,h in((.55,1.10,1.25),(1.30,.88,1.15),(2.0,.64,1.1)): u=p[:,1]-y;d=np.minimum(d,np.maximum((r-w*(1-u/h))*.72,-u)-.05)
    return np.maximum(d,-p[:,1])
cut('pine',pine,(-1.25,-.02,-1.25),(1.25,3.3,1.25),.044,lambda V,N:mixc(mixc(np.tile(A(38,160,150),(len(V),1)),A(80,206,186),st(.35,.1,(V[:,1]-.5)%.74)),A(168,104,66),st(.50,.46,V[:,1])),[(255,222,120),(150,90,54)],.27,cr=.16)
def car(p):   # drives along x, so the cut goes lengthwise
    d=smin(rbox(p,(0,.78,0),(1.55,.42,.78),.30),ell(p,(-.10,1.28,0),(.92,.66,.66)),.12)
    for x in(-.85,.85):
        for s in(-1,1): q=p-A(x,.36,s*.70);d=np.minimum(d,np.maximum(np.hypot(q[:,0],q[:,1])-.36,np.abs(q[:,2])-.14)-.02)
    return np.maximum(d,-p[:,1])
def carc(V,N):
    x,y,z=V.T;C=np.tile(A(66,132,250),(len(V),1));C=mixc(C,A(190,236,255),(np.maximum(np.abs(x+.1)-.66+.2*(y-1.2),np.abs(y-1.42)-.22)<0)*(np.abs(z)>.3));C=mixc(C,A(66,132,250),(np.abs(x+.1)<.06)*1.)
    for a in(-.85,.85): r=np.hypot(x-a,y-.36);w=(r<.385)&(np.abs(z)>.55);C=mixc(C,A(58,46,70),w*1.);C=mixc(C,W_,w*(r<.19))
    return mixc(C,A(255,226,90),(np.hypot(y-.85,np.abs(z)-.45)<.14)*(x>1.3))
cut('car',car,(-1.7,-.02,-1.0),(1.7,2.1,1.0),.042,carc,[(92,86,190),(130,110,220)],.30,cr=.24)
def sun(p):
    d=ell(p,(0,0,0),(1.25,1.25,.62));a=np.arctan2(p[:,0],p[:,1]);k=pi/6;b=(a+k/2)%k-k/2;r=np.hypot(p[:,0],p[:,1]);q=np.stack([r*np.sin(b),r*np.cos(b),p[:,2]],1);return smin(d,cap(q,(0,1.2,0),(0,1.72,0),.26,.10),.06)
cut('sun',sun,(-1.95,-1.95,-.8),(1.95,1.95,.8),.045,lambda V,N:mixc(np.tile(A(255,206,40),(len(V),1)),A(255,150,40),st(1.27,1.33,np.hypot(V[:,0],V[:,1]))),[(255,236,120),(255,224,90)],.40,cr=.26)
# ---------------- the ground: a round cake. Radius RC, height HC, top at y=0 ----------------
RC,HC=12.,6.4
GRN=A(126,214,84);GR2=A(160,230,104)
def side(x,y):   # the iced outside, u along the rim
    dr=-(.75+.45*np.sin(x*1.1)+.35*np.sin(x*2.3+1)+.25*np.sin(x*3.7+2));C=np.tile(A(255,250,240),(len(x),1));return mixc(C,GRN,st(dr-.05,dr+.05,y))
def grid(nu,nv,pos,nor,col):
    u,v=np.meshgrid(np.linspace(0,1,nu),np.linspace(0,1,nv),indexing='ij');u=u.ravel();v=v.ravel();P=pos(u,v);N=nor(u,v);C=col(u,v,P);i=np.arange(nu-1)[:,None]*nv;j=np.arange(nv-1)[None];a=(i+j).ravel();T=np.concatenate([np.stack([a,a+nv,a+nv+1],1),np.stack([a,a+nv+1,a+1],1)]);g=(np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]])*N[T[:,0]]).sum()
    if g<0: T=T[:,::-1]
    return np.concatenate([P,N,N,C],1).astype(np.float32),T.astype(np.int32)
BASE=[(255,214,120),(255,150,176),(130,76,48)]
def sector(a0,a1):
    n=max(60,int((a1-a0)*90));an=lambda u:a0+(a1-a0)*u;c=lambda a:np.stack([np.cos(a),0*a,-np.sin(a)],1)   # angle 0 = +x, growing towards -z
    up=lambda u,v:np.tile(A(0,1,0),(len(u),1));topc=lambda u,v,P:mixc(np.tile(GRN,(len(u),1)),GR2,st(.50,.56,vn(P[:,0]*.9+20,P[:,2]*1.3+20)))
    o=[grid(n,150,lambda u,v:c(an(u))*(RC*v)[:,None],up,topc),grid(n*2,90,lambda u,v:c(an(u))*RC+A(0,-HC,0)*v[:,None],lambda u,v:c(an(u)),lambda u,v,P:side(an(u)*RC,P[:,1]))]
    for a,s in((a0,1),(a1,-1)): nn=A(math.sin(a),0,math.cos(a))*s;o.append(grid(620,330,lambda u,v:c(np.full(len(u),a))*(RC*u)[:,None]+A(0,-HC,0)*v[:,None],lambda u,v:np.tile(nn,(len(u),1)),lambda u,v,P:mixc(mixc(cake(u*RC*.5,P[:,1]*.5+HC*.5,BASE,.64,.17,.62),GRN,st(-.27,-.22,P[:,1]+.03*np.sin(u*40))),A(255,250,240),st(RC-.25,RC-.19,u*RC))))
    return join(*o)
WA0,WA1=-.20,.62
M['slice']=sector(WA0,WA1);M['rest']=sector(WA1,2*pi+WA0)
def kiss(C=W_):   # a piped dot of icing
    n=40;m=14;V=[];T=[]
    for i in range(m):
        v=i/(m-1)
        for j in range(n): a=j*2*pi/n;r=(1-v)**.8*(1+.20*math.cos(6*a+v*4))*(1.05 if v else 1);V.append((r*math.cos(a+v*1.3),v*1.15,r*math.sin(a+v*1.3)))
    for i in range(m-1):
        for j in range(n): a=i*n+j;b=i*n+(j+1)%n;T+=[[a,a+n,b+n],[a,b+n,b]]
    V=np.array(V);N=norm(V*A(1,0,1)+A(0,.35,0));return fix(V,N,N,np.tile(C,(len(V),1)),np.array(T))
M['kiss']=kiss()
M['sugar']=join(*[sphere((.20*math.cos(i*pi*.4),.06,.20*math.sin(i*pi*.4)),(.15,.06,.15),W_,12,8) for i in range(5)],sphere((0,.10,0),(.11,.08,.11),(255,214,60),12,8))
def candle():
    n=260;h=6.;a=np.linspace(0,2*pi,65)[:-1];V=[];K=[];N=[]
    for i in range(n+1):
        y=h*i/n
        for b in a: V.append((.34*math.cos(b),y,.34*math.sin(b)));N.append((math.cos(b),0,math.sin(b)));q=abs(((y*.9+b/(2*pi))%1)-.5);K.append(tuple(A(255,255,255)+(A(255,110,160)-W_)*float(st(.238,.262,q))))
    T=[]
    for i in range(n):
        for j in range(64): p=i*64+j;q=i*64+(j+1)%64;T+=[[p,p+64,q+64],[p,q+64,q]]
    V=np.array(V,float);N=np.array(N,float);return join(fix(V,N,N,np.array(K,float),np.array(T)),sphere((0,h,0),(.34,.12,.34),(255,240,246),24,10),tubemesh([(0,h,0),(.03,h+.2,0),(0,h+.42,0)],.045,(70,50,60),8))
M['candle']=candle()
M['flame']=mc(lambda p:smin(ell(p,(0,.36,0),(.24,.32,.24)),cap(p,(0,.5,0),(0,1.02,0),.14,.01),.12),(-.4,-.1,-.4),(.4,1.2,.4),.03,lambda V,N:mixc(np.tile(A(255,150,30),(len(V),1)),A(255,236,110),st(.55,.25,V[:,1])))
M['plate']=lathe([(.001,0),(13.2,0),(15.5,.55),(15.8,.75),(15.5,.85),(13.0,.35),(.001,.3)],120,lambda p:(250,252,255) if p[0]<14.6 else (110,170,240))
# ---------------- the pig. Glazed, and with a painted flower ----------------
PK=A(255,142,176);PD=A(240,100,144);PL=A(255,176,200)
def pig(p):
    d=smin(ell(p,(0,.98,0),(.84,.82,.76)),ell(p,(0,1.62,.04),(.72,.66,.66)),.25)
    for s in(-1,1): d=smin(d,np.maximum(cap(p,(s*.42,2.05,.05),(s*.66,2.50,.10),.21,.045),np.abs(p[:,2]-.10)-.13),.06)
    return d
SLOT=lambda V:np.maximum(np.abs(V[:,0])-.075,np.abs(V[:,1]-1.30)-.40)
def pigc(V,N):
    C=np.tile(PK,(len(V),1));x,y,z=V.T;C=mixc(C,PL,st(.58,.52,np.hypot(x/1.0,(y-.88)/1.05))*(z>0))
    for s in(-1,1): C=mixc(C,PD,(z>.12)*st(.12,.09,np.abs(x-s*(.42+.24*(y-2.05)/.45)))*(y>2.12)*(y<2.44))
    for i in range(5): a=i*2*pi/5+.3;C=mixc(C,A(70,120,230),(z>.2)*st(.105,.09,np.hypot(x-.40-.13*np.cos(a),y-.58-.13*np.sin(a))))
    C=mixc(C,A(255,220,70),(z>.2)*st(.09,.075,np.hypot(x-.40,y-.58)));b=z<0;C=mixc(C,A(255,206,220),b*st(.07,.05,SLOT(V)));return mixc(C,A(54,14,36),b*st(.012,-.008,SLOT(V)));
M['pig']=mc(pig,(-1.,.1,-.95),(1.,2.65,.95),.0235,pigc)
M['snout']=join(mc(lambda p:np.maximum(ell(p,(0,0,0),(.285,.215,.26)),p[:,2]-.17),(-.35,-.3,-.3),(.35,.3,.3),.02,lambda V,N:mixc(np.tile(PD*1.04,(len(V),1)),A(255,166,190),(V[:,2]>.155)*1.)),*[sphere((s*.095,.0,.172),(.042,.072,.018),(150,36,80),14,10) for s in(-1,1)])
M['foot']=mc(lambda p:np.maximum(ell(p,(0,.10,.05),(.20,.18,.25)),-p[:,1]),(-.3,-.05,-.3),(.3,.35,.35),.024,PD)
M['hoof']=sphere((0,0,0),(.155,.15,.155),PD,20,14)
M['tail']=tubemesh([(.0+.13*math.sin(a),.55+.13*math.cos(a)+.02*a,-.72-.045*a) for a in np.linspace(0,9.5,50)],.045,PD,10)
def smile(w,h): return (lambda a:(w*math.cos(a),(h*math.sin(a) if math.sin(a)<0 else h*.12*math.sin(a))+h*.35*math.cos(a)**2)),(lambda x,y:(255,110,130) if y<-h*.45 else (110,18,44))
def oval(w,h): return (lambda a:(w*math.cos(a),h*math.sin(a))),(lambda x,y:(255,96,120) if y<-h*.35 else (96,12,40))
def wob(w,h): return (lambda a:(w*np.sign(math.cos(a))*abs(math.cos(a))**.6,h*np.sign(math.sin(a))*abs(math.sin(a))**.7+.03*math.sin(math.cos(a)*9))),(lambda x,y:(70,24,52) if abs(((x/w*4+.5)%1)-.5)<.07 else (255,252,240))
for k,c,e in(('p_joy',smile(.30,.30),.88),('p_gasp',oval(.13,.15),.80),('p_scr',oval(.25,.27),.88),('p_wob',wob(.29,.11),.80)): M[k]=decal(pig,1.01,*c,1.2,.012,edge=e,nr=40,na=260)
# ---------------- the one with the knife. Radius about 1, centre of the face at the origin ----------------
GC=A(255,150,44);GD=A(240,112,34);GL=A(255,200,110)
def ogre(p):
    d=smin(ell(p,(0,0,0),(1.,.92,.86)),ell(p,(0,-.50,.12),(1.02,.58,.84)),.2)
    for s in(-1,1): d=smin(d,ell(p,(s*1.02,.18,-.05),(.24,.30,.13)),.08)
    for i in range(3): d=smin(d,cap(p,((i-1)*.20,.85,.05),((i-1)*.42,1.12+.05*(i==1),.05),.09,.02),.05)
    return smin(d,ell(p,(0,-1.55,-.25),(1.35,.95,.85)),.12)
OM=((0,-.42,.90),(.62,.40,.60))
def ogrec(V,N):
    C=np.tile(GC,(len(V),1));C=mixc(C,GL,st(.60,.50,np.hypot(V[:,0]/1.25,(V[:,1]+.50)/.72))*(V[:,2]>0)*(V[:,1]>-1.02));s=np.sin(V[:,0]*9+V[:,1]*2)*np.sin(V[:,1]*11);return mixc(C,GD,((np.abs(V[:,0])>.72)&(V[:,1]>-.8)&(V[:,1]<.62)&(np.abs(((V[:,1]+.1*np.abs(V[:,0]))*4.)%1-.5)<.17)&(np.abs(V[:,0])<.96)&(V[:,2]>-.2))*.9)
M['ogre']=mc(ogre,(-1.5,-2.5,-1.2),(1.5,1.35,1.2),.040,ogrec)
def oo(p): return -smin(-ogre(p),ell(p,*OM),.05)
M['ogre_o']=mc(oo,(-1.5,-2.5,-1.2),(1.5,1.35,1.2),.034,lambda V,N:(lambda g:mixc(ogrec(V,N),mixc(np.tile(A(226,40,92),(len(V),1)),A(80,6,40),st(.85,.50,V[:,2])),st(.040,.012,g)))(ell(V,*OM)))
M['otongue']=sphere((0,-.70,.58),(.36,.13,.34),(255,112,140),24,14)
def teeth():
    o=[];c,r=OM
    for x,l,s in((-.34,.17,-1),(.34,.17,-1),(-.16,.12,1),(.10,.15,1),(.36,.11,1)):
        y=c[1]+s*r[1]*math.sqrt(1-(x/r[0])**2)*.97;z=float(surf(ogre,[(x,y+s*.03)],2.)[0])-.07;v=mc(lambda p:rbox(p,(0,0,0),(.085,l,.06),.05),(-.15,-.3,-.12),(.15,.3,.12),.02,(255,252,236));o.append(move(v,(x,y-s*.02,z)))
    return join(*o)
M['oteeth']=teeth()
for k,c,e in(('o_grin',smile(.46,.34),.90),('o_gasp',oval(.20,.22),.84)): M[k]=decal(ogre,-.42,*c,2.,.012,edge=e)
M['o_hm']=mline(ogre,-.44,.34,lambda u:-.05*u*u+.035*u,.020,2.)
M['hat']=join(lathe([(.46,0),(.40,.12),(.001,1.15)],40,lambda p:W_),sphere((0,1.17,0),.13,(255,226,70),18,12))
v,t=M['hat'];a=(np.arctan2(v[:,0],v[:,2])/(2*pi)*3+v[:,1]*1.6)%1;k=v[:,1]<1.04;v[k,9:12]=np.where((a[k]<.5)[:,None],A(255,80,120),A(90,210,250))
M['hand']=join(sphere((0,0,0),(.62,.52,.50),GC,28,18),*[tubemesh([(x,.20,.30),(x,.42,.52),(x,.20,.74),(x,-.16,.66)],(.17,.18,.17,.13),GC,14) for x in(-.42,-.05,.32)],tubemesh([(-.5,-.1,.2),(-.72,-.26,.45),(-.48,-.38,.66)],(.17,.17,.12),GC,14))
# ---------------- steel. The edge lies on y=0 from the tip (x=0) to the heel (x=7), the handle follows ----------------
def profile(x): return 2.15*np.minimum(1,(np.maximum(x,0)/2.9))**.62   # the back of the blade
def blade(x0,x1,jag=0):
    n=300;u=np.linspace(0,1,n);V=[];K=[];N=[];T=[]
    g=np.random.default_rng(3);jg=lambda v:jag*(.16*np.abs(((v*4.5)%1)*2-1)+.10*np.sin(v*9))
    nv=80
    for s in(1,-1):
        b=len(V)
        for i in range(n):
            for j in range(nv):
                v=j/(nv-1);xa=x0+(jg(v) if x0>0 else 0);xb=x1+(jg(v) if x1<7 else 0);x=xa+(xb-xa)*u[i];y0=.16*max(0,1-x/1.6)**2*.9;y=y0+(max(float(profile(x)),y0+.01)-y0)*v;th=.055*min(1,(y-y0)/.42);V.append((x,y,s*th));N.append(norm(A(0,-.25 if y-y0<.40 else .05,s*1.)));bev=float(st(.355,.335,y-y0));sh=.5+.5*math.sin((x*.8-y*.9)*1.9)
                c=A(176,196,216)+A(50,44,34)*float(st(.78,.82,sh))+A(26,24,20)*float(st(.48,.51,sh)*st(.64,.61,sh));c=c+(A(246,252,255)-c)*bev;K.append(c)
        for i in range(n-1):
            for j in range(nv-1): a=b+i*nv+j;q=[[a,a+nv,a+nv+1],[a,a+nv+1,a+1]];T+=q if s>0 else [w[::-1] for w in q]
    V=np.array(V,float);N=np.array(N);O=norm(N*A(0,0,1)+np.c_[np.where(V[:,0]<x0+.1,-1.,np.where(V[:,0]>x1-.1,1.,0)),np.where(V[:,1]>profile(V[:,0])-.03,1.,np.where(V[:,1]<.25,-1.,0)),0*V[:,0]]);return np.concatenate([V,N,O,np.minimum(255,np.array(K))],1).astype(np.float32),np.array(T,np.int32)
HND=join(mc(lambda p:smin(rbox(p,(8.9,1.55,0),(1.95,.44,.30),.26),ell(p,(10.7,1.40,0),(.42,.60,.32)),.1),(6.8,.6,-.5),(11.3,2.2,.5),.07,(226,44,70)),*[sphere((x,1.58,.28),(.13,.13,.06),(255,236,190),14,8) for x in(7.7,8.9,10.1)],box((7.02,1.35,0),(.20,1.5,.34),(206,216,230)))
M['knife']=join(blade(0,7),HND);M['knifeA']=blade(0,2.55,1);M['knifeB']=join(blade(2.55,7,1),HND)
def hammer():   # the head along y, the handle along +x
    h=lathe([(.001,-1.75),(1.02,-1.75),(1.12,-1.64),(1.12,-1.05),(1.02,-.95),(.80,-.80),(.80,.80),(1.02,.95),(1.12,1.05),(1.12,1.64),(1.02,1.75),(.001,1.75)],56,lambda p:(196,210,228) if abs(p[1])>.9 else (120,132,160));k=mc(lambda p:smin(cap(p,(-.95,0,0),(8,0,0),.25,.33),ell(p,(-.95,0,0),(.22,.34,.34)),.05),(-1.3,-.5,-.5),(8.5,.5,.5),.08,(206,134,74));return join(h,k)
M['hammer']=hammer()
def coin():
    c=lathe([(.001,-.05),(.40,-.05),(.44,-.035),(.44,.035),(.40,.05),(.34,.05),(.33,.03),(.001,.03)],44,(255,206,50));V=[(0,.046,0)];
    for i in range(10): a=i*pi/5;r=.24 if i%2==0 else .11;V.append((r*math.sin(a),.046,r*math.cos(a)))
    V=np.array(V);T=np.array([[0,i+1,(i+1)%10+1] for i in range(10)]);N=np.tile(A(0,1,0),(11,1));return join(c,fix(V,N,N,np.tile(A(255,244,170),(11,1)),T),move(fix(V,N,N,np.tile(A(255,244,170),(11,1)),T),rx=pi))
M['coin']=coin()
M['star']=(lambda P:fix(np.array(P,float),np.tile(A(0,0,1),(9,1)),np.tile(A(0,0,1),(9,1)),np.tile(W_,(9,1)),np.array([[0,i+1,(i+1)%8+1] for i in range(8)])))([(0,0,0)]+[((1. if i%2==0 else .28)*math.cos(i*pi/4),(1. if i%2==0 else .28)*math.sin(i*pi/4),0) for i in range(8)])
NT=40
for i in range(NT): M['tube%d'%i]=tubemesh([[0,0,0],[0,.5,0],[0,1,0]],1,W_)
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<250
if __name__=='__main__':
    for k,(v,t) in M.items():
        if k[:4]!='tube': print(k,len(v),len(t),end=' | ')
