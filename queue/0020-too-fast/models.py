"""Models for this film: a snail, a very big screaming thing, and a planet that is too small. All built from formulas, facing +z (the way they run)."""
import os,sys,glob,math,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
from meshes import M,ID,ell,cap,smin,mc,join,move,box,lathe,sphere,norm,rotx,roty,rotz
FONT=(glob.glob('/usr/share/fonts/**/ArchivoBlack-Regular.ttf',recursive=True)+['/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'])[0]
for k in list(M):
    if k not in('ball','puff'): del M[k]
W_=np.array([255,255,255.]);A=lambda *c:np.array(c,float);pi=math.pi
st=lambda a,b,x:(lambda u:u*u*(3-2*u))(np.clip((x-a)/(b-a),0,1))
mixc=lambda a,b,t:a*(1-np.reshape(t,(-1,1)))+b*np.reshape(t,(-1,1))
def surf(f,V,z0):   # the z at which a line along z leaves the body
    V=np.asarray(V,float);lo=np.zeros(len(V));hi=np.full(len(V),float(z0))
    for _ in range(26): m=(lo+hi)/2;q=f(np.c_[V,m])<0;lo=np.where(q,m,lo);hi=np.where(q,hi,m)
    return lo
def decal(f,cy,curve,col,z0,off=.008,nr=40,na=160,ink=(52,14,40),edge=.88):
    a=np.linspace(0,2*pi,na,endpoint=False);C=np.array([curve(x) for x in a]);V=[];K=[]
    for r in np.linspace(0,1,nr):
        for i in range(na): x,y=C[i]*r;V.append((x,cy+y));K.append(ink if r>edge else col(x,y))
    V=np.array(V);P=np.c_[V,surf(f,V,z0)+off];T=[]
    for i in range(nr-1):
        for j in range(na): a0=i*na+j;a1=i*na+(j+1)%na;T+=[[a0,a0+na,a1+na],[a0,a1+na,a1]]
    N=np.tile(A(0,0,1),(len(P),1));return np.concatenate([P,N,N,np.array(K,float)],1).astype(np.float32),np.array(T,np.int32)
DK=(110,18,44);TG=(255,120,138);TT=(255,252,240)
def grin(w,h,up,n):
    c=lambda a:(w*math.cos(a),h*math.sin(a)*(1 if math.sin(a)<0 else .45)+up*(math.cos(a)**2))
    def k(x,y): yy=y-up*(x/w)**2;g=abs(((x/w*n+.5)%1)-.5);return (70,24,52) if g<.045 or abs(yy+h*.22)<h*.055 else TT
    return c,k
def hole(w,h,tongue=.35):
    return (lambda a:(w*math.cos(a)*(1-.10*math.sin(a)),h*math.sin(a))),(lambda x,y:TG if (x/w/.75)**2+((y+h)/h/(.35+tongue))**2<1 else DK)
def tubemesh(P,r,col,seg=18):
    P=np.asarray(P,float);n=len(P);r=np.broadcast_to(np.asarray(r,float),(n,));t=norm(np.gradient(P,axis=0));u=np.zeros_like(P);v0=np.array([.03,.02,1.])
    for i in range(n): v0=v0-t[i]*(v0@t[i]);v0=v0/(np.linalg.norm(v0)+1e-9);u[i]=v0
    w=np.cross(t,u);a=np.linspace(0,2*np.pi,seg,endpoint=False);N=np.cos(a)[None,:,None]*u[:,None]+np.sin(a)[None,:,None]*w[:,None];V=(P[:,None]+N*r[:,None,None]).reshape(-1,3);N=N.reshape(-1,3);col=np.array(col,float);K=np.repeat(col,seg,0) if col.ndim==2 else np.tile(col,(n*seg,1))
    i=np.arange(n-1)[:,None]*seg;j=np.arange(seg)[None];k=(j+1)%seg;a0=(i+j).ravel();a1=(i+k).ravel();T=np.concatenate([np.stack([a0,a1,a1+seg],1),np.stack([a0,a1+seg,a0+seg],1)])
    b=len(V);V=np.concatenate([V,P[:1],P[-1:]]);N=np.concatenate([N,-t[:1],t[-1:]]);K=np.concatenate([K,K[:1],K[-1:]]);jj=np.arange(seg);kk=(jj+1)%seg
    T=np.concatenate([T,np.stack([np.full(seg,b),kk,jj],1),np.stack([np.full(seg,b+1),(n-1)*seg+jj,(n-1)*seg+kk],1)]);return np.concatenate([V,N,N,K],1).astype(np.float32),T.astype(np.int32)
M['blob']=sphere((0,0,0),1,W_,40,26)
M['lid']=mc(lambda p:np.maximum(np.linalg.norm(p,axis=1)-1.06,-p[:,1]),(-1.2,-.1,-1.2),(1.2,1.2,1.2),.07,W_)
# ---- the snail, 1.9 high with his eyes up
SB=A(255,238,196);SD=A(246,190,132);S1=A(255,74,44);S2=A(255,206,64)
M['sfoot']=mc(lambda p:np.maximum(smin(ell(p,(0,.12,-.10),(.36,.20,.98)),ell(p,(0,.24,.42),(.27,.24,.34)),.12),-p[:,1]),(-.5,-.03,-1.2),(.5,.6,1.),.017,lambda V,N:mixc(SB,SD,st(.10,.05,V[:,1]+.02*np.sin(V[:,2]*14))))
def shead(p): return smin(ell(p,(0,.02,0),(.385,.345,.34)),ell(p,(0,-.10,.10),(.37,.25,.29)),.10)
M['shead']=mc(shead,(-.5,-.5,-.5),(.5,.5,.55),.0125,lambda V,N:mixc(SB,A(255,150,130),sum(st(.085,.055,np.hypot(V[:,0]-g*.27,V[:,1]+.02)) for g in(-1,1))*(V[:,2]>0)))
def shellc(V,N):   # a spiral painted on both sides, stripes over the back
    y,z=V[:,1],V[:,2];r=np.hypot(y,z);a=np.arctan2(y,z);k=(r/.62*2.6-a/(2*pi))%1;return mixc(np.tile(S1,(len(V),1)),S2,st(.60,.66,k)*st(1.0,.94,k))
M['shell']=mc(lambda p:smin(ell(p,(0,0,0),(.40,.64,.64)),np.sqrt((np.hypot(p[:,1],p[:,2])-.44)**2+p[:,0]**2)-.27,.08),(-.6,-.8,-.8),(.6,.8,.8),.0165,shellc)
for n,(c,k,y) in dict(so=(*hole(.075,.070),-.10),sopen=(*hole(.225,.200,.35),-.085),sgrit=(*grin(.255,.115,.01,4.5),-.09),ssmile=(*grin(.225,.085,.055,4.5),-.12)).items(): M[n]=decal(shead,y,c,k,.7,.007)
# ---- the big one, 6 to 7 high. Its mouth is a real hole; one mesh for every width
VI=A(112,62,214);VL=A(160,112,246);LI=A(190,246,60);RD=A(188,20,58);NL=10
def bbody(o):
    def f(p):
        d=smin(ell(p,(0,2.35,-.10),(2.15,1.85,1.75)),ell(p,(0,4.05+.55*o,.0),(1.95+.10*o,1.70+.45*o,1.62)),.55);d=smin(d,ell(p,(0,2.45-.25*o,.95),(1.65,.85,1.05)),.3)
        for g in(-1,1): d=smin(d,ell(p,(g*.82,5.50+1.0*o,.25),(.78,.72,.70)),.22)
        return d
    return f
def mouthp(o): return 3.42+.42*o,1.42+.13*o,.10+1.62*o   # centre y, half width, half height
def bmesh(o):
    f=bbody(o);cy,a,b=mouthp(o);g=lambda p:ell(p,(0,cy,1.75),(a,b,2.0));bg=np.random.default_rng(5);sp=[(norm(bg.normal(size=3)),bg.uniform(.16,.40)) for _ in range(60)]
    def col(V,N):
        ins=st(.10,.05,g(V))*(V[:,2]>-.3);C=np.tile(VI,(len(V),1));C=mixc(C,VL,(V[:,2]>.2)*st(1.05,.95,(V[:,0]/1.35)**2+((V[:,1]-1.75)/1.0)**2))
        Q=norm((V-A(0,3.3,0))/A(2.1,3.2+.6*o,1.7))
        for n,r in sp:
            if n[2]<.35: C=mixc(C,LI,st(r,r-.05,np.linalg.norm(Q-n,axis=1)))
        return mixc(C,mixc(np.tile(RD,(len(V),1)),A(74,6,38),st(1.7,.1,V[:,2])),ins)
    v,t=mc(lambda p:-smin(-f(p),g(p),.16),(-2.7,.3,-2.2),(2.7,8.2,2.6),.056,col);return v,t
TOOTH={}
for i in range(NL):
    o=i/(NL-1.);M['big%d'%i]=bmesh(o);f=bbody(o);cy,a,b=mouthp(o);L=[]
    for up,xs in((1,(-.80,-.52,-.18,.18,.52,.80)),(-1,(-.70,-.36,0,.36,.70))):
        for x in xs:
            y=cy+up*b*math.sqrt(1-x*x)*.97;z=surf(f,[(a*x,y)],4)[0];L.append((a*x,y,z-.20,up,(.62 if abs(x)<.6 else .82)))
    TOOTH[i]=L
M['tooth']=mc(lambda p:np.maximum(ell(p,(0,0,0),(.27,.95,.22)),-p[:,1]-.12),(-.35,-.2,-.3),(.35,1.05,.3),.035,A(255,250,226))
M['uvula']=mc(lambda p:smin(cap(p,(0,.4,0),(0,-.2,0),.10,.12),ell(p,(0,-.35,0),(.24,.27,.2)),.1),(-.35,-.75,-.3),(.35,.6,.3),.04,A(255,96,120))
M['tongue']=mc(lambda p:ell(p,(0,0,0),(.95,.30,1.15))+.05*np.exp(-(p[:,0]/.09)**2)*(p[:,1]>0),(-1.1,-.45,-1.3),(1.1,.45,1.3),.045,A(255,104,132))
M['bhand']=mc(lambda p:np.minimum.reduce([smin(ell(p,(0,0,0),(.42,.40,.26)),np.minimum.reduce([cap(p,(x*.7,.2,0),(x*1.35,y,.12),.15,.12) for x,y in((-.42,.72),(0,.90),(.42,.72))]),.10),smin(ell(p,(0,0,0),(.40,.38,.24)),cap(p,(.25,-.05,.05),(.70,.22,.15),.14,.11),.08)]),(-.9,-.6,-.45),(1.,1.2,.5),.036,lambda V,N:mixc(np.tile(VI,(len(V),1)),LI,st(.62,.70,V[:,1])))
M['bfoot']=mc(lambda p:np.maximum(np.minimum.reduce([smin(ell(p,(0,.22,.05),(.62,.42,.72)),ell(p,(x*.42,.14,.72),(.22,.22,.26)),.08) for x in(-1,0,1)]),-p[:,1]),(-.85,-.05,-.9),(.85,.8,1.2),.045,lambda V,N:mixc(np.tile(VI,(len(V),1)),LI,st(.72,.80,V[:,2])))
M['spike']=mc(lambda p:np.maximum(ell(p,(0,0,0),(.34,.85,.30)),-p[:,1]-.2),(-.45,-.3,-.4),(.45,.95,.4),.045,LI)
# ---- the planet, radius 1, a running track round x=0; four meshes, each more smeared along the track
RW=13.
def field(P,seed,f0,o=4):
    g=np.random.default_rng(seed);s=np.zeros(len(P));am=1.
    for i in range(o): K=norm(g.normal(size=(20,3)))*f0*1.9**i;ph=g.random(20)*6.283;s+=am*np.sin(P@K.T+ph).sum(1)/4.5;am*=.55
    return s
def planet():
    nf,nl=1080,420;th=np.linspace(0,2*pi,nf,endpoint=False);la=np.linspace(-pi/2+.004,pi/2-.004,nl);TH,LA=np.meshgrid(th,la,indexing='ij');P=np.stack([np.sin(LA),np.cos(LA)*np.cos(TH),np.cos(LA)*np.sin(TH)],-1);Q=P.reshape(-1,3)
    C=np.tile(A(12,134,148),(len(Q),1));n=field(Q,3,3.2);C=mixc(C,A(30,176,166),st(.0,.10,n));C=mixc(C,A(8,96,124),st(-.35,-.45,n));n2=field(Q,8,9.,2);C=mixc(C,A(120,222,150),st(.85,.95,n2))
    X=np.abs(LA.ravel())*RW;e=2.75;tr=mixc(np.tile(A(255,128,98),(len(Q),1)),A(240,104,84),st(-.1,.1,field(Q,12,16.,2)));C=mixc(C,tr,st(e+.05,e-.05,X))
    C=mixc(C,W_,st(e+.22,e+.16,X)*st(e-.22,e-.16,X));C=mixc(C,A(255,240,214),st(1.02,.96,X)*st(.78,.84,X)*((TH.ravel()/(2*pi)*36)%1<.55))
    C=C.reshape(nf,nl,3);i=np.arange(nf)[:,None]*nl;ii=((np.arange(nf)+1)%nf)[:,None]*nl;j=np.arange(nl-1)[None];a,b=(i+j).ravel(),(ii+j).ravel();T=np.concatenate([np.stack([a,b,b+1],1),np.stack([a,b+1,a+1],1)])
    c=np.cross(Q[T[5000,1]]-Q[T[5000,0]],Q[T[5000,2]]-Q[T[5000,0]]);T=T if c@Q[T[5000,0]]>0 else T[:,::-1];T=T.astype(np.int32)
    F=np.fft.rfft(C,axis=0);k=np.arange(F.shape[0])[:,None,None]
    for q,s_ in enumerate((0,.05,.17,.6)): K=np.fft.irfft(F*np.exp(-(k*s_)**2/2)*(1 if s_<.5 else 1),nf,axis=0) if s_ else C;M['pl%d'%q]=(np.concatenate([Q,Q,Q,np.clip(K,0,255).reshape(-1,3)],1).astype(np.float32),T)
planet()
# ---- what grows beside the track
M['shroom']=join(mc(lambda p:smin(cap(p,(0,0,0),(.05,1.5,0),.26,.20),np.maximum(ell(p,(.05,1.45,0),(1.0,.85,1.0)),1.35-p[:,1]),.06),(-1.2,-.2,-1.2),(1.3,2.45,1.2),.06,lambda V,N:np.where((V[:,1]>1.36)[:,None],mixc(np.tile(A(255,64,140),(len(V),1)),W_,sum(st(.26,.20,np.linalg.norm(V-A(.05+.9*math.cos(a)*c,1.45+.8*s_,.9*math.sin(a)*c),axis=1)) for a,c,s_ in((0,.7,.6),(1.3,.75,.6),(2.6,.7,.62),(3.9,.72,.6),(5.1,.7,.62),(.4,.05,1.)))),A(255,236,214))))
M['spire']=mc(lambda p:np.minimum.reduce([ell(p,(x,.3,z),(r,h,r)) for x,z,r,h in((0,0,.42,2.1),(.5,.2,.32,1.2),(-.45,.1,.30,1.45))]),(-.9,-.1,-.6),(1.,2.5,.7),.06,lambda V,N:mixc(np.tile(A(255,160,40),(len(V),1)),A(255,214,90),(np.sin(V[:,1]*9)>0)*1.))
g=np.random.default_rng(6);PROPS=[('shroom' if g.random()<.55 else 'spire',2*pi*(i+g.uniform(-.3,.3))/46,(1 if i%2 else -1)*g.uniform(3.9,8.5),g.uniform(.55,1.15),g.random()*6) for i in range(46)]
NT=40
for i in range(NT): M['tube%d'%i]=tubemesh([[0,0,0],[0,.5,0],[0,1,0]],1,W_)
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<256
if __name__=='__main__':
    for k,(v,t) in M.items(): print(k,len(v),len(t),end=' | ')
