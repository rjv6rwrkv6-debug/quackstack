"""Models for this film: everything is knitted (kitten, vest, house, trees, sun, hill) except the wolf, the pig and his tub.
knit() paints stockinette stitches on any mesh and sorts its triangles by the row they sit in, so a prefix of the triangle list is the thing half unravelled."""
import os,sys,glob,math,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
from meshes import M,ID,ell,cap,smin,mc,join,move,box,lathe,sphere,norm,rotx,roty,rotz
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
DK=(110,18,44);TG=(255,120,138);TT=(255,252,240)
def teeth(w,h,n):
    c=lambda a:(w*np.sign(math.cos(a))*abs(math.cos(a))**.6,h*np.sign(math.sin(a))*abs(math.sin(a))**.7)
    def k(x,y): g=abs(((x/w*n+.5)%1)-.5);return (70,24,52) if g<.055 or abs(y+.012*math.sin(x/w*9))<h*.10 else TT
    return c,k
def hole(w,h,tongue=.35): return (lambda a:(w*math.cos(a)*(1-.10*math.sin(a)),h*math.sin(a))),(lambda x,y:TG if (x/w/.75)**2+((y+h)/h/(.35+tongue))**2<1 else DK)
def smile(w,h): # flat top, round bottom
    return (lambda a:(w*math.cos(a),h*(math.sin(a) if math.sin(a)<0 else .22*math.sin(a)))),(lambda x,y:TG if (x/w/.7)**2+((y+h)/h/.6)**2<1 else (TT if y>-.0 else DK))
def tubemesh(P,r,col,seg=14):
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
# ------------------------------------------------ knitting
def stitch(row,col):
    """brightness 0..1 of a stockinette stitch, and which stitch it is (row, column)"""
    u=np.abs(col-np.floor(col)-.5)*2;w=row+.55*u;f=w-np.floor(w);b=np.sqrt(np.clip(np.abs(np.sin(pi*np.clip(u,0,1)))**.8*np.sin(pi*f),0,1));return b,np.floor(w),np.floor(col)
KN={}   # name -> (order of every triangle sorted, contour data)
def knit(name,mesh,row,col,color,both=True,rev=False,dep=.40):
    """row, col: per vertex, in stitches. color: rgb or function(row index, column index, V) -> (n,3). Also makes name+'_': the inside."""
    v,t=mesh;v=v.copy();b,ri,ci=stitch(row,col);C=color(ri,ci,v[:,:3]) if callable(color) else np.tile(A(*color),(len(v),1))
    lo=C*A(.62,.55,.66);v[:,9:12]=np.clip(lo+(C*1.04+6-lo)*np.clip(b*1.25,0,1)[:,None]*1.0,0,255)
    spin=np.arctan2(v[:,0],v[:,2])/(2*pi);o=np.asarray(row,float);o=np.where(True,o,o);tv=o[t].mean(1);sp=spin[t];sp=np.where(np.ptp(sp,axis=1)>.5,.5,sp.mean(1));tv=tv+sp
    if rev: tv=-tv
    ix=np.argsort(tv,kind='stable');t=t[ix];tv=tv[ix];M[name]=(v.astype(np.float32),t.astype(np.int32));KN[name]=dict(o=tv,v=v,row=(-o if rev else o),spin=spin)
    if both: w=v.copy();w[:,3:9]*=-1;w[:,9:12]*=A(.50,.42,.58);w[:,:3]+=w[:,3:6]*.02;M[name+'_']=(w.astype(np.float32),t[:,::-1].astype(np.int32).copy())
def ang(V): return np.arctan2(V[:,0],V[:,2])
def polar(V,c,r): q=(V-A(*c))/A(*r);return np.arccos(np.clip(q[:,1]/np.linalg.norm(q,axis=1),-1,1))
for k in list(M):
    if k not in('ball','puff'): del M[k]
M['blob']=sphere((0,0,0),1,W_,40,26)
M['lid']=mc(lambda p:np.maximum(np.linalg.norm(p,axis=1)-1.06,-p[:,1]),(-1.2,-.1,-1.2),(1.2,1.2,1.2),.07,W_)
# ---- the kitten, about 1.35 high, all wool. Head and body have their own origin
KO=A(255,158,36);KL=A(255,236,196);KP=A(255,120,140);S_=.088
def khead(p):
    d=smin(ell(p,(0,0,0),(.50,.41,.40)),ell(p,(0,-.13,.22),(.25,.17,.22)),.10)
    for g in(-1,1): d=smin(d,np.maximum(cap(p*A(1,1,1.6),(g*.30,.24,-.02),(g*.43,.56,-.02),.19,.03),-ell(p,(g*.38,.42,.12),(.085,.15,.07))),.05)
    return d
def kc(r,c,V):
    C=np.tile(KO,(len(V),1));C=mixc(C,KL,1.*((np.hypot(V[:,0]/.27,(V[:,1]+.16)/.17)<1)&(V[:,2]>.1)));C=mixc(C,KP,1.*(sum(((np.linalg.norm((V-A(g*.38,.42,.12))/A(.10,.17,.10),axis=1)<1)*1. for g in(-1,1)))>0))
    return C
v=mc(khead,(-.62,-.5,-.5),(.62,.66,.52),.0165,W_);V=v[0][:,:3];knit('khead',v,polar(V,(0,0,0),(.5,.45,.4))*.46/S_,ang(V)*.46/S_,kc)
def kbody(p): return smin(ell(p,(0,.30,0),(.29,.32,.26)),ell(p,(0,.52,0),(.19,.20,.17)),.10)
v=mc(kbody,(-.4,-.1,-.4),(.4,.85,.4),.0165,W_);V=v[0][:,:3];knit('kbody',v,-V[:,1]/S_,ang(V)*.28/S_,lambda r,c,V:mixc(np.tile(KO,(len(V),1)),KL,1.*((np.hypot(V[:,0]/.17,(V[:,1]-.30)/.23)<1)&(V[:,2]>0))))
v=mc(lambda p:smin(ell(p,(0,.07,.05),(.13,.085,.18)),ell(p,(0,.09,-.03),(.10,.09,.10)),.04),(-.2,-.06,-.2),(.2,.24,.3),.0165,W_);V=v[0][:,:3];knit('kfoot',v,-V[:,2]/S_,V[:,0]/S_,(255,236,196),both=False)
M['knose']=sphere((0,0,0),(.062,.045,.05),(255,92,120),16,12)
for n,(c,k,y) in dict(kgrin=(*smile(.15,.13),-.165),ko=(*hole(.06,.07),-.21),kscr=(*hole(.13,.13,.3),-.20)).items(): M[n]=decal(khead,y,c,k,.8,.012)
# ---- the wolf, 3.6 high with ears: fur, not wool
FV=A(84,84,150);FD=A(52,48,104);FL_=A(214,218,250);NC=6
def mouthc(o): return -.36-.12*o,.36+.10*o,.02+.40*o
def whead(o):
    def f(p):
        d=smin(ell(p,(0,.05,-.05),(.66,.60,.58)),ell(p,(0,-.20-.14*o,.42),(.44+.06*o,.33+.19*o,.60)),.18)
        for g in(-1,1):
            d=smin(d,cap(p*A(1,1,1.3),(g*.55,-.12,-.05),(g*.98,-.30,-.08),.24,.02),.10);d=smin(d,cap(p*A(1,1,1.3),(g*.55,-.30,-.05),(g*.82,-.62,-.05),.22,.02),.08)
            d=smin(d,np.maximum(cap(p*A(1,1,1.6),(g*.36,.42,-.08),(g*.56,1.18,-.10),.27,.02),-ell(p,(g*.46,.74,.12),(.13,.32,.10))),.05)
        return d
    return f
def wolf(o):
    f=whead(o);cy,a,b=mouthc(o);g=lambda p:ell(p,(0,cy,1.0),(a,b,.95))
    def col(V,N):
        C=np.tile(FV,(len(V),1));C=mixc(C,FL_,st(.60,.50,np.hypot(V[:,0]/1.0,(V[:,1]+.36+.14*o)/(.85+.35*o)))*st(.12,.25,V[:,2]));C=mixc(C,FL_,st(-.22,-.32,V[:,1]+.25*np.abs(V[:,0]))*(np.abs(V[:,0])>.5))
        C=mixc(C,A(255,150,180),sum(st(1.12,1.02,np.linalg.norm((V-A(q*.46,.74,.12))/A(.13,.32,.12),axis=1)) for q in(-1,1)))
        return mixc(C,mixc(np.tile(A(205,30,76),(len(V),1)),A(60,4,40),st(.75,.15,V[:,2])),st(.05,.02,g(V))*(V[:,2]>-.05)*(o>.02))
    return mc(lambda p:-smin(-f(p),g(p),.05) if o>.02 else f(p),(-1.15,-1.1,-.85),(1.15,1.35,1.2),.032,col)
for i in range(NC): M['wh%d'%i]=wolf(i/(NC-1.))
for i in range(1,NC):
    o=i/(NC-1.);cy,a,b=mouthc(o);q=[];zf=lambda x,y:float(surf(whead(o),[(x,y)],2)[0])-.09
    for g in(-1,1):
        for x,l,r in((.27,.30,.075),(.15,.14,.05),(.05,.11,.042)): y=cy+b*math.sqrt(max(0,1-(x/a)**2))+.02;q.append(cone((g*x,y,zf(g*x,y+.03)),(g*x,y-min(l,b*1.5),zf(g*x,y+.03)+.03),r))
        for x,l,r in((.25,.22,.065),(.12,.11,.045)): y=cy-b*math.sqrt(max(0,1-(x/a)**2))-.02;q.append(cone((g*x,y,zf(g*x,y-.03)),(g*x,y+min(l,b),zf(g*x,y-.03)+.02),r))
    M['wf%d'%i]=join(*q)
M['wtong']=mc(lambda p:ell(p,(0,0,0),(.24,.10,.42)),(-.3,-.2,-.5),(.3,.2,.5),.024,A(255,110,140))
M['wteeth']=decal(whead(0),-.36,*teeth(.24,.10,4),1.6,.012,edge=.84);M['wo']=decal(whead(0),-.38,*hole(.09,.08),1.6,.012);M['wsm']=decal(whead(0),-.32,*smile(.22,.15),1.6,.012)
def wbody(p): return smin(smin(ell(p,(0,1.05,0),(.52,.46,.42)),ell(p,(0,1.80,0),(.74,.58,.52)),.22),cap(p,(0,2.1,0),(0,2.45,.02),.34,.30),.12)
def wbc(V,N):
    C=mixc(np.tile(FV,(len(V),1)),FL_,st(.42,.34,np.hypot(V[:,0],(V[:,1]-1.75)*.75))*(V[:,2]>0));return C
M['wbody']=mc(wbody,(-.9,.5,-.7),(.9,2.85,.7),.03,wbc)
def boxc(V,N):
    a=ang(V)*.56/.30;r=(V[:,1]-.62)/.27;i=np.floor(r);x=((a+.5*(i%2))%1-.5)*3.3;y=((r%1)-.45)*3.0;h=(x*x+y*y-.62)**3-x*x*y**3<0;C=mixc(np.tile(W_,(len(V),1)),A(255,50,90),h*1.);return mixc(C,A(255,50,90),1.*(V[:,1]>1.10))
M['boxer']=mc(lambda p:np.maximum(wbody(p)-.05,p[:,1]-1.18),(-.75,.45,-.65),(.75,1.3,.65),.0145,boxc)
VE=A(238,40,52)
def vest(p): return np.maximum(smin(smin(ell(p,(0,1.05,0),(.60,.54,.50)),ell(p,(0,1.80,0),(.80,.64,.58)),.22),cap(p,(0,2.1,0),(0,2.52,.02),.41,.39),.10),np.maximum(p[:,1]-2.55,.78-p[:,1]))
def vc(r,c,V):   # a white zigzag across the chest
    C=np.tile(VE,(len(V),1));y=V[:,1];z=np.abs(((c+.0)%6)-2.5);q=np.floor(-r);C=mixc(C,A(255,246,226),1.*(np.isin(q-np.round(z*1.),(17,18))));C=mixc(C,A(255,206,60),1.*(np.isin(q-np.round(z),(13,))));return mixc(C,A(190,20,44),1.*((y>2.36)|(y<.90)))
v=mc(vest,(-1.0,.7,-.8),(1.0,2.65,.8),.0215,W_);V=v[0][:,:3];knit('vest',v,-V[:,1]/.115,ang(V)*.76/.115,vc)
def paw(p): return np.minimum.reduce([smin(ell(p,(0,.0,0),(.20,.18,.17)),ell(p,(x,.15,.05),(.075,.10,.09)),.05) for x in(-.12,0,.12)])
M['wpaw']=mc(paw,(-.3,-.3,-.3),(.3,.35,.3),.022,FV)
M['wfoot']=mc(lambda p:np.minimum.reduce([smin(ell(p,(0,.12,0),(.26,.17,.28)),ell(p,(x,.10,.24),(.095,.10,.13)),.05) for x in(-.16,0,.16)]),(-.4,-.12,-.4),(.4,.4,.45),.028,FV)
M['needle']=join(lathe([(.001,0),(.02,.06),(.042,.22),(.045,.5),(.045,2.1)],14,(196,226,255)),sphere((0,2.16,0),(.12,.12,.12),(255,208,40),16,12))
# ---- the house, knitted, 3 wide
HW,HD,HH=1.35,1.15,1.9
def house(p):
    q=np.abs(p-A(0,HH/2,0))-A(HW-.12,HH/2,HD-.12);d=np.linalg.norm(np.maximum(q,0),axis=1)+np.minimum(q.max(1),0)-.12
    y=p[:,1]-HH;n=math.hypot(1.35,1.72);r=np.maximum(np.maximum((np.abs(p[:,0])*1.35+(y-1.45)*1.72)/n,-y-.05),np.abs(p[:,2])-HD-.22)-.09
    c=np.maximum(np.abs(p[:,0]-.75)-.18,np.maximum(np.abs(p[:,2])-.2,np.abs(p[:,1]-2.9)-.55))-.05
    return np.maximum(np.minimum(np.minimum(d,r),c),-p[:,1])
SHO=.145
def hc(r,c,V):
    x,y,z=V.T;C=np.tile(A(255,240,206),(len(V),1));rf=(y>HH-.06);C=mixc(C,A(236,60,84),rf*1.);C=mixc(C,A(255,150,170),1.*(rf&(np.floor(-r)%4==0)));f=(z>HD-.3)&~rf;C=mixc(C,A(40,130,210),1.*(f&(np.abs(x+.55)<.36)&(y<1.25)));C=mixc(C,A(255,214,60),1.*(f&(np.hypot(x+.33,y-.62)<.08)))
    wi=f&(np.abs(x-.55)<.44)&(np.abs(y-1.02)<.42);C=mixc(C,A(70,190,230),wi*1.);C=mixc(C,A(255,120,60),1.*(wi&((np.abs(np.abs(x-.55)-.40)<.075)|(np.abs(np.abs(y-1.02)-.36)<.07)|(np.abs(x-.55)<.05))));return mixc(C,A(110,80,160),1.*((np.abs(x-.75)<.26)&(np.abs(z)<.3)&(y>2.72)&(np.abs(x)*1.35+(y-HH-1.45)*1.72>.22)))
v=mc(house,(-1.9,-.05,-1.6),(1.9,3.7,1.6),.036,W_);V=v[0][:,:3];per=np.where(np.abs(v[0][:,5])>.6,V[:,0],np.where(V[:,0]>0,HW+HD-V[:,2],-(HW+HD-V[:,2])));knit('house',v,-V[:,1]/SHO,per/SHO,hc,rev=True)
# ---- a tree and the sun
v=mc(lambda p:np.minimum.reduce([np.maximum(np.hypot(p[:,0],p[:,2])-r*np.clip((t-p[:,1])/(t-b),0,1.05),np.abs(p[:,1]-(b+t)/2)-(t-b)/2)*.8-.08 for b,t,r in((.7,1.75,.80),(1.25,2.3,.66),(1.8,2.9,.50))]+[cap(p,(0,.0,0),(0,.9,0),.17,.15)]),(-1.1,-.1,-1.1),(1.1,3.1,1.1),.036,W_);V=v[0][:,:3];knit('tree',v,-V[:,1]/.14,ang(V)*.7/.14,lambda r,c,V:mixc(mixc(np.tile(A(34,164,96),(len(V),1)),A(190,240,120),1.*(np.floor(-r)%5==0)),A(170,96,56),1.*(V[:,1]<.60)),rev=True)
def sun(p):
    d=ell(p,(0,0,0),(1.,1.,.62))
    for i in range(12): a=i*pi/6+.26;e=A(math.sin(a),math.cos(a),0);d=smin(d,cap(p*A(1,1,1.3),e*.85,e*1.48,.24,.05),.05)
    return d
v=mc(sun,(-1.65,-1.65,-.75),(1.65,1.65,.75),.034,W_);V=v[0][:,:3];knit('sun',v,-V[:,1]/.14,V[:,0]/.14,lambda r,c,V:mixc(np.tile(A(255,214,40),(len(V),1)),A(255,150,30),st(.98,1.10,np.hypot(V[:,0],V[:,1]))),rev=True)
for n,(c,k,y) in dict(sgrin=(*smile(.34,.28),-.22),so=(*hole(.22,.28,.2),-.40),steeth=(*teeth(.34,.13,5),-.38)).items(): M[n]=decal(sun,y,c,k,.9,.03)
# ---- the hill: rows along x, unravels from the far end
HZ0,HZ1,HX=-10.,8.0,9.
hy=lambda x,z:-.010*(x*x+z*z)-.30*np.maximum(0,z-2.0)**2
def hill():
    S=.27;nz=int((HZ1-HZ0)/S*5);nx=int(2*HX/S*5);z=np.linspace(HZ0,HZ1,nz);x=np.linspace(-HX,HX,nx);Z,X=np.meshgrid(z,x,indexing='ij');X,Z=X.ravel(),Z.ravel();P=np.c_[X,hy(X,Z),Z];N=norm(np.c_[.02*X,np.ones(len(X)),.02*Z+.6*np.maximum(0,Z-2.0)]);i=(np.arange(nz-1)[:,None]*nx+np.arange(nx-1)[None]).ravel();T=np.concatenate([np.stack([i,i+nx,i+nx+1],1),np.stack([i,i+nx+1,i+1],1)])
    return np.concatenate([P,N,N,np.zeros((len(P),3))],1).astype(np.float32),T.astype(np.int32),S
hv,ht,HS=hill()
def gc(r,c,V):
    x,z=V[:,0],V[:,2];C=np.tile(A(112,206,70),(len(V),1));C=mixc(C,A(84,184,72),1.*(np.floor(z/HS/6)%2==0))
    g=np.random.default_rng(4)
    for i in range(56):
        a,b=g.uniform(-7,7),g.uniform(-9,6)
        if abs(a)<1.9 and -1.<b<1.6: continue
        d=np.hypot(x-a,(z-b));C=mixc(C,A(*[(255,255,255),(255,130,170),(255,220,70)][i%3]),1.*(d<.27));C=mixc(C,A(255,170,40),1.*(d<.11))
    return C
knit('hill',(hv,ht),hv[:,2]/HS,hv[:,0]/HS,gc,both=False);_z=hv[ht][:,:,2].mean(1);_k=np.maximum(-_z,6+(_z-3.2)*3);_o=np.argsort(_k,kind='stable');KN['hill']['o']=_k[_o];M['hill']=(M['hill'][0],ht[_o]) # first the near end
g_=60.;M['floor']=(np.array([[-g_,0,-g_,0,1,0,0,1,0,255,255,255],[-g_,0,7,0,1,0,0,1,0,255,255,255],[g_,0,7,0,1,0,0,1,0,255,255,255],[g_,0,-g_,0,1,0,0,1,0,255,255,255]],np.float32),np.array([[0,1,2],[0,2,3]],np.int32))
# ---- the heap of wool: loops on a growing dome, in the order in which things come undone
HEAPC=[((238,40,52),16),((255,240,206),13),((236,60,84),12),((34,164,96),9),((255,214,40),20),((74,170,250),46),((112,206,70),34)]
def heap():
    g=np.random.default_rng(3);out=[];cnt=[];N=sum(n for _,n in HEAPC);i=0;K=[c for c,n in HEAPC for _ in range(n)]
    for i in range(N):
        s=((i+3)/N)**.40;c=norm(A(g.normal(),abs(g.normal())*.75+.05,g.normal()*.9));u=norm(np.cross(c,g.normal(size=3)));w=np.cross(c,u);a=np.linspace(0,2*pi*g.uniform(.8,1.25),30);r=g.uniform(.45,.85)
        q=c[None]*np.cos(r)+(u[None]*np.cos(a)[:,None]*(1+.2*np.sin(a*3+i))[:,None]+w[None]*np.sin(a)[:,None])*np.sin(r);q=norm(q)*(s*(1+.05*np.sin(a*5+i)))[:,None];q[:,1]=np.abs(q[:,1])*.80+.03;q[:,0]*=1.15;m=tubemesh(q,.034,K[i],9);out.append(m);cnt.append(len(m[1]))
    return join(*out),np.cumsum(cnt)
M['heap'],HEAPN=heap()
# ---- the pig in the tub
PK=A(255,158,184)
def phead(p):
    d=smin(ell(p,(0,0,0),(.42,.38,.36)),ell(p,(0,-.05,.34),(.17,.13,.13)),.05)
    for g in(-1,1): d=smin(d,cap(p*A(1,1,1.7),(g*.24,.24,.02),(g*.44,.46,.10),.13,.03),.04)
    return d
M['phead']=mc(phead,(-.6,-.5,-.45),(.6,.6,.6),.024,lambda V,N:mixc(np.tile(PK,(len(V),1)),A(190,60,100),sum(st(1.1,.9,np.linalg.norm((V-A(q*.06,-.05,.47))/A(.032,.05,.06),axis=1)) for q in(-1,1))))
M['pbody']=mc(lambda p:ell(p,(0,0,0),(.46,.50,.40)),(-.6,-.6,-.5),(.6,.6,.5),.035,PK)
M['pscr']=decal(phead,-.24,*hole(.15,.11,.3),.9,.012,edge=.84)
M['pcap']=mc(lambda p:np.maximum(ell(p,(0,.12,-.03),(.45,.42,.42))-.02*np.sin(np.arctan2(p[:,0],p[:,2])*14)*st(.35,.1,p[:,1]),.10-p[:,1]),(-.6,.0,-.6),(.6,.7,.6),.024,lambda V,N:mixc(np.tile(A(110,220,255),(len(V),1)),W_,1.*((np.sin(V[:,0]*17)*np.sin(V[:,1]*17)*np.sin(V[:,2]*17+1))>.35)))
M['tub']=move(lathe([(.001,.10),(.55,.10),(.80,.22),(.95,.55),(1.0,.92),(1.08,.96),(1.08,1.04),(1.,1.06),(.92,1.),(.001,.98)],40,lambda p:(150,226,255) if p[0]<.95 and p[1]>.97 else (250,252,255)),s=(1.05,.85,.70))
def foam():
    g=np.random.default_rng(1);return join(*[sphere((math.cos(a)*r*1.0,.88+g.uniform(-.02,.10),math.sin(a)*r*.62),g.uniform(.10,.22),(255,255,255),14,10) for a,r in zip(g.uniform(0,6.28,26),g.uniform(.35,.86,26))])
M['foam']=foam()
NT=60
for i in range(NT): M['tube%d'%i]=tubemesh([[0,0,0],[0,.5,0],[0,1,0]],1,W_)
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<256
FULL={k:len(M[k][1]) for k in M}
if __name__=='__main__':
    for k,(v,t) in M.items():
        if k[:4]!='tube': print(k,len(v),len(t),end=' | ')
