"""Models for this film: a chameleon, a fly, three things that get stuck to a tongue, and a moon with a face. All built from formulas, facing +z."""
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
def grin(w,h,up,n):
    c=lambda a:(w*math.cos(a),h*math.sin(a)*(1 if math.sin(a)<0 else .45)+up*(math.cos(a)**2))
    def k(x,y): yy=y-up*(x/w)**2;g=abs(((x/w*n+.5)%1)-.5);return (70,24,52) if g<.045 or abs(yy+h*.22)<h*.055 else TT
    return c,k
def hole(w,h,tongue=.35):
    return (lambda a:(w*math.cos(a)*(1-.10*math.sin(a)),h*math.sin(a))),(lambda x,y:TG if (x/w/.75)**2+((y+h)/h/(.35+tongue))**2<1 else DK)
def tubemesh(P,r,col,seg=18):
    P=np.asarray(P,float);n=len(P);r=np.broadcast_to(np.asarray(r,float),(n,));t=norm(np.gradient(P,axis=0));u=np.zeros_like(P);v0=np.array([.03,.9,.4])
    for i in range(n): v0=v0-t[i]*(v0@t[i]);v0=v0/(np.linalg.norm(v0)+1e-9);u[i]=v0
    w=np.cross(t,u);a=np.linspace(0,2*np.pi,seg,endpoint=False);N=np.cos(a)[None,:,None]*u[:,None]+np.sin(a)[None,:,None]*w[:,None];V=(P[:,None]+N*r[:,None,None]).reshape(-1,3);N=N.reshape(-1,3);col=np.array(col,float);K=np.repeat(col,seg,0) if col.ndim==2 else np.tile(col,(n*seg,1))
    i=np.arange(n-1)[:,None]*seg;j=np.arange(seg)[None];k=(j+1)%seg;a0=(i+j).ravel();a1=(i+k).ravel();T=np.concatenate([np.stack([a0,a1,a1+seg],1),np.stack([a0,a1+seg,a0+seg],1)])
    b=len(V);V=np.concatenate([V,P[:1],P[-1:]]);N=np.concatenate([N,-t[:1],t[-1:]]);K=np.concatenate([K,K[:1],K[-1:]]);jj=np.arange(seg);kk=(jj+1)%seg
    T=np.concatenate([T,np.stack([np.full(seg,b),kk,jj],1),np.stack([np.full(seg,b+1),(n-1)*seg+jj,(n-1)*seg+kk],1)]);return np.concatenate([V,N,N,K],1).astype(np.float32),T.astype(np.int32)
for k in list(M):
    if k not in('ball','puff','trunk') and k[:2] not in('mt','cl') and k[:3]!='bld': del M[k]
M['blob']=sphere((0,0,0),1,W_,40,26)
M['lid']=mc(lambda p:np.maximum(np.linalg.norm(p,axis=1)-1.06,-p[:,1]),(-1.2,-.1,-1.2),(1.2,1.2,1.2),.07,W_)
# ---- the chameleon. Painted in light colors, tinted per frame (he changes color with his mood)
CG=A(120,226,60);CY=A(250,240,90);CD=A(30,160,110);NC=6
def mouthp(o): return -.17-.13*o,.50+.06*o,.03+.50*o
def chead(o):
    def f(p):
        d=smin(ell(p,(0,.08,-.05),(.62,.52,.66)),ell(p,(0,-.20-.20*o,.20),(.60+.03*o,.34+.16*o,.56)),.16)
        d=smin(d,cap(p*A(1.7,1,1),(0,.35,-.10),(0,1.18,-.50),.42,.12),.16)      # the casque
        for g in(-1,1): d=smin(d,ell(p,(g*.50,.22,.24),(.30,.30,.32)),.08)       # eye turrets
        return d
    return f
def chm(o):
    f=chead(o);cy,a,b=mouthp(o);g=lambda p:ell(p,(0,cy,.75),(a,b,.85))
    def col(V,N):
        ins=st(.05,.02,g(V))*(V[:,2]>-.05);C=np.tile(CG,(len(V),1));C=mixc(C,CD,st(.0,.5,np.sin(V[:,1]*9+np.abs(V[:,0])*6-V[:,2]*5)-.45)*(V[:,2]<.35)*(V[:,1]>.0));C=mixc(C,CY,st(-.10,-.16,V[:,1]-cy+b*.0)*st(.0,.12,V[:,2]))
        return mixc(C,mixc(np.tile(A(200,26,70),(len(V),1)),A(70,6,40),st(.62,.05,V[:,2])),ins)
    return mc(lambda p:-smin(-f(p),g(p),.05),(-1.,-1.1,-1.),(1.,1.2,1.),.026,col)
for i in range(NC): M['ch%d'%i]=chm(i/(NC-1.))
def cbody(p): return smin(ell(p,(0,.80,-.55),(.50,.66,.92)),ell(p,(0,1.0,.10),(.40,.44,.44)),.2)
def cbc(V,N):
    C=np.tile(CG,(len(V),1));C=mixc(C,CD,st(.35,.6,np.sin(V[:,2]*8.5+V[:,1]*1.2)));C=mixc(C,CY,st(.34,.26,V[:,1])+st(.28,.20,np.abs(V[:,0]))*st(.1,.2,V[:,2]));return C
M['cbody']=mc(cbody,(-.7,.0,-1.7),(.7,1.7,.8),.028,cbc)
M['cfoot']=mc(lambda p:np.minimum(smin(ell(p,(0,.05,0),(.17,.15,.17)),cap(p,(.05,.05,.05),(.16,.03,.24),.10,.09),.05),smin(ell(p,(0,.05,0),(.17,.15,.17)),cap(p,(-.05,.05,.05),(-.16,.03,.24),.10,.09),.05)),(-.35,-.2,-.25),(.35,.3,.42),.02,CG)
M['spk']=mc(lambda p:np.maximum(ell(p,(0,0,0),(.07,.19,.12)),-p[:,1]-.05),(-.12,-.1,-.16),(.12,.24,.16),.018,CY)
M['tip']=mc(lambda p:-smin(-smin(ell(p,(0,0,0),(.42,.40,.36)),np.sqrt((np.hypot(p[:,0],p[:,1])-.33)**2+(p[:,2]-.18)**2)-.14,.08),ell(p,(0,0,.42),(.24,.24,.26)),.06),(-.6,-.6,-.5),(.6,.6,.6),.024,lambda V,N:mixc(np.tile(A(255,104,140),(len(V),1)),A(214,40,92),st(.30,.20,np.hypot(V[:,0],V[:,1]))*(V[:,2]>0)))
# ---- the fly, about 1 high
FV=A(150,70,235);FD=A(92,34,170)
def fhead(p): return smin(ell(p,(0,0,0),(.40,.36,.32)),ell(p,(0,-.10,.10),(.33,.24,.26)),.08)
M['fhead']=mc(fhead,(-.5,-.5,-.45),(.5,.5,.5),.018,FV)
M['fbody']=mc(lambda p:smin(ell(p,(0,-.36,-.22),(.30,.32,.34)),ell(p,(0,-.72,-.42),(.27,.38,.33)),.08),(-.45,-1.3,-.95),(.45,.1,.3),.02,lambda V,N:mixc(np.tile(FV,(len(V),1)),A(255,214,60),(np.sin(V[:,1]*21)>.15)*(V[:,1]<-.48)))
M['wing']=mc(lambda p:ell(p,(.52,.16,0),(.54,.26,.035)),(-.1,-.2,-.08),(1.15,.5,.08),.018,A(214,246,255))
for n,(c,k,y) in dict(fscr=(*hole(.20,.17,.3),-.15),fo=(*hole(.07,.075),-.17),fgrin=(*grin(.21,.09,.045,4.5),-.15)).items(): M[n]=decal(fhead,y,c,k,.7,.006)
# ---- a pig in a balloon
def bal(V,N):
    a=np.arctan2(V[:,0],V[:,2]);return mixc(np.tile(A(255,70,80),(len(V),1)),A(255,246,214),(np.sin(a*5)>0)*1.)
M['balloon']=mc(lambda p:smin(ell(p,(0,2.25,0),(1.05,1.08,1.05)),ell(p,(0,1.30,0),(.42,.42,.42)),.35),(-1.2,.7,-1.2),(1.2,3.5,1.2),.05,bal)
def weave(V,N): return mixc(np.tile(A(206,136,66),(len(V),1)),A(166,98,44),((np.floor(np.arctan2(V[:,0],V[:,2])*6)+np.floor(V[:,1]*9))%2>0)*1.)
M['basket']=join(mc(lambda p:np.maximum(ell(p,(0,0,0),(.50,.62,.50)),p[:,1]-.02),(-.6,-.7,-.6),(.6,.1,.6),.026,weave),mc(lambda p:np.sqrt((np.hypot(p[:,0],p[:,2])-.48)**2+(p[:,1]-.02)**2)-.075,(-.62,-.12,-.62),(.62,.16,.62),.026,A(232,170,90)))
PK=A(255,164,176)
def pigh(p):
    d=smin(ell(p,(0,0,0),(.40,.37,.36)),ell(p,(0,-.06,.34),(.18,.14,.12)),.05)
    for g in(-1,1): d=smin(d,cap(p*A(1,1,1.3),(g*.24,.26,.02),(g*.34,.46,.10),.10,.04),.04)
    return d
M['pig']=mc(pigh,(-.55,-.5,-.5),(.55,.62,.6),.02,lambda V,N:mixc(np.tile(PK,(len(V),1)),A(190,60,90),sum(st(.050,.035,np.hypot(V[:,0]-g*.065,V[:,1]+.06)) for g in(-1,1))*(V[:,2]>.40)))
M['pscr']=decal(pigh,-.27,*hole(.11,.075,.3),.7,.008,edge=.80)
# ---- a dog in an open plane, nose to +z
RE=A(255,196,30);BL=A(26,92,190)
def plb(V,N): return mixc(np.tile(RE,(len(V),1)),BL,np.maximum((np.abs(V[:,1]+.02)<.09)*1.,(V[:,2]>.72)*1.))
M['pbody']=mc(lambda p:-smin(-smin(ell(p,(0,0,.1),(.42,.42,.98)),cap(p,(0,0,0),(0,.10,-1.5),.34,.12),.15),ell(p,(0,.42,-.12),(.27,.30,.32)),.04),(-.6,-.6,-1.8),(.6,.6,1.2),.032,plb)
wg=lambda y,w,z,c:mc(lambda p:ell(p*A(1,1,1),(0,y,z),(w,.065,c)),(-w-.1,y-.15,z-c-.1),(w+.1,y+.15,z+c+.1),.03,lambda V,N:mixc(np.tile(RE,(len(V),1)),BL,(np.abs(np.abs(V[:,0])-w*.80)<w*.09)*1.))
M['pwing']=join(wg(-.24,1.75,.28,.38),wg(.98,1.85,.28,.38),wg(.12,.62,-1.42,.24),mc(lambda p:ell(p,(0,.42,-1.50),(.05,.40,.26)),(-.12,-.05,-1.85),(.12,.9,-1.15),.024,BL),*[mc(lambda p,x=x:cap(p,(x,-.24,.3),(x*1.06,.98,.3),.035),(min(x,x*1.06)-.08,-.35,.2),(max(x,x*1.06)+.08,1.08,.4),.024,A(120,70,40)) for x in(-1.1,-.42,.42,1.1)])
M['prop']=join(mc(lambda p:np.minimum(ell(p,(0,0,0),(.10,.80,.035)),ell(p,(0,0,.03),(.13,.13,.16))),(-.2,-.9,-.2),(.2,.9,.25),.026,A(120,64,34)))
BR=A(170,104,60)
def dogh(p):
    d=smin(ell(p,(0,0,0),(.35,.36,.33)),ell(p,(0,-.12,.24),(.24,.17,.20)),.06)
    for g in(-1,1): d=smin(d,ell(p,(g*.17,-.20,.28),(.15,.15,.14)),.04)
    return d
M['dogh']=mc(dogh,(-.5,-.5,-.5),(.5,.5,.6),.02,lambda V,N:mixc(mixc(np.tile(BR,(len(V),1)),A(255,236,206),st(.36,.30,np.hypot(V[:,0]*1.1,V[:,1]+.14))*(V[:,2]>.15)),A(52,28,34),st(.07,.055,np.hypot(V[:,0]*.8,V[:,1]+.03))*(V[:,2]>.3)))
M['cap']=mc(lambda p:np.maximum(np.maximum(ell(p,(0,.01,-.02),(.39,.40,.38)),-p[:,1]+.17-.35*np.maximum(-p[:,2],0)),-p[:,1]-.2),(-.5,-.25,-.5),(.5,.5,.45),.022,A(112,52,30))
M['dscr']=decal(dogh,-.27,*hole(.15,.10,.35),.8,.008,edge=.82)
# ---- somebody in a flying saucer
M['ufo']=mc(lambda p:smin(ell(p,(0,0,0),(1.45,.27,1.45)),ell(p,(0,-.12,0),(.85,.34,.85)),.1),(-1.6,-.6,-1.6),(1.6,.4,1.6),.045,lambda V,N:mixc(mixc(np.tile(A(206,214,236),(len(V),1)),A(255,70,150),st(1.05,1.12,np.hypot(V[:,0],V[:,2]))*st(1.33,1.28,np.hypot(V[:,0],V[:,2]))*(np.sin(np.arctan2(V[:,0],V[:,2])*12)>0)),A(120,130,180),(V[:,1]<-.2)*1.))
def alh(p):
    d=smin(ell(p,(0,.42,0),(.46,.40,.40)),ell(p,(0,.10,.0),(.26,.30,.24)),.12)
    for g in(-1,1): d=smin(d,cap(p,(g*.18,.74,0),(g*.36,1.12,0),.05,.04),.05);d=smin(d,ell(p,(g*.37,1.16,0),(.10,.10,.10)),.03)
    return d
M['alien']=mc(alh,(-.65,-.25,-.55),(.65,1.35,.55),.024,A(90,240,190))
M['ascr']=decal(alh,.17,*hole(.13,.10,.3),.7,.008,edge=.82)
# ---- the moon, radius 1, with craters and a face in relief
rg=np.random.default_rng(4);CR=[]
while len(CR)<34:
    n=norm(rg.normal(size=3));r=rg.uniform(.07,.21)
    if n[2]>.45 and abs(n[0])<.62 and -.62<n[1]<.45: continue
    if all(np.linalg.norm(n-m)>1.15*(r+q) for m,q in CR): CR.append((n,r))
def moonf(p):
    l=np.linalg.norm(p,axis=1);n=p/np.maximum(l,1e-9)[:,None];h=np.zeros(len(p))
    for c,r in CR: d=np.linalg.norm(n-c,axis=1)/r;h+=np.where(d<1,-.22*r*(1-d**4),0)+.09*r*np.exp(-((d-1.06)/.22)**2)
    return smin(l-1-h,ell(p,(0,-.06,.98),(.15,.13,.17)),.06)
def moonc(V,N):
    n=norm(V);C=np.tile(A(226,222,232),(len(V),1))
    for c,r in CR: C=mixc(C,A(172,166,196),st(1.,.88,np.linalg.norm(n-c,axis=1)/r))
    for g in(-1,1): C=mixc(C,A(255,170,176),.7*st(.15,.10,np.linalg.norm((n-norm(A(g*.52,-.16,.8)))*A(1,1.4,1),axis=1)))
    return C
M['moon']=mc(moonf,(-1.2,)*3,(1.2,)*3,.019,moonc)
mf=lambda p:np.linalg.norm(p,axis=1)-1
for n,(c,k,y) in dict(msleep=(*hole(.075,.045,.0),-.36),mscr=(*hole(.21,.17,.30),-.40),mflat=((lambda a:(.17*math.cos(a),.028*math.sin(a)+.03*math.sin(2*math.cos(a)*2.4))),(lambda x,y:(52,14,40)),-.36)).items(): M[n]=decal(mf,y,c,k,1.4,.012)
M['zed']=join(box((0,.16,0),(.36,.08,.06),W_),box((0,-.16,0),(.36,.08,.06),W_),move(box((0,0,0),(.42,.085,.06),W_),rz=.75))
M['cactus']=mc(lambda p:np.minimum.reduce([cap(p,(0,0,0),(0,2.0,0),.30,.27),smin(cap(p,(0,.9,0),(.72,.95,0),.17),cap(p,(.72,.95,0),(.75,1.6,0),.19,.17),.08),smin(cap(p,(0,.6,0),(-.66,.66,0),.16),cap(p,(-.66,.66,0),(-.70,1.15,0),.18,.16),.08)]),(-1.,-.3,-.4),(1.05,2.4,.4),.045,lambda V,N:mixc(np.tile(A(40,168,112),(len(V),1)),A(110,214,130),(np.sin(np.arctan2(N[:,0],N[:,2])*7)>.3)*1.))
NT=60
for i in range(NT): M['tube%d'%i]=tubemesh([[0,0,0],[0,.5,0],[0,1,0]],1,W_)
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<256
