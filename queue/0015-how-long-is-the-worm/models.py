"""Models for this film: the worm, the mole and his lamp, the underground train, the bones, the dragon."""
import os,sys,glob,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
from meshes import M,ID,ell,cap,smin,mc,join,move,box,lathe,sphere,norm
FONT=(glob.glob('/usr/share/fonts/**/ArchivoBlack-Regular.ttf',recursive=True)+['/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'])[0]
KEEP=('duck','billu','billl','tongue','throat','ball','wing','foot','leg','puff','crumb','tuft','tuft2','daisy','crown','trunk','bush','cl0','cl1','cl2')
for k in list(M):
    if k not in KEEP: del M[k]
W_=np.array([255,255,255.]);A_=lambda *a:np.array(a,float)
M['bar']=lathe([(.001,0),(1,0),(1,1),(.001,1)],20,W_)
# --- worm: a tube along any curve, rings painted and swollen by arc length
WP=A_(255,150,160);WD=A_(240,112,136);WB=A_(255,186,176)
def wormmesh(P,r,s0,seg=20,cap_=True):
    """P: points, r: radius, s0: arc length label of every point (the rings move with it)"""
    P=np.asarray(P,float);n=len(P);r=np.broadcast_to(np.asarray(r,float),(n,));t=norm(np.gradient(P,axis=0));u=np.zeros_like(P);v0=np.array([0,0,1.])
    for i in range(n): v0=v0-t[i]*(v0@t[i]);v0=v0/(np.linalg.norm(v0)+1e-9);u[i]=v0
    w=np.cross(t,u);a=np.linspace(0,2*np.pi,seg,endpoint=False);ph=(s0/.105)%1;g=np.abs(np.sin(np.pi*ph))**.55;rr=r*(.90+.13*g)
    N=np.cos(a)[None,:,None]*u[:,None]+np.sin(a)[None,:,None]*w[:,None];V=P[:,None]+N*rr[:,None,None]
    band=np.clip(1-np.abs(((s0/2.1)%1)-.5)/.085,0,1)**.3;k=np.where(g>.42,1,0)[:,None];c=WD*(1-k)+WP*k;c=c*(1-.8*band[:,None])+(WB*k+A_(236,140,120)*(1-k))*.8*band[:,None]
    K=np.repeat(c,seg,0);V=V.reshape(-1,3);N=N.reshape(-1,3);i=np.arange(n-1)[:,None]*seg;j=np.arange(seg)[None];k=(j+1)%seg
    a0=(i+j).ravel();a1=(i+k).ravel();T=np.concatenate([np.stack([a0,a1,a1+seg],1),np.stack([a0,a1+seg,a0+seg],1)])
    b=len(V);V=np.concatenate([V,P[:1],P[-1:]]);N=np.concatenate([N,-t[:1],t[-1:]]);K=np.concatenate([K,K[:2]]);jj=np.arange(seg);kk=(jj+1)%seg
    T=np.concatenate([T,np.stack([np.full(seg,b),kk,jj],1),np.stack([np.full(seg,b+1),(n-1)*seg+jj,(n-1)*seg+kk],1)]);return np.concatenate([V,N,N,K],1).astype(np.float32),T.astype(np.int32)
for i in range(6): M['worm%d'%i]=wormmesh(np.array([[0,0,0],[0,.5,0],[0,1,0.]]),.1,np.array([0,.5,1.]))
M['whead']=mc(lambda p:smin(ell(p,(0,.03,.0),(.165,.175,.155)),ell(p,(0,-.05,.06),(.135,.10,.12)),.05),(-.2,-.2,-.2),(.2,.25,.22),.0075,lambda V,N:np.where((np.abs(np.sin(V[:,1:2]*26))<.0),WD,WP))
# --- mole, sitting: origin under him
MO=A_(108,84,104);MP=A_(255,160,164)
def mole(p):
    d=smin(ell(p,(0,.36,0),(.36,.37,.31)),ell(p,(0,.74,.05),(.265,.235,.245)),.12);d=smin(d,ell(p,(0,.68,.27),(.12,.095,.15)),.06)
    for a,b in(((0,.95,.05),(.05,1.05,.0)),((-.03,.95,.05),(-.05,1.03,.0))): d=smin(d,cap(p,a,b,.035,.010),.04)
    return d
M['mole']=mc(mole,(-.45,-.03,-.4),(.45,1.12,.50),.0115,lambda V,N:np.where((np.hypot(V[:,0:1]/.24,(V[:,1:2]-.32)/.27)<1)&(V[:,2:3]>.05),A_(156,128,142),MO))
M['mhand']=mc(lambda p:np.minimum.reduce([ell(p,(0,0,0),(.095,.105,.06))]+[cap(p,(x*.6,.05,0),(x,.15-abs(x)*.5,0),.030,.018) for x in(-.09,-.045,0,.045,.09)]),(-.16,-.14,-.09),(.16,.22,.09),.0075,MP)
M['mug']=join(lathe([(.001,0),(.085,0),(.092,.17),(.078,.17),(.075,.13),(.001,.13)],22,lambda p:(255,255,255) if p[1]!=.13 else (120,70,50)),mc(lambda p:np.sqrt((np.hypot(p[:,0]-.10,p[:,1]-.085)-.05)**2+p[:,2]**2)-.014,(.02,.0,-.03),(.18,.17,.03),.006,W_))
def rbox(p,c,h,r): q=np.abs(p-A_(*c))-A_(*h)+r;return np.linalg.norm(np.maximum(q,0),axis=1)+np.minimum(q.max(1),0)-r
CH=A_(64,150,150);CH2=A_(88,184,178)
M['chair']=mc(lambda p:np.minimum.reduce([rbox(p,(0,.62,-.34),(.52,.62,.13),.11),rbox(p,(0,.12,.0),(.50,.17,.36),.07),rbox(p,(-.50,.32,.02),(.11,.33,.38),.09),rbox(p,(.50,.32,.02),(.11,.33,.38),.09)]),(-.68,-.1,-.52),(.68,1.3,.45),.018,lambda V,N:np.where((np.sin(V[:,0:1]*32)>.2)&(V[:,2:3]<-.15),CH2,CH))
M['lampb']=join(lathe([(.001,0),(.13,0),(.13,.05),(.10,.07),(.001,.07)],22,(76,70,92)),lathe([(.12,.30),(.12,.34),(.06,.42),(.001,.43)],22,(76,70,92)),*[move(lathe([(.012,.05),(.012,.31)],8,(76,70,92)),(np.cos(a)*.105,0,np.sin(a)*.105)) for a in np.arange(6)*np.pi/3+.3],mc(lambda p:np.sqrt((np.hypot(p[:,0],p[:,1]-.50)-.09)**2+p[:,2]**2)-.017,(-.13,.38,-.04),(.13,.64,.04),.008,(76,70,92)))
M['lampg']=lathe([(.001,.06),(.085,.07),(.095,.18),(.085,.30),(.001,.31)],22,(255,236,140))
# --- train, nose at x=0, body to the left, floor at 0
RD=A_(238,76,66);CRM=A_(255,244,222)
def train(p): 
    q=p.copy();q[:,0]=np.minimum(p[:,0]+.18*np.clip(p[:,1]-.45,0,1)**1.2,9);d=rbox(q,(-2.1,.60,0),(2.1,.52,.42),.20);return d
def trainc(V,N):
    x,y,z=V.T;c=np.tile(CRM,(len(V),1));c[y<.42]=RD;c[(y>.42)&(y<.455)]=A_(120,40,56);c[y>1.02]=A_(196,200,214)
    u=(-x-.86)%.78;w=(y>.56)&(y<.92)&(u<.56)&(x<-.86);f=(y>.55)&(y<.93)&(((x>-.52)&(x<-.20)&(np.abs(N[:,2])>.5))|((x>-.24)&(np.abs(N[:,0])>.6)&(np.abs(z)<.31)));c[w]=A_(255,226,140);c[f]=A_(150,220,240)
    e=((y>.525)&(y<.955)&(((-x-.825)%.78)<.63)&(x<-.825))&~w;c[e]=A_(120,60,70);return c
M['train']=mc(train,(-4.4,.0,-.5),(.12,1.2,.5),.0165,trainc)
M['wheel']=move(lathe([(.001,-.05),(.15,-.05),(.15,.03),(.17,.03),(.17,.05),(.001,.05)],26,lambda p:(92,88,112) if p[0]>.01 else (170,168,190)),rx=np.pi/2)
# --- bones
BN=A_(255,246,222);BS=A_(226,206,178)
def skull(p):
    d=smin(ell(p,(-.34,.12,0),(.36,.33,.22)),ell(p,(.22,.02,0),(.50,.21,.17)),.12);d=smin(d,cap(p,(-.05,.27,.14),(-.42,.33,.13),.05,.045),.05)
    d=np.maximum(d,-(p[:,1]+.115+.10*np.clip(p[:,0]+.35,-1,0)))
    for c,r in(((-.20,.10),(.150,.140)),((.17,.07),(.10,.075)),((.55,.09),(.045,.035))): e=(np.hypot((p[:,0]-c[0])/r[0],(p[:,1]-c[1])/r[1])-1)*min(r);d=np.maximum(d,-e)
    return d
def teeth(xs,y,up,L=.13): return [move(lathe([(.034,0),(.026,L*.5),(.002,L)],7,(255,255,255)),(x,y,z),rx=0 if up else np.pi) for x in xs for z in(-.10,.10)]
M['skull']=join(mc(skull,(-.75,-.25,-.26),(.76,.50,.26),.0125,BN),*teeth(np.linspace(-.18,.62,9),-.10,False))
M['bjaw']=join(mc(lambda p:np.maximum(smin(cap(p,(0,.03,0),(.30,-.09,0),.085,.08),cap(p,(.30,-.09,0),(1.02,-.04,0),.08,.06),.05),np.abs(p[:,2])-.13)-.01,(-.14,-.24,-.18),(1.14,.16,.18),.0125,BS),*teeth(np.linspace(.34,1.0,8),.0,True,.11))
M['vert']=mc(lambda p:smin(ell(p,(0,0,0),(.10,.085,.10)),cap(p,(0,.05,0),(-.04,.20,0),.035,.02),.04),(-.14,-.12,-.14),(.14,.25,.14),.0105,BN)
M['bone']=mc(lambda p:np.minimum.reduce([smin(cap(p,(0,0,0),(0,1,0),.055,.055),np.minimum(np.linalg.norm(p-A_(x,y,0),axis=1)-.075,9),.05) for x,y in((-.05,0),(.05,0),(-.05,1),(.05,1))]),(-.17,-.12,-.1),(.17,1.12,.1),.0135,BN)
M['rib']=mc(lambda p:np.maximum(np.sqrt((np.hypot(p[:,0]*1.0,(p[:,1]+.36)*.92)-.36)**2+(p[:,2])**2)-.030,-(p[:,0]+.02)),(-.08,-.86,-.06),(.45,.12,.06),.010,BN)
# --- dragon head: origin at the hinge of the jaw, looks along +z
DG=A_(70,190,160);DL=A_(210,244,180);DD=A_(40,140,136)
def dhead(p):
    q=p.copy();q[:,0]=np.abs(q[:,0]);d=smin(ell(q,(0,.20,.02),(.46,.40,.46)),ell(q,(0,.09,.72),(.33,.215,.48)),.18)
    d=smin(d,ell(q,(.15,.255,1.03),(.12,.10,.13)),.06);d=smin(d,cap(q,(.10,.50,.38),(.36,.60,.12),.085,.075),.07);d=smin(d,ell(q,(.36,.10,.12),(.17,.17,.22)),.08)
    d=np.maximum(d,-(np.linalg.norm((q-A_(.165,.285,1.15))/A_(.052,.045,.07),axis=1)-1)*.045)
    return np.maximum(d,-(p[:,1]+.02))
def dcol(V,N):
    x,y,z=V.T;c=np.tile(DG,(len(V),1));m=(y<.045);c[m]=DL
    for a,b,e,r in((.0,.58,.1,.07),(.17,.50,-.12,.06),(-.16,.52,-.10,.05),(.0,.33,.66,.05),(.12,.30,.55,.035),(-.13,.31,.60,.04)): c[(np.hypot(x-a,z-e)<r)&(N[:,1]>.4)]=DD
    n=(np.hypot((np.abs(x)-.165)/.055,(y-.285)/.048)<1.05)&(z>1.02);c[n]=A_(30,70,84);return c
M['dhead']=mc(dhead,(-.62,-.06,-.5),(.62,.75,1.28),.0165,dcol)
def djaw(p): return np.maximum(smin(ell(p,(0,-.02,.62),(.30,.17,.52)),ell(p,(0,-.02,.05),(.42,.24,.36)),.12),p[:,1]+.02)
M['djaw']=mc(djaw,(-.5,-.32,-.4),(.5,.02,1.2),.0165,lambda V,N:np.where(N[:,1:2]>.8,A_(190,40,64),np.where(np.sin(V[:,2:3]*24)>.86,A_(180,220,150),DL)))
def cone(a,b,r,C,n=12,bend=0):
    a=A_(*a);b=A_(*b);d=norm(b-a);L=np.linalg.norm(b-a);v,t=lathe([(r,0),(r*.86,L*.3),(r*.55,L*.65),(r*.05,L)],n,C);u=norm(np.cross(d,[.3,.2,.9]));w=np.cross(u,d);R=np.stack([u,d,w],1);v=v.copy();v[:,:3]=v[:,:3]@R.T+a
    for k in(3,6): v[:,k:k+3]=v[:,k:k+3]@R.T
    return v,t
HC=lambda p:(255,232,170) if int(p[1]*9)%2 else (240,200,124)
M['dhorn']=join(*[cone((q*.27,.48,-.14),(q*.52,1.02,-.55),.115,HC,16) for q in(-1,1)],*[cone((0,.50-.1*i,-.25-.12*i),(0,.80-.1*i,-.50-.12*i),.10,(255,150,84)) for i in range(2)])
M['dear']=join(*[cone((q*.42,.22,-.05),(q*.86,.44,-.30),.15,(255,150,84)) for q in(-1,1)])
M['dteu']=join(*[cone((q*x,.0,z),(q*x,-L,z+.01),.045,(255,255,255),9) for q in(-1,1) for x,z,L in((.17,1.08,.19),(.25,.92,.12),(.285,.76,.12),(.29,.60,.12),(.05,1.15,.10))])
M['dtel']=join(*[cone((q*x,-.05,z),(q*x,.10,z),.04,(255,255,255),9) for q in(-1,1) for x,z in((.13,1.02),(.21,.86),(.24,.68))])
def hemi(C):
    th=np.linspace(np.pi/2-.02,np.pi,20);v,t=lathe([(max(np.sin(x),1e-4),-np.cos(x)) for x in th],40,C);n=norm(v[:,:3]);v=v.copy();v[:,3:6]=n;v[:,6:9]=n;return v,t
M['lid']=hemi(DG*.92)
M['dneck']=mc(lambda p:smin(cap(p,(0,.05,-.25),(-.45,-.35,-.85),.37,.46),cap(p,(-.45,-.35,-.85),(-1.7,-1.0,-1.3),.46,.8),.2),(-2.7,-2.,-2.3),(.5,.6,.25),.035,lambda V,N:np.where(np.sin(V[:,0:1]*5+V[:,1:2]*4)>.75,DD,DG))
M['coin']=move(lathe([(.001,-.012),(.07,-.012),(.07,.012),(.001,.012)],18,(255,206,64)),rx=.5)
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<256
if __name__=='__main__':
    for k,(v,t) in M.items(): print(k,len(v),len(t),end=' | ')
