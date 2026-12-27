"""Models for this film: the two-faced blocks, the hall of mirrors, the mouse.
A block is built so that a camera 45 degrees up sees one outline from the front and another one from behind (that is what a mirror sees).
Screen height from the front u=c*y-s*z, from behind v=c*y+s*z. Give both outlines over the same x and solve: y=(u+v)/2c, z=(v-u)/2s.
The near edge carries (low u, high v), the far edge (high u, low v). Straight lines in between fill both outlines exactly."""
import os,sys,glob,math,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
from meshes import M,ID,ell,cap,smin,mc,join,move,box,lathe,sphere,norm,flat,MOUTH
FONT=(glob.glob('/usr/share/fonts/**/ArchivoBlack-Regular.ttf',recursive=True)+['/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'])[0]
for k in list(M):
    if k!='ball': del M[k]
W_=np.array([255,255,255.]);C=S=math.sqrt(.5);E=1e-4
M['bar']=lathe([(.001,0),(1,0),(1,1),(.001,1)],14,W_);M['knob']=sphere((0,0,0),1,W_,28,18)
q=lambda x:np.sqrt(np.maximum(0,1-x*x))
A_=.86
def rsq(x,r=.10): return A_-r+np.sqrt(np.maximum(0,r*r-np.maximum(0,np.abs(x)-(1-r))**2))
JA=.12
def arrow(x): return np.where(x<JA,.29,np.maximum(.98*(1-x)/(1-JA),0))
def mouse_hi(x): a=np.abs(x);f=np.where(a<.84,-.12+.74*np.sqrt(np.maximum(0,1-(x/.84)**2)),-9);e=np.where(np.abs(a-.60)<.40,.56+np.sqrt(np.maximum(0,.16-(a-.60)**2)),-9);return np.maximum(f,e)
def mouse_lo(x):
    a=np.abs(x);f=lambda a:-.12-.74*np.sqrt(np.maximum(0,1-(a/.84)**2));e=lambda a:.56-np.sqrt(np.maximum(0,.16-(a-.60)**2));w=np.clip((a-.76)/.16,0,1);g=f(.76)*(1-w)+e(.92)*w;return np.where(a<.76,f(a),np.where(a<.92,g,e(a)))
def cat_hi(x): a=np.abs(x);f=-.14+.64*q(x)**.9;e=np.where(a<.76,.36+(a-.22)/.54*.72,.36+(1.0-a)/.24*.72-.12*(a-.76)/.24);return np.where(a<.22,f,np.maximum(f,e))
def cat_lo(x): return -.14-.66*q(x)**.9
# name: outline from the front (low, high), outline in the mirror (low, high), jumps in x, colour, side colour
SHAPES={'round':((lambda x:-q(x)),q,(lambda x:-rsq(x)),rsq,(),(255,88,140),(214,44,110)),
 'arrow':((lambda x:-arrow(x)),arrow,(lambda x:-arrow(-x)),(lambda x:arrow(-x)),(JA,-JA),(255,202,52),(236,140,24)),
 'mouse':(mouse_lo,mouse_hi,cat_lo,cat_hi,(),(150,160,204),(98,104,160))}
def paint(name,x,d,s,col):   # d: distance from the middle of the block, along the picture; the same seen from both sides
    K=np.tile(np.array(col,float),(len(x),1))
    if name=='mouse':
        a=np.abs(x);K[(np.abs(a-.72)<.115)&(np.abs(np.abs(d)-.075-.25*(a-.6))<.020)]=(70,72,120)
        K[((a-.36)/.115)**2+(d/.150)**2<1]=(38,30,58);K[(a-.36)**2+(d-.0)**2<.046**2]=(255,255,255)
        K[(x/.100)**2+(d/.075)**2<1]=(255,110,146)
    return K
def block(name,y0=.72,ns=150):
    lu,hu,lv,hv,J,col,side=SHAPES[name];y0=.60 if name=='arrow' else y0;ns,nx=(260,801) if name=='mouse' else (ns,321);X=np.concatenate([np.sin(np.linspace(-1,1,nx)*np.pi/2)*(1-E)]+[[j-E,j+E] for j in J]);X=np.unique(X);X=X[[all(abs(x-j)>2e-3 or abs(abs(x-j)-E)<1e-6 for j in J) for x in X]];n=len(X)
    f=np.stack([lu(X),hv(X)],1);b=np.stack([hu(X),lv(X)],1)
    sv=np.linspace(0,1,ns);U=(f[:,None,0]*(1-sv)+b[:,None,0]*sv);V=(f[:,None,1]*(1-sv)+b[:,None,1]*sv);XX=np.repeat(X[:,None],ns,1)
    P=np.stack([XX,y0+(U+V)/2/C,(V-U)/2/S],-1).reshape(-1,3);SV=np.tile(sv,n);hh=((b[:,0]-f[:,0])+(f[:,1]-b[:,1]))[:,None]/2;K=paint(name,XX.ravel(),((sv-.5)*hh).ravel(),SV,col)
    i,j=np.meshgrid(np.arange(n-1),np.arange(ns-1),indexing='ij');a=(i*ns+j).ravel();T=np.concatenate([np.stack([a,a+ns,a+1],1),np.stack([a+1,a+ns,a+ns+1],1)])
    g=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]);T[g[:,1]<0]=T[g[:,1]<0][:,::-1];g=np.where(g[:,1:2]<0,-g,g);N=np.zeros_like(P)
    for k in range(3): np.add.at(N,T[:,k],g)
    N=norm(N)
    # the wall: once round the rim, straight down
    G=P.reshape(n,ns,3);ring=np.concatenate([G[:,0],G[-1,1:-1],G[::-1,-1],G[0,-2:0:-1]]);keep=np.linalg.norm(ring-np.roll(ring,1,0),axis=1)>1e-6;ring=ring[keep];m=len(ring)
    d=np.roll(ring,-1,0)-np.roll(ring,1,0);nn=np.stack([-d[:,2],0*d[:,0],d[:,0]],1);l=np.linalg.norm(nn,axis=1);nn=nn/np.maximum(l,1e-9)[:,None]
    ar=(ring[:,0]*np.roll(ring[:,2],-1)-np.roll(ring[:,0],-1)*ring[:,2]).sum()
    if ar>0: nn=-nn
    for i_ in range(m):
        if l[i_]<1e-5: nn[i_]=nn[i_-1]
    # which way is out: test against the centre line of the wall
    O=norm(N+0);R=np.r_[np.arange(n)*ns];Pk=np.round(P,5);O=N.copy();idx={tuple(r):t for t,r in enumerate(np.round(P,5).tolist())}
    idx={tuple(r):t for t,r in enumerate(np.round(P,5).tolist())}
    for r,e in zip(np.round(ring,5).tolist(),nn):
        t=idx.get(tuple(r))
        if t is not None: O[t]=norm(e+np.array([0,.8,0]))
    jm=np.zeros(m,bool)
    for j in J: jm|=np.abs(ring[:,0]-j)<2*E   # no ink where the shaft of the arrow meets its head
    if name=='mouse': a=np.abs(ring[:,0]);jm|=(a>.185)&(a<.26)   # nor down the inner side of the ears
    lev=np.linspace(0,1,7);WP=[];WN=[];WO=[];WK=[];WT=[];sc=np.array(side,float)
    for h in lev:
        p=ring.copy();p[:,1]*=1-h;WP.append(p);WN.append(nn);WO.append(norm(nn+np.array([0,.8 if h==0 else 0,0]))*(~jm)[:,None]);WK.append(np.tile(sc*(1.06-.16*h),(m,1)))
    for r in range(len(lev)-1):
        a=np.arange(m);b_=(a+1)%m;o1=r*m;o2=o1+m;WT+=[np.stack([o1+a,o2+a,o1+b_],1),np.stack([o1+b_,o2+a,o2+b_],1)]
    WP=np.concatenate(WP);WN=np.concatenate(WN);WT=np.concatenate(WT);g=np.cross(WP[WT[:,1]]-WP[WT[:,0]],WP[WT[:,2]]-WP[WT[:,0]]);fl=(g*WN[WT[:,0]]).sum(1)<0
    if fl.mean()>.5: WT=WT[:,::-1]
    lid=(np.concatenate([P,N,O,K],1).astype(np.float32),T.astype(np.int32));wall=(np.concatenate([WP,WN,np.concatenate(WO),np.concatenate(WK)],1).astype(np.float32),WT.astype(np.int32));return lid,wall
for k in SHAPES: M['lid_'+k],M['wal_'+k]=block(k)
# --- the hall of mirrors. The mirror is a hole in the wall; behind it stands a flipped copy of everything
MZ=1.90;MW_,MT=1.50,4.55
def tiles(n,a,c1,c2):
    P=[];K=[];T=[]
    for i in range(-n,n):
        for j in range(n):   # stops at the mirror: the room behind it is the flipped copy
            y=j*a-MZ;b=len(P);P+=[[i*a,0,y],[(i+1)*a,0,y],[(i+1)*a,0,y+a],[i*a,0,y+a]];K+=[c1 if (i+j)%2 else c2]*4;T+=[[b,b+2,b+1],[b,b+3,b+2]]
    P=np.array(P,float);N=np.tile([0,1.,0],(len(P),1));return np.concatenate([P,N,N,np.array(K,float)],1).astype(np.float32),np.array(T,np.int32)
M['floor']=tiles(26,.80,(74,58,150),(92,72,176))
def wall():
    o=[];w=.42;i=0;x=-14.
    while x<14:
        c=(255,226,178) if i%2 else (236,84,86);x1=x+w;i+=1
        for a,b in ((x,min(x1,-MW_)),(max(x,MW_),x1)):
            if b-a>1e-6: o.append(box(((a+b)/2,5,-MZ-.1),(b-a,10,.2),c))
        a,b=max(x,-MW_),min(x1,MW_)
        if b-a>1e-6: o.append(box(((a+b)/2,(MT+10)/2,-MZ-.1),(b-a,10-MT,.2),c))
        x=x1
    return join(*o)
M['wall']=wall()
g=.11;GO=(255,190,60)
M['frame']=join(box((-MW_-g/2,MT/2,-MZ+.06),(g*1.6,MT+2*g,.16),GO),box((MW_+g/2,MT/2,-MZ+.06),(g*1.6,MT+2*g,.16),GO),box((0,MT+g/2,-MZ+.06),(2*MW_+4*g,g*1.6,.16),GO),box((0,.04,-MZ+.04),(2*MW_+4*g,.08,.12),GO))
M['table']=lathe([(.001,.0),(1.44,.0),(1.44,.10),(1.38,.14),(.001,.14)],72,lambda p:(250,246,236) if p[0]<1.41 else (255,176,48))
M['bulb']=sphere((0,0,0),1,W_,16,12)
M['curt']=join(*[box((-MW_+(i+.5)*MW_/6,-.5,.02*(i%2)),(MW_/6,1,.05),(214,46,84) if i%2 else (240,74,104)) for i in range(12)]);M['hem']=box((0,0,0),(2*MW_+.02,.13,.12),GO)
# --- the mouse: feet at 0, about 1 high, looks along +z
FU=np.array([172,180,216.]);BE=np.array([240,240,250.]);PK=np.array([255,158,172.])
def mb(p):
    d=ell(p,(0,.27,0),(.215,.255,.20))
    for s in(-1,1): d=smin(d,ell(p,(s*.10,.045,.07),(.075,.05,.115)),.03)
    return np.maximum(d,-p[:,1])
def mbc(V,N): r=np.sqrt((V[:,0]/.14)**2+((V[:,1]-.25)/.18)**2);t=np.where(V[:,2]>.02,np.clip((1-r)/.07,0,1),0)[:,None];K=FU*(1-t)+BE*t;return np.where((V[:,1:2]<.085)&(V[:,2:3]>.03),PK,K)
M['mbody']=mc(mb,(-.3,-.03,-.28),(.3,.60,.28),.0095,mbc)
def mh(p): return smin(ell(p,(0,.16,0),(.235,.205,.21)),ell(p,(0,.105,.17),(.115,.085,.12)),.07)
M['mhead']=mc(mh,(-.3,-.1,-.3),(.3,.42,.36),.0095,lambda V,N:np.where((V[:,2:3]>.16)&(V[:,1:2]<.125),BE,FU))
def me(p): d=ell(p,(0,.12,0),(.155,.165,.045));return smin(np.maximum(d,-(np.hypot(p[:,0]/.12,(p[:,1]-.125)/.128)-1)*.12*0+d),d,.001)
M['mear']=mc(lambda p:np.maximum(ell(p,(0,.12,0),(.155,.165,.05)),-ell(p,(0,.125,.055),(.115,.125,.035))),(-.2,-.08,-.08),(.2,.32,.08),.0075,lambda V,N:np.where((V[:,2:3]>.002)&(np.hypot(V[:,0:1]/.118,(V[:,1:2]-.125)/.128)<1),PK,FU))
M['mnose']=sphere((0,.125,.292),(.040,.034,.030),(255,92,122),16,12);M['mtooth']=box((0,.018,.245),(.055,.065,.022),(255,255,255));M['mmouth']=sphere((0,0,0),1,MOUTH,22,16)
M['brow']=sphere((0,0,0),1,(92,96,140),16,10);M['puff']=sphere((0,0,0),1,W_,16,12)
ID.clear();ID.update({k:i for i,k in enumerate(M)})
