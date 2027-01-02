"""Models for this film: a world built of playing cards, an elephant who has to sneeze, a king and a queen who are cards themselves.
Everybody stands on y=0 and faces +z. CARD holds the template every card of the world is copied from (see deck() in anim.py)."""
import os,sys,glob,math,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
from meshes import M,ID,ell,cap,smin,mc,join,move,box,lathe,sphere,norm,rotx,roty,rotz,fix,flat
FONT=(glob.glob('/usr/share/fonts/**/ArchivoBlack-Regular.ttf',recursive=True)+['/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'])[0]
x2=lambda a,b:a[:,0]*b[:,1]-a[:,1]*b[:,0]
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
for k in list(M):
    if k not in('ball','puff'): del M[k]
M['blob']=sphere((0,0,0),1,W_,40,26)
M['lid']=mc(lambda p:np.maximum(np.linalg.norm(p,axis=1)-1.06,-p[:,1]),(-1.2,-.1,-1.2),(1.2,1.2,1.2),.07,W_)
# ---------------- one card: 1 wide, 1.45 high, centre at the origin, face towards +z, back towards -z ----------------
CW,CHH,TH=1.,1.45,.014
def rr(w,h,r,n=4): return np.array([(sx*(w/2-r)+r*math.cos(a),sy*(h/2-r)+r*math.sin(a)) for sx,sy,a0 in((1,1,0),(-1,1,pi/2),(-1,-1,pi),(1,-1,1.5*pi)) for a in np.linspace(a0,a0+pi/2,n)])
def heart(n=26):
    a=np.linspace(0,2*pi,n,endpoint=False);return np.c_[.50*np.sin(a)**3,(.40625*np.cos(a)-.15625*np.cos(2*a)-.0625*np.cos(3*a)-.03125*np.cos(4*a))+.03]
def suit(k):
    """polygons (each a fan round its own centre) of one pip, about 1 high"""
    if k==0: return [heart()]
    if k==1: return [np.array([(0,.55),(-.40,0),(0,-.55),(.40,0)])*1.]
    st_=np.array([(.05,-.1),(-.05,-.1),(-.20,-.55),(.20,-.55)]);c=lambda x,y,r:np.array([(x+r*math.cos(a),y+r*math.sin(a)) for a in np.linspace(0,2*pi,14,endpoint=False)])
    if k==2: return [heart()*A(1,-1)+A(0,.06),st_]
    return [c(0,.26,.235),c(-.25,-.08,.235),c(.25,-.08,.235),c(0,.02,.15),st_]
def card(k):
    """vertices, normals, outline directions, colour class (0 paper, 1 back, 2 back light, 3 pip) and triangles"""
    P=[];N=[];O=[];K=[];T=[]
    def fan(poly,z,s,c,ol=None):
        b=len(P);m=poly.mean(0);P.append((m[0],m[1],z));N.append((0,0,s));O.append((0,0,s));K.append(c)
        for x,y in poly: P.append((x,y,z));N.append((0,0,s));O.append((0,0,s) if ol is None else tuple(norm(A(x/abs(x+1e-9)*1.,y/abs(y+1e-9)*1.,s*.7))));K.append(c)
        n=len(poly);a=poly-m;ccw=x2(a,np.roll(a,-1,0)).sum()>0
        for i in range(n): t=[b,b+1+i,b+1+(i+1)%n];T.append(t if ccw==(s>0) else t[::-1])
    e=.008;fan(rr(CW,CHH,.11),TH,1,0,1);fan(rr(CW,CHH,.11),-TH,-1,0,1);fan(rr(CW-.17,CHH-.17,.06),-TH-e,-1,1)
    for x in(-.2,.2):
        for y in(-.42,-.14,.14,.42): fan(np.array([(x,y+.13),(x-.18,y),(x,y-.13),(x+.18,y)]),-TH-2*e,-1,2)
    for cx,cy,s in((0,0,.56),(-.34,.53,.19),(.34,-.53,-.19)):
        for p in suit(k): fan(p*s+A(cx,cy),TH+e,1,3)
    return np.array(P,float),np.array(N,float),np.array(O,float),np.array(K),np.array(T,np.int32)
CARD=[card(k) for k in range(4)]
# ---------------- the elephant: body on the ground, head round its own centre ----------------
EL=A(190,176,232);ED=A(150,132,204);EB=A(222,212,248);PK=A(255,150,178)
def ebody(p):
    d=smin(ell(p,(0,.92,0),(.80,.78,.70)),ell(p,(0,1.42,.02),(.52,.42,.46)),.18);return d
M['ebody']=mc(ebody,(-.95,.05,-.85),(.95,1.95,.85),.028,lambda V,N:mixc(np.tile(EL,(len(V),1)),EB,st(.56,.50,np.hypot(V[:,0]/1.05,(V[:,1]-.84)/1.02))*(V[:,2]>0)))
def ehead(p):
    d=smin(ell(p,(0,.06,0),(.80,.72,.68)),ell(p,(0,-.40,.16),(.60,.36,.52)),.18)
    for s in(-1,1): d=smin(d,ell(p,(s*.44,-.34,.30),(.30,.25,.30)),.10)
    for a,b in(((0,.72,0),(.16,1.06,-.06)),((-.05,.72,.02),(-.10,1.10,.02)),((.05,.72,-.05),(.02,1.02,-.16))): d=smin(d,cap(p,a,b,.055,.018),.04)
    return d
def eheadc(V,N):
    C=np.tile(EL,(len(V),1));C=mixc(C,ED,st(.76,.84,V[:,1]))
    for s in(-1,1): C=mixc(C,PK,.75*st(.19,.13,np.hypot(V[:,0]-s*.56,(V[:,1]+.30)*1.25))*(V[:,2]>.1))
    return C
M['ehead']=mc(ehead,(-.95,-.95,-.85),(.95,1.25,.95),.0255,eheadc)
def eear(p):   # hinge at the origin, grows towards +x
    q=p.copy();q[:,2]=q[:,2]-.16*np.sin(np.clip(q[:,0],0,1.2)*2.2);d=smin(ell(q,(.50,.10,0),(.58,.62,.10)),ell(q,(.42,-.34,0),(.38,.42,.09)),.14);return smin(d,ell(q,(.42,-.05,.13),(.36,.44,.06))*-1,-.03) if 0 else d
M['ear']=mc(eear,(-.2,-.95,-.25),(1.25,.9,.45),.026,lambda V,N:mixc(np.tile(EL,(len(V),1)),PK,st(-.11,-.14,np.minimum((np.hypot((V[:,0]-.50)/.58,(V[:,1]-.10)/.62)-1)*.55,(np.hypot((V[:,0]-.42)/.38,(V[:,1]+.34)/.42)-1)*.38))*(N[:,2]>.1)))
M['efoot']=join(mc(lambda p:np.maximum(ell(p,(0,.12,.06),(.27,.22,.32)),-p[:,1]),(-.35,-.05,-.35),(.35,.4,.45),.026,EL*.96),*[sphere((x,.07,.06+.30*math.sqrt(1-(x/.30)**2)),(.062,.055,.035),(255,250,240),14,10) for x in(-.14,0,.14)])
M['ehand']=sphere((0,0,0),(.175,.17,.175),EL*.97,24,16)
def smile(w,h): return (lambda a:(w*math.cos(a),(h*math.sin(a) if math.sin(a)<0 else h*.12*math.sin(a))+h*.35*math.cos(a)**2)),(lambda x,y:(255,110,130) if y<-h*.45 else (110,18,44))
def oval(w,h): return (lambda a:(w*math.cos(a),h*math.sin(a))),(lambda x,y:(255,96,120) if y<-h*.35 else (96,12,40))
def wob(w,h): return (lambda a:(w*np.sign(math.cos(a))*abs(math.cos(a))**.6,h*np.sign(math.sin(a))*abs(math.sin(a))**.7+.03*math.sin(math.cos(a)*9))),(lambda x,y:(70,24,52) if abs(((x/w*4+.5)%1)-.5)<.07 else (255,252,240))
for k,c,e in(('e_joy',smile(.30,.26),.88),('e_gasp',oval(.13,.14),.80),('e_scr',oval(.24,.23),.88),('e_wob',wob(.27,.10),.80)): M[k]=decal(ehead,-.47,*c,1.6,.012,edge=e,nr=40,na=260)
M['e_sm']=mline(ehead,-.46,.24,lambda u:-.05+.10*u*u,.024,1.6)
# ---------------- the king and the queen: cards with a face. Body centre at the origin ----------------
KW,KH,KT=1.08,1.50,.075
flatp=lambda p:p[:,2]-KT
def kbody(p): return np.maximum(np.hypot(*(np.maximum(np.abs(p[:,:2])-(A(KW,KH)/2-.16),0)).T)+np.minimum(np.max(np.abs(p[:,:2])-(A(KW,KH)/2-.16),1),0)-.16,np.abs(p[:,2])-KT+.0)
def backc(c,l): 
    def f(V,N):
        q=np.maximum(np.abs(V[:,0])-KW/2,np.abs(V[:,1])-KH/2);C=np.tile(A(255,253,246),(len(V),1));b=V[:,2]<-.05;C=mixc(C,A(*c),b*st(-.085,-.10,q));g=(np.abs((V[:,0]*3.2+V[:,1]*2.3+50.5)%1-.5)<.16)|(np.abs((V[:,0]*3.2-V[:,1]*2.3+50.5)%1-.5)<.16);return mixc(C,A(*l),b*st(-.12,-.13,q)*g)
    return f
M['king']=mc(kbody,(-.62,-.85,-.14),(.62,.85,.14),.018,backc((232,44,70),(255,150,160)));M['queen']=mc(kbody,(-.62,-.85,-.14),(.62,.85,.14),.018,backc((120,70,220),(190,160,255)))
def plate(polys,z,c):
    V=[];T=[]
    for p in polys:
        b=len(V);m=p.mean(0);V.append((m[0],m[1],z));V+=[(x,y,z) for x,y in p];n=len(p);a=p-m;cc=x2(a,np.roll(a,-1,0)).sum()>0
        for i in range(n): t=[b,b+1+i,b+1+(i+1)%n];T.append(t if cc else t[::-1])
    V=np.array(V,float);N=np.tile(A(0,0,1),(len(V),1));return np.concatenate([V,N,N,np.tile(A(*c),(len(V),1))],1).astype(np.float32),np.array(T,np.int32)
def bar(a,b,w): a,b=A(*a),A(*b);n=A(-(b-a)[1],(b-a)[0])/np.linalg.norm(b-a)*w/2;return np.array([a+n,a-n,b-n,b+n])
def pips(letter,k,c):
    o=[]
    for s in(1,-1):
        o+=[(q*s+A(-.37,.56)*s) for q in letter]+[(p*.17*s+A(-.37,.30)*s) for p in suit(k)]
    return plate(o,KT+.010,c)
M['kpip']=pips([bar((-.06,-.10),(-.06,.10),.045),bar((-.05,0),(.07,.10),.045),bar((-.05,0),(.07,-.10),.045)],0,(232,36,64))
M['qpip']=pips([np.array([(.09*math.cos(a),.10*math.sin(a)) for a in np.linspace(0,2*pi,20,endpoint=False)]),bar((.01,-.03),(.10,-.12),.045)],2,(60,40,90))
for k,c,e in(('k_scr',oval(.19,.20),.86),('k_gasp',oval(.10,.11),.78),('k_wob',wob(.22,.085),.78),('k_joy',smile(.22,.22),.86)): M[k]=decal(flatp,-.40,*c,1.,.016,edge=e,nr=30,na=180)
M['k_line']=mline(flatp,-.38,.13,lambda u:-.02*u*u,.020,1.)
M['must']=mc(lambda p:smin(cap(p,(.04,.02,0),(.22,-.02,0),.085,.065),smin(cap(p,(-.04,.02,0),(-.22,-.02,0),.085,.065),smin(cap(p,(.22,-.02,0),(.36,.09,0),.06,.02),cap(p,(-.22,-.02,0),(-.36,.09,0),.06,.02),.03),.03),.03),(-.45,-.15,-.12),(.45,.2,.12),.014,(112,62,44))
def crown(c,g):
    n=70;V=[];K=[];N=[];T=[]
    for s in(1,-1):
        b=len(V)
        for i in range(n+1):
            a=i*2*pi/n;tp=.20+.20*abs(((a/(2*pi)*5)%1)*2-1)
            for v in np.linspace(0,1,8): r=(.36+.05*v)-(0 if s>0 else .035);V.append((r*math.cos(a),v*tp,r*.62*math.sin(a)));N.append((s*math.cos(a),0,s*math.sin(a)*1.3));K.append(c if v>.3 or s<0 else A(*c)*.86)
        for i in range(n):
            for j in range(7): q=b+i*8+j;t=[[q,q+1,q+9],[q,q+9,q+8]];T+=t if s>0 else [x[::-1] for x in t]
    V=np.array(V,float);N=norm(np.array(N,float));m=np.concatenate([V,N,N,np.array(K,float)],1).astype(np.float32),np.array(T,np.int32)
    return join(m,*[sphere((.42*math.cos(a),.42,.26*math.sin(a)),.052,g,14,10) for a in np.arange(5)*2*pi/5],*[sphere((.37*math.cos(a),.09,.235*math.sin(a)),.045,(90,200,250),12,8) for a in np.arange(5)*2*pi/5+pi/5])
M['crown']=crown((255,202,48),(240,50,80));M['tiara']=crown((230,236,250),(190,90,240))
M['glove']=sphere((0,0,0),(.125,.12,.125),(255,255,255),20,14);M['boot']=mc(lambda p:np.maximum(smin(ell(p,(0,.08,.07),(.14,.13,.22)),cap(p,(0,.1,0),(0,.24,0),.09,.09),.05),-p[:,1]),(-.25,-.05,-.25),(.25,.4,.4),.022,(70,44,96))
M['hair']=mc(lambda p:np.minimum(np.minimum(np.linalg.norm(p-A(0,.30,-.02),axis=1)-.30,np.linalg.norm(p-A(-.50,.02,-.02),axis=1)-.24),np.minimum(np.linalg.norm(p-A(.50,.02,-.02),axis=1)-.24,ell(p,(0,.02,-.03),(.56,.22,.18)))),(-.85,-.35,-.4),(.85,.7,.4),.03,(255,190,70))
M['mask']=mc(lambda p:np.maximum(ell(p,(0,0,KT),(.43,.50,.05)),-(p[:,2]-KT+.01)),(-.5,-.6,.05),(.5,.6,.16),.016,lambda V,N:mixc(np.tile(A(120,220,150),(len(V),1)),A(255,253,246),st(.155,.145,np.hypot(V[:,0]*.8,V[:,1]+.27))))
M['cuc']=join(lathe([(.001,-.02),(.15,-.02),(.16,0),(.15,.02),(.001,.02)],30,lambda p:(70,170,80) if p[0]>.145 else (206,244,176)),*[sphere((.08*math.cos(a),.02,.08*math.sin(a)),(.018,.006,.03),(150,210,120),8,6) for a in np.arange(6)*pi/3])
# ---------------- the feather: the quill at the origin, grows towards +y ----------------
def feather():
    V=[];K=[];T=[];n=46;m=9
    for i in range(n):
        u=i/(n-1);w=.20*math.sin(pi*min(1,(u*.98+.02))**.75)**.8*(1. if abs(u-.55)>.03 and abs(u-.33)>.02 else .62);bx=.16*u*u
        for j in range(m): x=(j/(m-1)*2-1);V.append((bx+x*w,.14+u*1.05-abs(x)*.10,.05*math.sin(u*3)-.05*abs(x)));c=A(255,92,170) if (i//5)%2 else A(255,130,196);c=c if u<.74 else A(255,232,90);K.append(c)
    for i in range(n-1):
        for j in range(m-1): a=i*m+j;T+=[[a,a+1,a+m+1],[a,a+m+1,a+m]]
    V=np.array(V,float);T=np.array(T,np.int32);N=np.tile(A(0,0,1),(len(V),1));K=np.array(K,float);O=norm(np.c_[np.sign(V[:,0]-.16*((V[:,1]-.14)/1.05)**2)*1.,(V[:,1]-.6)*1.4,0*V[:,0]+.2])
    f=np.concatenate([V+N*.006,N,O,K],1).astype(np.float32),T;b=np.concatenate([V-N*.006,-N,O*A(1,1,-1),K],1).astype(np.float32),T[:,::-1]
    return join(f,b,tubemesh([(.16*u*u,.14*0+u*1.1,.05*math.sin(u*3)+.012) for u in np.linspace(0,1,20)],np.linspace(.022,.010,20),(255,250,240),8))
M['feather']=feather()
NT=44
for i in range(NT): M['tube%d'%i]=tubemesh([[0,0,0],[0,.5,0],[0,1,0]],1,W_)
for k in('dA','dB','dC','trunk'): M[k]=tubemesh([[0,0,0],[0,.5,0],[0,1,0]],1,W_)
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<250
if __name__=='__main__':
    for k,(v,t) in M.items():
        if k[:4]!='tube': print(k,len(v),len(t),end=' | ')
