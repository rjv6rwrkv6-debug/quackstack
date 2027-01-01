"""Models for this film: a big furry father, his baby in a cradle, the house round them (walls that can fall), the moon and the piece that breaks off.
Everybody stands on y=0 and faces +z."""
import os,sys,glob,math,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
from meshes import M,ID,ell,cap,smin,mc,join,move,box,lathe,sphere,norm,rotx,roty,rotz,fix,flat,gable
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
    if k not in('ball','puff'): del M[k]
M['blob']=sphere((0,0,0),1,W_,40,26)
M['lid']=mc(lambda p:np.maximum(np.linalg.norm(p,axis=1)-1.06,-p[:,1]),(-1.2,-.1,-1.2),(1.2,1.2,1.2),.07,W_)
M['crumb']=flat([[-1,-.8,-.9],[1,-.9,-.7],[.8,-.7,1],[-.9,-.9,.8],[-.7,.9,-.8],[.9,.8,-.9],[.7,1,.8],[-.8,.8,.9]],[[0,1,2,3],[4,7,6,5],[0,4,5,1],[1,5,6,2],[2,6,7,3],[3,7,4,0]],(255,255,255))
# ---------------- the father. Mint; red() recolours him up to a height ----------------
MG=A(64,222,190);MD=A(30,170,168);ML=A(226,255,226);RG=A(255,58,52);RD=A(206,20,46);RL=A(255,176,130)
def mon(p):
    d=smin(ell(p,(0,1.72,0),(1.20,1.25,.98)),ell(p,(0,2.92,.05),(1.06,.92,.88)),.34)
    for s in(-1,1):
        for i,(x,y,X,Y,r) in enumerate(((.92,2.62,1.30,2.40,.20),(.98,2.90,1.38,2.78,.19),(.95,1.0,1.28,.74,.22),(1.05,1.36,1.38,1.18,.20))): d=smin(d,cap(p,(s*x,y,0),(s*X,Y,.02),r,.015),.06)
        d=smin(d,np.maximum(cap(p,(s*.78,3.42,-.05),(s*1.32,3.86,-.02),.25,.10),np.abs(p[:,2]+.05)-.15),.07)
    for x,X,Y in((-.16,-.34,4.16),(0,.02,4.34),(.16,.36,4.12)): d=smin(d,cap(p,(x,3.66,.05),(X,Y,.10),.15,.012),.05)
    for i in range(5): x=(i-2)*.36;d=smin(d,cap(p,(x,.85,.42),(x*1.08,.42-.05*(i%2),.50),.19,.015),.05)
    return d
def monpal(V,G,D,L):
    x,y,z=V.T;C=np.tile(G,(len(V),1));C=mixc(C,L,st(.66,.58,np.hypot(x/1.22,(y-1.50)/1.30)+.03*np.sin(np.arctan2(y-1.5,x)*14))*(z>0))
    for a,b,r in((-.98,2.0,.17),(-1.12,1.62,.11),(.98,2.05,.18),(1.10,1.66,.12),(-.62,3.52,.13),(.66,3.50,.15),(.32,3.62,.09)): C=mixc(C,D,st(r,r-.03,np.hypot(x-a,y-b)))
    for s in(-1,1): C=mixc(C,A(255,140,170) if G is MG else A(255,120,120),(z>.02)*st(.11,.08,np.abs((y-3.42)*.78-(s*x-.78)*.63))*(s*x>.94)*(s*x<1.24)*(y>3.5))
    return C
MO=((0,2.20,.86),(.70,.66,.62))
M['mon']=mc(mon,(-1.55,.30,-1.15),(1.55,4.45,1.15),.036,lambda V,N:monpal(V,MG,MD,ML))
MONR=monpal(M['mon'][0][:,:3].astype(float),RG,RD,RL)
def mono(p): return -smin(-mon(p),ell(p,*MO),.05)
def inner(V): return mixc(np.tile(A(240,50,96),(len(V),1)),A(74,6,40),st(.80,.42,V[:,2]))
M['mon_o']=mc(mono,(-1.55,.30,-1.15),(1.55,4.45,1.15),.034,lambda V,N:mixc(monpal(V,RG,RD,RL),inner(V),st(.040,.012,ell(V,*MO))))
def teeth():
    o=[];c,r=MO
    for x,l,w,s in((-.42,.24,.10,1),(.42,.24,.10,1),(-.16,.13,.10,1),(.13,.14,.10,1),(-.30,.17,.09,-1),(.30,.17,.09,-1)):
        y=c[1]+s*r[1]*math.sqrt(1-(x/r[0])**2)*.97;z=float(surf(mon,[(x,y+s*.03)],2.)[0])-.07;o.append(move(mc(lambda p:cap(p,(0,s*.1,0),(0,-s*l,0),w,.025),(-.15,-.4,-.15),(.15,.4,.15),.022,(255,252,236)),(x,y,z)))
    return join(*o)
M['mteeth']=teeth();M['mtong']=sphere((0,1.74,.66),(.40,.15,.36),(255,112,140),24,14)
M['horns']=join(*[tubemesh([(s*.44,3.55,.0),(s*.56,3.88,.0),(s*.52,4.20,.04),(s*.38,4.42,.08)],(.17,.14,.09,.02),[(255,214,90),(255,226,120),(255,240,170),(255,250,220)],14) for s in(-1,1)])
MY=2.28
for k,c,e in(('m_smile',smile(.40,.30),.90),('m_gasp',oval(.22,.27),.84),('m_tight',wob(.52,.17),.86),('m_o',oval(.10,.11),.74)): M[k]=decal(mon,MY,*c,1.5,.012,edge=e,nr=40,na=260)
M['m_line']=mline(mon,MY+.02,.30,lambda u:.05*math.sin(u*9),.030,1.5)
M['mnose']=sphere((0,2.70,.94),(.15,.11,.10),(44,40,84),20,14)
def mfoot(p):
    d=ell(p,(0,.20,.10),(.38,.27,.46))
    for x in(-.24,0,.24): d=smin(d,ell(p,(x,.15,.48-abs(x)*.25),(.155,.16,.20)),.05)
    return np.maximum(d,-p[:,1])
M['mfoot']=mc(mfoot,(-.5,-.03,-.45),(.5,.55,.8),.022,W_)
M['claws']=join(*[move(sphere((0,0,0),(.055,.06,.09),(255,246,214),12,8),(x,.15,.66-abs(x)*.25)) for x in(-.24,0,.24)])
def mhand(p):   # along +y
    d=ell(p,(0,.10,0),(.25,.25,.18))
    for a in(-.55,-.05,.45): d=smin(d,cap(p,(.16*math.sin(a),.16,0),(.42*math.sin(a),.14+.34*math.cos(a),.02),.10,.085),.04)
    return smin(d,cap(p,(.12,.05,.05),(.32,.12,.12),.09,.08),.04)
M['mhand']=mc(mhand,(-.45,-.2,-.3),(.5,.65,.3),.024,W_)
# ---------------- the brick: four studs, sharp corners ----------------
M['brick']=join(box((0,.15,0),(.62,.30,.42),(255,44,54)),*[lathe([(.001,.30),(.088,.30),(.088,.385),(.078,.395),(.001,.395)],22,(255,70,76)) if 0 else move(lathe([(.088,.30),(.088,.385),(.078,.395),(.001,.395)],22,(255,84,88)),(x,0,z)) for x in(-.20,0.,.20) for z in(-.105,.105)])
# ---------------- the baby. The head stands on y=0, radius about .6 ----------------
BG=A(255,138,178);BL=A(255,196,214)
def baby(p):
    d=smin(ell(p,(0,.55,0),(.66,.55,.54)),ell(p,(0,.36,.08),(.62,.36,.48)),.10)
    for s in(-1,1): d=smin(d,np.maximum(cap(p,(s*.58,.66,-.04),(s*.88,.84,-.02),.15,.07),np.abs(p[:,2]+.04)-.10),.05)
    return d
def babyc(V,N):
    x,y,z=V.T;C=np.tile(BG,(len(V),1))
    for s in(-1,1): C=mixc(C,A(255,84,130),(z>.2)*st(.13,.09,np.hypot(x-s*.43,(y-.36)*1.3)));C=mixc(C,BL,(z>-.03)*(s*x>.66)*st(.06,.03,np.abs((y-.66)-(s*x-.58)*.6)))
    return C
M['baby']=mc(baby,(-1.,-.1,-.6),(1.,1.2,.65),.0165,babyc)
BY=.325;NY_=10
for i in range(NY_): u=(i+1)/NY_;M['y%d'%i]=decal(baby,BY-.045*u+.03,*oval(.07+.30*u,.06+.27*u),1.,.008,edge=.80+.12*u,nr=40,na=220)
M['b_z']=mline(baby,BY,.10,lambda u:-.03+.05*u*u,.015,1.);M['b_sad']=mline(baby,BY-.01,.17,lambda u:.03-.07*u*u+.016*math.sin(u*11),.018,1.)
M['btooth']=move(mc(lambda p:rbox(p,(0,0,0),(.045,.06,.03),.02),(-.08,-.1,-.06),(.08,.1,.06),.010,(255,252,240)),(0,0,0))
def capm():
    n=44;P=bzz((0,.78,-.06),(-.02,1.50,-.10),(.62,1.52,-.02),(.80,1.02,.12),n);u=np.linspace(0,1,n);r=.56*(1-u)**.72+.035;K=np.array([(255,214,56) if int(q*6.0)%2==0 else (255,250,236) for q in u],float);return join(tubemesh(P,r,K,30),move(tubemesh([(.56*math.cos(a),.82,.52*math.sin(a)-.05) for a in np.linspace(0,2*pi,50)],.085,(255,250,236),12)),sphere((.82,.93,.14),.14,(255,250,236),20,14))
def bzz(a,b,c,d,n): u=np.linspace(0,1,n)[:,None];a,b,c,d=(np.array(q,float) for q in(a,b,c,d));return a*(1-u)**3+3*b*u*(1-u)**2+3*c*u*u*(1-u)+d*u**3
M['cap']=capm()
# ---------------- the cradle, 2 wide. Pillow, blanket ----------------
WD=A(255,250,242);WO=A(250,170,90)
def cradle(p):
    o=rbox(p,(0,.62,0),(1.06,.46,.72),.20);i=rbox(p,(0,.90,0),(.94,.52,.60),.14);d=np.maximum(o,-i);h=np.maximum(ell(p,(0,1.10,-.66),(1.0,1.02,.12)),-(p[:,1]-.5));return np.minimum(d,h)
def cradlec(V,N):
    x,y,z=V.T;C=np.tile(WD,(len(V),1));C=mixc(C,WO,st(.90,.96,y)*(z>-.5));f=(z>.5)
    for cx,k in((-.62,.75),(0,1.),(.62,.75)):
        q=np.c_[(x-cx)/k,(y-.58)/k,0*x];h=np.minimum(cap(q,(-.10,.08,0),(0,-.15,0),.12,.02),cap(q,(.10,.08,0),(0,-.15,0),.12,.02));C=mixc(C,A(255,96,130),f*st(.008,-.008,h))
    return mixc(C,A(120,110,230),(z<-.5)*(N[:,2]>.5)*st(.80,.77,np.hypot(x/1.0,(y-1.10)/1.02)))
M['cradle']=mc(cradle,(-1.15,.1,-.85),(1.15,2.2,.8),.0155,cradlec)
M['rock']=join(*[tubemesh([(1.25*math.sin(a),1.62-1.55*math.cos(a),z) for a in np.linspace(-.72,.72,26)],.085,WO,12) for z in(-.45,.5)],*[tubemesh([(x,.30,z),(x*1.05,.08,z)],.08,WO,10) for x in(-.55,.55) for z in(-.45,.5)])
M['pillow']=mc(lambda p:rbox(p,(0,0,0),(.84,.52,.17),.16),(-.95,-.6,-.25),(.95,.6,.25),.035,(255,255,255))
def blanket(p): return np.maximum(ell(p,(0,.86,.10),(.93,.40,.56)),-(p[:,1]-.75))
M['quilt']=mc(blanket,(-1.,.7,-.55),(1.,1.35,.75),.022,lambda V,N:mixc(mixc(np.tile(A(110,120,250),(len(V),1)),A(255,222,70),st(.085,.065,np.hypot((V[:,0]*3.2+.5*np.floor(V[:,1]*5))%1-.5,(V[:,1]*5)%1-.5)/2.6)),W_,st(1.16,1.18,V[:,1])))
# ---------------- the house: x -2.7..2.7, z -3..2.6, 6.4 high. Every wall lies in its own frame, hinge at the origin, inside facing +z ----------------
from PIL import Image,ImageDraw
HX,HZ0,HZ1,HH=2.9,-3.,3.5,7.5;OUT=A(232,120,96)
WIN=(-2.05,-.45,3.25,4.95)
def paper(w,h,win=None,deco=0):
    k=64;S=2;im=Image.new('RGB',(int(w*k*S),int(h*k*S)),(92,82,206));d=ImageDraw.Draw(im);X=lambda x:(x+w/2)*k*S;Y=lambda y:(h-y)*k*S
    n=int(round(w/.58));sw=w/n
    for i in range(0,n,2): d.rectangle((X(-w/2+i*sw),0,X(-w/2+(i+1)*sw),im.size[1]),fill=(106,96,222))
    def star(x,y,r,c): d.polygon([(X(x+(r if i%2==0 else r*.45)*math.sin(i*pi/5)),Y(y+(r if i%2==0 else r*.45)*math.cos(i*pi/5))) for i in range(10)],fill=c)
    for i in range(n):
        for j in range(9): star(-w/2+(i+.5)*sw,1.35+j*.72+.36*(i%2),.085,(255,222,110) if (i+j)%3 else (255,160,200))
    d.rectangle((0,Y(.95),im.size[0],Y(0)),fill=(246,240,255));d.rectangle((0,Y(1.03),im.size[0],Y(.93)),fill=(255,206,92));d.rectangle((0,Y(.20),im.size[0],Y(0)),fill=(214,204,244))
    for i in range(n+1): d.rectangle((X(-w/2+i*sw)-3*S,Y(.84),X(-w/2+i*sw)+3*S,Y(.28)),fill=(222,212,246))
    if win: a,b,c,e=win;d.rectangle((X(a-.16),Y(e+.16),X(b+.16),Y(c-.16)),fill=(255,250,240))
    if deco:
        for x,y,a,b,c in((1.75,4.3,.52,.66,(255,140,120)),(-.9,4.0,.6,.5,(120,214,190)))[:1 if deco==1 else 2]: d.rectangle((X(x-a-.1),Y(y+b+.1),X(x+a+.1),Y(y-b-.1)),fill=(255,206,92));d.rectangle((X(x-a),Y(y+b),X(x+a),Y(y-b)),fill=c);d.ellipse((X(x-.28),Y(y+.20),X(x+.28),Y(y-.36)),fill=(64,222,190));d.ellipse((X(x-.14),Y(y+.06),X(x-.02),Y(y-.08)),fill=(30,20,60));d.ellipse((X(x+.02),Y(y+.06),X(x+.14),Y(y-.08)),fill=(30,20,60))
    return np.asarray(im.resize((im.size[0]//S,im.size[1]//S),Image.LANCZOS)).astype(float),k
def wall(w,h,win=None,deco=0,step=.030):
    P,k=paper(w,h,win,deco);nx=int(w/step);ny=int(h/step);v,t=grid(nx,ny,lambda u,q:np.stack([(u-.5)*w,q*h,0*u+.095],1),lambda u,q:np.tile(A(0,0,1),(len(u),1)),lambda u,q,p:P[np.clip(((1-q)*h*k).astype(int),0,P.shape[0]-1),np.clip((u*w*k).astype(int),0,P.shape[1]-1)])
    if win:
        a,b,c,e=win;q=v[t][:,:,:2].mean(1);t=t[~((q[:,0]>a)&(q[:,0]<b)&(q[:,1]>c)&(q[:,1]<e))];B=[box(((a-w/2)/2,h/2,0),(a+w/2,h,.18),OUT),box(((b+w/2)/2,h/2,0),(w/2-b,h,.18),OUT),box(((a+b)/2,c/2,0),(b-a,c,.18),OUT),box(((a+b)/2,(e+h)/2,0),(b-a,h-e,.18),OUT)]
        m=[box(((a+b)/2,(c+e)/2,.04),(.09,e-c,.08),(255,250,240)),box(((a+b)/2,(c+e)/2,.04),(b-a,.09,.08),(255,250,240)),box(((a+b)/2,c-.10,.20),(b-a+.5,.12,.34),(255,250,240))]
        return [(v,t),join(*B),join(*m)]
    return [(v,t),box((0,h/2,0),(w,h,.18),OUT)]
M['wb'],M['wb_'],M['wbf']=wall(2*HX,HH,WIN,1);M['ws'],M['ws_']=wall(HZ1-HZ0,HH,None,2,.04)
def boards():
    k=64;w,h=2*HX,HZ1-HZ0;im=Image.new('RGB',(int(w*k*2),int(h*k*2)),(240,158,96));d=ImageDraw.Draw(im);g=np.random.default_rng(3);n=9
    for i in range(n):
        q=g.integers(-10,10);d.rectangle((0,i*h/n*k*2,w*k*2,(i+1)*h/n*k*2),fill=(238+q,156+q,94+q));d.rectangle((0,(i+1)*h/n*k*2-7,w*k*2,(i+1)*h/n*k*2),fill=(196,112,72))
        for x in g.uniform(0,w,2): d.rectangle((x*k*2-4,i*h/n*k*2,x*k*2+3,(i+1)*h/n*k*2),fill=(196,112,72))
    d.ellipse(((.25)*k*2,(2.1)*k*2,(5.55)*k*2,(5.35)*k*2),fill=(255,250,236));d.ellipse(((.42)*k*2,(2.2)*k*2,(5.38)*k*2,(5.25)*k*2),fill=(120,214,250));d.ellipse(((.8)*k*2,(2.45)*k*2,(5.0)*k*2,(5.0)*k*2),fill=(150,228,255))
    P=np.asarray(im.resize((im.size[0]//2,im.size[1]//2),Image.LANCZOS)).astype(float);return join(grid(230,260,lambda u,q:np.stack([(u-.5)*w,0*u,HZ0+q*h],1),lambda u,q:np.tile(A(0,1,0),(len(u),1)),lambda u,q,p:P[np.clip((q*h*k).astype(int),0,P.shape[0]-1),np.clip((u*w*k).astype(int),0,P.shape[1]-1)]),box((0,-.16,(HZ0+HZ1)/2),(w+.2,.30,h+.2),(170,96,84)))
M['floor']=boards()
def roof():
    a=math.atan2(2.6,HX+.5);L=math.hypot(2.6,HX+.5);o=[]
    for s in(-1,1):
        b=box((0,0,0),(L,.22,HZ1-HZ0+.8),(236,70,84));o.append(move(b,(s*(HX+.5)/2,1.3,(HZ0+HZ1)/2),rz=-s*a))
        for i in range(5): u=(i+.5)/5;o.append(move(box((0,.15,0),(L/5*.86,.12,HZ1-HZ0+.9),(255,104,104) if i%2 else (214,48,72)),(s*(HX+.5)*(1-u),2.6*u,(HZ0+HZ1)/2),rz=-s*a))
    o+=[gable((0,.05,z),2*HX,2.2,.16,OUT) for z in(HZ0+.1,HZ1-.1)]+[box((1.7,2.2,-1.2),(.8,2.2,.8),(190,90,110)),box((1.7,3.3,-1.2),(1.,.25,1.),(246,236,250))];return join(*o)
M['roof']=roof()
M['hut']=join(box((0,3.2,0),(5.6,6.4,5.4),(255,232,214)),move(M['roof'],(0,6.3,0)),box((-1.2,3.9,2.72),(1.9,1.9,.1),(255,250,240)),box((-1.2,3.9,2.76),(1.6,1.6,.1),(255,222,90)),box((1.3,1.6,2.72),(1.6,3.2,.1),(110,90,210)))
M['shelf']=join(box((0,0,0),(1.9,.12,.55),WO),*[box((x,-.18,-.08),(.12,.28,.36),WO) for x in(-.7,.7)])
M['plate']=lathe([(.001,0),(.22,0),(.40,.085),(.415,.10),(.40,.115),(.21,.035),(.001,.035)],40,lambda p:(255,255,255) if p[0]<.28 else (255,120,150))
M['vase']=lathe([(.001,0),(.17,0),(.27,.20),(.25,.42),(.12,.60),(.13,.70),(.19,.78),(.15,.78),(.08,.66),(.001,.6)],30,lambda p:(70,170,250) if (p[1]*5)%1<.6 else (255,255,255))
# ---------------- the moon, with a piece that comes off; the ground; trees ----------------
CR=[(norm(A(*a)),r) for a,r in(((-.75,.35,.55),.20),((.2,.85,.45),.17),((.80,-.35,.5),.20),((-.3,-.86,.4),.19),((-.86,-.25,.42),.12),((.45,-.72,.5),.11))]
def moonc(V,N):
    C=np.tile(A(255,246,206),(len(V),1));n=norm(V)
    for c,r in CR: a=np.arccos(np.clip(n@c,-1,1))/r;C=mixc(C,A(236,212,160),st(1.,.9,a))
    return mixc(C,A(255,190,70),st(.965,.93,np.linalg.norm(V,axis=1)))
def jag(p): return np.linalg.norm(p-A(.86,.74,.15),axis=1)-.74+.07*np.sin(p[:,0]*13+p[:,1]*5)*np.cos(p[:,1]*12)+.05*np.sin(p[:,2]*11+p[:,0]*6)
sp=lambda p:np.linalg.norm(p,axis=1)-1
M['moon']=sphere((0,0,0),1,W_,90,60);v,t=M['moon'];v[:,9:12]=moonc(v[:,:3].astype(float),0)
M['moon_b']=mc(lambda p:np.maximum(sp(p),-jag(p)),(-1.05,)*3,(1.05,)*3,.032,moonc)
v,t=mc(lambda p:np.maximum(sp(p),jag(p)),(-.1,-.1,-.9),(1.05,1.05,1.05),.022,moonc);v[:,:3]-=A(.52,.50,.15);M['chunk']=(v,t)
def ground():
    R_=45.;v,t=sphere((0,0,0),R_,W_,300,420);k=v[:,1]>R_*.45;ix=np.cumsum(k)-1;t=t[k[t].all(1)];v=v[k];t=ix[t];x,y,z=v[:,:3].T.astype(float);q=vn(x*.35+20,z*.5+20);C=mixc(np.tile(A(62,150,128),(len(v),1)),A(84,178,140),st(.50,.55,q));C=mixc(C,A(48,128,120),st(.32,.27,q));v[:,9:12]=C;v[:,1]-=R_;return v,t.astype(np.int32)
M['earth']=ground()
def pine(p):
    r=np.hypot(p[:,0],p[:,2]);d=cap(p,(0,0,0),(0,.8,0),.24,.22)
    for y,w,h in((.55,1.10,1.25),(1.30,.88,1.15),(2.0,.64,1.1)): u=p[:,1]-y;d=np.minimum(d,np.maximum((r-w*(1-u/h))*.72,-u)-.05)
    return np.maximum(d,-p[:,1])
M['pine']=mc(pine,(-1.25,-.02,-1.25),(1.25,3.3,1.25),.06,lambda V,N:mixc(mixc(np.tile(A(40,130,130),(len(V),1)),A(90,196,170),st(.35,.1,(V[:,1]-.5)%.74)),A(150,92,86),st(.50,.46,V[:,1])))
M['star']=(lambda P:fix(np.array(P,float),np.tile(A(0,0,1),(9,1)),np.tile(A(0,0,1),(9,1)),np.tile(W_,(9,1)),np.array([[0,i+1,(i+1)%8+1] for i in range(8)])))([(0,0,0)]+[((1. if i%2==0 else .28)*math.cos(i*pi/4),(1. if i%2==0 else .28)*math.sin(i*pi/4),0) for i in range(8)])
NT=30
for i in range(NT): M['tube%d'%i]=tubemesh([[0,0,0],[0,.5,0],[0,1,0]],1,W_)
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<250
if __name__=='__main__':
    for k,(v,t) in M.items():
        if k[:4]!='tube': print(k,len(v),len(t),end=' | ')
