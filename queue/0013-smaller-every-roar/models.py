"""Models for this film: the pink monster, the school bus, the rooster (with and without feathers), the frog, the ladybird. All built from formulas, facing +z."""
import os,sys,glob,math,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
from meshes import M,ID,ell,cap,smin,mc,join,move,box,lathe,sphere,norm,flat,rotx,roty,rotz,MOUTH
FONT=(glob.glob('/usr/share/fonts/**/ArchivoBlack-Regular.ttf',recursive=True)+['/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'])[0]
for k in list(M):
    if k not in('ball','puff','crown','trunk','crumb','tuft','tuft2','daisy','house0','house1','house2','house3') and k[:3]!='bld' and k[:2]!='cl': del M[k]
W_=np.array([255,255,255.]);A=lambda *c:np.array(c,float);pi=math.pi
st=lambda a,b,x:(lambda u:u*u*(3-2*u))(np.clip((x-a)/(b-a),0,1))[:,None]
mixc=lambda a,b,t:a*(1-t)+b*t
def rb(p,c,s,r): e=np.abs(p-A(*c))-A(*s)+r;return np.linalg.norm(np.maximum(e,0),axis=1)+np.minimum(e.max(1),0)-r
M['blob']=sphere((0,0,0),1,W_,40,26)
M['seg']=mc(lambda p:cap(p,(0,0,0),(0,1,0),.16,.16),(-.2,-.2,-.2),(.2,1.2,.2),.035,W_)
M['lid']=mc(lambda p:np.maximum(np.linalg.norm(p,axis=1)-1.06,-p[:,1]),(-1.2,-.1,-1.2),(1.2,1.2,1.2),.07,W_)
M['tooth']=lathe([(.001,0),(.30,0),(.28,.25),(.20,.55),(.10,.85),(.015,1.)],14,A(255,250,232))
def torus(R,r,n): return mc(lambda p:np.sqrt((np.sqrt(p[:,0]**2+p[:,1]**2)-R)**2+p[:,2]**2)-r,(-R-r-.05,-R-r-.05,-r-.05),(R+r+.05,R+r+.05,r+.05),n,W_)
M['ring']=torus(1,.020,.014)
def shell(r,c,sg,th,step,col,mth):
    r=np.array(r,float);c=np.array(c,float);f=lambda p:np.maximum(np.maximum(ell(p,c,r),-ell(p,c,r*th)),-sg*p[:,1])
    def k(V,N): b=np.array(col(V,N),float);b[ell(V,c,r)<-(1-th)*r.min()*.55]=mth;return b
    return mc(f,c-r-.05,c+r+.05,step,k)
# --- the monster, 1.2 high with horns
PK=A(255,104,168);PD=A(226,62,140);CR=A(255,232,196);PL=A(112,52,150)
def spots(V,L,C,S):
    s=np.zeros(len(V))
    for x,y,z,r in L: s=np.maximum(s,np.clip((r-np.linalg.norm(V-A(x,y,z),axis=1))/.010+.5,0,1))
    return mixc(C,S,s[:,None])
def mbc(V,N):
    r=np.sqrt((V[:,0]/.225)**2+((V[:,1]-.36)/.27)**2);t=np.where(V[:,2]>.05,np.clip((1-r)/.06,0,1),0)[:,None];b=np.where(np.sin(V[:,1:2]*44+.4)>.86,CR*A(.96,.86,.86),CR);C=np.tile(PK,(len(V),1));C=spots(V,((.30,.50,-.12,.07),(-.30,.50,-.12,.07),(.33,.30,-.10,.05),(-.33,.30,-.10,.05),(.18,.52,-.24,.07),(-.15,.36,-.29,.08)),C,PD);C=C*(1-t)+b*t;return mixc(C,A(140,22,58),st(.575,.590,V[:,1]))
def mb(p):
    d=smin(ell(p,(0,.36,0),(.345,.33,.295)),ell(p,(0,.47,-.01),(.255,.17,.235)),.12);return smin(d,cap(p,(0,.18,-.24),(0,.12,-.50),.13,.045),.08)
M['mb']=mc(mb,(-.42,.0,-.62),(.42,.9,.38),.0115,mbc)
HC=(0,0,.32)
def mhc(V,N): return spots(V,((.25,.24,.10,.075),(-.25,.24,.10,.075),(.13,.32,.14,.05),(-.12,.33,.20,.045),(.0,.32,.02,.07),(.36,.12,.18,.05),(-.36,.12,.18,.05)),np.tile(PK,(len(V),1)),PD)
M['mup']=shell((.395,.355,.40),HC,1,.84,.0125,mhc,A(196,36,72))
M['mlo']=shell((.405,.20,.42),HC,-1,.80,.0125,lambda V,N:np.tile(PK,(len(V),1)),A(196,36,72))
def horn(p): d=cap(p,(0,-.04,0),(.055,.10,0),.066,.052);return np.maximum(smin(d,cap(p,(.055,.10,0),(.05,.24,.0),.050,.012),.02),-p[:,1]-.03)
M['horn']=mc(horn,(-.12,-.14,-.12),(.18,.30,.12),.0085,lambda V,N:np.where(np.sin(V[:,1:2]*62)>.55,A(255,214,96),A(255,240,170)))
M['tong']=mc(lambda p:np.maximum(ell(p,(0,0,0),(1,.45,1)),-9+0*p[:,0]),(-1.1,-.6,-1.1),(1.1,.6,1.1),.07,A(255,132,150))
M['mfoot']=mc(lambda p:np.maximum(smin(smin(ell(p,(0,.03,.05),(.125,.10,.165)),ell(p,(.07,.02,.18),(.055,.055,.06)),.02),smin(ell(p,(-.07,.02,.18),(.055,.055,.06)),ell(p,(0,.02,.20),(.055,.055,.06)),.02),.02),-p[:,1]),(-.17,-.03,-.16),(.17,.17,.30),.0105,lambda V,N:np.where(V[:,2:3]>.205,CR,PK))
M['hand']=mc(lambda p:smin(smin(ell(p,(0,0,0),(.082,.078,.070)),cap(p,(.045,.04,.0),(.07,.115,.02),.034,.030),.015),smin(cap(p,(0,.05,0),(0,.135,.02),.034,.030),cap(p,(-.045,.04,0),(-.07,.115,.02),.034,.030),.012),.015),(-.14,-.12,-.12),(.14,.20,.12),.0085,PK)
# --- school bus: 1.0 high, front at +z
YB=A(255,190,40);BK=A(58,48,70);GL=A(120,206,244)
def bus():
    P=[mc(lambda p:smin(rb(p,(0,.62,-.35),(.43,.45,1.05),.10),rb(p,(0,.43,.72),(.39,.24,.30),.09),.05),(-.5,.12,-1.45),(.5,1.12,1.1),.020,YB),box((0,1.075,-.35),(.62,.03,1.8),(255,246,220))]
    for s_ in(-1,1):
        P+=[box((s_*.432,.52,-.35),(.02,.035,2.0),BK),box((s_*.432,.40,-.35),(.02,.03,2.0),BK)]
        for i in range(5): P.append(box((s_*.430,.80,.44-i*.37),(.03,.24,.29),GL))
        for z in(.62,-.95): P+=[move(lathe([(.001,-.08),(.17,-.08),(.205,-.05),(.205,.05),(.17,.08),(.001,.08)],26,BK),(s_*.36,.205,z),rz=pi/2),move(lathe([(.001,0),(.10,0),(.085,.025),(.001,.03)],18,(236,240,248)),(s_*.44,.205,z),rz=-s_*pi/2)]
        P+=[move(sphere((0,0,0),(.05,.065,.02),(255,90,70),14,10),(s_*.30,1.0,.705))]
    P+=[box((0,.82,.705),(.70,.27,.03),GL),box((0,.82,.722),(.03,.27,.02),YB),box((0,.27,1.035),(.86,.11,.10),BK),box((0,.44,1.022),(.36,.16,.03),BK)]+[box((0,.39+.05*i,1.04),(.33,.018,.02),(236,240,248)) for i in range(3)]
    return join(*P)
M['bus']=bus()
# --- rooster: parts. unit: 1.05 high standing
CW=A(255,250,240);CP=A(255,184,164);RC=A(236,48,56);YE=A(255,186,40)
def rbody(p): d=ell(p,(0,.50,-.02),(.225,.215,.29));return smin(d,cap(p,(0,.55,-.22),(0,.70,-.36),.11,.05),.08)
M['rbody']=mc(rbody,(-.3,.22,-.45),(.3,.85,.32),.0105,lambda V,N:mixc(CW,A(236,222,226),(np.sin(V[:,1:2]*60+np.sin(V[:,2:3]*50)*1.4)>.8)*1.*(V[:,2:3]>.05)))
M['rbald']=mc(lambda p:rbody(p)+.022,(-.3,.22,-.45),(.3,.85,.32),.0105,lambda V,N:np.where((np.sin(V[:,0:1]*95)*np.sin(V[:,1:2]*95)*np.sin(V[:,2:3]*95+1)>.62),A(240,140,128),CP))
def comb(p):
    d=cap(p,(0,.0,.07),(0,.0,-.07),.034,.034)
    for z,h in((.075,.075),(.02,.11),(-.04,.10),(-.09,.06)): d=smin(d,cap(p,(0,.0,z),(0,h,z-.012),.034,.022),.012)
    return np.maximum(d,np.abs(p[:,0])-.026)-.006
M['comb']=mc(comb,(-.06,-.08,-.16),(.06,.17,.16),.0075,RC,2.)
M['beaku']=mc(lambda p:np.maximum(smin(ell(p,(0,.0,.03),(.052,.050,.075)),cap(p,(0,.01,.06),(0,-.012,.13),.030,.008),.02),-(p[:,1]+.012)),(-.08,-.05,-.07),(.08,.08,.16),.0055,YE)
M['beakl']=mc(lambda p:np.maximum(ell(p,(0,.0,.035),(.045,.034,.078)),p[:,1]),(-.08,-.06,-.07),(.08,.03,.14),.0055,YE*.96)
M['wat']=mc(lambda p:smin(ell(p,(.02,-.04,0),(.026,.05,.022)),ell(p,(-.02,-.04,0),(.026,.05,.022)),.006),(-.07,-.12,-.05),(.07,.03,.05),.006,RC)
def rwing(p): d=ell(p,(0,0,0),(.05,.12,.17));return smin(smin(d,cap(p,(0,-.02,-.10),(0,-.06,-.24),.04,.022),.02),smin(cap(p,(0,.03,-.10),(0,.0,-.26),.04,.022),cap(p,(0,-.06,-.06),(0,-.12,-.19),.04,.02),.02),.02)
M['rwing']=mc(rwing,(-.09,-.18,-.32),(.09,.16,.21),.0095,CW)
M['rfoot']=join(*[mc(lambda p,a=a:cap(p,(0,.018,0),(math.sin(a)*.13,.014,math.cos(a)*.13),.019,.013),(-.17,-.02,-.17),(.17,.05,.17),.009,YE) for a in(-.6,0,.6,pi)])
M['feath']=mc(lambda p:np.maximum(ell(p,(0,.5,0),(.17,.52,.2)),np.abs(p[:,2])-.035),(-.25,-.08,-.1),(.25,1.1,.1),.030,lambda V,N:np.where(np.abs(V[:,0:1])<.022,A(226,214,220),W_))
def plume(p):   # a curved tail feather in the yz plane
    a=np.linspace(0,1,7);P=np.stack([0*a,.42*np.sin(a*2.1),-.42*a**1.1-.06*a],1);d=None
    for i in range(6): e=cap(p,P[i],P[i+1],.050*(1-abs(a[i]-.45)*.8),.050*(1-abs(a[i+1]-.45)*.8));d=e if d is None else smin(d,e,.01)
    return np.maximum(d,np.abs(p[:,0])-.024)-.004
M['plume']=mc(plume,(-.06,-.08,-.58),(.06,.52,.09),.0105,W_,2.)
# --- frog: .85 high, 1.2 wide
FG=A(150,214,44);FD=A(104,176,34);FY=A(255,246,176)
def frog(p):
    d=ell(p,(0,.36,.0),(.46,.36,.42));d=smin(d,ell(p,(0,.50,.10),(.43,.24,.34)),.10)
    for s_ in(-1,1): d=smin(d,ell(p,(s_*.20,.76,.12),(.135,.135,.13)),.05);d=smin(d,ell(p,(s_*.44,.20,-.10),(.17,.20,.28)),.05)
    return np.maximum(d,-p[:,1])
def frogc(V,N):
    t=np.where(V[:,2]>.0,np.clip((.40+.10*np.abs(V[:,0])/.4-V[:,1])/.02,0,1)*np.clip((.36-np.abs(V[:,0]))/.02,0,1),0)[:,None];C=spots(V,((.30,.62,-.10,.09),(-.28,.64,-.12,.10),(.0,.70,-.16,.09),(.50,.33,.05,.07),(-.50,.33,.05,.07),(.56,.18,.0,.06),(-.56,.18,.0,.06)),np.tile(FG,(len(V),1)),FD);return C*(1-t)+FY*t
M['frog']=mc(frog,(-.68,-.03,-.52),(.68,.98,.52),.0165,frogc)
M['fleg']=mc(lambda p:smin(smin(cap(p,(0,.30,0),(.03,.06,.08),.075,.055),cap(p,(.03,.045,.08),(.10,.03,.20),.045,.045),.03),smin(cap(p,(.03,.045,.08),(.0,.03,.23),.045,.045),cap(p,(.03,.045,.08),(-.09,.03,.18),.045,.045),.02),.02),(-.17,-.03,-.12),(.2,.42,.31),.0125,FG)
# --- ladybird: shell .62 high, head at +z. Her back is the hill of the first picture.
LR_,LY_,LZ_,LC=.62,.47,.66,.15;TOP=LC+LY_
def onback(x,z,h=0.):   # height of the shell over (x,z), and its normal
    y=LC+LY_*math.sqrt(max(0,1-(x/LR_)**2-(z/LZ_)**2));n=norm(A(x/LR_**2,(y-LC)/LY_**2,z/LZ_**2));return y,n
def dome():
    v,t=sphere((0,0,0),1,(236,44,52),220,130);v=v.copy();n=v[:,:3].copy();r=A(LR_,LY_,LZ_);v[:,:3]=n*r+A(0,LC,0);q=norm(n/r);v[:,3:6]=q;v[:,6:9]=q;keep=(v[t,1]>.09).any(1);return v,t[keep]
M['shell']=dome()
def patch(cx,cz,rx,rz,col,lift,n=64,m=8):   # a disc that lies on the shell
    V=[];T_=[]
    for i in range(m+1):
        for j in range(n):
            a=j/n*2*pi;x=cx+rx*i/m*math.cos(a);z=cz+rz*i/m*math.sin(a);y,q=onback(x,z);V.append([x+q[0]*lift,y+q[1]*lift,z+q[2]*lift,*q,*q,*col])
    for i in range(m):
        for j in range(n): a0=i*n+j;a1=i*n+(j+1)%n;T_+=[[a0,a1,a1+n],[a0,a1+n,a0+n]]
    return np.array(V,np.float32),np.array(T_,np.int32)
SPOT=[(.20,.02,.105),(-.20,.02,.105),(.27,-.27,.09),(-.27,-.27,.09),(.16,.30,.085),(-.16,.30,.085),(.41,.08,.06),(-.41,.08,.06),(0,-.44,.09),(.060,-.100,.023),(-.030,-.118,.023)]
M['lspots']=join(*[patch(x,z,r,r*1.05,(52,34,58),.0016) for x,z,r in SPOT])
def seam(w=.0048,n=120):
    V=[];T_=[]
    for i in range(n+1):
        z=-.60+1.12*i/n
        for x in(-w,w): y,q=onback(x,z);V.append([x+q[0]*.0022,y+q[1]*.0022,z+q[2]*.0022,*q,*q,128,16,40])
        if i<n: b=2*i;T_+=[[b,b+2,b+3],[b,b+3,b+1]]
    return np.array(V,np.float32),np.array(T_,np.int32)
M['seam']=seam()
INK_=A(62,44,74)
M['lhead']=mc(lambda p:np.maximum(smin(ell(p,(0,.27,.62),(.30,.27,.24)),ell(p,(0,.24,.50),(.36,.25,.16)),.06),-(p[:,1]-.03)),(-.42,-.02,.28),(.42,.6,.92),.0115,lambda V,N:spots(V,((.27,.36,.56,.09),(-.27,.36,.56,.09)),np.tile(INK_,(len(V),1)),A(255,250,240)))
# --- helicopter, one unit long
def heli():
    P=[sphere((0,0,.12),(.17,.17,.24),(255,140,40),24,16),sphere((0,.03,.23),(.135,.12,.16),GL,20,14),move(lathe([(.055,0),(.025,.5)],12,(255,140,40)),(0,.03,-.05),rx=-pi/2),box((0,.11,-.52),(.03,.20,.10),(255,246,220)),lathe([(.02,.12),(.02,.26)],8,(90,90,110))]
    for s_ in(-1,1): P+=[box((s_*.13,-.21,.10),(.03,.03,.46),(90,90,110)),box((s_*.11,-.15,.02),(.02,.12,.02),(90,90,110)),box((s_*.11,-.15,.2),(.02,.12,.02),(90,90,110))]
    return join(*P)
M['heli']=heli();M['blade']=box((0,0,0),(1.0,.02,.07),(70,66,90))
M['lamp']=join(lathe([(.07,0),(.05,.1),(.035,2.2)],10,(96,104,130)),box((.25,2.2,0),(.55,.05,.07),(96,104,130)),box((.45,2.16,0),(.22,.05,.12),(255,244,170)))
def mush(): 
    return join(lathe([(.10,0),(.075,.25),(.08,.5)],16,(255,244,226)),mc(lambda p:np.maximum(ell(p,(0,.44,0),(.36,.34,.36)),.44-p[:,1]),(-.4,.38,-.4),(.4,.82,.4),.024,lambda V,N:spots(V,((.0,.76,.1,.08),(.2,.62,.20,.07),(-.2,.63,.18,.075),(.02,.56,.33,.05),(-.31,.54,.05,.05)),np.tile(A(180,110,220),(len(V),1)),W_)))
M['mush']=mush()
def tubemesh(P,r,col,seg=14):
    P=np.asarray(P,float);n=len(P);r=np.broadcast_to(np.asarray(r,float),(n,));t=norm(np.gradient(P,axis=0));u=np.zeros_like(P);v0=np.array([.03,.02,1.])
    for i in range(n): v0=v0-t[i]*(v0@t[i]);v0=v0/(np.linalg.norm(v0)+1e-9);u[i]=v0
    w=np.cross(t,u);a=np.linspace(0,2*np.pi,seg,endpoint=False);N=np.cos(a)[None,:,None]*u[:,None]+np.sin(a)[None,:,None]*w[:,None];V=(P[:,None]+N*r[:,None,None]).reshape(-1,3);N=N.reshape(-1,3);K=np.tile(np.array(col,float),(n*seg,1))
    i=np.arange(n-1)[:,None]*seg;j=np.arange(seg)[None];k=(j+1)%seg;a0=(i+j).ravel();a1=(i+k).ravel();T=np.concatenate([np.stack([a0,a1,a1+seg],1),np.stack([a0,a1+seg,a0+seg],1)])
    b=len(V);V=np.concatenate([V,P[:1],P[-1:]]);N=np.concatenate([N,-t[:1],t[-1:]]);K=np.concatenate([K,K[:2]]);jj=np.arange(seg);kk=(jj+1)%seg
    T=np.concatenate([T,np.stack([np.full(seg,b),kk,jj],1),np.stack([np.full(seg,b+1),(n-1)*seg+jj,(n-1)*seg+kk],1)]);return np.concatenate([V,N,N,K],1).astype(np.float32),T.astype(np.int32)
def spline(K,n):
    K=[np.asarray(k,float) for k in K];m=len(K)-1;o=[]
    for x in np.linspace(0,m,n):
        i=min(m-1,int(x));w=x-i;a=K[i-1] if i else 2*K[0]-K[1];b=K[i];c=K[i+1];d=K[i+2] if i+2<=m else 2*K[m]-K[m-1];o.append(.5*((2*b)+(c-a)*w+(2*a-5*b+4*c-d)*w*w+(3*b-a-3*c+d)*w**3))
    return np.array(o)
NT=8
def lip(rx,rz,cz,r,col): x=np.linspace(-pi,pi,81);return tubemesh(np.stack([rx*np.sin(x),0*x,cz+rz*np.cos(x)],1),r,col,12)
M['lipu']=lip(.366,.371,.32,.032,PK);M['lipl']=lip(.370,.384,.32,.036,PK)
for i in range(NT): M['tube%d'%i]=tubemesh([[0,0,0],[0,.5,0],[0,1,0]],1,W_)
M['ant']=join(*[f for s_ in(-1,1) for f in(tubemesh(spline([(s_*.12,.44,.66),(s_*.20,.62,.70),(s_*.24,.76,.76),(s_*.19,.845,.80)],22),.020,INK_),sphere((s_*.180,.855,.805),.043,INK_,24,16))])
v,t=M['ant'];v=v.copy();v[:,9:12]=(104,122,158);M['ant2']=(v,t)
def bigblade(seed):
    g=np.random.default_rng(seed);P=spline([(0,0,0),(.1,.35,0),(.05,.7,.0),(g.uniform(-.5,.5),1.,0)],16);v,t=tubemesh(P,.05*(1-np.linspace(0,1,16)**2.2)+.004,A(120,200,70));v=v.copy();v[:,9:12]*=(.62+.45*v[:,1:2]);return v,t
M['bb0']=bigblade(1);M['bb1']=bigblade(4)
M['road']=join(box((0,-.05,0),(80,.112,7),(116,118,136)),*[box((i*2.4+.4,.0,-1.6),(1.3,.018,.14),(255,240,190)) for i in range(-14,15)],box((0,-.03,-5.3),(80,.22,3.6),(214,206,204)),box((0,-.03,-3.52),(80,.25,.12),(238,232,226)))
def backdrop():   # out of focus: the garden, very far away and very big
    nx,ny=72,128;x=np.linspace(-1,1,nx);y=np.linspace(-1,1,ny);X,Y=np.meshgrid(x,y,indexing='ij');u=np.clip((Y+.25)/1.25,0,1)[...,None];C=A(214,244,255)*(1-u)+A(96,190,250)*u;g=np.random.default_rng(5)
    for i in range(15):
        x0=g.uniform(-1.1,1.1);h=g.uniform(.0,.75);w=g.uniform(.07,.13);b=g.uniform(-.25,.25);xc=x0+b*((Y+1)/1.7)**2;ww=w*np.clip((h-Y)/1.2,0,1)**.6;s_=1/(1+np.exp((np.abs(X-xc)-ww)/.022))*(Y<h);c=A(126,204,96)*g.uniform(.86,1.10)*A(1,1,g.uniform(.8,1.3));C=C*(1-.75*s_[...,None])+c*.75*s_[...,None]
    P=np.stack([X,Y,0*X],-1).reshape(-1,3);N=np.tile([0,0,1.],(len(P),1));i=np.arange(nx-1)[:,None]*ny;j=np.arange(ny-1)[None];a=(i+j).ravel();T=np.concatenate([np.stack([a,a+ny,a+ny+1],1),np.stack([a,a+ny+1,a+1],1)])
    return np.concatenate([P,N,N,np.clip(C.reshape(-1,3),0,255)],1).astype(np.float32),T.astype(np.int32)
M['back']=backdrop()
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<256
