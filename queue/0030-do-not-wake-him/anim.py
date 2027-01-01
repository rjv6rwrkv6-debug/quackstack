"""DON'T WAKE HIM. A father steps on a toy brick and is not allowed to scream. He runs up a hill to do it, the scream breaks a piece off the moon, the piece comes down on the house. The baby sleeps through all of it and wakes up because a bubble goes pop.
The deep breath before the cry pulls the whole house back together, the brick included: it was only a yawn. So the last frame is the first one.
dmg(t) is the clock of the destruction (seconds since the impact). During the yawn it runs backwards: walls, plates, roof and moon rock are functions of it and nothing else."""
import sys,math,subprocess,numpy as np,cv2,ctypes as ct
import models as md
import scene as s
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,norm
from PIL import Image,ImageDraw,ImageFont
from scipy.interpolate import CubicSpline
FPS=30;pi=math.pi;V3=lambda *a:np.array(a,float);GLOSS=1024;H_=NOFOG|HERO;C_=H_|CAST;FL=H_|NOINK|FLAT|NOSHADOW
c01=lambda x:min(1.,max(0.,x));seg=lambda t,a,b:c01((t-a)/(b-a));io=lambda x:x*x*(3-2*x);eo=lambda x:1-(1-x)**3;ei=lambda x:x**3;mix=lambda a,b,u:a+(b-a)*u
osc=lambda a,w=24,d=8:0. if a<=0 else math.exp(-a*d)*math.sin(a*w)
win=lambda t,a,b,d=.1,e=None:min(io(seg(t,a,a+d)),1-io(seg(t,b-(e or d),b)))
def keys(t,*k):
    if t<=k[0][0]: return np.asarray(k[0][1],float)
    for (a,x),(b,y) in zip(k,k[1:]):
        if t<=b: return np.asarray(x,float)+(np.asarray(y,float)-np.asarray(x,float))*io((t-a)/(b-a))
    return np.asarray(k[-1][1],float)
# ---------------- the clock ----------------
NEAR=.30;STEP=.52;FULL=.96;BOLT=1.96;EXT=2.26;RUNIN=2.60;SCR=2.98;CRK=3.66;PHEW=3.92;BACK=4.44;HERE=5.02;LOOK=5.16;BOOM=5.50;WIDE=5.58;CALM=6.92;TINK=7.56;CLOSE=7.98;POP=8.40;OPEN=8.54;MON=9.00;SAD=9.48;INH=9.84;SUCK=10.12;YAWN=11.52;SHUT=11.98;END=12.28;SLID=12.84;TEND=13.4;NF=402
MS=1.2
# ---------------- helpers ----------------
_tn=[0];_c={};LK=[1.]
sc3=lambda G:abs(np.linalg.det(G[:3,:3]))**(1/3)
def setm(name,v,t): s.L.set_mesh(md.ID[name],len(v),v.ctypes.data_as(ct.c_void_p),len(t),t.ctypes.data_as(ct.c_void_p))
def tube(P,r,vc,seg=16,**f):
    i=_tn[0]%md.NT;_tn[0]+=1;v,t=md.tubemesh(P,r,vc,seg);setm('tube%d'%i,v,t);return I('tube%d'%i,T(),**f)
def bez(a,b,c,n=18): u=np.linspace(0,1,n)[:,None];return a*(1-u)**2+2*b*u*(1-u)+c*u*u
def ap(M,p): return (M@np.r_[p,1.])[:3]
def eye(e,r,gx=0,gy=0,ps=1.,lid=0,lidr=0,lc=(1,1,1),ls=(.8,.6,.7),line=3.2,blink=0,ec=(1,1,1),wet=0,star=0):
    line*=LK[0]
    if blink: return [I('ball',e@Sc(r,r*1.05,r*.55),lc,ls,line,H_|NOSHADOW,rim=0)]+[I('blob',e@T(k*r*.17,blink*r*.25*(1-(k/5)**2)-blink*r*.1,r*.57)@Sc(r*.15,r*.11,r*.12),(.16,.07,.14),(1,1,1),0,FL) for k in range(-5,6)]
    g=e@T(gx*r*.42,gy*r*.42,r*.40)@R(roty(gx*.35)@rotx(-gy*.35));o=[I('ball',e@Sc(r,r*1.10,r*.60),ec,shade=(.84,.84,.97),line=line,flags=H_|NOSHADOW,rim=0)]
    if star: o+=[I('coin',e@T(0,0,r*.74)@R(roty(star)@rotx(pi/2))@Sc(r*1.9),shade=(.86,.66,.60),line=line,flags=H_|NOSHADOW,rim=0,spec=.6)]
    else: o+=[I('ball',g@Sc(.52*r*ps,.62*r*ps,.27*r),(.10,.06,.15),(1,1,1),0,FL),I('ball',g@T(-.17*r*ps,.25*r*ps,.25*r)@Sc(.19*r*ps,.21*r*ps,.06*r),line=0,flags=FL),I('ball',g@T(.19*r*ps,-.24*r*ps,.24*r)@Sc(.09*r*ps,.09*r*ps,.05*r),line=0,flags=FL)]
    if wet: o.append(I('ball',e@T(0,-r*.80,r*.42)@Sc(r*.72,r*(.16+.03*math.sin(wet*9)),r*.18),(.62,.90,1),(1,1,1),0,FL))
    if lid>0: o.append(I('lid',e@R(rotz(lidr))@T(0,r*1.12*(1-1.5*lid),0)@Sc(r*1.07,r*1.36,r*.74),lc,ls,line*.8,H_|NOSHADOW,rim=0))
    return o
def F(sh,line,rim=.3,fl=C_,**k): return dict(shade=sh,line=line*LK[0],flags=fl,rim=rim,**k)
def drops(G,pts,t,r=.05,sp=1.7):
    o=[]
    for i,(X,Y,Z) in enumerate(pts): w=(t*sp+i*.37)%1;o.append(I('ball',G@T(X*(1+.35*w),Y+.35*w-.55*w*w,Z)@Sc(r,r*1.5,r),(.45,.82,1),(.8,.9,1),2.4*LK[0],H_|NOSHADOW,rim=0,spec=.5))
    return o
# ---------------- the father ----------------
TS=(.52,.62,.84)
_V=md.M['mon'][0].copy();_VO=md.M['mon_o'][0].copy();_y=_V[:,1];_yo=_VO[:,1];_K0=_V[:,9:12].copy();_KO0=md.mixc(md.monpal(_VO[:,:3].astype(float),md.MG,md.MD,md.ML),md.inner(_VO[:,:3].astype(float)),md.st(.040,.012,md.ell(_VO[:,:3].astype(float),*md.MO)));_KO1=_VO[:,9:12].copy();_lv=[None,None]
def heat(lv,op):
    """everything below lv is red"""
    if _lv[op]==lv: return
    _lv[op]=lv;V,y,a,b=((_V,_y,_K0,md.MONR),(_VO,_yo,_KO0,_KO1))[op];w=md.st(lv+.10,lv-.10,y+.05*np.sin(V[:,0]*7+lv*9));W=V.copy();W[:,9:12]=md.mixc(a,b,w)
    g=np.exp(-((y-lv)/.16)**2)*(.07*(1-c01((lv-1.35)/.3)) if 0<lv<4.4 else 0);gl=np.exp(-((y-lv)/.16)**2)*(.07 if 0<lv<4.4 else 0);W[:,:3]+=W[:,3:6]*g[:,None];W[:,9:12]=np.minimum(255,W[:,9:12]+gl[:,None]*900);setm(('mon','mon_o')[op],W,md.M[('mon','mon_o')[op]][1])
def hc(y,lv): return md.mixc(np.tile(md.MG*.94,(len(y),1)),md.RG,md.st(lv+.10,lv-.10,np.asarray(y)))
def father(G,t,arms,feet,mouth='m_smile',yaw=0,lean=(0,0),sq=1.,gx=0,gy=0,ps=1.,es=1.,lid=0,blink=0,brow=.3,lv=-9.,sweat=0,scr=0,fat=1.,wet=0,hy=0.):
    """arms: two hands, feet: two (x,y,z,pitch), all in his own units"""
    f=F(TS,4.8,.4);g=F(TS,4.2,.35);k=sc3(G);r=G@R(roty(yaw));b=r@T(0,.55+hy,0)@R(rotx(lean[0])@rotz(lean[1]))@T(0,-.55,0)@Sc(1/math.sqrt(sq),sq,1/math.sqrt(sq));heat(round(float(lv),3),scr);o=[I('mon_o' if scr else 'mon',b,**f),I('horns',b,**g)]
    if scr: o+=[I('mteeth',b,**F((.86,.8,.9),2.6,0,H_|NOSHADOW)),I('mtong',b@T(0,.03*math.sin(t*70),0),**F((.8,.5,.7),2.6,0,H_|NOSHADOW))]
    else: o.append(I(mouth,b,line=0,flags=FL,rim=0))
    o.append(I('mnose',b@T(0,.20*scr,-.02*scr),**F((.7,.6,.8),0,.6,H_|NOINK|NOSHADOW,spec=.8)));lc=tuple(hc([3.3],lv)[0]/255.)
    for j,s_ in enumerate((-1,1)):
        x,y,z,pt=feet[j];hot_=lv>.3 and j==1;c=(1.,.18,.17) if lv>.25 else tuple(md.MD*1.12/255.);z_=fat if j==1 else 1.;ft=r@T(x,y,z)@R(rotx(pt)@roty(s_*.16))@Sc(z_);o+=[I('mfoot',ft,c,**g),I('claws',ft,**F((.8,.7,.8),2.2,0))]
        hp=ap(b,V3(s_*.55,.98,.05));an=ap(ft,V3(0,.24,-.06));kn=(hp+an)/2+r[:3,:3]@V3(s_*.10,.06,.16);P=bez(hp,kn,an,10);o.append(tube(P,np.linspace(.36,.25,10)*k,np.maximum(0,hc(np.linspace(1.,.2,10),lv)),**g))
        o+=eye(b@T(s_*.39,3.27,.78)@R(roty(s_*.22)@rotx(-.10)),.375*es,gx,gy,ps,lid,s_*-.22,lc,TS,4.,blink,wet=wet)
        o.append(I('blob',b@T(s_*.43,3.27+.47*es,.80)@R(rotz(-s_*brow))@Sc(.27,.075,.10),(.10,.16,.36),(1,1,1),0,FL))
        h=V3(*arms[j]);q=V3(s_*1.02,2.16,.10);el=(q+h)/2+V3(s_*.34,-.20,.02);P=np.array([ap(b,p) for p in bez(q,el,h,16)]);o.append(tube(P,np.linspace(.30,.21,16)*k,hc(np.linspace(2.2,1.9,16) if h[1]<2.6 else np.linspace(2.2,min(h[1],3.4),16),lv),**g))
        d=norm(P[-1]-P[-3]);w=norm(np.cross(d,V3(0,0,1))+V3(1e-6,0,0));Q=np.stack([w*s_*-1,d,np.cross(w*s_*-1,d)],1);o.append(I('mhand',T(*P[-1])@R(Q)@Sc(k),tuple(hc([min(h[1],3.4)],lv)[0]/255.),**g))
    if sweat: o+=drops(b,((-1.05,3.9,.4),(1.05,3.9,.4),(-1.25,3.3,.4),(1.25,3.3,.4)),t,.085,2.0)
    return o
STD=((-.56,0,.05,0),(.56,0,.05,0))
WAG=((-1.62,1.35,.35),(1.62,1.35,.35));BAL=((-1.95,2.95,.45),(1.95,2.75,.45));FIST=((-1.25,1.72,.85),(1.25,1.72,.85));HUSH=((-.24,2.02,1.28),(.24,2.02,1.28));UPA=((-1.55,3.55,.35),(1.55,3.55,.35))
mx=lambda P,Q,u:tuple(tuple(mix(np.array(a,float),np.array(b,float),u)) for a,b in zip(P,Q))
# ---------------- who stands where ----------------
FX,FZ=1.02,-.45;CX,CZ=-1.20,1.02;BR=(FX+.34*MS,FZ+1.30*MS);RK=(-1.45,-2.15)
f0=T(FX,0,FZ)@Sc(MS)
def dmg(t):
    if t<BACK: return -9.
    if t<SUCK: return t-BOOM
    u=seg(t,SUCK,YAWN-.10);return -9. if u>=1 else mix(1.62,-.50,u**1.25)
def whole(t): return not CRK<=t<YAWN-.10   # the moon
# ---------------- the baby ----------------
def crib(t):
    D=dmg(t);h=0.;ti=.035*math.sin(t*2*pi/TEND*5)
    if 0<D<1.1 and t<SUCK: h=.62*abs(math.sin(D*pi/.46))*math.exp(-D*2.2);ti+=.20*math.sin(D*14)*math.exp(-D*3)
    if INH<t<YAWN: ti-=.10*win(t,INH,YAWN,.4,.2);h+=.03*abs(math.sin(t*40))*win(t,SUCK,YAWN,.2)
    return T(CX,h,CZ)@R(roty(.14)@rotz(ti))
def head(t):
    """where the head is, and how far it is stretched"""
    br=.02*math.sin(t*2*pi/TEND*5);o=mouth_(t);q=1+.24*o+br;sh=.02*math.sin(t*60)*win(t,SAD,INH+.2,.1);return crib(t)@T(sh,.98,.02)@R(rotx(-.16-.16*o)@rotz(.05))@Sc(1/math.sqrt(q)*1.02,q*1.02,1.02/math.sqrt(q)),o
def mouth_(t): return 0. if t<INH or t>SHUT else io(seg(t,INH,SUCK+.35))*(1-io(seg(t,YAWN+.16,SHUT)))
def baby(t):
    f=F((.74,.46,.70),4.0,.35);g=F((.70,.62,.84),4.,.2);C=crib(t);H,o_=head(t);ow=OPEN<=t<SUCK+.60;o=[I('cradle',C,**g),I('rock',C,**g),I('pillow',C@T(0,1.14,-.34)@R(rotx(-.22)),**F((.74,.72,.92),3.4,0)),I('quilt',C@T(0,.02*math.sin(t*2*pi/TEND*5),0),**g),I('baby',H,**f),I('cap',H,**g)]
    a=t-OPEN;es=1+.10*osc(a,30,7) if ow else 1.
    for s_ in(-1,1):
        E=H@T(s_*.235,.60,.455)@R(roty(s_*.30)@rotx(-.08))
        if ow: o+=eye(E,.185*es,0 if t<SAD else -.1*s_,.05 if t<MON else .25,1.05 if t<SAD else 1.15,line=3.2,lid=.30*io(seg(t,SAD,SAD+.15)),lidr=s_*-.35,lc=(1,.541,.698),ls=(.74,.46,.70),blink=int(OPEN+.26<t<OPEN+.33),wet=t if t>SAD else 0)
        else: o+=[I('blob',E@T(k*.032,-.05+.07*(k/5)**2 if t<SUCK or t>SHUT else .05-.07*(k/5)**2,.10-.02*(k/5)**2)@Sc(.030,.024,.024),(.30,.08,.26),(1,1,1),0,FL) for k in range(-5,6)]
    if o_>.03: i=min(md.NY_-1,int(o_*md.NY_));o+=[I('y%d'%i,H,line=0,flags=FL,rim=0)];yt=md.BY-.045*o_+.03+(.06+.27*(i+1)/md.NY_)*.80;o.append(I('btooth',H@T(.06,yt,.53),**F((.86,.8,.9),1.6,0,H_|NOSHADOW)))
    else: o.append(I('b_sad' if SAD-.02<t<INH+.1 else 'b_z',H@T(.012*math.sin(t*50)*(SAD<t<INH),.014*abs(math.sin((t-SHUT)*18))*win(t,SHUT,SHUT+.35,.05),0),line=0,flags=FL,rim=0))
    for s_ in(-1,1): o.append(I('blob',C@T(s_*.46,1.19,.50)@Sc(.15,.12,.12),(1,.541,.698),(.74,.46,.70),3.2*LK[0],C_,rim=.3))
    return o
def bub(t):
    """the bubble at his nose: radius"""
    if t<CLOSE: return .135+.055*math.sin(t*2*pi/TEND*10-1.2) if t>BACK or t<EXT else 0
    if t<POP: return mix(.13,.40,io(seg(t,CLOSE,POP-.05)))+.01*math.sin(t*70)
    if t<SHUT+.12: return 0
    return (.135+.055*math.sin(t*2*pi/TEND*10-1.2))*eo(seg(t,SHUT+.12,SHUT+.5))
# ---------------- the house ----------------
LAND=.44
def tip(D,d0,mx_=pi/2+.045):
    a=D-d0
    if a<=0: return .03*math.sin(D*60)*math.exp(-D*6) if D>0 else 0.
    return mx_*min(1,a/LAND)**2.3-(.10*abs(math.sin((a-LAND)*15))*math.exp(-(a-LAND)*7) if a>LAND else 0)
DB,DL,DR=.34,.58,.78
PL=((-.72,.0,0),(-.28,.1,1),(.20,.0,2),(.62,.05,3))
def house(t):
    D=dmg(t);g=F((.62,.56,.84),3.4,0,H_);n=F((.62,.56,.84),0,0,H_|NOINK);o=[I('floor',T(),**F((.70,.56,.72),3.4,0,H_))];wide=WIDE<=t<CALM or SUCK<=t<YAWN
    B=T(0,0,md.HZ0)@R(rotx(-tip(D,DB)));zc=(md.HZ0+md.HZ1)/2;L_=T(-md.HX,0,zc)@R(roty(pi/2)@rotx(-tip(D,DL)));R_=T(md.HX,0,zc)@R(roty(-pi/2)@rotx(-tip(D,DR)));o+=[I('wb',B,**n),I('wb_',B,**g),I('wbf',B,**g),I('ws',L_,**n),I('ws_',L_,**g),I('ws',R_,**n),I('ws_',R_,**g)]
    if wide and (D<.9): u=max(0,D);o.append(I('roof',T(1.5*u,md.HH+34*u-9*u*u,-4*u)@R(rotz(-.9*u)@rotx(-.6*u)),**F((.62,.50,.74),4.4,.2)))
    S_=B@T(-1.25,2.66,.37);o.append(I('shelf',S_,**g))
    for x,y,i in PL:   # what stands on the shelf, and how it comes down
        a=D-DB-.05-.05*i;c=((1,1,1),(1,.95,.7),(.8,1,.95),(1,1,1))[i];m_=('plate','vase','plate','plate')[i];q=S_@T(x,.06 if i==1 else .48,0)@R(rotx(0 if i==1 else pi/2-.10)@rotz(.02*math.sin(t*40)*(0<D<.4)));g2=F((.72,.70,.90),3.2,.2,spec=.5)
        if a<=0: o.append(I(m_,q,c,**g2));continue
        p0=V3(-1.25+x,2.9,-2.5);vz=(2.2,3.0,2.5,6.4)[i];vx=(-.3,1.2,1.,3.1)[i];tf=.72
        if i==3:   # the one that will not stop
            e=min(1,a/.95);p=V3(mix(p0[0],1.55,eo(e)),0,mix(-2.5,1.95,eo(e)));p[1]=max(.0,2.9*(1-(a/.60)**2)) if a<.6 else .7*abs(math.sin((a-.6)*9))*math.exp(-(a-.6)*6);w=t-BOOM-DB-.05-.15
            tt_=TINK-.02;am=.62*(1-seg(t,tt_-.95,tt_))**.55 if t<tt_ else 0;ph=34*t-6/(max(.05,tt_-t)+.12) if t<tt_ else 0;o.append(I('plate',T(p[0],p[1]+.42*math.sin(am)*MS*.9+.02,p[2])@R(roty(ph)@rotx(am)@roty(-ph))@Sc(1.15),c,**g2))
        elif a<tf: o.append(I(m_,T(p0[0]+vx*a,2.9*(1-(a/tf)**2),p0[2]+vz*a)@R(rotx(a*11+i)@rotz(a*7)),c,**g2))
        else:
            g_=np.random.default_rng(i);b=a-tf
            for j in range(7): d=g_.uniform(-1,1,2);e=eo(min(1,b/.35));o.append(I('crumb',T(p0[0]+vx*tf+d[0]*.9*e,.06+.5*math.sin(pi*min(1,b/.35))*g_.random(),p0[2]+vz*tf+d[1]*.7*e)@R(roty(j*2.1)@rotx(.3*j))@Sc(.13*g_.uniform(.5,1.2),.035,.11*g_.uniform(.5,1.2)),c if i!=1 else ((.3,.68,.98),(1,1,1))[j%2],(.72,.70,.90),2.2*LK[0],C_,rim=0))
    # the rock
    if D>-.50:
        u=max(0,-D)/.50;p=V3(RK[0],1.50,RK[1])+V3(7.,19.,-3.)*u;bo=max(0,D);p[1]-=.10*math.exp(-bo*9)*math.cos(bo*30)*(bo>0);o.append(I('chunk',T(*p)@R(rotz(.15+3*u)@rotx(-.65+4*u)@roty(1.45))@Sc(2.75),**F((.72,.58,.74),4.4,.3)))
        if D>0:
            for i in range(13): a=i*2*pi/13;r=1.75+.5*eo(min(1,D*4))*(.5+.5*math.sin(i*5));o.append(I('crumb',T(RK[0]+r*math.cos(a),.10+1.5*math.sin(pi*min(1,D*2.4))*abs(math.sin(i*3)),RK[1]+r*.9*math.sin(a))@R(roty(i)@rotz(i*.7+D*0))@Sc(.20+.10*math.sin(i*7),.10,.17),(.95,.63,.38),(.70,.56,.72),2.6*LK[0],C_,rim=0))
    return o
def puffs(p,t,t0,n,r,sp,life=.6,c=(1,.95,.90),seed=0,up=.6,rev=0):
    a=t-t0
    if not 0<=a<life: return []
    g=np.random.default_rng(seed);u=a/life;o=[]
    for i in range(n): b=g.uniform(0,2*pi);w=g.uniform(.5,1);o.append(I('puff',T(p[0]+math.cos(b)*sp*eo(u)*w,p[1]+.2+up*u*w,p[2]+math.sin(b)*sp*.6*eo(u)*w)@R(roty(b+u))@Sc(r*w*(.5+.9*eo(u))*(1-u**3)),c,(.72,.62,.86),2.6*LK[0],H_|NOSHADOW,rim=0))
    return o
g_=np.random.default_rng(5);TR=[]
while len(TR)<46:
    x,z=g_.uniform(-26,26),g_.uniform(-34,3)
    if abs(x)<11.5 and z>-12.5 or abs(x)>9+(-z)*.8+6: continue
    TR.append((x,z,g_.uniform(1.2,2.0)))
def on(x,z,sc=1.,y=-.32,ry=0,bend=(0,0)):
    Rr=45.;a=x/Rr;b=z/Rr;n=norm(V3(math.sin(a),math.cos(a)*math.cos(b),math.sin(b)));p=n*Rr-V3(0,Rr,0);return T(p[0],p[1]+y,p[2])@R(rotz(-a+bend[0])@rotx(b+bend[1])@roty(ry))@Sc(sc)
def moon(t,P,r,sc=1):
    e=whole(t);M_=T(*P)@Sc(r);f=F((.84,.74,.80),4.,0,H_|NOSHADOW,emis=.55);o=[I('moon' if e else 'moon_b',M_@R(rotz(.06*math.sin(t*40)*win(t,SCR+.1,PHEW,.1))),**f)];aw=SCR+.22<t<YAWN;gy=-.1;E=CRK<t<YAWN
    for s_ in(-1,1):
        n_=norm(V3(s_*.29-.12,.06,.94));q=M_@T(*n_)@R(roty(math.atan2(n_[0],n_[2])))
        if aw: o+=eye(q,.185*(1.15 if E else 1),.1 if E else -.45,.75 if E and t<BACK else -.6,.5 if E else .7,line=3.)
        else: o+=[I('blob',q@T(k*.030,.06*(k/5)**2-.03,.02)@Sc(.028,.024,.02),(.55,.34,.36),(1,1,1),0,FL) for k in range(-5,6)]
    o.append(I('blob',M_@T(-.12,-.30,.95)@Sc(*((.10,.14,.03) if aw else (.07,.022,.03))),(.50,.20,.30),(1,1,1),0,FL));return o
MP=V3(2.1,9.7,-22.);MR=3.3
def outside(t):
    """the hill where he may scream"""
    k=win(t,SCR,PHEW,.05,.25);o=[I('earth',T(0,0,0),**F((.56,.60,.84),0,0,H_|NOINK))]
    o.append(I('hut',on(-5.6,-15,.62,0,.28),**F((.60,.54,.80),3.4,.2)))
    for i,(x,z,c) in enumerate(((-3.4,-2.5,1.0),(3.3,-1.6,1.15),(-2.6,-9,1.2),(4.9,-7,1.3),(1.4,-13,1.3),(-8.5,-9,1.4),(7,-14,1.5),(-9,-21,1.5),(2.5,-22,1.5),(-1.5,-19,1.4))): w=k*(.55+.10*math.sin(t*47+i));o.append(I('pine',on(x,z,c,0,i,(-math.copysign(w*.9,x),-.3*w)),**F((.58,.56,.82),3.2,.3)))
    o+=moon(t,MP,MR);x=-.55;G=lambda X,y=0:on(X,1.2,MS*.98,0)@T(0,y,0)
    if t>=CRK:
        a=t-CRK;u=eo(min(1,a/.45));d=max(0,a-.42);p=MP+V3(.52,.50,.15)*MR+V3(1.0*u-9.5*d**2.,1.1*u-9.0*d**2.0,4*d);o.append(I('chunk',T(*p)@R(rotz(-.9*a*(1+2*d))@rotx(.5*a))@Sc(MR),**F((.84,.70,.80),4.,.2,H_|NOSHADOW,emis=.4)))
        o+=[I('crumb',T(*(MP+V3(.7+1.5*math.cos(i*1.9)*min(1,a*3),.7+1.3*math.sin(i*1.9)*min(1,a*3)-5*a*a,1.2)*MR*.8))@R(rotx(i+a*5)@roty(i*2+a*7))@Sc(.13*(1+i%3*.5)),(1,.93,.75),(.84,.70,.80),2.6,H_|NOSHADOW,rim=0,emis=.4) for i in range(12)]
    if t<RUNIN+.05:
        u=seg(t,EXT,RUNIN);X=mix(-5.6,x,eo(u)**.8);ph=t*34;feet=tuple((s_*.45,.45*max(0,math.sin(ph+i*pi)),.75*math.cos(ph+i*pi),.5*math.sin(ph+i*pi+.6)) for i,s_ in enumerate((-1,1)));o+=father(G(X,.12*abs(math.sin(ph))),t,((-1.5,2.4+.5*math.sin(ph),.6*math.cos(ph)),(1.5,2.4-.5*math.sin(ph),-.6*math.cos(ph))),feet,'m_tight',yaw=1.05*(1-io(seg(t,RUNIN-.12,RUNIN+.03))),lean=(.28,0),gx=.3,ps=.35,es=1.38,brow=.6,lv=9,fat=1.25);o+=sum([puffs((X-.6-j*.9,0,1.2),t,t-.08-j*.1,2,.30,.3,.5,(.75,.9,.85),j) for j in range(3)],[])
    elif t<SCR: u=io(seg(t,RUNIN,SCR-.07));o+=father(G(x),t,mx(FIST,((-1.9,1.5,-.3),(1.9,1.5,-.3)),u),STD,'m_tight' if u<.35 else 'm_o',lean=(-.20*u,0),sq=1+.17*u-.10*seg(t,SCR-.06,SCR),gy=.9*u,ps=.4,es=1.35,brow=.5,lv=9,fat=1.25)
    elif t<PHEW: a=t-SCR;o+=father(G(x),t,mx(((-1.9,1.2,-.3),(1.9,1.2,-.3)),((-1.75,1.05,.5),(1.75,1.05,.5)),io(seg(t,SCR,SCR+.1))),((-.70,0,.1,0),(.70,0,.1,0)),lean=(-.12+.02*math.sin(t*90),.025*math.sin(t*77)),sq=1.06+.10*osc(a,30,6)+.02*math.sin(t*120),es=1.22,ps=.30,gx=.12*math.sin(t*90),gy=.5,brow=-.5,lv=mix(4.9,-.3,seg(t,SCR+.15,PHEW-.1)),scr=1,fat=1.2)
    else: a=t-PHEW;o+=father(G(x),t,mx(WAG,((-.30,1.55,1.15),(1.5,3.05,.75)),io(seg(a,0,.16))),STD,'m_smile',lean=(.03,.06*math.sin(a*9)),sq=1-.10*osc(a,18,5),blink=-1,es=1.,brow=-.2)
    return o
# ---------------- the father at home ----------------
def dad(t):
    G=f0;sh=lambda a=1.:.02*a*math.sin(t*95)
    ON=((-.56,0,.05,0),(.34,.27,1.30,.10));HOV=lambda y:((-.56,0,.05,0),(.34,y,1.30,-.10))
    if t>=END:
        if t<END+.42: u=io(seg(t,END+.12,END+.36));return father(G,t,mx(UPA,WAG,u),STD,'m_o' if u<.5 else 'm_smile',lean=(-.06*(1-u),0),sq=1-.07*u+.02*math.sin(t*6),gx=-.6,gy=-.6,ps=mix(.35,.9,u),es=mix(1.3,1.04,u),brow=mix(.5,-.1,u),sweat=u<.8)
        u=io(seg(t,END+.46,TEND-.08));e=seg(t,TEND-.34,TEND-.1);return father(G,t,mx(WAG,BAL,u),((-.56,0,.05,0),(mix(.56,.34,u),.84*math.sin(pi/2*min(1,u*1.5)),mix(.05,1.30,u**1.3),-.10*u)),'m_smile' if t<TEND-.22 else 'm_line',lean=(.10*u,-.06*u+.02*math.sin((t-TEND)*9)),gx=-.55,gy=-.75,ps=mix(.9,.66,u),es=mix(1.04,1.12,e),brow=mix(-.1,.35,u),sweat=u>.3)
    if t<STEP:
        y=mix(.84,.30,ei(seg(t,.06,STEP)));return father(G,t,BAL,HOV(y),'m_line',lean=(.10,-.06+.02*math.sin(t*9)),gx=-.55,gy=-.75,ps=.66,es=1.12,brow=.35,sweat=1)
    if t<BOLT-.10:
        a=t-STEP;u=seg(t,FULL,BOLT-.16);lv=mix(.35,4.9,u**1.1);p=seg(t,BOLT-.55,BOLT-.15);h=eo(seg(a,0,.12));return father(G@T(sh(1+2*u),0,0),t,mx(BAL,FIST,io(seg(t,FULL-.1,FULL+.12))),ON if t<FULL+.25 else mx(ON,((-.56,0,.05,0),(.62,.62+.05*math.sin(t*60),.62,.35)),io(seg(t,FULL+.25,FULL+.4))),'m_tight',lean=(.10*(1-h),sh(1.5)),sq=1+.13*osc(a,30,6)+.12*p,gx=sh(4),gy=-.5*(1-h)+.1,ps=mix(.45,.17,h),es=1.25+.16*osc(a,28,6)+.26*p,brow=.5+.2*p,lv=lv,sweat=1,fat=1+.35*eo(seg(a,0,.4))+.07*math.sin(t*26))
    if t<EXT:
        u=seg(t,BOLT-.10,BOLT);v=ei(seg(t,BOLT,BOLT+.17))
        if v>=1: return []
        return father(G@T(-.25*u+6.5*v,0,3.0*v),t,mx(FIST,((-1.6,2.2,-.9),(1.3,2.6,1.2)),u),((-.6,.2*v,-.6*u,.4*u),(.6,.3,.7*u,0)),'m_tight',yaw=.9*u,lean=(.05+.3*v,0),sq=1-.15*u+.2*v,ps=.2,es=1.45,brow=.7,lv=9,fat=1.35)
    if t<BOOM+.0:
        if t<HERE: u=seg(t,BACK,HERE);ph=u*4*pi;st=lambda q:max(0,math.sin(q));return father(f0@T(2.9*(1-io(u)),.05*abs(math.sin(ph)),.0),t,(( -.95,2.9+.1*math.sin(ph),.9),(1.25,2.7-.1*math.sin(ph),.9)),((-.5,.42*st(ph),.1+.35*math.cos(ph),.3*st(ph)),(.5,.42*st(ph+pi),.1+.35*math.cos(ph+pi),.3*st(ph+pi))),'m_smile' if u>.6 else 'm_o',yaw=-.75*(1-io(seg(u,.7,1))),lean=(.14,.07*math.sin(ph)),gx=-.5,gy=-.5,ps=.9,es=1.08,brow=0)
        if t<LOOK: return father(G,t,mx(((-.95,2.9,.9),(1.25,2.7,.9)),WAG,io(seg(t,HERE,LOOK))),STD,'m_smile',gx=-.55,gy=-.6,ps=1.05,es=1.02,brow=-.15)
        a=t-LOOK;return father(G,t,mx(WAG,UPA,io(seg(t,LOOK+.10,BOOM))),STD,'m_o' if a<.14 else 'm_gasp',lean=(-.13*io(seg(a,0,.15)),0),sq=1+.10*osc(a,24,6),gx=-.35,gy=.9,ps=mix(.9,.35,seg(a,0,.2)),es=1.2+.2*seg(a,0,.3),brow=.55,sweat=a>.1)
    if t<CALM:
        a=t-BOOM;j=1.1*abs(math.sin(a*pi/.55))*math.exp(-a*1.6);e=seg(t,CALM-.35,CALM-.1);return father(G@T(.25,j,0)@R(rotz(.10*math.sin(a*13))),t,mx(UPA,((-1.35,3.35,.35),(1.35,3.35,.35)),e),STD,'m_gasp',gx=.8*math.sin(a*9),gy=.3,ps=.35,es=1.42,brow=.65,sweat=1,sq=1+.10*math.sin(a*22)*math.exp(-a*2))
    if t<CLOSE:
        G=f0@T(.10,0,0)
        if t<TINK+.10: a=t-TINK;k=osc(max(0,a),40,10);return father(G,t,HUSH,STD,'m_line',lean=(.05,0),sq=.95+.12*k,gx=.35 if t<TINK-.25 or a>0 else .35,gy=-.9,ps=.34,es=1.36+.14*k,brow=.6,sweat=1,hy=-.05)
        u=io(seg(t,TINK+.14,TINK+.32));return father(G,t,mx(HUSH,WAG,u),STD,'m_line' if u<.4 else 'm_smile',lean=(.05,0),sq=.96-.04*u,gx=-.6,gy=-.65,ps=mix(.34,1.,u),es=mix(1.36,1.0,u),brow=mix(.6,-.2,u),hy=-.05)
    if t<OPEN+.04: return father(f0@T(.10,0,0),t,WAG,STD,'m_smile',gx=-.6,gy=-.65,es=1.,brow=-.2)
    if t<INH+.1:
        a=t-MON;w=.13*math.sin(t*22)*(a>.2);return father(f0@T(.10+.006*math.sin(t*80),0,0),t,((-1.25,2.35,1.0),(1.35+w,3.05,.85)),STD,'m_tight' if a>.20 else 'm_gasp',lean=(-.07,.03),gx=-.30,gy=-.45,ps=mix(.55,.24,seg(a,0,.25)),es=1.34+.10*osc(a,26,6),brow=.7,sweat=1,sq=1+.05*osc(a,22,6))
    u=seg(t,INH+.1,SUCK+.5);d=seg(t,YAWN-.45,YAWN-.12);x=mix(.45,.05,u)*(1-d)+d*.0;return father(f0@T(x,.06*abs(math.sin(t*36))*(1-d),.0),t,mx(mx(WAG,((-2.05,2.35,1.15),(-.55,2.05,1.45)),u),UPA,d),((-.75+.15*d,0,.85*u*(1-d),-.35*u*(1-d)),(.35+.2*d,0,.85*u*(1-d),-.35*u*(1-d))),'m_gasp',yaw=-.30*u*(1-d),lean=(-.06,-.30*u*(1-d)),gx=-.5,gy=-.4,ps=.32,es=1.38,brow=.7,sweat=0,sq=1+.05*math.sin(t*50)*(1-d))
def brick(t):
    if EXT<=t<BACK: return []
    x,z=BR;r=.0;y=0.;gl=0
    if t>=END:
        u=seg(t,SLID-.36,SLID);x=mix(-3.2,BR[0],u**.8);z=mix(2.55,BR[1],u**.8);y=.34*abs(math.sin(u*pi*3))*(1-u);r=(1-u)*9
        if u<=0: return []
    elif t>=BOOM: return []
    k=.06*osc(t-SLID,30,6) if t>=SLID else 0;f=F((.66,.40,.58),4.,.4,spec=.7)
    return [I('brick',T(x,y,z)@R(roty(.30+r))@Sc(1.05,1.05+k,1.05),**f)]
# ---------------- camera: x, y, z, width of the picture, pitch, yaw ----------------
FOV=.42;VIEW=[0]*6;A_=(.20,2.72,0,5.15,.13,0)
def cam(t):
    k=lambda *q:keys(t,*q)
    if t<NEAR or t>=END: return k((0,A_),(NEAR,(.35,2.55,0,4.7,.13,0))) if t<END else k((END,(.25,2.7,0,5.1,.13,0)),(TEND,A_))
    if t<FULL: return k((NEAR,(BR[0]-.05,.62,BR[1],2.5,.10,-.10)),(STEP-.02,(BR[0],.50,BR[1],2.15,.10,-.06)),(STEP+.06,(BR[0],.55,BR[1],2.6,.10,-.04)),(FULL,(BR[0],.60,BR[1],2.35,.10,0)))
    if t<EXT: return k((FULL,(.55,2.3,0,5.1,.12,0)),(BOLT-.30,(FX,3.25,0,4.3,.06,0)),(BOLT-.02,(FX,3.45,0,3.9,.05,0)),(BOLT+.14,(.25,2.35,0,5.1,.12,0)),(EXT,(-.2,2.2,0,4.9,.12,0)))
    if t<BACK: return k((EXT,(-1.3,3.2,0,6.6,-.02,0)),(RUNIN,(.05,3.2,0,6.3,-.02,0)),(SCR-.05,(.0,3.3,0,5.9,-.02,0)),(SCR+.12,(.2,3.9,0,7.1,-.03,0)),(CRK,(.45,4.2,0,7.4,-.03,0)),(PHEW,(.3,3.9,0,7.1,-.03,0)),(BACK,(.15,3.6,0,6.6,-.03,0)))
    if t<WIDE: return k((BACK,(.15,2.7,0,5.3,.12,0)),(HERE,(.05,2.75,0,5.1,.12,0)),(BOOM,(-.05,3.1,0,5.3,.08,0)),(WIDE,(-.05,3.0,0,5.6,.10,0)))
    if t<CALM: return k((WIDE,(0,4.6,0,7.6,.12,.10)),(BOOM+.55,(0,4.5,0,9.6,.13,.05)),(CALM,(0,3.3,0,7.6,.15,0)))
    if t<CLOSE: return k((CALM,(.15,2.35,0,5.5,.14,0)),(CLOSE,(.05,2.3,0,5.0,.14,0)))
    if t<MON: return k((CLOSE,(CX+.08,1.60,CZ,2.7,.10,0)),(POP,(CX+.10,1.60,CZ,2.45,.10,0)),(OPEN,(CX+.05,1.62,CZ,2.45,.10,0)),(MON,(CX+.03,1.62,CZ,2.15,.10,0)))
    if t<SAD: return k((MON,(FX+.05,3.45,0,4.3,.04,0)),(MON+.10,(FX+.07,3.55,0,3.9,.04,0)),(SAD,(FX+.07,3.6,0,3.5,.04,0)))
    if t<SUCK: return k((SAD,(CX+.03,1.62,CZ,2.3,.10,0)),(INH,(CX+.03,1.62,CZ,2.1,.10,0)),(SUCK,(CX+.03,1.66,CZ,2.3,.10,0)))
    if t<YAWN: return k((SUCK,(-.1,3.1,0,6.6,.13,0)),(SUCK+.5,(0,4.3,0,8.8,.13,0)),(YAWN-.28,(0,4.8,0,8.8,.12,0)),(YAWN,(-.5,2.6,0,5.4,.12,0)))
    return k((YAWN,(CX+.03,1.68,CZ,2.3,.10,0)),(SHUT,(CX+.03,1.62,CZ,2.3,.10,0)),(END,(CX+.05,1.62,CZ,2.5,.10,0)))
SHK=((STEP,70,8),(BOLT,30,9),(CRK,46,6),(BOOM,150,4),(BOOM+DB+LAND,60,7),(BOOM+DL+LAND,50,7),(BOOM+DR+LAND,50,7),(OPEN,14,9),(YAWN-.12,60,8),(SLID,8,12))
def shk(t):
    v=np.zeros(2)
    for h,a,d in SHK:
        if 0<=t-h<1.2: v+=a*math.exp(-(t-h)*d)*np.array([.5*math.sin((t-h)*83+1),math.cos((t-h)*71)])
    r=12*seg(t,FULL,BOLT)*(t<BOLT)+26*win(t,SCR,PHEW,.03,.2)+9*win(t,LOOK,BOOM,.3,.01)+10*win(t,INH,YAWN,.4,.1);return v+r*np.array([math.sin(t*97),math.cos(t*83)])
def setup(t):
    x,y,z,ww,p,yw=cam(t);VIEW[:]=[x,y,z,ww,p,yw];LK[0]=min(1.25,max(.42,(4.4/ww)**.75));h=ww*16/9;ro=.03*math.sin(t*23)*win(t,SCR,PHEW,.05,.2)+.03*win(t,NEAR,FULL,.01,.01)-.04*win(t,MON,SAD,.2,.01)
    f=s.cam_frame([0,0,0],h/2/math.tan(FOV/2),p,yw,FOV,46,ext=max(4.6,min(h*.60,26)),light=(-.45,.90,.62),shake=shk(t),roll=ro);f.R=1e-4;return f,V3(x,y,z),ro
# ---------------- the night ----------------
def sky(W,H):
    k=('sky',W)
    if k not in _c:
        u=np.linspace(0,1,H)[:,None,None];c=[np.array(q,float) for q in((20,18,74),(44,38,132),(104,62,168),(214,104,170),(255,160,150))];x=[0,.30,.52,.70,.85];im=np.zeros((H,W,3))
        for i in range(3): im[...,i]=np.interp(u[:,0,0],x,[q[i] for q in c])[:,None]
        im=np.ascontiguousarray(im.astype(np.uint8));g=np.random.default_rng(4)
        for _ in range(150): a=(int(g.random()*W*16),int(g.random()**1.5*H*.62*16));cv2.circle(im,a,int(g.uniform(.9,3.2)*W/1080*16),(255,250,226),-1,cv2.LINE_AA,4)
        for _ in range(9):
            a=np.array([g.random()*W,g.random()*H*.5]);r=g.uniform(8,15)*W/1080;P=[a+(r if i%2==0 else r*.28)*np.array([math.cos(i*pi/4),math.sin(i*pi/4)]) for i in range(8)];cv2.fillPoly(im,[np.int32(np.array(P)*16)],(255,246,190),cv2.LINE_AA,4)
        _c[k]=im.astype(np.float32)
    return _c[k]
def bang(im,p,r,a,seed=0,col=((255,255,255),(255,240,110),(255,90,60))):
    k=[1.0,1.18,.80][min(2,int(a*30+.01))];g=np.random.default_rng(seed+int(a*30+.01))
    for sc,c in((1.22,(70,16,48)),(1.12,col[2]),(.86,col[1]),(.52,col[0])):
        n=13;P=[(p[0]+math.cos(i*pi/n)*r*k*sc*(1. if i%2==0 else .56)*g.uniform(.86,1.14),p[1]+math.sin(i*pi/n)*r*k*sc*(1. if i%2==0 else .56)*g.uniform(.86,1.14)) for i in range(2*n)];cv2.fillPoly(im,[np.int32(np.clip(np.array(P),-3e4,3e4)*16)],c,cv2.LINE_AA,4)
def rays(im,t,k,c=(.5,.45),co=(255,250,226),inn=0,n=34,r=(.62,.86)):
    """speed lines round a point; inn: they run into it"""
    H,W=im.shape[:2];g=np.random.default_rng(int(round((t+2)*30))//2);ov=np.zeros((H,W),np.uint8);c=np.array([W*c[0],H*c[1]]) if max(c)<3 else np.array(c)
    for i in range(n):
        a=g.random()*2*pi;r0=g.uniform(*r)*W;d=np.array([math.cos(a),math.sin(a)*1.35]);m=np.array([-d[1],d[0]]);w=g.uniform(.008,.024)*W;p=c+d*r0;q=c+d*(W*1.6 if not inn else r0+g.uniform(.15,.55)*W);P=[p,q+m*w,q-m*w] if not inn else [p,(p+q)/2+m*w*.35,q,(p+q)/2-m*w*.35];cv2.fillConvexPoly(ov,np.int32(np.array(P)*16),255,cv2.LINE_AA,4)
    A=(ov.astype(np.float32)/255*.8*k)[...,None];return im*(1-A)+np.array(co,np.float32)*A
def rings(im,t,p,W):
    """the scream"""
    k=win(t,SCR,PHEW,.04,.2)
    if k<=0: return im
    ov=np.zeros(im.shape[:2],np.uint8);a=t-SCR
    for i in range(9):
        b=a-i*.10
        if b<0: continue
        r=W*(.16+1.9*b)
        if r<W*1.9: cv2.circle(ov,(int(p[0]*16),int(p[1]*16)),int(r*16),int(230*max(0,1-b/.95)),max(1,int(W*(.030*(1-b*.6)))),cv2.LINE_AA,4)
    A=(ov.astype(np.float32)/255*.75*k)[...,None];return im*(1-A)+np.array([255,236,214],np.float32)*A
def soap(im,p,r):
    """the bubble at the nose"""
    if r<2: return im
    H,W=im.shape[:2];x0,x1,y0,y1=[int(np.clip(v,0,m)) for v,m in((p[0]-r*1.3,W),(p[0]+r*1.3,W),(p[1]-r*1.3,H),(p[1]+r*1.3,H))]
    if x1<=x0 or y1<=y0: return im
    Y,X=np.mgrid[y0:y1,x0:x1].astype(np.float32);x=(X-p[0])/r;y=(Y-p[1])/r;d=np.hypot(x,y);aa=1.6/r;e=np.clip((1-d)/aa+.5,0,1);ed=np.clip((d-.90)/aa+.5,0,1)*e;q=im[y0:y1,x0:x1].astype(np.float32);al=(.30+.35*np.clip(d,0,1)**3)*e;q=q*(1-al[...,None])+np.array([150,226,255],np.float32)*al[...,None];hl=np.clip((.20-np.hypot((x+.38)*1.,(y+.42)*1.))/aa*.8+.5,0,1)*e;q=q*(1-hl[...,None])+255*hl[...,None];q=q*(1-ed[...,None])+np.array([40,60,120],np.float32)*ed[...,None];im[y0:y1,x0:x1]=q;return im
def cast(t):
    if EXT<=t<BACK: return outside(t)
    D=dmg(t);o=house(t)+baby(t)+brick(t);near=CLOSE<=t<MON or SAD<=t<SUCK or YAWN<=t<END;big=D>.2
    if NEAR<=t<FULL or not near: o+=dad(t)
    o+=moon(t,V3(-3.3,6.0,-40.) if near or not(WIDE<=t<CALM or SUCK<=t<YAWN) else V3(-4.6,12.6,-40.),2.1 if t<WIDE or t>YAWN else 2.8)
    o.append(I('earth',T(0,-.34,0),**F((.56,.60,.84),0,0,H_|NOINK)))
    if big and not near:
        o+=[I('pine',on(x,z,c),**F((.58,.56,.82),3.,.3)) for x,z,c in TR]
    if t<EXT: o+=puffs((FX,0,FZ+.8),t,BOLT+.02,8,.42,1.1,.34)
    if STEP<=t<STEP+.5: o+=puffs((BR[0],0,BR[1]),t,STEP,5,.13,.75,.3,(1,1,1),3,.1)
    if BOLT-.55<t<BOLT: o+=sum([puffs((FX+q*1.45*(1+.1*j),4.35+.1*j,0),t,BOLT-.55+j*.07,2,.26,.5,.32,(1,1,1),j,.9) for j in range(7) for q in(-1,1)],[])
    if 0<D and t<SUCK:
        o+=puffs((RK[0],0,RK[1]),t,BOOM,16,.9,3.2,.9,(1,.93,.86),1,1.2)
        for d0,p in((DB,(0,-.2,-8.)),(DL,(-7.,-.2,0.)),(DR,(7.,-.2,0.))): o+=puffs(p,t,BOOM+d0+LAND-.03,12,.95,3.6,.75,(.86,.92,.95),int(d0*100),.9)
    return o
def base(t):
    f,c,ro=setup(t);H,W=s.GH,s.GW;_tn[0]=0;ins=cast(t);C=T(-c[0],-c[1],-c[2]);seen=set()
    for i in ins:
        if id(i) in seen: continue
        seen.add(id(i));m=np.eye(4);m[:3]=np.array(i['m']).reshape(3,4);i['m']=(C@m)[:3].ravel()
    pj=lambda P:(lambda q:np.array([f.cx+f.focal*q@np.array(f.r[:])/(q@np.array(f.f[:])),f.cy-f.focal*q@np.array(f.u[:])/(q@np.array(f.f[:]))]))(np.array(P)-c-np.array(f.cam[:]));u_=W/VIEW[3]
    im,he=s.render(f,ins);h=he.astype(np.float32)[...,None]/255;a=im.astype(np.float32);e=(h>0)&(h<1);a=np.where(e,cv2.erode(im,np.ones((3,3),np.uint8)).astype(np.float32),a);im=sky(W,H)*(1-h)+a*h
    if EXT<=t<BACK:
        im=rings(im,t,pj(V3(-.55,2.2*MS,2.2)),W)
        if SCR<t<PHEW: im=rays(im,t,win(t,SCR,PHEW,.05,.2)*.8,tuple(pj(V3(-.55,2.4*MS,1.2))),(255,240,220))
    dk=.55*ei(seg(t,LOOK-.1,BOOM))*(t<BOOM)
    if dk>0: Y,X=np.mgrid[0:H,0:W].astype(np.float32);p=pj(V3(RK[0]+.6,.6,0));r=W*mix(.15,.95,ei(seg(t,LOOK-.1,BOOM)));d=np.clip((r-np.hypot(X-p[0],(Y-p[1])*1.0))/(W*.06),0,1)[...,None];im=im*(1-dk*d*np.array([.95,1.,.75],np.float32))
    if NEAR<=t<FULL or FULL<=t<BOLT: k=(.9*win(t,STEP,FULL,.01,.1)+.75*seg(t,FULL+.3,BOLT))*(t<BOLT);im=rays(im,t,min(1,k),tuple(pj(V3(BR[0],.35,BR[1]))) if t<FULL else (.5,.42),(255,236,120) if t<FULL else (255,120,90)) if k>.02 else im
    if OPEN<=t<OPEN+.22 or MON<=t<MON+.3: im=rays(im,t,.85,(.5,.47))
    if INH<t<YAWN: q=ap(head(t)[0],V3(0,md.BY,.55));im=rays(im,t,win(t,INH,YAWN,.25,.06),tuple(pj(q)),(255,255,255),1,46,(.12,.95))
    im=np.ascontiguousarray(np.clip(im,0,255).astype(np.uint8))
    r=bub(t)
    if r>0 and not(MON<=t<SAD): H_h=head(t)[0];n=ap(H_h,V3(.05,.44,.56));im=soap(im,pj(n+V3(r*.55,r*.55,.1)),r*u_)
    if POP<=t<POP+.10: n=pj(ap(head(t)[0],V3(.27,.68,.66)));g=t-POP;[cv2.line(im,tuple(np.int32((n+np.array([math.cos(a),math.sin(a)])*u_*(.16+2.2*g))*16)),tuple(np.int32((n+np.array([math.cos(a),math.sin(a)])*u_*(.34+2.6*g))*16)),(255,255,255),max(2,int(W*.011)),cv2.LINE_AA,4) for a in np.arange(8)*pi/4+.2]
    if STEP-1e-6<=t<STEP+.095: bang(im,pj(V3(BR[0],.42,BR[1]+.3)),W*.50,t-STEP,1)
    if CRK-1e-6<=t<CRK+.095: bang(im,pj(MP+V3(.62,.62,.6)*MR),W*.24,t-CRK,2)
    if BOOM-1e-6<=t<BOOM+.095: bang(im,pj(V3(RK[0],1.,RK[1])),W*1.0,t-BOOM,3)
    return im
# ---------------- words ----------------
def words(lines,size,key):
    if key not in _c:
        S=2;im=Image.new('RGBA',(1080*S,620*S),(0,0,0,0));d=ImageDraw.Draw(im);y=300*S-(len(lines)-1)*size*S*.54
        for tx,c in lines: f=ImageFont.truetype(md.FONT,int(size*S*(1.0 if len(tx)<10 else .90)));d.text((540*S,y+10*S),tx,font=f,anchor='mm',fill=(30,8,54,255),stroke_width=17*S,stroke_fill=(30,8,54,255));d.text((540*S,y),tx,font=f,anchor='mm',fill=c,stroke_width=3*S,stroke_fill=c);y+=size*S*1.10
        _c[key]=np.asarray(im.resize((1080,620),Image.LANCZOS)).astype(np.float32)
    return _c[key]
def put(im,q,x,y,k,rot=0):
    if k<.02: return im
    H,W=im.shape[:2];z=k*W/1080;M_=cv2.getRotationMatrix2D((q.shape[1]/2,300 if q.shape[0]==620 else q.shape[0]/2),-rot,z);M_[:,2]+=np.array([x*W-q.shape[1]/2,y*H-(300 if q.shape[0]==620 else q.shape[0]/2)]);q=cv2.warpAffine(q,M_,(W,H),flags=cv2.INTER_AREA if z<1 else cv2.INTER_LINEAR);A=q[...,3:]/255;return (im*(1-A)+q[...,:3]*A).astype(np.uint8)
def hud(im,t):
    W_1=words([("DON'T",(255,255,255,255)),('WAKE HIM',(255,226,60,255))],138,'w1');tl=t if t<END else t-TEND
    if tl<FULL+.72: im=put(im,W_1,.5,.118,(1+.05*osc(tl-STEP,34,7))*(1-ei(seg(tl,FULL+.60,FULL+.72)))*(io(seg(t,SLID+.06,SLID+.20))+.12*math.sin(pi*seg(t,SLID+.06,SLID+.30)) if t>END else 1),-2+.6*math.sin(tl*2*pi*2/TEND*6))
    return im
ZH=[(STEP,.14),(FULL,.05),(CRK,.07),(BOOM,.14),(POP,.03),(OPEN,.12),(MON,.08),(SLID,.03)]
CUTS=(NEAR,FULL,EXT,BACK,WIDE,CALM,CLOSE,MON,SAD,SUCK,YAWN,END)
def final(t):
    im=base(t);H,W=im.shape[:2];z=1.
    for h,am in ZH:
        a=t-h
        if 0<=a<.5: z=max(z,1+am*math.exp(-a*11))
    if any(-1e-6<=t-h<.032 for h in(STEP,CRK,BOOM)): im=cv2.addWeighted(im,.5,np.full_like(im,255),.5,0)
    if z>1.002: im=cv2.warpAffine(im,np.float32([[z,0,W*.5*(1-z)],[0,z,H*.5*(1-z)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    if 'v' not in _c: Y,X=np.mgrid[0:H,0:W].astype(np.float32);_c['v']=(1-.24*np.clip(np.hypot((X/W-.5)*1.1,Y/H-.5)/.72,0,1)**2.4)[...,None].astype(np.float32)
    return hud((im*_c['v']).astype(np.uint8),t)
def sheet(out_,ts,co=8,w=270):
    n=len(ts);co=min(co,n);h=w*16//9;S_=Image.new('RGB',(w*co,h*((n+co-1)//co)))
    for i,t in enumerate(ts): S_.paste(Image.fromarray(final(t)).resize((w,h),Image.LANCZOS),(w*(i%co),h*(i//co)))
    S_.save(out_)
if __name__=='__main__':
    m=sys.argv[1]
    if m=='sheet': s.start(540,960);sheet(sys.argv[2],[float(x) for x in sys.argv[3:]])
    elif m=='still': s.start(1080,1920);Image.fromarray(final(float(sys.argv[3]))).save(sys.argv[2])
    else:
        a,b,o=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4];k=540 if m=='prev' else 1080;s.start(k,k*16//9);e=subprocess.Popen(f'ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s {k}x{k*16//9} -r {FPS} -i - -c:v libx264 -preset medium -crf 16 -pix_fmt yuv420p -threads 1 {o}'.split(),stdin=subprocess.PIPE)
        for i in range(a,b): e.stdin.write(final(i/FPS).tobytes())
        e.stdin.close();assert e.wait()==0
