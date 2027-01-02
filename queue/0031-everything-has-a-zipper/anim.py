"""EVERYTHING HAS A ZIPPER. A duck unzips the monster that is about to eat him, and there is only a bunny in it. So he goes on: the flower, the sun, the sky.
Everybody he meets is hiding from something, and it was in him all the time: his own zipper is on his back from the first frame on. When the monster is out, everybody zips up again and the bunny hides in the empty duck. That is the first frame.
Suits open with md.unzip(); ys(t) functions are the sliders."""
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
Z1=.92;BUN=1.26;FLO=2.46;ZF=3.02;EYES=3.14;BOOM=3.62;GRAB=4.42;ZS=4.92;MOON=5.24;SNAP=6.02;GR2=6.40;ZK=6.74;HOLE=7.56;EYE=7.98;GIA=8.62;AAH=8.94;SHUTS=9.40;GUP=9.56;LAND=9.98;PAW=10.66;ZD=11.36;DARK=11.50;ROAR=11.98;HM=12.86;HF=13.20;HB=13.52;INN=13.86;EARS=14.16;BACK=14.34;TEND=15.0;NF=450
DS=1.45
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
def zsuit(name,G,ys,A_,line=4.4,top=0,sh=(.62,.50,.84),**k): setm(name,*md.unzip(name,ys,A_,top));return I(name,G,**F(sh,line,.35,**k))
def tab(P,Q,sc,G=None):
    """slider at P, the ring of the tab at Q"""
    d=np.asarray(Q,float)-P;L=np.linalg.norm(d)+1e-6;y=-d/L;x=norm(np.cross(y,V3(0,.02,1)));z=np.cross(x,y);R_=np.stack([x,y,z],1);f=F((.80,.52,.50),2.8,.3,spec=.7);return [I('slid',T(*P)@Sc(sc),**f),I('tab',T(*P)@R(R_)@T(0,0,.12*sc)@Sc(sc,max(sc,L/.44),sc),**f)]
def puffs(p,t,t0,n,r,sp,life=.6,c=(1,.95,.90),seed=0,up=.6):
    a=t-t0
    if not 0<=a<life: return []
    g=np.random.default_rng(seed);u=a/life;o=[]
    for i in range(n): b=g.uniform(0,2*pi);w=g.uniform(.5,1);o.append(I('puff',T(p[0]+math.cos(b)*sp*eo(u)*w,p[1]+.2+up*u*w,p[2]+math.sin(b)*sp*.6*eo(u)*w)@R(roty(b+u))@Sc(r*w*(.5+.9*eo(u))*(1-u**3)),c,(.72,.62,.86),2.6*LK[0],H_|NOSHADOW,rim=0))
    return o
# ---------------- the duck ----------------
def droot(p): p={**s.P0,'x':0,'z':0,**p} if 'x' not in p else p;s_=p['sq'];sx=1/math.sqrt(s_);return T(p['x'],p['hop'],p['z'])@R(roty(p['yaw']))@T(0,.12,0)@R(rotx(p['lean'])@rotz(p['tilt']))@T(0,-.12,0)@Sc(sx,s_,sx)
def beak(G,p): p={**s.P0,'x':0,'z':0,**p};return ap(G@droot(p)@T(0,s.NY,s.NZ)@R(roty(p['hy'])@rotx(p['hp'])@rotz(p['hr']))@T(0,-s.NY,-s.NZ),V3(0,.685,.50))
def dk(G,t,zt=1,sway=0.,**q):
    p=dict(s.P0,x=0,z=0,yaw=0);p.update(q);p['gx']*=.045;p['gy']*=.045;o=[]
    for i in s.duck(p): m=np.eye(4);m[:3]=np.array(i['m']).reshape(3,4);i['m']=(G@m)[:3].ravel();i['line']*=LK[0];o.append(i)
    r=G@droot(p);o.append(I('dteeth',r,**F((.7,.5,.7),1.6,.2)))
    if zt: k=sc3(G);P=ap(r,V3(0,.60,-.37));o+=tab(P,P+r[:3,:3]@V3(.10*math.sin(t*9)*(.3+sway)+.02,-.17+.05*abs(sway),-.13-.03*math.sin(t*7)),.37*k)
    return o
def hang(Q,ang,t,**q):
    """the duck hangs with his beak on the point Q"""
    p=dict(hp=-.22,lean=-.30,yaw=.95,feet=1,wing=.5+.35*math.sin(t*30),ps=.6,gx=0,gy=.35);p.update(q);G=R(rotz(ang))@Sc(DS);b=beak(G,{**s.P0,'x':0,'z':0,**p});return dk(T(*(V3(*Q)-b))@G,t,sway=.8,**p)
# ---------------- the monster ----------------
PS=(.60,.46,.80)
def monster(G,t,ys=1.72,A_=0.,arms=((-1.9,2.5,1.2),(1.9,2.9,1.0)),yaw=0,lean=(0,0),sq=1.,gx=0,gy=0,ps=.5,es=1.,cross=0,brow=-.45,tong=0.,feet=1,rag=0.):
    f=F(PS,4.8,.4);k=sc3(G);r=G@R(roty(yaw));b=r@R(rotx(lean[0])@rotz(lean[1]))@Sc(1/math.sqrt(sq),sq,1/math.sqrt(sq));o=[zsuit('mon',b,ys,A_,4.8,sh=PS),I('mhorn',b,**F((.80,.56,.56),4.,.3)),I('mteeth',b,**F((.86,.8,.9),2.8,0,H_|NOSHADOW)),I('mtong',b@T(0,2.20+.03*math.sin(t*70)*tong,.84)@R(rotx(.25+.10*math.sin(t*50)*tong)),**F((.8,.5,.7),2.8,0,H_|NOSHADOW))]
    if cross and not rag: o.pop()
    for j,s_ in enumerate((-1,1)):
        o+=eye(b@T(s_*.43,3.74,.80)@R(roty(s_*.18)@rotx(-.20)),.37*es,gx-s_*cross,gy+s_*cross*.5,ps,0 if not rag else .45,s_*.2,(.69,.243,.886),PS,4.,ec=(1,.96,.62))
        if not rag: o.append(I('blob',b@T(s_*.45,3.74+.42*es,.95)@R(rotz(-s_*brow))@Sc(.36,.095,.12),(.24,.05,.32),(1,1,1),0,FL))
        if feet: o+=[I('mfoot',r@T(s_*.62,0,.12)@R(roty(s_*.18)),(.60,.20,.80),**f),I('claws',r@T(s_*.62,0,.12)@R(roty(s_*.18)),**F((.8,.7,.8),2.2,0))]
        h=V3(*arms[j]);q=V3(s_*1.06,1.98,.10);el=(q+h)/2+V3(s_*.40,-.25,.05);P=np.array([ap(b,p) for p in bez(q,el,h,16)]);o.append(tube(P,np.linspace(.32,.22,16)*k,md.PG,**F(PS,4.2,.35)))
        d=norm(P[-1]-P[-3]);w=norm(np.cross(d,V3(0,0,1))+V3(1e-6,0,0));Q=np.stack([w*s_*-1,d,np.cross(w*s_*-1,d)],1);H=T(*P[-1])@R(Q)@Sc(k*1.1);o+=[I('hand',H,tuple(md.PG/255.),**F(PS,4.2,.35)),I('hclaw',H,**F((.8,.7,.8),2.4,0))]
    return o,b
BELLY=lambda b,y:ap(b,V3(0,y,1.10-.10*abs(y-1.2)))
# ---------------- the bunny ----------------
COVER=((-.12,.52,.42),(.12,.44,.44));FACE=((-.20,1.0,.44),(.20,1.0,.44));DOWN=((-.50,.40,.10),(.50,.40,.10));UP=((-.55,1.35,.15),(.55,1.35,.15))
mx=lambda P,Q,u:tuple(tuple(mix(np.array(a,float),np.array(b,float),u)) for a,b in zip(P,Q))
def bunny(G,t,mouth='b_wav',arms=COVER,yaw=0,lean=(0,0),sq=1.,gx=0,gy=0,ps=.8,es=1.,blink=0,lid=0,brow=.35):
    f=F((.74,.70,.90),4.2,.3);k=sc3(G);b=G@R(roty(yaw)@rotx(lean[0])@rotz(lean[1]))@Sc(1/math.sqrt(sq),sq,1/math.sqrt(sq));o=[I('bun',b,**f),I('bnose',b,**F((.8,.6,.8),0,.3,FL,spec=.5)),I(mouth,b,line=0,flags=FL,rim=0)]
    if mouth!='b_wav': o.append(I('bteeth',b@T(0,.075 if mouth=='b_aah' else .035,.01),**F((.86,.84,.94),1.6,0,H_|NOSHADOW)))
    for j,s_ in enumerate((-1,1)):
        o+=eye(b@T(s_*.185,1.09,.315)@R(roty(s_*.25)@rotx(-.08)),.135*es,gx,gy,ps,lid,s_*-.3,(1,.97,.94),(.74,.70,.90),3.,blink);o.append(I('blob',b@T(s_*.19,1.09+.19*es,.34)@R(rotz(-s_*brow))@Sc(.085,.022,.03),(.45,.30,.45),(1,1,1),0,FL))
        h=V3(*arms[j]);q=V3(s_*.27,.60,.10);el=(q+h)/2+V3(s_*.16,-.06,.02);P=np.array([ap(b,p) for p in bez(q,el,h,12)]);o+=[tube(P,np.linspace(.085,.07,12)*k,md.BW,**f),I('blob',T(*P[-1])@Sc(.105*k),(1,.973,.94),**f)]
    return o
# ---------------- the hippo ----------------
def hippo(G,t,mouth='h_line',arms=((-.35,1.55,1.35),(.45,1.25,1.35)),yaw=0,lean=(0,0),sq=1.,gx=0,gy=0,ps=.8,es=1.,lid=0,blink=0,brow=.3):
    f=F((.74,.46,.66),4.8,.4);k=sc3(G);b=G@R(roty(yaw)@rotx(lean[0])@rotz(lean[1]))@Sc(1/math.sqrt(sq),sq,1/math.sqrt(sq));o=[I('hip',b,**f),I('hteeth',b,**F((.86,.84,.94),2.4,0)),I(mouth,b,line=0,flags=FL,rim=0),I('petal',b@T(0,3.98,.05)@R(rotx(-1.05))@Sc(.95),**F((.74,.72,.92),3.,0)),I('blob',b@T(0,4.05,.12)@Sc(.34,.22,.34),(1,.81,.2),**F((.9,.7,.6),3.,.3))]
    for j,s_ in enumerate((-1,1)):
        o+=eye(b@T(s_*.38,3.42,.66)@R(roty(s_*.22)@rotx(-.12)),.27*es,gx,gy,ps,lid,s_*-.25,(1,.557,.627),(.74,.46,.66),3.8,blink);o.append(I('blob',b@T(s_*.40,3.42+.37*es,.68)@R(rotz(-s_*brow))@Sc(.18,.05,.07),(.55,.14,.30),(1,1,1),0,FL))
        h=V3(*arms[j]);q=V3(s_*1.12,2.02,.20);el=(q+h)/2+V3(s_*.40,-.18,.12);P=np.array([ap(b,p) for p in bez(q,el,h,14)]);o+=[tube(P,np.linspace(.31,.25,14)*k,md.HG,**f),I('blob',T(*P[-1])@Sc(.34*k),(1,.557,.627),**f)]
    return o
# ---------------- flower, sun and moon ----------------
def flower(G,t,ys=.335,A_=0.,eyes=0.,sq=1.,look=(0,0),face=1,tb=1,tq=None):
    b=G@Sc(1/math.sqrt(sq),sq,1/math.sqrt(sq))@R(rotz(.05*math.sin(t*3)));c=b@T(0,1.15,0);k=sc3(G);f=F((.70,.68,.90),3.6,.2);o=[I('stem',b,**F((.58,.60,.76),3.2,.2)),I('petal',c@R(rotz(.04*math.sin(t*5))),**f),zsuit('flo',c,ys,A_,3.2,sh=(.90,.66,.60))]
    if face:
        for s_ in(-1,1): g=float(md.gap(.05,ys,.335,A_,.03));o+=eye(c@T(s_*(.17+max(0,g)),.06,.215),.072,look[0],look[1],.9,line=2.2)
    if eyes>0:
        for s_ in(-1,1): o+=eye(c@T(s_*.065,-.02,.10),.055*eyes,0,0,.35,line=1.5)
    P=ap(c,V3(0,ys,.27))
    if tb: o+=tab(P,ap(c,V3(.0,ys-.24,.34)) if tq is None else tq,.50*k)
    return o,P
SUN=V3(-3.3,13.2,-1.);SR=1.75
def sunny(G,t,ys=.90,A_=0.,mood='s_grin',gx=0,gy=0,ps=.9,moon=0,mg=(0,0),mlid=.4,mm='m_line',mps=.9,tq=None,tb=1,mblink=0):
    k=sc3(G);o=[];f=F((.90,.60,.62),4.6,.4);g=lambda y:float(max(0,md.gap(y,ys,.90,A_,.054)));o.append(zsuit('sun',G,ys,A_,4.6,sh=(.95,.64,.60)))
    for s_ in(-1,1): o+=eye(G@T(s_*(.34+g(.22)*.85),.22,.90-.3*g(.22)),.21,gx,gy,ps,line=3.8)
    if A_<.02: o.append(I(mood,G@T(0,0,.03),line=0,flags=FL,rim=0))
    if moon:
        m=G@T(0,0,.16*moon)@Sc(.90)
        o.append(I('moon',m,**F((.80,.80,.94),4.2,.2,emis=.35)));o.append(I('cap',m@Sc(.99),**F((.66,.66,.92),4.2,.3,emis=.2)));o.append(I(mm,m@T(0,0,.03),line=0,flags=FL,rim=0))
        for s_ in(-1,1): o+=eye(m@T(s_*.32,.16,.88),.215,mg[0],mg[1],mps,mlid,s_*-.15,(.96,.95,.86),(.8,.8,.94),3.8,mblink);o.append(I('blob',m@T(s_*.62,-.14,.76)@Sc(.13,.08,.05),(1,.70,.74),(1,1,1),0,FL))
    P=ap(G,V3(0,ys,math.sqrt(max(.02,1.03-ys*ys))+.03))
    if tb: o+=tab(P,ap(G,V3(.03,ys-.40,1.12)) if tq is None else tq,.62*k)
    return o,P
def scenery(t):
    o=[I('earth',T(),**F((.50,.58,.80),0,0,H_|NOINK))]
    for x,z,c in((3.1,-5.6,1.15),(-4.2,-7.5,1.1),(6.6,-8,1.2)): w=.02*math.sin(t*2+x);G=T(x,-.3-(x*x+z*z)/120.,z)@R(rotz(w))@Sc(c);o+=[I('trunk',G,**F((.62,.5,.72),3.4,.2)),I('crown',G,**F((.56,.62,.82),3.8,.3)),I('tzip',G,**F((.8,.55,.5),1.6,0))]+tab(ap(G,V3(0,3.72,.98)),ap(G,V3(.05,3.30,1.10)),.62*c)
    for x,z,c in((-2.6,-3.6,.9),(4.6,-2.6,1.),(.6,-6.5,1.1),(-6.,-3.,1.2)): o.append(I('bush',T(x,-(x*x+z*z)/120.,z)@Sc(c),**F((.56,.60,.82),3.4,.3)))
    return o
# ---------------- who does what ----------------
MX,MZ=1.20,-.55;f0=T(MX,0,MZ)@Sc(1.07);DX,DZ_=-.72,1.02;FL_=T(-1.95,0,-.35);SKX=.6;LX,LZ=.05,.9
def duel(t,tl,ys,A_):
    """first and last picture: the duck with the tab in his beak"""
    k=.5+.5*math.sin(tl*2*pi*5/1.5);b_=dict(yaw=-.50,lean=(.17+.03*math.sin(tl*41),.05),sq=1.02+.02*math.sin(tl*55));o,b=monster(f0,t,ys,A_,arms=((-1.95,2.55+.1*k,1.25),(1.75,3.1-.1*k,1.15)),gx=-.3,gy=-.75,ps=.42,es=1.1,tong=1,**b_);return o,b
def cast(t):
    o=scenery(t)
    gs=T(-2.95,4.55,-9.5)@Sc(1.12)
    if t<FLO or t>=HB:
        if t<FLO: o+=sunny(gs,t,gx=.3,gy=-.7)[0]
        else: o+=sunny(gs,t,gx=.3,gy=-.7,mood='s_grin')[0]
        o+=flower(FL_,t,look=(.6,.2))[0]
    if t<FLO:
        u=ei(seg(t,Z1,Z1+.13));ys=mix(1.72,.46,u);a=t-BUN;A_=.62*io(seg(t,Z1+.03,Z1+.17))
        if t<BUN:
            m,b=duel(t,t,ys,A_);o+=m;P=BELLY(b,ys);p=dict(yaw=1.18,hp=mix(-.10,.32,u)+.02*math.sin(t*30),lean=mix(-.06,.05,u),ps=.62,gx=.10,gy=.45,sq=1-.08*seg(t,Z1-.14,Z1)+.03*math.sin(t*47),wing=.25+.15*math.sin(t*33),blink=0);G=T(DX,0,DZ_)@R(rotz(.0))@Sc(DS);o+=tab(P,beak(G,p),.95)+dk(G,t,sway=1.,**p)
        else:
            sg=1-.58*io(seg(a,.10,.34))+.07*osc(a-.34,26,8);w=.0;m,b=monster(f0,t,.46,.62+.25*seg(a,.1,.3),arms=mx(((-1.95,2.55,1.25),(1.75,3.1,1.15)),((-2.3,.5,.9),(2.2,.55,.7)),io(seg(a,.05,.3))),yaw=-.50,lean=(.17-.35*io(seg(a,.1,.35)),.05+.06*osc(a,18,5)),sq=sg,cross=.55,ps=.8,es=1.05,rag=1 if a>.1 else 0,feet=0);o+=m
            h=eo(seg(a,0,.16));j=seg(a,.16,.42);X=V3(MX-.38,mix(.0,1.35,h)*(1-j)+.9*math.sin(pi*j)*.6*(j<1),MZ+mix(1.25,1.75,j));bl=int(.72<a<.79);o+=bunny(T(*X)@Sc(1.45)@Sc(.6+.4*h),t,'b_o' if a<.55 else 'b_wav',mx(UP,COVER,io(seg(a,.40,.52))),yaw=-.35,sq=1+.14*osc(a-.42,26,8),gx=-.5 if a>.5 else 0,gy=-.15,ps=.55 if a<.55 else .8,es=1.25-.12*seg(a,.5,.6),blink=bl,lean=(0,.05*math.sin(a*16)*(a>.5)))
            o+=puffs((MX,0,MZ+1.),t,BUN+.26,9,.34,1.5,.5,(.93,.86,1))
            q=io(seg(a,.05,.25));o+=dk(T(DX-.25*q,.25*math.sin(pi*seg(a,0,.25)),DZ_)@Sc(DS),t,yaw=1.18-.55*io(seg(a,.66,.86)),sq=1+.12*osc(a,24,6),open=.55*(1-io(seg(a,.5,.66))),hp=-.05,gx=.25 if a<.66 else -.1,gy=.1,ps=.55+.4*q,cheek=1,hr=.14*io(seg(a,.66,.86)),wing=.5*math.exp(-a*4))
        return o
    if t<BOOM:   # the flower
        a=t-FLO;G=T(-1.95,0,.2)@Sc(1.55);ys=mix(.30,-.24,ei(seg(t,ZF,ZF+.10)));A_=.19*io(seg(t,ZF+.02,ZF+.12))+.03*math.sin(t*60)*seg(t,BOOM-.16,BOOM);sq=1+.05*osc(t-ZF,30,7)+.10*seg(t,BOOM-.14,BOOM)
        u=io(seg(a,.0,.34));p=dict(yaw=-1.05,hp=mix(-.05,.0,u)+.25*seg(t,ZF,ZF+.1),lean=.05,gx=0,gy=.35 if t<ZF else .0,ps=.9 if t<EYES+.1 else .5,wing=.1+.3*(t>EYES+.1),hop=.14*abs(math.sin(pi*2*u))*(u<1),sq=1+.05*osc(t-EYES-.05,26,7),open=.0);dx=mix(1.9,.92,u)+.26*io(seg(t,EYES+.04,EYES+.16));Gd=T(-1.95+dx,0,.85)@Sc(DS);hold=a>.36 and t<EYES+.02;q=beak(Gd,p)
        fl,P=flower(G@T(.02*math.sin(t*80)*seg(t,BOOM-.3,BOOM),0,0),t,ys,A_,io(seg(t,EYES,EYES+.06)),sq,look=(.6,-.1),tq=q if hold else None);o+=fl+dk(Gd,t,sway=.5,**p);return o
    HX,HZ=-1.95,-.3
    if t<ZK+.25:   # up, sun, moon, down
        a=t-BOOM
        if t<GRAB:
            g=eo(seg(a,0,.16));o+=hippo(T(HX,0,HZ)@Sc(mix(.25,1.12,g)*(1+.10*osc(a-.1,26,7))),t,'h_o',arms=((-2.0,3.3,.6),(2.0,3.3,.6)),sq=1+.22*osc(a,22,6),gy=.8,ps=.4,es=1.25);o+=puffs((HX,0,HZ+.6),t,BOOM,14,.55,2.8,.6,(1,.92,.96));o+=[I('blob',T(HX+math.cos(i*2.1)*5*a,1.5+4.5*a*abs(math.sin(i*1.3))-5*a*a,HZ+1+math.sin(i*2.1)*2*a)@R(rotz(i+a*9))@Sc(.16,.34,.05),**F((.74,.72,.92),2.6,0)) for i in range(10)]
            G=T(*dpos(t))@R(rotz(-a*9.5*(1-seg(a,.45,.78)**2*0)))@T(0,-.8,0)@Sc(DS);o+=dk(G,t,yaw=.5,open=.9,wing=1.+.4*math.sin(t*50),ps=.5,sq=1.1,wx=.2)
        Gs=T(*SUN)@R(rotz(.05*math.sin(t*3)+.10*osc(t-GRAB,16,4)))@Sc(SR)
        if t<GRAB: o+=sunny(Gs,t,gx=.1,gy=-.8 if a<.4 else -.6,mood='s_grin' if a<.30 else 's_o',ps=.9 if a<.3 else .6)[0]
        elif t<SNAP:
            ys=sunys(t);A_=.72*io(seg(t,ZS+.06,MOON+.04))+.06*osc(t-MOON,20,6);P0=ap(Gs,V3(0,ys,math.sqrt(max(.02,1.03-ys*ys))+.03));Q=P0+V3(.10*math.sin((t-GRAB)*9)*math.exp(-(t-GRAB)*1.2),-.95,.55);b=t-MOON;dn=b>.52
            o+=sunny(Gs,t,ys,A_,'s_o',gx=.0,gy=.5 if t<GRAB+.12 else -.9,ps=.55,moon=io(seg(t,ZS+.06,MOON+.1)),mg=(0,.0 if b<.36 else -.95),mlid=.55-.25*io(seg(b,.30,.36)) if b<.44 else 0,mm='m_line' if b<.44 else 's_o',mps=.95 if b<.44 else .5,tq=Q,mblink=int(.20<b<.28))[0];o+=hang(Q,.35*math.sin((t-GRAB)*9)*math.exp(-(t-GRAB)*1.6),t,gy=.5)
        else:
            o+=sunny(Gs,t,-.84,.72,'s_o',gy=-.9,ps=.5,moon=1,mg=(.5,-.95),mlid=0,mm='s_o',mps=.55,tb=0)[0]
            if t<GR2: b=t-SNAP;o+=dk(T(*dpos(t))@R(rotz(-.5-b*3))@T(0,-.8,0)@Sc(DS),t,yaw=.5,open=.95,wing=1.1+.4*math.sin(t*50),ps=.4,sq=1.12);B=dpos(t)+V3(.9+b,.6,.3);o+=tab(B,B+V3(.3*math.sin(b*20),.3*math.cos(b*20),.3),1.05)
        if t>=GR2: o+=rip(t)
        return o
    if t<LAND+.0:
        o+=rip(t);Gs=T(*SUN)@Sc(SR);w=t>HOLE-.1;o+=sunny(Gs,t,-.84,.72,'s_o',gx=.9,gy=-.2,ps=.5,moon=1,mg=(.95,-.1),mlid=0 if not GIA<t<AAH+.2 else .0,mm='s_o',mps=.55,tb=0)[0]
        o+=hippo(T(HX-.3,0,HZ),t,'h_o',gx=.6,gy=.9,ps=.45,es=1.2,yaw=.2);o+=bunny(T(2.9,0,.4)@Sc(1.45),t,'b_aah' if t>EYE else 'b_o',FACE if t>AAH else COVER,yaw=-.2,gx=-.4,gy=.9,ps=.5,es=1.3);return o
    if t<ROAR: return o+group(t)
    return o+hide(t)
def sunys(t): return mix(mix(.90,.80,eo(seg(t,GRAB,GRAB+.1))),-.84,io(seg(t,ZS,MOON))**1.3)
def dpos(t):
    if t<GRAB: u=seg(t,BOOM,GRAB);return V3(mix(-1.5,SUN[0]+.1,u),mix(1.5,SUN[1]+.2,1-(1-u)**2.0),1.2)
    u=seg(t,SNAP,GR2);return V3(mix(SUN[0],SKX,u),mix(SUN[1]-4.2,SUN[1]-6.2,0)-2.6*u*u,1.2)
RTOP=14.0
def ripy(t):
    """the slider of the sky, in the plane of the duck"""
    return mix(SUN[1]-6.6-.25*eo(seg(t,GR2,GR2+.1)),1.9,io(seg(t,ZK,HOLE)))
def rip(t):
    if t>=GUP+.1 or t>SHUTS+.22:
        u=seg(t,SHUTS+.22,LAND);return dk(T(SKX-.3*u,1.9*(1-u*u),1.2)@R(rotz(-6.28*u))@Sc(DS),t,yaw=.5,open=.9,wing=1+.4*math.sin(t*50),ps=.4)
    y=ripy(t);P=V3(SKX,y+.75,1.0);Q=P+V3(.12*math.sin(t*10),-.75,.3);return tab(P,Q,1.25)+hang(Q,.30*math.sin((t-GR2)*9)*math.exp(-(t-GR2)*.8),t,gy=.45,ps=.35 if t>HOLE else .6)
def group(t):
    o=sunny(T(-2.5,6.3,-8.5)@Sc(1.15),t,-.84,.72,'s_o',moon=1,mg=(.6,-.9),mlid=.2,mm='m_line',tb=0,gy=-.9)[0]
    a=t-LAND
    o+=hippo(T(2.15,0,-1.5) if t<PAW else T(1.75,0,-3.2)@Sc(.72),t,'h_line' if t<DARK else 'h_o',yaw=-.28,gx=-.55,gy=-.75,ps=.75 if t<DARK else .4,es=1.05+.2*(t>DARK),lean=(.07,.02*math.sin(t*5)))
    G0=T(LX,0,LZ)
    if t<PAW:
        st_=eo(seg(a,0,.05));o+=puffs((LX,0,LZ),t,LAND,8,.32,1.3,.45);lk=io(seg(a,.40,.56));o+=dk(G0@Sc(DS),t,sway=1.1*(1+math.exp(-a*2)),yaw=mix(.25,1.25,io(seg(a,.16,.34))),sq=1-.45*math.exp(-a*9)+.1*osc(a-.1,24,7),hy=-.15+.5*lk*math.sin(a*14)*0,ps=.9-.2*lk,gx=mix(.1,-.55,lk),gy=.1,open=0,lean=.0,hr=.06*math.sin(a*6))
        o+=bunny(T(-1.55,0,.75)@Sc(1.5),t,'b_wav' if a<.34 else 'b_o',COVER if a<.34 else mx(COVER,((-.1,.5,.42),(.55,.75,.40)),io(seg(a,.34,.46))),yaw=.62,gx=.55,gy=-.15 if a>.25 else .1,ps=.8,es=1.08+.12*(a>.34));return o
    # behind him, close
    b=t-PAW;yw=pi+.42;no=seg(b,.22,.34)*(1-seg(b,.58,.66))
    if t<ZD-.02:
        p=dict(yaw=yw,hy=.42*math.sin(b*30)*no,hr=.10*math.sin(b*30)*no,ps=.55,sq=1+.03*math.sin(t*40)*no,lean=.03,wing=.12,gx=-.3,gy=-.1);G=G0@Sc(DS);r=G@droot({**s.P0,'x':0,'z':0,**p});o+=[i for i in dk(G,t,zt=0,**p)];P=ap(r,V3(0,.86,-.215));Q=P+V3(-.24,-.22,.34)*mix(.6,1,io(seg(b,.1,.3)));o+=tab(P,Q,.40*DS)
        B=T(-1.16,0,1.55)@Sc(1.3);o+=bunny(B,t,'b_grin',(( -.3,.5,.3),tuple(ap(np.linalg.inv(B@R(roty(1.15))),mix(V3(-.75,.5,2.0),Q,io(seg(b,.02,.22)))))),yaw=1.15,gx=.6,gy=.1,ps=1.,es=1.05)
    else:
        u=ei(seg(t,ZD-.02,ZD+.11));A_=.125*io(seg(t,ZD+.03,ZD+.16))+.012*math.sin(t*70)*seg(t,ROAR-.2,ROAR);ys=mix(.90,.55,u);sh=.012*math.sin(t*90)*seg(t,ROAR-.25,ROAR);G=G0@T(sh,0,0)@R(roty(yw))@Sc(DS*(1+.12*ei(seg(t,ROAR-.14,ROAR))))
        o.append(zsuit('dkz',G,ys,A_,4.4,sh=s.YS));o+=[I('foot',G@T(q*.118,0,.03),**F((.93,.72,.64),3.,.2)) for q in(-1,1)]+[I('wing',G@T(q*.262,.425,.015)@R(rotz(q*(.10+.3*seg(t,ZD,ZD+.1)))@roty(-q*.1)@rotx(.25)),**F(s.YS,3.6,.4)) for q in(-1,1)]
        e=seg(t,DARK,DARK+.05)
        if e>0:
            for s_ in(-1,1): o+=eye(G@T(s_*.052,.755,-.10)@R(roty(pi)),.046*e,0,.0,.45,ec=(1.4,1.25,.25),line=1.6,lid=.34,lidr=s_*-.45,lc=(.3,.05,.4),ls=(1,1,1))
        P=ap(G,V3(0,ys,-.36));o+=tab(P,P+V3(0,-.24,.12),.40*DS);B=T(-1.16-.12*seg(t,DARK+.06,DARK+.2),0,1.55)@Sc(1.3);o+=bunny(B,t,'b_grin' if t<DARK+.04 else 'b_o',mx(((-.3,.5,.3),(.45,.45,.45)),FACE,io(seg(t,DARK+.06,DARK+.18))),yaw=1.15,gx=.6,gy=.05,ps=1. if t<DARK+.04 else .4,es=1.05+.2*(t>DARK+.04))
    return o
SKIN=V3(DX,0,DZ_)
def skin(t):
    """the empty duck comes down and lies there"""
    u=seg(t,ROAR,ROAR+.55);p=mix(V3(LX,1.5,LZ),SKIN,u)+V3(0,3.0*math.sin(pi*u),.3*(1-u));q=dict(yaw=.7,sq=mix(.8,.34,io(seg(t,ROAR+.2,ROAR+.6)))+.04*osc(t-ROAR-.55,30,8),open=.25,ps=.8,wing=.5,lean=.0,gx=.3,gy=.4,blink=0);return dk(T(*p)@R(rotz(9.42*(1-u)))@Sc(DS),t,**q)
def hide(t):
    a=t-ROAR;k=math.sin(t*37)
    if t<HM:
        g=eo(seg(a,0,.13));o,b=monster(T(mix(LX,MX-.35,io(seg(a,.0,.3))),0,MZ+.2)@Sc(mix(.30,1.2,g)*(1+.07*osc(a-.1,24,6))),t,arms=((-2.05,2.45+.1*k,1.1),(2.15,3.5-.1*k,1.0)),lean=(-.06+.05*math.sin(t*31),.04*k),sq=1.06+.16*osc(a,22,5)+.02*math.sin(t*55),gx=-.35 if a>.3 else 0,gy=-.3,ps=.40,es=1.15,tong=1)
        o+=skin(t)+puffs((LX,0,LZ),t,ROAR,16,.55,3.,.6,(.93,.86,1));o+=sunny(T(-2.5,6.3,-8.5)@Sc(1.15),t,-.84,.72,'s_o',moon=1,mg=(.6,-.9),mlid=0,mm='s_o',mps=.45,tb=0,gy=-.9)[0]
        v=ei(seg(a,.10,.55));o+=bunny(T(-1.45-.25*v,.3*abs(math.sin(a*24)),1.45)@Sc(1.45),t,'b_aah',UP,yaw=.5,gx=.5,gy=.5,ps=.35,es=1.4,lean=(-.15,0));return o
    if t<HF: u=io(seg(t,HM+.04,HM+.24));Gs=T(*SUN)@R(rotz(.06*osc(t-HM-.24,30,8)))@Sc(SR*(1+.05*osc(t-HM-.24,26,8)));return sunny(Gs,t,mix(-.84,.90,u),.72*(1-u)**.7,'s_grin',gx=.2,gy=-.8,ps=.6 if u<1 else .8,moon=1-u if u<.97 else 0,mg=(.3,-.8),mlid=0,mm='s_o',mps=.45)[0]
    if t<HB:
        u=ei(seg(t,HF+.02,HF+.15));G=T(-1.95,0,.2)@Sc(1.3);o=[];v=seg(t,HF+.13,HF+.24)
        if u<1: o+=hippo(T(-1.95,mix(1.9,1.75,u)+.5*math.sin(pi*u),.4)@R(rotz(6.28*u))@Sc(1.05*(1-u)+.06)@T(0,-1.9,0),t,'h_o',arms=((-1.6,4.,.6),(1.6,4.,.6)),gy=.6,ps=.4,es=1.3,sq=1+.25*u)
        o+=flower(G,t,mix(-.24,.30,io(v)),.19*(1-v),0,1+.16*osc(t-HF-.15,30,7),look=(.7,.2),tb=v>.5)[0]+puffs((-1.95,.9,.4),t,HF+.12,8,.28,1.1,.4);return o
    # the bunny gets into the duck
    tl=t-TEND;o,b=duel(t,tl,1.72,0.) if t>=BACK else monster(f0,t,1.72,0.,arms=((-1.95,3.2+.1*k,1.0),(1.9,3.3,1.0)),yaw=mix(.25,-.50,io(seg(t,INN,BACK))),lean=(mix(-.02,.17,io(seg(t,INN+.1,BACK))),.05),gx=mix(.7,-.3,io(seg(t,INN,INN+.15))),gy=-.3,ps=.42,es=1.1,tong=1)
    if t<INN:
        u=seg(t,HB+.03,INN);y=1.5*math.sin(pi*u**.9);o+=dk(T(*SKIN)@Sc(DS),t,yaw=.9,sq=.34,open=.3,ps=.8,gx=.3,gy=.4,wing=.5);v=io(u);o+=bunny(T(mix(-2.1,DX-.1,v),mix(1.25,.35,u)+y,DZ_+.1)@R(rotz(-2.9*io(seg(u,.15,.75))))@Sc(1.35*(1-.72*ei(seg(u,.55,1))))@T(0,-.95,0),t,'b_aah',UP,yaw=.5,gx=.3,gy=.1,ps=.35,es=1.35)
    else:
        a=t-INN;q=eo(seg(a,0,.12));w=io(seg(t,BACK,BACK+.2));z=io(seg(t,TEND-.26,TEND-.06));p=dict(yaw=mix(.9,1.18,w),hp=-.10*w+.02*math.sin(t*30)*z,lean=-.06*w,sq=mix(.34,1,q)*(1+.20*osc(a-.10,26,6))-.0,ps=mix(.9,.62,w),gx=mix(0,.10,w),gy=mix(.1,.45,w),open=.5*math.exp(-a*9),wing=.25+.15*math.sin(t*33)*w+.5*math.exp(-a*6),blink=int(EARS-.12<t<EARS-.05),hr=.12*math.sin(a*20)*math.exp(-a*3));G=T(DX+mix(-.25,0,w),0,DZ_)@Sc(DS);o+=dk(G,t,sway=1.,**p)
        P=BELLY(b,1.72)
        if t>=BACK: o+=tab(P,mix(P+V3(.1*math.sin(t*12),-.62,.16),beak(G,p),z),.95)
        e=1-io(seg(t,EARS,EARS+.07))
        if e>0:   # he is still wearing his own ears
            H=G@droot({**s.P0,'x':0,'z':0,**p})
            for s_ in(-1,1):
                wg=.10*math.sin(t*24+s_);P_=np.array([ap(H,V3(s_*(.08+.10*v*v*0)+s_*.05*v+wg*v*v*.5,.90+.62*v*e*q,.02)) for v in np.linspace(0,1,10)]);o+=[tube(P_,np.array([.085,.095,.10,.10,.10,.098,.09,.08,.065,.03])*DS,md.BW,**F((.74,.70,.90),3.8,.3)),tube(P_[2:9]+V3(.03,0,.075*DS),np.array([.02,.045,.05,.05,.048,.04,.02])*DS,md.BP,**F((.74,.70,.90),0,.0,H_|NOINK|NOSHADOW))]
    if t<BACK: o+=tab(BELLY(b,1.72),BELLY(b,1.72)+V3(.1*math.sin(t*12),-.62,.16),.95)
    return o
# ---------------- camera: x, y, z, width of the picture, pitch, yaw ----------------
FOV=.42;VIEW=[0]*6;A_=(.10,2.62,0,4.45,.08,0)
def cam(t):
    k=lambda *q:keys(t,*q)
    if t<FLO: return k((0,A_),(Z1-.05,(.10,2.45,0,4.25,.09,0)),(Z1+.05,(.20,2.3,0,4.2,.09,0)),(BUN,(.2,2.2,0,4.3,.09,0)),(BUN+.34,(.05,2.0,0,3.9,.08,0)),(FLO,(.0,1.9,0,3.6,.08,0)))
    if t<BOOM: return k((FLO,(-1.25,1.85,0,3.6,.07,0)),(ZF-.05,(-1.40,1.65,0,3.0,.07,0)),(ZF+.10,(-1.55,1.60,0,2.6,.07,0)),(BOOM,(-1.70,1.70,0,2.05,.06,0)))
    if t<GR2:
        if t<GRAB: d=dpos(t);u=seg(t,BOOM+.16,BOOM+.34);a=V3(-1.6,3.2,0);q=mix(a,V3(d[0],d[1]+.3,0),io(u));e=io(seg(t,GRAB-.25,GRAB));return np.array([mix(q[0],SUN[0]+.15,e),mix(q[1],SUN[1]-.55,e),0,mix(6.6,5.0,seg(t,BOOM+.2,GRAB)),.06*(1-u),0])
        if t<SNAP: return k((GRAB,(SUN[0]+.15,SUN[1]-.55,0,5.0,0,0)),(ZS,(SUN[0]+.1,SUN[1]-.70,0,4.7,0,0)),(MOON,(SUN[0],SUN[1]-1.15,0,5.1,0,0)),(SNAP,(SUN[0],SUN[1]-1.0,0,4.7,0,0)))
        d=dpos(t);e=io(seg(t,SNAP,SNAP+.16));return np.array([mix(SUN[0],mix(d[0],SKX,seg(t,SNAP,GR2)),e),mix(SUN[1]-1.0,d[1]+.2,e),0,4.9,0,0])
    if t<LAND: y=ripy(t)-.6;return k((GR2,(SKX,y,0,4.9,0,0)),(ZK,(SKX,y,0,4.5,0,0)),(HOLE,(mix(SKX,-.1,.6),7.4,0,10.4,.0,0)),(EYE,(-.1,7.4,0,9.9,0,0)),(EYE+.10,(.1,7.6,0,9.0,0,0)),(GIA,(.1,7.6,0,8.6,0,0)),(GIA+.12,(-.1,7.5,0,10.6,0,0)),(AAH,(-.1,7.5,0,10.6,0,0)),(AAH+.1,(-.05,7.7,0,9.9,0,0)),(SHUTS+.1,(-.1,7.2,0,10.2,0,0)),(LAND,(.1,2.75,0,5.4,.08,0)))
    if t<ROAR:
        if t<PAW: return k((LAND,(.1,2.75,0,5.4,.08,0)),(LAND+.34,(.05,2.6,0,5.0,.08,0)),(PAW,(-.05,2.2,0,4.2,.08,0)))
        return k((PAW,(-.45,1.62,LZ,3.0,.08,0)),(ZD-.05,(-.40,1.56,LZ,2.8,.08,0)),(ZD+.14,(-.30,1.45,LZ,2.5,.06,0)),(DARK+.14,(-.24,1.38,LZ,2.3,.06,0)),(ROAR,(.03,1.16,LZ,1.15,.05,0)))
    if t<HM: return k((ROAR,(.15,2.9,0,5.6,.07,0)),(ROAR+.14,(.1,3.4,0,5.9,.05,0)),(HM,(.15,3.2,0,5.1,.05,0)))
    if t<HF: return k((HM,(SUN[0],SUN[1],0,4.9,0,0)),(HF,(SUN[0],SUN[1],0,4.6,0,0)))
    if t<HB: return k((HF,(-1.9,2.5,0,4.3,.07,0)),(HF+.16,(-1.9,1.8,0,3.2,.07,0)),(HB,(-1.9,1.6,0,2.9,.07,0)))
    return k((HB,(-.1,2.6,0,4.7,.08,0)),(INN,(-.2,2.3,0,4.2,.08,0)),(BACK-.06,(-.25,2.1,0,3.9,.08,0)),(TEND-.30,(.05,2.66,0,4.75,.09,0)),(TEND,A_))
SHK=((BUN,26,9),(BOOM,120,5),(GRAB,46,8),(MOON,20,9),(SNAP,20,10),(GR2,36,9),(HOLE,40,8),(GIA,24,8),(LAND,60,8),(ROAR,150,4),(HM+.24,24,10),(HF+.15,26,9),(INN,20,10))
def shk(t):
    v=np.zeros(2)
    for h,a,d in SHK:
        if 0<=t-h<1.2: v+=a*math.exp(-(t-h)*d)*np.array([.5*math.sin((t-h)*83+1),math.cos((t-h)*71)])
    r=11*(1-seg(t,Z1+.1,BUN-.05))*(t<BUN)+11*(t>HB)*mix(.5,1,seg(t,BACK,TEND))+8*win(t,ZK,HOLE,.1)+16*win(t,AAH,SHUTS,.04,.1)+10*ei(seg(t,BOOM-.35,BOOM))*(t<BOOM)+12*ei(seg(t,DARK,ROAR))*(t<ROAR)+18*win(t,ROAR,HM,.01,.3);return v+r*np.array([math.sin(t*2*pi*16),math.cos(t*2*pi*14)])
def setup(t):
    x,y,z,ww,p,yw=cam(t);VIEW[:]=[x,y,z,ww,p,yw];LK[0]=min(1.25,max(.42,(4.4/ww)**.75));h=ww*16/9;ro=.03*math.sin(t*23)*win(t,AAH,SHUTS,.05,.1)+.03*math.sin(t*27)*win(t,ROAR,HM,.01,.3)
    f=s.cam_frame([0,0,0],h/2/math.tan(FOV/2),p,yw,FOV,46,ext=max(4.6,min(h*.60,15)),light=(-.45,.90,.62),shake=shk(t),roll=ro);f.R=1e-4;return f,V3(x,y,z),ro
# ---------------- the sky: one quilt, 30 x 36 units, 12 units behind everybody ----------------
SX0,SY0,SX1,SY1,PPU=-15.,-5.,15.,32.,56;SKZ=-12.
def quilt(night):
    k=('q',night)
    if k not in _c:
        W=int((SX1-SX0)*PPU);H=int((SY1-SY0)*PPU);Y,X=np.mgrid[0:H,0:W].astype(np.float32);wx=SX0+X/PPU;wy=SY1-Y/PPU;u=np.clip((wy+2)/26,0,1)[...,None]
        a,b,c=[np.array(q,np.float32) for q in(((255,214,190),(104,200,255),(36,120,240)) if not night else ((120,90,190),(44,44,130),(16,14,66)))];im=np.where(u<.35,a+(b-a)*(u/.35),b+(c-b)*((u-.35)/.65));P=1.9;d1=((wx+wy)/P)%1;d2=((wx-wy)/P)%1;e=np.minimum(np.minimum(d1,1-d1),np.minimum(d2,1-d2));im=im*(1+.10*np.clip(e*3.2,0,1)[...,None]-.07)
        al=np.where(np.minimum(d1,1-d1)<np.minimum(d2,1-d2),d2,d1);im=np.where((e<.016)[...,None],im*.86,im);im=np.where(((e<.0135)&((al*9)%1<.55))[...,None],im*.3+np.array((255,255,255) if not night else (150,160,255),np.float32)*.7,im);im=np.ascontiguousarray(np.clip(im,0,255).astype(np.uint8));g=np.random.default_rng(7)
        def cloud(x,y,r):
            C=[(x+(i-2)*r*.62,y+(.12 if i%2 else 0)*r+(.30*r if i==2 else 0),r*(.62,.80,1.,.78,.60)[i]*.72) for i in range(5)];px=lambda a,b:(int((a-SX0)*PPU),int((SY1-b)*PPU));m=np.zeros((H,W),np.uint8)
            for a_,b_,q in C: cv2.circle(m,px(a_,b_),int(q*PPU),255,-1,cv2.LINE_AA)
            cv2.rectangle(m,px(C[0][0],y),px(C[-1][0],y-r*.45),255,-1);sh=cv2.GaussianBlur(np.roll(m,(9,7),(0,1)),(0,0),7).astype(np.float32)[...,None]/255*.28;im[:]=np.clip(im*(1-sh),0,255);A=m.astype(np.float32)[...,None]/255;co=np.array((255,255,255) if not night else (104,104,190),np.float32);im[:]=np.clip(im*(1-A)+co*A,0,255);cn,_=cv2.findContours(cv2.erode(m,np.ones((13,13),np.uint8)),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE);c_=cn[0][:,0]
            for i in range(0,len(c_)-12,26): cv2.polylines(im,[c_[i:i+14]],False,(150,190,240) if not night else (190,190,255),4,cv2.LINE_AA)
        for x,y,r in((-5.4,6.2,1.5),(5.6,8.6,1.7),(-7.8,13.5,1.9),(6.2,15.5,1.8),(-3.2,20.5,1.8),(4.8,22,2.),(-9,24,2),(2.8,4.2,1.1)): cloud(x,y,r)
        if night:
            for _ in range(60): a_=np.array([g.uniform(0,W),g.uniform(0,H*.8)]);r=g.uniform(5,13);cv2.fillPoly(im,[np.int32([(a_[0]+(r if i%2==0 else r*.42)*math.sin(i*pi/5),a_[1]-(r if i%2==0 else r*.42)*math.cos(i*pi/5)) for i in range(10)])],(255,236,150),cv2.LINE_AA)
        _c[k]=im
    return _c[k]
def nt(t): return io(seg(t,MOON-.10,MOON+.06))*(1-io(seg(t,HM+.14,HM+.26)))
def holew(t):
    """half width of the hole in the sky, its slider and its top (sky units)"""
    o=.18+.62*seg(t,ZK,HOLE);o=mix(o,2.15,eo(seg(t,EYE-.02,EYE+.12)));o=mix(o,3.9,eo(seg(t,GIA-.02,GIA+.12)));return o*(1-io(seg(t,SHUTS,SHUTS+.14)))
def giant(t,sc,ox,oy,W,H):
    """what is behind the sky. sc: pixels per sky unit"""
    close=t<GIA;U=3.0 if close else 1.62;a=t-GIA;tg=[0,3.35,0] if close else [0,2.9,0];w=W/(sc*U);h=w*16/9;LK[0]=1.;f=s.cam_frame(tg,h/2/math.tan(.21),0,0,.42,46,ext=9,light=(-.45,.9,.62));f.R=1e-4;f.cx=ox;f.cy=oy+(-.0 if close else 0)
    b=t-EYE;f_=F((.80,.56,.58),5.,.4);sh=.05*math.sin(t*88)*(AAH<t<SHUTS);G=T(sh,0,0)@Sc(1/math.sqrt(1+.06*osc(t-AAH,20,5)),1+.06*osc(t-AAH,20,5),1);o=[I('gia',G,**f_)];e=G@T(0,3.35,1.52);r=1.22*(1+.12*(t>AAH));wake=io(seg(b,0,.10))
    if b>=0 or 1: o.append(I('ball',e@Sc(r,r*mix(.02,1.06,wake),r*.5),shade=(.84,.84,.97),line=5,flags=H_|NOSHADOW,rim=0))
    gx,gy=(mix(.0,-.25,seg(b,.14,.2))+.55*(win(b,.16,.26,.04)-win(b,.30,.40,.04)),-.35*io(seg(b,.40,.48))) if close else (0,-.62 if a<.22 else .0);z=.50*r
    if wake>.3:
        ps=mix(1.,.55,io(seg(b,.42,.50))) if close else (.8 if t<AAH else .38);q=e@T(gx*r*.5,gy*r*.5,z+.02);o+=[I('iris',q@Sc(.62*r*wake),line=0,flags=FL),I('ball',q@T(0,0,.02)@Sc(.36*r*ps,.40*r*ps,.02),(.08,.05,.12),(1,1,1),0,FL),I('ball',q@T(-.20*r,.24*r,.05)@Sc(.13*r,.14*r,.02),line=0,flags=FL)]
    if not close: o.append(I('g_o' if t<AAH else 'g_aah',G@T(0,-.25 if t>AAH else -.15,.02),line=0,flags=FL,rim=0))
    for i in range(5): x=(i-2)*.72;o.append(I('curl',G@T(x,5.15-.16*(i-2)**2,.35)@R(rotz(pi/2-(i-2)*.22))@Sc(.60),**F((.80,.56,.76),3.6,.3)))
    def arm(P,Q,el): P=np.array(P,float);Q=np.array(Q,float);c=bez(P,np.array(el,float),Q,16);d=norm(c[-1]-c[-3]);w=norm(np.cross(d,V3(0,0,1))+1e-6);s_=np.sign(Q[0]) or 1;return [tube(c,np.linspace(.62,.44,16),md.OG,**f_),I('hand',T(*Q)@R(np.stack([w*-s_,d,np.cross(w*-s_,d)],1))@Sc(2.0),tuple(md.OG/255.),**f_)]
    hands=[]
    if not close and t<SHUTS: u=io(seg(t,AAH-.02,AAH+.14));
    if not close and t<SHUTS: o+=arm((-2.5,.6,.8),mix(V3(-3.2,-1.2,1.5),V3(-.45,-.25,2.3),u),(-3.1,-.6,1.9))+arm((2.5,.6,.8),mix(V3(3.2,-1.2,1.5),V3(.50,.25,2.5),u),(3.1,-.3,1.9))
    im,he=s.render(f,o);h_=he.astype(np.float32)[...,None]/255;bg=np.array([24,8,40],np.float32)
    if not close: bg=np.array([255,232,120],np.float32)
    im=im.astype(np.float32);dk_=1. if not close else mix(0,1,io(seg(b,0,.08)));return bg*(1-h_)*(dk_ if close else 1)+im*h_*dk_+(1-dk_)*np.array([14,4,26],np.float32)
def sky(t,f,pj,W,H):
    a=pj(V3(0,0,SKZ));b=pj(V3(0,10,SKZ));c=pj(V3(10,0,SKZ));M_=np.float32([[(c[0]-a[0])/10/PPU,-(b[0]-a[0])/10/PPU,0],[(c[1]-a[1])/10/PPU,-(b[1]-a[1])/10/PPU,0]]);M_[:,2]=a-M_[:,:2]@np.float32([-SX0*PPU,SY1*PPU]);n=nt(t);g=lambda q:cv2.warpAffine(quilt(q),M_,(W,H),flags=cv2.INTER_LINEAR if M_[0,0]>.6 else cv2.INTER_AREA,borderMode=cv2.BORDER_REPLICATE).astype(np.float32);im=g(0) if n<=0 else g(1) if n>=1 else g(0)*(1-n)+g(1)*n
    # the zipper of the sky
    sc=math.hypot(*(c-a))/10;Zx=pj(V3(SKX,0,SKZ))[0];k=pj(V3(SKX,0,0))[0]
    if GR2-.0<=t<LAND: Zx=pj(V3(SKX,ripy(t),1.))[0]
    Y_=lambda Y:pj(V3(SKX,Y,SKZ))[1];Yt=lambda y:SY0+(pj(V3(SKX,SY0,SKZ))[1]-y)/sc;yt_=Yt(pj(V3(SKX,RTOP,1.))[1]) if GR2<=t<LAND else 0
    if GR2<=t<LAND: sl=Yt(pj(V3(SKX,ripy(t)+.75,1.))[1]);tp=16.4 if t>ZK else sl;sl=mix(sl,tp,io(seg(t,SHUTS+.10,GUP+.08)))
    else: sl=tp=99.
    wd=holew(t) if ZK<=t<GUP+.1 else 0.;ys=Yt(np.arange(H,dtype=np.float32));L_=max(.05,tp-sl);v=np.clip((ys-sl)/L_,0,1);hw=wd*np.sin(pi*v)**.62*(ys>sl)*(ys<tp)*sc
    X=np.arange(W,dtype=np.float32)[None];D=np.abs(X-Zx);hw_=hw[:,None];op=(hw_>.5)
    if wd>0:
        fo=np.clip((D-hw_)/(1.5*sc),0,1);im=im*(1-.30*((1-fo)**2*op*(D>hw_))[...,None]);hem=np.clip(.17*sc-np.abs(D-hw_-.10*sc)+.5,0,1)*op;im=im*(1-hem[...,None])+np.array([96,44,120],np.float32)*hem[...,None];m=(np.clip(hw_-D+.5,0,1)*op)[...,None]
        gi=giant(t,sc,Zx,Y_(9.6 if t<GIA else 8.7),W,H) if t>=EYE else np.full((H,W,3),(14,4,26),np.float32);sd=np.clip((hw_-D)/(.55*sc),0,1)[...,None];gi=gi*(.45+.55*sd);im=im*(1-m)+gi*m;VIEW_l=min(1.25,max(.42,(4.4/VIEW[3])**.75));LK[0]=VIEW_l
    im=np.ascontiguousarray(np.clip(im,0,255).astype(np.uint8));q=.30;lo=int(-2/q);hi=int(17.5/q)
    if t<GR2-.0 and t>=GRAB-5: tp=sl=17.5
    tape=.15*sc
    y1=int(Y_(min(sl,17.)));y0=int(Y_(-4))
    if y1<H and y0>0: cv2.rectangle(im,(int(Zx-tape),max(-9,y1)),(int(Zx+tape),min(H+9,y0)),(96,44,120),-1)
    for i in range(lo,hi):
        Y=i*q;yy=Y_(Y)
        if not -40<yy<H+40: continue
        h=float(np.interp(yy,np.arange(H),hw));d_=(-1 if i%2 else 1);r=.10*sc;x=Zx+d_*((h+.02*sc) if h>1 else .055*sc);cv2.rectangle(im,(int((x-r)*16),int((yy-r*.62)*16)),(int((x+r)*16),int((yy+r*.62)*16)),(70,30,60),-1,cv2.LINE_AA,4);r*=.78;cv2.rectangle(im,(int((x-r)*16),int((yy-r*.55)*16)),(int((x+r)*16),int((yy+r*.55)*16)),(255,206,70),-1,cv2.LINE_AA,4)
    return im.astype(np.float32)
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
def moonpos(t):
    if MOON-.2<t<LAND or HM<=t<HF: return SUN,SR*.95
    if LAND<=t<HM: return V3(-2.5,6.3,-8.5),1.15*.95
def base(t):
    f,c,ro=setup(t);H,W=s.GH,s.GW;_tn[0]=0;VIEW0=LK[0];pj=lambda P:(lambda q:np.array([f.cx+f.focal*q@np.array(f.r[:])/(q@np.array(f.f[:])),f.cy-f.focal*q@np.array(f.u[:])/(q@np.array(f.f[:]))]))(np.array(P)-c-np.array(f.cam[:]))
    bg=sky(t,f,pj,W,H);LK[0]=VIEW0;_tn[0]=0;ins=cast(t);C=T(-c[0],-c[1],-c[2])
    for i in ins: m=np.eye(4);m[:3]=np.array(i['m']).reshape(3,4);i['m']=(C@m)[:3].ravel()
    im,he=s.render(f,ins);h=he.astype(np.float32)[...,None]/255;a=im.astype(np.float32);e=(h>0)&(h<1);a=np.where(e,cv2.erode(im,np.ones((3,3),np.uint8)).astype(np.float32),a);n=nt(t)
    if n>0:
        mp=moonpos(t);k=1.;co=np.array([.66,.68,1.04],np.float32)
        if PAW<=t<ROAR: co=np.array([.72,.74,1.05],np.float32)
        if ROAR<=t<HM: co=np.array([.92,.84,1.10],np.float32)
        lit=.75*win(t,GIA,GUP,.08);co=co*(1-lit)+np.array([1.05,.92,.80],np.float32)*lit;g=co
        if mp is not None: Y,X=np.mgrid[0:H,0:W].astype(np.float32);p=pj(mp[0]);r=W/VIEW[3]*mp[1]*(abs(f.cam[2])/(abs(f.cam[2])-mp[0][2]+c[2]));d=np.hypot(X-p[0],Y-p[1]);w=np.clip((r-d)/2+.5,0,1)[...,None];gl=(.55*np.exp(-np.maximum(0,d-r)/(r*.55)))[...,None]*n;bg=bg*(1-gl*.55)+np.array([255,244,200],np.float32)*gl*.55;g=co*(1-w)+w;near=np.exp(-np.maximum(0,d-r)/(r*.8))[...,None]*.5;g=g+(1-g)*near
        a=a*(1-n)+np.minimum(255,a*g)*n
    im=bg*(1-h)+a*h;u_=W/VIEW[3]
    if t<Z1+.1 or t>BACK: im=rays(im,t,.55 if t<Z1+.1 else .55*seg(t,BACK,TEND),tuple(pj(V3(MX-.55,2.7,.9))),(255,240,250),r=(.66,.95))
    if ROAR<=t<ROAR+.5: im=rays(im,t,.85*(1-seg(t,ROAR+.25,ROAR+.5)),tuple(pj(V3(MX-.7,2.7,.9))),(255,230,255),r=(.60,.9))
    if AAH<=t<SHUTS: im=rays(im,t,.5,(.5,.40),(255,246,190),r=(.72,1.))
    im=np.ascontiguousarray(np.clip(im,0,255).astype(np.uint8))
    if BOOM-1e-6<=t<BOOM+.095: bang(im,pj(V3(-1.95,1.8,.6)),W*.85,t-BOOM,1)
    if ROAR-1e-6<=t<ROAR+.095: bang(im,pj(V3(LX,1.6,LZ)),W*1.0,t-ROAR,2,((255,255,255),(255,200,255),(170,60,230)))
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
    W_1=words([("DON'T",(255,255,255,255)),('UNZIP IT!',(255,226,60,255))],138,'w1')
    if t<Z1+.16: im=put(im,W_1,.5,.118,(1+.02*math.sin(t*2*pi*4))*(1-ei(seg(t,Z1+.04,Z1+.16))),-2+.6*math.sin(t*12.5))
    if t>BACK+.12: u=seg(t,BACK+.12,BACK+.28);im=put(im,W_1,.5,.118,(io(u)+.14*math.sin(pi*u))*(1+.02*math.sin((t-TEND)*2*pi*4)),-2+.6*math.sin((t-TEND)*12.5))
    return im
ZH=[(BUN,.05),(BOOM,.14),(GRAB,.05),(MOON,.06),(GR2,.05),(EYE,.08),(GIA,.05),(LAND,.06),(DARK,.05),(ROAR,.16),(HM+.24,.05),(HF+.15,.05),(INN,.05)]
def final(t):
    im=base(t);H,W=im.shape[:2];z=1.
    for h,am in ZH:
        a=t-h
        if 0<=a<.5: z=max(z,1+am*math.exp(-a*11))
    if any(-1e-6<=t-h<.032 for h in(BOOM,ROAR)): im=cv2.addWeighted(im,.5,np.full_like(im,255),.5,0)
    if z>1.002: im=cv2.warpAffine(im,np.float32([[z,0,W*.5*(1-z)],[0,z,H*.5*(1-z)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    if 'v' not in _c: Y,X=np.mgrid[0:H,0:W].astype(np.float32);_c['v']=(1-.24*np.clip(np.hypot((X/W-.5)*1.1,Y/H-.5)/.72,0,1)**2.4)[...,None].astype(np.float32)
    return hud((im*_c['v']).astype(np.uint8),t)
def sheet(out_,ts,co=6,w=360):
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
