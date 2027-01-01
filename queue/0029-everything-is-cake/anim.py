"""Everything is cake. A giant knife tests a cow, a house, the trees, a car, the sun and the ground; the pig is the one thing it cannot cut.
He is so happy about it. He has a slot in his back.
Every thing that gets cut stands in its own frame and is cut at its own z=0; KN lists the strokes, and knife(t) carries the blade from one to the next.
lift(t) raises the slice of ground with everything on it (on_slice) up to the one who is hungry."""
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
CH1=.52;SLIDE=.80;TURN=1.14;LICK=1.50;S2=1.96;CH2=2.42;FALL2=2.66;RUN=3.16;CHR=(3.50,3.84,4.18,4.52);STOP=5.02;CH3=5.42;SPL=5.86;G1=6.16;G2=6.46;WIDE=6.56
S6=7.90;POKE=8.42;UP=8.80;SHUT=9.02;CLANG=9.50;OPEN=10.04;JOY=10.22;COIN=11.16;CLND=11.44;LOOKC=11.52;TURNP=11.84;SEEN=12.16;HUP=12.50;FACE=12.62;HIT=13.24;TEND=13.4;NF=402
CS=1.06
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
# ---------------- the pig ----------------
PS=(.74,.46,.66)
def pig(G,t,arms,m='p_gasp',yaw=0,lean=(0,0),sq=1.,gx=0,gy=0,ps=1.,es=1.,lid=0,blink=0,brow=.4,step=None,sweat=0,wet=0,air=0,snout=0,flash=0):
    f=F(PS,4.6,.35,C_|GLOSS,spec=.85);g_=F(PS,4.2,.3,spec=.6);r=G@R(roty(yaw));b=r@T(0,.16,0)@R(rotx(lean[0])@rotz(lean[1]))@Sc(1/math.sqrt(sq),sq,1/math.sqrt(sq));k=sc3(G)
    o=[I('pig',b,**f),I('snout',b@T(0,1.37+snout,.68),**g_),I('tail',b,**g_),I(m,b,line=0,flags=FL,rim=0)]
    for j,g in enumerate((-1,1)):
        a=0 if step is None else step*2*pi+(0 if g<0 else pi);ft=r@T(g*.33,(.0 if step is None else .24*max(0,math.sin(a)))-.10*air,(0 if step is None else .46*math.cos(a)))@R(rotx(0 if step is None else .5*math.sin(a+.8)));o+=[I('foot',ft,**g_),tube(np.linspace(ap(ft,V3(0,.1,0)),ap(b,V3(g*.30,.38,0)),5),.155*k,V3(240,100,144),**g_)]
        o+=eye(b@T(g*.245,1.74,.575)@R(roty(g*.28)@rotx(-.12)),.225*es,gx,gy,ps,lid,g*-.3,(1,.557,.69),PS,3.6,blink,wet=wet)
        if not blink or brow>.5: o.append(I('blob',b@T(g*.27,1.74+.31*es,.60)@R(rotz(-g*brow))@Sc(.15,.040,.06),(.55,.10,.30),(1,1,1),0,FL))
        h=V3(*arms[j]);q=V3(g*.72,1.16,.06);el=(q+h)/2+V3(g*.24,-.16,.05);P=np.array([ap(b,p) for p in bez(q,el,h,14)]);o.append(tube(P,np.linspace(.165,.135,14)*k,V3(255,142,176),**g_));o.append(I('hoof',T(*P[-1])@R(b[:3,:3]/k)@Sc(k),**g_))
    if sweat: o+=drops(b,((-.80,2.1,.3),(.80,2.1,.3),(-.9,1.7,.3),(.9,1.7,.3)),t,.06,2.1)
    return o
REST=((-.92,.72,.30),(.92,.72,.30));UPA=((-1.15,1.95,.45),(1.15,1.95,.45));CHEEK=((-.62,1.16,.80),(.62,1.16,.80))
mx=lambda P,Q,u:tuple(tuple(mix(np.array(a),np.array(b),u)) for a,b in zip(P,Q))
# ---------------- who stands where: x, z, yaw, size, when it is cut, name ----------------
COW=(-6.75,-.55,-.62,1.16);HOUSE=(-5.3,-1.5,-.48,1.22)
ROW=[(-2.75,-1.55,.50,.98,CHR[0],'tree'),(-.75,-1.5,-.40,.98,CHR[1],'mush'),(1.25,-1.6,.48,.98,CHR[2],'pine'),(3.2,-1.5,-.34,1.12,CHR[3],'car')]
SUNP=(5.6,7.3,-3.2,.0,1.15);PX=(-9.3,-3.15,7.1);PZ=-1.2
gr=lambda x,z,yaw,k,y=0:T(x,y,z)@R(roty(yaw))@Sc(k)
def on_slice(x,z): a=math.atan2(-z,x);return md.WA0<a<md.WA1
def lift(t): return 0. if t<WIDE+.10 or t>=HIT+1 else 9.5*io(seg(t,WIDE+.10,S6-.25))+(.10*math.sin(t*2.2) if t>S6 else 0)
CK=((.72,.54,.66),3.6)
def crumbs(c,t,t0,p,n=18,v=5.,r=.11,seed=0,life=.9):
    a=t-t0
    if not 0<=a<life: return []
    q=np.random.default_rng(seed);o=[]
    for i in range(n):
        d=norm(q.normal(size=3)*V3(1,.7,.8)+V3(0,.5,.3));x=V3(*p)+d*v*q.uniform(.4,1.)*a+V3(0,-8*a*a,0);w=r*q.uniform(.5,1.5)*(1-seg(a,life-.25,life));cc=c[i%len(c)];o.append(I('crumb',T(*x)@R(rotx(a*9+i)@roty(a*7+i*2))@Sc(w),tuple(np.array(cc)/255.),(.72,.56,.70),2.*LK[0],H_|NOSHADOW,rim=0))
    return o
def sliced(name,G,t,tc,fall,zf,extra=None,ext_b=None,y1=0.):
    """before the stroke the whole thing, then the back half stays and the front half tips over its own front edge zf"""
    f=F(CK[0],CK[1]);ff=F((.80,.62,.72),0.,.0,C_|NOINK)
    if t<tc: return [I(name,G,**f)]+(extra(G) if extra else [])+(ext_b(G) if ext_b else [])
    sq=1-.10*math.exp(-(t-tc)*12)*math.cos((t-tc)*40);B=G@Sc(1/math.sqrt(sq),sq,1/math.sqrt(sq));o=[I(name+'_b',B,**f),I(name+'_cb',B@T(0,0,.002),**ff)]+(ext_b(B) if ext_b else [])
    a=seg(t,fall,fall+.34);an=(pi/2)*(a**2.2)
    if t>fall+.34: an-=.13*abs(math.sin((t-fall-.34)*17))*math.exp(-(t-fall-.34)*8)
    Q=G@T(0,y1*seg(t,fall,fall+.34),.10*seg(t,tc,tc+.1)+zf)@R(rotx(an))@T(0,0,-zf);return o+[I(name+'_f',Q,**f),I(name+'_cf',Q@T(0,0,-.002),**ff)]+(extra(Q) if extra else [])
# ---------------- the knife: when, where (x,z,yaw), how far the tip sticks out, height it stops at ----------------
KS=.98
KN=[(CH1,COW[0],COW[1],COW[2],2.75,0),(CH2,HOUSE[0],HOUSE[1],HOUSE[2],2.3,0)]+[(h,x,z,yw,1.75,0) for x,z,yw,_,h,_ in ROW]+[(CH3,SUNP[0],SUNP[2],SUNP[3],2.5,SUNP[1]-2.0)]
def kpose(t):
    """blade pose in the world: a 4x4, and how it looks"""
    def at(x,z,yw,tip,y,tilt): return T(x,y,z)@R(roty(yw))@T(-tip,0,0)@R(rotz(tilt))@Sc(KS)
    if t<S2 or HIT<=t:
        _,x,z,yw,tip,y0=KN[0];u=ei(seg(t,CH1-.17,CH1));up=3.34+.10*math.sin(t*31)+.16*seg(t,.1,CH1-.17);h=mix(up,-.06,u) if t<CH1 else mix(-.06,7.5,ei(seg(t,CH1+.22,CH1+.56)));return at(x,z,yw,tip,h,mix(.16,0,u) if t<CH1 else .25*seg(t,CH1+.2,CH1+.5))
    if t<RUN:
        _,x,z,yw,tip,y0=KN[1];u=ei(seg(t,CH2-.20,CH2));h=mix(mix(8.,5.1,eo(seg(t,S2,CH2-.2))),-.06,u) if t<CH2 else mix(-.06,9.,ei(seg(t,CH2+.16,CH2+.48)));return at(x,z,yw,tip,h,.2*(1-u))
    if t<STOP+.1:
        P=[(RUN,-4.,-1.5,.5,1.75,8.)]+[(h,x,z,yw,1.75,-.06) for x,z,yw,_,h,_ in ROW]+[(STOP+.1,5.,-1.5,-.3,1.75,10.)]
        for p,q in zip(P,P[1:]):
            if t<=q[0]:
                hold=p[0]+(.07 if p is not P[0] else 0);e=q[0]-(0 if q is not P[-1] else 0);u=seg(t,hold,e-.02);w=io(seg(u,.1,.75));pk=4.2 if q is not P[-1] else 0;y=p[5]*(1-u)+q[5]*u+pk*4*u*(1-u) if u<.5 else (pk+(p[5]+q[5])/2)*(1-ei((u-.5)*2))+q[5]*ei((u-.5)*2);return at(mix(p[1],q[1],w),mix(p[2],q[2],w),mix(p[3],q[3],w),1.75,y,.22*math.sin(pi*u))
    if t<G1-.20:
        _,x,z,yw,tip,y0=KN[-1];u=ei(seg(t,CH3-.16,CH3));h=mix(y0+5.2,y0,u) if t<CH3 else mix(y0,y0+9,ei(seg(t,CH3+.12,CH3+.42)));return at(x,z,yw,tip,h,.2*(1-u))
    if t<WIDE:
        if t<G2-.16: u=ei(seg(t,G1-.18,G1));h=mix(8,-1.3,u) if t<G1 else mix(-1.3,9,ei(seg(t,G1+.06,G1+.16)));return at(7.1,-3.1,md.WA1*.55,3.2,h,.1*(1-u))
        u=ei(seg(t,G2-.16,G2));h=mix(8,-1.3,u);return at(7.0,1.15,-.20,3.6,h,.1*(1-u))
    if t<S6: return T(0,lift(t)-md.HC-.15-3.*(1-seg(t,WIDE,WIDE+.12)),-1.)@T(1.0,0,1.6)@R(roty(.15)@rotx(-pi/2+.02))@Sc(2.05)
    L=lift(t);P0_=T(PX[2],L,PZ)
    if t<SHUT+.02: # the tip comes in from the right and pokes him
        e=eo(seg(t,S6+.10,POKE-.08))*.86+.14*io(seg(t,POKE-.08,POKE))-.10*seg(t,POKE+.05,POKE+.25);o_=ei(seg(t,UP,SHUT));return P0_@T(mix(7.5,.50,e),.72+6.*o_,.55)@R(roty(-.30)@rotz(.10+.5*o_))@Sc(.98)
    u=ei(seg(t,CLANG-.13,CLANG));a=t-CLANG;h=mix(7.5,2.66*CS,u) if a<0 else 2.66*CS+.04*math.sin(a*150)*math.exp(-a*3);return P0_@T(0,h,.1)@R(roty(-.45))@T(-3.0,0,0)@R(rotz(.15*(1-u)+(.03*math.sin(a*120)*math.exp(-a*4) if a>0 else 0)))@Sc(.98)
def knife(t):
    f=F((.66,.70,.86),4.4,.0,C_|NOSHADOW,spec=.8);hf=F((.66,.42,.60),4.4,.3,C_|NOSHADOW);o=[];big=t>=CLANG+.10
    if t>=JOY+.5 and t<HIT: return o
    G=kpose(t)
    if t<CLANG or t>=HIT: o.append(I('knife',G,**f))
    else:
        a=t-CLANG;b=max(0,t-CLANG-.34);o.append(I('knifeA',G@T(1.3,0,0)@T(-2.6*b,1.5*b-9*b*b,3.*b)@R(rotz(5*b)@rotx(3*b))@T(-1.3-.10*seg(a,0,.1),0,0),**f));r=io(seg(t,OPEN,JOY+.4));o.append(I('knifeB',G@T(.10*seg(a,0,.1),7*r,0)@R(rotz(.9*r)),**f))
    o.append(I('hand',o[-1]['m'].reshape(3,4) @ np.eye(4)@T(9.0,1.5,.10)@R(rotz(-.1))@Sc(1.55),**hf));return o
# ---------------- the one with the knife ----------------
OS=(.78,.48,.60)
def ogre(G,t,m='o_grin',op=0,gx=0,gy=0,ps=1.,es=1.,lid=0,brow=.3,star=0,line=5.,blink=0):
    f=F(OS,line,.35,H_|NOSHADOW);o=[I('ogre_o' if op else 'ogre',G,**f),I('hat',G@T(.10,.86,-.02)@R(rotz(-.16)),**f)]
    if op: o+=[I('oteeth',G,**F((.86,.74,.86),line*.6,0,H_|NOSHADOW)),I('otongue',G@T(0,0,.06*math.sin(t*9)),**F((.8,.5,.7),line*.6,0,H_|NOSHADOW))]
    else: o.append(I(m,G,line=0,flags=FL,rim=0))
    for g in(-1,1):
        o+=eye(G@T(g*.34,.22,.80)@R(roty(g*.28)@rotx(-.18)),.285*es,gx,gy,ps,lid,g*-.25,(1,.588,.172),OS,line*.75,blink,star=star);o.append(I('blob',G@T(g*.36,.22+.36*es,.76)@R(rotz(-g*brow)@rotx(-.3))@Sc(.22,.065,.10),(.45,.14,.10),(1,1,1),0,FL))
    return o
def giant(t):
    if WIDE<=t<S6:
        u=eo(seg(t,WIDE,WIDE+.75));G=T(2.4,mix(-9,15.5,u),-25)@R(rotz(.05*math.sin(t*5)))@Sc(11.5);op=t>WIDE+.50;return ogre(G,t,op=int(op),gx=.18,gy=-.55,ps=.95 if op else .6,es=1.06,brow=-.3,line=5)
    if t<S6 or t>=HIT: return []
    L=lift(t);x=PX[2];nd=io(seg(t,CLANG-.55,CLANG-.13));a=t-CLANG
    if t<CLANG: G=T(x-.1,L+5.3+.5*nd,-14)@R(rotz(.05*math.sin(t*3)-.06*win(t,POKE-.1,UP)))@Sc(5.6);return ogre(G,t,'o_grin',gx=.05,gy=-.75,ps=.85-.25*nd,es=1.,lid=.24+.14*nd,brow=-.38)
    if t<OPEN: G=T(x-.1+.25*math.sin(a*120)*math.exp(-a*5),L+5.5,-14)@Sc(5.6);return ogre(G,t,'o_gasp',gx=.2*math.sin(a*90)*math.exp(-a*3),gy=-.5,ps=.35,es=1.15,brow=.5)
    if t<SEEN: G=T(x-.1,L+5.3,-14)@R(rotz(.12*io(seg(t,OPEN,OPEN+.3))))@Sc(5.6);ct_=t>COIN;return ogre(G,t,'o_hm',gx=.05+(.5*seg(t,COIN,CLND) if ct_ else 0),gy=-.8,ps=.8,es=1.,brow=.25,lid=.2 if t<COIN else 0,blink=int(OPEN+.35<t<OPEN+.43)*-1)
    G=T(x-.1,L+5.3+.25*abs(math.sin((t-SEEN)*13)),-14)@Sc(5.6);return ogre(G,t,'o_grin',es=1.16+.14*osc(t-SEEN,30,7),brow=-.35,star=.45*math.sin((t-SEEN)*9)+1e-3)
# ---------------- everything ----------------
g_=np.random.default_rng(7);DEC=[]
for i in range(170):
    x=g_.uniform(-11,11);z=g_.uniform(-9,2.6)
    if math.hypot(x,z)<11.2 and not(-1.1<z<.7 and abs(x)<9.6) : DEC.append((x,z,g_.uniform(.10,.20),i%4,g_.random()*6))
CAND=[(-9.4,-5.6),(-5.2,-8.6),(-.4,-9.6),(4.6,-9.0),(7.2,-8.2)]
def cow_ex(t,blinkf):
    def fn(Q):
        o=[];L_=t>LICK;gx=-.35 if t<CH1 else .0;gy=.0
        for g in(-1,1): o+=eye(Q@T(g*.24,2.26,1.50)@R(roty(g*.3)@rotx(-.1)),.185*(1. if t<CH1 else 1.12),gx if t<TURN else .2,gy,.95 if t<CH1 else .6 if not L_ else 1.1,lid=.38 if t<CH1+.02 else 0,lidr=0,lc=(1,.98,.95),line=3.,blink=int(CH1+.45<t<CH1+.53)*-1 or int(t>LICK+.14))
        o.append(I('cowmouth',Q@T(0,-.0,.01),line=0,flags=FL,rim=0))
        if L_: o.append(I('blob',Q@T(.20*math.sin((t-LICK)*22),1.64,1.72)@R(rotz(.5*math.sin((t-LICK)*22)))@Sc(.13,.20,.10),(1,.36,.50),(.8,.5,.7),2.6*LK[0],H_|NOSHADOW,rim=.2))
        return o
    return fn
def cast(t):
    o=[];tl=t if t<HIT else t-TEND;loop=t>=HIT;L=lift(t) if not loop else 0.;U=T(0,L,0);gf=F((.60,.74,.74),3.6,0.,C_)
    t_=tl if loop else t;wide=WIDE<=t<S6;late=t>=WIDE and not loop
    o+=[I('slice',U,**gf)]
    if t<S6 or loop: o.append(I('rest',T(),**gf))
    for i,(x,z,r,k,a) in enumerate(DEC):
        W=U if on_slice(x,z) else T()
        if late and t>=S6 and not on_slice(x,z): continue
        G=W@T(x,0,z)@R(roty(a));o.append(I('sugar',G@Sc(r*2.6),((1,1,1),(1,.72,.84),(1,.95,.62))[i%3],(.74,.62,.80),2.4*LK[0],C_,rim=0) if k==0 else I('kiss',G@Sc(r*1.5),(.52,.86,.38),(.60,.76,.72),2.4*LK[0],C_,rim=.1))
    for i,(x,z) in enumerate(CAND):
        W=U if on_slice(x,z) else T()
        if late and t>=S6 and not on_slice(x,z): continue
        o.append(I('candle',W@T(x,0,z),**F(CK[0],3.4)));sw=.10*math.sin(t*13+i*2);o.append(I('flame',W@T(x,6.45,z)@R(rotz(sw))@Sc(1.25+.08*math.sin(t*23+i),1.35+.15*math.sin(t*19+i*3),1.25),(1,1,1),(1,1,1),3*LK[0],H_|NOSHADOW,rim=0,emis=.6))
    if wide: o+=[I('plate',T(0,-md.HC-.3,0),**F((.72,.76,.92),4.,0))]
    # --- the cow
    if t<S2 or loop:
        G=gr(*COW);ex=cow_ex(t_,0);f=F(CK[0],4.2);ff=F((.80,.62,.72),0.,0,C_|NOINK)
        if t_<CH1: o+=[I('cow',G@R(rotx(.02*math.sin(t*9))),**f)]+ex(G)
        else:
            sq=1-.12*math.exp(-(t-CH1)*11)*math.cos((t-CH1)*38);B=G@T(0,0,-.55*eo(seg(t,SLIDE,SLIDE+.3)))@Sc(1/math.sqrt(sq),sq,1/math.sqrt(sq));o+=[I('cow_b',B,**f),I('cow_cb',B@T(0,0,.002),**ff)]
            u=eo(seg(t,SLIDE,SLIDE+.26));v=io(seg(t,TURN,TURN+.34));hop=.22*math.sin(pi*seg(t,SLIDE,SLIDE+.26))+.20*abs(math.sin(pi*2*seg(t,TURN,TURN+.34)));Q=G@T(-.15*v,hop,.06+.55*u+.55*v)@T(0,0,.55)@R(roty(1.55*v)@rotx(.16*math.sin((t-LICK)*22)*(t>LICK)*.3+.10*(t>LICK)))@T(0,0,-.55)@Sc(1/math.sqrt(sq),sq,1/math.sqrt(sq));o+=[I('cow_f',Q,**f),I('cow_cf',Q@T(0,0,-.002),**ff)]+ex(Q)
            o+=crumbs(((255,150,176),(255,248,228)),t,CH1,(COW[0]-.2,1.6,COW[1]+.4),20,5,.12,1)
    # --- the house and the row
    if t<S6 and not loop or loop:
        o+=sliced('house',gr(HOUSE[0]+(2.3 if t<S2 or loop else 0),*HOUSE[1:]),t_,CH2,FALL2,1.5);o+=crumbs(md.RAIN,t,CH2,(HOUSE[0],2,HOUSE[1]+.6),26,7,.14,2)
        for i,(x,z,yw,k,h,n) in enumerate(ROW):
            zf={'tree':.35,'mush':.5,'pine':.3,'car':.9}[n];W=U if on_slice(x,z) else T();q=sliced(n,W@gr(x,z,yw,k),t_,h,h+.09,zf)
            if wide: q=q[:2]
            o+=q;o+=crumbs(({'tree':((112,62,40),(255,248,228)),'mush':((190,24,50),(255,248,228)),'pine':((255,222,120),(150,90,54)),'car':((92,86,190),(255,248,228))}[n]),t,h,(x,1.5,z+.5),14,6,.12,5+i)
    # --- the sun
    if t<WIDE or loop:
        sp=U@T(*SUNP[:3])@Sc(SUNP[4]);f=F((.96,.66,.56),4.4,.0,H_|NOSHADOW);ff=F((.9,.8,.8),0.,0,H_|NOINK|NOSHADOW)
        def face(Q,sc):
            r=[]
            for g in(-1,1): r+=eye(Q@T(g*.36,.22,.50),.25*(1.25 if sc else 1),0,-.8 if not sc else .2,.45 if sc else .9,line=3.6)
            r.append(I('blob',Q@T(0,-.38,.60)@Sc(.17 if sc else .26,.24 if sc else .09,.08),(.48,.10,.14),(1,1,1),0,FL));return r
        o.append(tube(np.array([ap(sp,V3(0,1.2,-.1)),ap(sp,V3(0,9,-.1))]),.05,(250,250,255),8,**F((.8,.7,.8),2.4,0,H_)))
        if t_<CH3: Q=sp@R(rotz(.06*math.sin(t*3)));o+=[I('sun',Q,**f)]+face(Q,CH3-.30<t_<CH3)
        else:
            B=sp@R(rotz(.20*osc(t-CH3,22,5)));o+=[I('sun_b',B,**f),I('sun_cb',B@T(0,0,.002),**ff)]
            if t<WIDE:
                a=max(0,t-CH3-.10);td=SPL-CH3-.10;q=min(1,a/td);y=mix(SUNP[1],1.25,q*q);z=mix(SUNP[2]+.05,-.2,q);bo=max(0,a-td);sqz=1-.30*math.exp(-bo*10)*math.cos(bo*30)*(bo>0);Q=T(mix(SUNP[0],4.55,q),y*(sqz if bo else 1)-(.0),z)@R(rotz(.5*q)@rotx(-.2*q))@Sc(SUNP[4]/math.sqrt(sqz),SUNP[4]*sqz,SUNP[4]/math.sqrt(sqz));f2=dict(f);f2['flags']=C_;o+=[I('sun_f',Q,**f2),I('sun_cf',Q@T(0,0,-.002),**ff)]+face(Q,1)
        o+=crumbs(((255,236,120),(255,248,228)),t,CH3,SUNP[:3],20,6,.16,9);o+=crumbs(((255,236,120),(255,248,228)),t,SPL,(4.55,.5,0),16,5,.13,10)
    if G1<=t<WIDE: o+=crumbs(md.BASE,t,G1,(6.,.2,-2.6),22,8,.20,11);o+=crumbs(md.BASE,t,G2,(6.5,.2,1.4),22,8,.20,12)
    o+=giant(t);o+=hero(t,t_,L);o+=knife(t)
    if SPARK(t): o+=SPARK(t)
    # --- the coin, and what it is for
    if COIN<=t<HIT:
        q=t-COIN;x0=V3(PX[2],L+1.9,PZ-.5);td=CLND-COIN;xl=V3(PX[2]+1.35,L+.45,PZ+.9)
        if q<td: u=q/td;p=x0+(xl-x0)*u+V3(0,2.1*4*u*(1-u)*.9,0);G=T(*p)@R(rotz(q*21)@rotx(pi/2+q*9))@Sc(.95)
        else: b=q-td;ro=eo(seg(b,0,.5));hb=.5*abs(math.sin(b*13))*math.exp(-b*7);p=xl+V3(.12*ro,hb-.0,0);wb=.35*math.sin(b*30)*math.exp(-b*3);G=T(*p)@R(roty(.25+wb)@rotx(pi/2-.12))@Sc(.95)
        o.append(I('coin',G,**F((.86,.62,.56),4.,.2,C_,spec=.9)))
        if CLND+.04<t<CLND+.5: o.append(I('star',T(*(xl+V3(.3,.35,.5)))@R(rotz(t*4))@Sc(.55*win(t,CLND+.04,CLND+.5,.12)),line=0,flags=FL))
    if t>=HUP and not loop:
        u=eo(seg(t,HUP,HUP+.34));d=ei(seg(t,HIT-.13,HIT));y=mix(mix(12.,5.6,u)+.10*math.sin(t*40)+.5*seg(t,HIT-.34,HIT-.13),2.55*CS+1.6,d);G=T(PX[2]+.05,L+y,PZ-.1)@T(7,0,0)@R(rotz(-.20*(1-d)))@T(-7,0,0)@Sc(.92)
        o.append(I('hammer',G,**F((.62,.56,.74),4.8,.3,C_|NOSHADOW,spec=.7)))
    return o
def SPARK(t):
    a=t-CLANG
    if not 0<=a<.30: return []
    o=[];q=np.random.default_rng(2);c=V3(PX[2],lift(t)+2.66*CS,PZ+1.3)
    for i in range(16): b=q.uniform(-.3,pi+.3);r=(.8+7*a)*q.uniform(.5,1.1);o.append(I('star',T(*(c+V3(math.cos(b)*r,math.sin(b)*r*.8-4*a*a,0)))@R(rotz(i+a*8))@Sc(.34*(1-a/.30)*q.uniform(.6,1.5)),((1,1,1),(1,.92,.4))[i%2],line=0,flags=FL))
    return o
def hero(t,tl,L):
    if t<S2 or t>=HIT:   # next to the cow
        G=gr(PX[0],.45,0,CS)
        if tl<CH1: w=.06*math.sin(tl*55);return pig(G,t,((-1.02+w,1.92,.55),(1.02-w,1.86,.60)),'p_scr',yaw=.34,lean=(-.10,.06+.02*math.sin(tl*50)),gx=.55,gy=.85,ps=.50,es=1.28,brow=.62,sweat=1,sq=1+.03*math.sin(tl*50))
        a=t-CH1;j=.25*math.sin(pi*seg(a,0,.26));e=io(seg(t,SLIDE,SLIDE+.2));lk=t>LICK;return pig(G@T(-.18*seg(a,0,.2),j,0),t,mx(UPA,CHEEK,e),'p_gasp' if a<.5 or t>TURN else 'p_wob',yaw=.62,lean=(-.12*(1-e),0),gx=.5,gy=-.05 if t>SLIDE else .1,ps=.42 if not lk else .5,es=1.22+.16*osc(a,28,7),brow=.6,sweat=1,sq=1+.14*osc(a,26,8),blink=int(1.36<t<1.43)*-1,air=1 if 0<a<.26 else 0)
    if t<RUN:   # beside the house
        G=gr(PX[1]+.35,.55,0,CS);a=t-CH2;br=.03*math.sin(t*32)
        if t<CH2: return pig(G,t,((-.75,.95,.45),(.72,1.45,.72)),'p_wob',yaw=-.15,lean=(-.06,.05),gx=.85*math.sin(t*16),gy=.15,ps=.6,es=1.15,brow=.55,sweat=1,sq=1+br)
        an=win(t,RUN-.16,RUN+.05,.1);return pig(G@T(.15*seg(a,0,.15),.35*math.sin(pi*seg(a,0,.28)),0),t,mx(UPA,CHEEK,io(seg(a,.3,.5))),'p_scr' if a<.42 or t>RUN-.2 else 'p_gasp',yaw=mix(-.55,1.1,io(seg(t,RUN-.20,RUN))),lean=(.1*an,0),gx=-.7 if t<RUN-.15 else .3,gy=.0,ps=.42,es=1.24+.18*osc(a,28,7),brow=.6,sweat=1,sq=1+.14*osc(a,26,8)-.16*an,air=1 if 0<a<.28 else 0)
    if t<STOP:
        u=(t-RUN)/(STOP-RUN);x=mix(PX[1]+.5,PX[2],u);ph=(t-RUN)*4.6;w=math.sin(ph*2*pi);G=T(x,.20*abs(math.sin(ph*2*pi)),mix(.55,PZ+.55,u))@Sc(CS);bk=0
        return pig(G,t,((-1.0,1.75+.35*w,.35),(1.0,1.75-.35*w,.35)),'p_scr',yaw=1.02,lean=(.26,.05*w),gx=-.2+.25*math.sin(t*19),gy=.25,ps=.48,es=1.24,brow=.62,step=ph,sweat=1,sq=1+.07*math.sin(ph*4*pi))
    if t<WIDE:   # puffing, and then the sun
        G=T(PX[2],0,mix(PZ+.55,PZ,seg(t,STOP,STOP+.2)))@Sc(CS);a=t-STOP;up=io(seg(t,CH3-.28,CH3-.12))*(1-seg(t,SPL-.22,SPL-.05));hp=.30*math.sin(pi*seg(t,SPL,SPL+.22))+.35*math.sin(pi*seg(t,G1,G1+.24));side=t>SPL-.1
        return pig(G@T(0,hp,0),t,mx(((-.62,.72,.66),(.62,.72,.66)),CHEEK if t<G1 else UPA,io(seg(t,CH3-.2,CH3))),'p_gasp' if t<G1 else 'p_scr',yaw=mix(mix(.9,.1,io(seg(t,STOP,STOP+.2))),-.5,io(seg(t,SPL-.2,SPL))*(t<G1)),lean=(.20*(1-seg(t,CH3-.3,CH3-.15))-.18*up,0),gx=-.55*side*(t<G1)-.45*up,gy=.9*up-.3*side*(t<G1),ps=.9 if t<CH3-.28 else .45,es=1.10+.1*(t>CH3-.28)+.14*osc(t-SPL,28,7),brow=.5,sweat=1,sq=1+.05*math.sin(t*26)*(t<CH3)+.12*osc(t-SPL,26,8)-.12*math.exp(-a*9)*math.cos(a*25),air=hp*2)
    G=T(PX[2],L,PZ)@Sc(CS)
    if t<S6: w=math.sin(t*31);return pig(G,t,((-1.15,1.9+.25*w,.45),(1.15,1.9-.25*w,.45)),'p_scr',yaw=.0,gx=0,gy=.6,ps=.45,es=1.3,brow=.62,sq=1+.05*w,lean=(0,.07*math.sin(t*19)))
    if t<CLANG:   # is he?
        tr=.025*math.sin(t*75)*(1+1.2*seg(t,SHUT,CLANG));pk=math.exp(-abs(t-POKE-.03)*11)*(t>POKE-.02);sh=t>SHUT+.04
        A=mx(((-.50,1.0,.84),(.52,1.02,.84)),((-.36,1.62,.92),(.36,1.62,.92)),0);return pig(G@T(tr-.10*pk,0,0),t,A,'p_wob',yaw=.12 if t<UP else 0,lean=(-.04,.10*pk),gx=mix(.95,.55,pk),gy=.0-.55*win(t,POKE-.2,UP)+.9*seg(t,UP,UP+.1),ps=.50,es=1.22-.10*sh,brow=.66,blink=1 if sh else 0,sweat=1,wet=t,sq=1-.05*sh+tr)
    if t<OPEN:
        a=t-CLANG;v=math.exp(-a*4.5);return pig(G@T(.13*v*math.sin(a*170),0,0),t,((-.50,1.0,.84),(.52,1.02,.84)),'p_wob',lean=(0,.05*v*math.sin(a*150)),blink=1,es=1.12,brow=.66,sq=1-.14*math.exp(-a*12)*math.cos(a*40))
    if t<JOY: a=t-OPEN;return pig(G,t,mx(((-.50,1.0,.84),(.52,1.02,.84)),((-.55,.75,.80),(.55,.75,.80)),io(seg(a,0,.12))),'p_gasp',gx=.0,gy=.75 if a<.09 else -.75,ps=.85,es=1.2+.16*osc(a,30,7),brow=.45)
    if t<COIN+.10:   # not cake!
        a=t-JOY;hp=abs(math.sin(a*pi/.235))*.55;w=math.sin(a*pi/.235);return pig(G@T(0,hp,0),t,((-1.15,2.0+.22*w,.45),(1.15,2.0-.22*w,.45)),'p_joy',yaw=.30*math.sin(a*pi/.47),lean=(-.04,.13*w),ps=1.2,es=1.16,brow=.3,blink=int(a%.94>.47),sq=1+.10*math.cos(a*2*pi/.235)*-1,air=hp,wet=t)
    a=t-LOOKC;ld=.12*osc(t-COIN-.1,24,8)
    if t<TURNP: e=io(seg(t,CLND-.06,CLND+.08));return pig(G,t,mx(UPA,REST,io(seg(t,CLND,CLND+.2))),'p_joy' if t<CLND else 'p_gasp',yaw=.45*e,gx=.55*e,gy=-.95*e,ps=mix(1.1,.62,e),es=1.16+.12*osc(t-CLND,28,7),brow=.4,sq=1-ld)
    if t<FACE:   # so that is what he is
        u=io(seg(t,TURNP,TURNP+.20));b=io(seg(t,FACE-.02,FACE+.14));return pig(G@T(0,.16*math.sin(pi*u),0),t,((-.80,1.05,-.45),(.80,1.05,-.45)),'p_gasp',yaw=.45+u*(pi-.45-.10),lean=(.05,.06*math.sin(t*16)*(t>SEEN)),sq=1+.03*math.sin(t*50)*(t>SEEN))
    b=eo(seg(t,FACE,FACE+.16));q=seg(t,HIT-.15,HIT);w=.06*math.sin(t*60);return pig(G,t,((-1.02+w,1.9,.55),(1.02-w,1.9,.55)),'p_scr' if t>FACE+.14 else 'p_gasp',yaw=mix(pi-.1,2*pi,b),lean=(-.08,0),gx=.0 if t<FACE+.34 else 0,gy=0 if t<FACE+.34 else .9,ps=.46,es=1.28+.16*osc(t-FACE-.1,28,7),brow=.66,sweat=1,sq=1+.04*math.sin(t*60)-.10*q)
# ---------------- camera: x, y, z, width of the picture, pitch, yaw ----------------
FOV=.42;VIEW=[0]*6
A_=(-8.15,2.35,0,4.9,.07,0)
def cam(t):
    L=lift(t)
    if t>=HIT: return np.array(A_,float)
    if t<S2: return keys(t,(0,A_),(CH1-.1,(-8.0,2.3,0,4.7,.07,0)),(CH1+.08,(-7.95,2.0,0,4.9,.08,0)),(SLIDE,(-7.9,1.85,0,4.7,.08,0)),(TURN,(-7.7,1.75,0,5.0,.09,0)),(S2,(-7.45,1.65,0,4.8,.09,0)))
    if t<RUN: return keys(t,(S2,(-4.65,2.55,0,6.2,.07,0)),(CH2-.08,(-4.65,2.4,0,6.0,.07,0)),(CH2+.08,(-4.6,2.2,0,6.1,.07,0)),(RUN,(-4.2,2.0,0,5.5,.09,0)))
    if t<STOP: u=(t-RUN)/(STOP-RUN);e=io(seg(t,RUN,RUN+.25));return np.array([mix(-4.2,mix(PX[1]+.5,PX[2],u)-.95,e),mix(2.0,2.15,e),0,mix(5.5,5.3,e),.08,.0])
    if t<WIDE: return keys(t,(STOP,(PX[2]-.95,2.15,0,5.3,.08,0)),(CH3-.34,(PX[2]-.35,1.75,0,4.2,.08,0)),(CH3-.12,(6.3,4.7,0,6.7,.04,0)),(CH3+.14,(6.2,4.6,0,6.6,.04,0)),(SPL,(6.0,2.0,0,5.0,.08,0)),(G1,(6.3,1.9,0,4.8,.10,0)),(WIDE,(6.6,2.0,0,5.4,.12,0)))
    if t<S6: return keys(t,(WIDE,(6.,1.5,0,13,.16,0)),(WIDE+.42,(3.2,5.2,0,30,.15,0)),(S6,(3.6,7.2,0,27,.13,0)))
    x=PX[2];k=keys(t,(S6,(x+.25,2.75,0,5.3,.05,0)),(POKE,(x+.15,2.45,0,4.7,.05,0)),(UP,(x,2.45,0,4.5,.05,0)),(CLANG-.13,(x,2.7,0,4.3,.05,0)),(CLANG+.05,(x,2.9,0,5.2,.05,0)),(OPEN,(x,2.5,0,4.9,.05,0)),(JOY,(x,2.55,0,4.5,.05,0)),(COIN,(x+.05,2.7,0,5.2,.05,0)),(CLND,(x+.35,1.95,0,4.4,.07,0)),(TURNP,(x+.15,1.9,0,4.1,.07,0)),(SEEN-.08,(x,1.95,0,3.7,.07,0)),(SEEN+.08,(x,2.9,0,5.2,.06,0)),(HUP,(x,3.0,0,5.1,.06,0)),(HUP+.3,(x,3.45,0,5.6,.06,0)),(HIT-.13,(x,3.1,0,5.1,.06,0)),(HIT,(x,2.9,0,4.9,.06,0)))
    k[1]+=L;return k
SHK=((CH1,60,7),(CH2,60,7),*[(h,36,10) for h in CHR],(CH3,40,8),(SPL,26,9),(G1,70,7),(G2,90,7),(POKE,8,10),(CLANG,95,5),(CLND,6,12),(SEEN,16,8),(HIT,80,8))
def shk(t):
    v=np.zeros(2)
    for h,a,d in SHK:
        if 0<=t-h<1.2: v+=a*math.exp(-(t-h)*d)*np.array([.5*math.sin((t-h)*83+1),math.cos((t-h)*71)])
    r=5*(t<CH1)+5*(t>=HIT)+5*win(t,RUN,STOP)+10*win(t,WIDE,WIDE+.8,.05,.4)+4*win(t,SHUT,CLANG,.2,.01)+6*win(t,HUP,HIT,.2,.01);tl=t if t<HIT else t-TEND;return v+r*np.array([math.sin(tl*97),math.cos(tl*83)])
def setup(t):
    x,y,z,ww,p,yw=cam(t);VIEW[:]=[x,y,z,ww,p,yw];LK[0]=min(1.25,max(.42,(4.4/ww)**.75));h=ww*16/9;tl=t if t<HIT else t-TEND;ro=.045*math.sin(tl*5+.9)*(1-seg(t,CH1-.05,CH1) if t<3 else float(t>=HIT))+.03*math.sin(t*9)*win(t,RUN,STOP,.2)+.05*math.sin(t*3)*win(t,SHUT,CLANG,.2,.01)-.05*win(t,HUP,HIT,.2,.01)
    f=s.cam_frame([0,0,0],h/2/math.tan(FOV/2),p,yw,FOV,46,ext=max(4.6,min(h*.60,26)),light=(-.45,.90,.62),shake=shk(t),roll=ro);f.R=1e-4;return f,V3(x,y,z),ro
# ---------------- the wall behind it all: a nursery paper with clouds ----------------
def paper():
    if 'pap' not in _c:
        S_=40;W,H=24*S_,20*S_;im=Image.new('RGB',(W*2,H*2),(92,190,250));d=ImageDraw.Draw(im)
        for i in range(0,W*2,8*S_): d.rectangle((i,0,i+4*S_-1,H*2),fill=(104,198,252))
        for x,y,r in((5,5,1.5),(17,15,1.5),(15.5,4,1.05),(4.5,14.5,1.05)):
            for a,b,q in((-1.25,.2,.72),(0,-.25,1.),(1.25,.2,.75),(.5,.3,.7),(-.55,.3,.7)): u,v,w=(x+a*r)*2*S_,(y+b*r)*2*S_,q*r*2*S_;d.ellipse((u-w,v-w,u+w,v+w),fill=(240,250,255))
        _c['pap']=np.asarray(im.resize((W,H),Image.LANCZOS))
    return _c['pap']
def back(f,c,t,W,H):
    """the wall is the plane z=-34, the table cloth the plane under the plate"""
    Y,X=np.mgrid[0:H:2,0:W:2].astype(np.float32);a=(X-f.cx)/f.focal;b=-(Y-f.cy)/f.focal;r,u,w=(np.array(q[:],np.float32) for q in(f.r,f.u,f.f));d=[r[k]*a+u[k]*b+w[k] for k in range(3)];e=np.array(f.cam[:],np.float32)+c.astype(np.float32);k=(-34-e[2])/d[2];x=e[0]+d[0]*k;y=e[1]+d[1]*k;P=paper();q=P.shape;im=cv2.remap(P,((x*40)%q[1]).astype(np.float32),((-y*40)%q[0]).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype(np.float32)
    if WIDE<=t<S6:
        k2=(-md.HC-.5-e[1])/np.minimum(d[1],-1e-4);x2=e[0]+d[0]*k2;z2=e[2]+d[2]*k2;m=(y<-md.HC-.5+0)[...,None]|((z2>-34)&(d[1]<-1e-3))[...,None];ch=((np.floor(x2/5)+np.floor(z2/5))%2)[...,None];cl=np.where(ch>0,np.array([255,112,120],np.float32),np.array([255,236,232],np.float32));rr=np.hypot(x2+1,z2-1)[...,None];cl=cl*(1-.35*np.clip((19-rr)/5,0,1));im=np.where(m,cl,im)
    return cv2.resize(im,(W,H),interpolation=cv2.INTER_LINEAR)
def bang(im,p,r,a,seed=0,col=((255,255,255),(255,240,110),(255,90,60))):
    k=[1.0,1.18,.80][min(2,int(a*30+.01))];g=np.random.default_rng(seed+int(a*30+.01))
    for sc,c in((1.22,(70,16,48)),(1.12,col[2]),(.86,col[1]),(.52,col[0])):
        n=13;P=[(p[0]+math.cos(i*pi/n)*r*k*sc*(1. if i%2==0 else .56)*g.uniform(.86,1.14),p[1]+math.sin(i*pi/n)*r*k*sc*(1. if i%2==0 else .56)*g.uniform(.86,1.14)) for i in range(2*n)];cv2.fillPoly(im,[np.int32(np.clip(np.array(P),-3e4,3e4)*16)],c,cv2.LINE_AA,4)
def rays(im,t,k,c=(.5,.45),co=(255,250,226)):
    H,W=im.shape[:2];tl=t if t<HIT else t-TEND;g=np.random.default_rng(int(round((tl+2)*30))//2);ov=np.zeros((H,W),np.uint8);c=np.array([W*c[0],H*c[1]])
    for i in range(34): a=g.random()*2*pi;r0=g.uniform(.62,.86)*W;d=np.array([math.cos(a),math.sin(a)*1.35]);n=np.array([-d[1],d[0]]);w=g.uniform(.008,.024)*W;p=c+d*r0;q=c+d*W*1.6;cv2.fillConvexPoly(ov,np.int32([p*16,(q+n*w)*16,(q-n*w)*16]),255,cv2.LINE_AA,4)
    A=(ov.astype(np.float32)/255*.8*k)[...,None];return im*(1-A)+np.array(co,np.float32)*A
def base(t):
    f,c,ro=setup(t);H,W=s.GH,s.GW;_tn[0]=0;ins=cast(t);C=T(-c[0],-c[1],-c[2]);seen=set()
    for i in ins:
        if id(i) in seen: continue
        seen.add(id(i));m=np.eye(4);m[:3]=np.array(i['m']).reshape(3,4);i['m']=(C@m)[:3].ravel()
    pj=lambda P:(lambda q:np.array([f.cx+f.focal*q@np.array(f.r[:])/(q@np.array(f.f[:])),f.cy-f.focal*q@np.array(f.u[:])/(q@np.array(f.f[:]))]))(np.array(P)-c-np.array(f.cam[:]));_c['pj']=pj
    bg=back(f,c,t,W,H);dk=.50*win(t,SHUT-.1,CLANG,.3,.01)+.34*win(t,TURNP,HIT+.05,.3,.01);red=1. if t<CH1 or t>=HIT else win(t,CH2-.22,CH2+.02,.05,.01)+win(t,HUP,HIT+.05,.2,.01)
    if dk>0: bg=bg*(1-dk*np.array([.80,.92,.70],np.float32))
    if red>0: bg=bg*(1-.0*red)+(np.array([255,64,70],np.float32)*(bg.mean(2,keepdims=True)/215)-bg)*.88*min(1,red)
    b=.8*red+.9*win(t,CLANG,OPEN,.01,.3)+.7*win(t,JOY,COIN,.1)+.8*win(t,WIDE+.3,S6,.2,.02)+.9*win(t,SEEN,HUP,.03)
    if b>.02: bg=rays(bg,t,min(1,b),co=(255,206,120) if red>0 else (255,250,226))
    im,he=s.render(f,ins);h=he.astype(np.float32)[...,None]/255;a=im.astype(np.float32);e=(h>0)&(h<1);a=np.where(e,cv2.erode(im,np.ones((3,3),np.uint8)).astype(np.float32),a)
    if dk>0:
        Y,X=np.mgrid[0:H,0:W].astype(np.float32);p=pj(V3(PX[2],lift(t)+1.4,PZ));l=np.exp(-(((X-p[0])/(W*.50))**2+((Y-p[1])/(W*.62))**2)**1.3)[...,None];a=a*(1-dk*np.array([.72,.80,.56],np.float32)*(1-l))
    im=np.ascontiguousarray(np.clip(bg*(1-h)+a*h,0,255).astype(np.uint8))
    for h_,P_,r in((CLANG,V3(PX[2],lift(t)+2.66*CS,PZ+1),.46),(HIT,V3(PX[2],lift(HIT-.01)+2.6,PZ+1),.9)):
        if -1e-6<=t-h_<.095: bang(im,pj(P_) if h_<HIT else np.array([W*.5,H*.5]),W*r*(1 if h_<HIT else 1.9),t-h_,int(h_*100))
    return im
# ---------------- words ----------------
def words(lines,size,key):
    if key not in _c:
        S=2;im=Image.new('RGBA',(1080*S,620*S),(0,0,0,0));d=ImageDraw.Draw(im);y=300*S-(len(lines)-1)*size*S*.54
        for tx,c in lines: f=ImageFont.truetype(md.FONT,int(size*S*(1.0 if len(tx)<10 else .86)));d.text((540*S,y+10*S),tx,font=f,anchor='mm',fill=(40,8,44,255),stroke_width=17*S,stroke_fill=(40,8,44,255));d.text((540*S,y),tx,font=f,anchor='mm',fill=c,stroke_width=3*S,stroke_fill=c);y+=size*S*1.10
        _c[key]=np.asarray(im.resize((1080,620),Image.LANCZOS)).astype(np.float32)
    return _c[key]
def put(im,q,x,y,k,rot=0):
    if k<.02: return im
    H,W=im.shape[:2];z=k*W/1080;M_=cv2.getRotationMatrix2D((q.shape[1]/2,300 if q.shape[0]==620 else q.shape[0]/2),-rot,z);M_[:,2]+=np.array([x*W-q.shape[1]/2,y*H-(300 if q.shape[0]==620 else q.shape[0]/2)]);q=cv2.warpAffine(q,M_,(W,H),flags=cv2.INTER_AREA if z<1 else cv2.INTER_LINEAR);A=q[...,3:]/255;return (im*(1-A)+q[...,:3]*A).astype(np.uint8)
def bubbleimg(tx,col,w=620):
    if tx not in _c:
        S=3;im=Image.new('RGBA',(w*S,420*S),(0,0,0,0));d=ImageDraw.Draw(im);ik=(44,14,60,255);f=ImageFont.truetype(md.FONT,(146 if len(tx)<7 else 118)*S);m=w*S//2
        for g,c in((0,ik),(13*S,(255,255,255,255))): d.rounded_rectangle((20*S+g,20*S+g,(w-20)*S-g,280*S-g),(110*S-g),fill=c);d.polygon([(m-60*S+g*1.3,262*S-g),(m+60*S-g*1.3,262*S-g),(m,395*S-g*2.4)],fill=c)
        d.text((m,148*S),tx,font=f,anchor='mm',fill=col);_c[tx]=np.asarray(im.resize((w,420),Image.LANCZOS)).astype(np.float32)
    return _c[tx]
def hud(im,t):
    tl=t if t<HIT else t-TEND;pop=lambda a:min(1.,eo(seg(a,0,.10)))*(1+.18*osc(a-.06,34,9))
    if tl<1.72 and not HIT<=t<HIT+.095: im=put(im,words([('ONE OF US',(255,255,255,255)),('IS NOT CAKE',(255,226,60,255))],118,'w1'),.5,.125,(1+.05*osc(tl-CH1,34,7))*(1-ei(seg(tl,1.60,1.72))),-2+.6*math.sin(tl*13))
    if POKE-.30<=t<UP+.1: im=put(im,bubbleimg('CAKE?',(238,90,20,255)),.40,.135,.80*pop(t-POKE+.30)*(1-seg(t,UP,UP+.1)),-3+2*math.sin(t*9))
    if JOY<=t<COIN+.05: im=put(im,bubbleimg('NOT CAKE!',(238,36,92,255),800),.5,.20,.98*pop(t-JOY)*(1-seg(t,COIN-.05,COIN+.05)),3*math.sin(t*13))
    return im
ZH=[(CH1,.09),(CH2,.09),*[(h,.05) for h in CHR],(CH3,.06),(G1,.06),(G2,.10),(CLANG,.16),(JOY,.05),(SEEN,.07),(TURNP+.18,.05)]
CUTS=(S2,RUN,WIDE,S6,HIT)
def final(t):
    im=base(t);H,W=im.shape[:2];z=1.
    for h,am in ZH:
        a=t-h
        if 0<=a<.5: z=max(z,1+am*math.exp(-a*11))
    if any(-1e-6<=t-h<.032 for h in(CH1,CH2,G2,CLANG)): im=cv2.addWeighted(im,.55,np.full_like(im,255),.45,0)
    if z>1.002: im=cv2.warpAffine(im,np.float32([[z,0,W*.5*(1-z)],[0,z,H*.5*(1-z)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    dt=1/60.
    if not any(t-dt-1e-6<=c<=t+dt+1e-6 for c in CUTS) and t<HIT and not(RUN<t<STOP):
        d=(cam(t+dt)-cam(max(0,t-dt)))[:2]/cam(t)[3]*W*.5;n=float(np.hypot(*d))
        if n>W*.012 and not WIDE<t<S6:
            n=min(n,W*.07);k=int(n)|1;K=np.zeros((k,k),np.float32);u=d/np.hypot(*d);cv2.line(K,tuple(np.int32(np.round((k-1)/2-u*np.array([1,-1])*(k-1)/2))),tuple(np.int32(np.round((k-1)/2+u*np.array([1,-1])*(k-1)/2))),1.,1);im=cv2.filter2D(im,-1,K/K.sum())
    if 'v' not in _c: Y,X=np.mgrid[0:H,0:W].astype(np.float32);_c['v']=(1-.16*np.clip(np.hypot((X/W-.5)*1.1,Y/H-.5)/.72,0,1)**2.6)[...,None].astype(np.float32)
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
