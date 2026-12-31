"""What can stop this rhino? He runs through twelve walls, brakes in front of a small door that says WC, and waits.
Then there is no paper: the empty tube ends up on his horn, he goes to look for some, and the wall he leaves through is the first frame.
One long house along x (rooms.py). The back wall and the floor are painted pictures looked up per pixel along the camera ray; the renderer draws them white, so the 3D shadows fall on them."""
import sys,math,subprocess,numpy as np,cv2,ctypes as ct
import models as md, rooms as rm
import scene as s
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,norm
from scipy.interpolate import PchipInterpolator
from PIL import Image,ImageDraw,ImageFont
FPS=30;pi=math.pi;V3=lambda *a:np.array(a,float);H_=NOFOG|HERO;C_=H_|CAST;FL=H_|NOINK|FLAT|NOSHADOW
c01=lambda x:min(1.,max(0.,x));seg=lambda t,a,b:c01((t-a)/(b-a));io=lambda x:x*x*(3-2*x);eo=lambda x:1-(1-x)**3;ei=lambda x:x**3;mix=lambda a,b,u:a+(b-a)*u
osc=lambda a,w=24,d=8:0. if a<=0 else math.exp(-a*d)*math.sin(a*w)
win=lambda t,a,b,d=.1,e=None:min(io(seg(t,a,a+d)),1-io(seg(t,b-(e or d),b)))
def keys(t,*k):
    if t<=k[0][0]: return np.asarray(k[0][1],float)
    for (a,x),(b,y) in zip(k,k[1:]):
        if t<=b: return np.asarray(x,float)+(np.asarray(y,float)-np.asarray(x,float))*io((t-a)/(b-a))
    return np.asarray(k[-1][1],float)
# ---------------- the clock ----------------
FREEZE=3.0;TIP=3.30;GO=4.42;ROAR=4.98;LEAP=5.52;STOP=8.02;KN=(8.42,8.62);FRONT=8.92;CLICK=10.05;OPEN=10.12;OUT=11.28;ZIP=11.36;SLAM=11.62;IN=12.02;SEE=12.62;TOSS=13.02;RING=13.30;RAGE=13.62;CHG=13.98;TEND=14.4;NF=432
HIT=[0.,1.40,2.50,4.80,6.12,6.34,6.54,6.72,6.88,7.03,7.17,7.30]
NOSE=2.95   # from the middle of the rhino to the tip of his horn when he charges
_k=[(-.05,-1.6),(0,-1.15)]+[(HIT[i],rm.WALLS[i][0]-NOSE) for i in(1,2)]+[(FREEZE,17.4),(TIP,17.5),(GO,20.9),(HIT[3],27-NOSE)]+[(HIT[i],rm.WALLS[i][0]-NOSE) for i in range(4,12)]+[(7.55,57.4),(STOP,60.05),(9.,60.05)]
_X=PchipInterpolator([a for a,_ in _k],[b for _,b in _k])
def X(t):
    if t<9: return float(_X(t))
    if t<ZIP: return 60.05
    if t<IN: return 60.05+34*max(0,t-ZIP-.05)**1.25*1.6
    return -2.75-.35*io(seg(t,RAGE,CHG))+1.95*ei(seg(t,CHG,TEND))
V_=lambda t:(X(t+.01)-X(t-.01))/.02 if not(abs(t-IN)<.02) else 0.
# the gallop: one stride every 3.4 units, legs in step with the ground
def phase(t):
    if t<9: return X(t)/3.4*2*pi
    return X(t)/2.2*2*pi
SIM=[rm.simulate(k,power=(1.5,.9,.75,1.,1.,1,1,1,1,1,1,1.25)[k],out=(2.3,1.,1.7,1,1,1,1,1,1,1,1,1)[k]) for k in range(12)]
# ---------------- helpers ----------------
_tn=[0];LK=[1.];_c={}
sc3=lambda G:abs(np.linalg.det(G[:3,:3]))**(1/3)
def tube(P,r,vc,**f):
    i=_tn[0]%md.NT;_tn[0]+=1;v,t=md.tubemesh(P,r,vc);s.L.set_mesh(md.ID['tube%d'%i],len(v),v.ctypes.data_as(ct.c_void_p),len(t),t.ctypes.data_as(ct.c_void_p));return I('tube%d'%i,T(),**f)
def bez(a,b,c,n=16): u=np.linspace(0,1,n)[:,None];return a*(1-u)**2+2*b*u*(1-u)+c*u*u
def spl(P,n=40):
    from scipy.interpolate import CubicSpline
    P=np.asarray(P,float);u=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))];return CubicSpline(u,P)(np.linspace(0,u[-1],n))
def ap(M,p): return (M@np.r_[p,1.])[:3]
def F(sh,line,rim=.4,**k): return dict(shade=sh,line=line*LK[0],flags=C_,rim=rim,**k)
def eye(e,r,gx=0,gy=0,ps=1.,lid=0,lidr=0,lc=(1,1,1),ls=(.8,.6,.7),line=3.2,blink=0,ec=(1,1,1),pc=(.10,.06,.15)):
    line*=LK[0]
    if blink: return [I('ball',e@Sc(r,r*1.1,r*.6),lc,ls,line,H_|NOSHADOW,rim=0)]+[I('blob',e@T(k*r*.17,-r*.25*(1-(k/5)**2)*(1 if blink==1 else -1),r*.62)@Sc(r*.15,r*.11,r*.12),(.16,.07,.14),(1,1,1),0,FL) for k in range(-5,6)]
    g=e@T(gx*r*.42,gy*r*.42,r*.40)@R(roty(gx*.35)@rotx(-gy*.35));o=[I('ball',e@Sc(r,r*1.10,r*.60),ec,shade=(.84,.84,.97),line=line,flags=H_|NOSHADOW,rim=0)]
    o+=[I('ball',g@Sc(.52*r*ps,.62*r*ps,.27*r),pc,(1,1,1),0,FL),I('ball',g@T(-.17*r*ps,.25*r*ps,.25*r)@Sc(.19*r*ps,.21*r*ps,.06*r),line=0,flags=FL)]
    if lid>0: o.append(I('lid',e@R(rotz(lidr))@T(0,r*1.12*(1-1.5*lid),0)@Sc(r*1.07,r*1.36,r*.74),lc,ls,line*.8,H_|NOSHADOW,rim=0))
    return o
def drops(G,pts,t,r=.05,sp=1.7):
    o=[]
    for i,(a,b,c) in enumerate(pts): w=(t*sp+i*.37)%1;o.append(I('ball',G@T(a*(1+.35*w),b+.35*w-.55*w*w,c)@Sc(r,r*1.5,r),(.55,.88,1),(.8,.9,1),2.4*LK[0],H_|NOSHADOW,rim=0,spec=.5))
    return o
def puffs(o,p,a,n,r,col=(1,.96,.92),seed=0,up=1.,sh=(.8,.72,.86)):   # a cloud that blows up and shrinks, a = 0..1
    if not 0<a<1: return
    g=np.random.default_rng(seed)
    for i in range(n):
        d=norm(g.normal(size=3)*V3(.8,1,1.2));k=r*g.uniform(.35,.6)*math.sin(pi*min(1,a**.55))*(1-.3*a);o.append(I('puff',T(*(p+d*r*(.5+1.6*eo(a))*V3(1,.8,1)+V3(0,up*a,0)))@Sc(max(.01,k)),col,sh,3*LK[0],H_|NOSHADOW,rim=0))
RED=V3(1.,.235,.165);BLUE=V3(.45,.70,1.)
def rhino(G,t,ph=0,run=0,tip=0,cross=0,hop=0,col=RED,hp=0,hy=0,hr=0,pitch=0,m='rteeth',gx=0,gy=0,ps=.6,es=1.,lid=.45,ang=.5,blink=0,sq=1.,sweat=0,cheek=0,tubeon=None,shake=0,ears=0,sit=0):
    c=tuple(np.clip(col,0,1));sh=(.62,.42,.62) if col[0]>col[2] else (.62,.66,.86);f=dict(col=c,**F(sh,4.8));k=1.;o=[]
    bob=run*.16*math.sin(ph*1.+.6)+tip*.16+hop;G0=G;qx=shake*math.sin(t*61)
    B=G@T(qx,bob,0)@T(0,1.2,-.2)@R(rotx(pitch+run*.13*math.sin(ph-.5)))@T(0,-1.2,.2)@Sc(1/math.sqrt(sq),sq,1/math.sqrt(sq));o.append(I('rbody',B,**f))
    for g in(-1,1):
        for fr in(1,0):
            a=ph+g*.45+(0 if fr else pi*.95);bz=.78 if fr else -1.18;bx=.47 if fr else .50
            z=bz+run*.95*math.cos(a);y=run*max(0,math.sin(a))*.75
            if tip: w=(ph/pi*1.+(g>0)*.5+(0 if fr else .5))%1;z=bz+tip*.42*(w/.45*2-1 if w<.45 else 1-(w-.45)/.55*2);y=tip*(.62*math.sin(pi*w/.45) if w<.45 else 0)
            x=g*bx
            if cross and fr: x=mix(x,-g*.24,cross);z=mix(z,bz+.17*g+.12,cross)
            if cross and not fr: x=mix(x,g*.36,cross)
            p=V3(x,y+hop*.8,z);rx=(-.9*max(0,math.sin(a)) if run else 0) + (.55 if tip and y<.05 else 0)
            if sit and fr: p=V3(g*.52,1.02+.03*math.sin(t*9),1.35);rx=-1.1
            u=ap(B,V3(g*(.50 if fr else .52),1.15,bz+(.0 if fr else .05)));q=ap(G0,p);kn=(u+q)/2+(ap(G0,V3(0,0,.22 if fr else -.22))-ap(G0,V3(0,0,0)));o.append(tube(bez(u,kn,q+V3(0,.18,0),12),np.linspace(.35,.25,12),(255,255,255),**f));o.append(I('rfoot',T(*q)@R(G0[:3,:3]@rotx(rx))@Sc(.98),**f))
    w=.6*math.sin(ph*2 if run else t*(14 if hop else 5));P=np.array([ap(B,V3(w*.35*u,1.55+.32*math.sin(u*2.2),-1.68-.62*u)) for u in np.linspace(0,1,10)]);o.append(tube(P,np.linspace(.09,.05,10),(255,255,255),**f));o.append(I('blob',T(*P[-1])@Sc(.13),(.35,.10,.16),(.7,.6,.8),3*LK[0],C_,rim=0))
    hd=B@T(0,1.92,1.18)@R(rotz(hr)@roty(hy)@rotx(hp))@Sc(1.12);o.append(I('rhead',hd,**f));o.append(I(m,hd,line=0,flags=FL,rim=0))
    if cheek>0:
        for g in(-1,1): o.append(I('blob',hd@T(g*.42,-.40,.72)@Sc(.30*cheek),**f))
    hn=hd@T(0,.08,1.02)@R(rotx(.62));o.append(I('horn',hn,**F((.80,.62,.66),4.2,.5,spec=.6)));o.append(I('horn2',hd@T(0,.34,.58)@R(rotx(.25)),**F((.80,.62,.66),3.6,.5)))
    if tubeon is not None: o.append(I('roll',hn@T(0,.42+tubeon,-.05)@R(rotx(-.18)@roty(t*2))@Sc(.80),**F((.66,.54,.60),4.)))
    for g in(-1,1):
        o.append(I('rear',hd@T(g*.42,.50,-.22)@R(rotz(-g*(.45+ears*.5+.12*math.sin(ph+g)*run))@roty(-g*.3)@rotx(-.5*run-.2))@Sc(1.05),**f))
        o+=eye(hd@T(g*.37,.27,.36)@R(roty(g*.52)@rotx(-.12)),.265*es,gx,gy,ps,lid,-g*ang,c,sh,3.4,blink)
    if sweat: o+=drops(hd,((-.72,.55,-.2),(.72,.5,-.2),(-.85,.1,-.3),(.85,.15,-.3),(-.5,.9,-.1),(.5,.95,-.1)),t,.075*sweat,2.2)
    return o,hd,hn
# ---------------- the neighbours ----------------
def flamingo(G,t,spin=0,dizzy=0,look=None,scare=0):
    f=F((.70,.44,.72),4.4);B=G@T(0,2.05,0)@R(roty(spin));o=[I('fbody',B,**f)];bd=lambda p:ap(B,p)
    hd_=V3(.0,1.42+.05*math.sin(t*5),.50);P=spl([V3(0,.1,.45),V3(0,.30,.86),V3(0,.78,.70),V3(0,1.10,.38),hd_],30);o.append(tube([bd(p) for p in P],np.linspace(.17,.12,30),md.FP,**f))
    hd=B@T(*hd_)@R(roty(0 if look is None else look)@rotx(.1-.4*scare))@Sc(1.25);o.append(I('fhead',hd,**f))
    for g in(-1,1): o+=eye(hd@T(g*.15,.10,.13)@R(roty(g*.8)),.135*(1+.4*scare),math.cos(t*22)*dizzy,math.sin(t*22)*dizzy,.5,line=2.6)
    a=bd(V3(.10,-.3,0));b=ap(G,V3(.10,.05,0));o.append(tube(bez(a,(a+b)/2,b,8),.055,(255,120,150),**f));o.append(I('ffoot',T(*b)@R(G[:3,:3]@roty(spin)),**f))
    a=bd(V3(-.12,-.3,0));b=bd(V3(-.42,-1.0,.35));c=bd(V3(-.02,-1.05,.05));o.append(tube(np.r_[bez(a,(a+b)/2,b,6),bez(b,(b+c)/2,c,6)[1:]],.055,(255,120,150),**f))
    for g in(-1,1): u=bd(V3(g*.38,.12,.1));v=bd(V3(g*(1.25-.5*dizzy*0),.60+.5*scare,.1));o.append(tube(bez(u,(u+v)/2+V3(0,.1,0),v,10),np.linspace(.20,.05,10),(255,70,140),**f))
    return o
def octo(G,t,up=0,m='osm',gx=0,gy=0,es=1.,bars=1,flip=0):
    f=F((.58,.46,.82),4.8);b=.05*math.sin(t*6);B=G@T(0,1.15+b,0);o=[]
    hd=B@R(rotx(-.05));o+=[I('ohead',hd,**f),I(m,hd,line=0,flags=FL,rim=0)]
    for g in(-1,1): o+=eye(hd@T(g*.25,.13,.50)@R(roty(g*.35)),.20*es,gx,gy,.6,line=3.)
    for i in range(8):
        a=(i+.5)/8*2*pi;d=V3(math.sin(a),0,math.cos(a));p0=ap(B,d*.36+V3(0,-.25,0));hold=i in(1,2,5,6)
        if hold:
            sx=1 if d[0]>0 else -1;hi=1 if i in(1,6) else 0;q=V3(sx*(1.10+.12*hi+.1*math.sin(t*7+i)),mix(1.10+.75*hi,2.45+.45*hi,up)+.08*math.sin(t*(8+20*up)+i),.35);p2=ap(G,q);p1=ap(G,V3(sx*1.15,.55+.8*up,.35))
            if bars: o.append(I('bar',T(*p2)@R(G[:3,:3]@rotz(sx*.2))@T(0,.16,0)@Sc(.62,.28,.32),**F((.80,.58,.50),3.4,.4,spec=.6)))
        else: p1=ap(G,d*.95+V3(0,.75,0));p2=ap(G,d*(1.25+.06*math.sin(t*5+i))+V3(0,.10,0))
        o.append(tube(bez(p0,p1,p2,16),np.linspace(.21,.07,16),md.OC,**f))
    return o
def beast(G,t,op=1,m='bo',arms=0,gx=0,gy=0,es=1.,blink=0,legs=0,pac=0,tremble=0,ps=.55):
    """arms: 0 down, 1 up. legs: 1 pulled up"""
    k=sc3(G);f=F((.50,.66,.60),5.2);G=G@T(.03*tremble*math.sin(t*63),0,0);o=[I('beast%d'%op,G,**f)]
    if op: o+=[I('bfang',G,**F((.82,.74,.86),3.2,.2)),I('btong',G@T(0,2.62+.05*math.sin(t*31),.62)@R(rotx(.25)),**F((.80,.5,.72),4,.4,spec=.5))]
    else: o.append(I(m,G,line=0,flags=FL,rim=0))
    for g in(-1,1):
        o+=eye(G@T(g*.62,4.68,.62)@R(roty(g*.18)),.44*es,gx,gy,ps,0 if not op else .30,-g*.45,(.44,.84,.24),(.5,.66,.6),4.2,blink,ec=(1,.96,.55))
        o.append(I('bhorn',G@T(g*1.10,4.45,-.1)@R(rotz(-g*.75)),**F((.80,.6,.6),4.)))
        o.append(I('bfoot',G@T(g*.75,.0+legs*.55,.25+legs*.5)@R(roty(g*.25)@rotx(-legs*.9)),**f))
        a=ap(G,V3(g*1.35,2.7,0));b=ap(G,mix(V3(g*1.75,1.5,.9),V3(g*2.0,4.6+.12*math.sin(t*20+g)*(1-tremble),.7),arms));o.append(tube(bez(a,(a+b)/2+V3(0,-.1,0)+ (G[:3,:3]@V3(g*.55,0,0)),b),np.linspace(.40,.30,16)*k,md.GR,**f));o.append(I('bclaw',T(*b)@R(G[:3,:3]/k@rotz(-g*.15))@Sc(1.05*k),**F((.6,.66,.66),4.4)))
    return o
def crib(G,t,wake=0):
    o=[];f=F((.74,.60,.80),3.4,.3);c=(1,.96,.90)
    o.append(I('box',G@T(0,.55,0)@Sc(1.9,.16,1.1),c,**f));o.append(I('box',G@T(0,.80,0)@Sc(1.75,.36,1.),(.52,.72,1.),**f))
    b=G@T(0,.72,0)@R(roty(.0))@Sc(.33);o+=beast(b,t,0,'bo' if wake else 'bzz',arms=0,blink=0 if wake else 1,es=1.1)
    if not wake: r=.13+.10*math.sin(t*4.2)**2;p=ap(b,V3(.9,3.35,1.3));o.append(I('ball',T(*p)@Sc(r),(.62,.90,1),(.85,.94,1),2.6*LK[0],H_|NOSHADOW,rim=.5,spec=.8))
    for x in(-.95,.95):
        for z in(-.55,.55): o.append(I('box',G@T(x,.65,z)@Sc(.12,1.3,.12),c,**f));o.append(I('ball',G@T(x,1.36,z)@Sc(.11),(1,.80,.35),**f))
    for z in(-.55,.55):
        o.append(I('box',G@T(0,1.06,z)@Sc(1.9,.09,.09),c,**f))
        for i in range(7): o.append(I('box',G@T(-.72+.24*i,.82,z)@Sc(.06,.45,.06),c,**f))
    return o
def tortoise(G,t,w=0,look=0):
    f=F((.62,.66,.62),3.8);o=[I('shell',G@T(0,.05,0),**F((.66,.50,.60),4.2)),I('tskin',G@T(0,.05,0),**f)]
    for g in(-1,1):
        for z in(.28,-.30): a=w*9+g*1.5+z*4;o.append(I('blob',G@T(g*.30,.08+.05*max(0,math.sin(a)),z+.08*math.cos(a))@Sc(.10,.13,.12),(.70,.84,.43),**f))
    hd=G@T(0,.46,.64)@R(roty(look));a=ap(G,V3(0,.22,.40));o.append(tube(bez(a,a*.4+ap(hd,V3(0,-.1,-.1))*.6,ap(hd,V3(0,0,0)),8),.085,md.A(180,214,110),**f));o+=[I('thead',hd,**f),I('tcap',hd@T(0,.02,0),**F((.7,.7,.85),3.2))]
    for g in(-1,1): o+=eye(hd@T(g*.10,.03,.12)@R(roty(g*.4)),.075,0,.1,.7,lid=.42,lc=(.70,.84,.43),line=2.)
    # a full roll under his arm would be cruel. He has one
    o.append(I('full',G@T(-.02,.68,-.10)@R(rotz(pi/2))@Sc(.36),**F((.80,.78,.92),3.2,.2)))
    return o
# ---------------- camera ----------------
def cam(t):
    """target x y z, width of the picture, yaw, pitch, lens, height of the target in the picture"""
    x=X(t);V=lambda dx,y,z,w,ya,pi_,fo,cy:np.array([x+dx,y,z,w,ya,pi_,fo,cy])
    f0=np.array([1.35,1.66,0,2.65,1.32,.0,.95,.56]);g0=np.array([-.75,1.85,-.12,3.1,1.32,.03,.95,.56])
    if t>=IN: return keys(t,(IN,g0),(SEE,g0+[0,0,-.1,-.2,0,0,0,0]),(TOSS,g0+[0,.05,-.1,-.3,0,0,0,0]),(RING,g0+[0,.25,0,.0,0,0,0,0]),(RAGE,g0+[0,.15,.1,-.4,0,0,0,0]),(CHG,g0+[0,-.05,.12,-.35,0,0,0,0]),(TEND,g0+[.75,-.12,.05,-.35,0,0,0,0]))
    if t>=FRONT and t<CLICK: return keys(t,(FRONT,V(2.0,1.7,0,4.7,pi/2-.10,.40,.95,.68)),(CLICK,V(2.1,1.7,0,3.75,pi/2-.02,.40,.95,.69)))
    door=V(2.25,1.5,.1,5.0,-.80,.10,.5,.56)
    if t>=CLICK: x=60.05;return keys(t,(CLICK,V(2.3,1.45,.1,4.8,-.80,.10,.5,.56)),(OUT,V(2.25,1.40,.1,4.1,-.80,.12,.5,.56)),(ZIP,V(2.25,1.40,.1,4.1,-.80,.12,.5,.56)),(SLAM,V(2.4,1.6,.1,5.0,-.80,.10,.5,.56)),(IN,V(2.4,1.5,.1,4.8,-.80,.10,.5,.56)))
    side=V(1.30,1.85,0,5.05,.52,.13,.5,.58);cas=V(2.6,2.95,-.2,7.7,-.42,.06,.62,.56)
    a=V(2.5,1.66,0,2.65,1.32,.0,.95,.56)
    return keys(t,(0,a),(.30,a+[.2,.09,0,.9,-.05,0,0,0]),(.98,side),(FREEZE-.1,side),(TIP,V(1.9,1.75,-.3,5.0,.28,.14,.5,.58)),(GO,V(1.0,1.75,-.3,4.8,.28,.14,.5,.58)),(HIT[3],side+[.3,0,0,.2,0,0,0,0]),(HIT[3]+.10,side+[.6,0,0,.3,0,0,0,0]),(ROAR+.16,cas),(LEAP,cas+[-.2,0,0,-.4,0,0,0,0]),(LEAP+.30,cas+[-.4,.5,0,.3,.2,0,0,0]),(HIT[4],side+[.4,.1,0,.8,0,0,0,0]),(HIT[11],side+[.3,.1,0,1.0,0,0,0,0]),(STOP-.02,V(2.05,1.7,.1,5.6,-.72,.10,.5,.56)),(KN[0]-.1,V(2.2,1.7,.1,5.0,-.80,.10,.5,.56)),(FRONT,V(2.3,1.7,.1,4.6,-.80,.10,.5,.56)))
def shk(t):
    v=np.zeros(2);tl=t
    for i,h in enumerate(HIT+[TEND]):
        a=t-h
        if 0<=a<1.: v+=(60 if i in(0,3,11,12) else 34)*math.exp(-a*8)*np.array([math.sin(a*83+1),math.cos(a*71)])
    for h,am in((ROAR,0),(SLAM,40),(KN[0],9),(KN[1],9),(STOP,18)):
        a=t-h
        if 0<=a<.6: v+=am*math.exp(-a*9)*np.array([math.sin(a*83+1),math.cos(a*71)])
    r=14*win(t,ROAR,LEAP,.06)+12*seg(t,RAGE,TEND)*(t<TEND)+3*c01(abs(V_(t))/9)*(t<8);return v+r*np.array([math.sin(tl*97),math.cos(tl*83)])
# ---------------- the cast ----------------
EYE=[None]
def cast(t,c):
    o=[];x=X(t);v=V_(t);yaw=c[4];D=lambda px,pz=0,ry=pi/2,py=0:T(px,py,pz)@R(roty(ry));vis=lambda a,b:a<c[0]+c[3]*1.6 and b>c[0]-c[3]*1.6
    front=(t<.95) or t>=FRONT and t<CLICK;inside=t>=IN;tl=t if t<IN else t-TEND
    # walls
    for k,(wx,th,bz,by,cs,mo) in enumerate(rm.WALLS):
        if inside: break
        a=t-HIT[k]
        if k==1 and t<.62: continue
        if not(vis(wx,wx) or (front and wx<=c[0] and wx>c[0]-24) or 0<=a<1.3): continue
        f=F((.66,.56,.76),3.4,.12);f['flags']=H_|NOSHADOW
        if t>1.15 and wx<c[0]-7.5 and not front: pass
        else:
            o.append(I('wall%d'%k,T(wx,0,0),**f))
            if front and k in(0,10,11): o.append(I('ext%d'%k,T(wx,0,0),**f))
            if front and k in(0,11): o.append(I('exb%d'%k,T(wx,0,0),**f))
        if a<-1e-6: o.append(I('plug%d'%k,T(wx,0,0),**f))
        else:
            S_,ax,sz,cl=SIM[k];q=S_[min(len(S_)-1,int(round((a+(.15 if k==0 else 0))*60)))];far=a>1.2
            for i in range(len(sz)):
                p=q[i,:3].copy()
                if far and not vis(p[0],p[0]): continue
                if k==0 and a<.4:   # nothing between the lens and his face
                    e=EYE[0];hdp=V3(x+1.75,1.85,0);d=hdp-e;l=np.linalg.norm(d);u_=(p-e)@d/l/l
                    if 0<u_<1.02 and np.linalg.norm(p-e-u_*d)<u_*.95+.12: continue
                if k==11 and a>.5: p[2]=np.sign(p[2]+1e-3)*max(abs(p[2]),1.25) if p[0]>57.2 else p[2]
                if k==2 and p[0]<24: p[2]=mix(p[2],np.sign(p[2]+1e-3)*max(abs(p[2]),1.15),c01(a*2))
                an=q[i,3];u=ax[i];K_=np.array([[0,-u[2],u[1]],[u[2],0,-u[0]],[-u[1],u[0],0]]);Rm=np.eye(3)+math.sin(an)*K_+(1-math.cos(an))*K_@K_
                if a>.9: l=c01((a-.9)*3);e=np.eye(3)
                o.append(I('box',T(*p)@R(Rm)@Sc(*(sz[i]*.96)),tuple(cl[i]),(.66,.54,.74),3.*LK[0],C_,rim=.15))
        if 0<=a<.55 and k!=0: puffs(o,V3(wx+.4,1.5,0),a/.55,9 if k<5 else 5,1.35,seed=k)
        if k==0 and 0<=a<.5: puffs(o,V3(wx-.5,1.7,0),.34+a/.5*.66,22,1.25,(1,.97,.93),seed=9)
        if k==0 and a<.9:   # smaller pieces, thrown at the lens
            g=np.random.default_rng(12);b=a+.10;e=EYE[0];hdp=V3(x+1.75,1.85,0);d=hdp-e;l=np.linalg.norm(d)
            for i in range(85):
                an=g.uniform(0,2*pi);v0=V3(g.uniform(5,17),math.sin(an)*g.uniform(2.5,8)+3.5,math.cos(an)*g.uniform(2.5,8));p=V3(.3,1.7+math.sin(an)*1.1,math.cos(an)*1.1)+v0*b-V3(0,12*b*b,0);z=g.uniform(.10,.27);sp=g.uniform(-14,14,3);cc=g.integers(3);u_=(p-e)@d/l/l
                if p[1]<z*.5: p[1]=z*.5;sp=sp*0+i
                if a<.4 and 0<u_<1.02 and np.linalg.norm(p-e-u_*d)<u_*.85+.10: continue
                if np.linalg.norm(p-e)>1.: o.append(I('box',T(*p)@R(rotx(sp[0]*b)@roty(sp[1]*b)@rotz(sp[2]*b))@Sc(z*1.5,z,z),tuple(np.array(cs[cc])/255),(.66,.54,.74),2.6*LK[0],C_,rim=.15))
    if not inside:
        if t<2.2: sp=eo(seg(t,.86,1.9))*pi*8*(t>.86);o+=flamingo(D(4.7,-1.55,.9 if t<.86 else .9),t,spin=sp,dizzy=float(t>.86),scare=float(t>.5))
        if 1.<t<3.0:
            u=io(seg(t,HIT[1]+.02,HIT[1]+.14));o+=octo(D(13.2,-1.45,.35),t,up=u,m='oo' if u>.3 else 'osm',gx=mix(.3,mix(-.9,.9,seg(t,1.6,2.1)),u),es=1+.3*u)
        if 2.<t<5.3: o+=crib(D(20.9,-1.75,.15),t,wake=int(t>HIT[3]+.08))
        if HIT[3]-.3<t<6.9:
            j=eo(seg(t,LEAP,LEAP+.24));sc=t>LEAP-.05;gb=D(33.0-0*j,-.55*(1-j)-.9*j,mix(-.95,-.45,j),3.35*j+.12*math.sin(t*50)*j*0);an=1-.10*win(t,LEAP-.14,LEAP+.04,.05)+.12*win(t,LEAP+.02,LEAP+.3,.06)
            w=eo(seg(t,HIT[3]+.05,ROAR+.10));o+=beast(gb@Sc(1/math.sqrt(an),an*mix(.86,1.,w),1/math.sqrt(an)),t,op=int(not sc and t>ROAR),arms=max(w,j),legs=j,tremble=j,gx=0 if not sc else mix(-.7,.9,seg(t,LEAP+.1,6.1)),gy=-.5 if not sc else -.9,es=1. if not sc else 1.3,ps=.55 if not sc else .32)
        if FRONT-.02<t<CLICK:   # everybody has come to look
            b=.04*math.sin(t*3)
            o+=flamingo(D(57.4,1.75,pi/2-.25),t,look=.0,scare=.25);o+=octo(D(57.6,-1.85,pi/2+.25)@Sc(.95),t,bars=0,gx=.2*math.sin(t*2),es=1.1)
            o+=beast(D(54.9,.0,pi/2,-1.05+b)@Sc(.72),t,op=0,m='bo',arms=.1,gx=.0,gy=-.5,es=1.15,ps=.5,blink=int(9.5<t<9.58));o+=beast(D(57.5,-1.85,pi/2+.2,2.62+b)@Sc(.27),t,op=0,m='bo',arms=1.,gy=-.6,es=1.15)
    # the door
    if 7.2<t<FRONT or CLICK<=t<IN:
        o.append(I('doorw',T(rm.DOORX,0,0),flags=H_|NOSHADOW,shade=(.74,.60,.66),line=3*LK[0],rim=.1));o.append(I('frame',T(rm.DOORX-.05,0,0),flags=H_,shade=(.74,.66,.80),line=3.6*LK[0],rim=.1));o.append(I('sign',T(rm.DOORX-.26,3.72,0),line=0,flags=FL))
        op=eo(seg(t,OPEN,OPEN+.25))*(1-ei(seg(t,SLAM-.10,SLAM)))+.03*osc(t-SLAM,40,12)+sum(.02*osc(t-k,60,14) for k in KN)
        L=T(rm.DOORX-.12,0,-1.03)@R(roty(1.9*op));o.append(I('leaf',L,flags=C_,shade=(.66,.50,.60),line=3.8*LK[0],rim=.2))
        free=CLICK+.02<t<SLAM;o.append(I('blob',L@T(-.13,1.42,1.80)@Sc(.10,.10,.10),(1,.84,.36),(.8,.6,.6),3*LK[0],C_,rim=.3,spec=.6))
        o.append(I('blob',L@T(-.10,1.95,1.03)@Sc(.06,.33,.33),(.30,.90,.36) if free else (1,.16,.18),(.9,.8,.85),4*LK[0],H_|NOSHADOW,rim=0,spec=.7));o.append(I('box',L@T(-.17,1.95,1.03)@R(rotx(0 if not free else pi/2))@Sc(.04,.11,.42),(1,1,1),(1,1,1),0,FL))
        if t>CLICK-.01:
            o.append(I('twall',T(67.5,0,0),flags=H_|NOSHADOW,shade=(.8,.8,.9),line=0,rim=0));w=seg(t,OPEN+.14,OUT);ww=w*1.;o+=tortoise(D(63.7-3.4*w if t<ZIP else 60.3,mix(-.1,1.35,io(seg(w,.25,1.))),-pi/2+.75*win(w,.15,1.01,.3,.05)*1.+(1.6*eo(seg(t,SLAM,SLAM+.25)) if t>SLAM else 0)),t,ww*2.2,look=-.5*win(t,OPEN+.3,OUT,.1)+(.3 if t>SLAM else 0))
    if t<1.: o.append(I('twall',T(-6.6,0,0),flags=H_|NOSHADOW,shade=(.80,.80,.92),line=0,rim=0))
    if inside:
        f=dict(flags=H_|NOSHADOW,shade=(.80,.80,.92),line=0,rim=0);o.append(I('twall',T(-6.6,0,0),**f))
        w=F((.74,.72,.90),4.2,.3);o.append(I('box',T(-5.7,3.9,0)@Sc(.8,1.15,2.2),(1,1,1),**w));o.append(I('box',T(-5.7,4.52,0)@Sc(.95,.14,2.4),(1,1,1),**w));o.append(tube([V3(-5.7,3.4,0),V3(-5.7,1.,0)],.15,(236,240,250),**w));o.append(tube([V3(-5.2,3.6,1.35),V3(-5.2,2.4+.05*math.sin(t*9),1.35)],.03,(240,200,90),**w));o.append(I('ball',T(-5.2,2.3+.05*math.sin(t*9),1.35)@Sc(.13),(1,.3,.35),**w))
        # the paper holder on the right, with nothing on it
        z=-1.02;xh=-.75;o.append(tube([V3(xh,2.15,z-1.2),V3(xh,2.15,z+.02)],.055,(214,222,240),**F((.6,.62,.8),4,.4,spec=.8)));o.append(I('ball',T(xh,2.15,z+.05)@Sc(.10),(.9,.92,1),**F((.6,.62,.8),3.6)))
    # the rhino
    hide=SLAM-.03<t<IN
    if not hide:
        run=c01(abs(v)/7.)*(1-win(t,7.40,9.,.1)) if t<IN else c01(abs(v)/5)*(t>CHG);k=dict(ph=phase(t),run=run,hp=.42*run,ps=.42,es=1.05,lid=.34,ang=.42,gy=.1,tubeon=0,m='rteeth',shake=0,sweat=1 if t<9 else 0,cheek=0)
        k['col']=RED*(1+.10*math.sin(t*20))
        G=D(x)
        for h in HIT:
            if h>0: k['hp']+=.22*win(t,h-.10,h+.16,.08)
        if FREEZE-.25<t<HIT[3]-.05:
            q=win(t,FREEZE-.25,GO+.2,.18);k.update(run=run*(1-q),tip=q*io(seg(t,TIP-.15,TIP+.1)),hp=mix(k['hp'],.10,q),gx=-.75*q*win(t,FREEZE-.1,GO,.1)*(1 if t>TIP-.15 else 0)*-1*-1,es=1.05+.25*q,lid=.34*(1-q),m='rwav' if q>.5 else 'rteeth',hy=.42*win(t,TIP-.1,GO-.1,.15)*1.,ps=.34,pitch=-.10*win(t,FREEZE-.2,TIP,.1),sweat=1)
            k['ph']=(t-TIP)*2.55*pi*.9
        if 7.35<t<STOP+.25: q=win(t,7.35,STOP+.22,.14,.2);k.update(pitch=-.20*q,hp=.42*(1-q)-.15*q+.1,es=1.05+.4*q,lid=0,m='rscr',ps=.32,run=0);k['skid']=q
        if STOP+.2<=t<FRONT: kn=sum(win(t,h-.13,h+.09,.11,.08) for h in KN);k.update(run=0,hp=-.05+.50*kn,m='rwav',es=1.15,lid=.0,ps=.45,gy=.35,sq=1+.0*kn,shake=.012,sweat=1);G=D(x+.18*kn)
        if FRONT<=t<CLICK: h=abs(math.sin((t-FRONT)*pi*3.2));k.update(run=0,cross=1,hop=.16*h,hr=.13*math.sin((t-FRONT)*pi*3.2),hp=-.02,m='rwav',cheek=1.+.12*h,es=1.30+.08*h,lid=0,ps=.30,gx=.12*math.sin(t*37),gy=.1,shake=.02,sweat=1.3,sq=1+.05*math.sin((t-FRONT)*pi*6.4),tubeon=0)
        if CLICK<=t<ZIP+.06: w=seg(t,OPEN+.14,OUT);an=win(t,OUT-.05,ZIP+.06,.08,.03);k.update(run=0,cross=1-an,hop=.05*abs(math.sin(t*19)),shake=.03,hp=mix(.0,.55,io(seg(w,.0,.35)))-.6*an,hy=0,m='rwav',cheek=1.,es=1.25,lid=0,ps=.34,gx=0,gy=mix(.2,-.8,seg(w,0,.3)),sweat=1.3,sq=1-.10*an);G=D(x-.35*an)
        if ZIP+.06<=t<IN: k.update(run=1,m='rscr',es=1.4,lid=0,hp=.3)
        if t>=8.3 and t<IN: k['tubeon']=None   # he lost it on the way... see the last shot
        if t<8.3: k['tubeon']=0 if t<STOP-.35 else None
        if t>=IN:
            k['tubeon']=None;rg_=io(seg(t,RAGE,RAGE+.30));see=t>SEE;sh=io(seg(t,SEE+.05,SEE+.30));col=mix(mix(BLUE,V3(.80,.86,1.),sh),RED,rg_);ch=ei(seg(t,CHG,TEND));tu=None
            nod=win(t,TOSS-.1,TOSS+.22,.09)
            k.update(ph=phase(t),run=.8*ch,sit=0,pitch=mix(-.12,-.05,rg_)*(1-ch),col=col,sweat=0,hp=mix(-.05,.38,ch)+.20*nod-.12*win(t,RING-.12,RING+.1,.1),shake=.018*rg_,sq=1+.06*osc(t-RING,26,7)-.07*win(t,CHG-.16,CHG+.06,.08))
            if t<SEE: k.update(m='rsm',blink=2,hr=.10*math.sin((t-IN)*7),es=1.,sq=1+.03*math.sin((t-IN)*9))
            elif t<RING: k.update(m='ro',es=mix(.9,1.3,sh)+.1*osc(t-SEE-.1,30,8),lid=0,ps=mix(.7,.40,sh),gx=.95*sh*(1-.0*nod),gy=.25,hy=.22*sh)
            elif t<RAGE: k.update(m='ro',es=1.3,lid=0,ps=.40,gx=0,gy=.95,hy=0)
            else: k.update(m='rteeth',es=1.25-.2*rg_,lid=.24+.10*rg_,ang=.42,ps=.42,gx=0,gy=.1)
            if t>=RING: k['tubeon']=.55*(1-eo(seg(t,RING,RING+.08)))+.05*abs(osc(t-RING-.06,24,7))
        k.pop('skid',None)
        r,hd,hn=rhino(G,t if t<IN else t,**k);o+=r;_c['hd']=hd
        if inside and t<RING:   # the empty tube hangs on the holder, he flicks it up, it lands on his horn
            p0=V3(-.75,2.15,-.80);p1=ap(hn,V3(0,1.0,0));u=seg(t,TOSS,RING);p=p0+V3(0,-.10,0) if u<=0 else mix(p0,p1,u)+V3(0,1.55*4*u*(1-u)*.8,0)
            sw=.25*osc(t-SEE,14,3);o.append(I('roll',T(*p)@R(roty(0)@rotx(pi/2*(1-u)+u*2*pi+sw)@rotz(.0))@Sc(1.02),**F((.66,.54,.60),4.2)))
        # steam from the ears, dust from the feet
        if (t<9 and t>.3 and not(FREEZE<t<GO)) or RAGE<t<TEND:
            for g in(-1,1):
                for i in range(4):
                    w=(tl*3.2+i/4.)%1;p=ap(hd,V3(g*(.70+.7*w),.75+.55*w,-.35-.3*w));e=1. if t<9 else seg(t,RAGE,RAGE+.2);o.append(I('puff',T(*(p-V3(.25*w*max(0,v)*.12,0,0)))@Sc((.07+.17*w)*min(1,(1-w)*3)*e+.004),(1,1,1),(.8,.84,.95),2.6*LK[0],H_|NOSHADOW,rim=0))
        if t<STOP and v>4 and t>.35:
            for i in range(7): w=(t*3.+i/7.)%1;g=(-1)**i;o.append(I('puff',T(x-1.6-w*2.6,.16+.45*w,g*.55+.3*math.sin(i*5))@Sc((.16+.24*w)*min(1,(1-w)*3)),(1,.95,.90),(.80,.72,.86),2.8*LK[0],H_|NOSHADOW,rim=0))
        if 7.45<t<STOP+.35:
            q=1-seg(t,STOP-.05,STOP+.35)
            for i in range(16): w=(t*3.4+i/16.)%1;g=(-1)**i;o.append(I('puff',T(x+1.4-(i%4)*.8+w*1.0,.18+.8*w,g*(.6+.7*w))@Sc((.16+.34*w)*min(1,(1-w)*3)*q+.004),(1,.96,.92),(.82,.74,.86),2.8*LK[0],H_|NOSHADOW,rim=0))
    elif t<IN: puffs(o,V3(rm.DOORX-.6,.5,0),seg(t,SLAM-.03,SLAM+.4),9,.9,seed=3)
    if STOP-.35<=t<FRONT:   # the tube flies off when he brakes
        a=t-STOP+.35;p=V3(59.9+4.2*a,2.7+4.2*a-13*a*a,.3+2.0*a);b=.72;y=p[1]
        if a>b: d=a-b;p[0]-=.0;q=b+d*max(0,1-d);p=V3(59.9+4.2*b-1.2*eo(c01(d)),0,.3+2.0*b+.5*eo(c01(d)));y=.26+.5*abs(math.sin(d*8))*math.exp(-d*5)
        p[1]=max(.26,y);o.append(I('roll',T(*p)@R(roty(.5)@rotz(pi/2)@roty(a*9*math.exp(-max(0,a-b)*3))@rotx(a*11*(a<b)))@Sc(.80),**F((.66,.54,.60),4.)))
    # the ground and the back wall, drawn white: they only bring the shadows
    x0=math.floor(c[0]-30);pl=dict(flags=NOFOG|NOINK,shade=(.66,.62,.82),line=0,rim=0);o.append(I('plane',T(x0,0,rm.ZB),(1,1,1),**pl));o.append(I('plane',T(x0,16,rm.ZB)@R(rotx(pi/2)),(1,1,1),**pl))
    return o
# ---------------- one frame ----------------
def walls():
    if 'wall' not in _c: _c['wall'],_c['floor']=rm.paint()
    return _c['wall'],_c['floor']
def setup(t):
    c=cam(t);h=c[3]*16/9;LK[0]=min(1.15,max(.55,(4.8/c[3])**.6));ya=c[4];l=roty(ya)@V3(-.42,.78,.58)
    if l[2]<.25: l[2]=.25
    ro=.030*math.sin(t*2*pi/1.44)*(c01(abs(V_(t))/6) if t<IN else 1)
    f=s.cam_frame([0,0,0],h/2/math.tan(c[6]/2),c[5],ya,c[6],46,ext=max(5.,h*.70),light=tuple(l),shake=shk(t),roll=ro,cy=c[7]);f.R=1e-4;return f,c
def paper(f,c,t):   # the painted room behind the 3D things
    W,H=s.GW,s.GH;u=(np.arange(W,dtype=np.float32)+.5-f.cx)/f.focal;v=-(np.arange(H,dtype=np.float32)+.5-f.cy)/f.focal;r,q,w=(np.array(a[:],np.float32) for a in(f.r,f.u,f.f));d=[r[k]*u[None]+q[k]*v[:,None]+w[k] for k in range(3)];e=np.array(f.cam[:])+c[:3];wl,fl=walls()
    d1=np.where(d[1]<-1e-5,d[1],-1e-5);d2=np.where(d[2]<-1e-5,d[2],-1e-5);t1=(-e[1]/d1).astype(np.float32);t2=((rm.ZB-e[2])/d2).astype(np.float32);t2=np.where(d[2]<-1e-5,t2,1e6);t1=np.where(d[1]<-1e-5,t1,1e6);P=rm.P
    fx=((e[0]+t1*d[0]-rm.X0)*P).astype(np.float32);fy=((e[2]+t1*d[2]-rm.ZB)*P).astype(np.float32);wx=((e[0]+t2*d[0]-rm.X0)*P).astype(np.float32);wy=((rm.HT-(e[1]+t2*d[1]))*P).astype(np.float32)
    if t>=IN: lim=(-.03-rm.X0)*P;fx=np.where(fx>lim,(fx-lim)%(4.8*P)+lim-4.8*P,fx).astype(np.float32)
    a=cv2.remap(fl,fx,fy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE);b=cv2.remap(wl,wx,wy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE);im=np.where((t1<t2)[...,None],a,b).astype(np.float32);im[(t1>1e5)&(t2>1e5)]=(30,26,60)
    sp=abs(V_(t))*W/c[3]/30*.55*math.cos(c[4])
    if sp>3 and t<9: n=int(min(sp,W*.12))|1;im=cv2.blur(im,(n,1))
    else: im=cv2.GaussianBlur(im,(0,0),W/1080*1.6)
    return im
def streaks(im,t,k,seed=0):
    H,W=im.shape[:2];g=np.random.default_rng(int(t*30+.01)+seed);ov=np.zeros((H,W),np.uint8)
    for i in range(16): y=g.random()*H;y=y*.30 if g.random()<.5 else H-(H-y)*.22;x=g.random()*W;L=g.uniform(.2,.6)*W;w=g.uniform(.0015,.005)*H;cv2.fillConvexPoly(ov,np.int32([((x-L/2)*16,y*16),(x*16,(y-w)*16),((x+L/2)*16,y*16),(x*16,(y+w)*16)]),255,cv2.LINE_AA,4)
    A=(ov.astype(np.float32)/255*.55*k)[...,None];return im*(1-A)+255*A
def burst(im,t,k):   # lines from the middle, for the shots from the front
    H,W=im.shape[:2];g=np.random.default_rng(int(t*30+.01));ov=np.zeros((H,W),np.uint8);c=np.array([W*.5,H*.47])
    for i in range(30): a=g.random()*2*pi;r0=g.uniform(.62,.85)*W;d=V3(math.cos(a),math.sin(a)*1.35,0)[:2];n=np.array([-d[1],d[0]]);w=g.uniform(.008,.022)*W;p=c+d*r0;q=c+d*W*1.6;cv2.fillConvexPoly(ov,np.int32([p*16,(q+n*w)*16,(q-n*w)*16]),255,cv2.LINE_AA,4)
    A=(ov.astype(np.float32)/255*.7*k)[...,None];return im*(1-A)+np.array([255,246,214],np.float32)*A
def bang(im,p,r,a,seed=0,col=((255,255,255),(255,240,110),(255,90,60))):
    k=[1.0,1.18,.80][min(2,int(a*30+.01))];g=np.random.default_rng(seed+int(a*30+.01))
    for sc,c in((1.22,(70,16,48)),(1.12,col[2]),(.86,col[1]),(.52,col[0])):
        n=13;P=[(p[0]+math.cos(i*pi/n)*r*k*sc*(1. if i%2==0 else .56)*g.uniform(.86,1.14),p[1]+math.sin(i*pi/n)*r*k*sc*(1. if i%2==0 else .56)*g.uniform(.86,1.14)) for i in range(2*n)];cv2.fillPoly(im,[np.int32(np.clip(np.array(P),-3e4,3e4)*16)],c,cv2.LINE_AA,4)
def base(t):
    f,c=setup(t);H,W=s.GH,s.GW;_tn[0]=0;EYE[0]=np.array(f.cam[:])+c[:3];ins=cast(t,c);C=T(-c[0],-c[1],-c[2])
    for i in ins: 
        m=np.eye(4);m[:3]=np.array(i['m']).reshape(3,4);i['m']=(C@m)[:3].ravel()
    bg=paper(f,c,t);im,he=s.render(f,ins);h=he.astype(np.float32)[...,None]/255;a=im.astype(np.float32);e=(h>0)&(h<1);K=np.ones((3,3),np.uint8);ink=cv2.erode(im,K).astype(np.float32);sd=np.minimum(1,np.where(e,cv2.dilate(im,K).astype(np.float32),a)/246);out=np.where(h>=1,a,np.where(h<=0,bg*sd,bg*sd*(1-h)+ink*h))
    pj=lambda P:(lambda q:np.array([f.cx+f.focal*q@np.array(f.r[:])/(q@np.array(f.f[:])),f.cy-f.focal*q@np.array(f.u[:])/(q@np.array(f.f[:]))]))(np.array(P)-c[:3]-np.array(f.cam[:]))
    if 2.<t<HIT[3]: # night
        d=win(c[0],16.5,27.5,1.5);out=out*(1-d*np.array([.16,.13,.0]))
    sp=c01((V_(t)-5)/8)
    if sp>.05 and .5<t<7.9: out=streaks(out,t,sp)
    b=max(1-seg(t,.25,.55) if t<1 else 0,seg(t,CHG,TEND-.1),.8*win(t,ROAR+.05,LEAP,.06))
    if b>.02: out=burst(out,t,b)
    im=np.ascontiguousarray(np.clip(out,0,255).astype(np.uint8))
    for k in range(1,12):
        a=t-HIT[k]
        if -1e-6<=a<(.066 if k<5 else .033): bang(im,pj(V3(rm.WALLS[k][0]+.3,1.7,.6)),(1.5 if k!=3 else 2.1)*W/c[3],a,k)
    if -1e-6<=t-SLAM<.066: bang(im,pj(V3(rm.DOORX-.4,1.6,0)),1.5*W/c[3],t-SLAM,77)
    for h_ in KN:
        if -1e-6<=t-h_<.10: P_=pj(ap(_c['hd'],V3(0,.55,2.2)));[cv2.line(im,tuple(np.int32((P_+W*.05*np.array([math.cos(q),math.sin(q)]))*16)),tuple(np.int32((P_+W*.10*np.array([math.cos(q),math.sin(q)]))*16)),(255,255,255),max(3,int(W*.010)),cv2.LINE_AA,4) for q in(-2.4,-1.7,-1.0)]
    return im,c
# ---------------- the number ----------------
Wt=(255,255,255);Yl=(255,232,80);Rd=(255,76,76)
def text(tx,sz,co):
    if (tx,sz,co) not in _c:
        im=Image.new('RGBA',(1300,420),(0,0,0,0));ImageDraw.Draw(im).text((650,210),tx,font=ImageFont.truetype(md.FONT,sz),anchor='mm',fill=co,stroke_width=max(10,sz//7),stroke_fill=(44,14,60,255));_c[tx,sz,co]=np.asarray(im).astype(np.float32)
    return _c[tx,sz,co]
def put(im,tx,sz,co,xx,yy,k=1.,rot=0):
    H,W=im.shape[:2];k=k*W/1080;M_=cv2.getRotationMatrix2D((650,210),-rot,k);M_[:,2]+=np.array([W*xx-650,H*yy-210]);q=cv2.warpAffine(text(tx,sz,co),M_,(W,H),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR);h=int(H*.30);A=q[:h,:,3:]/255;im=im.copy();im[:h]=(im[:h]*(1-A)+q[:h,:,:3]*A).astype(np.uint8);return im
def hud(im,t):
    if t>=FRONT: return im
    n=sum(t>=h-1e-6 for h in HIT);a=t-HIT[n-1];k=1+(.24 if n>1 else .12)*math.exp(-a*11)+.05*(n>5);co=Yl if n<6 else Rd if n>=12 else (255,170,60);im=put(im,'WALLS',84,Wt,.5,.055);return put(im,str(n),190,co,.5,.137,k,4*math.sin(a*50)*(k-1)*5)
def final(t):
    im,c=base(t);H,W=im.shape[:2];z=1.
    for h,am in zip(HIT+[SLAM,RAGE],(0,.10,.10,.16,.14,.06,.06,.06,.06,.06,.06,.12,.10,.05)):
        a=t-h
        if 0<=a<.5: z=max(z,1+am*math.exp(-a*11))
    if any(-1e-6<=t-h<.032 for h in(HIT[3],HIT[11],HIT[4])): im=cv2.addWeighted(im,.45,np.full_like(im,255),.55,0)
    if z>1.002: im=cv2.warpAffine(im,np.float32([[z,0,W*.5*(1-z)],[0,z,H*.5*(1-z)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    if 'v' not in _c: Y,X_=np.mgrid[0:H,0:W].astype(np.float32);_c['v']=(1-.18*np.clip(np.hypot((X_/W-.5)*1.1,Y/H-.5)/.72,0,1)**2.6)[...,None].astype(np.float32)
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
