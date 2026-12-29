"""Every hit doubles the ball: a hamster and a bull play tennis with frying pans. 19 cm doubled 26 times is 12,750 km, so hit 26 makes a second Earth.
It comes down with the same two on it. Hit 27 knocks both worlds apart, ours flies off, and it is the ball of the first frame."""
import sys,math,subprocess,numpy as np,cv2,ctypes as ct
import models as md
import scene as s
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,norm
from PIL import Image,ImageDraw,ImageFont
FPS=30;pi=math.pi;V3=lambda *a:np.array(a,float);H_=NOFOG|HERO;C_=H_|CAST;FL=H_|NOINK|FLAT|NOSHADOW;RW=md.RW
c01=lambda x:min(1.,max(0.,x));seg=lambda t,a,b:c01((t-a)/(b-a));io=lambda x:x*x*(3-2*x);eo=lambda x:1-(1-x)**3;ei=lambda x:x**3;mix=lambda a,b,u:a+(b-a)*u
osc=lambda a,w=24,d=8:0. if a<=0 else math.exp(-a*d)*math.sin(a*w)
def keys(t,*k):
    if t<=k[0][0]: return np.asarray(k[0][1],float)
    for (a,x),(b,y) in zip(k,k[1:]):
        if t<=b: return np.asarray(x,float)+(np.asarray(y,float)-np.asarray(x,float))*io((t-a)/(b-a))
    return np.asarray(k[-1][1],float)
# ---------------- the clock ----------------
TEND=13.2;NF=396
H1,H2,H3,H4=.60,1.28,1.96,2.66;CB,CH,CB2,CH2=.80,1.50,2.18,2.88   # hits; cuts to bull, hamster, bull, hamster
LAND,PEEK,LIFT,H5=3.62,4.02,4.36,4.74;WIDE=4.86;N0=5.10;H26=6.86;DOWN=7.16;UPV=7.92;MEET=8.72;STOP=9.12;WAVE,WAVE2,LOOK,RAISE,H27=9.36,9.62,10.02,10.24,10.62
SPACE=10.66;BALL=11.42;FADE=11.62
_q=.905;_d=[_q**i for i in range(20)];_c0=np.concatenate([[0],np.cumsum(_d)])/sum(_d);MONT=[N0+(H26-N0)*x for x in _c0]      # hits 6..26, faster and faster
HITS=[H1,H2,H3,H4,H5]+MONT;assert len(HITS)==26
RB=[.58,.82,1.12,1.62,2.1,3.2]
def size(n):
    c=19*2.**n
    if c<100: return '%d CM'%c
    m=c/100
    if m<10: return ('%.1f M'%m).replace('.0 ',' ')
    if m<1000: return '%d M'%round(m)
    return '%s KM'%(f'{m/1000:.1f}' if m<1e4 else f'{round(m/1000):,}' if m<1e7 else '12,750')
nhit=lambda t:sum(t>=h for h in HITS)
# ---------------- helpers ----------------
_tn=[0]
def tube(P,r,col,**f):
    i=_tn[0]%md.NT;_tn[0]+=1;v,t=md.tubemesh(P,r,col);s.L.set_mesh(md.ID['tube%d'%i],len(v),v.ctypes.data_as(ct.c_void_p),len(t),t.ctypes.data_as(ct.c_void_p));return I('tube%d'%i,T(),**f)
def bez(a,b,c,n=22): u=np.linspace(0,1,n)[:,None];return a*(1-u)**2+2*b*u*(1-u)+c*u*u
def ap(M,p): return (M@np.r_[p,1.])[:3]
def on(x,z,h=0):   # stand on the round world, x and z along the ground
    r=math.hypot(x,z)/RW;m=np.eye(4)
    if r>1e-6: ax=norm(V3(z,0,-x));c,sn=math.cos(r),math.sin(r);K=np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]]);m[:3,:3]=np.eye(3)+sn*K+(1-c)*K@K
    return T(0,-RW,0)@m@T(0,RW+h,0)
def eye(e,r,gx=0,gy=0,ps=1.,lid=0,lidr=0,lc=(1,1,1),ls=(.8,.6,.7),line=3.2,blink=0,ic=(.10,.06,.15),low=0):
    if blink: return [I('blob',e@T(k*r*.17,-r*.25*(1-(k/5)**2),r*.62)@Sc(r*.15,r*.11,r*.12),(.16,.07,.14),(1,1,1),0,FL) for k in range(-5,6)]
    g=e@T(gx*r*.40,gy*r*.42,r*.40)@R(roty(gx*.35)@rotx(-gy*.35));o=[I('ball',e@Sc(r,r*1.10,r*.60),shade=(.84,.84,.97),line=line,flags=H_|NOSHADOW,rim=0)]
    o+=[I('ball',g@Sc(.52*r*ps,.62*r*ps,.27*r),ic,(1,1,1),0,FL),I('ball',g@T(-.17*r*ps,.25*r*ps,.25*r)@Sc(.19*r*ps,.21*r*ps,.06*r),line=0,flags=FL),I('ball',g@T(.19*r*ps,-.24*r*ps,.24*r)@Sc(.09*r*ps,.09*r*ps,.05*r),line=0,flags=FL)]
    if lid>0: o.append(I('lid',e@R(rotz(lidr))@T(0,r*1.12*(1-1.5*lid),0)@Sc(r*1.07,r*1.36,r*.74),lc,ls,line*.8,H_|NOSHADOW,rim=0))
    if low>0: o.append(I('lid',e@R(rotz(pi))@T(0,r*1.12*(1-1.5*low),0)@Sc(r*1.05,r*1.36,r*.72),lc,ls,line*.8,H_|NOSHADOW,rim=0))
    return o
def panm(c,n,h,k):   # centre, where the inside looks, where the handle goes
    n=norm(np.asarray(n,float));y=-np.asarray(h,float);y=norm(y-n*(y@n));m=np.eye(4);m[:3,0]=np.cross(y,n);m[:3,1]=y;m[:3,2]=n;m[:3,3]=c;return m@Sc(k)
def sw(K,w):   # pan pose between the keys at w=-1 (wound up), 0 (hit), 1 (through)
    a,b,u=(K[0],K[1],w+1) if w<0 else (K[1],K[2],w);return tuple(mix(np.array(x,float),np.array(y,float),u) for x,y in zip(a,b))
HK=[((.62,.80,-.42),(.75,.05,.65),(-.35,-.7,.62)),((.30,.72,.56),(0,.08,1),(.35,-.80,-.48)),((-.60,1.02,.34),(-.85,.1,.45),(.75,-.62,-.05))]
HU=[((.74,.60,.16),(-.1,1,.15),(-.75,-.35,-.10)),((.12,1.42,.10),(0,1,0),(.72,-.60,.30)),((.05,1.52,.05),(0,1,0),(.6,-.75,.25))]
BK=[((1.75,2.55,-.55),(.8,.1,.6),(-.45,-.75,.50)),((.55,1.85,1.45),(0,.06,1),(.52,-.55,-.62)),((-1.25,2.35,1.05),(-.85,.1,.5),(.90,-.45,-.15))]
BU=[((1.25,2.3,.65),(0,1,.15),(.4,-.5,-.55)),((.98,3.92,.12),(0,1,0),(.48,-.85,.10)),((.95,4.02,.10),(0,1,0),(.48,-.85,.10))]
def swing(t,hits,wind=.26,back=.42):   # w along the time: slow wind up, very fast hit, slow way back
    nx=min([h for h in hits if h>=t],default=None);pv=max([h for h in hits if h<t],default=None)
    thr=lambda a:mix(0,1,eo(c01(a/.11)))
    if pv is not None:
        a=t-pv
        if nx is None: return thr(a)
        sp=nx-pv;w=thr(a);b=seg(t,pv+.16,nx-.10);w=mix(w,-1,io(b)) if a>.16 else w
        return mix(w,0,ei(seg(t,nx-.09,nx))) if t>nx-.09 else w
    if nx is None: return -1.
    return mix(-1,0,ei(seg(t,nx-.09,nx)))
P0=dict(by=0,lean=0,tilt=0,yaw=0,sq=1,pan=None,A=None,gx=0,gy=0,ps=1,es=1,lid=0,lidr=0,low=0,blink=0,m=None,wave=0,FL=None,FR=None,sw=0,red=0,hy=0,hx=0,hz=0,t=0,open=0,line=1.)
def hamster(G,q):
    p={**P0,**q};sq=p['sq'];x=1/math.sqrt(sq);k=p['red'];co=(1,1-.45*k,1-.55*k);f=dict(shade=(.86,.64,.66),line=4.2*p['line'],flags=C_,rim=.45);B=G@T(0,p['by'],0)@R(roty(p['yaw']));r=B@R(rotx(p['lean'])@rotz(p['tilt']))@Sc(x,sq,x);sc=abs(np.linalg.det(G[:3,:3]))**(1/3)
    o=[I('hb',r,co,**f),I('hband',r,shade=(.62,.60,.86),line=3.4*p['line'],flags=C_,rim=.3)]
    for g in(-1,1):
        o.append(I('hear',r@T(g*.245,.945,-.02)@R(rotz(-g*(.42+.10*osc(p['t'],20,4)))),co,**f));o+=eye(r@T(g*.150,.705,.262)@R(roty(g*.32)@rotx(-.06)),.098*p['es'],p['gx'],p['gy'],p['ps'],p['lid'],g*p['lidr'],(1,.80*co[1],.36*co[2]),(.86,.64,.66),3.*p['line'],p['blink'],low=p['low'])
        ft=V3(*(p['FL' if g<0 else 'FR'] or (g*.17,0,.06)));o.append(I('hfoot',G@R(roty(p['yaw']))@T(*ft)@R(roty(g*.3)),shade=(.86,.6,.7),line=3.2*p['line'],flags=C_,rim=.2))
        # headband tails
        a=p['t']*9+g;P=[ap(r,V3(g*.02,.835,-.29)+V3(g*.10*u+.03*math.sin(a+u*4)*u,(.05-.22*u)*u+.05*math.sin(a+u*5)*u,-.42*u)) for u in np.linspace(0,1,14)];o.append(tube(np.array(P),(.020+.024*np.linspace(0,1,14))*sc,md.BL,shade=(.62,.60,.86),line=2.8*p['line'],flags=C_,rim=.2))
    if p['m']!='none':
        o.append(I('hnose',r@T(0,.608,.352),shade=(.8,.6,.7),line=2.*p['line'],flags=H_,rim=0,spec=.6));m=p['m'] or 'ho';o.append(I(m,r,line=0,flags=FL,rim=0))
        if m=='ho': o.append(I('hteeth',r@T(0,.545,.356),shade=(.9,.85,.95),line=1.8*p['line'],flags=H_,rim=0))
    if p['sw']>0:
        for i,(X,Y) in enumerate(((-.36,.95),(.38,.92),(-.42,.72),(.43,.70))): u=(p['sw']*1.7+i*.37)%1;o.append(I('ball',r@T(X*(1+.4*u),Y+.12*u-.35*u*u,.12)@Sc(.026,.040,.024),(.55,.86,1),(.8,.9,1),2.2*p['line'],H_|NOSHADOW,rim=0,spec=.5))
    hands=[];sh=lambda g:ap(r,V3(g*.31,.47,.10))
    if p['pan'] is not None:
        c,n,h=p['pan'];M=B@panm(c,n,h,.30);o.append(I('pan',M,shade=(.62,.60,.80),line=3.8*p['line'],flags=C_,rim=.3,spec=.4));hands.append((1,ap(M,V3(0,-1.95,.18))))
    else: hands.append((1,ap(B,V3(.44,.22,.12))))
    hands.append((-1,ap(B,V3(*p['A'])) if p['A'] is not None else ap(B,V3(-.44,.24,.14))))
    for g,h in hands:
        a=sh(g);e=(a+h)/2+(r[:3,:3]@V3(g*.10,-.07,0));o.append(tube(bez(a,e,h),.060*sc,md.CR,**f));o.append(I('hhand',T(*h)@R(G[:3,:3]/sc)@Sc(sc*1.12),shade=(.86,.70,.76),line=3.2*p['line'],flags=C_,rim=.2))
    return o
def bull(G,q):
    p={**P0,**q};G=G@Sc(1.3);sq=p['sq'];x=1/math.sqrt(sq);f=dict(shade=(.58,.56,.84),line=4.8*p['line'],flags=C_,rim=.45);B=G@T(0,p['by'],0)@R(roty(p['yaw']));r=B@T(0,.7,0)@R(rotx(p['lean'])@rotz(p['tilt']))@T(0,-.7,0)@Sc(x,sq,x);sc=abs(np.linalg.det(G[:3,:3]))**(1/3);iv=dict(shade=(.84,.74,.86),line=4*p['line'],flags=C_,rim=.3)
    hd=r@T(0,2.28,.42)@R(roty(p['hy'])@rotx(p['hx'])@rotz(p['hz']));o=[I('bb',r,**f),I('bshort',r,shade=(.80,.62,.60),line=4*p['line'],flags=C_,rim=.3),I('bh',hd,**f),I('horn',hd,**iv),I('horn',hd@Sc(-1,1,1),**iv),I('bring',hd@T(0,-.335,.62)@R(rotx(-.15+.5*osc(p['t'],22,3))),shade=(.78,.60,.55),line=3*p['line'],flags=C_,rim=.3,spec=.6)]
    for g in(-1,1):
        o.append(I('bear',hd@T(g*.42,.10,-.06)@R(rotz(g*(-.30+.2*osc(p['t'],20,4))))@Sc(g,1,1),**f));o.append(I('blob',hd@T(g*.155,-.155,.625)@R(rotx(-.3))@Sc(.062,.046,.05),(.32,.10,.16),(1,1,1),0,FL))
        o+=eye(hd@T(g*.195,.165,.375)@R(roty(g*.22)@rotx(-.10)),.155*p['es'],p['gx'],p['gy'],p['ps'],p['lid'],g*p['lidr'],(.157,.33,.44),(.58,.56,.84),3.6*p['line'],p['blink'],low=p['low'])
        ft=V3(*(p['FL' if g<0 else 'FR'] or (g*.40,0,.06)));a=ap(r,V3(g*.30,.62,0));b=ap(G@R(roty(p['yaw'])),ft+V3(0,.22,-.02));o.append(tube(bez(a,(a+b)/2+G[:3,:3]@V3(0,0,.10),b),np.linspace(.27,.17,22)*sc,md.TE,**f));o.append(I('hoof',G@R(roty(p['yaw']))@T(*ft)@R(roty(g*.25)),shade=(.7,.6,.8),line=4*p['line'],flags=C_,rim=.3))
    o.append(I(p['m'] or 'bflat',hd,line=0,flags=FL,rim=0));hands=[]
    if p['pan'] is not None:
        c,n,h=p['pan'];M=B@panm(c,n,h,.62);o.append(I('pan',M,shade=(.62,.60,.80),line=4.4*p['line'],flags=C_,rim=.3,spec=.4));hands.append((1,ap(M,V3(0,-2.0,.19))))
    else: hands.append((1,ap(B,V3(1.25,.95,.35))))
    hands.append((-1,ap(B,V3(*(p['A'] or (-1.22,1.05,.42))))))
    for g,h in hands:
        a=ap(r,V3(g*.80,1.80,.02));e=(a+h)/2+r[:3,:3]@V3(g*.42,-.20,-.08);P=bez(a,e,h);d=norm(P[-1]-P[-4]);m=np.eye(4);m[:3,1]=d;xx=norm(np.cross(d,V3(.1,.2,1)));m[:3,0]=xx;m[:3,2]=np.cross(xx,d);m[:3,3]=h-d*.20*sc
        u=np.linspace(0,1,22);o.append(tube(P,(.30-.13*u+.05*np.exp(-((u-.3)/.14)**2))*sc,md.TE,**f));o.append(I('wrist',m@Sc(sc),shade=(.80,.74,.90),line=3.6*p['line'],flags=C_,rim=.2));o.append(I('fist',T(*h)@R(G[:3,:3]/sc)@Sc(sc*1.1*(-g if g<0 else 1)*(1 if g>0 else 1),sc*1.1,sc*1.1) if g>0 else T(*h)@R(G[:3,:3]/sc)@Sc(-sc*1.1,sc*1.1,sc*1.1),**f))
    if p['sw']>0:
        for i,(X,Y) in enumerate(((-.62,.45),(.62,.42),(-.66,.15))): u=(p['sw']*1.7+i*.37)%1;o.append(I('ball',hd@T(X*(1+.3*u),Y+.12*u-.4*u*u,.2)@Sc(.05,.075,.045),(.55,.86,1),(.8,.9,1),2.6*p['line'],H_|NOSHADOW,rim=0,spec=.5))
    return o
def world(net=1,sq=1.,lines=1):
    W=T(0,-RW,0)@Sc(RW);o=[I('earth',W,shade=(.62,.52,.74),line=0,flags=H_|NOINK,rim=0)]
    if lines: o.append(I('lines',W,shade=(.74,.62,.82),line=0,flags=H_|NOINK,rim=0))
    o.append(I('rocks',T(),shade=(.62,.50,.72),line=2.4,flags=H_|NOSHADOW,rim=.1))
    if net: o.append(I('net',on(0,0)@Sc(1,sq,1),shade=(.80,.66,.80),line=1.6,flags=C_,rim=0))
    return o
def earth(c,r,ro=None,line=4.6,cast=1): return I('earth',T(*c)@(np.eye(4) if ro is None else R(ro))@Sc(r),shade=(.52,.50,.80),line=line,flags=C_ if cast else H_|NOSHADOW,rim=.35,spec=.25)
def trail(P,r,t):   # blue fire behind the ball: P(u) for u seconds ago
    o=[]
    for i in range(1,30):
        a=i*.008;c=P(a);k=1-i/30.5;j=V3(math.sin(i*2.1+t*50),math.cos(i*1.7+t*43),0)*r*.13*(1-k);u=i/30;co=np.array([.85,1.,1.])*(1-min(1,u*2.2))+np.array([.16,.66,1.])*min(1,u*2.2)
        o.append(I('blob',T(*(c+j-V3(0,0,r*(.55+.07*i))))@Sc(r*1.02*k**.7),tuple(co),(1,1,1),0,FL))
    return o
def dust(c,a,n=7,k=1.,seed=1,up=.6):
    o=[]
    if 0<=a<.55:
        g=np.random.default_rng(seed)
        for i in range(n): d=g.uniform(-1,1);z=g.uniform(-.5,1);u=a/.55;S_=k*.24*math.sin(pi*min(1,u*.8+.2))**.8*g.uniform(.6,1.1);o.append(I('puff',T(c[0]+d*k*eo(u)*1.5,c[1]+k*(.1+up*eo(u)*g.uniform(.3,1)),c[2]+z*k*eo(u))@Sc(max(.01,S_)),(1.,.80,.62),(.86,.70,.80),2.6,H_|NOSHADOW,rim=0))
    return o
def camera(e,g,fov,sh=(0,0),ext=6.,roll=0,light=(-.42,.80,.46)):
    e=np.asarray(e,float);g=np.asarray(g,float);d=np.linalg.norm(e-g);v=(e-g)/d;f=s.cam_frame(list(g),d,math.asin(v[1]),math.atan2(v[0],v[2]),fov,46,ext=ext,light=light,shake=sh,roll=roll);f.R=1e-4;return f
def proj(f,P): q=np.array(P)-np.array(f.cam[:]);z=q@np.array(f.f[:]);return np.array([f.cx+f.focal*(q@np.array(f.r[:]))/z,f.cy-f.focal*(q@np.array(f.u[:]))/z]),f.focal/z
def shk(t,*L): 
    v=np.zeros(2)
    for h,a,d in L:
        if 0<=t-h<1.2: v+=a*math.exp(-(t-h)*d)*np.array([math.sin((t-h)*83+1),math.cos((t-h)*71)])
    return v
# ---------------- the rally ----------------
HP=V3(-.50,0,2.75);BP=V3(.35,0,-3.0);FA=math.radians(62);EA=V3(.42,1.95,6.0);GA=V3(.06,1.62,0)
hc=lambda r:V3(HP[0]-.30,.78,HP[2]-.56-r*.92);bc=lambda r:V3(BP[0]+.72,2.45,BP[2]+1.95+r*.92)
def fly(t,a,b,A,B,arc,fast=0.):
    x=(t-a)/(b-a);u=x if not fast else mix(x,eo(c01(x)),fast);return mix(A,B,u)+V3(0,arc*4*u*(1-u),0)
def ballpos(t):
    if t<H1: return fly(t+.12,0,H1+.12,bc(RB[0]),hc(RB[0]),0,.80)+V3(.80,.55,2.3)*math.sin(pi*eo(c01((t+.12)/(H1+.12)))**1.6)
    if t<H2: return fly(t,H1,H2,hc(RB[1]),bc(RB[1]),.5)
    if t<H3: return fly(t,H2,H3,bc(RB[2]),hc(RB[2]),.4)
    if t<H4: return fly(t,H3,H4,hc(RB[3]),bc(RB[3]),.4)
    return bc(RB[4])+V3(-1.5,9,9)*(t-H4)*2.2
def rad(t,k):   # the ball swells at the hit, with a bounce
    h=HITS[k-1] if k else -9;a=t-h;return mix(RB[k-1],RB[k],eo(c01(a/.10)))*(1+.10*osc(a,34,9)) if k else RB[0]
spin=lambda t:rotx(-t*3.1)@rotz(.5)
def hampose(t0,**k):
    t=k.get('t',t0);w=swing(t0,[H1,H3],back=.4);p=dict(pan=sw(HK,w),lean=.10+.10*w,yaw=pi-.55*w*-1*.6,by=.03*abs(math.sin(t*16)),t=t,ps=.55,es=1.12,gy=.15,A=(-.5,.55,.25));p.update(k);return p
def bullpose(t0,hits,**k):
    t=k.get('t',t0);w=swing(t0,hits);p=dict(pan=sw(BK,w),lean=.10+.10*w,yaw=.30*-w,hy=.25*w,hx=.02,t=t,m='bgrin',lid=.40,lidr=.40,ps=.62,by=.03*abs(math.sin(t*13)));p.update(k);return p
def steam(G,t,k=1.): 
    o=[]
    for g in(-1,1):
        for i in range(3): u=(t*2.2+i/3)%1;P=ap(G@Sc(1.3),V3(g*(.17+.62*u),2.02-.10*u,1.12+.25*u));o.append(I('puff',T(*P)@Sc((.05+.13*u)*(1-u)**.5*2*k),(1,.97,.94),(.9,.84,.94),2.2,H_|NOSHADOW,rim=0))
    return o
def turn(t):   # he looks at us and screams, then remembers the ball
    u=io(seg(t,.27,.45));return dict(yaw=mix(.50+.05*math.sin(t*60),pi+.0,u),es=mix(1.32,1.12,u),ps=mix(.42,.55,u),gx=0,sw=t+1,lean=-.05*(1-u))
def shotA(t):
    r=rad(t,0 if t<H1 else 1);b=ballpos(t);HG=on(HP[0],HP[2]);BG=on(BP[0],BP[2])
    o=world()+hamster(HG,hampose(t,m='hopen',**turn(t)))+bull(BG,bullpose(t,[-.12,H2]))+steam(BG,t)+[earth(b,r,spin(t))]+(trail(lambda a:ballpos(t-a) if t-a>-.12 else bc(r),r,t) if t<H1 else [])
    e=EA+V3(0,0,-.25*io(seg(t,0,H1)));f=camera(e,GA,FA,shk(t,(-.12,60,7),(H1,50,8)));return o,f,dict(sky=0,c=proj(f,bc(.3))[0],fx=[(H1,hc(RB[1]),1.0)])
def shotB(t,H,k,cut,end):   # the bull, seen from the net; the ball leaves over our head
    r=rad(t,k if t<H else k+1);b=ballpos(t);BG=on(BP[0],BP[2]-(.25 if k==3 else .1)*eo(seg(t,H,H+.15)));q=osc(t-H,30,7)
    o=world(0)+bull(BG,bullpose(t,[H],m='bgrin' if t<H-.12 else 'broar',es=1+.12*(k==3)+.1*q,lid=.30 if k<3 else .16,sq=1-.05*q*(k-1),sw=(t if k==3 else 0),gx=.0,gy=keys(t,(cut,.45),(H,0))))+steam(BG,t,1+.4*(k>2))+[earth(b,r,spin(t))]
    o+=dust(ap(BG,V3(0,0,0)),t-H,9,1.4,k)
    e=V3(-.9-1.0*(k==3),.95,2.5+.7*(k==3))+V3(0,0,-.35*seg(t,cut,end));f=camera(e,V3(.36,2.15+.2*(k==3),-2.6),math.radians(66),shk(t,(H,60+15*k,7)),roll=-.05 if k==1 else .06);return o,f,dict(sky=0,c=proj(f,V3(.4,2.6,-3))[0],fx=[(H,bc(r)-V3(0,0,r*.9),1.3)])
def shotH(t):   # the hamster, seen from the net
    r=rad(t,2 if t<H3 else 3);b=ballpos(t);z=.55*eo(seg(t,H3,H3+.25));HG=on(HP[0],HP[2]+z);q=osc(t-H3,30,6)
    o=world(0)+hamster(HG,hampose(t,m='hopen' if t<H3 else 'hgrit',es=1.22,ps=.45,gy=.1,sq=1-.14*q,sw=t,lean=-.12 if t>H3 else .02,yaw=pi-.30))+[earth(b,r,spin(t))]+dust(ap(HG,V3(0,0,0)),t-H3,9,.7,5)
    e=V3(1.55,.66,.25)+V3(0,0,.25*seg(t,CH,CB2));f=camera(e,V3(-.55,.86,2.7),math.radians(58),shk(t,(H3,75,7)),roll=.06);return o,f,dict(sky=0,c=proj(f,V3(-.6,.9,3))[0],fx=[(H3,hc(r)+V3(0,0,r*.9),.75)])
def shotS(t):   # it lands on him
    R4=RB[4];hx=V3(HP[0],0,HP[2]+.3);x=seg(t,CH2,LAND);y=mix(9.5,R4*.93,ei(x)) if t<LAND else R4*.93
    if t>=LAND: y+=.10*abs(osc(t-LAND,22,9))
    lift=0
    if t>PEEK: lift=.10*abs(math.sin((t-PEEK)*30))*seg(t,PEEK,PEEK+.1)*(t<LIFT)
    if t>LIFT: lift=mix(.0,1.02,eo(seg(t,LIFT,LIFT+.14)))+.03*math.sin(t*70)-.26*io(seg(t,H5-.17,H5-.05))
    if t>H5: lift=1.1+16*(t-H5)*1.5
    b=hx+V3(0,y+lift,0);sqb=.94 if LAND<=t<LAND+.06 else 1;r=R4*(1 if t<H5 else mix(1,1.5,eo(seg(t,H5,H5+.1))));HG=on(hx[0],hx[2]);o=world(0)
    ro=rotx(-t*2.1)@rotz(.5) if t<LAND else rotx(-LAND*2.1)@rotz(.5+.05*osc(t-LAND,20,5)+(.03*math.sin(t*50) if t>PEEK else 0))
    o.append(I('earth',T(*b)@Sc(1/math.sqrt(sqb),sqb,1)@R(ro)@Sc(r),shade=(.50,.48,.80),line=5,flags=C_ if t<LIFT else H_|NOSHADOW,rim=.35,spec=.25))
    if t<LAND:
        g=io(seg(t,CH2+.16,CH2+.34));o+=hamster(HG,dict(yaw=pi,pan=sw(HK,-.9*1+0),t=t,m='ho' if g>.3 else 'hsmile',es=mix(1.,1.32,g),ps=mix(1.,.38,g),gy=mix(0,.95,g),lean=-.16*g,sw=t if g>.5 else 0,A=(-.42,.62,.3),sq=1-.12*seg(t,LAND-.18,LAND)))
    elif t>LIFT:
        a=t-LIFT;c=osc(a,30,7);u=HU;w=0 if t<H5-.05 else mix(-.35,1,eo(seg(t,H5-.05,H5+.05)));pn=(V3(.0,1.36+lift-1.02,.02),V3(0,1,0),V3(.66,-.72,.25)) if t<H5 else (V3(0,1.55,.05),V3(0,1,0),V3(.66,-.72,.25))
        o+=hamster(HG,dict(yaw=pi,pan=pn,t=t,m='hgrit',es=1.1,ps=.5,lid=.36,lidr=.42,red=.35,sq=1+.10*c-.16*io(seg(t,H5-.17,H5-.05))*(t<H5)+.1*seg(t,H5,H5+.05),tilt=.02*math.sin(t*70),A=(-.10,1.25+lift-1.02,.12) if t<H5 else (-.45,.9,.2),FL=(-.24,0,.02),FR=(.24,0,.02)))
    # all that is left of him: his feet
    if LAND<=t<LIFT:
        for g in(-1,1): tw=.35*math.sin(t*38+g)*seg(t,PEEK,PEEK+.06)+.5*osc(t-LAND,24,6);o.append(I('hfoot',T(hx[0]+g*.24,.13,hx[2]-1.22)@R(rotz(g*(-.35)+tw))@R(rotx(-pi/2+.25))@R(rotz(pi))@Sc(1.5),shade=(.86,.6,.7),line=4,flags=H_|NOSHADOW,rim=.3))
    o+=dust(hx,t-LAND,16,1.6,9,.3)+dust(hx,t-H5,9,.8,3)
    e=keys(t,(CH2,V3(.10,.55,-.15)),(LAND-.12,V3(.05,.50,.05)),(LAND+.02,V3(.2,.85,-2.4)),(LIFT-.05,V3(.1,.75,-2.0)),(LIFT+.1,V3(.05,.62,-.75)),(H5,V3(.05,.62,-.65)));g=keys(t,(CH2,V3(-.6,.86,2.9)),(LAND-.12,V3(-.6,1.0,2.9)),(LAND+.02,V3(-.6,1.55,3)),(LIFT-.05,V3(-.6,1.5,3)),(LIFT+.1,V3(-.6,1.22,3)))
    if t>H5: g=g+V3(0,6*ei(seg(t,H5,WIDE)),0)
    f=camera(e,g,math.radians(60),shk(t,(LAND,110,6),(LIFT,24,8),(H5,70,8)));sh=io(seg(t,CH2+.12,LAND-.05))*(t<LAND)
    return o,f,dict(sky=0,c=proj(f,hx+V3(0,.9,0))[0],dark=.55*sh,fx=[(H5,hx+V3(0,1.5,0),.9),(LAND,hx+V3(0,.3,-1.2),2.2)])
# ---------------- one on top of the other: 21 hits, faster and faster ----------------
TOP=3.50;CT=5.0   # where the hamster stands, where the pans hit
rm=lambda t:float(np.exp(keys(t,(WIDE,math.log(3.0)),(N0,math.log(3.2)),(N0+.7,math.log(6.)),(H26,math.log(RW)))))
def pair(G,t,w=0.,h={},b={},ln=1.,pans=1):
    return bull(G,dict(pan=sw(BU,w) if pans else None,t=t,line=ln,**b))+hamster(G@T(0,TOP-.03,.18),dict(pan=sw(HU,w) if pans else None,t=t,line=ln,**h))
def shotW(t):
    r=rm(t);n=nhit(t);pv=max([x for x in MONT if x<=t],default=N0-.4);nx=min([x for x in MONT if x>t],default=None);a=t-pv
    if t<N0: y=mix(CT+16,CT,seg(t,WIDE,N0)**1.6);w=mix(-1,0,ei(seg(t,N0-.09,N0)))
    elif nx: u=a/(nx-pv);y=CT+4*u*(1-u)*(nx-pv)**1.0*r*.55;w=mix(.6,-.9,io(min(1,u*1.8))) if u<.6 else mix(-.9,0,ei((u-.6)/.4))
    else: y=CT+RW*9*a+0;w=1
    ro=rotx(.5+t*.8)@rotz(.4+t*.35);o=world(0,lines=1)+[earth((0,y+r,0),r,ro,cast=r<5)];ln=min(1.,9/(8+2.2*r)*1.6)
    o+=pair(on(0,0),t,w,dict(m='hgrit',es=1.1,ps=.6,gy=.9,red=.25*seg(t,N0,H26),lid=.2,lidr=.3),dict(m='broar',gy=.8,hx=-.35,es=1.05,ps=.7,sq=1-.05*max(0,1-a/.06)),ln)
    D=10.5+2.75*r;gy=4.2+mix(.42*r,.0,seg(math.log(r),math.log(12),math.log(RW)))+ (0 if r<12 else 1.2*seg(math.log(r),math.log(12),math.log(RW)))
    e=V3(.25*D*math.sin(.5+t*.4),gy+.05*D,D);f=camera(e,(0,gy,0),math.radians(60),shk(t,*[(x,34+i*1.2,14) for i,x in enumerate(MONT)]),roll=.05*math.sin(t*3),ext=7)
    return o,f,dict(sky=seg(math.log(r),math.log(7),math.log(30)),c=proj(f,V3(0,CT,0))[0],fx=[(x,V3(0,CT,.5),(1.2+r*.10)) for x in MONT])
def flip(sep): return T(0,sep,0)@Sc(1,-1,1)     # the other world: the same thing, upside down
def other(sep,o):
    for q in o[:3]: q['emis']=.45
    return [ (lambda a:(a.__setitem__('m',(flip(sep)@np.vstack([a['m'].reshape(3,4),[0,0,0,1]]))[:3].ravel()),a)[1])(q.copy()) for q in o]
def shotD(t):   # quiet. They look up
    a=t-DOWN;br=math.sin(t*15);g=io(seg(t,DOWN+.22,DOWN+.42));o=world(0)+pair(on(0,0),t,-.9,dict(m='ho' if g>.4 else 'hopen',es=1.12+.18*g,ps=mix(.8,.42,g),gy=mix(.1,1,g),sq=1+.03*br,lean=-.10*g),dict(m='bo',es=1.1+.12*g,ps=mix(.8,.45,g),gy=mix(0,1,g),hx=-.30*g,sq=1+.012*br,sw=t))
    f=camera((.5,3.5,6.6-.5*io(seg(t,DOWN,UPV))),(0,3.75,0),math.radians(52),(0,0),ext=7);return o,f,dict(sky=0,c=(s.GW*.5,s.GH*.4),dark=.62*io(seg(t,DOWN+.10,UPV)),calm=1)
SEP=2*(TOP+1.28)+.02
def sepa(t): return SEP+mix(46,0,eo(seg(t,UPV-.25,STOP))) if t>UPV-.25 else 90
def twins(t,late=0.):
    u=t;q=io(seg(u,RAISE,RAISE+.16));w=mix(mix(-1,-.75,q),-.05,ei(seg(u,H27-.07,H27)));sg=1
    wv=WAVE if not late else WAVE2;a=u-wv;up=io(seg(a,0,.10))*(1-io(seg(u,LOOK-.05,LOOK+.08)));A=mix(V3(-.44,.24,.14),V3(-.56,.78+.0,.20),up)+V3(.13*math.sin(a*26)*up,0,0)
    lk=io(seg(u,LOOK,LOOK+.10));gr=u>RAISE-.05
    h=dict(m='hgrit' if gr else 'hsmile' if up>.4 else 'ho',es=1.24 if not gr else 1.08,ps=mix(.5,.85,up) if not gr else .7,gy=mix(.95,-.2,lk*(not gr)) if not gr else .6,gx=.0,lid=.0 if not gr else .32,lidr=.4,A=tuple(A),lean=-.06,blink=int(abs(u-(STOP+.10))<.045),sw=0 if gr else u)
    b=dict(m='bgrin' if gr else 'bo',es=1.12,ps=.5 if not gr else .62,gy=mix(.9,.55,lk),hx=-.24,lid=0 if not gr else .34,lidr=.4,sq=1+.01*math.sin(u*9))
    return pair(on(0,0),t,w,h,b)
def shotU(t):   # the sky is somebody's floor
    sp=sepa(t);W=world(0);o=W+other(sp,world(0)+pair(on(0,0),t,-1.,dict(m='ho',es=1.25,ps=.45,gy=1),dict(m='bo',gy=1,es=1.15,ps=.5,hx=-.3)))+pair(on(0,0)@R(roty(pi)),t,-1.,dict(m='ho',lean=-.12),dict(hx=-.3))
    f=camera((1.0,2.2,8.6),(0,mix(9.2,7.2,io(seg(t,UPV,MEET))),0),math.radians(64),9*np.array([math.sin(t*83),math.cos(t*71)]),ext=7);return o,f,dict(sky=0,c=(s.GW*.5,s.GH*.62),dark=.16,calm=1)
def shotM(t):   # nose to nose
    sp=sepa(t)-.05*ei(seg(t,H27-.05,H27));o=world(0)+twins(t)+other(sp,world(0)+twins(t,1));z=keys(t,(MEET,1.),(STOP,.92),(STOP+.22,.50),(LOOK-.05,.46),(LOOK+.12,.98),(H27-.1,1.03),(H27,.95));D=13.6*z
    f=camera((.9*z,SEP/2+.3,D),(0,SEP/2,0),math.radians(50),4*(t<STOP)*np.array([math.sin(t*83),math.cos(t*71)])+(6*seg(t,RAISE,H27)*np.array([math.sin(t*93),math.cos(t*81)])),ext=8,light=(-.45,.30,.85));return o,f,dict(sky=0,c=(s.GW*.5,s.GH*.5),calm=1,fx=[(H27-.02,V3(0,SEP/2,1),2.)])
# ---------------- hit 27, and whose ball we are ----------------
SPIN0=rotx(1.05)@rotz(-.35)
def tum(t): return rotz(-.25*(t-SPACE))@rotx(.95+(t-SPACE)*.9)
def shotX(t):
    a=t-SPACE;d=RW+3+150*eo(c01(a/.75))*1.0+40*a;c=-d*io(c01(a/.34));fv=math.radians(45);D=390.;x=seg(t,SPACE,BALL);o=[earth((0,-d+0,0),RW,tum(t),5,0),earth((22*a,d*1.25,0),RW,rotz(pi)@tum(t),5,0)]
    G=T(0,-d,0)@R(tum(t));o+=pair(G@T(0,RW,0)@Sc(3.4),t,-.6,dict(m='hopen',es=1.3,ps=.5),dict(m='broar',es=1.2,ps=.5),.45);f=camera((0,c,D),(0,c,0),fv,shk(t,(SPACE,90,5)),light=(-.45,.45,.75))
    return o,f,dict(sky=1,c=proj(f,V3(0,0,0))[0],ring=a,fx=[(SPACE-.02,V3(0,0,60),46.)])
EK=.985
def ballI(t):
    x=seg(t,BALL-.1,TEND-.0);return mix(hc(RB[0])+V3(.35,.75,-.35),bc(RB[0])+V3(0,0,0),mix(x**2.2,x,.25))+V3(0,.9*4*x*(1-x)*.25,0)
def shotI(t):   # -> the ball alone in space, then the whole court round it
    b=ballI(t);r=RB[0];u=io(seg(t,BALL+.04,BALL+.80));dn=norm(EA-GA);k0=(RW/390/math.tan(math.radians(22.5)));D0=r/k0/math.tan(FA/2);e=mix(b+dn*D0,EA,u);g=mix(b,GA,u**1.2);BG=on(BP[0],BP[2]);HG=on(HP[0],HP[2])
    # keep the tumbling world turned to us as in the shot before
    v=norm(e-g);yw=math.atan2(v[0],v[2]);pt=math.asin(v[1]);Q=roty(yw)@rotx(-pt);ro=Q@tum(t);B=earth(b,r,ro,4.6)
    tiny=pair(T(*b)@R(ro)@T(0,r,0)@Sc(r/RW*3.4),t,-.6,dict(m='hopen',es=1.3),dict(m='broar'),max(.08,.45*(1-u))) if t<FADE+.5 else []
    f=camera(e,g,FA,shk(t,(FADE,10,6)));wb=mix(1,-1,io(seg(t,FADE,FADE+.45)));w=wb if t<TEND-.10 else mix(-1,0,ei(seg(t,TEND-.10,TEND)))
    hp=hampose(0,m='hopen',pan=sw(HK,mix(1,-1,io(seg(t,TEND-1.0,TEND-.35)))),t=t,by=.03*abs(math.sin(t*16)),**{**turn(0),'yaw':mix(pi,.50+.05*math.sin((t-TEND)*60),io(seg(t,TEND-.55,TEND-.25))),'es':1.32})
    full=world()+hamster(HG,hp)+bull(BG,bullpose(0,[],pan=sw(BK,w),lean=.10+.10*w,yaw=-.30*w,hy=.25*w,t=t,m='bgrin' if t<TEND-.35 else 'broar',gy=.1))+steam(BG,t)+[B]+tiny
    return full,f,dict(sky=0,c=proj(f,bc(.3))[0],only=[B]+tiny,mixu=io(seg(t,FADE-.14,FADE+.16)))
def shot(t):
    _tn[0]=0
    if t<CB: return shotA(t)
    if t<CH: return shotB(t,H2,1,CB,CH)
    if t<CB2: return shotH(t)
    if t<CH2: return shotB(t,H4,3,CB2,CH2)
    if t<WIDE: return shotS(t)
    if t<DOWN: return shotW(t)
    if t<UPV: return shotD(t)
    if t<MEET: return shotU(t)
    if t<SPACE: return shotM(t)
    if t<BALL: return shotX(t)
    return shotI(t)
# ---------------- skies ----------------
_c={}
def grid(H,W):
    if 'g' not in _c or _c['g'][0].shape!=(H,W): Y,X=np.mgrid[0:H,0:W].astype(np.float32);_c['g']=(Y/H,X/W)
    return _c['g']
def hot(H,W,c,t,calm):
    Y,X=grid(H,W);cx,cy=c[0]/W,c[1]/H;d=np.hypot((X-cx),(Y-cy)*16/9);a=np.arctan2((Y-cy)*16/9,X-cx);u=np.clip(d/.95,0,1)[...,None]
    A,B,C=np.array([255,226,96.]),np.array([255,122,40.]),np.array([206,26,52.]);im=np.where(u<.4,A+(B-A)*(u/.4),B+(C-B)*np.clip((u-.4)/.6,0,1))
    k=np.sin(a*11+t*(.5 if calm else 1.6)+.6*np.sin(a*3));w=np.clip(k*6+.5,0,1)[...,None]*np.clip((d-.10)/.25,0,1)[...,None]*(.10 if calm else .20);return im*(1-w)+np.array([255,244,190.])*w
def stars(H,W,t):
    Y,X=grid(H,W);im=np.array([12,10,40.])+np.exp(-(((X-.72)/.5)**2+((Y-.28)/.30)**2))[...,None]*np.array([96,22,96.])+np.exp(-(((X-.18)/.45)**2+((Y-.78)/.25)**2))[...,None]*np.array([12,44,104.])
    if ('st',W) not in _c:
        g=np.random.default_rng(8);L=np.zeros((H,W),np.uint8)
        for i in range(230): cv2.circle(L,(int(g.random()*W*16),int(g.random()*H*16)),int(W*g.uniform(.0009,.0034)*16),int(g.uniform(110,255)),-1,cv2.LINE_AA,4)
        _c['st',W]=(L/255.)[...,None]
    return im+_c['st',W]*255
def bang(im,p,r,a,seed=0,col=((255,255,255),(255,226,70),(255,120,40))):   # a comic star
    H,W=im.shape[:2];k=[1.0,1.18,1.02,.62][min(3,int(a*30))];g=np.random.default_rng(seed+int(a*30))
    for sc,c in((1.22,(70,16,48)),(1.12,col[2]),(.86,col[1]),(.52,col[0])):
        n=13;P=[(p[0]+math.cos(i*pi/n)*r*k*sc*(1. if i%2==0 else .56)*g.uniform(.86,1.14),p[1]+math.sin(i*pi/n)*r*k*sc*(1. if i%2==0 else .56)*g.uniform(.86,1.14)) for i in range(2*n)];cv2.fillPoly(im,[np.int32(np.clip(np.array(P),-3e4,3e4)*16)],c,cv2.LINE_AA,4)
def base(t):
    o,f,x=shot(t);H,W=s.GH,s.GW;g=lambda sk:hot(H,W,x['c'],t,x.get('calm'))*(1-sk)+stars(H,W,t)*sk if sk<1 else stars(H,W,t);u=x.get('mixu',1.);im=None
    def draw(o,bg):
        im,he=s.render(f,o);h=(he/255.)[...,None];fgk=im.astype(float)
        return np.clip(np.where(h>0,(fgk),0)*1.+0,0,255),h,bg
    def comp(o,bg):   # the renderer mixes its own sky into the edges; render twice as fast by estimating it from the sky colour
        im,he=s.render(f,o);h=he.astype(np.float32)[...,None]/255;a=im.astype(np.float32);ink=np.array([40,20,40.],np.float32);e=(h>0)&(h<1);a=np.where(e,a*.0+cv2.erode(im,np.ones((3,3),np.uint8)).astype(np.float32),a);return bg*(1-h)+a*h
    if u<1: A=comp(x['only'],stars(H,W,t));im=A if u<=0 else A*(1-u)+comp(o,g(0))*u
    else: im=comp(o,g(x['sky']))
    dk=x.get('dark',0)
    if dk: Y,X=grid(H,W);m=np.clip(1-np.hypot((X-.5)*1.1,(Y-.5))/.75,0,1)[...,None];im=im*(1-dk*(1-.55*m))+im*np.array([.30,.34,.95])*dk*(1-.55*m)*.35
    im=np.ascontiguousarray(np.clip(im,0,255).astype(np.uint8))
    if 'ring' in x:
        a=x['ring'];p=x['c'];q=eo(c01(a/.7))
        for k,c,wd in((1.,(255,250,220),.030),(.86,(255,170,60),.018),(.70,(90,200,255),.010)):
            if a<.7: ov=im.copy();cv2.ellipse(ov,(int(p[0]),int(p[1])),(int(W*1.5*q*k)+1,int(W*.36*q*k)+1),-8,0,360,c,max(1,int(W*wd*(1.25-q))),cv2.LINE_AA);im=cv2.addWeighted(ov,1-q**2,im,q**2,0)
    for i,(h,P,r) in enumerate(x.get('fx',[])):
        a=t-h
        if -1e-6<=a<.13:
            q,sc=proj(f,P);mx=.10 if t>N0 and t<H26 else 9;bang(im,q,min(r*sc*.95,W*(.34 if t<SPACE else .9)),a,i*7)
    return im
Wt=(255,255,255);Yl=(255,222,60);Rd=(255,92,84);Cy=(120,226,255)
def text(tx,sz,co):
    if (tx,sz,co) not in _c: im=Image.new('RGBA',(1300,420),(0,0,0,0));ImageDraw.Draw(im).text((650,210),tx,font=ImageFont.truetype(md.FONT,sz),anchor='mm',fill=co,stroke_width=max(9,sz//8),stroke_fill=(44,14,50,255));_c[tx,sz,co]=np.asarray(im).astype(np.float32)
    return _c[tx,sz,co]
def put(im,tx,sz,co,yy,k=1.,rot=0,al=1.):
    H,W=im.shape[:2];k=k*W/1080;M_=cv2.getRotationMatrix2D((650,210),-rot,k);M_[:,2]+=np.array([W*.5-650,H*yy-210]);q=cv2.warpAffine(text(tx,sz,co),M_,(W,H),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR);h=int(H*.30);A=q[:h,:,3:]/255*al;im=im.copy();im[:h]=(im[:h]*(1-A)+q[:h,:,:3]*A).astype(np.uint8);return im
def hud(im,t):
    if t<H1 or t>TEND-.75:
        q=1 if t<1 else seg(t,TEND-.75,TEND-.55);im=put(im,'EVERY HIT',112,Wt,.085,.6+.4*eo(q),-2,min(1,q*3));return put(im,'×2',230,Yl,.168,(.6+.4*eo(q))*(1+.05*math.sin(t*2*pi/TEND*22)),-4,min(1,q*3))
    if t<DOWN+.55:
        n=nhit(t);a=t-HITS[n-1];k=1+(.30 if n<7 else .10)*math.exp(-a*13);al=1-seg(t,DOWN+.40,DOWN+.55);im=put(im,'HIT %d'%n,92,Wt,.058,1,0,al);tx=size(n);return put(im,tx,190 if len(tx)<7 else 160 if len(tx)<8 else 138,Yl if n<5 else Rd if n<26 else Cy,.138,k,-3*math.exp(-a*9)*(1 if n%2 else -1),al)
    return im
ZH=[(H1,.10),(H2,.12),(H3,.12),(H4,.14),(LAND,.20),(H5,.12),(H26,.12),(H27+.02,.22)]
SWN=[(h-.085,h+.10) for h in(H1,H2,H3,H4)]+[(H5-.05,H5+.10),(H27-.07,H27),(TEND-.10,TEND)]
def final(t):
    if any(a<t<b for a,b in SWN): im=np.mean([base(t+j/FPS*.17) for j in(-1,0,1)],0,dtype=np.float32).astype(np.uint8)
    else: im=base(t)
    H,W=im.shape[:2];z=1.;ln=0.
    for h,am in ZH:
        a=t-h
        if 0<=a<.5: z=max(z,1+am*math.exp(-a*11));ln=max(ln,1-a/.30)
    if t<H1: ln=max(ln,.55)
    if N0<t<H26: ln=.45
    if TEND-.4<t: ln=.55*seg(t,TEND-.4,TEND-.1)
    if any(0<=t-h<.034 for h in(LAND,H27+.02)): im=cv2.addWeighted(im,.35,np.full_like(im,255),.65,0)
    if z>1.002: im=cv2.warpAffine(im,np.float32([[z,0,W*.5*(1-z)],[0,z,H*.5*(1-z)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    if ln>.03:
        rg=np.random.default_rng(int(t*15));ov=np.zeros((H,W),np.uint8);c=np.array([W*.5,H*.5]);r0=W*(.62+.35*(1-ln))
        for i in range(44):
            an=(i+rg.random()*.8)/44*2*pi;d=np.array([math.cos(an),math.sin(an)*1.45]);n=np.array([-d[1],d[0]]);wd=W*rg.uniform(.004,.014);r1=r0*rg.uniform(.95,1.3);cv2.fillConvexPoly(ov,np.int32([(c+d*r1)*16,(c+d*W*2+n*wd)*16,(c+d*W*2-n*wd)*16]),255,cv2.LINE_AA,4)
        A=(ov[...,None]/255.)*min(1,ln*1.3)*.55;im=(im*(1-A)+255*A).astype(np.uint8)
    if 'v' not in _c or _c['v'].shape[0]!=H: Y,X=grid(H,W);_c['v']=(1-.18*np.clip(np.hypot((X-.5)*1.1,Y-.5)/.72,0,1)**2.6)[...,None].astype(np.float32)
    im=(im*_c['v']).astype(np.uint8);return hud(im,t)
def sheet(out_,ts,co=8,w=270):
    n=len(ts);co=min(co,n);h=w*16//9;S_=Image.new('RGB',(w*co,h*((n+co-1)//co)))
    for i,t in enumerate(ts): S_.paste(Image.fromarray(final(t)).resize((w,h),Image.LANCZOS),(w*(i%co),h*(i//co)))
    S_.save(out_)
if __name__=='__main__':
    m=sys.argv[1]
    if m=='sheet': s.start(540,960);sheet(sys.argv[2],[float(x) for x in sys.argv[3:]])
    elif m=='still': s.start(1080,1920);Image.fromarray(final(float(sys.argv[3]))).save(sys.argv[2])
    else:
        a,b,o=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4];k=540 if m=='prev' else 1080;s.start(k,k*16//9);e=subprocess.Popen(f'ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s {k}x{k*16//9} -r {FPS} -i - -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -threads 1 {o}'.split(),stdin=subprocess.PIPE)
        for i in range(a,b): e.stdin.write(final(i/FPS).tobytes())
        e.stdin.close();assert e.wait()==0
