"""How long is that tongue? A chameleon misses a fly, and the tongue keeps going: past a balloon, a plane and a saucer (all three stick to it) until it hits the moon.
Then he pulls. The moon lands under him, and that is the grey rock with a face he sits on in the first frame.
The chase stays at the origin with the tip of the tongue; the ground behind it is drawn at any scale (S), so it goes from 1 m to 384,400 km without a cut."""
import sys,math,subprocess,numpy as np,cv2,ctypes as ct
import models as md
import scene as s
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,SHONLY,norm
from PIL import Image,ImageDraw,ImageFont
FPS=30;pi=math.pi;V3=lambda *a:np.array(a,float);H_=NOFOG|HERO;C_=H_|CAST;FL=H_|NOINK|FLAT|NOSHADOW
c01=lambda x:min(1.,max(0.,x));seg=lambda t,a,b:c01((t-a)/(b-a));io=lambda x:x*x*(3-2*x);eo=lambda x:1-(1-x)**3;ei=lambda x:x**3;mix=lambda a,b,u:a+(b-a)*u
osc=lambda a,w=24,d=8:0. if a<=0 else math.exp(-a*d)*math.sin(a*w)
def keys(t,*k):
    if t<=k[0][0]: return np.asarray(k[0][1],float)
    for (a,x),(b,y) in zip(k,k[1:]):
        if t<=b: return np.asarray(x,float)+(np.asarray(y,float)-np.asarray(x,float))*io((t-a)/(b-a))
    return np.asarray(k[-1][1],float)
# ---------------- the clock ----------------
CA=.92;H1,H2,H3=1.90,3.25,4.70;SHD=5.26;CC=5.75;HM=6.75;OPEN=7.12;CD=7.65;YANK=8.40;SEE=9.05;IMP=10.0;PL,UF,BA=10.40,10.56,10.72;FLYB=10.75;EYE=11.12;SH=11.58;TEND=11.7;NF=351
_lk=[(0,1.),(.55,2.2),(CA,9),(H1-.62,170),(H1-.02,300),(H1+.12,300),(H2-.55,2200),(H2-.02,3000),(H2+.12,3000),(H3-.62,310e3),(H3-.02,400e3),(H3+.12,400e3),(SHD,3e6),(CC,30e6),(HM-.03,384.4e6),(YANK+.05,384.4e6),(YANK+.5,60e6),(SEE,1.2e6),(IMP-.05,8.),(IMP,2.),(TEND,1.)]
def length(t): return math.exp(np.interp(t,[a for a,_ in _lk],[math.log(b) for _,b in _lk]))
def speed(t): return (math.log(length(t+.02))-math.log(length(max(0,t-.02))))/.04
# ---------------- helpers ----------------
_tn=[0]
def tube(P,r,vc,M=None,**f):
    i=_tn[0]%md.NT;_tn[0]+=1;v,t=md.tubemesh(P,r,vc);s.L.set_mesh(md.ID['tube%d'%i],len(v),v.ctypes.data_as(ct.c_void_p),len(t),t.ctypes.data_as(ct.c_void_p));return I('tube%d'%i,T() if M is None else M,**f)
def bez(a,b,c,n=18): u=np.linspace(0,1,n)[:,None];return a*(1-u)**2+2*b*u*(1-u)+c*u*u
def ap(M,p): return (M@np.r_[p,1.])[:3]
def eye(e,r,gx=0,gy=0,ps=1.,lid=0,lidr=0,lc=(1,1,1),ls=(.8,.6,.7),line=3.2,blink=0,ec=(1,1,1)):
    if blink: return [I('ball',e@Sc(r,r*1.1,r*.6),lc,ls,line,H_|NOSHADOW,rim=0)]+[I('blob',e@T(k*r*.17,-r*.25*(1-(k/5)**2),r*.62)@Sc(r*.15,r*.11,r*.12),(.16,.07,.14),(1,1,1),0,FL) for k in range(-5,6)]
    g=e@T(gx*r*.42,gy*r*.42,r*.40)@R(roty(gx*.35)@rotx(-gy*.35));o=[I('ball',e@Sc(r,r*1.10,r*.60),ec,shade=(.84,.84,.97),line=line,flags=H_|NOSHADOW,rim=0)]
    o+=[I('ball',g@Sc(.52*r*ps,.62*r*ps,.27*r),(.10,.06,.15),(1,1,1),0,FL),I('ball',g@T(-.17*r*ps,.25*r*ps,.25*r)@Sc(.19*r*ps,.21*r*ps,.06*r),line=0,flags=FL),I('ball',g@T(.19*r*ps,-.24*r*ps,.24*r)@Sc(.09*r*ps,.09*r*ps,.05*r),line=0,flags=FL)]
    if lid>0: o.append(I('lid',e@R(rotz(lidr))@T(0,r*1.12*(1-1.5*lid),0)@Sc(r*1.07,r*1.36,r*.74),lc,ls,line*.8,H_|NOSHADOW,rim=0))
    return o
def look(d,up=(0,1,0)):   # a frame whose z points along d
    z=norm(V3(*d));x=norm(np.cross(V3(*up),z));m=np.eye(3);m[:,0]=x;m[:,1]=np.cross(z,x);m[:,2]=z;return m
PINK=np.array([255,104,140.])
# ---------------- the chameleon ----------------
GREEN=V3(1,1,1);RED=V3(2.1,.36,.55);PALE=V3(1.75,1.08,3.0);PURP=V3(1.5,.42,3.4)
def cham(G,**q):
    p={**dict(t=0,o=0,hx=0,hy=0,hz=0,sq=1,lean=0,mood=GREEN,gl=(0,0),gr=(0,0),es=1,ps=.8,lid=0,blink=0,line=1.,sw=0,tail=0,diz=0),**q};t=p['t'];ln=p['line'];c=tuple(p['mood']);x=1/math.sqrt(p['sq']);sc=abs(np.linalg.det(G[:3,:3]))**(1/3)
    f=dict(col=c,shade=(.60,.66,.78),line=4.6*ln,flags=C_,rim=.4);r=G@R(rotx(p['lean']))@Sc(x,p['sq'],x);o=[I('cbody',r,**f)];i=int(round(c01(p['o'])*(md.NC-1)));oo=i/(md.NC-1.)
    hd=r@T(0,1.42,.42)@R(roty(p['hy'])@rotx(p['hx'])@rotz(p['hz']))@Sc(1.12);o.append(I('ch%d'%i,hd,**f))
    for g,gz in((-1,p['gl']),(1,p['gr'])):
        e=hd@T(g*.60,.25,.42)@R(roty(g*.42+.35*gz[0])@rotx(-.35*gz[1]));o.append(I('ball',e@T(0,0,-.03)@Sc(.315,.315,.24),(.62*c[0],.95*c[1],.34*c[2]),(.60,.66,.78),3.6*ln,C_,rim=.3))
        o+=eye(e@T(0,0,.10),.225*p['es'],gz[0],gz[1],p['ps'],p['lid'],g*.3,(.47*c[0],.88*c[1],.24*c[2]),(.6,.66,.78),3.2*ln,p['blink'])
    if oo<.1: P=np.array([ap(hd,V3(a,-.24+.07*(a/.4)**2-.02*p.get('sad',0),z)) for a,z in zip(np.linspace(-.42,.42,13),md.surf(md.chead(0),[(a,-.24+.07*(a/.4)**2) for a in np.linspace(-.42,.42,13)],2)+.012)]);o.append(tube(P,.022*sc,(60,20,44),shade=(1,1,1),line=0,flags=FL,rim=0))
    for k in range(6): u=k/5.;o.append(I('spk',r@T(0,1.44+.07*math.sin(u*3)-.35*u*u,-.05-1.15*u)@R(rotx(-.25-.6*u)),(c[0],c[1],c[2]),(.7,.6,.6),3*ln,C_,rim=.2))
    for g in(-1,1):
        for z,fz,fx in((.10,.52,.42),(-1.0,-.98,.56)):
            a=ap(r,V3(g*.34,.72,z));b=ap(G,V3(g*fx,.10-.16*abs(fz-.0)*.6,fz));k=(a+b)/2+G[:3,:3]@V3(g*.42,.18,.05);o.append(tube(bez(a,k,b),np.linspace(.17,.125,18)*sc,md.CG,**f));o.append(I('cfoot',G@T(*V3(g*fx,.02-.16*abs(fz)*.6,fz+.05))@R(roty(g*.35)@rotx(.25*np.sign(fz)))@Sc(1.15),**f))
    u=np.linspace(0,1,44);an=-.5+u*u*9.5+.25*math.sin(t*5)*u;rad=.105*(1-.62*u);dy=np.cumsum(np.sin(an)*rad);dx=np.cumsum(np.cos(an)*rad);P=np.array([ap(r,V3(.95*X,.62+Y,-1.25-.25*X)) for X,Y in zip(dx,dy)]);K=np.where((np.sin(u*34)>.35)[:,None],md.CD,md.CG);o.append(tube(P,np.linspace(.22,.07,44)*sc,K,**f))
    if p['sw']>0:
        for i,(X,Y) in enumerate(((-.62,.62),(.66,.58),(-.80,.25),(.82,.2))): w=(p['sw']*1.7+i*.37)%1;o.append(I('ball',hd@T(X*(1+.35*w),Y+.15*w-.5*w*w,.25)@Sc(.05,.08,.05),(.55,.86,1),(.8,.9,1),2.6*ln,H_|NOSHADOW,rim=0,spec=.5))
    if p['diz']:
        for i in range(4): an=t*8+i*pi/2;o.append(I('ball',hd@T(.75*math.cos(an),1.05,.70*math.sin(an)-.2)@Sc(.085),(1,.9,.2),(.9,.8,.6),2.4*ln,H_|NOSHADOW,rim=0))
    return o,ap(hd,V3(0,md.mouthp(oo)[0]-.12*oo,.42)),norm(hd[:3,2])
def tongue(P,r,t,ln=1.):   # P from the mouth to the tip
    P=np.asarray(P);u=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))];K=np.where((np.sin(u*7-t*60)>.55)[:,None],PINK*.93,PINK);return tube(P,r,K,shade=(.80,.48,.74),line=4.6*ln,flags=C_,rim=.45,spec=.6)
def pad(p,d,k=1.,sq=1.,ln=1.): return I('tip',T(*p)@R(look(d))@Sc(k/math.sqrt(sq),k/math.sqrt(sq),k*sq),shade=(.80,.48,.74),line=4.6*ln,flags=C_,rim=.45,spec=.7)
# ---------------- the fly ----------------
def fly(G,**q):
    p={**dict(t=0,m='fscr',es=1.2,ps=.5,gx=0,gy=0,sw=1,line=1.,lid=0,hy=0,hx=0,wind=1.,blink=0),**q};t=p['t'];ln=p['line'];f=dict(shade=(.60,.46,.86),line=4.2*ln,flags=C_,rim=.5);hd=G@R(roty(p['hy'])@rotx(p['hx']));o=[I('fhead',hd,**f),I('fbody',G,**f),I(p['m'],hd,line=0,flags=FL,rim=0)]
    for g in(-1,1):
        o+=eye(hd@T(g*.23,.15,.24)@R(roty(g*.30)@rotx(-.10)),.225*p['es'],p['gx'],p['gy'],p['ps'],p['lid'],g*.4,(.6,.28,.92),(.6,.46,.86),3.2*ln,p['blink'])
        for k,a in enumerate((.62,-.30,.15)): o.append(I('wing',G@T(g*.16,-.22,-.28)@R(rotz(g*(a+.30*math.sin(t*95+k*2)))@roty(g*.25))@Sc(g*1.25,1.25,1),shade=(.80,.86,1),line=2.4*ln if k<2 else 0,flags=H_|NOSHADOW,rim=0,emis=.4))
        b=ap(hd,V3(g*.10,.30,.05));o.append(tube(bez(b,b+hd[:3,:3]@V3(g*.05,.22,.0),b+hd[:3,:3]@V3(g*.20+.03*math.sin(t*50),.34,-.12*p['wind'])),.022*abs(np.linalg.det(G[:3,:3]))**(1/3),md.FD,**{**f,'line':2.6*ln}))
        for k in range(3): a=ap(G,V3(g*.20,-.36-.14*k,-.08-.1*k));w=.10*math.sin(t*44+k*2+g);o.append(tube(bez(a,a+G[:3,:3]@V3(g*.22,.05,.12),a+G[:3,:3]@V3(g*(.34+.03*k),-.20+w,.16)),.030*abs(np.linalg.det(G[:3,:3]))**(1/3),md.FD,**{**f,'line':2.8*ln}))
    if p['sw']>0:
        for i,(X,Y) in enumerate(((-.42,.30),(.45,.26),(-.48,.02),(.5,.0))): w=(t*1.9+i*.37)%1;o.append(I('ball',hd@T(X*(1+.4*w),Y+.3*w,-.1-.4*w)@Sc(.038,.055,.036),(.55,.86,1),(.8,.9,1),2.2*ln,H_|NOSHADOW,rim=0,spec=.5))
    return o
# ---------------- the three passengers ----------------
def balloon(G,t,scr=1,gx=0,gy=0,ln=1.,es=1.3,squash=1.,flat_=0):
    f=dict(line=4.2*ln,flags=C_,rim=.4);o=[I('balloon',G@T(0,.9*(1-squash),0)@Sc(1/math.sqrt(squash),squash,1/math.sqrt(squash)),shade=(.76,.50,.66),spec=.4,**f),I('basket',G,shade=(.72,.56,.62),**f)]
    for a in(.6,2.2,3.9,5.5): o.append(tube(np.array([ap(G,V3(.47*math.cos(a),0,.47*math.sin(a))),ap(G,V3(.44*math.cos(a),.65,.44*math.sin(a))),ap(G,V3(.40*math.cos(a),1.28,.40*math.sin(a)))]),.022*abs(np.linalg.det(G[:3,:3]))**(1/3),(120,70,40),shade=(.7,.6,.7),line=1.6*ln,flags=H_,rim=0))
    h=G@T(0,.42+.03*math.sin(t*40)*scr,.10)@R(rotz(.08*math.sin(t*33)*scr));o.append(I('pig',h,shade=(.86,.60,.72),**f))
    if scr: o.append(I('pscr',h,line=0,flags=FL,rim=0))
    for g in(-1,1):
        o+=eye(h@T(g*.17,.12,.30)@R(roty(g*.25)),.125*es,gx,gy,.55,line=2.6*ln)
        a=ap(G,V3(g*.32,.12,.12));b=ap(G,V3(g*(.55+.04*math.sin(t*31+g)),.62+.08*math.sin(t*37+g),.22)) if scr else ap(G,V3(g*.30,.10,.46));o.append(tube(bez(a,(a+b)/2+G[:3,:3]@V3(g*.08,0,0),b),.085*abs(np.linalg.det(G[:3,:3]))**(1/3),md.PK,shade=(.86,.60,.72),**f))
    return o
def plane(G,t,scr=1,gx=0,gy=0,ln=1.,es=1.3,spin=1):
    f=dict(line=4.2*ln,flags=C_,rim=.4);o=[I('pbody',G,shade=(.80,.56,.60),spec=.4,**f),I('pwing',G,shade=(.80,.56,.60),**f)]
    for k in range(3 if spin else 1): o.append(I('prop',G@T(0,0,1.10)@R(rotz(t*50+k*1.05 if spin else .5)),shade=(.7,.6,.7),line=2.4*ln,flags=H_|NOSHADOW,rim=.2))
    h=G@T(0,1.02,-.20)@R(rotz(.08*math.sin(t*35)*scr))@Sc(.95);o+=[I('dogh',h,shade=(.72,.56,.70),**f),I('cap',h,shade=(.66,.55,.76),**f)]
    if scr: o.append(I('dscr',h,line=0,flags=FL,rim=0))
    for g in(-1,1):
        o+=eye(h@T(g*.155,.09,.27)@R(roty(g*.25)),.125*es,gx,gy,.55,line=2.6*ln);a=ap(h,V3(g*.33,.12,0));o.append(tube(bez(a,a+G[:3,:3]@V3(g*.16,.02,-.08),a+G[:3,:3]@V3(g*.26,-.05+.10*math.sin(t*41+g),-.30)),np.linspace(.07,.11,18)*abs(np.linalg.det(G[:3,:3]))**(1/3),(112,52,30),shade=(.66,.55,.76),**f))
    o.append(tube(np.array([ap(G,V3(0,y,-.20)) for y in np.linspace(.3,.85,8)]),.17*abs(np.linalg.det(G[:3,:3]))**(1/3),(112,52,30),shade=(.66,.55,.76),**f));a=ap(G,V3(0,.72,-.34));P=np.array([a+G[:3,:3]@V3(.10*math.sin(u*7-t*40)*u,.10+.12*math.sin(u*5-t*34)*u,-1.2*u) for u in np.linspace(0,1,16)]);o.append(tube(P,np.r_[np.linspace(.06,.10,15),.03]*abs(np.linalg.det(G[:3,:3]))**(1/3),(255,60,70),shade=(.7,.5,.7),**f));return o
def saucer(G,t,scr=1,gx=0,gy=0,ln=1.,es=1.3):
    f=dict(line=4.2*ln,flags=C_,rim=.45);h=G@T(0,.22,0)@R(rotz(.07*math.sin(t*35)*scr));o=[I('ufo',G@R(roty(t*3)),shade=(.60,.60,.86),spec=.6,**f),I('alien',h,shade=(.50,.66,.86),**f)]
    if scr: o.append(I('ascr',h,line=0,flags=FL,rim=0))
    o+=eye(h@T(0,.50,.30),.26*es,gx,gy,.55,line=3*ln)
    for g in(-1,1): a=ap(h,V3(g*.24,.08,.05));b=ap(h,V3(g*(.62+.05*math.sin(t*30+g)),.42+.12*math.sin(t*36+g),.15)) if scr else ap(G,V3(g*.62,.24,.5));o.append(tube(bez(a,(a+b)/2+G[:3,:3]@V3(g*.10,-.12,0),b),.06*abs(np.linalg.det(G[:3,:3]))**(1/3),(90,240,190),shade=(.50,.66,.86),**f))
    return o
def moon(G,m='msleep',op=0,gx=0,gy=0,ps=.5,ln=1.,es=1.,t=0):
    o=[I('moon',G,shade=(.60,.58,.84),line=5.4*ln,flags=C_,rim=.3),I(m,G,line=0,flags=FL,rim=0)]
    for g in(-1,1):
        n=norm(V3(g*.30,.12,.94));e=G@T(*n)@R(look(n));k=abs(np.linalg.det(G[:3,:3]))**(1/3)
        if op>.05: o+=eye(e@Sc(1,max(.15,op),1),.185*es,gx,gy,ps,line=4*ln,lc=(.88,.87,.91))
        else: P=np.array([ap(G,1.02*norm(V3(g*.30+a,.09-.05*(1-(a/.14)**2),.94))) for a in np.linspace(-.14,.14,11)]);o.append(tube(P,.021*k,(52,24,60),shade=(1,1,1),line=0,flags=FL,rim=0))
    return o
def dust(c,a,n=9,k=1.,seed=1,up=.7,life=.7,col=(1.,.84,.62)):
    o=[]
    if 0<=a<life:
        g=np.random.default_rng(seed)
        for i in range(n): an=g.random()*6.28;u=a/life;S_=k*.42*math.sin(pi*min(1,u*.8+.2))**.8*g.uniform(.6,1.2);d=k*(.4+eo(u)*g.uniform(.9,2.1));o.append(I('puff',T(c[0]+math.cos(an)*d,c[1]+k*(.1+up*eo(u)*g.uniform(.2,1)),c[2]+math.sin(an)*d)@Sc(max(.01,S_)),col,(.84,.70,.80),3,H_|NOSHADOW,rim=0))
    return o
# ---------------- camera ----------------
def camera(e,g,fov,S=1.,sh=(0,0),roll=0,ext=9.,light=(-.45,.78,.55),t=0,space=0):
    e=np.asarray(e,float);g=np.asarray(g,float);d=np.linalg.norm(e-g);v=(e-g)/d;f=s.cam_frame(list(g),d,math.asin(v[1]),math.atan2(v[0],v[2]),fov,S,ext=ext,light=light,shake=sh,roll=roll,t=t,space=space);return f
def proj(f,P): q=np.array(P)-np.array(f.cam[:]);z=q@np.array(f.f[:]);return np.array([f.cx+f.focal*(q@np.array(f.r[:]))/z,f.cy-f.focal*(q@np.array(f.u[:]))/z]),f.focal/z
def shk(t,*L):
    v=np.zeros(2)
    for h,a,d in L:
        if 0<=t-h<1.2: v+=a*math.exp(-(t-h)*d)*np.array([math.sin((t-h)*83+1),math.cos((t-h)*71)])
    return v
rum=lambda t,a:a*np.array([math.sin(t*97),math.cos(t*83)])
# the desert: cactuses where the garden had trees and houses
for i,w in enumerate(s.W):
    k=w[7];n=w[0][0][0]
    if n in('trunk','bush') or n[:5]=='house': c=[(1,1,1),(.86,1.05,1.05),(1.1,1.,.85)][i%3];s.W[i]=([('cactus',(0,0,0),1.35 if k!=5 else 4.,c)],)+w[1:7]+(0,);s.WK[i]=0
    elif k==1 or n in('fence','blanket','basket'): s.WS[i]=0
GR=C_&~HERO
def ground_objs(o):   # things that stand in the sand: the sand may cover them
    for i in o: i['flags']=int(i['flags'])&~HERO
    return o
air=lambda o,h:o if h>.6 else ground_objs(o)
# ---------------- the place: A, D, E ----------------
RM=2.7;MC=V3(0,-1.05,-.35);MT=-.52;CH=T(0,1.52,-.1)@Sc(1.12)
mground=lambda sq=1:T(*MC)@Sc(1/math.sqrt(sq),sq,1/math.sqrt(sq))@R(rotx(MT))@Sc(RM)
def wrecks(t):   # what came down with the last moon (and will again)
    a,b,c=(t-PL,t-UF,t-BA) if t>IMP-.01 else (9,9,9);o=[];fall=lambda a:12*ei(1-c01((a+.30)/.30)) if a<0 else 0
    if a>-.3: o+=air(plane(T(-4.3,.75+fall(a),-4.2)@R(roty(.5)@rotx(1.05+.15*osc(a,24,6)))@Sc(1.25),t if a<.5 else 0,scr=int(a<.2),spin=int(a<0),ln=.8,gx=.4,gy=.5),fall(a))
    if b>-.3: o+=air(saucer(T(4.4,.55+fall(b),-3.8)@R(rotz(.48+.12*osc(b,24,6))@rotx(.25))@Sc(1.25),0 if b>.1 else t,scr=int(b<.2),ln=.8,gx=-.5,gy=.3),fall(b))
    if c>-.3: o+=balloon(T(3.0,.50+fall(c),-9.5)@R(rotz(-.25+.1*osc(c,20,5)))@Sc(1.5),0 if c>.1 else t,scr=int(c<.2),ln=.7,gx=-.3)
    o+=dust((-4.3,.1,-3.4),a if t>IMP else -1,8,1.,3)+dust((4.4,.1,-3.0),b if t>IMP else -1,8,1.,4)+dust((3.,.1,-8.6),c if t>IMP else -1,8,1.1,5);return o
E0,G0,F0=V3(1.7,2.7,8.4),V3(.55,3.25,0),math.radians(60)
TIP0=V3(1.36,3.12,3.7);FLY0=V3(1.74,3.66,5.2)
def tcurve(m,d,p,n=60,sag=.5,wob=0,t=0):
    m=V3(*m);p=V3(*p);L=np.linalg.norm(p-m);u=np.linspace(0,1,n)[:,None];c=m+d*min(L*.45,3.2)+V3(0,sag*.5,0);P=m*(1-u)**2+2*c*u*(1-u)+p*u*u
    if wob: P=P+np.c_[np.sin(u*9-t*50),np.cos(u*8-t*44),0*u]*wob*np.sin(pi*u)
    return P
def shotA(t):
    a=t;near=seg(t,.0,.26);q=ei(seg(t,.34,CA));p=keys(t,(0,TIP0),(.13,TIP0+V3(.52,.42,.75)),(.34,TIP0+V3(.10,.55,.75)));p=p+(V3(1.5,2.9,8.6)-p)*q
    fp=keys(t,(0,FLY0),(.13,FLY0+V3(-1.1,.24,.10)),(.34,FLY0+V3(-1.2,.18,.20)),(.62,FLY0+V3(-.5,.25,.6)));fp=fp+V3(0,3.2,3.2)*ei(seg(t,.55,CA))
    c,m,d=cham(CH,t=t,o=1,hx=-.12,hy=.30,mood=GREEN,gl=(.7,.6),gr=(.3,.6),es=1.15,ps=.7,lean=-.06,sq=1+.05*osc(t,26,7))
    P=tcurve(m,d,p,wob=.10,t=t);o=c+[tongue(P,np.linspace(.20,.25,len(P)),t),pad(p,norm(P[-1]-P[-4]),1.05+.25*q)]+ground_objs(moon(mground(1-.02*osc(t,26,7))))
    o+=fly(T(*fp)@R(roty(-.25+.5*osc(t,20,4))@rotz(.35*osc(t,18,5))@rotx(.1))@Sc(.98),t=t,gx=-.3,gy=-.75,ps=.42,es=1.35)
    f=camera(E0+V3(-.1,0,-.35)*io(seg(t,0,CA)),G0+V3(0,.2,0)*io(seg(t,0,CA)),F0,sh=rum(t,5)+shk(t,(-.04,26,6)),roll=-.05,t=t);return o+wrecks(t),f,dict(line=.45,ground=1)
# ---------------- the chase: B ----------------
EL=math.radians(43);DD=V3(0,math.sin(EL),math.cos(EL));PIT=math.radians(27);HC=3.
SP_=[V3(-1.45,-.55,-.75),V3(1.50,-.75,-1.0),V3(-.10,-2.15,-1.5)]      # where the three stick
def visit(t,h,g,near):   # comes from behind the camera, slows down beside the fly, gets hit
    a=V3(g*4.6,3.2,7.0);u=eo(seg(t,h-.66,h-.22));return a+(near-a)*u
def riders(t,G=None,ln=1.,k=1.):
    o=[];G=np.eye(4) if G is None else G
    for i,(h,g,fn,near) in enumerate(((H1,-1,balloon,V3(-1.12,-.35,1.9)),(H2,1,plane,V3(1.10,.05,1.9)),(H3,-1,saucer,V3(-1.02,.10,1.9)))):
        if t<h-.66: continue
        kk=(.92,.80,.88)[i]
        if t<h: p=visit(t,h,g,near)+V3(0,.06*math.sin(t*9),0);l=io(seg(t,h-.24,h-.16));q=(0,(.0,.2,.0)[i],0);o+=fn(G@T(*p)@R(roty(-g*mix(-.1,.35,l)+((0,-.35,0)[i])))@Sc(kk),t,scr=int(l>.5),gx=-g*.6*l,gy=-.5*l,es=1+.5*l,ln=ln)
        else:
            a=t-h;u=eo(seg(a,0,.22));p=mix(near,SP_[i],u)+V3(.05*math.sin(t*61+i),.05*math.cos(t*53+i),0);sq=1-.35*math.exp(-a*9)*math.cos(a*24);o+=fn(G@T(*p)@R(rotz(g*(.30,-.35,.25)[i]*u+.06*math.sin(t*37+i))@rotx(-.15)@roty((-.0,-.25,0)[i]))@Sc(kk/math.sqrt(sq),kk*sq,kk/math.sqrt(sq)),t+i,scr=1,gx=.1,gy=.5,es=1.4,ln=ln)
            c=p+V3(0,0,-.1);o.append(tube(bez(SP_[i]*.25-DD*.6,SP_[i]*.7-DD*.3,p*1.0+V3(0,-.1,.0),14),np.linspace(.20,.13,14),PINK,G,shade=(.80,.48,.74),line=4*ln,flags=C_,rim=.4,spec=.6))
    return o
def lunge(t):
    v=V3(0,0,0)
    for h,n in((H1,V3(-.85,.1,1.3)),(H2,V3(.85,.2,1.3)),(H3,V3(-.8,.2,1.3))): v+=n*(ei(seg(t,h-.13,h))*(1-io(seg(t,h+.05,h+.30))))
    return v+V3(.20*math.sin(t*5.1),.16*math.sin(t*6.7+1),0)*(1-0)
def flyp(t):
    b=V3(.32*math.sin(t*4.3),1.55+.14*math.sin(t*7),1.35)
    for h,g in((H1,-1),(H2,1),(H3,-1)): w=io(seg(t,h-.60,h-.30))*(1-io(seg(t,h+.25,h+.60)));b=b+V3(-g*.75,.20,.10)*w+V3(-g*.35,.35,0)*osc(t-h,18,6)
    return b
def shotB(t):
    L=length(t);S=max(2.,L*math.sin(EL)/(.3*HC));sp=float(io(c01((math.log10(S)-4.3)/1.0)));dk=io(seg(t,SHD,SHD+.35))
    p=lunge(t);fp=flyp(t);u=np.linspace(0,1,70)**3*420;P=np.array([-DD*x+p*math.exp(-x/2.2)+V3(.20*math.sin(x*.55+t*26),.10*math.cos(x*.5+t*23),0)*min(1,x/3)*math.exp(-x/30) for x in u])[::-1];r=np.maximum(.28,(np.linalg.norm(P-V3(0,4,6),axis=1))*.0036)
    o=[tongue(P,r,t),pad(p,DD+.8*(fp-p)/np.linalg.norm(fp-p),1.12,1+.25*sum(ei(seg(t,h-.13,h))*(t<h)-.5*math.exp(-(t-h)*9)*(t>=h) for h in(H1,H2,H3)))]+riders(t)
    gx,gy=.0,-.9
    for h,g in((H1,-1),(H2,1),(H3,-1)):
        if h-.45<t<h+.25: gx,gy=g*.95,-.35
    if dk>.3: gx,gy=0,.75
    o+=fly(T(*fp)@R(rotz(-.25*math.cos(t*4.3))@rotx(.15-.35*dk)@roty(.1*math.sin(t*6)))@Sc(1.02),t=t,gx=gx,gy=gy,ps=.46-.14*dk,es=1.32+.12*dk,m='fo' if .3<dk<1 else 'fscr')
    fw=V3(0,-math.sin(PIT),-math.cos(PIT));D=keys(t,(CA,5.4),(CA+.35,6.9),(H1,7.0),(H2,7.4),(H3,7.8),(CC,7.0));g=V3(0,keys(t,(CA,.8),(H1,.35),(H3,.15),(CC,.4)),.2);e=g-fw*D;ro=.07*math.sin(t*2.1);sh=rum(t,4+3*min(1.5,speed(t)/6))+shk(t,(H1,70,7),(H2,80,7),(H3,90,7))
    f=camera(e,g,math.radians(56),46,sh,ro,ext=6,t=t);f.R=1e-4
    zr=HC/math.tan(EL);e2=V3(0,HC,zr);fb=camera(e2,e2+fw*D,math.radians(56),S,sh*.3,ro,t=t,space=sp,light=(-.45,.78,.55));return o,f,dict(back=(fb,S,sp),line=min(1,speed(t)/7.),dark=.62*dk,fx=[(h,lunge(h)+V3(0,.1,.4),1.35) for h in(H1,H2,H3)],vp=proj(fb,V3(0,0,0))[0])
# ---------------- the moon: C ----------------
def shotC(t):
    a=t-HM;dist=mix(46,0,ei(seg(t,CC-.15,HM))**.55*.0+seg(t,CC,HM)**1.35) if t<HM else 0;R0=5.2;bump=.45*math.exp(-max(0,a)*7)*math.sin(min(max(0,a),1)*22) if a>0 else 0
    mz=-(R0*1.17+.25)-dist-.35*bump-(0);wake=io(seg(t,OPEN,OPEN+.07));jerk=ei(seg(t,CD-.16,CD))
    my=1.0;G=T(0,my,mz+3.*jerk)@R(rotx(.06)@rotz(.03*math.sin(t*2)))@Sc(R0)
    o=moon(G,'msleep' if t<OPEN else 'mflat',wake,0,-.45,.42,ln=1.15,es=1+.10*osc(t-OPEN,28,7)+.05*wake)
    tp=V3(.10*math.sin(t*5)*(a<0),.70+(0 if a>0 else .1*math.sin(t*6)),0)+V3(0,0,3.*jerk);u=np.linspace(0,1,40);P=np.array([tp+V3(.18*math.sin(x*10-t*26)*(x if a<0 else x*math.exp(-a*5)),-2.6*x**1.4,9.*x) for x in u])[::-1];o+=[tongue(P,np.linspace(.42,.25,40),t),pad(tp,(0,0,-1),1.15+.5*math.exp(-max(0,a)*3)*(a>0),1 if a<0 else .55+.2*(1-math.exp(-a*5)))]
    Gr=T(0,.05,1.3+3*jerk)@Sc(.72);
    for i,(fn,p,ry) in enumerate(((balloon,V3(-2.35,-2.0,0),.55),(plane,V3(1.95,-1.5,.1),-.75),(saucer,V3(-1.35,-3.55,.7),.35))):
        look_=int(a>.12);wk=osc(a,22,5)*.3;o+=fn(Gr@T(*(p+V3(0,wk*.4,-.2*wk)))@R(roty(ry if a<0 or not look_ else ry*.8)@rotz((-.2,.25,.12)[i]+.05*math.sin(t*37+i)*(a<0)+wk*.4))@Sc(.86),t,scr=int(a<.12),gx=(.7,-.7,0)[i],gy=(.3,.3,.8)[i],es=1.35,ln=.9)
    if a<0: fp=V3(.25*math.sin(t*5),2.0+.1*math.sin(t*8),-.7);lk=io(seg(t,CC+.42,CC+.55));dod=eo(seg(t,HM-.16,HM+.10));fp=fp+V3(1.35,1.05,.9)*dod
    else: fp=V3(1.40,2.75+.05*math.sin(t*9),.3)+V3(.25,.45,0)*osc(a,16,5);lk=1;fp=fp+V3(.4,.3,-.0)*eo(seg(a,.1,.4))+V3(0,0,3*jerk)
    hy=(pi*.86*lk*(1-seg(t,HM-.12,HM-.02)) if a<0 else -.55)
    o+=fly(T(*fp)@R(roty(hy)@rotz(-.2*math.cos(t*5)*(a<0)))@Sc(.92),t=t,m='fscr' if a<.15 else 'fo',gx=0 if a<0 else -.8,gy=-.4 if a<0 else -.7,ps=.42,es=1.35)
    if t<HM:
        for i in range(3): w=((t*.9+i/3.)%1);o.append(I('zed',T(1.6+2.2*w+.4*math.sin(w*7),my+2.6+3.8*w,mz+R0*.9)@R(rotz(.25*math.sin(w*9)))@Sc((1.6+1.6*w)*min(1,(1-w)*5)*min(1,w*6)+.01),(1,.95,.55),(.8,.7,.8),4,H_|NOSHADOW,rim=0))
    f=camera(V3(-.35,1.35,9.4-1.1*io(seg(t,CC,HM))-.5*seg(t,HM,CD)),V3(0,1.15,0),math.radians(58),46,rum(t,6*(a<0))+shk(t,(HM,130,6),(OPEN,14,9)),roll=.04*(1-seg(t,CC,HM)),light=(-.35,.55,.95),ext=8);f.R=1e-4
    return o,f,dict(stars=1,line=(.75 if a<0 else 0) if t<CD-.16 else 1,fx=[(HM,V3(0,.75,.3),3.4)],vp=(s.GW*.5,s.GH*.45))
# ---------------- he pulls: D ----------------
DM=norm(V3(.19,.66,-.72))
def mdist(t): return float(np.interp(t,[0,YANK,YANK+.10,YANK+.35,SEE,IMP-.55,IMP-.28,IMP],[46,46,42,33,18.5,10.5,6.4,2.0]))
def shotD(t):
    tug=sum(math.exp(-(t-h)*9)*math.sin(min(1,(t-h)*7)*pi) if t>=h else 0 for h in(CD+.30,CD+.55));y=t>=YANK;st_=io(seg(t,YANK-.22,YANK-.05))*(1-io(seg(t,YANK,YANK+.10)));see=io(seg(t,SEE,SEE+.10));sq=1-.05*tug-.16*st_+.16*osc(t-YANK,22,5)
    mood=GREEN*(1-st_)+RED*st_ if t<YANK else (GREEN+(RED-GREEN)*math.exp(-(t-YANK)*4))*(1-see)+PALE*see
    c,m,d=cham(CH@R(roty(.62)),t=t,o=.62 if not see else .8+.2*see,hx=-.55-.05*tug+.16*st_-.15*see,hy=.10,mood=mood,gl=(.6,.9),gr=(.5,.9),es=1.05+.35*see,ps=mix(.8,.36,see),lid=.35*(1-see)*(t>YANK+.1) ,blink=int(st_>.35),lean=-.10+.16*tug-.34*st_*-1-.18*osc(t-YANK,14,3),sq=sq,sw=t if (t>CD+.5) else 0,hz=.04*math.sin(t*45)*(st_+see))
    dm=mdist(t)-.8*tug;mp=m+DM*dm;tp=mp-DM*(RM*1.15);k=c01((dm-6)/20);P=tcurve(m,d,tp,wob=.05*(t>YANK),t=t,sag=(-.5+.6*tug)*(t<YANK)+.9*(t>=YANK)*(dm>5));o=c+[tongue(P,np.maximum(.17,np.linalg.norm(P-E0,axis=1)*.009),t),pad(tp,DM,1.1)]
    X=-DM;Gm=T(*mp)@R(look(norm(X*.6+norm(E0-mp)*.8)))@R(rotz(.10*math.sin(t*12)*(t>YANK)))@Sc(RM);o+=moon(Gm,'mflat' if t<YANK else 'mscr',1,-.2,-.7,.45,ln=mix(1,.6,k),es=1.1)
    B=R(look(norm(V3(-.1,-.25,1))))
    for i,(fn,q) in enumerate(((balloon,V3(-1.9,-.6,1.6)),(plane,V3(1.9,.2,1.4)),(saucer,V3(-.3,-2.1,2.0)))):
        pp=mp+q*(1+.0*t)+norm(E0-mp)*1.4-DM*1.0;o+=fn(T(*pp)@B@R(rotz(.4*math.sin(t*9+i*2)*(t>YANK)))@Sc(.80),t+i,scr=int(t>YANK),gy=-.8,es=1.4,ln=mix(1,.55,k))
    if t>YANK+.2: fp=m+DM*max(2.6,dm*.62-1.5)+V3(-1.0,-.1,1.6)+V3(.35*math.sin(t*9),.2*math.sin(t*11),0);o+=fly(T(*fp)@R(rotx(.35)@rotz(.3*math.sin(t*9)))@Sc(.92),t=t,gy=-.6,ps=.4,es=1.35,ln=mix(1,.6,k))
    o+=ground_objs(moon(mground()));sh=io(seg(t,SEE-.1,IMP-.1))
    f=camera(keys(t,(CD,V3(.3,1.25,8.2)),(YANK,V3(.4,1.1,7.4)),(SEE,V3(.4,.95,8.6)),(IMP,V3(.5,.95,8.2))),keys(t,(CD,V3(.55,4.2,0)),(YANK,V3(.5,4.1,0)),(SEE,V3(.6,4.6,0))),math.radians(64),sh=shk(t,(CD+.3,14,9),(CD+.55,18,9),(YANK,46,6))+rum(t,16*sh),roll=.03,t=t);return o,f,dict(ground=1,dark=.60*sh,line=.0 if t<YANK else .35+.6*sh,flash=ei(seg(t,IMP-.07,IMP)))
# ---------------- the dust settles: E ----------------
def shotE(t):
    a=t-IMP;sq=1-.30*math.exp(-a*5)*math.cos(a*19);z=io(seg(t,EYE,EYE+.10));g=io(seg(t,SH-.20,SH-.10));go=eo(seg(t,SH,TEND));spin=lambda q:(.8*math.cos(t*13+q),.8*math.sin(t*13+q))
    fb=keys(t,(FLYB,V3(-5.2,5.6,1.5)),(EYE-.10,V3(-.9,4.5,3.2)),(EYE+.14,V3(1.2,3.6,3.9)),(SH,V3(1.6,3.75,4.5)),(TEND,FLY0))+V3(0,.12*math.sin(t*17),0)*(t<SH)
    e1=(mix(0,.55,z),mix(-.2,.65,z));e2=(mix(0,.3,z),mix(-.2,.65,z));c,m,d=cham(CH@T(0,.0,0),t=t-TEND,o=mix(.0,.25,g)+.75*go*(go>0),hx=mix(.10,-.12,z)+.14*g*(1-go),hy=mix(-.0,.30,z),hz=.16*math.sin(t*7)*(1-z),mood=PALE+(GREEN-PALE)*io(seg(t,IMP+.35,EYE)),gl=spin(0) if t<EYE else e1,gr=spin(2.4) if t<EYE else e2,es=1.1+.05*z,ps=mix(.6,.75,z)-.05*go,lean=.05*(1-z)-.06*z+.12*g*(1-go),sq=sq-.10*g*(1-go),diz=int(t<EYE-.05))
    o=c+ground_objs(moon(mground(1-.16*math.exp(-a*6)*math.cos(a*21)),'mflat' if t<EYE-.1 else 'msleep',1-io(seg(t,EYE-.22,EYE-.08)),spin(1)[0],spin(1)[1],.5))+wrecks(t)
    if t>FLYB: o+=fly(T(*fb)@R(roty(mix(.5,-.25,seg(t,EYE,TEND)))@rotx(.1*go))@Sc(.98),t=t-TEND,m='fgrin' if t<SH-.02 else 'fscr',gx=mix(-.2,-.3,go),gy=mix(-.2,-.75,go),ps=mix(.85,.42,go),es=mix(1.05,1.35,go),lid=.3*(t<SH),sw=int(t>SH))
    if t>SH: p=m+(TIP0-m)*go;P=tcurve(m,d,p,wob=.10*go,t=t-TEND);o+=[tongue(P,np.linspace(.20,.25,len(P)),t-TEND),pad(p,norm(P[-1]-P[-4]),1.05)]
    o+=dust((0,.2,1.5),a,20,1.7,7,.8,.8)+dust((0,.2,1.5),a-.05,14,1.2,8,1.2,.7)
    f=camera(keys(t,(IMP,V3(.5,1.7,10.6)),(EYE-.1,V3(.7,1.8,9.7)),(TEND,E0)),keys(t,(IMP,V3(.1,2.7,0)),(EYE-.1,V3(.1,2.8,0)),(TEND,G0)),F0,sh=shk(t,(IMP,130,5),(PL,24,8),(UF,24,8),(BA,24,8))+rum(t-TEND,5*go),roll=-.05*io(seg(t,EYE,TEND)),t=t-TEND);return o,f,dict(ground=1,flash=1-seg(t,IMP,IMP+.12),line=.45*go,fx=[(PL,V3(-4.3,.4,-3.),1.4),(UF,V3(4.2,.4,-2.6),1.4),(BA,V3(3,.4,-8),1.5)])
def shot(t):
    _tn[0]=0;return (shotA if t<CA else shotB if t<CC else shotC if t<CD else shotD if t<IMP else shotE)(t)
# ---------------- pictures ----------------
_c={}
def grid(H,W):
    if 'g' not in _c or _c['g'][0].shape!=(H,W): Y,X=np.mgrid[0:H,0:W].astype(np.float32);_c['g']=(Y/H,X/W)
    return _c['g']
def bang(im,p,r,a,seed=0,col=((255,255,255),(255,240,110),(255,70,120))):
    k=[1.0,1.18,1.02,.62][min(3,int(a*30+.01))];g=np.random.default_rng(seed+int(a*30+.01))
    for sc,c in((1.22,(70,16,48)),(1.12,col[2]),(.86,col[1]),(.52,col[0])):
        n=13;P=[(p[0]+math.cos(i*pi/n)*r*k*sc*(1. if i%2==0 else .56)*g.uniform(.86,1.14),p[1]+math.sin(i*pi/n)*r*k*sc*(1. if i%2==0 else .56)*g.uniform(.86,1.14)) for i in range(2*n)];cv2.fillPoly(im,[np.int32(np.clip(np.array(P),-3e4,3e4)*16)],c,cv2.LINE_AA,4)
def grade(im):   # a hot evening: warm light, magenta in the blue of the sky
    a=im.astype(np.float32)/255;l=a.mean(2,keepdims=True);b=np.clip((a[...,2:]-a[...,:1])*2.2,0,1);hot=np.concatenate([.86+.2*l,.02+.95*l**2.2,.50-.12*l],2);a=a*(1-b*.92)+hot*b*.92;return np.clip(a*255,0,255)
def stars(H,W,t):
    if 'st' not in _c:
        g=np.random.default_rng(3);im=np.zeros((H,W,3),np.float32);Y,X=grid(H,W);im[:]=(34,14,66);n=cv2.resize(g.random((9,6)).astype(np.float32),(W,H),interpolation=cv2.INTER_CUBIC)[...,None];im=im+n*np.array([70,6,74]);
        for i in range(260): x,y=g.random()*W,g.random()*H;cv2.circle(im,(int(x*16),int(y*16)),int(16*W/1080*g.uniform(1,3.6)),(255,245,235),-1,cv2.LINE_AA,4)
        _c['st']=im
    return _c['st']
def zoomblur(im,c,k):
    if k<.004: return im
    H,W=im.shape[:2];o=im.astype(np.float32)
    for i in range(4): z=1+k*2.**-i;o=(o+cv2.warpAffine(o,np.float32([[z,0,c[0]*(1-z)],[0,z,c[1]*(1-z)]]),(W,H),borderMode=cv2.BORDER_REFLECT))/2
    return o
def noshade(o):   # towers beside or behind the camera would throw shadows from nowhere
    for i in o:
        m=i['m'].reshape(3,4)
        if m[2,3]>.8 or np.linalg.norm(m[:,1])*(250 if md_b(i) else 1)>1.6: i['flags']=int(i['flags'])&~CAST
    return o
_bl={v for k,v in md.ID.items() if k[:3]=='bld'};md_b=lambda i:int(i['mesh']) in _bl
def base(t):
    o,f,x=shot(t);H,W=s.GH,s.GW
    if 'ground' in x:
        f.sand=1;im,he=s.render(f,s.world(1.,np.array(f.cam[:]),f.R,t if t<CD else t-TEND,f.focal)+o)
        hm=s.render(f,[(lambda q:(q.__setitem__('flags',int(q['flags'])|HERO),q)[1])(i.copy()) for i in o])[1] if 0 else None
        im=im.astype(np.float32);sk=_skymask(f,H,W)*(1-he.astype(np.float32)[...,None]/255);g=grade(im);im=im*(1-sk)+g*sk if sk is not None else im
    else:
        if 'back' in x:
            fb,S,sp=x['back'];fb.sand=1;bg,_=s.render(fb,noshade(s.world(S,np.array(fb.cam[:]),fb.R,t,fb.focal)) if sp<1 else []);bg=bg.astype(np.float32);sk=_skymask(fb,H,W);bg=bg*(1-sk*(1-sp))+grade(bg)*sk*(1-sp)
            bg=zoomblur(bg,x['vp'],min(.09,.011*speed(t)))
        else: bg=stars(H,W,t);bg=zoomblur(bg,x['vp'],.10 if t<HM else 0)
        im,he=s.render(f,o);h=he.astype(np.float32)[...,None]/255;a=im.astype(np.float32);e=(h>0)&(h<1);a=np.where(e,cv2.erode(im,np.ones((3,3),np.uint8)).astype(np.float32),a);im=bg*(1-h)+a*h
    dk=x.get('dark',0)
    if dk: Y,X=grid(H,W);m=np.clip(1-np.hypot((X-.5)*1.1,(Y-.58))/.60,0,1)[...,None];im=im*(1-dk*(1-.55*m))+im*np.array([.60,.20,.85])*dk*(1-.55*m)*.5
    im=np.ascontiguousarray(np.clip(im,0,255).astype(np.uint8))
    for i,(h,P,r) in enumerate(x.get('fx',[])):
        a=t-h
        if -1e-6<=a<.13: q,sc=proj(f,P);bang(im,q,min(r*sc*.6,W*.55),a,i*7)
    if x.get('wipe',0)>0:   # the tongue goes over the lens
        q=x['wipe'];cv2.circle(im,(int(W*(.62-.12*q)),int(H*(.55-.05*q))),int(W*1.25*q**1.5),(130,22,70),-1,cv2.LINE_AA);cv2.circle(im,(int(W*(.62-.12*q)),int(H*(.55-.05*q))),int(W*1.2*q**1.5),(255,104,140),-1,cv2.LINE_AA)
    if x.get('flash',0)>0: im=cv2.addWeighted(im,1-x['flash'],np.full_like(im,255),x['flash'],0)
    return im,x.get('line',0)
def _skymask(f,H,W):   # what lies above the horizon, soft
    Y,X=grid(H,W);a=(X*W-f.cx)/f.focal;b=-(Y*H-f.cy)/f.focal;dy=f.r[1]*a+f.u[1]*b+f.f[1];return np.clip(dy/.03+.2,0,1)[...,None]
Wt=(255,255,255);Yl=(255,222,60);Rd=(255,84,84);Cy=(110,232,255)
def text(tx,sz,co):
    if (tx,sz,co) not in _c:
        if len(_c)>60: [ _c.pop(k) for k in list(_c) if isinstance(k,tuple)]
        im=Image.new('RGBA',(1300,420),(0,0,0,0));ImageDraw.Draw(im).text((650,210),tx,font=ImageFont.truetype(md.FONT,sz),anchor='mm',fill=co,stroke_width=max(10,sz//7),stroke_fill=(44,14,60,255));_c[tx,sz,co]=np.asarray(im).astype(np.float32)
    return _c[tx,sz,co]
def put(im,tx,sz,co,yy,k=1.,rot=0,al=1.):
    H,W=im.shape[:2];k=k*W/1080;M_=cv2.getRotationMatrix2D((650,210),-rot,k);M_[:,2]+=np.array([W*.5-650,H*yy-210]);q=cv2.warpAffine(text(tx,sz,co),M_,(W,H),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR);h=int(H*.30);A=q[:h,:,3:]/255*al;im=im.copy();im[:h]=(im[:h]*(1-A)+q[:h,:,:3]*A).astype(np.uint8);return im
def label(L):
    if L<995: return '%d M'%max(1,round(L if L<20 else L/10*1)*(1 if L<20 else 10))
    L=L/1000
    if L<9.95: return '%.1f KM'%L
    n=1 if L<100 else 10 if L<1000 else 100;return f'{int(round(L/n)*n):,} KM'
def hud(im,t):
    if IMP-.12<t<IMP+.02: return im
    L=length(t);k=1.
    for h in(H1,H2,H3,HM,YANK): k=max(k,1+.34*math.exp(-(t-h)*11)) if t>=h else k
    v=label(L) if t<IMP else '0 M' if t<SH+.03 else '1 M';im=put(im,'TONGUE',84,Wt,.055);return put(im,v,150 if len(v)<9 else 118,Yl if L<990 else Rd if L<3e5 else Cy,.122,k,3*math.sin(t*40)*(k-1)*6)
ZH=[(H1,.12),(H2,.13),(H3,.14),(HM,.22),(OPEN,.05),(YANK,.12),(IMP,.14)]
def final(t):
    im,ln=base(t);H,W=im.shape[:2];z=1.
    for h,am in ZH:
        a=t-h
        if 0<=a<.5: z=max(z,1+am*math.exp(-a*11));ln=max(ln,(1-a/.30)*(h!=OPEN))
    if any(-1e-6<=t-h<.032 for h in(H1,H2,H3,HM)): im=cv2.addWeighted(im,.45,np.full_like(im,255),.55,0)
    if z>1.002: im=cv2.warpAffine(im,np.float32([[z,0,W*.5*(1-z)],[0,z,H*.5*(1-z)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    if ln>.03:
        rg=np.random.default_rng(int(t*15+.01));ov=np.zeros((H,W),np.uint8);c=np.array([W*.5,H*.5]);r0=W*(.62+.35*(1-ln))
        for i in range(44):
            an=(i+rg.random()*.8)/44*2*pi;d=np.array([math.cos(an),math.sin(an)*1.45]);n=np.array([-d[1],d[0]]);wd=W*rg.uniform(.004,.014);r1=r0*rg.uniform(.95,1.3);cv2.fillConvexPoly(ov,np.int32([(c+d*r1)*16,(c+d*W*2+n*wd)*16,(c+d*W*2-n*wd)*16]),255,cv2.LINE_AA,4)
        A=(ov[...,None]/255.)*min(1,ln*1.3)*.5;im=(im*(1-A)+255*A).astype(np.uint8)
    if 'v' not in _c: Y,X=grid(H,W);_c['v']=(1-.18*np.clip(np.hypot((X-.5)*1.1,Y-.5)/.72,0,1)**2.6)[...,None].astype(np.float32)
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
