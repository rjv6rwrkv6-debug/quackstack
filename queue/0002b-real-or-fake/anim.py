"""Real or fake? Every shadow is real: a point light at the lamp, a shadow map, and the thing you see at the reveal."""
import os,sys,math,subprocess,numpy as np,cv2
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
import stage
from croc import croc as croc_,C0,smooth,tube,H_,props
from PIL import Image,ImageDraw,ImageFont
import scene as s
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,SPOT,norm
FPS=30;TEND=19.0;NF=570
c01=lambda x:min(1.,max(0.,x)); seg=lambda t,a,b:c01((t-a)/(b-a)); io=lambda x:x*x*(3-2*x); eo=lambda x:1-(1-x)**3
def keys(t,k):
    if t<=k[0][0]: return k[0][1]
    for (a,x),(b,y) in zip(k,k[1:]):
        if t<=b: return x+(y-x)*io((t-a)/(b-a))
    return k[-1][1]
# --- the clock ---
SNAP=[.42,.92,1.42];SNAPB=[2.98,3.30,3.62,4.05]
P1,P1e,P2,P2e=2.50,2.86,4.62,4.96
TOUCH=6.75;P3,P3e,CIN,P4,P4e=7.42,7.76,8.70,10.05,10.40
DIN=12.55;SEE=13.45;P5,P5e=15.35,16.15
YELL=17.35;OFF=18.02;ON=TEND
# --- light ---
LP=np.array([6.2,1.35,3.4]);AX=norm(np.array([.25,2.25,-2.])-LP);ZL=LP[2]-stage.WZ
def obj(sx,sy,z):   # where a thing at depth z has to be for its shadow to fall on (sx,sy)
    f=(LP[2]-z)/ZL;return np.array([LP[0]+(sx-LP[0])*f,LP[1]+(sy-LP[1])*f,z])
ZK=1.78;HW=dict(line=3.0,flags=HERO|CAST|NOFOG|NOSHADOW,shade=(.66,.66,.84))
def bar(a,b,r,col):
    a=np.array(a,float);b=np.array(b,float);d=b-a;L=np.linalg.norm(d);d/=L;x=norm(np.cross(d,[.1,.2,1.]));z=np.cross(x,d);m=np.eye(4);m[:3,0]=x*r;m[:3,1]=d*L;m[:3,2]=z*r;m[:3,3]=a;return I('bar',m,col=col,line=2.4,flags=HW['flags'],shade=(.7,.62,.74))
# --- duck with stretchy wings ---
def duck(p,G,left=None,right=None):   # left/right: world point for the wing on that side (q=-1, +1)
    o=s.duck(p);k=0
    for q in o: b=np.eye(4);b[:3]=q['m'].reshape(3,4);q['m']=(G@b)[:3].ravel();q['flags']|=NOSHADOW
    sc=np.linalg.norm(G[:3,0])
    for q in o:
        if q['mesh']==s.ID['wing']:
            tg=(left,right)[k];k+=1
            if tg is None: continue
            c=q['m'].reshape(3,4)[:,3].astype(float);c=c+np.array([0,.02,.03])*sc;d=np.array(tg,float)-c;L=np.linalg.norm(d);z=-d/L;x=norm(np.cross([0,1,0],z)) if abs(z[1])<.8 else np.array([0,0,1.]);x=norm(np.array([0,0,1.])-z*z[2]) ;y=np.cross(z,x);m=np.eye(4);m[:3,0]=x*sc;m[:3,1]=y*.62*sc;m[:3,2]=z*(L/.31);m[:3,3]=c;q['m']=m[:3].ravel()
    return o
def shears(x,y,z,d,op,rot=0,k=1.):
    A=T(x,y,z)@R(rotz(rot))@Sc(d*k,k,k);o=[]
    for q in(1,-1):
        B=A@T(0,0,q*.014)@R(rotz(q*op*.50))@Sc(1,q,1);o+=[I('zblade',B,shade=(.66,.70,.88),line=2.8,flags=HW['flags'],spec=.6,rim=.2),I('grip',B,shade=(.80,.52,.66),line=3.0,flags=HW['flags'],spec=.4)]
    return o+[I('screw',A@T(0,0,.03),line=2,flags=HW['flags'])]
# --- kit 1: a donut on a fork (an eye and horns) and zigzag shears (jaws) ---
def snapo(t,L):  # opening of the jaws
    o=1.
    for a in L:
        if t<a-.16: continue
        if t<a: o=1+.25*seg(t,a-.16,a-.06) if t<a-.06 else 1.25*(1-seg(t,a-.06,a))
        else: o=seg(t,a+.07,a+.26)
    return o
def kit1(t):
    ad=keys(t,[(0,.54),(.30,.55),(.55,.64),(.95,.68),(1.05,.77),(1.42,.86),(2.2,.86)]) if t<P1e else .86
    bob=.05*math.sin(t*5.1);sx=1.72-ad;sy=2.34+bob;op=snapo(t,SNAP+SNAPB)
    if t>3.75: op=max(.12,op)
    p=obj(sx,sy,ZK);rot=.06*math.sin(t*4.1)-.04;e=obj(sx+.30,sy+.66+.03*math.sin(t*6),ZK-.03);o=shears(*p,-1,.12+.88*op,rot,1.0)
    o+=[I(m,T(*e)@R(rotx(math.pi/2))@Sc(2.45),line=2.8 if m!='sprk' else 0,flags=HW['flags'],shade=(.80,.62,.78),spec=.2) for m in('donut','icing','sprk')]
    o+=[I('tines',T(e[0],e[1]+.14,ZK-.03)@Sc(1.05),**HW),bar(e+[0,-.17,0],e+[.10,-.62,.02],.017,(206/255,216/255,232/255))]
    return o,p,e
# --- kit 2: an apple with eight bent straws, on a rod ---
STR=[(1,.62,.34,.27),(1,.22,.40,.36),(1,-.18,.38,.40),(1,-.58,.30,.38)]
def spider(c,t,k=1.):
    o=[I('knob',T(*c)@Sc(.150*k,.138*k,.150*k),col=(.93,.22,.20),line=3.2,flags=HW['flags'],shade=(.72,.5,.7),spec=.6),I('knob',T(c[0],c[1]-.12*k,c[2])@Sc(.085*k,.075*k,.085*k),col=(.93,.22,.20),line=3.0,flags=HW['flags'],shade=(.72,.5,.7)),bar(c+np.array([0,.12*k,0]),c+np.array([.02,.20*k,0]),.014,(.45,.30,.18))]
    for i,(q,a,l1,l2) in enumerate(STR*2):
        q=1 if i<4 else -1;w=.16*math.sin(t*9+i*1.7);a1=a+.35+w;d1=np.array([q*math.cos(a1),math.sin(a1),0]);d2=np.array([q*math.cos(a1-1.45),math.sin(a1-1.45),0]);b=c+d1*l1*.80*k;e=b+d2*l2*.95*k
        for u,v,cc in((c+d1*.10*k,b,(1,1,1)),(b,e,(1,.42,.52))): o.append(bar(u,v,.0165*k,cc))
        o.append(I('knob',T(*b)@Sc(.0185*k),line=2.0,flags=HW['flags']))
    return o
def kit2(t):
    sy=keys(t,[(P2,4.9),(P2e+.05,4.5),(5.45,3.25),(5.62,3.42),(6.05,2.62),(6.2,2.74),(6.60,2.10),(TOUCH,1.92),(7.1,2.25),(P3e,2.5),(CIN,2.5)])+.06*math.sin(t*6.3)
    if t>P3e: sy+=.22*math.sin((t-P3e)*7.5)*(1-seg(t,CIN,CIN+.25))
    sx=.10+.12*math.sin(t*2.1);c=obj(sx,sy,ZK);tip=np.array([c[0]+.02,2.62+.35*(c[1]-1.7),ZK]);h=np.array([5.42,1.02,ZK+.10])
    return spider(c,t if t<CIN+.2 else CIN+.2,.98)+[bar(c+[.02,.2,0],tip,.006,(.95,.95,.9)),bar(h-(tip-h)*.12,tip,.021,(.72,.46,.27))],c,h
# --- the duck at the lamp ---
DX=4.98
def prank(t):
    p=dict(s.P0);p.update(x=0,yaw=-.35,gx=-.012,gy=.012,by=.5);k=lambda *a:keys(t,a)
    if t<P2+.17:
        kit,pv,e=kit1(t);a=t-P1e
        for n in SNAPB:
            if n<t<n+.2: p['sq']=1-.05*math.sin(math.pi*(t-n)/.2)
        p['yaw']=k((3.62,-.45),(3.85,.12));p['gx']=k((3.62,-.022),(3.8,.0));p['gy']=k((3.62,.022),(3.8,0));p['hp']=k((3.62,-.16),(3.85,.02))
        if 3.86<t<4.6: x=(t-3.86);p['open']=.45*abs(math.sin(x*12.5));p['blink']=.8;p['sq']=1+.035*math.sin(x*25);p['hr']=.08*math.sin(x*12)
        G=T(DX,0,ZK+.04)@Sc(1.0);return kit+duck(p,G,left=e+[.10,-.62,.05],right=pv+[.33,-.06,.06])
    kit,c,h=kit2(t);G=T(DX+.14,0,ZK+.04)
    p['yaw']=k((8.0,-.35),(8.25,.10),(CIN+.25,.10),(CIN+.75,-.62));p['gx']=k((8.2,0),(CIN+.30,0),(CIN+.45,-.026));p['gy']=k((CIN+.6,.0),(CIN+.9,.012));p['ps']=k((CIN+.55,1),(CIN+.75,.55))
    if 7.95<t<CIN+.15: x=t-7.95;p['open']=.45*abs(math.sin(x*12.5));p['blink']=.8;p['sq']=1+.035*math.sin(x*25);p['hr']=.08*math.sin(x*12)
    if t>CIN+.75: p['hop']=0;p['tilt']=.012*math.sin(t*60);p['open']=k((9.55,0),(9.63,.22),(9.72,0));p['sq']=k((9.5,1),(9.6,1.06),(9.8,.94))
    fl=np.array([DX+.52,.50+.0*t,1.12]);return kit+duck(p,G,left=None,right=h)
# --- crocodile ---
def crocpose(t):
    p=dict(C0);k=lambda *a:keys(t,a);p.update(x=-.48,z=.75,yaw=.10,open=.05,gy=0);x,z=p['x'],p['z']
    ar=np.array([.36,.44,.10]);al=np.array([-.36,.44,.10])   # hands, relative
    if t<P1e+.1:   # 1: humming, does not notice
        p['hr']=.10*math.sin(t*6.2)*(1-seg(t,.95,1.05));p['tilt']=.05*math.sin(t*6.2)*(1-seg(t,.95,1.05));p['blink']=.0;p['lid']=k((0,.75),(.92,.75),(1.02,.0));p['open']=.05
        p['gx']=k((.95,0),(1.05,.030));p['yaw']=k((0,.10),(1.08,.10),(1.36,2.35),(1.56,2.35),(1.72,.05));p['hp']=k((1.1,0),(1.34,-.40),(1.56,-.40),(1.7,-.18));p['ps']=k((1.4,1),(1.6,.42))
        if t>1.64:
            a=t-1.64;p['open']=k((1.64,.1),(1.74,1.15));p['gx']=0;p['y']=.62*max(0,math.sin(math.pi*min(1,a/.46))) ;p['sq']=k((1.52,1),(1.62,.72),(1.74,1.25),(2.02,1.0),(2.12,.80),(2.24,1.05));p['hr']=.07*math.sin(t*70);ar=np.array([.40,.98+.05*math.sin(t*50),.12]);al=np.array([-.40,.98-.05*math.sin(t*50),.12])
        if t>2.16: p['yaw']=k((2.16,.05),(2.26,-1.25));p['x']-=5.2*max(0,t-2.22)**1.25;p['lean']=.28*seg(t,2.2,2.3);p['y']=.09*abs(math.sin(t*26))
    elif t<P3e+.1:   # 2: knows something is up there
        p['hp']=k((5.0,.0),(5.35,-.10),(5.55,-.50));p['yaw']=k((5.0,-.35),(5.35,-.35),(5.6,.75));p['gy']=k((5.35,0),(5.5,.032));p['gx']=.01;p['ps']=k((5.4,1),(5.7,.55));tr=seg(t,5.5,6.6);p['tilt']=.030*tr*math.sin(t*68);p['open']=.05+.28*seg(t,5.6,5.8)*(1-seg(t,6.4,6.5))+.03*math.sin(t*45)*tr;p['sq']=1-.20*io(seg(t,5.6,6.6))
        ar=np.array([.17,.58,.34]);al=np.array([-.15,.58,.34]);p['x']+=.0
        if t>TOUCH-.06: a=t-TOUCH+.06;p['open']=.05;p['blink']=0 if a<.22 else 1;p['ps']=.25;p['sq']=k((TOUCH-.06,.80),(TOUCH+.05,1.16),(TOUCH+.2,1.));p['hp']=-.1;p['tilt']=0;p['yaw']=.35;r=max(0,t-TOUCH-.20);p['tilt']=-min(1.50,9.*r*r);p['x']-=.22*seg(r,0,.4);p['y']=.16*seg(p['tilt'],0,1.5);ar=np.array([.33,.36,.10]);al=np.array([-.33,.36,.10])
    elif t<P4e+.05:   # leans into the duck's shot
        u=eo(seg(t,CIN,CIN+.28));p.update(x=3.16+.86*u,z=1.95,yaw=.85,hp=.10,hr=-.10*u,lid=1.,gx=.030,gy=-.004,open=.0,lean=.12);x,z=p['x'],p['z'];p['open']=0;ar=np.array([.20,.52,.30]);al=np.array([-.20,.50,.30]);p['blink']=1 if 9.32<t<9.40 else 0
        ar=np.array([.34,.42,.14]);al=np.array([-.34,.42,.14])
    else:   # 3: not falling for it again
        p['x']=-.02;x=p['x'];p['yaw']=k((P4,.12),(11.0,.12),(11.25,.75),(11.75,.75),(12.0,-.05));p['lid']=k((SEE,1.),(SEE+.08,0));p['hp']=k((11.0,0),(11.3,-.32),(11.75,-.32),(12.0,.04));p['gx']=k((11.0,.0),(11.2,.02),(11.7,.02),(12.0,0));p['gy']=k((11.0,0),(11.3,.024),(11.8,.024),(12.0,0))
        ar=np.array([.31,.40,.14]);al=np.array([-.31,.40,.14])
        if 11.95<t<12.75: q=(t-11.95)/.8;p['open']=.95*math.sin(math.pi*q)**.8;p['hp']=.04-.30*math.sin(math.pi*q);p['blink']=1 if .15<q<.85 else 0;m=io(seg(q,.1,.3))*(1-io(seg(q,.7,.95)));ar=ar*(1-m)+np.array([.16,.80,.60])*m
        if t>12.95:
            p['yaw']=k((12.95,-.05),(13.2,-.62),(SEE+.22,-.62),(SEE+.42,.95),(14.22,.95),(14.40,-.62),(14.92,-.62),(15.12,.80));p['gx']=k((12.95,0),(13.15,-.026),(SEE+.2,-.026),(SEE+.4,.02),(14.22,.02),(14.40,-.026),(14.92,-.026),(15.1,.030));p['hp']=k((13.0,.04),(13.2,.12),(SEE+.2,.10),(SEE+.42,-.36),(14.22,-.36),(14.4,.10),(14.92,.10),(15.12,-.12));p['gy']=k((SEE+.2,-.018),(SEE+.42,.026),(14.22,.026),(14.4,-.018),(15.0,0));p['ps']=k((SEE,1),(SEE+.12,.50));p['sq']=k((SEE-.04,1),(SEE+.06,1.13),(SEE+.2,1),(14.4,1),(15.1,.90));p['open']=.05 if t<SEE else k((SEE,.05),(SEE+.1,.30),(14.3,.24),(14.5,.12));p['tilt']=.028*math.sin(t*66)*seg(t,14.3,15);
            m=seg(t,14.4,14.7);ar=ar*(1-m)+np.array([.17,.60,.34])*m;al=al*(1-m)+np.array([-.15,.60,.34])*m
    M_=T(p['x'],p['y'],p['z'])@R(roty(p['yaw']))@R(rotx(p['lean'])@rotz(p['tilt']))@Sc(1,p['sq'],1);p['A']=(M_@np.r_[ar,1])[:3];p['B']=(M_@np.r_[al,1])[:3];return p
def croc(p): return [q for q in croc_(p)]
# --- the duck walks in ---
def walkin(t):
    p=dict(s.P0);k=lambda *a:keys(t,a);x=k((DIN,-2.1),(DIN+.80,-.98));w=1-seg(t,DIN+.7,DIN+.85);p.update(x=0,yaw=.85);p['hop']=.06*abs(math.sin(t*15))*w;p['tilt']=.10*math.sin(t*15)*w
    p['hp']=k((SEE-.3,0),(SEE,-.12),(SEE+.55,-.12),(13.95,-.30),(14.35,-.30),(14.55,-.10));p['gy']=k((SEE-.3,0),(SEE,.014),(13.95,.024));p['gx']=.012;p['blink']=1 if 13.2<t<13.28 else 0
    if DIN+.85<t<DIN+1.12: p['open']=.45*math.sin(math.pi*(t-DIN-.85)/.27)
    p['ps']=k((14.0,1),(14.2,.5))
    if 14.42<t<15.0: p['hy']=.42*math.sin((t-14.42)*2*math.pi*2/.58)
    if t>15: p['yaw']=k((15.,.85),(15.2,1.15));p['tilt']=.02*math.sin(t*64)
    G=T(x,0,.62)@Sc(.86);h=(G@np.array([.36,.56+p['hop'],.42,1]))[:3];y=p['hop']*.86
    kit=[I(m,T(h[0]+.02,h[1]+.52,h[2])@R(rotx(math.pi/2))@Sc(2.2),line=2.8 if m!='sprk' else 0,flags=HW['flags'],shade=(.80,.62,.78)) for m in('donut','icing','sprk')]+[I('tines',T(h[0]+.02,h[1]+.65,h[2]),**HW),bar(h+[.02,.40,0],h+[0,-.05,0],.015,(206/255,216/255,232/255))]
    return kit+duck(p,G,right=h)
# --- mum ---
MS=1.95;MZ=.42
CUR=[(a,b) for a,b in((0,.30),(.75,.18),(-.75,.18),(0,-.55),(1.35,-.15),(-1.35,-.15),(0,-1.25))]   # roll and pitch from the top of the head
def mum(t):
    p=dict(s.P0);k=lambda *a:keys(t,a);xs=k((P4e,4.6),(10.9,3.2),(11.05,3.2),(11.55,2.35),(11.75,2.35),(12.35,1.35),(13.9,1.35),(14.25,.85),(15.2,.80));mv=0
    for a,b in((P4e,10.9),(11.05,11.55),(11.75,12.35),(13.9,14.25)):
        if a<t<b: mv=math.sin(math.pi*(t-a)/(b-a))
    c=obj(xs,1.35,MZ);p.update(x=0,yaw=-.62,hop=.05*mv,tilt=.07*mv*math.sin(t*9),gx=-.024,gy=-.026,hp=.14)
    p['yaw']=k((15.7,-1.25),(16.4,-.55),(16.7,-.32));p['gx']=k((16.3,-.024),(16.6,-.006));p['gy']=k((16.3,-.026),(16.6,-.012));p['sq']=1+.012*math.sin(t*3)
    lean=0;op=0
    if t>YELL-.30: p['sq']=k((YELL-.30,1),(YELL-.06,1.10),(YELL+.06,.92),(YELL+.2,1.02));p['hp']=k((YELL-.30,.10),(YELL-.06,-.22),(YELL+.06,.12));lean=k((YELL-.05,0),(YELL+.08,.16));op=k((YELL-.04,0),(YELL+.05,1.0),(OFF-.10,.95),(OFF,.2));p['hr']=.03*math.sin(t*80)*(op>.5)
    p['lean']=lean;p['open']=op*.95
    if t>OFF: p['blink']=1 if OFF+.52<t<OFF+.64 else 0;p['yaw']=-.12;p['gx']=0;p['gy']=0;p['hp']=.05
    G=T(c[0],0,MZ)@Sc(MS)
    tap=k((P5e,0),(16.42,0)) ;ph=(t-16.35)/.30
    lift=.0;dn=io(seg(t,15.7,16.3))
    if P5e-.4<t<YELL-.2: lift=abs(math.sin((t-16.05)*math.pi/.36))**.8*.10
    if t<P5: lift=.10*abs(math.sin(t*4))
    rz=G@T(0,p['hop'],0)@R(roty(p['yaw']))
    hR=(rz@np.array([-.46+.20*(1-dn),.60+lift+.12*(1-dn),.26+.26*(1-dn),1]))[:3];up=k((YELL-.25,0),(YELL,1));hR=hR+np.array([-.05,.62,0])*up
    hL=(rz@np.array([.50,.30,.10,1]))[:3]
    o=duck(p,G,left=hR,right=None)
    rot=.15+.45*dn-.40*up+lift*2.;o.append(I('pin',T(*hR)@R(rotz(rot))@Sc(MS*.86)@T(0,.30,.03),line=3.6,flags=HW['flags'],shade=(.74,.60,.72),spec=.3))
    # head frame, as in scene.duck
    q=p['sq'];sx=1/math.sqrt(q);hd=G@T(0,p['hop'],0)@R(roty(p['yaw']))@T(0,.12,0)@R(rotx(p['lean'])@rotz(p['tilt']))@T(0,-.12,0)@Sc(sx,q,sx)@T(0,.545,.02)@R(roty(p['hy'])@rotx(p['hp'])@rotz(p['hr']))@T(0,-.545,-.02)
    for a,b in CUR: o.append(I('curl',hd@T(0,.735,.05)@R(rotx(b)@rotz(-a))@T(0,.31,0)@Sc(.92),line=3.4,flags=HW['flags'],shade=(.78,.55,.80),spec=.5))
    for w in(-1,1):   # stern lids
        o.append(I('ball',hd@T(w*.124,.812+.052,.243)@R(roty(w*.40)@rotx(-.16)@rotz(w*.42))@Sc(.098,.052,.060),col=(1,.80,.22),shade=(.93,.70,.55),line=3.0,flags=HW['flags'],rim=.2))
    return o
# --- the room ---
def room(t):
    o=[I('wall',np.eye(4),line=0,flags=HERO|NOFOG|NOINK|SPOT,shade=(.27,.24,.42),rim=0),I('floor',np.eye(4),line=0,flags=HERO|NOFOG|NOINK|SPOT,shade=(.52,.42,.62),rim=0)]
    y=np.array([0,1,0.]);v=norm(np.cross(y,AX));c=float(AX[1]);A=np.eye(4);x=v;z=np.cross(x,AX);A[:3,0]=x;A[:3,1]=AX;A[:3,2]=z;A[:3,3]=LP
    f=dict(line=3.4,flags=HERO|NOFOG|NOSHADOW,shade=(.70,.55,.68))
    o+=[I('stool',T(LP[0],0,LP[2]),**f),I('shade',A,**f),I('bulb',A,line=0,flags=HERO|NOFOG|NOINK|FLAT)];return o
def cam(t):
    k=lambda *a:keys(t,a);A,B,C=0.,4.80,3.02
    x=k((P1,A),(P1e,B),(P2,B),(P2e,A),(P3,A),(P3e,B),(P4,B),(P4e,A),(P5,A),(P5e,C))
    if t>P4e and t<P5: x=k((DIN,0),(DIN+.8,-.10),(15,-.10),(P5,0))
    D=k((0,9.0),(1.4,8.75),(P1,8.75),(P1e,7.9),(P2,7.6),(P2e,9.0),(P3,8.6),(P3e,8.1),(CIN,8.1),(P4,7.7),(P4e,9.0),(P5,8.4),(P5e,10.4),(YELL-.1,10.0),(YELL+.1,9.0),(TEND,8.8))
    y=k((P1,1.98),(P1e,1.42),(P2,1.42),(P2e,1.98),(P3,1.98),(P3e,1.50),(P4,1.45),(P4e,1.98),(P5,1.90),(P5e,1.0),(16.25,1.0),(16.85,1.86))
    sh=np.zeros(2)
    for h,am,q in [(a,5,16) for a in SNAP]+[(1.70,9,8),(7.28,18,9),(YELL,10,2.2),(OFF,34,7)]:
        a=t-h
        if 0<a<1.2: sh+=am*math.exp(-a*q)*np.array([math.sin(a*83),math.cos(a*71)])
    return x,y,D,sh
def frame(t):
    x,y,D,sh=cam(t);f=s.cam_frame([x,y,0],D,.035,0,.53,46,t=0,ext=4.4,shake=sh,light=(.10,.55,.85));f.cloudT=1;f.lp[:]=[*LP,1];f.ax[:]=AX;f.spot[:]=[.335,.375,.80]
    ins=room(t)
    if t<P5e: ins+=croc(crocpose(t))
    if t<P4e: ins+=prank(t)
    if DIN-.05<t<P5e: ins+=walkin(t)
    if t>=P4e-.1: ins+=mum(t)
    if t>=OFF:   # lights out: only the eyes stay
        z=t-OFF
        for q in ins:
            eye=q['mesh']==s.ID['ball'] and (q['flags']&FLAT or q['col'][1]>.95 and q['shade'][2]>.9)
            if eye: q['shade']=(1,1,1);q['emis']=1;q['flags']|=NOINK
            else: q['col']=(.0,.0,.0);q['shade']=(0,0,0);q['flags']|=FLAT;q['spec']=0;q['rim']=0;q['flags']|=NOINK
    im,_=s.render(f,ins)
    if t<OFF:   # glow round the bulb
        q=LP-np.array(f.cam[:]);z=q@np.array(f.f[:]);u=f.cx+f.focal*(q@np.array(f.r[:]))/z;v=f.cy-f.focal*(q@np.array(f.u[:]))/z;H,W=im.shape[:2]
        if -W*.6<u<W*1.6:
            Y,X=np.mgrid[0:H:4,0:W:4];d=np.hypot(X-u,Y-v)/W;g=(.60*np.exp(-(d/.11)**2)+.34*np.exp(-d/.22))[...,None]*np.array([255,214,140.]);g=cv2.resize(g.astype(np.float32),(W,H));im=255-(255-im.astype(np.float32))*(1-g/255);im=np.clip(im,0,255).astype(np.uint8)
    else: im=np.maximum(im,np.array([9,8,22],np.uint8))
    return im
_c={}
def text(tx,sz,co):
    if (tx,sz) not in _c:
        im=Image.new('RGBA',(1200,300),(0,0,0,0));ImageDraw.Draw(im).text((600,150),tx,font=ImageFont.truetype(props.F,sz),anchor='mm',fill=co,stroke_width=sz//7,stroke_fill=(44,24,44,255));_c[tx,sz]=np.asarray(im).astype(np.float32)
    return _c[tx,sz]
W_=(255,255,255);Y_=(255,214,64);R_=(255,86,74)
TXT=[(-1,2.52,'REAL OR FAKE?',104,W_,0),(3.40,P2+.12,'FAKE',190,Y_,-7),(8.10,P4+.1,'FAKE',190,Y_,6),(P4e+.25,P5+.1,'REAL OR FAKE?',104,W_,0),(16.72,OFF,'REAL',210,R_,-6)]
def compose(im,t):
    H,W=im.shape[:2];sm=cv2.resize(im,(W//4,H//4),interpolation=cv2.INTER_AREA);b=cv2.GaussianBlur(cv2.subtract(sm,(215,215,215,0)),(0,0),W/90);im=cv2.add(im,cv2.resize(cv2.convertScaleAbs(b,alpha=.6),(W,H)))
    for a,b,tx,sz,co,rot in TXT:
        if a<=t<b:
            y=seg(t,a,a+.22);k=(1 if a<0 else (1.9-.9*eo(y) if rot else .4+.6*eo(y)+.16*math.sin(math.pi*y)))*W/1080;al=(1 if a<0 else seg(t,a,a+.08))*(1-seg(t,b-.08,b));M=cv2.getRotationMatrix2D((600,150),-rot,k);M[:,2]+=np.array([W*.5-600,H*.125-150])
            q=cv2.warpAffine(text(tx,sz,co),M,(W,H),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR);h=int(H*.32);A=q[:h,:,3:]/255*al;im=im.copy();im[:h]=(im[:h]*(1-A)+q[:h,:,:3]*al*(A>0)*1. if 0 else im[:h]*(1-A)+q[:h,:,:3]*A).astype(np.uint8)
    return im
def final(t):
    im=frame(t);v=abs(cam(t+.017)[0]-cam(t-.017)[0])/(2*cam(t)[2]*math.tan(.265)*.5625)*im.shape[1] if .1<t<TEND-.1 else 0   # pixels moved per frame
    if v>8: im=cv2.blur(im,(int(v*.7)|1,1))
    return compose(im,t)
if __name__=='__main__':
    m=sys.argv[1]
    if m=='sheet':
        s.start(540,960);ts=[float(x) for x in sys.argv[3:]];n=len(ts);co=min(6,n);ro=(n+co-1)//co;w,h=(324,576);S_=Image.new('RGB',(w*co,h*ro))
        for i,t in enumerate(ts): S_.paste(Image.fromarray(final(t)).resize((w,h),Image.LANCZOS),(w*(i%co),h*(i//co)))
        S_.save(sys.argv[2])
    elif m=='still': s.start(1080,1920);Image.fromarray(final(float(sys.argv[3]))).save(sys.argv[2])
    else:
        a,b,o=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4];s.start(1080,1920);e=subprocess.Popen(f'ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s 1080x1920 -r {FPS} -i - -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -threads 1 {o}'.split(),stdin=subprocess.PIPE)
        for i in range(a,b): e.stdin.write(final(i/FPS).tobytes())
        e.stdin.close();assert e.wait()==0
