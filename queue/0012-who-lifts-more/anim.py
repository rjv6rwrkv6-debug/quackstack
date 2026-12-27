"""Who lifts more? A beetle and an ant take turns, until the ant does a handstand and the camera turns over: now he is holding the planet.
The ant stands on the axis x=z=0. The ground is always a ball of radius RAD(t): first as big as a planet, then as big as a beach ball."""
import os,sys,math,subprocess,numpy as np,cv2
import models as md
from PIL import Image,ImageDraw,ImageFont
import scene as s
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,norm
FPS=30;pi=math.pi;H_=HERO|NOFOG|CAST;V3=lambda *a:np.array(a,float)
c01=lambda x:min(1.,max(0.,x));seg=lambda t,a,b:c01((t-a)/(b-a));io=lambda x:x*x*(3-2*x);eo=lambda x:1-(1-x)**3;mix=lambda a,b,u:a+(b-a)*u
def keys(t,*k):
    if t<=k[0][0]: return k[0][1]
    for (a,x),(b,y) in zip(k,k[1:]):
        if t<=b: return x+(y-x)*io((t-a)/(b-a))
    return k[-1][1]
osc=lambda a,w=24,d=8:0. if a<=0 else math.exp(-a*d)*math.sin(a*w)   # 0, then a ring that dies out
# ---------------- the clock ----------------
HOP,LAND=.95,1.27;DROPB=1.20
COW,CAR,ELE,HOUSE=1.95,3.45,4.95,6.75
LAUGH=7.75;FLICK=8.40;LOOKUP,LOOKAT=8.62,9.15
HAND=9.75;PLANT=10.07;ROLL=(10.62,12.25);REV=12.12
CLOSE=13.05;SLIP=13.75;SPIN=14.45;SLAP=16.35;BACK=(16.85,18.15);TEND=18.4;NF=552
BX=-1.78;R0=1.75
def LR(t):   # radius of the ground ball
    big=math.log(2.5e5);lo=math.log(R0);u=seg(t,ROLL[0]-.12,ROLL[1]-.25);v=seg(t,BACK[0]+.05,BACK[1]-.12)
    a=1-(1-u)**2.2 if t<14 else 1-v**2.2
    return math.exp(mix(big,lo,a))
def space(t): return 1-c01((math.log(LR(t))-math.log(3.2))/(math.log(60)-math.log(3.2)))
def roll(t): return pi*io(seg(t,*ROLL))+pi*io(seg(t,*BACK))
def spin(t):
    if t<SPIN: return 0.
    a=min(t,SLAP)-SPIN;x=a/(SLAP-SPIN);tot=2*pi*4;y=tot*x**2.3
    if t>SLAP: y+=.34*osc(t-SLAP,20,6)
    return y
# ---------------- parts ----------------
def tube_(root,a,b,r,col,**f):
    a=V3(*a);b=V3(*b);d=b-a;l=np.linalg.norm(d)+1e-6;y=d/l;x=norm(np.cross(y,V3(.1,.2,1)));z=np.cross(x,y);A=np.eye(4);A[:3,0]=x*r/.16;A[:3,1]=y*l;A[:3,2]=z*r/.16;A[:3,3]=a
    # end caps of the mesh are round for length 1 only: keep them round
    return [I('seg',root@A,col,**f),I('blob',root@T(*a)@Sc(r),col,**f),I('blob',root@T(*b)@Sc(r),col,**f)]
def limb(root,a,b,L,r,bend,col,r2=None,**f):   # two bones, the elbow goes towards bend
    a=V3(*a);b=V3(*b);d=b-a;l=np.linalg.norm(d);n=d/(l+1e-6);w=V3(*bend);w=w-n*(w@n);w=norm(w);h=math.sqrt(max(0,(L/2)**2-(l/2)**2));m=(a+b)/2+w*h
    return tube_(root,a,m,r,col,**f)+tube_(root,m,b,r2 or r*.9,col,**f)
def eye(e,r,gx=0,gy=0,ps=1.,lid=0,lidr=0,blink=0,lc=(1,1,1),ls=(.8,.6,.7),line=3.2,low=0):
    if blink: return [I('blob',e@T(k*r*.17,-r*.25*(1-(k/5)**2),r*.42)@Sc(r*.15,r*.10,r*.12),(.16,.07,.14),(1,1,1),0,HERO|NOFOG|NOINK|FLAT) for k in range(-5,6)]
    f=HERO|NOFOG|NOINK|FLAT;o=[I('ball',e@Sc(r,r*1.14,r*.60),shade=(.84,.84,.97),line=line,flags=H_|NOSHADOW,rim=0)];g=e@T(gx*r*.40,gy*r*.42,r*.40)@R(roty(gx*.35)@rotx(-gy*.35))
    o+=[I('ball',g@Sc(.56*r*ps,.68*r*ps,.26*r),(.11,.07,.15),(1,1,1),0,f),I('ball',g@T(-.17*r*ps,.25*r*ps,.24*r)@Sc(.19*r*ps,.21*r*ps,.06*r),line=0,flags=f),I('ball',g@T(.19*r*ps,-.24*r*ps,.23*r)@Sc(.09*r*ps,.09*r*ps,.05*r),line=0,flags=f)]
    if lid>0: o.append(I('lid',e@R(rotz(lidr))@T(0,r*1.14*(1-1.5*lid),0)@Sc(r*1.05,r*1.36,r*.72),lc,ls,line*.8,H_|NOSHADOW,rim=0))
    if low>0: o.append(I('lid',e@R(rotz(pi))@T(0,r*1.14*(1-1.2*low),0)@Sc(r*1.05,r*1.36,r*.72),lc,ls,line*.8,H_|NOSHADOW,rim=0))
    return o
RE,RD=(.925,.243,.29),(.70,.13,.24);SR=(.78,.52,.66)
A0=dict(yaw=0,tilt=0,sq=1,A=(.30,.42,.12),B=(-.30,.42,.12),mid='hip',FA=(.11,.03,.05),FB=(-.11,.03,.05),hy=0,hp=0,hr=0,gx=0,gy=0,ps=1,lid=.42,blink=0,smile=0,ant=0,abd=0,o=0)
def ant(p,G):
    q=p['sq'];x=1/math.sqrt(q);root=G@R(roty(p['yaw'])@rotz(p['tilt']))@Sc(x,q,x);f=dict(shade=SR,line=3.6,flags=H_,rim=.4);o=[I('antb',root,**f),I('abd',root@T(0,.40,-.07)@R(rotx(.35+p['abd'])),**f)]
    for k,t_,F in((1,p['A'],p['FA']),(-1,p['B'],p['FB'])):
        o+=limb(root,(k*.07,.34,0),F,.40,.042,(k*.5,0,1),RD,**f);o.append(I('blob',root@T(*F)@T(0,0,.03)@Sc(.065,.042,.095),RD,**f))
        o+=limb(root,(k*.09,.56,.01),t_,.86,.042,(k,-.35,.0),RE,**f);o.append(I('blob',root@T(*t_)@Sc(.075,.066,.075),RE,**f))
        if p['mid']=='hip': e,h=.40,(k*.13,.40,.07);bd=(k,0,-.2)
        else: e,h=.40,(-k*.10,.49+.03*k,.17);bd=(k,-.6,.3)
        o+=limb(root,(k*.10,.47,.02),h,e,.036,bd,RD,**f)
    hd=root@T(0,.66,.02)@R(roty(p['hy'])@rotx(p['hp'])@rotz(p['hr']));o.append(I('anth',hd,**f))
    for k in(-1,1):
        w=p['ant'];a=V3(k*.12,.40,.05);b=V3(k*(.20+.02*w),.58,.10);c=V3(k*(.30+.05*w),.62+.05*w,.20);o+=tube_(hd,a,b,.021,RD,**f)[:3]+tube_(hd,b,c,.019,RD,**f)[:3];o.append(I('blob',hd@T(*c)@Sc(.042),RD,**f))
        o+=eye(hd@T(k*.125,.205,.245)@R(roty(k*.22)@rotx(-.08)),.105,p['gx'],p['gy'],p['ps'],p['lid'],-k*.04,p['blink'],RE,SR)
        o.append(I('blob',hd@T(k*.225,.075,.205)@R(roty(k*.8))@Sc(.034,.020,.012),(1,.50,.48),(1,1,1),0,HERO|NOFOG|NOINK|NOSHADOW,rim=0))
    sm=p['smile'];fl=HERO|NOFOG|NOINK|FLAT
    if p['o']: o.append(I('blob',hd@T(0,.045,.318)@Sc(.03,.035,.02),(.42,.06,.14),(1,1,1),0,fl))
    else:
        for k in range(-4,5): o.append(I('blob',hd@T(k*.0125+.012*sm,.045+.0020*k*k*sm*.8+.0022*k*sm,.316-.0009*k*k)@Sc(.0115,.0095,.012),(.36,.05,.13),(1,1,1),0,fl))
    return o
PU,PD=(.494,.298,.84),(.345,.18,.66);SP=(.66,.58,.86)
B0=dict(yaw=0,tilt=0,lean=0,sq=1,A=(.95,.72,.25),B=(-.95,.72,.25),gx=0,gy=0,ps=1,lid=.18,lidr=.30,blink=0,mouth='grin',mo=.5,vein=0,red=0,es=1,walk=0,low=0)
def beetle(p,G):
    q=p['sq'];x=1/math.sqrt(q);rd=p['red'];col=np.array([1+.9*rd,1-.25*rd,1-.35*rd]);f=dict(shade=SP,line=4.2,flags=H_,rim=.45);root=G@R(roty(p['yaw'])@rotx(p['lean'])@rotz(p['tilt']))@Sc(x,q,x);PC=tuple(np.array(PU)*col);PE=tuple(np.array(PD)*col);o=[I('btb',root,tuple(col),**f),I('belt',root,**f)]
    for k,t_ in((1,p['A']),(-1,p['B'])):
        o+=limb(G@R(roty(p['yaw'])),(k*.28,.36,0),(k*.32,.08,.0),.34,.125,(k,0,.6),PE,**f);o.append(I('foot',G@R(roty(p['yaw']+k*.25))@T(k*.30,.0,.0),PE,**f))
        t_=V3(*t_);a=V3(k*.56,1.12,.03);L=1.62;d=t_-a;l=np.linalg.norm(d);n=d/l;w=V3(k,-.25,.05);w=norm(w-n*(w@n));m=(a+t_)/2+w*math.sqrt(max(0,(L/2)**2-(l/2)**2))
        o+=tube_(root,a,m,.135,PC,**f)+tube_(root,m,t_,.115,PC,**f);u=(a+m)/2;y=norm(m-a);xx=norm(np.cross(y,V3(0,0,1.)));A=np.eye(4);A[:3,0]=xx;A[:3,1]=y;A[:3,2]=np.cross(xx,y);A[:3,3]=u+w*.0+V3(0,.03,0);o.append(I('blob',root@A@Sc(.205,.25,.20),PC,**f))
        c=m+(t_-m)*.74;y=norm(t_-m);xx=norm(np.cross(y,V3(0,0,1.)));A[:3,0]=xx;A[:3,1]=y;A[:3,2]=np.cross(xx,y);A[:3,3]=c;o.append(I('blob',root@A@Sc(.142,.075,.142),(1.,.77,.20),shade=(.9,.66,.6),line=3.4,flags=H_,rim=.4));o.append(I('fist',root@T(*t_)@Sc(k,1,1),PC,**f))
    o.append(I('horn',root@T(0,1.64,.24),shade=(.92,.66,.60),line=4.2,flags=H_,spec=.4,rim=.4))
    for k in(-1,1):
        o+=eye(root@T(k*.178,1.515,.395)@R(roty(k*.28)@rotx(-.10)),.122*p['es'],p['gx'],p['gy'],p['ps'],p['lid'],-k*p['lidr'],p['blink'],PC,SP,3.4,p['low'])
    m=root@T(0,1.275,.425)@R(rotx(.12));mo=p['mo'];fl=H_
    if p['mouth']=='grin':
        w=.19+.06*mo;h=.055+.05*mo;o+=[I('blob',m@Sc(w*1.10,h*1.22,.045),(.30,.08,.20),(.8,.7,.8),3.4,H_,rim=0),I('teeth',m@T(0,0,.030)@Sc(w*.92,h*1.55,.16),shade=(.86,.84,.95),line=1.6,flags=H_|NOSHADOW,rim=0)]
    elif p['mouth']=='open': o+=[I('blob',m@T(0,-.05*mo,0)@Sc(.15+.08*mo,.03+.15*mo,.06),(.42,.07,.20),(.75,.65,.8),3.4,H_,rim=0),I('blob',m@T(0,-.10*mo-.02,.03)@Sc(.10+.04*mo,.015+.06*mo,.04),(1,.46,.52),(.9,.8,.9),0,H_|NOINK|NOSHADOW,rim=0),I('teeth',m@T(0,.055*mo+.012,.045)@Sc(.115+.05*mo,.05*mo+.02,.10),shade=(.9,.88,.97),line=0,flags=H_|NOSHADOW|NOINK,rim=0)]
    else: o.append(I('blob',m@Sc(.045+.05*mo,.05+.07*mo,.05),(.42,.07,.20),(.75,.65,.8),3.4,H_,rim=0))
    if p['vein']:
        for a in(0,1,2): o+=tube_(root@T(.30,1.70,.20)@R(rotz(a*2.09+.3)),(.012,0,0),(.085,0,0),.020,(1,.25,.36),shade=SP,line=2.6,flags=H_)[:3]
    return o
# ---------------- where things are ----------------
def on(t,d,az,h=0.):   # on the ball, d along the ground in direction az
    r=LR(t);th=d/r
    if r>2e4: return T(d*math.cos(az),h-d*d/(2*r),-d*math.sin(az))
    return T(0,-r,0)@R(roty(az+spin(t))@rotz(-th))@T(0,r+h,0)@R(roty(-az))
HY=1.33                         # height of the ant's raised hand
def handy(t):                   # where his palm is, and what it does when things land on it
    return HY-.045*math.exp(-max(0,t-COW)*9)*math.cos((t-COW)*26)*(t>COW)-.10*math.exp(-max(0,t-ELE)*7)*math.cos((t-ELE)*22)*(t>ELE)
def flip(t):                    # 1 = on his hands
    if t<LAND: return 1-io(seg(t,HOP,LAND))
    return io(seg(t,HAND,PLANT))
def ant_scene(t):
    p=dict(A0);f=flip(t);up=t<HOP+.02 or t>=HAND
    if t>=PLANT or t<HOP: hs=1
    else: hs=0
    G=np.eye(4)
    if f>0:
        air=math.sin(pi*f)*.62;G=T(-.38*math.sin(pi*f),mix(0,HY,f)+air,0)@R(rotz(-pi*f))
    u=max(f,io(seg(t,HAND-.22,HAND-.02)));p['A']=tuple(mix(np.array(p['A']),np.array([.27,HY-.03,.05]),u));p['B']=tuple(mix(np.array(p['B']),np.array([-.27,HY-.03,.05]),u))
    if hs:
        w=math.sin(t*2*pi/TEND*13);z=0 if t<HOP else 1;k=.05*w*(1-.7*z);p['FA']=(.13,-.02+k,.09);p['FB']=(-.13,-.02-k,.09);p['mid']='cross' if (t>PLANT+.12 or t<HOP) else 'hip';p['hp']=.0
        p['gy']=.0;p['gx']=0;p['lid']=.42
        if t<HOP: p['gx']=.9;p['gy']=-.35;p['blink']=.55<t<.64;p['sq']=1-.16*io(seg(t,HOP-.16,HOP-.02))   # upside down: looks at the beetle
        elif t<REV: p['sq']=1-.20*math.exp(-(t-PLANT)*10)*math.cos((t-PLANT)*26);p['blink']=PLANT+.24<t<PLANT+.32
    if t>=REV-.4 and t<BACK[1]:   # the screen is upside down now: local y is up again, x is mirrored back
        p['ant']=.4*math.sin(t*9)
        p['gx']=keys(t,(CLOSE+.05,0),(CLOSE+.2,.95),(SLIP+.42,.95),(SLIP+.55,0),(SPIN+.3,0),(SPIN+.45,0));p['gy']=keys(t,(CLOSE+.05,0),(CLOSE+.2,.45),(SLIP+.42,.45),(SLIP+.55,0),(SPIN+.1,0));p['blink']=any(a<t<a+.09 for a in(REV+.55,SLIP+.60,SPIN+.95))
        p['smile']=keys(t,(SLIP+.55,0),(SLIP+.68,1),(BACK[0],1),(BACK[0]+.3,0));p['sq']=1-.06*math.exp(-max(0,t-REV)*7)*math.cos((t-REV)*24)*(t>REV)
        o1=io(seg(t,SPIN-.30,SPIN-.08))*(1-io(seg(t,SLAP-.10,SLAP)))   # one finger
        if o1>0:
            p['A']=tuple(mix(np.array(p['A']),np.array([.035,HY+.0,.03]),o1));p['B']=tuple(mix(np.array(p['B']),np.array([-.17,.42,.10]),o1));p['tilt']=.05*math.sin((t-SPIN)*7)*o1;p['lid']=mix(.42,.5,o1);p['yaw']=0
        if t>SLAP: a=t-SLAP;p['tilt']=.10*osc(a,20,7)
    if LAND<=t<HAND:
        a=t-LAND;p['sq']=1-.22*math.exp(-a*11)*math.cos(a*26);hy=handy(t);G=T(0,0,0)
        # one palm up
        u=io(seg(t,COW-.42,COW-.26))*(1-io(seg(t,FLICK+.10,FLICK+.26)));p['A']=tuple(mix(np.array(A0['A']),np.array([.12,hy-.03,.02]),u));p['tilt']=0
        d=.06*math.exp(-max(0,t-COW)*9)*(t>COW)+.16*math.exp(-max(0,t-ELE)*8)*math.cos((t-ELE)*22)*(t>ELE);p['sq']-=d
        p['gx']=keys(t,(1.35,-.9),(1.70,-.9),(1.78,0),(COW-.1,0),(COW+.35,0),(COW+.45,-.8),(CAR+.5,-.9),(CAR+.6,0),(ELE+.45,0),(ELE+.55,-.85),(HOUSE,-.9),(LOOKUP,-.9),(LOOKAT-.12,-.8),(LOOKAT-.04,0))
        p['gy']=keys(t,(CAR-.3,0),(CAR,.5),(CAR+.5,.3),(CAR+.6,0),(HOUSE-.3,0),(HOUSE-.1,.7),(LOOKUP,.4),(LOOKUP+.12,1.),(LOOKAT-.12,1.),(LOOKAT-.04,0));p['hy']=.30*p['gx'];p['hp']=-.28*max(0,p['gy'])
        p['blink']=any(a<t<a+.09 for a in(COW+.22,CAR+.85,ELE+.30,LOOKAT+.14,LOOKAT+.32));p['lid']=keys(t,(HOUSE,.42),(HOUSE+.08,.12),(HOUSE+.6,.40),(LOOKAT,.42),(LOOKAT+.3,.52));p['ant']=1.2*osc(t-HOUSE,14,3)
        if t>LOOKAT+.38: p['smile']=.8*io(seg(t,LOOKAT+.38,LOOKAT+.5))
        if FLICK-.12<t<FLICK+.3: a=t-FLICK;p['tilt']=.22*math.sin(pi*seg(t,FLICK-.12,FLICK+.26))*(1 if a<0 else -1)
        if t>HAND-.2: p['sq']-=.20*math.sin(pi*seg(t,HAND-.2,HAND))
    o=ant(p,G)
    if t>HOUSE:
        for i in o: i['flags']|=NOSHADOW   # keep his face clear under the shadow of the house
    return o
def bpos(t):   # the beetle: place, size, how deep he has been driven into the ground
    sp=space(t);k=mix(1,.52,io(sp));d=mix(-BX,1.17,io(sp));sink=.05*(CAR<t<HOUSE)+keys(t,(HOUSE,0),(HOUSE+.05,.62),(HOUSE+.12,.55),(ROLL[0]+.7,.55),(ROLL[0]+1.1,0))*(HOUSE<t<13)
    if CAR<t<HOUSE: sink=.12*min(1,(t-CAR)*30)*(1-io(seg(t,5.55,5.75)))
    return on(t,d,pi,-sink*k)@Sc(k)
UP=2.42
def lift(t):   # height of the beetle's fists over the ground he stands on
    sh=0
    if t<DROPB: sh=.035*math.sin(t*2*pi/TEND*137)
    return UP+sh-.30*math.exp(-max(0,t-CAR)*8)*math.cos((t-CAR)*20)*(t>CAR)*(t<HOUSE-.4)-.45*math.exp(-max(0,t-HOUSE)*7)*math.cos((t-HOUSE)*18)*(t>HOUSE)
def beetle_scene(t):
    p=dict(B0);G=bpos(t);tr=math.sin(t*2*pi/TEND*151);y=lift(t);up=dict(A=(.62,y-.12,.12),B=(-.62,y-.12,.12))
    if t<DROPB or t>BACK[0]+.55:
        p.update(up);p['mouth']='grin';p['mo']=.8+.2*tr;p['tilt']=.012*tr;p['lid']=.10;p['vein']=1;p['red']=.10;p['gx']=.5;p['gy']=.0;p['ps']=.85
        if t>BACK[0]: p['A']=(.62,UP-.12+.035*tr,.12);p['B']=(-.62,UP-.12+.035*tr,.12)
    elif t<COW:     # flexes
        a=t-DROPB;f=.05*math.sin(a*16);p['A']=(1.02,1.72+f,.12);p['B']=(-1.02,1.72-f,.12);p['mouth']='open';p['mo']=.55;p['lid']=.30;p['gx']=.8;p['sq']=1+.05*math.sin(a*16);p['tilt']=.05*math.sin(a*8)
    elif t<CAR-.42: # stares
        a=t-COW;p['mouth']='o';p['mo']=.9;p['lid']=0;p['ps']=.5;p['es']=1+.35*math.exp(-a*5);p['gx']=.8;p['gy']=.6;p['A']=(.80,.70,.32);p['B']=(-.80,.70,.32);p['lean']=-.08*math.exp(-a*4)
    elif t<ELE+.12:
        u=io(seg(t,CAR-.40,CAR-.24));b=max(0,t-CAR);p['A']=tuple(mix(np.array([.80,.70,.32]),np.array(up['A']),u));p['B']=tuple(mix(np.array([-.80,.70,.32]),np.array(up['B']),u));p['gx'],p['gy']=(0,.9) if t<CAR else (.7,0);p['sq']=1-.16*math.exp(-b*9)*math.cos(b*22)*(t>CAR);p['mouth']='grin';p['mo']=.7+.3*tr*(t>CAR);p['lid']=.12;p['tilt']=.016*tr*(t>CAR);p['vein']=t>CAR;p['red']=.12*seg(b,0,.4)
        if t>CAR+.55: p['gx']=.8;p['mouth']='open' if t<ELE-.35 else 'grin';p['mo']=.6
    elif t<5.62:
        a=t-ELE-.12;p.update(up);p['mouth']='o';p['mo']=1.1;p['lid']=0;p['ps']=.42;p['es']=1+.4*math.exp(-a*5);p['gx']=.8;p['gy']=.7
    elif t<HOUSE-.32: # throws the car away and fumes
        a=t-5.62;r=seg(a,.10,.5);w=math.sin(a*34);p['A']=(.98,.62+.08*w,.35);p['B']=(-.98,.62-.08*w,.35);p['red']=.55*r;p['mouth']='grin';p['mo']=1.;p['lid']=.42;p['lidr']=.55;p['vein']=1;p['tilt']=.03*w;p['gx']=.6;p['sq']=1+.05*w*r
        if a<.12: p['A']=(.4,2.3,.1);p['B']=(-1.1,1.9,.1)
    elif t<ROLL[1]+.2:
        u=io(seg(t,HOUSE-.32,HOUSE-.18));b=max(0,t-HOUSE);p['A']=tuple(mix(np.array([.98,.62,.35]),np.array(up['A'])+V3(.12,0,0),u));p['B']=tuple(mix(np.array([-.98,.62,.35]),np.array(up['B'])-V3(.12,0,0),u));p['mouth']='grin';p['mo']=1+.2*tr;p['lid']=0 if t<HOUSE+.5 else .1;p['gy']=.9 if t<HOUSE else 0;p['ps']=.75;p['red']=.5*(1-seg(b,.6,1.2));p['vein']=b<1.;p['tilt']=.02*tr*(b>0)*(1-seg(b,.7,1.));p['sq']=1-.12*math.exp(-b*9)*math.cos(b*20)*(b>0)
        if t>LAUGH: a=t-LAUGH;h=abs(math.sin(a*11));p['mouth']='open';p['mo']=.55+.45*h;p['lid']=.45;p['low']=.30;p['lidr']=-.12;p['gx']=.8;p['sq']=1+.035*h;p['ps']=.9
        if t>PLANT+.10: p['low']=0;p['lid']=.25;p['lidr']=-.2;p['mouth']='o';p['mo']=.35;p['gx']=.8;p['gy']=-.3;p['sq']=1;p['ps']=.8
        if t>ROLL[0]+.5: p['mouth']='o';p['mo']=.8;p['lid']=0;p['es']=1.15;p['ps']=.5
    else:
        p['A']=(.74,UP-.12,.12);p['B']=(-.74,UP-.12,.12);p['mouth']='o';p['lid']=0;p['ps']=.42;p['es']=1.2;p['mo']=.6
        p['gx']=keys(t,(CLOSE,0),(CLOSE+.1,-.9),(CLOSE+.3,-.9),(CLOSE+.38,.9),(SLIP-.15,.9));p['gy']=keys(t,(CLOSE+.3,0),(CLOSE+.4,-.55))
        if t>SLIP-.1: a=t-SLIP+.1;p['mo']=1.35;p['es']=1.45;p['ps']=.34;u=io(seg(a,.05,.2));p['A']=(mix(.74,.95,u),mix(UP-.12,.72,u),.3);p['B']=(mix(-.74,-.95,u),mix(UP-.12,.72,u),.3);p['gx']=.9;p['gy']=-.5
        if t>SPIN: a=seg(t,SPIN+.2,SPIN+1.0);w=math.sin(t*41);p['A']=(mix(.95,1.15,a),mix(.72,1.75+.2*w,a),.1);p['B']=(mix(-.95,-1.15,a),mix(.72,1.75-.2*w,a),.1);p['mouth']='open';p['mo']=1.1;p['sq']=1+.35*a;p['gx']=0;p['gy']=0
        if t>SLAP: a=t-SLAP;an=a*14;p['A']=(.95,.62,.3);p['B']=(-.95,.62,.3);p['gx']=.8*math.cos(an);p['gy']=.8*math.sin(an);p['tilt']=.30*math.sin(a*9);p['sq']=1-.25*math.exp(-a*8)*math.cos(a*24);p['mouth']='o';p['mo']=.8
    o=beetle(p,G)
    if HOUSE<t<ROLL[0]+1.2:
        for i in o: i['flags']&=~HERO      # the ground may hide him: he is stuck in it
    return o
def fallin(t,H,base,d=.30,top=9.):   # height and stretch of a thing that lands at H on something at height base
    if t<H: u=(t-H+d)/d;return base+top*(1-u*u),1.10
    return base,1-.22*math.exp(-(t-H)*9)*math.cos((t-H)*25)
def put(n,A,k,sq=1.,**f): return I(n,A@Sc(k/math.sqrt(sq),k*sq,k/math.sqrt(sq)),shade=f.pop('shade',(.68,.64,.84)),line=f.pop('line',4.),flags=H_,rim=.3,**f)
HK=.60
def things(t):
    o=[];r=LR(t)
    # barbell
    if t<DROPB: o.append(put('barbell',T(BX,lift(t),.16)@R(rotz(.018*math.sin(t*2*pi/TEND*137+1))),1.1))
    elif t<COW+1.6:
        a=t-DROPB;y=max(.5,UP+1.5*a-13*a*a);b=a-.45;y+=.35*abs(math.sin(max(0,b)*11))*math.exp(-max(0,b)*6);o.append(put('barbell',T(BX-.2-1.5*min(a,.5),y,.16-3.*min(a,.5))@R(roty(.35*min(1,a*2))@rotz(.25*osc(b,20,5))),1.1))
    elif t>BACK[0]+.55: o.append(put('barbell',bpos(t)@T(0,UP+.035*math.sin(t*2*pi/TEND*137),.16),1.1))
    # cow, then an elephant on the cow
    hy=handy(t)+.05
    if COW-.30<t<FLICK+1.1:
        y,sq=fallin(t,COW,hy)
        if t>ELE: a=t-ELE;sq=.74-.24*math.exp(-a*8)*math.cos(a*22)
        w=.05*math.sin(t*5)*(t>COW)*(1+(t>ELE));A=T(.12,y,.0)@R(rotz(w));fx_=None
        if t>FLICK: a=t-FLICK;A=T(.05+5.5*a+3*a*a,hy+3.5*a-9*a*a,0)@R(rotz(-6*a))
        o.append(put('cow',A,.82,sq,line=3.8))
    if ELE-.30<t<FLICK+1.1:
        y,sq=fallin(t,ELE,hy+.82*1.0*.74+.0);w=-.07*math.sin(t*4.2+.6)*(t>ELE)
        if t>ELE: y=hy+.82*.98*(.74-.24*math.exp(-(t-ELE)*8)*math.cos((t-ELE)*22))-.02
        A=T(.02+.05*math.sin(t*4.2)*(t>ELE),y,-.02)@R(rotz(w))
        if t>FLICK: a=t-FLICK;A=T(.05+6.2*a+3*a*a,hy+.8+4.2*a-9*a*a,0)@R(rotz(-3.5*a))
        o.append(put('ele',A,1.0,sq,line=4.4))
    # car
    if CAR-.30<t<ELE+.9:
        base=lift(t)-.12*(t>CAR)+.05;y,sq=fallin(t,CAR,base);A=T(BX,y,.10)@R(rotz(.03*math.sin(t*31)*(t>CAR)))
        if t>ELE: a=t-ELE;A=T(BX-4.5*a,base+3.4*a-7*a*a,.10+1.5*a)@R(rotz(7*a))
        o.append(put('car',A,1.02,sq))
    # house
    if HOUSE-.32<t<SLIP+1.0 and not t>16:
        if t<13.: base=lift(t)+.04
        else: base=UP+.04
        y,sq=fallin(t,HOUSE,base,.32,12.);G=bpos(t)
        if t<HOUSE: G=T(BX,0,0)
        sq=1-(1-sq)*.7;kh=mix(1,.62,io(space(t)));wb=.012*math.sin(t*47)*(HOUSE<t<HOUSE+.9);A=G@T(0,y,.05)@R(rotz(wb))
        if t>SLIP: a=t-SLIP;A=A@T(-.6*a-1.0*a*a,-.2*a,-.5*a)@R(rotz(1.6*a+3*a*a));kh*=1-.75*seg(a,.15,.75)
        if t<SLIP+.8: o.append(put('house0',A,HK*kh,sq,line=4.4,shade=(.70,.66,.86)))
    return o
rg=np.random.default_rng(3);BG=[]
for x,z,k,m in((-9.5,-34,8.5,'mesa0'),(8.5,-40,10.5,'mesa1'),(21,-46,12,'mesa0'),(-26,-52,14,'mesa1'),(1.,-70,9,'mesa0')): BG.append((m,x,z,(k*.95,k,k*.8),rg.random()*6,4))
for x,z,k in((3.1,-5.2,.95),(-4.9,-8.5,1.25),(6.5,-13,1.35),(-10,-17,1.4),(1.2,-19,1.3),(12,-22,1.5),(-3.5,-26,1.4),(4.5,-30,1.5)): BG.append(('cactus',x,z,(k,k,k),rg.uniform(-.5,.5),3))
BIG=[(1.25,-.55,'ele',.34,0.),(1.55,-1.75,'cow',.36,.2),(1.45,.65,'car',.30,.3),(2.05,-2.45,'house0',.105,.1),(1.95,-1.0,'mt0',.62,0.),(1.0,1.9,'house1',.085,.4),(2.3,2.6,'bld1',.0085,0.)]
MINI=[]   # d is an angle here
for i in range(46):
    th=rg.uniform(.75,2.95);az=rg.random()*2*pi
    if abs((az-pi+pi)%(2*pi)-pi)<.5 and th<1.35: continue
    if any(abs(th-q[0])<.36 and abs((az-q[1]+pi)%(2*pi)-pi)*math.sin(th)<.36 for q in BIG): continue
    MINI.append((th,az,*[('crown',.13),('mt0',.36),('cactus',.17),('crown',.11),('house1',.034),('bld3',.0045),('crown',.14)][i%7],rg.random()*6))
def scenery(t):
    o=[];r=LR(t);f=dict(rim=.15)
    g=io(seg(math.log(r),math.log(14),math.log(120)))
    if g>.02:
        for m,x,z,k,ry,ln in BG:
            d=math.hypot(x,z)
            if d/r<1.6: o.append(I(m,on(t,d,math.atan2(-z,x))@R(roty(ry))@Sc(*(np.array(k)*g)),shade=(.74,.60,.80),line=2.6 if m=='cactus' else 2.2,flags=CAST if m=='cactus' else NOSHADOW,**f))
        for i in range(6): x=(-46,-14,22,58,-80,5)[i];o.append(I('cl%d'%(i%3),T(x,(20,31,24,34,38,42)[i]*(1),-95)@Sc(13*g,8*g,6*g),shade=(.90,.92,1),line=0,flags=NOSHADOW|NOINK|NOFOG,emis=.45,rim=0))
        if t<12 or t>17.2:
            for i in range(26): x,z=[(a*7-3.5,-b*7+1.6) for a,b in rg2[i:i+1]][0];o.append(I('crumb',T(x,.02,z)@R(roty(i*2.))@Sc(.05+.05*rg2[i][0],.04,.05),(.80,.60,.42),shade=(.7,.6,.8),line=2,flags=CAST,rim=.1))
    m=io(1-seg(math.log(r),math.log(2.4),math.log(9)))
    if m>.02:
        cf=0
        if SPIN<t<SLAP+.4: cf=seg(t,SPIN+.6,SPIN+1.2)*(1-seg(t,SLAP,SLAP+.16))
        for th,az,n,k,ry in MINI:
            A=on(t,th*r,az,-.30*k if n=='mt0' else 0)@R(roty(ry))
            if n=='crown': o+=[I('trunk',A@Sc(k*.8*m),shade=s.SH,line=1.6,flags=H_),I('crown',A@T(0,k*1.5,0)@Sc(k*m),shade=(.62,.74,.72),line=2.4,flags=H_,rim=.2)]
            else: o.append(I(n,A@Sc(k*m),shade=(.72,.70,.90),line=2.2 if n!='mt0' else 0,flags=H_,rim=.1))
        for i,(th,az,n,k,ry) in enumerate(BIG):
            fly=cf if n in('ele','cow','car') else 0
            A=on(t,(th+fly*(1.35-th)*.8)*r,az,fly*(.50+.12*math.sin(t*23+i*2))-(.3*k if n=='mt0' else 0))@R(roty(ry)@rotz(fly*(.5*math.sin(t*17+i))));o.append(I(n,A@Sc(k*m),shade=(.72,.70,.90),line=3.2 if n!='mt0' else 0,flags=H_,rim=.2))
    return o
rg2=[tuple(q) for q in np.random.default_rng(9).random((26,2))]
RN=np.random.default_rng(7).random((40,64,6))
def poof(t,h,x,y,z,r0,n=16,life=.42,sz=.22,col=(1,.93,.80),flat_=.35):
    o=[];a=(t-h)/life
    if 0<=a<1:
        for i in range(n): r=RN[int(h*10)%40,i];an=i/n*6.283+r[0]*.5;rr=r0*(.35+.75*eo(a));k=sz*(.6+.8*r[2])*(1-a)**.6;o.append(I('puff',T(x+rr*math.cos(an),max(.05,y+rr*flat_*r[1]*1.6),z+rr*math.sin(an)*.6)@R(roty(r[4]*6))@Sc(max(k,.004)),col,(.88,.80,.88),2.2,NOFOG|NOSHADOW|HERO,rim=0,emis=.15))
    return o
def fx(t):
    o=poof(t,LAND,0,.05,.1,.45,10,.3,.10)+poof(t,DROPB+.42,BX-.9,.05,-1.2,.9,16,.45,.20)+poof(t,COW,0,.05,.1,.5,10,.32,.10)+poof(t,CAR,BX,.05,.2,1.1,18,.45,.20)+poof(t,ELE,0,.05,.1,.95,18,.45,.18)+poof(t,HOUSE,BX,.05,.3,1.7,30,.6,.34)+poof(t,PLANT,0,.04,.1,.5,10,.32,.10)
    if HOUSE<t<ROLL[0]+.6: k=1.55*eo(seg(t,HOUSE,HOUSE+.10));o.append(I('crack',T(BX,.012,.25)@Sc(k,1,k*.9),line=0,flags=HERO|NOFOG|NOINK|FLAT|NOSHADOW));o+=[I('crumb',T(BX+.80*math.cos(i*.7+.2),.06,.12+.62*math.sin(i*.7+.2))@R(roty(i*1.3)@rotz(.5))@Sc(.17,.13+.05*(i%3),.15),(.93,.70,.46),(.72,.58,.76),3,H_,rim=.1) for i in range(9)]
    if HOUSE<t<HOUSE+.8:
        for i in range(12): r=RN[3,i];a=t-HOUSE;an=i/12*6.283;y=.1+(3.5+3*r[0])*a-10*a*a;o+= [I('crumb',T(BX+(.7+2.6*a*(.6+r[1]))*math.cos(an),y,.3+(.6+2*a)*math.sin(an))@R(rotz(a*12*r[2])@roty(a*9))@Sc(.06+.07*r[3]),(.93,.70,.46),(.72,.58,.76),2.6,H_)] if y>0 else []
    if 5.75<t<HOUSE-.05:   # steam from the ears
        for k in(-1,1):
            for i in range(6): a=((t-5.75)*2.6+i/6)%1;o.append(I('puff',T(BX+k*(.42+.75*a),1.66+.40*a,.05)@Sc(.05+.16*a*(1-a)*2.2),(1,1,1),(.86,.84,.94),2.4,NOFOG|NOSHADOW|HERO,rim=0,emis=.2))
    # sweat
    if CAR+.1<t<ELE+.4 or HOUSE+.1<t<LAUGH or t<DROPB-.05 or t>BACK[1]-.3:
        for i in range(5): r=RN[11,i];a=((t*31/TEND+r[0])%1);k=1 if i%2 else -1;sp=bpos(t);o.append(I('ball',sp@T(k*(.38+.55*a),1.72+.55*a-1.1*a*a,.35)@R(rotz(-k*.6))@Sc(.035,.055,.035),(.62,.90,1),(.8,.9,1),2.,H_|NOSHADOW,spec=.5))
    if SLAP+.05<t<BACK[0]+.35:  # dizzy stars
        G=bpos(t)
        for i in range(4): an=t*9+i*pi/2;o.append(I('ball',G@T(.55*math.cos(an),2.55,.2+.35*math.sin(an))@Sc(.10),(1,.86,.25),(.9,.7,.5),3,H_|NOSHADOW,emis=.3))
    return o
# ---------------- camera ----------------
HITS=[(DROPB+.42,16,9),(COW,14,10),(CAR,26,8),(ELE,30,8),(5.75,10,10),(HOUSE,58,5),(FLICK+.55,14,9),(FLICK+.75,24,8),(PLANT,9,14),(REV,40,5),(SLIP+.55,8,12),(SLAP,34,8)]
def cam(t):
    k=lambda *a:keys(t,*a)
    h=k((0,6.0),(.9,5.8),(COW-.35,5.3),(COW,5.5),(COW+.75,5.1),(CAR-.30,6.2),(CAR,6.4),(CAR+.9,5.9),(ELE-.3,6.6),(ELE,7.1),(ELE+.5,6.8),(5.75,6.3),(6.35,5.0),(HOUSE-.2,8.2),(HOUSE+.05,9.6),(LAUGH,9.2),(FLICK-.1,8.0),(LOOKUP+.10,5.0),(LOOKAT,2.7),(HAND-.15,2.6),(PLANT,4.5),(ROLL[0],4.2),(ROLL[0]+.7,6.6),(REV+.1,8.1),(CLOSE,7.9),(CLOSE+.25,4.5),(SLIP+.35,4.3),(SPIN,6.6),(SPIN+.5,7.9),(SLAP,7.6),(BACK[0],7.4),(BACK[1]-.1,6.05),(TEND,6.0))
    x=k((0,-1.),(.9,-1.),(COW-.35,-.90),(COW,-.62),(COW+.75,-.55),(CAR-.30,-1.3),(CAR,-1.35),(CAR+.9,-1.2),(ELE-.3,-.6),(ELE,-.55),(5.62,-.7),(6.35,-1.55),(HOUSE,-1.35),(LAUGH,-1.3),(FLICK-.1,-.6),(FLICK+.12,-.45),(LOOKUP+.10,-.3),(LOOKAT,-.02),(HAND,.0),(PLANT,-.45),(ROLL[0],-.45),(ROLL[0]+.8,0),(CLOSE,0),(CLOSE+.25,-.72),(SLIP+.35,-.72),(SPIN,0),(BACK[0],0),(BACK[1]-.1,-1.),(TEND,-1.))
    y=k((0,1.98),(COW-.35,1.75),(COW,1.80),(COW+.75,1.72),(CAR-.30,2.15),(CAR,2.2),(CAR+.9,2.1),(ELE-.3,2.5),(ELE,2.65),(ELE+.5,2.55),(5.75,2.1),(6.35,1.75),(HOUSE-.2,3.3),(HOUSE+.05,3.75),(LAUGH,3.6),(FLICK-.1,3.0),(LOOKUP+.10,1.9),(LOOKAT,.86),(HAND-.15,.84),(PLANT,1.35),(ROLL[0],1.3),(ROLL[0]+.6,.9),(REV+.1,-1.35),(CLOSE,-1.3),(CLOSE+.25,.02),(SLIP+.35,.05),(SPIN,-.95),(SPIN+.5,-1.15),(BACK[0],-1.1),(BACK[1]-.1,1.98),(TEND,1.98))
    sh=np.zeros(2)
    for q,am,d in HITS:
        a=t-q
        if 0<a<1.2: sh+=am*math.exp(-a*d)*np.array([math.sin(a*83),math.cos(a*71)])
    if SPIN+.6<t<SLAP: sh+=7*seg(t,SPIN+.6,SLAP)*np.array([math.sin(t*61),math.cos(t*53)])
    return x,y,h,sh
FOV=.42
def frame(t):
    x,y,h,sh=cam(t);ph=roll(t);sp=space(t);lx,ly,lz=-.46,.72,.58;L=(lx*math.cos(ph)-ly*math.sin(ph),lx*math.sin(ph)+ly*math.cos(ph),lz)
    f=s.cam_frame([x,y,0],h/2/math.tan(FOV/2),mix(.085,.0,sp),0,FOV,3.2,t=t,roll=ph,ext=max(2.8,.62*h),light=L,shake=sh,space=sp);f.R=LR(t);f.sand=1.;f.spin=spin(t)+1.1;f.dark=0;f.cloudT=1
    im,_=s.render(f,scenery(t)+things(t)+ant_scene(t)+beetle_scene(t)+fx(t));return im
_c={}
def text(tx,sz,co):
    if (tx,sz,co) not in _c:
        im=Image.new('RGBA',(1300,520),(0,0,0,0));ImageDraw.Draw(im).multiline_text((650,260),tx,font=ImageFont.truetype(md.FONT,sz),anchor='mm',align='center',spacing=6,fill=co,stroke_width=max(12,sz//7),stroke_fill=(46,22,60,255));_c[tx,sz,co]=np.asarray(im).astype(np.float32)
    return _c[tx,sz,co]
Wt=(255,255,255);Lv=(214,184,255);Rd=(255,138,120);Yl=(255,220,70);Q_='WHO LIFTS MORE?'
TXT=[(-9,HOP+.35,Q_,94,Wt,.105,0),(COW+.03,CAR-.42,'600 KG',150,Rd,.105,-3),(CAR+.03,ELE-.30,'1,500 KG',150,Lv,.105,3),(ELE+.03,5.72,'6,600 KG',150,Rd,.095,-3),(HOUSE+.05,FLICK-.08,'150,000 KG',146,Lv,.095,3),(BACK[1]-.05,TEND+9,Q_,94,Wt,.105,0)]
EARTH='5,972,000,000,000,000,000,000,000'
def counter(t):   # the weight of the planet, a few digits more every frame
    if not REV-.62<t<CLOSE+.05 : return None
    n=int(mix(3,25,seg(t,REV-.62,REV+.12)));d=EARTH.replace(',','')[:n]
    if n<25: d=''.join(str((int(c)*7+int(t*30)*3+i*5)%10) if i>0 else '5' for i,c in enumerate(d))
    q=f'{int(d):,}'
    if len(q)>20: p=q.split(',');k=5;q=','.join(p[:k])+',\n'+','.join(p[k:])
    return q+' KG',(128 if n<9 else 96 if n<14 else 74)
def blend(im,q,h): A=q[:h,:,3:]/255;im=im.copy();im[:h]=(im[:h]*(1-A)+q[:h,:,:3]*A).astype(np.uint8);return im
def final(t):
    im=frame(t);H,W=im.shape[:2];z=1.;ln=0.
    for h in(HOUSE,SLAP):
        if -.001<=t-h<.05: im=cv2.addWeighted(im,.66,np.full_like(im,255),.34,0)
    for h,am in((COW,.03),(CAR,.045),(ELE,.05),(HOUSE,.08),(REV,.07),(SLAP,.06)):
        a=t-h
        if 0<=a<.5:
            z=max(z,1+am*math.exp(-a*11))
            if am>.045: ln=max(ln,.8*(1-a/.32))
    if SPIN+.7<t<SLAP: ln=max(ln,.75*seg(t,SPIN+.7,SLAP-.2))
    if z>1.002: im=cv2.warpAffine(im,np.float32([[z,0,W*.5*(1-z)],[0,z,H*.5*(1-z)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    if ln>0:
        g=np.random.default_rng(int(t*15));ov=np.zeros((H,W),np.uint8);c=np.array([W*.5,H*.5]);r0=W*(.50+.35*(1-ln))
        for i in range(46):
            an=(i+g.random()*.8)/46*2*pi;d=np.array([math.cos(an),math.sin(an)*1.5]);n=np.array([-d[1],d[0]]);wd=W*g.uniform(.006,.018);r1=r0*g.uniform(.92,1.3);cv2.fillConvexPoly(ov,np.int32([(c+d*r1)*16,(c+d*W*2+n*wd)*16,(c+d*W*2-n*wd)*16]),255,cv2.LINE_AA,4)
        A=(ov[...,None]/255.)*min(1,ln*1.3)*.70;im=(im*(1-A)+255*A).astype(np.uint8)
    if 'v' not in _c or _c['v'].shape[0]!=H: Y,X=np.mgrid[0:H,0:W];_c['v']=(1-.10*np.clip(np.hypot((X/W-.5)*1.1,Y/H-.5)/.72,0,1)**2.6)[...,None].astype(np.float32)
    im=(im*_c['v']).astype(np.uint8);sm=cv2.resize(im,(W//4,H//4),interpolation=cv2.INTER_AREA);b=cv2.GaussianBlur(cv2.subtract(sm,(225,225,225,0)),(0,0),W/108);im=cv2.add(im,cv2.resize(cv2.convertScaleAbs(b,alpha=.45),(W,H)))
    L=[(a,b,text(tx,sz,co),yy,rot) for a,b,tx,sz,co,yy,rot in TXT if a<=t<b];c=counter(t)
    if c: L.append((-9 if t<REV+.12 else REV+.12,CLOSE+.05,text(c[0],c[1],Yl),.105,0))
    for a,b,q0,yy,rot in L:
        y=1 if a<0 else seg(t,a,a+.2);k=((.4 if a!=REV+.12 else .9)+(.6 if a!=REV+.12 else .1)*eo(y)+.22*math.sin(pi*y))*W/1080;al=1 if b>TEND else 1-seg(t,b-.08,b);m=cv2.getRotationMatrix2D((650,260),-rot,k);m[:,2]+=np.array([W*.5-650,H*yy-260]);q=cv2.warpAffine(q0,m,(W,H),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR);q[...,3]*=al;im=blend(im,q,int(H*.30))
    return im
def sheet(out,ts,co=8,w=270):
    n=len(ts);co=min(co,n);h=w*16//9;S_=Image.new('RGB',(w*co,h*((n+co-1)//co)))
    for i,t in enumerate(ts): S_.paste(Image.fromarray(final(t)).resize((w,h),Image.LANCZOS),(w*(i%co),h*(i//co)))
    S_.save(out)
if __name__=='__main__':
    m=sys.argv[1]
    if m=='sheet': s.start(540,960);sheet(sys.argv[2],[float(x) for x in sys.argv[3:]])
    elif m=='still': s.start(1080,1920);Image.fromarray(final(float(sys.argv[3]))).save(sys.argv[2])
    else:
        a,b,o=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4];k=540 if m=='prev' else 1080;s.start(k,k*16//9);e=subprocess.Popen(f'ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s {k}x{k*16//9} -r {FPS} -i - -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -threads 1 {o}'.split(),stdin=subprocess.PIPE)
        for i in range(a,b): e.stdin.write(final(i/FPS).tobytes())
        e.stdin.close();assert e.wait()==0
