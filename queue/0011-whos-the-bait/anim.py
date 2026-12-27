"""Who's the bait? One endless zoom out: whoever is about to bite is itself in somebody's mouth, and the last mouth belongs to the first fish.
World units: the little fish is 1 long, the last one K. Every frame is rescaled so that the picture is always 2.4 units high."""
import os,sys,math,subprocess,numpy as np,cv2
import models as md
from PIL import Image,ImageDraw,ImageFont
import scene as s
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,norm
FPS=30;pi=math.pi;H_=HERO|NOFOG|CAST
c01=lambda x:min(1.,max(0.,x)); seg=lambda t,a,b:c01((t-a)/(b-a)); io=lambda x:x*x*(3-2*x); eo=lambda x:1-(1-x)**3; mix=lambda a,b,u:a+(b-a)*u
def keys(t,*k):
    if t<=k[0][0]: return k[0][1]
    for (a,x),(b,y) in zip(k,k[1:]):
        if t<=b: return x+(y-x)*io((t-a)/(b-a))
    return k[-1][1]
def bump(t,a,b,e=.12): return io(seg(t,a,a+e))*(1-io(seg(t,b-e,b)))
def ring(t,h,f=26,d=8): return math.exp(-(t-h)*d)*math.sin((t-h)*f) if t>h else 0
# --- the clock ---
TURN=.95;Z1=(1.45,2.15);LUNGE=3.62;Z2=(4.10,4.95);CHOMP=6.30;Z3=(6.85,7.60);SALT=(8.05,9.05);BITE=9.25;Z4=(9.85,10.65);SUCK=11.35;GULP=11.95;WIN=12.75;LURK=12.6;TEND=14.4;NF=432
K=100.;O=np.array([-41.,-13.,-34.])
FP_=np.array([-.21,-.27,0]);C0=np.array([.03,.06,0]);H0=2.4
FOV=.2;LT=norm(np.array([-.40,.80,.46]));OFF=-40*LT;D_=H0/2/math.tan(FOV/2)
VIEW=[(C0,H0),(np.array([.0,.42,0]),8.4),(np.array([0,2.6,0]),25.),(np.array([0,17.,0]),82.),(O+K*C0,K*H0)]
def view(t):
    a=0
    for (x,y) in (Z1,Z2,Z3,Z4): a+=(lambda u:u*u*u*(u*(6*u-15)+10))(seg(t,x,y))
    i=min(3,int(a+1e-9));w=a-i;(c0,h0),(c1,h1)=VIEW[i],VIEW[i+1];h=h0*(h1/h0)**w;c=c1+(c0-c1)*(h-h1)/(h0-h1)
    # slow push while a picture holds
    h*=1-.07*io(seg(t,.0,Z1[0]))+.07*seg(t,*Z1)-.09*seg(t,Z1[1],Z2[0])+.09*seg(t,*Z2)-.09*seg(t,Z2[1],Z3[0])+.09*seg(t,*Z3)-.09*seg(t,Z3[1],Z4[0])+.09*seg(t,*Z4)-.05*io(seg(t,Z4[1],SUCK))+.05*io(seg(t,GULP,GULP+.6))
    return c,h
HITS=[(Z1[0]+.42,16,8),(LUNGE,20,9),(Z2[0]+.5,22,7),(CHOMP,30,8),(Z3[0]+.45,14,8),(BITE,12,8),(Z4[0]+.5,24,7),(GULP,34,7)]
def shake(t):
    o=np.zeros(2)
    for h,am,q in HITS:
        a=t-h
        if 0<a<1: o+=am*math.exp(-a*q)*np.array([math.sin(a*83),math.cos(a*71)])
    if SUCK<t<GULP: o+=9*seg(t,SUCK,GULP)*np.array([math.sin(t*97),math.cos(t*83)])
    return o
M4=lambda q:np.vstack([q['m'].reshape(3,4),[0,0,0,1]])
def pre(m,o):
    for q in o: q['m']=(m@M4(q))[:3].ravel()
    return o
def tint(o,k):
    for q in o: q['col']*=np.array(k,np.float32)
    return o
_tn=[0]
def tube(P,r,col,shade=(.7,.6,.86),line=3.4,seg_=16):
    i=_tn[0];_tn[0]+=1;v,t=md.tubemesh(P,r,col,seg_);import ctypes as ct
    s.L.set_mesh(md.ID['tube%d'%i],len(v),v.ctypes.data_as(ct.c_void_p),len(t),t.ctypes.data_as(ct.c_void_p));return I('tube%d'%i,T(),shade=shade,line=line,flags=H_,rim=.25)
def eye(m,r,gx=0,gy=0,ps=1.,col=(1,1,1),emis=0,line=3.4,lid=0,lidc=(1,1,1),lidr=0,blink=0,asp=1.12,shade=(.84,.84,.97),pc=(.10,.07,.14)):
    e=m@Sc(r);y=1.
    if blink: return [I('ball',e@Sc(1,asp,.55),col=lidc,shade=(.86,.64,.70),line=line,flags=H_|NOSHADOW,rim=0)]+[I('ball',e@T(k*.055,-.08-.16*(1-(k/14)**2),.52*math.sqrt(1-(k*.055)**2-.04))@Sc(.075,.06,.07),col=(.22,.08,.14),line=0,flags=HERO|NOFOG|NOINK|FLAT) for k in range(-14,15)]
    o=[I('ball',e@Sc(1,asp*y,.55),col=col,shade=shade,line=line,flags=H_|NOSHADOW,emis=emis,rim=0)]
    if not blink:
        g=e@T(gx*.42,gy*.42,.36)@R(roty(gx*.35)@rotx(-gy*.35));f=HERO|NOFOG|NOINK|FLAT;o+=[I('ball',g@Sc(.60*ps,.70*ps,.26),col=pc,line=0,flags=f),I('ball',g@T(-.18*ps,.27*ps,.24)@Sc(.20*ps,.22*ps,.06),line=0,flags=f),I('ball',g@T(.20*ps,-.24*ps,.23)@Sc(.10*ps,.10*ps,.05),line=0,flags=f)]
        if lid>0: o.append(I('lid',e@R(rotz(lidr))@T(0,asp*(1-1.5*lid),0)@Sc(1.06,1.2*asp,.66),col=lidc,shade=(.8,.7,.9),line=line*.8,flags=H_|NOSHADOW,rim=0))
    return o
SF=(.86,.60,.66)
def fish(p):
    b=p['m']@T(p['x'],p['y'],p['z'])@R(roty(p['yaw'])@rotx(p['pitch'])@rotz(p['roll']));q=p['sq'];pf=p['puff'];b=b@Sc((1+pf)/math.sqrt(q),(1+.8*pf)*q,(1+.35*pf)/math.sqrt(q));o=[I('fish',b,shade=SF,line=4.6,flags=H_,rim=.4)];w=p['w']
    o.append(I('tail',b@T(0,.02,-.40)@R(roty(.45*math.sin(w))),shade=(.78,.6,.86),line=4.,flags=H_,rim=.2));o.append(I('dors',b@T(0,.33,.02)@R(rotz(.10*math.sin(w*.5))),shade=(.78,.6,.86),line=4.,flags=H_,rim=.2))
    for g in(-1,1): o.append(I('pfin',b@T(g*.35,-.08,.06)@R(roty(-g*(.75+p['flap']*math.sin(w*1.3)+.12*math.sin(w)))@rotz(g*.3)),shade=(.78,.6,.86),line=3.8,flags=H_,rim=.2))
    op=p['open'];mr=.055+.27*op;mz=.425+.05*(1-op)-.02*op;m=b@T(0,-.115-.02*op,mz)@R(rotx(.12*(1-op)))
    for g in(-1,1):
        o+=eye(b@T(g*(.185+.03*op),.155+.09*op,.335-.03*op)@R(roty(g*.42)@rotx(-.18)),.135*p['es'],p['gx'],p['gy'],p['ps'],blink=p['blink'],lid=p['lid'],lidc=(1,.67,.14),line=3.6)
        o.append(I('ball',b@T(g*.275,-.045,.325)@R(roty(g*.72))@Sc(.055,.034,.014),col=(1,.46,.40),line=0,flags=HERO|NOFOG|NOINK|FLAT,rim=0))
    o.append(I('disc',m@Sc(mr,mr*(1+.12*op),.05+.05*op),shade=(1,1,1),line=0,flags=HERO|NOFOG|NOINK|FLAT,rim=0))
    if op>.3: o.append(I('tong',m@T(0,-mr*.55,.05)@Sc(mr*.6,mr*.42,.05),shade=(.8,.6,.75),line=2.4,flags=H_|NOSHADOW,rim=0))
    o.append(I('ring',m@Sc(mr*1.02,mr*(1.02+.12*op),.055/.17*.9),col=(1,.52,.36),shade=(.85,.6,.7),line=3.4,flags=H_|NOSHADOW,rim=.2))
    if p['drool']>0: d=p['drool'];o.append(I('ball',m@T(.02,-mr-.035-.05*d,.03)@Sc(.028,.03+.05*d,.022),col=(.70,.93,1),shade=(.8,.9,1),line=2.8,flags=H_|NOSHADOW,emis=.4,spec=.6,rim=0))
    return o
WC=(1,.42,.55)
def worm(m,t,face,sc,grin,back=0,dy=0):
    """face 0 looks at the fish, 1 looks at us"""
    w=.028*math.sin(t*2*pi/1.2);P=np.array([(.55+w,-.10,.28),(.41-w,.03,.30),(.53+w*.5,.21,.27),(.50,.40,.25),(.33,.47,.30)]);P[:,1]+=dy
    c=md.spline(P,34);u=np.linspace(0,1,34);r=.076*np.sqrt(np.clip(u*5+.06,0,1))*(1+.13*np.sin(u*2*pi*8));o=[tube(c,r,(255,112,146),(.84,.6,.82),3.6)]
    h=T(*P[-1])@T(-.02,.015,.02)@R(roty(mix(-.95,.10,face))@rotx(mix(.12,.05,face)));o.append(I('ball',h@Sc(.125,.12,.115),col=(1,.44,.57),shade=(.84,.6,.82),line=3.8,flags=H_,rim=.35))
    for g in(-1,1): o+=eye(h@T(g*.048,.045,.088)@R(roty(g*.25)),.046*(1+.35*sc),mix(-.2,0,face),-.1,mix(.9,.5,sc),lid=.42*(1-sc)*face+.0,lidc=WC,lidr=-g*.35,line=2.8)
    if grin>.02: o+=[I('ball',h@T(0,-.045,.088)@R(rotx(.2))@Sc(.078*grin,.034*grin,.035),line=3.,shade=(.9,.88,1),flags=H_|NOSHADOW,rim=0),I('ball',h@T(0,-.045,.122)@R(rotx(.2))@Sc(.070*grin,.0045,.006),col=(.25,.1,.2),line=0,flags=HERO|NOFOG|NOINK|FLAT,rim=0)]
    else: o.append(I('disc',h@T(0,-.05,.10)@Sc(.022+.03*sc,.02+.045*sc,.022),line=0,flags=HERO|NOFOG|NOINK|FLAT,rim=0))
    return pre(m,o),(m@np.r_[P[3]+[0,.05,0],1])[:3]
def teeth(me,base,n,a0,rx,rz,cz,y,up,ln,wd,sh=(.80,.80,.94),seed=1,line=3.2,thin=1.):
    g=np.random.default_rng(seed);o=[]
    for i in range(n):
        a=mix(-a0,a0,(i+.5)/n);l=ln*g.uniform(.65,1.2);o.append(I(me,base@T(rx*math.sin(a),y,cz+rz*math.cos(a))@R(roty(a))@R(rotz(0 if up else pi))@R(rotx((.10 if up else -.10)))@Sc(wd,l,wd*thin),shade=sh,line=line,flags=H_|NOSHADOW,rim=0))
    return o
AS=2.5
def angler(p):
    b=p['m']@T(p['x'],p['y'],p['z'])@R(roty(p['yaw'])@rotx(p['pitch'])@rotz(p['roll']))@Sc(AS);u=b@R(rotx(-p['up']));l=b@R(rotx(p['lo']));S=(.58,.56,.84);o=[I('abod',b,shade=S,line=4,flags=H_,rim=.2),I('aup',u,shade=S,line=4.8,flags=H_,rim=.35),I('alo',l,shade=S,line=4.8,flags=H_,rim=.35),I('lau',u,shade=S,line=3.6,flags=H_,rim=.3),I('lal',l,shade=S,line=3.6,flags=H_,rim=.3)]
    tt_=teeth('tooth',u,9,1.15,.88,.88,.75,.0,0,.50,.30,seed=4)+teeth('tooth',l,10,1.2,.92,.97,.78,.0,1,.60,.32,seed=9)
    if p['dark'][0]<.99: tint(tt_,mix(np.array((.34,.42,.58)),np.ones(3),c01((p['dark'][0]-DK[0])/(1-DK[0]))))
    o+=tt_
    for g in(-1,1): o.append(I('afin',b@T(g*.78,-.05,-.05)@R(roty(0 if g>0 else pi))@R(rotz(.25*math.sin(p['w']+.4*g)))@R(roty(0)),shade=S,line=4,flags=H_,rim=.2))
    k=p['dark'];o=tint(o,k)
    for g in(-1,1):
        e=u@T(g*.50,.62,1.26)@R(rotx(p['up']*.9)@roty(g*.12))
        if p['glow']>0: o+=eye(e,.265*p['es'],p['gx'],p['gy'],p['ps'],col=(1,.96,.50),shade=(1,.86,.50),emis=.35,lid=p['lid'],lidc=np.array((.23,.29,.60)),lidr=-g*.45,line=4,asp=1.0*min(1,.08+p['glow']))
        elif p['shut']: o.append(I('ball',e@Sc(.265,.05,.1),col=np.array((.30,.36,.70))*k,line=0,flags=HERO|NOFOG|NOINK,rim=0))
    return o,(u@np.array([0,.74,1.0,1]))[:3]
PS=5.4
def puppet(p):
    b=p['m']@T(p['x'],p['y'],p['z'])@R(roty(p['yaw'])@rotx(p['pitch'])@rotz(p['roll']))@Sc(PS);u=b@R(rotx(-p['up']));l=b@R(rotx(p['lo']));S=(.62,.64,.84);o=[I('pup',u,shade=S,line=5,flags=H_,rim=.3),I('plo',l,shade=S,line=5,flags=H_,rim=.3),I('lpu',u,shade=S,line=3.8,flags=H_,rim=.3),I('lpl',l,shade=S,line=3.8,flags=H_,rim=.3)]
    o+=teeth('ptoo',u,9,1.25,.91,1.0,1.0,.0,0,.36,.20,seed=2,line=3.8)+teeth('ptoo',l,8,1.2,.90,.99,1.0,.0,1,.33,.20,seed=3,line=3.8)
    o.append(I('tong',l@T(0,-.13,1.0)@Sc(.62,.13,.85),shade=(.8,.56,.76),line=3,flags=H_,rim=0))
    for i in range(9): a=mix(-1.1,1.1,i/8);o.append(I('dash',l@T(.985*math.sin(a),-.17,1.0+1.085*math.cos(a))@R(roty(a))@Sc(.11,.09,.09),shade=S,line=0,flags=HERO|NOFOG|NOINK,rim=0))
    for g in(-1,1):
        q=u@T(g*.43,.60,1.62);o.append(I('pball',q@Sc(.33,.34,.33),shade=S,line=4.6,flags=H_,rim=.3));dr=p['pop'] if g>0 else 0
        f=q@R(rotx(p['up']*.85))@T(0,.13-.0*dr,.31)
        if dr>0: P0=(f@[0,0,0,1])[:3];f=f@T(.30*dr,-.42*dr,.16+.30*dr)@R(rotz(.5*dr+.25*math.sin(p['w']*3)*dr));P1=(f@[0,.05,0,1])[:3];o.append(tube(np.linspace(P0,P1,5),.022*PS*np.linalg.norm(p['m'][:3,0]),(255,240,120),line=2))
        c=(1,.36,.30) if g>0 else (.30,.55,1.);f=f@R(rotx(pi/2)@roty(.5*g));o+=[I('but',f@Sc(.255),col=c,shade=(.7,.6,.85),line=4.2,flags=H_,rim=0),I('buth',f@Sc(.255),shade=(.9,.85,.95),line=0,flags=HERO|NOFOG|NOINK,rim=0)]
    for i in range(7):  # yarn hair
        a=i-3;q=(u@np.array([[0,.78,.95,1],[.08*a,1.02+.05*(i%2),.92,1],[.20*a,1.10-.03*abs(a),.9+.05*(i%3),1]]).T).T[:,:3];o.append(tube(md.spline(q,7),.040*PS*np.linalg.norm(p['m'][:3,0]),(255,120,60),(.8,.6,.7),3,8))
    o.append(I('disc',b@T(0,.12,.02)@R(rotx(-.3))@Sc(.93,.74,.30),col=(1.1,.7,.8),shade=(.7,.6,.7),line=0,flags=H_|NOINK,rim=0));o.append(I('cuff',b@T(0,-.12,-.42)@R(rotx(pi/2)),shade=(.85,.66,.62),line=4,flags=H_,rim=.2));return o
OS_=24.;OP=np.array([0,19.5,-34.])
def octopus(t,p):
    b=T(*OP)@R(rotz(p['roll']))@T(0,p['dy'],0)@Sc(OS_*(1+.02*p['hah']),OS_*(1-.03*p['hah']),OS_);S=(.70,.56,.86);o=[I('octo',b,shade=S,line=5,flags=H_,rim=.35)]
    def arm(P,r0,r1,n=30):
        c=md.spline(P,n);r=r0+(r1-r0)*np.linspace(0,1,n)**.8;q=[tube(c,r,(206,92,226),S,4.6,18)]
        for i in range(4,n-2,3):
            tg=norm(c[i+1]-c[i-1]);sd=np.cross(tg,[0,0,1.]);sd=norm(sd*(1 if sd[1]<0 else -1)+np.array([0,0,.75]));q.append(I('ball',T(*(c[i]+sd*r[i]*.90))@Sc(r[i]*.36),col=(1,.70,.93),shade=(.86,.66,.9),line=2.4,flags=H_|NOSHADOW,rim=0))
        return q
    w=lambda k:math.sin(t*2.4+k)
    for sx,x1,y1,x2,y2,x3,y3,z,k in((-1,13,-17,23,-20,27,-9,-22,0),(1,13,-19,22,-23,28,-13,-22,1.5),(-1,7,-21,12,-31,20,-30,-24,3),(1,6,-22,9,-33,17,-34,-24,4.5),(-1,18,-8,30,-8,33,5,-30,2)):
        o+=arm([(sx*8,-3,-30),(sx*x1,y1,z),(sx*x2+w(k),y2+w(k+1),z+2),(sx*x3+2*w(k+.6),y3+1.5*w(k+2),z+3),(sx*(x3-5)+2*w(k+.8),y3+5+w(k),z+4)],4.6,1.0)
    hg=p['hinge'];o+=arm([(-6,-4,-28),(-7,-13,-21),(-2,hg[1]-6,hg[2]-6),(hg[0],hg[1]-.6,hg[2]-.5)],4.4,2.6,22)
    a=p['salt'];sh=np.array([15.5,17.5+1.6*p['shk'],-5.]);y0=np.array([26.,-14.,-10.]);e=mix(y0,sh,a);o+=arm([(8,-3,-29),(19,-10+4*a,-21),(26,mix(-16,3,a),-14),tuple(e+[4,-3,-1]),tuple(e)],4.6,1.7)
    if p['salt']>.02: o+=[I('shak',T(*(e+[0,0,2.2]))@R(rotz(2.25+.25*p['shk'])@rotx(.2))@T(0,-3.5,0)@Sc(5.6),shade=(.78,.80,.95),line=4,flags=H_,rim=.3)]
    for i in range(26):   # grains
        h=SALT[0]+.05+i*(SALT[1]-SALT[0]-.1)/26;q=(t-h)/.42
        if 0<q<1: rn=np.random.default_rng(i).random(3);o.append(I('ball',T(9.5-(7+5*rn[0])*q,15.5+1.5*q-15*q*q+2*rn[1],-2+2*rn[2])@Sc(.42+.25*rn[1]),shade=(.85,.9,1),line=2.2,flags=H_|NOSHADOW,rim=0))
    e=p['hah']
    for g in(-1,1):
        o+=eye(b@T(g*.40,.43,.70)@R(roty(g*.32)@rotx(-.12)),.225*p['es'],p['gx'],p['gy'],p['ps'],lid=p['lid'],lidc=(.81,.36,.89),lidr=g*.25,blink=p['blink'],line=4.4)
        o.append(I('ball',b@T(g*.60,.08,.655)@R(roty(g*.75))@Sc(.13,.075,.03),col=(1,.45,.68),line=0,flags=HERO|NOFOG|NOINK|FLAT,rim=0))
    op=p['open'];m=b@T(0,-.02,.775)@R(rotx(.10));rx=.17+.15*op;ry=.035+.23*op;o.append(I('disc',m@Sc(rx,ry,.04),line=0,flags=HERO|NOFOG|NOINK|FLAT,rim=0));
    if op>.25: o.append(I('tong',m@T(0,-ry*.5,.02)@Sc(rx*.6,ry*.45,.04),shade=(.8,.6,.75),line=2.6,flags=H_|NOSHADOW,rim=0))
    o.append(I('ring',m@Sc(rx,ry+.01,.16),col=(.62,.22,.74),shade=S,line=3.6,flags=H_|NOSHADOW,rim=0));return o
BG=[(0,(44,164,206),(8,52,112)),(Z1[0],(40,152,198),(8,48,106)),(Z1[0]+.45,(20,44,104),(5,10,38)),(Z2[0],(20,40,98),(6,10,38)),(Z2[0]+.45,(98,40,120),(80,30,104)),(Z3[0],(98,40,120),(80,30,104)),(Z3[0]+.35,(84,208,222),(22,96,168)),(Z4[0],(84,208,222),(22,96,168)),(Z4[1],(44,164,206),(8,52,112))]
def bgc(t):
    for (a,p,q),(b,r,u) in zip(BG,BG[1:]):
        if t<=b: w=io(seg(t,a,b));return mix(np.array(p,float),np.array(r,float),w),mix(np.array(q,float),np.array(u,float),w)
    return np.array(BG[-1][1],float),np.array(BG[-1][2],float)
FB=dict(m=T(),x=0,y=0,z=0,yaw=.62,pitch=-.16,roll=0,sq=1,puff=0,w=0,flap=.1,open=.10,es=1,ps=1,gx=.35,gy=.42,blink=0,lid=0,drool=0)
AB_=dict(m=T(),x=.15,y=.15,z=-6.4,yaw=-.06,pitch=0,roll=0,up=.10,lo=.02,w=0,dark=(1,1,1),glow=1,es=1,ps=.45,gx=0,gy=-.5,lid=.42,shut=0)
PB=dict(m=T(),x=0,y=-2.1,z=-8.4,yaw=0,pitch=0,roll=0,up=1.0,lo=.16,w=0,pop=0)
DK=np.array((.36,.92,.86))
def lurk(p,t):  p.update(dark=DK,glow=0,shut=1,up=.10,lo=.02);return p
def idle_fish(t):
    p=dict(FB);p.update(x=FP_[0],y=FP_[1]+.012*math.sin(t*2*pi/1.2),z=0,w=t*2*pi/.6);return p
def cast(t):
    _tn[0]=0;o=[];chain=[];L1=Z1[0]
    if t<GULP:
        # ---- the little fish and the worm
        p=idle_fish(t);p['drool']=io(seg(t,.10,.8))*(1-seg(t,TURN+.1,TURN+.25));p['open']=.10+.20*io(seg(t,.15,.85))
        n=io(seg(t,.2,.9));p['x']+=.05*n;p['y']+=.03*n
        if t>TURN: a=t-TURN;p['es']=1+.22*eo(seg(a,.05,.2));p['ps']=mix(1,.62,seg(a,.05,.2));p['open']=mix(.30,.06,seg(a,.05,.2));p['x']-=.05*eo(seg(a,.08,.3))
        if t>L1+.25:  # turns to us, terrified, then paddles for its life
            u=io(seg(t,L1+.25,L1+.5));p['yaw']=mix(.62,-.25,u);p['gx']=.35-.35*u;p['gy']=mix(.42,.65,u);p['pitch']=mix(-.16,0,u);p['w']=t*32;p['flap']=.6;p['es']=1.3;p['ps']=.45;p['open']=.35+.12*math.sin(t*40);p['roll']=.10*math.sin(t*30);p['x']+=.04*math.sin(t*37)
            p['y']-=.25*io(seg(t,L1+.5,LUNGE));p['z']=.5*io(seg(t,L1+.4,LUNGE))
            if t>Z2[0]+.6: p['roll']+=.3*math.sin(t*9)
        chain+=fish(p)
        fc=io(seg(t,TURN,TURN+.16));sc=io(seg(t,Z2[0]+.1,Z2[0]+.3));ws,at=worm(T(0,.02*math.sin(t*2*pi/1.2),0),t,fc,sc,(eo(seg(t,TURN+.12,TURN+.28))*(1-sc)));chain+=ws
        # ---- the anglerfish
        a=dict(AB_);a['w']=t*5;lit=io(seg(t,L1+.10,L1+.50));a['dark']=mix(DK,np.ones(3),lit)
        if t<L1-.05: lurk(a,t)
        else: a['glow']=eo(seg(t,L1-.05,L1+.12))
        g=io(seg(t,L1+.45,LUNGE-.35));a['up']=.10+.52*g+.05*math.sin(t*14)*g;a['lo']=.02+.34*g;a['y']+=.06*math.sin(t*3)*lit;a['es']=1+.05*math.sin(t*9)
        if t>LUNGE-.35: u=io(seg(t,LUNGE-.35,LUNGE-.05));v=eo(seg(t,LUNGE-.05,LUNGE+.10));a['z']+=-.9*u+3.1*v;a['up']+=.20*u-.10*v;a['lo']+=.10*u-.08*v
        fr=t-(LUNGE+.12)
        if fr>0:      # something is wrong up there
            u=io(seg(fr,.0,.16));a.update(lid=.42*(1-u),ps=mix(.45,.34,u),gy=mix(-.5,.8,u),es=1+.16*u);a['z']-=1.5*io(seg(t,Z2[0],Z2[1]));a['up']=mix(a['up'],.42,io(seg(t,Z2[0],Z2[1])));a['lo']=mix(a['lo'],.16,io(seg(t,Z2[0],Z2[1])))
            if t>Z2[0]+.3: a['roll']=.10*math.sin(t*26);a['w']=t*28;a['gy']=.2;a['gx']=.6*math.sin(t*6);a['x']+=.12*math.sin(t*31);a['up']+=.08*math.sin(t*33)
        an,tip=angler(a);chain+=an
        chain.append(tube(md.spline([tip-[0,.2,.1],tip*[1,0,1]+[.05,3.0+.0*tip[1],.3],[.62,3.35,-1.2],[.62,2.2,.1],[.53,1.2,.24],at],40),np.linspace(.085,.018,40),(70,88,176),(.6,.58,.86),3.,12))
        if t<L1+.5: tint(chain[-1:],mix(np.array((.75,.9,.9)),np.ones(3),lit))
    pz=t>=Z2[0]-.02
    if pz and t<GULP:
        q=dict(PB);q['w']=t;u=eo(seg(t,Z2[0],Z2[0]+.75));q['y']+=-22*(1-u);q['up']=mix(1.42,1.02,u)
        if t>Z2[1]:
            g=io(seg(t,Z2[1],CHOMP-.35));q['up']=1.02-.24*g+.02*math.sin(t*12);q['roll']=.03*math.sin(t*5)
            wu=io(seg(t,CHOMP-.35,CHOMP-.12));ch=seg(t,CHOMP-.12,CHOMP);q['up']+=.16*wu-.50*ch*ch+.12*ring(t,CHOMP,30,7)
        if t>CHOMP: q['pop']=max(0,eo(seg(t,CHOMP+.06,CHOMP+.30))*(1+.3*ring(t,CHOMP+.2,22,5)))
        if t>Z3[0]+.2:   # the hand inside plays with it
            q['up']+=.24*(math.sin((t-Z3[0])*15)*.5+.5)*(1-io(seg(t,BITE-.1,BITE+.1)));q['roll']=.10*math.sin(t*7.5);q['yaw']=.25*math.sin(t*3.7)*io(seg(t,Z3[1],Z3[1]+.3))
        b=io(seg(t,BITE,BITE+.5));q['y']+=5.5*b;q['up']+=.12*b;q['z']-=1.5*b
        base=T(q['x'],q['y'],q['z'])@R(roty(q['yaw'])@rotz(q['roll']));rel=base@np.linalg.inv(T(PB['x'],PB['y'],PB['z']))
        if t>Z2[1]: pre(rel,chain)    # whoever is in the mouth moves with it
        chain+=puppet(q);op=dict(roll=.025*math.sin(t*5),dy=0,hah=0,es=1,ps=1,gx=0,gy=-.55,lid=.40,blink=0,open=.25,salt=0,shk=0,hinge=(q['x'],q['y'],q['z']))
        op['hah']=math.sin(t*22)*bump(t,Z3[0]+.2,SALT[0]+.1,.2);op['open']=(.30+.18*op['hah'])*io(seg(t,Z3[0]+.1,Z3[0]+.4))
        op['salt']=io(seg(t,SALT[0]-.35,SALT[0]))*(1-io(seg(t,SALT[1],SALT[1]+.25)));op['shk']=math.sin((t-SALT[0])*2*pi*3.2)*bump(t,SALT[0],SALT[1],.06)
        if SALT[0]-.3<t<SALT[1]: op['gx']=.55;op['gy']=.1;op['open']=.15
        u=io(seg(t,BITE-.12,BITE+.2));op['open']=mix(op['open'],1.05,u);op['lid']=mix(.40,.0,u);op['gy']=mix(op['gy'],-.7,u)
        u=io(seg(t,Z4[0]-.05,Z4[0]+.12));op['ps']=mix(1,.42,u);op['es']=mix(1,1.18,u);op['gx']=mix(op['gx'],-.95,u);op['gy']=mix(op['gy'],-.1,u);op['open']=mix(op['open'],.35,u)
        oc=octopus(t,op);k=io(seg(t,Z2[0]+.05,Z2[0]+.6));tint(oc,mix(np.array((.10,.20,.30)),np.ones(3),k)*mix(.62,1.,io(seg(t,Z3[0],Z3[0]+.45))));chain+=oc
    G4=T(*O)@Sc(K)
    if t>=Z4[0]-.1:
        # ---- the last one: the same fish, a hundred times the size
        p=idle_fish(t-TEND);p['m']=G4;u=eo(seg(t,Z4[0]+.05,Z4[1]));p['x']-=.95*(1-u)
        calm=io(seg(t,WIN+.35,WIN+.75))
        if t<WIN+.75:
            p.update(gx=.45,gy=.10,yaw=.80,pitch=-.05);p['open']=.10+.10*io(seg(t,Z4[1],SUCK-.2));p['blink']=any(0<t-h<.10 for h in(Z4[1]+.12,Z4[1]+.34));p['drool']=io(seg(t,Z4[1]+.1,SUCK-.25))*(1-seg(t,SUCK-.2,SUCK))
            v=eo(seg(t,SUCK-.25,SUCK-.02));z=seg(t,GULP-.04,GULP+.05);p['x']-=.10*v*(1-z);p['open']=mix(p['open'],1.12,v)*(1-z)+.02*z;p['es']=1-.12*v*(1-z);p['w']=t*2*pi/(.6-.0*v)
            if t<GULP and v>0: p['roll']=.03*math.sin(t*60)*v
            if t>GULP:
                a=t-GULP;p['drool']=0;p['puff']=.42*math.exp(-a*3.2)*(1+.25*math.cos(a*24))*(1-io(seg(a,.5,1.0)));p['sq']=1+.16*math.exp(-a*5)*math.cos(a*20);p['blink']=a<.42;p['open']=.02;p['gx']=0;p['gy']=0;p['yaw']=.35
                if a>.46: b=bump(t,GULP+.46,GULP+.74,.08);p['open']=.02+.30*b;p['pitch']=-.05-.2*b;p['es']=1
            f=idle_fish(t-TEND);
            for k in('yaw','pitch','gx','gy','open','x'): p[k]=mix(p[k],f[k],calm)
        o+=fish(p)
        if t>=LURK:   # and the same worm, and the same shape behind it
            u=eo(seg(t,WIN,WIN+.75));dy=1.35*(1-u)+.05*ring(t,WIN+.4,11,4);tt=t-TEND;wsw=dy+.02*math.sin(tt*2*pi/1.2)
            ws,at=worm(T(0,wsw,0),tt,0,0,0);b=dict(AB_);b['w']=tt*5;lurk(b,t);v=io(seg(t,LURK,TEND-.25));b['x']+=2.2*(1-v)**1;b['y']-=3.6*(1-v)
            an,tip=angler(b);tb=tube(md.spline([tip-[0,.2,.1],tip*[1,0,1]+[.05,3.0,.3],[.62,3.35,-1.2],[.62,2.2+dy*.5,.1],[.53,1.2+dy,.24],at],40),np.linspace(.085,.018,40),(70,88,176),(.6,.58,.86),3.,12);tint([tb],(.75,.9,.9));o+=pre(G4,ws+an+[tb])
        if t>SUCK and t<GULP:
            u=seg(t,SUCK,GULP);u=u*u*(.35+.65*u);mo=(G4@T(p['x'],p['y'],0)@R(roty(p['yaw']))@np.array([0,-.12,.52,1]))[:3];c=np.array([0,6.,-30.]);z=max(.015,(1-u)**1.15)
            pos=mix(c,mo,u**.8);X=T(*pos)@R(rotz(3.6*u*u))@Sc(z*(1+.25*u),z*(1-.0*u),z)@T(*-c);pre(X,chain)
    o+=chain;c,h=view(t);g=H0/h;G=T(*OFF)@Sc(g)@T(*-c);out=[]
    for q in o:
        m=G@M4(q);q['m']=m[:3].ravel()
        if np.linalg.norm(m[:3,0])<2e-5: continue
        lw=min(1.,max(.25,(g*PXK(t))**.0));q['line']*=lw;out.append(q)
    return out
PXK=lambda t:1.
_c={}
def particles(im,t):
    """floating specks in an endless zoom: B**4=K, so the last frame has the same specks as the first"""
    h,w=im.shape[:2]
    if 'p' not in _c: g=np.random.default_rng(8);_c['p']=(g.random((170,5)))
    P=_c['p'];lz=lambda t:math.log(view(t)[1]/H0)/math.log(K)*4;a=lz(t);a0=lz(max(0,t-1/60));z=(P[:,2]-a)%1.;B=K**.25;ov=np.zeros((h,w),np.uint8)
    for (x,y,_,r,k),zz in zip(P,z):
        rr=.06+1.1*x;an=y*2*pi+.05*math.sin(2*pi*(t/TEND+k));q=rr*B**(zz-.35);q0=rr*B**(zz+min(.6,(a-a0)*1.3)-.35);al=math.sin(pi*zz)**.8*(.35+.65*k);d=np.array([math.cos(an),math.sin(an)*1.3]);ct=np.array([w*.5,h*.5]);p1=ct+d*q*w*.6;p0=ct+d*q0*w*.6;rad=max(1,(1.2+5.0*r**3)*B**(zz-.5)*w/1080)
        if a-a0>.012: cv2.line(ov,tuple(np.int32(p1*8)),tuple(np.int32(p0*8)),int(170*al),max(1,int(rad)),cv2.LINE_AA,3)
        else: cv2.circle(ov,tuple(np.int32(p1*8)),int(rad*8),int(150*al),-1,cv2.LINE_AA,3)
    return ov
def backdrop(t,w,h):
    a,b=bgc(t);y=np.linspace(0,1,h//4)[:,None];x=np.linspace(-1,1,w//4)[None];c=a*(1-y[...,None]**.8)+b*y[...,None]**.8;c=np.broadcast_to(c,(h//4,w//4,3)).copy()
    if '_n' not in _c: _c['_n']=1
    ray=0
    for k,(x0,wd,am) in enumerate(((-.7,.16,1),(-.25,.10,.7),(.15,.2,.9),(.62,.12,.8))): sx=x-x0-.55*y-.04*math.sin(2*pi*(t/TEND)+k);ray=ray+am*np.exp(-(sx/(wd*(1+.8*y)))**2)
    br=float(a.sum())/414;c+=(ray*(1-y)**1.3*46*br)[...,None]*np.array([.8,1,1]);im=cv2.resize(c.astype(np.float32),(w,h),interpolation=cv2.INTER_CUBIC);ov=particles(im,t)[...,None]/255.;return im+(np.array([215,245,255.],np.float32)-im)*ov*.75
def frame(t):
    f=s.cam_frame(OFF,D_,.05,0,FOV,1,ext=2.6,shake=shake(t),light=LT);im,he=s.render(f,cast(t));h,w=im.shape[:2]
    if ('sky',h) not in _c: _c['sky',h]=None
    # the renderer's sky shows only where nothing is drawn; put the sea there
    e,_=(s.render(f,[I('ball',T(0,900,0),flags=H_)]));A=(he/255.)[...,None].astype(np.float32);sea=backdrop(t,w,h);out=im-e*(1-A)+sea*(1-A);return np.clip(out,0,255).astype(np.uint8)
def text(tx,sz,co):
    if (tx,sz,co) not in _c:
        im=Image.new('RGBA',(1300,520),(0,0,0,0));ImageDraw.Draw(im).multiline_text((650,260),tx,font=ImageFont.truetype(md.FONT,sz),anchor='mm',align='center',spacing=4,fill=co,stroke_width=sz//7,stroke_fill=(30,18,70,255));_c[tx,sz,co]=np.asarray(im).astype(np.float32)
    return _c[tx,sz,co]
Wt=(255,255,255);Yl=(255,220,70);Rd=(255,96,92);Q_="WHO'S THE BAIT?"
TXT=[(-9,Z1[0]+.02,Q_,100,Wt,.105,0),(Z1[0]+.42,Z1[0]+1.45,'THE FISH!',150,Yl,.105,-3),(Z2[0]+.50,CHOMP+.25,'NO, HIM!',158,Yl,.095,3),(Z3[0]+.45,SALT[0]+.35,'NO, HIM!!',150,Yl,.08,-3),(Z4[0]+.45,SUCK-.05,'WAIT...',150,Wt,.105,0),(GULP+.04,WIN+.35,'ALL OF THEM.',106,Rd,.105,-2),(WIN+.60,TEND+9,Q_,100,Wt,.105,0)]
def final(t):
    im=frame(t);H,W=im.shape[:2];z=1.
    for h,am in((LUNGE,.05),(CHOMP,.06),(GULP,.07)):
        a=t-h
        if 0<=a<.5: z=max(z,1+am*math.exp(-a*11))
    if z>1.002: im=cv2.warpAffine(im,np.float32([[z,0,W*.5*(1-z)],[0,z,H*.5*(1-z)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    if ('v',H) not in _c: Y,X=np.mgrid[0:H,0:W];_c['v',H]=(1-.26*np.clip(np.hypot((X/W-.5)*1.1,Y/H-.5)/.72,0,1)**2.4)[...,None].astype(np.float32)
    im=(im*_c['v',H]).astype(np.uint8);sm=cv2.resize(im,(W//4,H//4),interpolation=cv2.INTER_AREA);b=cv2.GaussianBlur(cv2.subtract(sm,(225,225,225,0)),(0,0),W/108);im=cv2.add(im,cv2.resize(cv2.convertScaleAbs(b,alpha=.5),(W,H)))
    for a,b,tx,sz,co,yy,rot in TXT:
        if a<=t<b:
            y=1 if a<0 else seg(t,a,a+.2);k=(.4+.6*eo(y)+.22*math.sin(pi*y))*W/1080;al=1 if b>TEND else 1-seg(t,b-.08,b);m=cv2.getRotationMatrix2D((650,260),-rot,k);m[:,2]+=np.array([W*.5-650,H*yy-260]);q=cv2.warpAffine(text(tx,sz,co),m,(W,H),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR);h=int(H*.30);A=q[:h,:,3:]/255*al;im=im.copy();im[:h]=(im[:h]*(1-A)+q[:h,:,:3]*A).astype(np.uint8)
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
