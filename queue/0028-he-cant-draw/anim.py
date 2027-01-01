"""Everything he draws comes alive, and he can't draw. A frog draws a cat, a dog, a knight and a door, and each one is a bigger problem than the last.
The world is a sheet of paper: paint.py makes the crayon puppets, the frog is 3D because that is how he sees himself. Behind the door is the real cat; her kitten drew all of this, the frog too, and its last picture (itself, labelled CAT) is the monster of the first frame."""
import sys,math,subprocess,numpy as np,cv2,ctypes as ct
import models as md,paint as pt
import scene as s
from paint import S,Tm,Rm,Sm,Cam,puppet,zig,along
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,norm
from PIL import Image
FPS=30;pi=math.pi;V3=lambda *a:np.array(a,float);H_=NOFOG|HERO;C_=H_|CAST;FL=H_|NOINK|FLAT|NOSHADOW
c01=lambda x:min(1.,max(0.,x));seg=lambda t,a,b:c01((t-a)/(b-a));io=lambda x:x*x*(3-2*x);eo=lambda x:1-(1-x)**3;ei=lambda x:x**3;mix=lambda a,b,u:a+(b-a)*u
osc=lambda a,w=24,d=8:0. if a<=0 else math.exp(-a*d)*math.sin(a*w)
back=lambda x:1+2.7*(x-1)**3+1.7*(x-1)**2
win=lambda t,a,b,d=.1,e=None:min(io(seg(t,a,a+d)),1-io(seg(t,b-(e or d),b)))
def keys(t,*k):
    if t<=k[0][0]: return np.asarray(k[0][1],float)
    for (a,x),(b,y) in zip(k,k[1:]):
        if t<=b: return np.asarray(x,float)+(np.asarray(y,float)-np.asarray(x,float))*io((t-a)/(b-a))
    return np.asarray(k[-1][1],float)
# ---------------- the clock ----------------
SNAP=.44;SK1=1.36;DR1,DE1=1.50,2.10;POP1=2.18;MEET=2.56;TURN=3.24;GO2=3.78;SK2=4.56;DR2,DE2=4.68,5.20;POP2=5.28;SHING=5.56;SEE=5.90;FLEE=6.22;CLANG=6.56;LOOK=6.66;DR3,DE3=7.00,7.44;TRY=7.54;KNOB=8.02;CLICK=8.24;OPEN=8.34;DARK=8.52;EYE=9.16;PAW=9.90;COVER=10.10;BAM=10.52;WIDE=11.26;IDEA=12.02;DR4,DE4=12.26,12.84;DIVE=12.90;TEND=13.5;NF=405
F0=0.;XD,XK,XO=13.7,26.0,29.0   # where the dog, the knight and the door are drawn
_tn=[0];_c={};LK=[1.]
def setm(name,v,t): s.L.set_mesh(md.ID[name],len(v),v.ctypes.data_as(ct.c_void_p),len(t),t.ctypes.data_as(ct.c_void_p))
def tube(P,r,vc,**f):
    i=_tn[0]%md.NT;_tn[0]+=1;v,t=md.tubemesh(P,r,vc);setm('tube%d'%i,v,t);return I('tube%d'%i,T(),**f)
def bez(a,b,c,n=16): u=np.linspace(0,1,n)[:,None];return a*(1-u)**2+2*b*u*(1-u)+c*u*u
def ap(M,p): return (M@np.r_[p,1.])[:3]
def eye(e,r,gx=0,gy=0,ps=1.,lid=0,lidr=0,lc=(1,1,1),ls=(.7,.8,.66),line=3.2,blink=0):
    line*=LK[0]
    if blink: return [I('ball',e@Sc(r,r*1.1,r*.6),lc,ls,line,H_|NOSHADOW,rim=0)]+[I('blob',e@T(k*r*.17,-r*.25*(1-(k/5)**2),r*.62)@Sc(r*.15,r*.11,r*.12),(.16,.07,.14),(1,1,1),0,FL) for k in range(-5,6)]
    g=e@T(gx*r*.42,gy*r*.42,r*.40)@R(roty(gx*.35)@rotx(-gy*.35));o=[I('ball',e@Sc(r,r*1.10,r*.60),(1,1,1),shade=(.84,.84,.97),line=line,flags=H_|NOSHADOW,rim=0)]
    o+=[I('ball',g@Sc(.52*r*ps,.62*r*ps,.27*r),(.10,.06,.15),(1,1,1),0,FL),I('ball',g@T(-.17*r*ps,.25*r*ps,.25*r)@Sc(.19*r*ps,.21*r*ps,.06*r),line=0,flags=FL),I('ball',g@T(.19*r*ps,-.24*r*ps,.24*r)@Sc(.09*r*ps,.09*r*ps,.05*r),line=0,flags=FL)]
    if lid>0: o.append(I('lid',e@R(rotz(lidr))@T(0,r*1.12*(1-1.5*lid),0)@Sc(r*1.07,r*1.36,r*.74),lc,ls,line*.8,H_|NOSHADOW,rim=0))
    return o
def F(sh,line,rim=.4,**k): return dict(shade=sh,line=line*LK[0],flags=C_,rim=rim,**k)
GS=(.55,.72,.66);FGR=np.array([84,204,74.])/255;RS=(.74,.52,.66)
ARMS=dict(up=((-.92,1.85,.1),(.92,1.85,.1)),down=((-.62,.52,.15),(.62,.52,.2)),tada=((-.95,1.25,.3),(.95,1.5,.3)),face=((-.50,1.02,.58),(.50,1.02,.58)),hug=((-.16,.72,.50),(.20,.80,.54)),draw=((-.55,.60,.1),(.72,1.45,.62)),point=((-1.05,1.25,.25),(.62,.60,.2)),pull=((.10,1.05,.80),(.28,1.20,.82)))
def frog(G,t,arms='down',m='f_line',lean=0,tilt=0,sq=1.,gx=0,gy=0,ps=1.,es=1.,lid=0,blink=0,step=None,cc=(236,38,44),crayon=True,hy=0,hx=0,sweat=0,hat=0,wig=0,legs=1,cang=-.5):
    o=[];B=G@R(rotz(tilt)@rotx(lean))@Sc(1/math.sqrt(sq),sq,1/math.sqrt(sq));o+=[I('fbody',B,**F(GS,4.2))]
    Hd=B@T(0,1.0,0)@R(roty(hy)@rotx(hx))@T(0,-1.0,0);o.append(I('fhead',Hd,**F(GS,4.2)));o.append(I(m,Hd,shade=(.9,.8,.85),line=0,flags=FL))
    for q in(-1,1): o+=eye(Hd@T(q*.34,1.69,.26)@R(roty(q*.16)@rotx(-.08)),.225*es,gx,gy,ps,lid,-q*.22,tuple(FGR),GS,3.2,blink)
    for q in(-1,1): o.append(I('blob',Hd@T(q*.085,1.43,.475)@Sc(.022,.03,.02),(.10,.34,.18),(1,1,1),0,FL))
    o.append(I('beret',Hd@T(.10,1.91+hat,-.02)@R(rotz(-.20+hat*.5)),**F((.72,.5,.6),3.4)))
    a=ARMS[arms] if isinstance(arms,str) else arms
    for i,q in enumerate((-1,1)):
        sh=V3(q*.34,.96,.05);h=V3(*a[i])+V3(wig*.07*math.sin(t*47+i*2),wig*.07*math.sin(t*39+i),0);mi=(sh+h)/2+V3(q*.14,-.16,-.02);P=bez(sh,mi,h);P=np.array([ap(B,p) for p in P]);o.append(tube(P,np.linspace(.085,.062,16)*sc3(G),FGR*255,**F(GS,3.6)))
        hm=B@T(*h)
        if q==1 and crayon:
            o.append(I('ffist',hm,**F(GS,3.4)));cm=hm@R(rotz(cang)@rotx(.15))@T(0,.18,0)@Sc(1.25);o.append(I('crayon',cm,tuple(np.array(cc)/255.),**F((.72,.55,.66),3.2,.3)));o.append(I('wrap',cm,(1,.97,.88),**F((.8,.76,.86),0,.0)))
        else: d=norm(h-mi);o.append(I('fhand',hm@R(rotz(-math.atan2(d[0],d[1]))),**F(GS,3.2)))
    if legs:
        for i,q in enumerate((-1,1)):
            hp=V3(q*.24,.42,0);ft=V3(q*.34,0,.06);fr=0.
            if step is not None: ph=step*2*pi+i*pi;ft=V3(q*.24,.34*max(0,math.sin(ph)),.62*math.cos(ph));fr=.7*max(0,math.sin(ph))-.5*max(0,-math.cos(ph))*max(0,math.sin(ph)+.3)
            k=(hp+ft)/2+V3(q*.20,.06,.16);P=np.array([ap(G@R(rotz(tilt*.3)),p) for p in bez(hp,k,ft+V3(0,.09,0))]);o.append(tube(P,.085*sc3(G),FGR*255*.97,**F(GS,3.6)));o.append(I('ffoot',G@R(rotz(tilt*.3))@T(*ft)@R(roty(q*.35)@rotx(fr)),**F(GS,3.4)))
    if sweat:
        for i,(X,Y,Z) in enumerate(((-.72,1.75,.1),(.74,1.7,.1),(-.55,2.15,0),(.62,2.1,0))): w=(t*2.3+i*.37)%1;o.append(I('ball',Hd@T(X*(1+.45*w),Y+.35*w-.5*w*w,Z)@Sc(.055,.085,.055),(.55,.88,1),(.8,.9,1),2.4*LK[0],H_|NOSHADOW,rim=0,spec=.5))
    return o
sc3=lambda G:abs(np.linalg.det(G[:3,:3]))**(1/3)
# ---------------- crayon creatures ----------------
TMP=(70,8,30)
def jaws(hinge,top,bot,ro,rj):
    a=[(Rm(ro,hinge)@np.r_[p,1.])[:2] for p in top];b=[(Rm(-rj,hinge)@np.r_[p,1.])[:2] for p in bot];return ('poly',np.array([hinge]+a+b[::-1]),TMP)
def cat(op,ph=None,hr=0.,g=(0,0),ton=0.,wag=0.):
    HG=(-1.5,2.75);ro,rj=.34*op,.62*op;N=Rm(hr,(-1.0,2.7));o=[];L=((-2.45,1.75),(-1.85,1.5),(-1.2,1.42),(-.55,1.5),(.25,1.75))
    o.append((S['cattail'],Tm(-2.75,2.75)@Rm(.25*math.sin(wag))))
    for i,(x,y) in enumerate(L): a=.12*(i-2) if ph is None else .75*math.sin(ph*2*pi+i*1.9);o.append((S['catleg%d'%(i%3)],Tm(x,y)@Rm(a)@Sm(1,y/1.5+.0)))
    o.append((S['catbody'],np.eye(3)))
    if op>.03: o.append((jaws(HG,[(-.9,2.95),(0,2.98),(1,2.95),(1.95,3.0)],[(-.9,2.6),(0,2.5),(1,2.5),(1.8,2.55)],ro,rj),N))
    o.append((S['catjaw'],N@Rm(-rj,HG)))
    if ton: o.append((S['tongue'],N@Rm(-rj,HG)@Tm(.1,2.62)@Rm(.1+.12*math.sin(wag*2.3))@Sm(ton)))
    H=N@Rm(ro,HG);o.append((S['cathead'],H));o.append((S['p1'],H@Tm(-.55+g[0]*.26,4.15+g[1]*.26)));o.append((S['p2'],H@Tm(.98+g[0]*.14,4.28+g[1]*.14)));return o
def dog(op,ph=None,hr=0.,g=(0,0),wag=0.,ton=0.):
    HG=(-.3,2.72);ro,rj=.24*op,.55*op;N=Rm(hr,(-.9,2.7));o=[(S['dogtail'],Tm(-4.85,2.8)@Rm(.5*math.sin(wag)))]
    for i,x in enumerate(np.linspace(-4.5,-.7,7)): a=.07*(i-3) if ph is None else .7*math.sin(ph*2*pi+i*1.3);o.append((S['dogleg%d'%(i%3)],Tm(x,1.68)@Rm(a)))
    o.append((S['dogbody'],np.eye(3)))
    if op>.03: o.append((jaws(HG,[(.3,2.95),(1.5,2.95),(2.7,2.95)],[(.3,2.5),(1.5,2.5),(2.5,2.5)],ro,rj),N))
    o.append((S['dogjaw'],N@Rm(-rj,HG)))
    if ton: o.append((S['tongue'],N@Rm(-rj,HG)@Tm(1.5,2.6)@Rm(-.25+.2*math.sin(wag))@Sm(1.25)))
    H=N@Rm(ro,HG);o.append((S['doghead'],H));o.append((S['p3'],H@Tm(-.05+g[0]*.17,4.25+g[1]*.17)));o.append((S['p4'],H@Tm(.72+g[0]*.26,4.45+g[1]*.26)));return o
def knight(ph=None,sa=-.3,see=0.,sword=1,flip=1,bob=0.):
    o=[]
    for i in range(2): a=(.1*(1-2*i)) if ph is None else 1.0*math.sin(ph*2*pi+i*pi);o.append((S['ktleg%d'%i],Tm(-.15+.35*i,1.35)@Rm(a)))
    o.append((S['ktarm'],Tm(.5,2.5+bob)@Rm(-.9 if ph is None else -.2+.9*math.sin(ph*2*pi))@Sm(.72)))
    o.append((S['ktbody'],Tm(0,bob)));B=Tm(-.6,2.5+bob)@Rm(pi+sa)@Sm(1,-1)
    o.append((S['kthead'],Tm(0,bob)@Rm(.0,(0,3))));r=1+see*.9
    for x,k in((-.40,'p3'),(.15,'p3')):
        if see>0: o.append((_eyew(),Tm(x,3.72+bob)@Sm(r*.9)))
        o.append((S[k],Tm(x-.06,3.72+bob)@Sm(1.0 if not see else .8)))
    if sword: o.append((S['sword'],B@Tm(1.72,0)@Rm(.0)))
    o.append((S['ktarm'],B));return o
def _eyew():
    if 'ew' not in S: q=pt.Sp(-.35,-.35,.35,.35,seed=7);pt.eyeb(q,0,0,.24,seed=2);S['ew']=q.done(.0)
    return S['ew']
CB=(-3.6,0.,2.6,6.3)
# ---------------- camera ----------------
def cam(t):
    k=[(0,(.05,3.2,6.)),(SNAP-.08,(.1,3.1,5.8)),(SNAP+.10,(1.0,3.2,6.4)),(.95,(5.0,3.4,6.9)),(SK1,(9.2,3.2,6.6)),(DR1+.12,(11.7,4.1,8.6)),(DE1,(11.9,4.1,8.8)),(MEET,(10.0,3.8,7.8)),(TURN-.02,(9.75,3.6,7.3)),(TURN+.10,(9.6,2.9,5.9)),(GO2,(9.7,2.8,5.6)),(GO2+.16,(12.2,3.7,7.6)),(SK2-.1,(21.2,3.6,7.3)),(DR2+.1,(24.2,3.9,7.8)),(POP2+.1,(24.4,3.9,7.7)),(SEE-.05,(24.4,3.9,7.4)),(SEE+.12,(23.0,4.1,8.6)),(FLEE,(23.2,4.1,8.4)),(CLANG,(24.4,3.2,6.6)),(LOOK+.12,(24.0,2.0,4.4)),(DR3-.02,(24.1,2.0,4.3)),(DR3+.14,(27.0,3.3,6.6)),(DE3,(27.1,3.3,6.6)),(TRY+.12,(27.1,2.6,5.2)),(KNOB,(27.1,2.5,4.9)),(CLICK,(27.1,2.6,5.1)),(OPEN+.14,(26.8,3.1,6.2)),(EYE-.04,(27.0,2.8,5.3)),(EYE+.10,(27.1,2.9,5.8)),(PAW,(27.1,2.7,5.4)),(COVER,(27.1,2.6,5.2))]
    return keys(t,*k)
HITS=[(SNAP,26),(POP1,16),(TURN+.02,34),(POP2,16),(CLANG,10),(CLICK,7),(EYE,40),(PAW+.08,24),(BAM,34)]
def shk(t):
    x=y=0.
    for h,a in HITS:
        d=t-h
        if 0<=d<.5: e=a*math.exp(-d*9);x+=e*math.sin(d*83+h);y+=e*math.cos(d*71+h*2)
    if t<SNAP: k=9*(1-.0*t)*seg(t,.02,.1);x+=k*math.sin(t*97);y+=k*math.cos(t*81)
    return x,y
# ---------------- the frog in the picture: x, y, yaw and pose ----------------
def tip(t):
    for a,b,x,y,P in DRAWS:
        if a<=t<=b: return along(P,seg(t,a,b))[-1]
dogbox=(XD-3.3,.2,XD+2.3,5.4);ktbox=(XK-2.3,.1,XK+1.5,5.6);dobox=(XO-3.1,.1,XO+.7,4.5)
zl=lambda b,n:zig((b[2],b[1],b[0],b[3]),n)   # starts on the left, where he stands
DRAWS=[(DR1,DE1,0,0,zl(dogbox,6)),(DR2,DE2,0,0,zl(ktbox,6)),(DR3,DE3,0,0,zl(dobox,6))]
def actor(t):
    """returns x,y,yaw,kwargs"""
    run=lambda a,b,x0,x1,e=io:mix(x0,x1,e(seg(t,a,b)))
    if t<SNAP-.10: return 0,0,.15+.03*math.sin(t*60),dict(arms='up',m='f_scr',ps=.62,es=1.14,gy=.5,wig=1,sweat=1,sq=1+.03*math.sin(t*50),hat=.05)
    if t<SNAP+.16: u=seg(t,SNAP-.10,SNAP+.16);return mix(0,2.1,u),1.3*math.sin(u*pi),1.1,dict(arms='up',m='f_scr',ps=.6,es=1.15,tilt=-.5*u+.2,sq=1.15,gx=-.5,step=.2,hat=.1)
    if t<SK1:
        x=mix(2.1,9.2,seg(t,SNAP+.16,SK1)**.92);return x,.16*abs(math.sin(t*4.6*2*pi/2)),1.15,dict(arms=((-.8,1.5,.5*math.sin(t*29)),(.8,1.5,-.5*math.sin(t*29))),m='f_scr',ps=.7,es=1.1,step=t*4.6,lean=.25,gx=-.6 if .7<t<1.0 else .2,hy=-.8*win(t,.66,1.06,.08),sweat=1)
    if t<DR1: u=seg(t,SK1,DR1);return 9.2+.5*eo(u),0,1.15,dict(arms='draw',m='f_teeth',lean=-.35*(1-u),sq=.9,gx=.5,cc=pt.BLU,step=.0)
    for (a,b,_,_,P),c in zip(DRAWS,(pt.BLU,pt.PUR,pt.BRO)):
        if a<=t<b: q=tip(t);return q[0]-.75,max(0,q[1]-1.5),.9,dict(arms='draw',m='f_teeth',cc=c,lean=.1,sq=1.05,gx=.6,step=t*7,wig=1,crayon=True)
    if t<MEET:   # proud of his dog
        a=t-DE1;x=mix(10.2,9.55,io(seg(t,DE1,DE1+.16)));return x,.5*max(0,math.sin(seg(t,DE1,DE1+.2)*pi)),-.35,dict(arms='point' if t>POP1 else 'down',m='f_joy',cc=pt.BLU,gx=-.5,sq=1+.10*osc(t-POP1,28,8),tilt=.06*math.sin(t*16))
    if t<TURN:
        g=-1 if t<2.78 else 1 if t<3.0 else 0;return 9.55,0,0,dict(arms='down',m='f_line' if t<3.0 else 'f_sad',cc=pt.BLU,gx=g*.9,gy=.45,hy=g*.35,ps=.9,blink=3.06<t<3.13)
    if t<GO2: return 9.55,0,.0+.05*math.sin(t*70),dict(arms='up',m='f_scr',cc=pt.BLU,ps=.5,es=1.2,gy=.3,wig=1,sweat=1,sq=mix(1.25,.9,eo(seg(t,TURN,TURN+.15))),hat=.22*math.exp(-(t-TURN)*7))
    if t<SK2: x=mix(9.55,22.0,seg(t,GO2,SK2)**1.05);return x,.16*abs(math.sin(t*4.8*pi)),1.15,dict(arms=((-.8,1.5,.5*math.sin(t*30)),(.8,1.5,-.5*math.sin(t*30))),m='f_scr',cc=pt.BLU,ps=.7,es=1.1,step=t*4.8,lean=.3,sweat=1)
    if t<DR2: return 22.0+.3*seg(t,SK2,DR2),0,1.15,dict(arms='draw',m='f_teeth',cc=pt.PUR,lean=-.3,sq=.92,gx=.5)
    if t<SEE: x=mix(24.6,22.9,io(seg(t,DE2,DE2+.18)));return x,.6*math.sin(seg(t,DE2,DE2+.2)*pi),.35,dict(arms='hug' if t>SHING-.1 else 'tada',m='f_joy',cc=pt.PUR,gx=.7,gy=.6,blink=t>SHING+.08,tilt=.05*math.sin(t*14),crayon=True)
    if t<FLEE: return 22.9,0,-.3,dict(arms='hug',m='f_joy',cc=pt.PUR,gx=-.6,gy=.3,tilt=-.03)
    if t<LOOK: u=seg(t,FLEE,CLANG);return 22.9+.9*io(u),0,mix(-.3,1.0,io(seg(t,FLEE,FLEE+.12))),dict(arms='down',m='f_oh',cc=pt.PUR,gx=.6,gy=.2,ps=.8,es=1.08,tilt=-.3*math.sin(u*pi))
    if t<DR3: return 23.8,0,mix(1.,0,io(seg(t,LOOK,LOOK+.08))),dict(arms='down',m='f_line',cc=pt.BRO,lid=.50,ps=.85,blink=LOOK+.17<t<LOOK+.24)
    if t<KNOB:   # no handle
        k=seg(t,DE3,TRY);x=mix(26.9,26.15,io(k));pu=t>TRY;look=t>TRY+.26;return x,0,(.95 if not look else .25),dict(arms=((.25+.03*math.sin(t*60),1.35,.75),(.45,1.15+.10*math.sin(t*44)*(not look),.8)) if pu else 'down',m='f_teeth' if not look else 'f_sad',cc=pt.BRO,gx=.3 if not look else 0,ps=1 if not look else .8,sweat=1,crayon=True,lid=0 if not look else .18)
    if t<CLICK: return 26.15,0,.95,dict(arms=((-.5,.6,.2),(.74,1.55+.10*math.sin(t*70),.72+.05*math.sin(t*50))),m='f_teeth',cc=pt.YEL,gx=.5,wig=.5,sweat=1,cang=-1.1)
    if t<EYE:
        u=io(seg(t,OPEN,OPEN+.16));return mix(26.15,25.25,u),.25*math.sin(u*pi),mix(.95,1.05,u),dict(arms='hug',m='f_joy' if t<DARK+.10 else 'f_line' if t<DARK+.36 else 'f_sad',cc=pt.YEL,gx=.5,gy=.35,ps=.9 if t<DARK+.3 else .7,tilt=.0,hy=.0 if t<DARK+.3 else -.25,sweat=t>DARK+.3)
    u=t-EYE;return 25.25-.25*eo(seg(t,EYE,EYE+.12)),.5*math.sin(seg(t,EYE,EYE+.2)*pi),mix(1.05,.1,io(seg(t,EYE+.10,EYE+.2)))+.05*math.sin(t*80),dict(arms='up',m='f_scr',cc=pt.YEL,ps=.45,es=1.22,wig=1,sweat=1,sq=mix(1.3,.95,eo(seg(t,EYE,EYE+.14))),hat=.3*math.exp(-u*6),gy=.2)
# ---------------- what is on the paper ----------------
def paper(c,t,W,H):
    if 'bg' not in _c: _c['bg']=pt.backdrop();_c['bg2']=cv2.resize(_c['bg'],None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)
    k=1 if c.p>pt.BU*.7 else 2;b=_c['bg'] if k==1 else _c['bg2'];K=c.m@np.array([[k/pt.BU,0,pt.BX0],[0,-k/pt.BU,pt.BY1],[0,0,1.]]);return cv2.warpAffine(b,K[:2],(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
def boil(im,t,k=1.):
    n=int(t*10+1e-6)%6;H,W=im.shape[:2];key=('b',n,W)
    if key not in _c: g=np.random.default_rng(n+5);Y,X=np.mgrid[0:H,0:W].astype(np.float32);q=[cv2.resize(g.standard_normal((34,20)).astype(np.float32),(W,H),interpolation=cv2.INTER_CUBIC)*W/1080*1.9*k for _ in(0,1)];_c[key]=(X+q[0],Y+q[1])
    return cv2.remap(im,*_c[key],cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def cast3d(ins,c,W,H,pitch=.0,yaw=0.,line=1.):
    """3D things over a 2D camera. gives color and cover"""
    FOV=.42;h=c.w*H/W;f=s.cam_frame([0,0,0],h/2/math.tan(FOV/2),pitch,yaw,FOV,46,ext=max(4.2,h*.5),light=(-.45,.86,.72),roll=c.roll);f.R=1e-4;f.cx=c.m[0]@np.r_[c.x,c.y,1.];f.cy=c.m[1]@np.r_[c.x,c.y,1.];C=T(-c.x,-c.y,0);o=[];seen=set()
    for i in ins:
        i=i.copy();m=np.eye(4);m[:3]=np.array(i['m']).reshape(3,4);i['m']=(C@m)[:3].ravel();o.append(i)
    im,he=s.render(f,o);a=he.astype(np.float32)/255;e=(he>0)&(he<255);im=np.where(e[...,None],cv2.erode(im,np.ones((3,3),np.uint8)),im);return im.astype(np.float32),a
def over(img,im,a,c,sh=.30,d=.12):
    if sh:
        f=.25;q=cv2.resize(a,None,fx=f,fy=f,interpolation=cv2.INTER_AREA);z=d*c.p*f;q=cv2.warpAffine(q,np.float32([[1,0,z],[0,1,z*.9]]),(q.shape[1],q.shape[0]));q=cv2.GaussianBlur(q,(0,0),max(.6,z*.5));img*=1-cv2.resize(q,(img.shape[1],img.shape[0]))[...,None]*sh*np.array([.9,1.,.72],np.float32)
    k=a[...,None];return img*(1-k)+im*k
def lk(w): LK[0]=min(1.25,max(.42,(4.6/w)**.75))
def eyebehind(t,c,W,H):   # the real one
    u=t-EYE;cx,cy=XO-1.2,2.2;o=[I('ball',T(cx,cy,-6)@Sc(6.5,7,1.5),(.93,.24,.2),RS,0,H_|NOSHADOW,rim=0)];op=back(seg(t,EYE,EYE+.13)) if u>=0 else 0;r=1.28;gx=-.42*io(seg(t,EYE+.2,EYE+.32))+.03*math.sin(t*50);gy=-.30*io(seg(t,EYE+.2,EYE+.32));E=T(cx,cy,-3)
    o.append(I('ball',E@Sc(r,r*1.18,.7),(.80,.95,.30),(.74,.82,.6),5*LK[0],H_|NOSHADOW,rim=0));g=E@T(gx*r*.6,gy*r*.6,.45);k=mix(.60,.20,eo(seg(t,EYE+.12,EYE+.34)));o+=[I('ball',g@Sc(r*.80,r*.86,.33),(.35,.80,.28),(1,1,1),0,FL),I('ball',g@T(0,0,.12)@Sc(r*k*.8,r*.80,.33),(.07,.03,.08),(1,1,1),0,FL),I('ball',g@T(-.3*r,.4*r,.40)@Sc(.20*r,.22*r,.1),line=0,flags=FL),I('ball',g@T(.28*r,-.36*r,.40)@Sc(.10*r,.10*r,.1),line=0,flags=FL)]
    for q in(1,-1) if u<.10 else (): o.append(I('lid',E@R(rotz(0 if q>0 else pi))@T(0,r*(1.30*op-.02) if q>0 else r*(1.12*op-.02),0)@Sc(r*1.25,r*1.5,.95),(.90,.20,.18),RS,4*LK[0]*(op<.97),H_|NOSHADOW,rim=0))
    im,a=cast3d(o,c,W,H);return im*(1-io(1-seg(t,EYE-.02,EYE+.06)))
def inner(t,c,W,H,alive=1.,flat=None,blur=(0,0)):
    """the picture on the paper. flat: the kid's view, a number that says how much of the red cat is drawn"""
    img=paper(c,t,W,H)
    if blur[0]>2:
        n=int(min(blur[0],W*.12))|1;img=cv2.blur(img,(n,1))
    lk(c.w);BB=dict(edge=1.)
    if flat is not None:
        puppet(img,[(S['FROG'],Tm(-2.55,3.05))],c,edge=0) if flat<=0 else None
        if flat>0: k=io(seg(flat,.0,.25));puppet(img,[(S['FROG'],Tm(-2.55,3.05)@Sm(1))],c,edge=0) if k<.5 else None
        if flat>0: puppet(img,cat(1.,None,0,(.0,-.9),.9),c,M=Tm(-.1,.0)@Sm(1.05),reveal=(zig(CB,9)*1.05+(-.1,0),min(1,flat/.85),1.1) if flat<.85 else None,edge=io(seg(flat,.85,1)) if flat>=.85 else 0);(puppet(img,[(S['CAT'],Tm(-2.72,6.72))],c,edge=1) if flat>.85 else None)
        if alive<1: puppet(img,[(S['crayon2'],Tm(1.05,1.35)@Rm(-.5)@Sm(.8)),(S['frog'],np.eye(3))],c,edge=0)
        img=boil(img,t)
        if alive>0: x,y,yw,kw=actor(0);im,a=cast3d(frog(T(x,y,1.2)@R(roty(yw)),0,**kw),c,W,H);img=over(img,im,a*alive,c,.30*alive)
        return img
    # words on the wall
    for n,a,x,y in(('DOG',DE1,9.0,5.55),('KNIGHT',DE2,22.1,6.1),('DOOR',DE3,25.5,4.65)):
        fa=max(0,t-FLEE-.16) if n=='KNIGHT' else 0;k=back(seg(t,a-.02,a+.12))
        if t>a-.02 and fa<1: puppet(img,[(S[n],Tm(x,y-24*fa*fa)@Rm(-.9*fa,(0,.5))@Sm(max(.05,k),c=(1.3,.5)))],c)
    # the door, and what is behind it
    if t>=DR3:
        o=seg(t,OPEN,OPEN+.16);an=2.05*back(o) if o>0 else 0;M=Tm(XO,0);kn=(XO-2.05,2.0)
        if o>0:
            P=np.array([c.pt(q) for q in((XO-2.42,.03),(XO-2.5,4.2),(XO+.04,4.28),(XO+.06,0))]);m=np.zeros((H,W),np.uint8);cv2.fillPoly(m,[np.int32(P*16)],255,cv2.LINE_AA,4);m=(m.astype(np.float32)/255)[...,None];hole=np.zeros_like(img)+np.array([20,8,24],np.float32)
            if t>EYE-.02: hole=np.maximum(eyebehind(t,c,W,H),hole)
            elif t>DARK+.25: # something breathes in there
                pass
            g=cv2.GaussianBlur(1-m[...,0],(0,0),max(1,.16*c.p*.25*4/2))[...,None];hole=hole*(1-.75*np.clip(g*1.3,0,1));img=img*(1-m)+hole*m;puppet(img,[(S['frame'],M)],c,edge=0)
            puppet(img,[(S['door'],M@Sm(math.cos(an),1)),(S['knob'],M@Sm(math.cos(an),1)@Tm(-2.05,2.0))],c,lift=.2)
        else:
            rv=(DRAWS[2][4],seg(t,DR3,DE3),1.4) if t<DE3 else None;ji=.03*math.sin(t*60)*win(t,TRY,TRY+.28,.03);pp=[(S['frame'],M),(S['door'],M@Tm(ji,0))]
            if t>KNOB+.04: pp.append((S['knob'],M@Tm(-2.05,2.0)@Sm(back(seg(t,KNOB+.04,KNOB+.16)))@Rm(-2.*io(seg(t,CLICK-.04,CLICK+.06)))))
            puppet(img,pp,c,reveal=rv,edge=seg(t,DE3,DE3+.08),lift=.07)
    # the dog
    if DR1<=t<SEE+4:
        op,g,hr,x,y,fl,ph,wg=.0,(.2,-.2),0,XD,0,-1,None,t*20
        if t<DE1: pass
        elif t<MEET: u=t-POP1;op=.75*max(0,math.sin(u*26))*(u>0)*(t<2.5);y=.55*math.sin(seg(t,POP1,POP1+.2)*pi);g=(.8,.1)
        elif t<TURN: op=0;g=(.9,.0) if t<3.1 else (.7,-.8);x=XD-.25*io(seg(t,MEET,MEET+.2));hr=.05*math.sin(t*6)
        elif t<GO2: k=eo(seg(t,TURN,TURN+.10));op=k;hr=-.42*k;x=XD-.25-.9*k;g=(.8,-.9);y=.06*math.sin(t*60)
        elif t<SK2+.2: fl=1;ph=t*3.3;x=mix(XD-1.,18.2,seg(t,GO2+.1,SK2+.2));op=.7+.3*math.sin(t*19);y=.25*abs(math.sin(t*13))
        else:
            fl=1;x=keys(t,(SK2+.2,16.0),(SEE,16.5),(SEE+.14,19.4),(LOOK,20.1),(DE3,21.5),(OPEN,22.9),(DARK+.10,23.0),(DARK+.42,19.0))[()];op=.8+.2*math.sin(t*17);g=(.8,-.5);y=.10*abs(math.sin(t*11));ph=t*1.4 if t<DARK else None
            if t>DARK+.06: op=0;g=(1,0);y=0;x+=.04*math.sin(t*75);ph=t*5 if DARK+.14<t<DARK+.4 else None
        if t<DE1: puppet(img,dog(0,None,0,(.2,-.2)),c,M=Tm(x,0)@Sm(-1.08,1.08),reveal=(DRAWS[0][4],seg(t,DR1,DE1),1.5))
        elif c.x-x<14: puppet(img,dog(op,ph,hr,g,wg,1. if op>.3 else 0),c,M=Tm(x,y)@Sm(1.08*fl*(1+.10*osc(t-POP1,30,7)),1.08*(1-.14*osc(t-POP1,30,7))),edge=seg(t,DE1,POP1),lift=.05+.1*seg(t,DE1,POP1))
    # the cat
    op,g,hr,x,y,ph,ton=1.,(0,-.9),0,-.1,0,None,.9;sc=1.05
    if t<SNAP: op=1+.05*math.sin(t*55)*seg(t,0,.1)-.0;hr=.02*math.sin(t*43)*seg(t,0,.1);op=mix(op,1.18,io(seg(t,.16,.32)))*(1-ei(seg(t,.34,SNAP)));hr-=.10*seg(t,.34,SNAP)
    elif t<MEET: x=keys(t,(SNAP,-.1),(SNAP+.14,.2),(SK1,5.2),(2.34,5.9),(MEET,6.5))[()];op=.0 if t<SNAP+.12 else .6+.4*math.sin(t*19);ph=t*2.7 if SNAP+.1<t<2.4 else None;y=.3*abs(math.sin(t*12)) if ph else 0;g=(.7,-.5);op*=1-seg(t,2.4,MEET);g=(.8,.1) if t>2.3 else g
    elif t<TURN: x=6.5;op=0;g=(.9,0) if t<3.1 else (.6,-.9);ton=0;hr=-.04*math.sin(t*6)
    elif t<GO2: k=eo(seg(t,TURN,TURN+.10));op=k*1.05;hr=-.34*k;x=6.5+.75*k;g=(.8,-.9);y=.06*math.cos(t*60)
    elif t<SK2+.2: x=mix(7.2,15.2,seg(t,GO2+.1,SK2+.2));ph=t*2.9;op=.65+.35*math.sin(t*21+1);y=.3*abs(math.sin(t*12));g=(.7,-.5)
    else:
        x=keys(t,(SK2+.2,15.),(SEE,16.5),(SEE+.16,20.3),(LOOK,20.3),(DE3,21.6),(OPEN,23.2),(DARK+.10,23.4),(DARK+.42,18.6))[()];op=.75+.25*math.sin(t*15+1);y=.1*abs(math.cos(t*11));g=(.8,-.5);ph=t*1.6 if t<DARK else None
        if t>DARK+.06: op=0;ton=0;g=(1,0);y=0;x+=.04*math.sin(t*80);ph=t*5 if DARK+.14<t<DARK+.4 else None
    if c.x-x<12: puppet(img,cat(max(0,op),ph,hr,g,ton if op>.3 else 0,t*17 if t>.05 else 0),c,M=Tm(x,y)@Sm(sc),lift=.10)
    if t<3: puppet(img,[(S['CAT'],Tm(-2.72,6.72)@Rm(.03*math.sin(t*50)*(t<SNAP)))],c)
    # the knight
    if DR2<=t<CLANG+.5:
        M=Tm(XK,0)
        if t<DE2: puppet(img,knight(),c,M=M,reveal=(DRAWS[1][4],seg(t,DR2,DE2),1.5))
        elif t<FLEE: see=back(seg(t,SEE+.14,SEE+.22)) if t>SEE+.14 else 0;sa=mix(-.3,-1.15,back(seg(t,POP2+.1,SHING)));q=osc(t-POP2,30,7);puppet(img,knight(None,sa+(.05*math.sin(t*70) if see else 0),see,1,1,.04*math.sin(t*9)+(.03*math.sin(t*90) if see else 0)),c,M=M@Tm(0,.5*math.sin(seg(t,DE2,DE2+.18)*pi))@Sm(1+.12*q,1-.15*q),edge=seg(t,DE2,POP2))
        else:
            x=XK+9*ei(seg(t,FLEE+.04,FLEE+.46))**.8;puppet(img,knight(t*6,.2,1,0),c,M=Tm(x,.2*abs(math.sin(t*30)))@Sm(-1,1))
            if t<OPEN: u=seg(t,FLEE,CLANG);b=t-CLANG;puppet(img,[(S['sword'],Tm(XK-2.2+.5*u,mix(4.,.25,u*u)+(0 if b<0 else .3*abs(math.sin(b*20))*math.exp(-b*9)))@Rm(-.4-1.25*u-2*pi*u*.0))],c)
    return boil(img,t)
def layer(t,c,W,H):
    """frog with motion blur while he scribbles"""
    dr=[a for a,b,*_ in DRAWS if a<=t<b];x,y,yw,kw=actor(t);im,a=cast3d(frog(T(x,y,1.2)@R(roty(yw)),t,**kw),c,W,H)
    if dr:   # he leaves a smear behind
        for k in(1,2,3):
            tt=max(t-k*.011,dr[0]);x,y,yw,kw=actor(tt);i2,a2=cast3d(frog(T(x,y,1.2)@R(roty(yw)),t,**kw),c,W,H);a2=a2*(.42-.10*k);n=a+a2*(1-a);im=(im*a[...,None]+i2*(a2*(1-a))[...,None])/np.maximum(n,1e-3)[...,None];a=n
    return im,a
def bang(im,c,r,a,seed,col=((255,226,40),(255,255,255))):
    k=seg(a,0,.05)*(1+.35*a*8);g=np.random.default_rng(seed)
    for z,co in((1.1,(44,30,52)),(1.,col[0]),(.58,col[1])): n=11;P=[(c[0]+r*k*z*(1 if i%2==0 else .58)*g.uniform(.9,1.1)*math.cos(i*pi/n+seed),c[1]+r*k*z*(1 if i%2==0 else .58)*math.sin(i*pi/n+seed)) for i in range(2*n)];cv2.fillPoly(im,[np.int32(np.array(P)*16)],co,cv2.LINE_AA,4)
def puffs(im,c,t):   # crayon dust
    L=[(SK1,9.6,.1,1),(SK2,22.2,.1,1),(GO2,9.5,.1,-1),(FLEE+.06,XK,.1,-1)]
    for a,b,_,_,P in DRAWS: L+=[(a+.07*i,*along(P,seg(a+.07*i,a,b))[-1],0) for i in range(int((b-a)/.07))]
    for i,(h,x,y,d) in enumerate(L):
        u=(t-h)/.34
        if not 0<=u<1: continue
        g=np.random.default_rng(i)
        for k in range(6):
            a=g.uniform(0,2*pi);v=g.uniform(.4,1.3);p=c.pt((x+d*.3*k*eo(u)*.5+v*eo(u)*math.cos(a),y+.25+v*.7*eo(u)*abs(math.sin(a))));r=c.p*g.uniform(.06,.17)*(1-u);cv2.circle(im,tuple(np.int32(p*16)),max(1,int(r*16)),(250,246,236) if d else [(36,104,232),(140,58,206),(214,120,40)][0 if h<3 else 1 if h<6 else 2],-1,cv2.LINE_AA,4)
def pageframe(t,W,H):
    x,y,w=cam(t);a,b=cam(t-1/60),cam(t+1/60);vx=abs(b[0]-a[0])/w*W*.55;c=Cam(x,y,w,.035*math.sin(t*3.1)*(t>.3)*(1-seg(t,.3,.6) if t<.6 else 1)+.06*win(t,TURN,GO2,.06)*math.sin(t*9),W,H,shk(t));img=inner(t,c,W,H,blur=(vx,0));im,a=layer(t,c,W,H);img=over(img,im,a,c)
    img=np.ascontiguousarray(np.clip(img,0,255).astype(np.uint8));puffs(img,c,t)
    if 0<=t-SNAP<.09: bang(img,c.pt((.9,2.6)),W*.17,t-SNAP,3)
    if 0<=t-SHING<.16: P=c.pt((XK-2.2,5.1));k=W*.16*math.sin(seg(t,SHING,SHING+.16)*pi);[cv2.fillConvexPoly(img,np.int32([(P+np.array([-d[1],d[0]])*k*.10)*16,(P+d*k)*16,(P-np.array([-d[1],d[0]])*k*.10)*16]),(255,236,90),cv2.LINE_AA,4) for d in [np.array([math.cos(q*pi/2+.3),math.sin(q*pi/2+.3)]) for q in range(4)]]
    if 0<=t-CLANG<.08: bang(img,c.pt((XK-1.5,.3)),W*.09,t-CLANG,5)
    if 0<=t-CLICK<.10: P=c.pt((XO-2.05,2.));[cv2.line(img,tuple(np.int32((P+W*.05*np.array([math.cos(q),math.sin(q)]))*16)),tuple(np.int32((P+W*.09*np.array([math.cos(q),math.sin(q)]))*16)),(44,34,52),max(3,int(W*.010)),cv2.LINE_AA,4) for q in np.arange(8)*pi/4]
    if t>PAW-.0:   # her paw comes out of the picture
        u=seg(t,PAW,COVER);k=mix(.5,17.,min(1,u/.8)**2.2);p=mix(np.array([XO-1.2,2.2]),np.array([27.1,2.2]),io(min(1,u/.8)));G=T(p[0],p[1],.5)@R(rotz(.25*(1-u)))@Sc(k,k,k*.3);o=[I('cpaw',G,**F((.84,.70,.72),5,.2)),I('pad',G,**F((.8,.6,.7),3,.1)),*([tube([(XO-1.2,1.,-2.),(mix(XO-1.2,p[0],.5),p[1]-.3*k,-.3),(p[0],p[1]-.1*k,.3)],.24*k,(238,62,52),**F(RS,5))] if u<.5 else [])];im,a=cast3d(o,c,W,H);img=np.ascontiguousarray(np.clip(over(img.astype(np.float32),im,a,c,.35,.3),0,255).astype(np.uint8))
    return img
# ---------------- the kitchen. Unit: the paper is 3 wide, its centre is the origin ----------------
PW,PH=3.,3*16/9;KU=170;KX0,KX1,KY0,KY1=-6.5,6.5,-12.,7.
def kitchen():
    if 'k' in _c: return _c['k']
    w=int((KX1-KX0)*KU);h=int((KY1-KY0)*KU);im=np.zeros((h,w,3),np.uint8);im[:]=(255,196,72);p=lambda x,y:(int((x-KX0)*KU*16),int((KY1-y)*KU*16))
    for i in range(-8,9): cv2.line(im,p(i*1.1,KY1),p(i*1.1,KY0),(246,178,52),int(.05*KU),cv2.LINE_AA,4)
    for j in range(-12,9): cv2.line(im,p(KX0,j*1.1),p(KX1,j*1.1),(246,178,52),int(.05*KU),cv2.LINE_AA,4)
    def rr(x0,y0,x1,y1,r,c):
        P=[];
        for cx,cy,a in((x1-r,y1-r,0),(x0+r,y1-r,pi/2),(x0+r,y0+r,pi),(x1-r,y0+r,1.5*pi)): P+=[p(cx+r*math.cos(a+u),cy+r*math.sin(a+u)) for u in np.linspace(0,pi/2,14)]
        cv2.fillPoly(im,[np.int32(P)],c,cv2.LINE_AA,4)
    INK=(36,44,66);rr(-3.45,-12.5,3.55,5.0,.7,INK);rr(-3.37,-12.5,3.47,4.92,.64,(70,182,186));rr(-3.37,-12.5,3.18,4.92,.64,(112,220,212));rr(-3.15,-12.5,2.7,4.72,.5,(128,232,222))
    for x in np.linspace(-.0,.0,1): cv2.fillPoly(im,[np.int32([p(-3.1,2.2),p(-3.1,.9),p(-.4,4.7),p(.9,4.7)])],(160,242,232),cv2.LINE_AA,4)
    rr(-2.98,-2.2,-2.52,1.6,.22,INK);rr(-2.91,-2.13,-2.59,1.53,.16,(236,240,246));rr(-2.91,-2.13,-2.74,1.53,.08,(255,255,255))
    def mag(x,y,r,c): cv2.circle(im,p(x+.05,y-.07),int(r*KU*16),(70,170,172),-1,cv2.LINE_AA,4);cv2.circle(im,p(x,y),int(r*KU*16),INK,-1,cv2.LINE_AA,4);cv2.circle(im,p(x,y),int((r-.05)*KU*16),c,-1,cv2.LINE_AA,4);cv2.circle(im,p(x-.3*r,y+.35*r),int(r*.24*KU*16),(255,255,255),-1,cv2.LINE_AA,4)
    mag(2.45,3.6,.24,(255,110,150));mag(2.75,2.7,.2,(120,90,240));mag(-2.3,3.5,.26,(255,214,50));mag(2.3,-.6,.22,(255,140,40));mag(2.6,1.2,.2,(90,200,80));mag(-2.1,-3.4,.22,(90,120,250))
    _c['k']=im;return im
def kcam(t): return keys(t,(COVER,(0,.3,3.3)),(BAM-.03,(0,.25,3.75)),(WIDE,(0,.1,3.5)),(WIDE+.26,(.05,-1.25,6.7)),(IDEA,(.0,-1.2,6.5)),(DR4+.1,(-.1,-.75,5.8)),(DIVE,(-.05,-.4,5.2)),(TEND,(0,0,PW)))
def realcat(G,t,m='c_joy',gx=0,gy=0,hr=0,hy=0,hx=0,blink=0,lash=0,es=1.,arms=None,sq=1.,lid=0,tail=1,ps=1.25):
    o=[];B=G@Sc(1/math.sqrt(sq),sq,1/math.sqrt(sq));o.append(I('cbody',B,**F(RS,4.6)));Hd=B@T(0,2.45,.10)@R(roty(hy)@rotx(hx)@rotz(hr));o.append(I('chead',Hd,**F(RS,4.6)))
    if m: o.append(I(m,Hd,shade=(.9,.8,.85),line=0,flags=FL))
    o.append(I('cnose',Hd@T(0,-.17,.90),**F((.8,.6,.7),2.6)))
    if not lash: o.append(I('tooth',Hd@T(-.13,-.45,.90)@Sc(1.25),**F((.84,.84,.95),2.4)))
    for q in(-1,1):
        o+=eye(Hd@T(q*.41,.13,.68)@R(roty(q*.36)@rotx(-.1)),.285*es,gx,gy,ps,lid,-q*.2,(.93,.24,.2),RS,3.4,blink)
        if lash:
            for k in(0,1,2): a=.5+k*.45;P=[V3(q*.41+q*.27*math.cos(a),.13+.30*math.sin(a),.80),V3(q*.41+q*.44*math.cos(a*.85),.15+.46*math.sin(a*.9),.84)];o.append(tube(np.array([ap(Hd,z) for z in(P[0],(P[0]+P[1])/2+V3(0,-.02,0),P[1])]),np.array([.03,.024,.008])*sc3(G),(50,16,40),shade=(1,1,1),line=0,flags=FL))
        for k in(-1,0,1): P=[V3(q*.78,-.28+k*.07,.62),V3(q*1.15,-.26+k*.13,.60),V3(q*1.48,-.30+k*.22,.5)];o.append(tube(np.array([ap(Hd,z) for z in P]),np.array([.018,.016,.006])*sc3(G),(120,20,40),shade=(1,1,1),line=0,flags=FL))
    for i,q in enumerate((-1,1)):
        h=V3(*(arms[i] if arms else (q*.55,.9,.75)));sh=V3(q*.5,1.45,.2);P=bez(sh,(sh+h)/2+V3(q*.28,-.15,.05),h);o.append(tube(np.array([ap(B,z) for z in P]),.17*sc3(G),(238,62,52),**F(RS,4.2)));o.append(I('cpaw',B@T(*h)@Sc(.72),**F((.84,.70,.72),3.8,.3)))
    return o
def quad(img,tex,Q,c,sh=.4,d=.07,curl=0.):
    H,W=img.shape[:2];h,w=tex.shape[:2];K=cv2.getPerspectiveTransform(np.float32([(0,0),(w,0),(w,h),(0,h)]),np.float32(Q));m=cv2.warpPerspective(np.full((h,w),255,np.uint8),K,(W,H),flags=cv2.INTER_LINEAR).astype(np.float32)/255;f=.25;q=cv2.resize(m,None,fx=f,fy=f,interpolation=cv2.INTER_AREA);z=d*c.p*f;q=cv2.GaussianBlur(cv2.warpAffine(q,np.float32([[1,0,z],[0,1,z]]),(q.shape[1],q.shape[0])),(0,0),max(.6,z*.5));img*=1-cv2.resize(q,(W,H))[...,None]*sh*np.array([.95,.8,.7],np.float32);t=cv2.warpPerspective(tex,K,(W,H),flags=cv2.INTER_AREA if 0 else cv2.INTER_LINEAR);m=m[...,None];return img*(1-m)+t*m
def outer(t,W,H):
    x,y,w=kcam(t);c=Cam(x,y,w,.02*math.sin(t*2.6)*(1-seg(t,DIVE,TEND)),W,H,shk(t));K=c.m@np.array([[1/KU,0,KX0],[0,-1/KU,KY1],[0,0,1.]]);k=kitchen();img=cv2.warpAffine(k,K[:2],(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE).astype(np.float32);u=seg(t,COVER,BAM)
    if u<1 or w<4.: pass
    fl=mix(0,.85,seg(t,DR4,DE4))+.15*seg(t,TEND-.28,TEND-.12);al=io(seg(t,TEND-.20,TEND-.07));ic=Cam(*cam(0),0,W,H)
    if t>DE4: fl=max(fl,.851)
    tex=inner(t,ic,W,H,alive=al,flat=fl if t>=DR4 else 0);tex=tex*(1-.0)
    q=(1-u)**2;ro=.16*math.sin(u*pi)*(1-u);sc=mix(1.,1.25,q)+.10*math.sin(u*pi);Q=[]
    for X,Y in((-1,1),(1,1),(1,-1),(-1,-1)): X=X*PW/2*sc;Y=Y*PH/2*sc;X,Y=X*math.cos(ro)-Y*math.sin(ro),X*math.sin(ro)+Y*math.cos(ro);Q.append(c.pt((X,Y+.3*q)))
    e=1-seg(t,DIVE+.2,TEND);img=quad(img,tex,Q,c,.45*max(.0,e)+1e-6,.07+.35*(1-u));lk(w)
    if t>=BAM:   # magnet
        p=c.pt((0,PH/2-.12+.55*seg(t,DIVE,TEND)));r=c.p*.20*(1+.3*osc(t-BAM,40,10));im=np.ascontiguousarray(np.clip(img,0,255).astype(np.uint8))
        for dx,z,co in((.05,1.1,(120,120,140)),(0,1.12,(36,44,66)),(0,.9,(255,200,30))): cv2.circle(im,tuple(np.int32((p+dx*c.p)*16)),int(r*z*16),co,-1,cv2.LINE_AA,4)
        cv2.circle(im,tuple(np.int32((p-np.array([.3,.35])*r)*16)),int(r*.24*16),(255,255,255),-1,cv2.LINE_AA,4);img=im.astype(np.float32)
    o=[]
    if t<BAM+.24:   # the paw that holds the sheet
        v=seg(t,BAM+.06,BAM+.24);k=mix(.85,9.,(1-seg(t,COVER,COVER+.26))**2);p=V3(mix(.25,1.6,v),PH/2-.1+mix(-.9*(k-.85),3.2*ei(v),seg(t,BAM+.06,BAM+.07)),.6);G=T(*p)@R(rotz(pi-.25+.3*v))@Sc(k,k,k*.5);o+=[I('cpaw',G,**F((.84,.70,.72),5,.3)),tube([(p[0]+1.4*k,p[1]+2.6*k,-.1),(p[0]+.5*k,p[1]+1.3*k,.1),(p[0]+.05*k,p[1]+.1*k,.35)],.26*k,(238,62,52),**F(RS,5))]
    if t>WIDE-.1:
        a=back(seg(t,WIDE,WIDE+.22));dv=ei(seg(t,DIVE+.02,DIVE+.42));aw=t<IDEA;br=.02*math.sin(t*7)
        G=T(1.55+2.4*dv,-8.5-4*(1-a)-4*dv,.9)@R(roty(-.22))@Sc(1.70);o+=realcat(G,t,'c_w' if t<IDEA else 'c_joy',-.45,.62,.14+.04*math.sin(t*4.2),-.10,-.16,blink=(WIDE+.34<t<IDEA-.06),lash=1,arms=((-.34,1.55,.95),(.34,1.55,.95)),sq=1+br)
        # the kitten
        hop=abs(math.sin(seg(t,IDEA,IDEA+.2)*pi));dr=DR4-.06<=t<DE4;kx,ky=-1.72,-7.85
        if t<DR4: ar=((-.5,1.0,.85),(.62,1.1,.85))
        G=T(kx-1.9*dv,ky-4*(1-a)+.4*hop+.7*io(seg(t,DR4-.1,DR4+.05))-4*dv,1.3)@R(roty(.16))@Sc(1.12)
        if t>=DR4-.06:
            q=along(zig(CB,9),seg(t,DR4,DE4))[-1]*1.05;P=V3((q[0]-.1)/6*PW,(q[1]-3.1)/6*PW,.3) if t<DE4 else V3(-.9,-1.2,.6);P=mix(P,V3(-1.0,-2.6,1.),io(seg(t,DE4,DE4+.1)))-V3(2.*dv,6*dv,0);hnd=ap(np.linalg.inv(G),P+V3(-.10,-.32,.2));ar=((-.5,1.0,.85),tuple(hnd))
        kk=realcat(G,t,'c_joy' if t<IDEA else 'c_big',.35 if t<IDEA else .5,.60,-.10+.05*math.sin(t*9),.10,-.14,es=1.06 if t<IDEA else 1.14,arms=ar,sq=1+.06*osc(t-IDEA,26,7)+br,blink=WIDE+.5<t<WIDE+.57);o+=kk
        if t>=IDEA-.02: h=V3(*ar[1]);cm=G@T(*h)@R(rotz(-.25))@T(0,.22,.22)@Sc(1.5);o.append(I('crayon',cm,(.93,.15,.17),**F((.72,.55,.66),3.6,.3)));o.append(I('wrap',cm,(1,.97,.88),**F((.8,.76,.86),0,.0)))
    if o: im,a=cast3d(o,c,W,H);img=over(img,im,a,c,.30,.16)
    if WIDE+.28<t<DIVE:   # hearts over her head
        for i in range(4):
            v=(t-WIDE-.28-i*.17)/.75
            if 0<v<1: img=puppet(img,[(S['heart'],Tm(1.75+.75*math.sin(i*2.4)+.12*math.sin(v*7+i),-2.2+2.2*v)@Rm(.3*math.sin(v*5+i))@Sm(.42*back(min(1,v*4))*(1-ei(v))))],c,lift=.05)
    img=np.ascontiguousarray(np.clip(img,0,255).astype(np.uint8))
    if 0<=t-BAM<.10:
        p=c.pt((0,PH/2-.12))
        for i in range(12): a=i*pi/6+.2;d=np.array([math.cos(a),math.sin(a)]);cv2.line(img,tuple(np.int32((p+W*.10*d)*16)),tuple(np.int32((p+W*(.17+.5*(t-BAM))*d)*16)),(255,255,255),max(3,int(W*.014)),cv2.LINE_AA,4)
    return img
ZH=[(SNAP,.07),(POP1,.05),(TURN+.02,.12),(POP2,.05),(SHING,.03),(EYE,.14),(BAM,.08)]
def final(t):
    W,H=s.GW,s.GH;_tn[0]=0
    if t>=TEND-1e-6: t=0
    im=pageframe(t,W,H) if t<COVER else outer(t,W,H);z=1.
    for h,am in ZH:
        a=t-h
        if 0<=a<.5: z=max(z,1+am*math.exp(-a*11))
    if any(-1e-6<=t-h<.032 for h in(TURN+.02,EYE)): im=cv2.addWeighted(im,.5,np.full_like(im,255),.5,0)
    if z>1.002: im=cv2.warpAffine(im,np.float32([[z,0,W*.5*(1-z)],[0,z,H*.5*(1-z)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    if 'v' not in _c: Y,X=np.mgrid[0:H,0:W].astype(np.float32);_c['v']=(1-.14*np.clip(np.hypot((X/W-.5)*1.1,Y/H-.5)/.72,0,1)**2.6)[...,None].astype(np.float32)
    return (im*_c['v']).astype(np.uint8)
def sheet(out_,ts,co=8,w=270):
    n=len(ts);co=min(co,n);h=w*16//9;S_=Image.new('RGB',(w*co,h*((n+co-1)//co)))
    for i,t in enumerate(ts): S_.paste(Image.fromarray(final(t)).resize((w,h),Image.LANCZOS),(w*(i%co),h*(i//co)))
    S_.save(out_)
if __name__=='__main__':
    m=sys.argv[1];pt.make()
    if m=='sheet': s.start(540,960);sheet(sys.argv[2],[float(x) for x in sys.argv[3:]])
    elif m=='still': s.start(1080,1920);Image.fromarray(final(float(sys.argv[3]))).save(sys.argv[2])
    else:
        a,b,o=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4];k=540 if m=='prev' else 1080;s.start(k,k*16//9);e=subprocess.Popen(f'ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s {k}x{k*16//9} -r {FPS} -i - -c:v libx264 -preset medium -crf 15 -pix_fmt yuv420p -threads 1 {o}'.split(),stdin=subprocess.PIPE)
        for i in range(a,b): e.stdin.write(final(i/FPS).tobytes())
        e.stdin.close();assert e.wait()==0
