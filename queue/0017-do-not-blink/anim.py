"""Do not blink: a tall bellhop who only moves while the picture is black, and a sign that he holds the wrong way round.
The black is not a blink. We are lying in the mouth of a sleeping beast, and the 'eyelids' are its jaws (they have teeth from the first second, too fast and too dark to see).
Two sets in the same corridor: pov() looks out of the mouth along -z, out() looks at the beast from the other side."""
import sys,math,subprocess,numpy as np,cv2,ctypes as ct
import models as md
import scene as s
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,norm
from PIL import Image,ImageDraw,ImageFont
FPS=30;pi=math.pi;V3=lambda *a:np.array(a,float);N_=NOFOG|CAST;H_=N_|HERO;FL=NOFOG|NOINK|FLAT
c01=lambda x:min(1.,max(0.,x));seg=lambda t,a,b:c01((t-a)/(b-a));io=lambda x:x*x*(3-2*x);eo=lambda x:1-(1-x)**3;ei=lambda x:x**3;mix=lambda a,b,u:a+(b-a)*u
osc=lambda a,w=24,d=8:0. if a<=0 else math.exp(-a*d)*math.sin(a*w)
def keys(t,*k):
    if t<=k[0][0]: return k[0][1]
    for (a,x),(b,y) in zip(k,k[1:]):
        if t<=b: return x+(y-x)*io((t-a)/(b-a))
    return k[-1][1]
win=lambda t,a,b,d=.1:min(seg(t,a,a+d),1-seg(t,b-d,b))
# ---------------- the clock ----------------
TEND=12.0;NF=360
SHUT=[1.25,2.32,3.38,4.52,5.58];DS=[.10,.10,.10,.08,.12];OPEN=[1.56,2.62,3.68,4.72,5.96];DO=.10   # the five 'blinks'
BITE,GRAB,YANK,WHIP=7.30,7.92,8.10,8.38;OUT=8.50;SNAP=8.62;POP=9.96;WAKE=10.04;ROAR,LUNGE,GULP=10.36,11.24,11.50;REOPEN=11.84
REST=[-.34,-.29,-.23,-.17,-.11,-.05]
def stage(t): return sum(t>=a+d for a,d in zip(SHUT,DS))
def jaw(t):   # 0 open .. 1 shut
    if t>=GULP: return mix(1,REST[0],io(seg(t,REOPEN,TEND-.03)))
    if t<1.0: return REST[0]+.20*win(t,.55,.83,.12)
    for i,(a,d,o) in enumerate(zip(SHUT,DS,OPEN)):
        if a<=t<o+DO: return mix(REST[i],1,io(seg(t,a,a+d))) if t<o else mix(1,REST[i+1],eo(seg(t,o,o+DO)))
    c=REST[stage(t)]+.012*math.sin(t*5)
    if t>BITE: c+=.40*io(seg(t,BITE,BITE+.75))+.012*math.sin(t*70)*seg(t,BITE+.5,BITE+.75)
    return c
def glow(t): return keys(t,(0,.0),(2.3,.02),(3.4,.05),(4.5,.10),(5.6,.18),(6.4,.35),(BITE,.45),(BITE+.35,1.),(GULP,1),(GULP+.05,0)) if t<GULP else 0.
# ---------------- drawing helpers ----------------
_tn=[0]
def tube(P,r,col,**f):
    i=_tn[0]%md.NT;_tn[0]+=1;v,t=md.tubemesh(P,r,col);s.L.set_mesh(md.ID['tube%d'%i],len(v),v.ctypes.data_as(ct.c_void_p),len(t),t.ctypes.data_as(ct.c_void_p));return I('tube%d'%i,T(),**f)
def bez(a,b,c,d,n=26): u=np.linspace(0,1,n)[:,None];return a*(1-u)**3+3*b*u*(1-u)**2+3*c*u*u*(1-u)+d*u**3
def ap(M,p): return (M@np.r_[p,1.])[:3]
def eye(e,r,gx=0,gy=0,ps=1.,lid=0,lidr=0,blink=0,lc=(1,1,1),ls=(.8,.6,.7),line=3.2,iris=None,hero=HERO):
    fl=FL|hero|NOSHADOW
    if blink: return [I('blob',e@T(k*r*.17,-r*.25*(1-(k/5)**2)*blink,r*.62)@Sc(r*.15,r*.11,r*.12),(.16,.07,.14),(1,1,1),0,fl) for k in range(-5,6)]
    g=e@T(gx*r*.40,gy*r*.42,r*.40)@R(roty(gx*.35)@rotx(-gy*.35));o=[I('ball',e@Sc(r,r*1.10,r*.60),(1,1,1) if iris is None else (1.,.95,.62),shade=(.84,.84,.97),line=line,flags=N_|hero|NOSHADOW,rim=0)]
    if iris is not None: o.append(I('ball',g@Sc(.60*r*ps,.66*r*ps,.24*r),iris,(1,1,1),0,fl));ps=ps*.62
    o+=[I('ball',g@Sc(.52*r*ps,.62*r*ps,.27*r),(.10,.06,.15),(1,1,1),0,fl),I('ball',g@T(-.17*r*ps,.25*r*ps,.25*r)@Sc(.19*r*ps,.21*r*ps,.06*r),line=0,flags=fl),I('ball',g@T(.19*r*ps,-.24*r*ps,.24*r)@Sc(.09*r*ps,.09*r*ps,.05*r),line=0,flags=fl)]
    if lid>0: o.append(I('lid',e@R(rotz(lidr))@T(0,r*1.12*(1-1.5*lid),0)@Sc(r*1.07,r*1.36,r*.74),lc,ls,line*.8,N_|hero|NOSHADOW,rim=0))
    return o
# ---------------- the bellhop ----------------
BSH=(.60,.52,.84)
B0=dict(by=0,lean=0,tilt=0,yaw=0,sq=1,A=(-.62,.95,.1),B=(.62,.95,.1),Ak='open',Bk='open',Ar=0,Br=0,Ax=0,Bx=0,FL=(-.20,0,.05),FR=(.20,0,.05),gx=0,gy=0,ps=1,es=1,lid=0,lidr=0,blink=0,m='mgrin',hat=0,sw=0,Ae=(-.35,-.15,-.15),Be=(.35,-.15,-.15),fr=0,flr=0)
def bell(p,G,k=1.,line=4.4):   # A: his hand on the left of the picture, B: on the right
    q=p['sq'];x=1/math.sqrt(q);c=(k,k,k*1.04 if k<1 else 1);f=dict(shade=BSH,line=line,flags=H_,rim=.45);B=G@T(0,p['by'],0)@R(roty(p['yaw']));r=B@T(0,.80,0)@R(rotx(p['lean'])@rotz(p['tilt']))@T(0,-.80,0)@Sc(x,q,x);sc=np.linalg.norm(G[:3,0]);o=[I('bod',r,c,**f),I(p['m'],r,line=0,flags=FL|HERO|NOSHADOW,rim=0),I('hat',r@T(-.10,2.36+.0*q+p['hat'],.02)@R(rotz(.22+p['hat']*.9)@rotx(-.08)),c,(.72,.52,.62),line*.9,H_,rim=.4)]
    ic=tuple(np.array((.361,.29,.69))*k)
    for g in(-1,1): o+=eye(r@T(g*.165,2.045,.285)@R(roty(g*.30)@rotx(-.10)),.168*p['es'],p['gx'],p['gy'],p['ps'],p['lid'],g*p['lidr'],p['blink'],ic,BSH,line*.8)
    for g,ft,rr in((-1,p['FL'],p['flr']),(1,p['FR'],p['fr'])):
        a=ap(r,V3(g*.18,.86,0));ft=V3(*ft);b=ap(G,ft+V3(0,.07,-.0));kn=ap(G,V3(g*.24,.0,.25)+(ft+V3(g*.18,p['by']+.86,0))/2);o.append(tube(bez(a,mix(a,kn,.8),mix(b,kn,.8),b),.085*sc,md.ID_*k,**f));o.append(I('shoe',G@T(*ft)@R(roty(g*.22)@rotx(rr)),c,**f))
    for g,h,kk,rz,rx,el in((-1,p['A'],p['Ak'],p['Ar'],p['Ax'],p['Ae']),(1,p['B'],p['Bk'],p['Br'],p['Bx'],p['Be'])):
        a=ap(r,V3(g*.30,1.36,.02));H=G@T(*h)@R(rotz(rz)@rotx(rx))@Sc(1.2);w=ap(H,V3(0,-.14,0));w2=ap(H,V3(0,-.45,0));e=ap(G,V3(*h)*.5+V3(g*.30,1.36,.02)*.5+V3(*el));o.append(tube(bez(a,mix(a,e,.9),mix(w2,e,.55),w),.072*sc,md.IN*k,**f));o.append(I('cuff',H@T(0,-.125,0),c,(.8,.6,.55),line*.8,H_,rim=.3));o.append(I('h'+kk,H@Sc(-g,1,1),c,(.74,.66,.90),line*.9,H_,rim=.35))
    if p['sw']>0:
        for i,(X,Y) in enumerate(((-.50,2.25),(.50,2.2),(-.54,1.95),(.53,1.9))): u=(p['sw']*1.7+i*.37)%1;o.append(I('ball',r@T(X*(1+.25*u),Y-.3*u*u,.15)@Sc(.033,.050,.03),(.55,.86,1),(.8,.9,1),2.4,H_|NOSHADOW,rim=0,spec=.5))
    return o
def sign(M,front,k=1.):
    M=M if front else M@R(roty(pi));o=[I('board',M,(k,k,k),(.74,.62,.74),4.2,H_,rim=.15)]
    if front: o.append(I('pic',M,line=0,flags=FL|HERO|NOSHADOW,rim=0))
    return o
# ---------------- the poses. He does not move while we look: only his eyes do, and what he cannot help
def pose(k,t):   # -> parts, eye height of the camera target
    p=dict(B0);o=[];tr=math.sin(t*46)
    if k==0:
        G=T(.02,0,-6.0);w=t if t<TEND/2 else t-TEND;p.update(lean=.16,by=-.03,A=(-.60,1.02,.18),Ak='fist',B=(.52,1.98,.42),Bk='point',Br=-.06,Bx=.25,Be=(.35,-.25,0),ps=.34,es=1.12,m='mfang',FL=(-.24,0,.10),FR=(.22,0,-.05),gx=.0);bl=.96
        o+=sign(G@T(-.62,1.70,.12)@R(rotz(.10+.006*tr)),0,bl)
    elif k==1:   # caught on tiptoe
        a=t-OPEN[0];wb=.03*math.sin(a*9)*(1-.3*seg(a,0,1));G=T(-.06,0,-4.35);p.update(tilt=-.13+wb,by=.05,FL=(-.16,.0,.0),FR=(.42,.62,.30),fr=-.35,A=(-.86,1.30+wb*2,.30),Ak='fist',Ar=.5,B=(.86,1.72-wb*2,.25),Bk='open',Br=-.55,ps=.34,es=1.12,m='mfang',Ae=(-.2,-.2,0),Be=(.2,-.2,0));bl=1.
        o+=sign(G@T(-.98,1.62+wb*2,.34)@R(rotz(.62+wb)),0)
    elif k==2:   # caught in the air
        a=t-OPEN[1];G=T(-.04,.42,-3.05+.10*seg(a,0,1));p.update(lean=.24,tilt=.06,FL=(-.46,.30,-.55),flr=.9,FR=(.36,.10,.62),fr=-.45,A=(-.80,1.95,.10),Ak='fist',Ar=.25,B=(.50,1.40,1.35),Bk='open',Br=-.25,Bx=.25,ps=.34,es=1.18,m='mfang',hat=.10+.02*math.sin(a*6),Ae=(-.3,-.1,-.1),Be=(.3,-.2,0));bl=1.
        o+=sign(G@T(-.62,2.52,.10)@R(rotz(-.10+.01*tr)),0)
    elif k==3:   # nobody
        a=t-OPEN[2];o+=sign(T(.18,.06,-2.9)@R(roty(.5))@R(rotx(pi/2)),0);o.append(I('hat',T(-.42,.03,-2.35)@R(roty(a*5*math.exp(-a*1.5)))@R(rotz(.10*math.sin(a*19)*math.exp(-a*2))),shade=(.72,.52,.62),line=4,flags=H_,rim=.4));return o
    elif k==4:   # above us
        a=t-OPEN[3];q=.03*osc(a+.01,40,5);G=T(.0,3.16+.10*math.exp(-a*14),-1.80+.16*seg(a,0,.9))@R(rotz(pi+.05*math.sin(a*7)));p.update(m='mfang',es=1.12+q*2,ps=.30+.02*tr,gx=0,gy=0,sq=1+q,A=(-.50,2.06,.42),Ak='open',Ar=.25+.05*tr,B=(.50,2.06,.42),Bk='open',Br=-.25-.05*tr,Ae=(-.3,-.1,0),Be=(.3,-.1,0),hat=-9);bl=1.
    else:
        a=t-OPEN[4];G=T(0,-.02,-2.72);pk=.05*abs(math.sin(a*11))*(a<1.5);p.update(by=-.22,lean=.10,A=(-.62,1.02,.62),Ak='fist',Ax=.3,B=(.62-pk,1.40,.80),Bk='point',Br=.95,ps=.55,es=1.2,sw=a+.1,gx=.45 if a<1.35 else 0,gy=-.7 if a<1.35 else keys(a,(1.35,-.7),(1.42,1.0),(1.75,1.0),(1.82,-1.),(2.1,0)),m='mgrin',FL=(-.26,0,.05),FR=(.26,0,.05),Ae=(-.35,-.3,-.1),Be=(.45,-.1,-.1));bl=1.
        dr=seg(t,GRAB-.16,GRAB+.12);S_=G@T(-1.2*dr*dr,1.20-2.0*dr*dr,.66)@R(rotx(-.05)@rotz(-.03+.9*dr));o+=sign(S_,1)
        if t>GRAB-.16:
            u=eo(seg(t,GRAB-.12,GRAB+.06));v=ei(seg(t,YANK,WHIP));p.update(A=tuple(mix(V3(-.62,1.02,.62),V3(-.42,1.18,2.04),u)),B=tuple(mix(V3(.62,1.40,.80),V3(.42,1.18,2.04),u)),Ak='open',Bk='open',Ar=mix(0,-.35,u),Br=mix(.95,.35,u),Ax=.35*u,Bx=.35*u,m='mopen',lean=.10+.30*u-.45*v,es=1.25,ps=.5,gx=0,gy=0)
    o+=bell(p,G,bl);return o
CAMK={0:(1.38,.98),1:(1.36,1.0),2:(1.62,1.0),3:(1.25,1.),4:(1.22,1.),5:(1.36,1.)}   # what the camera looks at (height at the distance of the bellhop), zoom
DZ={0:6.0,1:4.35,2:3.15,3:3.0,4:1.6,5:2.05}
EYE=V3(0,1.22,0);FOV=math.radians(58)
def camera(eye,tgt,fov,shake=(0,0),ext=3.6,light=(-.38,.78,.52)):
    d=np.linalg.norm(eye-tgt);v=(eye-tgt)/d;f=s.cam_frame(list(tgt),d,math.asin(v[1]),math.atan2(v[0],v[2]),fov,46,ext=ext,light=light,shake=shake);f.R=1e-4;return f
def room(dz=0): return [I('room',T(0,0,dz),line=0,flags=FL|NOSHADOW,rim=0),I('floor',T(0,0,dz),shade=(.60,.52,.74),line=0,flags=NOFOG|NOINK,rim=0),I('lift',T(0,0,dz),line=0,flags=FL|NOSHADOW,rim=0),I('doors',T(0,0,dz),shade=(.86,.80,.92),line=2.2,flags=NOFOG|NOSHADOW,rim=0),I('lamps',T(0,0,dz),shade=(.92,.86,.80),line=2.2,flags=NOFOG|NOSHADOW,rim=0,emis=.3)]
def grade(im,he,t,k):   # red emergency light, darker at every blink; eyes and teeth stay white. It goes when the sign explains it
    H,W=im.shape[:2];x=im.astype(np.float32)/255;h=he[...,None]/255.;a=t-(OPEN[k-1] if k else -1);fl=1-.45*(math.sin(a*61)>.2)*(a<.22)*(k>0)-.10*(math.sin(2*pi*t/TEND*14)>.4);w=[.80,.90,1.,1.10,1.0,.55][k]*(1-.6*seg(t,BITE,BITE+.5));Y,X=np.mgrid[0:H,0:W]
    lum=x.mean(2,keepdims=True);g=x*.45+lum*.55;far=np.exp(-(((X/W-.5)/.30)**2+((Y/H-.52)/.24)**2))[...,None];bg=g*np.array([1.18,.16,.20])*(.62+.75*far)*fl;bg=x*(1-min(1,w*.93))+bg*min(1,w*.93)
    keep=np.clip((x.min(2,keepdims=True)-.72)/.12,0,1);fg=x*np.array([.92,.50,.66])*(.90);fg=fg*(1-keep)+x*np.array([1,.97,.95])*keep;fg=x*(1-min(1,w))+fg*min(1,w);return (np.clip(bg*(1-h)+fg*h,0,1)*255).astype(np.uint8)
def pov(t):
    k=stage(t) if t<GULP else 0;_tn[0]=0;y,z=CAMK[k];br=.018*math.sin(2*pi*t/TEND*9);a=t-(OPEN[k-1] if k else 0);v=ei(seg(t,YANK,WHIP));e=EYE+V3(0,br,-.35*v)
    if k==5: y=keys(a,(0,1.22),(1.5,1.22),(2.0,1.36))
    fv=FOV*z*keys(a,(0,1.0),(1.4,.955)) if k else FOV*mix(.94,.90,seg(t if t<9 else 0,0,1.6));sh=np.zeros(2)
    if k==4: sh+=(44*math.exp(-a*5)+7)*V3(math.sin(t*89),math.cos(t*77),0)[:2]
    if t>BITE and k==5: sh+=9*seg(t,BITE,BITE+.7)*V3(math.sin(t*83),math.cos(t*71),0)[:2]+30*osc(t-GRAB,60,6)*V3(1,.6,0)[:2]
    lx=keys(a,(.10,0),(.24,-.62),(.42,-.62),(.60,.62),(.78,.62)) if k==3 else 0;f=camera(e,V3(lx,y+br,-DZ[k]),fv,sh,ext=3.4);f.L[:]=norm(V3(-.38,.78,.52))
    if k in(0,1): f.ext=3.4
    im,he=s.render(f,room()+pose(k,t));return grade(im,he,t,k),f
# ---------------- outside: the beast ----------------
def beast(t):
    z=0;op=.0;a=t-SNAP
    if t<SNAP: op=mix(.95,.0,ei(seg(t,SNAP-.10,SNAP)))
    br=.5-.5*math.cos((t-SNAP)*2*pi/.62);sn=br if SNAP+.2<t<POP else 0;sq=1-.10*osc(a,26,7)+.02*sn;L=0
    if ROAR-.1<t<LUNGE: u=io(seg(t,ROAR-.03,ROAR+.09))*(1-.55*seg(t,LUNGE-.14,LUNGE));op=(.70+.05*math.sin(t*75))*u;z=.55*u;sq=1-.10*seg(t,ROAR-.10,ROAR-.03)*(1-u)+.05*u
    if t>LUNGE-.14: x=seg(t,LUNGE-.14,LUNGE);z=mix(.55,-.25,io(x))*(1-seg(t,LUNGE,GULP))+4.6*ei(seg(t,LUNGE,GULP));op=max(op,1.15*io(seg(t,LUNGE-.05,LUNGE+.12)));sq=1-.08*x*(t<LUNGE)
    aw=t>=WAKE;G=T(0,0,z)@Sc(1/math.sqrt(sq),sq,1);J=1.02;hz=-1.15;f=dict(shade=(.80,.50,.62),line=4.8,flags=N_,rim=.30);up=G@T(0,J+.02*sn,hz)@R(rotx(-.62*op))@T(0,0,-hz);lo=G@T(0,J-.02*sn,hz)@R(rotx(.42*op))@T(0,0,-hz)
    tf=dict(shade=(.86,.80,.94),line=3.,flags=N_|NOSHADOW,rim=0);o=[I('bbody',G,**f),I('bup',up,**f),I('blo',lo,**f),I('lipu',up,**f),I('lipl',lo,**f)]
    if op>.03: o+=[I('btong',lo@T(0,-.05,.35)@R(rotx(-.10)),shade=(.82,.56,.72),line=3.4,flags=N_|NOSHADOW,rim=0,spec=.3),I('blob',G@T(0,J+.1,-.25)@Sc(1.16,1.05*min(1,op*1.5),.70),(.24,.03,.12),(1,1,1),0,FL|NOSHADOW)]
    for i,(x,zz) in enumerate(md.UT): h=(.36 if i in(1,6) else .25);o.append(I('tooth',up@T(x,.03,zz+.045)@R(rotz(pi)@roty(0))@Sc(.33,h,.26),**tf))
    for i,(x,zz) in enumerate(md.LT): h=(.27 if i%2 else .20)*(1 if op>.05 else .85);o.append(I('tooth',lo@T(x,-.03,zz+.01)@Sc(.30,h,.24),**tf))
    wake=eo(seg(t,WAKE,WAKE+.09));cl_=(.965,.361,.18)
    for g in(-1,1):
        if op>.80: break
        e=up@T(g*.52,.90,.80)@R(rotx(-.18)@roty(g*.10))
        if not aw: o.append(I('ball',e@Sc(.335,.32,.22),cl_,(.80,.50,.62),4.,N_,rim=.3));o+=[I('blob',e@T(.29*math.sin(x),-.10-.07*math.cos(x),.185*math.cos(x)**.5+.02)@Sc(.034,.028,.03),(.24,.07,.16),(1,1,1),0,FL|NOSHADOW) for x in np.linspace(-1.15,1.15,41)]
        else: o+=eye(e,.335*(1+.14*osc(t-WAKE,30,8)),0,keys(t,(WAKE+.12,0),(WAKE+.2,-.25)),mix(1.,.72,wake),mix(1.0,.42,wake),-g*.28,0,cl_,(.80,.50,.62),4.,iris=(.98,.62,.10),hero=0)
        o.append(I('blob',up@T(g*.25,.63,1.575)@Sc(.075,.055,.05),(.36,.06,.14),(1,1,1),0,FL|NOSHADOW))
    for g in(-1,1):
        P=G@T(g*.86,0,1.55)@R(roty(g*.18));o.append(I('paw',P,**f));o+=[I('claw',P@T(x,.10,.45)@R(rotx(1.35)),shade=(.86,.80,.94),line=3,flags=N_,rim=0) for x in(-.20,0,.20)]
    return o,up
def out(t):
    _tn[0]=0;b,up=beast(t);a=t-SNAP;p=dict(B0);w=t>=WAKE;br=math.sin(a*9)
    # he lies in front of the beast, on his back, head to the left, face to us
    G=T(.86,.29,2.75)@R(rotz(pi/2))@R(roty(.30))@Sc(.70)
    p.update(FL=(-.22,.02,.10),FR=(.20,.10,.35),A=(-.16,1.28,.50),Ak='open',Ar=-.9,Ax=.0,B=(.34,2.22,.40),Bk='open',Br=1.9,sq=1+.035*br,ps=.9,m='mopen' if br>0 else 'msmile',lid=.45,gx=0,gy=0,Ae=(-.2,-.1,.2),Be=(.45,.0,.2),hat=0)
    if t<SNAP+.12: p.update(lid=0,es=1.2,ps=.6,m='mopen')
    if w: p.update(lid=0,es=1.25,ps=.45,m='mgrin',sq=1,gx=keys(t,(WAKE+.05,0),(WAKE+.12,.9)),sw=t-WAKE+.05,tilt=(.012+.03*(t>ROAR))*math.sin(t*80),B=(.62,1.75,.3),Br=-.4)
    y=keys(t,(SNAP,1.12),(POP,1.10),(WAKE,1.14),(ROAR+.1,1.24),(LUNGE,1.24),(GULP,1.1));zc=keys(t,(OUT,6.5),(SNAP+.3,6.6),(POP,6.3),(WAKE+.12,5.8),(ROAR,5.8),(ROAR+.12,5.3),(LUNGE,5.0),(GULP,5.6));sh=np.zeros(2)
    for q,am,d in((SNAP,46,6),(WAKE,16,9),(LUNGE,20,5)):
        if 0<t-q<1.2: sh+=am*math.exp(-(t-q)*d)*np.array([math.sin((t-q)*83),math.cos((t-q)*71)])
    sh+=34*win(t,ROAR,LUNGE,.08)*np.array([math.sin(t*97),math.cos(t*83)])
    f=camera(V3(-.05,keys(t,(LUNGE,1.75),(GULP,1.25)),zc),V3(0,y,1.2),math.radians(52),sh,ext=4.6,light=(-.42,.72,.60));im,he=s.render(f,room(6)+b+bell(p,G,1.,4.));return im,f,up
def proj(f,P):
    q=np.array(P)-np.array(f.cam[:]);z=q@np.array(f.f[:]);return np.array([f.cx+f.focal*(q@np.array(f.r[:]))/z,f.cy-f.focal*(q@np.array(f.u[:]))/z]),f.focal/z
# ---------------- the jaws round the picture, seen from inside. The same teeth in every 'blink'
UP=[(-.02,.13,.115),(.155,.105,.10),(.32,.135,.15),(.50,.12,.105),(.675,.135,.145),(.84,.105,.10),(1.02,.13,.12)];LOW=[(.065,.12,.10),(.24,.12,.13),(.41,.115,.095),(.585,.12,.125),(.76,.12,.10),(.93,.12,.12)]
def jaws(im,cs,g,k=1.):   # cs: positions of the jaw during this frame (blur), g: light on the teeth, k: scale round the middle
    H,W=im.shape[:2];acc=np.zeros((H,W,3),np.float32);al=np.zeros((H,W,1),np.float32);ink=np.array([34,8,26.])*(.25+.75*g)
    pal=lambda c,lo:tuple(float(v) for v in np.array(c,float)*(lo+(1-lo)*g)+np.array([3,1,4])*(1-g));pt=lambda q:np.int32(((np.array(q)-[.5,.5])*k+[.5,.5])*[W,H]*16)
    for c in cs:
        L=np.zeros((H,W,3),np.uint8);m=np.zeros((H,W),np.uint8);xs=np.linspace(-.6,1.6,70)
        for sg,teeth,yc in((1,UP,mix(-.03,.50,c)),(-1,LOW,mix(1.05,.52,c))):
            e=lambda x,off=0.:yc+sg*(.085*(2*x-1)**2+off)     # corners come in first, like an eye
            back=[(x,yc-sg*1.2) for x in(1.6,-.6)]
            for x,w,l in teeth:
                q=[(x-w/2,e(x)-sg*.05)]+[(x+w/2*(-math.cos(a))*(1-.0*a),e(x)+sg*l*math.sin(a)**1.5) for a in np.linspace(0,pi,23)]+[(x+w/2,e(x)-sg*.05)]
                P=pt(q);cv2.fillPoly(L,[P],pal((252,240,208),.045),cv2.LINE_AA,4);cv2.fillPoly(m,[P],255,cv2.LINE_AA,4)
                q2=[(x+w*.10,e(x)-sg*.05)]+[(x+w/2*(-math.cos(a)),e(x)+sg*l*math.sin(a)**1.5) for a in np.linspace(pi*.62,pi,12)]+[(x+w/2,e(x)-sg*.05)];cv2.fillPoly(L,[pt(q2)],pal((226,196,176),.04),cv2.LINE_AA,4);cv2.polylines(L,[P],True,pal((60,16,44),.1),max(1,int(W*.007*min(k,2.5))),cv2.LINE_AA,4)
            gum=lambda off:[(x,e(x,off)+sg*.016*abs(math.sin(pi*(x+.0)*5.75))) for x in xs]
            for off,col,lo in((.012,(232,78,112),.05),(-.055,(178,36,82),.05),(-.12,(104,16,52),.06)): P=pt(gum(off)+back);cv2.fillPoly(L,[P],pal(col,lo),cv2.LINE_AA,4);cv2.fillPoly(m,[P],255,cv2.LINE_AA,4)
            cv2.polylines(L,[pt(gum(.012))],False,pal((60,16,44),.1),max(1,int(W*.008*min(k,2.5))),cv2.LINE_AA,4)
        a=(m[...,None]/255.).astype(np.float32);acc+=L*a;al+=a
    n=len(cs);return np.clip(im*(1-al/n)+acc/n,0,255).astype(np.uint8)
def drool(im,x,y,l,w,al=.85):   # a strand with a drop at its end
    H,W=im.shape[:2];ov=im.copy();r=w*W;cx=x*W;y0,y1=y*H,(y+l)*H;L=[(cx-r*(.16+.45*(1-u)**5+.10*u**6),y0+(y1-y0)*u) for u in np.linspace(0,1,24)];D=[(cx-r*math.sin(a)*min(1,.35+.65*(1-math.cos(a))),y1+r*1.25*(1-math.cos(a))) for a in np.linspace(.35,2*pi-.35,40)];P=np.int32(np.array(L+D+[(2*cx-a,b) for a,b in L[::-1]])*16)
    cv2.fillPoly(ov,[P],(196,234,246),cv2.LINE_AA,4);cv2.polylines(ov,[P],True,(58,54,92),max(1,int(W*.005)),cv2.LINE_AA,4);cv2.ellipse(ov,(int(cx-r*.40),int(y1+r*1.45)),(max(1,int(r*.20)),max(1,int(r*.34))),0,0,360,(255,255,255),-1,cv2.LINE_AA);return cv2.addWeighted(ov,al,im,1-al,0)
# ---------------- picture ----------------
_c={}
def text(tx,sz,co):
    if (tx,sz,co) not in _c: im=Image.new('RGBA',(1300,420),(0,0,0,0));ImageDraw.Draw(im).text((650,210),tx,font=ImageFont.truetype(md.FONT,sz),anchor='mm',fill=co,stroke_width=max(9,sz//8),stroke_fill=(44,18,62,255));_c[tx,sz,co]=np.asarray(im).astype(np.float32)
    return _c[tx,sz,co]
Wt=(255,255,255);Yl=(255,218,60);Rd=(255,92,84)
TXT=[(-9,SHUT[0]+.05,"DON'T BLINK",136,Wt,.088,-2),(-9,SHUT[0]+.05,'10 M',118,Yl,.158,0)]+[(OPEN[i]-.02,SHUT[i+1]+.05,'%d M'%n,170,Yl if n>2 else Rd,.105,0) for i,n in enumerate((6,3)) if 1]+[(OPEN[2]-.02,SHUT[3]+.05,'? M',190,Rd,.105,0),(OPEN[3]-.02,SHUT[4]+.05,'0 M',230,Rd,.115,-4)]+[(SNAP+.10,POP-.05,'NOT EYELIDS.',118,Yl,.088,-3),(REOPEN+.0,99,"DON'T BLINK",136,Wt,.088,-2),(REOPEN+.0,99,'10 M',118,Yl,.158,0)]
def base(t):
    if t<OUT-.12 or t>=GULP:
        tt_=t if t<GULP else t-TEND
        if GULP<=t<REOPEN-.01: return np.zeros((s.GH,s.GW,3),np.uint8)
        im,f=pov(t if t<GULP else 0.);H,W=im.shape[:2];k=stage(t) if t<GULP else 0
        if k in(3,5) and t<BITE+.4:   # it drools
            a=t-OPEN[k-1];y=jaw(t)*.5-.02;l=[.07,.11,.13][k-3]+[.05,.07,.06][k-3]*a;x=[.80,.14,.90][k-3];im=drool(im,x,y,l,[.026,.034,.036][k-3])
        cs=[jaw(t+(j/8-.5)/FPS) if t<GULP else jaw(min(TEND-.001,t+(j/8-.5)/FPS)) for j in range(8)];v=max(cs)-min(cs);z=1+7*ei(seg(t,YANK+.04,WHIP))
        if min(cs)>.985: return np.zeros_like(im)
        im=jaws(im,cs if v>.012 else cs[:1],glow(t),z)
        return im
    im,f,up=out(t);H,W=im.shape[:2]
    if SNAP+.25<t<POP+.10:   # the bubble at his nose
        br=.5-.5*math.cos((t-SNAP)*2*pi/.62);P,sc=proj(f,ap(up,V3(.27,.60,1.62)));r=sc*(.12+.24*br*eo(seg(t,SNAP+.25,SNAP+.6)));P=P+[r*.75,r*.55]
        if t>POP-.30 and t<POP: r=sc*(.18+.34*seg(t,POP-.30,POP))
        P=P.astype(int)
        if t<POP: ov=im.copy();cv2.circle(ov,tuple(P),int(r),(176,232,250),-1,cv2.LINE_AA);im=cv2.addWeighted(ov,.55,im,.45,0);cv2.circle(im,tuple(P),int(r),(60,50,96),max(1,int(W*.006)),cv2.LINE_AA);cv2.ellipse(im,(int(P[0]-r*.38),int(P[1]-r*.40)),(max(1,int(r*.20)),max(1,int(r*.12))),-45,0,360,(255,255,255),-1,cv2.LINE_AA)
        else:
            q=seg(t,POP,POP+.1)
            for i in range(9): a=i*2*pi/9+.2;d=np.array([math.cos(a),math.sin(a)]);r0=sc*(.36+.22*q);cv2.line(im,tuple((P+d*r0).astype(int)),tuple((P+d*(r0+sc*.12*(1-q)+1)).astype(int)),(255,255,255),max(1,int(W*.008)),cv2.LINE_AA)
    if t>LUNGE+.10:   # into the dark
        d=seg(t,LUNGE+.14,GULP);im=(im*(1-d**2)).astype(np.uint8)
    return im
def final(t):
    if WHIP<=t<OUT+.10:   # one whip of the camera joins the two sets
        u=io(seg(t,WHIP,OUT+.10));a=base(min(t,OUT-.13)) if u<.98 else None;b=base(max(t,OUT-.12+.0));H,W=b.shape[:2];S_=np.concatenate([b,b[:,::-1],a[:,::-1] if a is not None else b,a if a is not None else b],1);x=(1-u)*3*W;v=max(1,abs(6*u*(1-u))*3*W/(FPS*(OUT+.10-WHIP)));n=48;acc=0
        for i in range(n): xi=int(np.clip(x+(i/n-.5)*v,0,3*W));acc=acc+S_[:,xi:xi+W].astype(np.float32)
        im=(acc/n).astype(np.uint8)
    else: im=base(t)
    H,W=im.shape[:2];z=1.;ln=0.
    for h,am,l in((OPEN[3],.22,1.),(GRAB,.05,.6),(SNAP,.10,1.),(WAKE,.05,.7),(ROAR+.05,.12,1.)):
        a=t-h
        if 0<=a<.5: z=max(z,1+am*math.exp(-a*11));ln=max(ln,l*(1-a/.35))
    if YANK<t<WHIP: ln=max(ln,.9)
    if ROAR<t<LUNGE: ln=max(ln,.75)
    if LUNGE<t<GULP: ln=.7
    if 0<=t-SNAP<.045: im=cv2.addWeighted(im,.55,np.full_like(im,255),.45,0)
    if z>1.002: im=cv2.warpAffine(im,np.float32([[z,0,W*.5*(1-z)],[0,z,H*.5*(1-z)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    if ln>.03:
        rg=np.random.default_rng(int(t*15));ov=np.zeros((H,W),np.uint8);c=np.array([W*.5,H*.5]);r0=W*(.60+.35*(1-ln))
        for i in range(44):
            an=(i+rg.random()*.8)/44*2*pi;d=np.array([math.cos(an),math.sin(an)*1.45]);n=np.array([-d[1],d[0]]);wd=W*rg.uniform(.005,.016);r1=r0*rg.uniform(.95,1.3);cv2.fillConvexPoly(ov,np.int32([(c+d*r1)*16,(c+d*W*2+n*wd)*16,(c+d*W*2-n*wd)*16]),255,cv2.LINE_AA,4)
        A=(ov[...,None]/255.)*min(1,ln*1.3)*.6;im=(im*(1-A)+255*A).astype(np.uint8)
    if 'v' not in _c or _c['v'].shape[0]!=H: Y,X=np.mgrid[0:H,0:W];_c['v']=(1-.16*np.clip(np.hypot((X/W-.5)*1.1,Y/H-.5)/.72,0,1)**2.6)[...,None].astype(np.float32)
    im=(im*_c['v']).astype(np.uint8);sm=cv2.resize(im,(W//4,H//4),interpolation=cv2.INTER_AREA);b=cv2.GaussianBlur(cv2.subtract(sm,(222,222,222,0)),(0,0),W/108);im=cv2.add(im,cv2.resize(cv2.convertScaleAbs(b,alpha=.5),(W,H)))
    for a,b,tx,sz,co,yy,rot in TXT:
        if a<=t<b:
            q=1 if a<0 or a==REOPEN else seg(t,a,a+.18);k=(.5+.5*eo(q)+.16*math.sin(pi*q))*W/1080
            if tx in('? M','0 M'): k*=1+.06*math.sin((t-a)*24)
            if tx[0]=='D' and .5<t<.95: k*=1+.10*win(t,.55,.88,.1)
            al=(1-seg(t,b-.06,b)) if a!=REOPEN else 1.;M_=cv2.getRotationMatrix2D((650,210),-rot,k);M_[:,2]+=np.array([W*.5-650,H*yy-210]);q=cv2.warpAffine(text(tx,sz,co),M_,(W,H),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR);h=int(H*.27);A=q[:h,:,3:]/255*al;im=im.copy();im[:h]=(im[:h]*(1-A)+q[:h,:,:3]*A).astype(np.uint8)
    return im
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
