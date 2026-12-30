"""Who is holding all this up? A mouse on a cat on a bear on an elephant on a whale, and the whale stands in a bucket.
The bucket hangs on a rope. Follow the rope up: the mouse is holding it. As soon as he notices, the tower falls from the bottom up, and the fall is the first frame.
The whole tower is one scene; every G is chained to the one below (tower()), and cam() travels down it. Shadows: the scene is moved so that the camera target is the origin."""
import sys,math,subprocess,numpy as np,cv2,ctypes as ct
import models as md
import scene as s
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,norm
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
TOB=1.12;GAPE=1.42;SNAP=1.98;CLAW=2.34;TOC=2.55;DARK=3.42;BANG=3.66;XR=.30;TOD=4.62;BEE=4.95;INH=5.35;SN=5.98;LAND=6.42;TOE=6.62;TOF=7.55;UPR=8.65;MSE=9.22;LOOK=9.62;CAM_=10.02;WIDE=10.32;DROP=11.32;ALONE=11.76;YANK=12.32;CUT=12.50;TEND=13.2;NF=396
# ---------------- helpers ----------------
_tn=[0]
sc3=lambda G:abs(np.linalg.det(G[:3,:3]))**(1/3)
def tube(P,r,vc,**f):
    i=_tn[0]%md.NT;_tn[0]+=1;v,t=md.tubemesh(P,r,vc);s.L.set_mesh(md.ID['tube%d'%i],len(v),v.ctypes.data_as(ct.c_void_p),len(t),t.ctypes.data_as(ct.c_void_p));return I('tube%d'%i,T(),**f)
def bez(a,b,c,n=18): u=np.linspace(0,1,n)[:,None];return a*(1-u)**2+2*b*u*(1-u)+c*u*u
def spl(P,n=60):   # smooth curve through points
    from scipy.interpolate import CubicSpline
    P=np.asarray(P,float);u=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))];return CubicSpline(u,P)(np.linspace(0,u[-1],n))
def ap(M,p): return (M@np.r_[p,1.])[:3]
LK=[1.]   # ink width for the shot
def eye(e,r,gx=0,gy=0,ps=1.,lid=0,lidr=0,lc=(1,1,1),ls=(.8,.6,.7),line=3.2,blink=0,ec=(1,1,1),pc=(.10,.06,.15)):
    line*=LK[0]
    if blink: return [I('ball',e@Sc(r,r*1.1,r*.6),lc,ls,line,H_|NOSHADOW,rim=0)]+[I('blob',e@T(k*r*.17,-r*.25*(1-(k/5)**2),r*.62)@Sc(r*.15,r*.11,r*.12),(.16,.07,.14),(1,1,1),0,FL) for k in range(-5,6)]
    g=e@T(gx*r*.42,gy*r*.42,r*.40)@R(roty(gx*.35)@rotx(-gy*.35));o=[I('ball',e@Sc(r,r*1.10,r*.60),ec,shade=(.84,.84,.97),line=line,flags=H_|NOSHADOW,rim=0)]
    o+=[I('ball',g@Sc(.52*r*ps,.62*r*ps,.27*r),pc,(1,1,1),0,FL),I('ball',g@T(-.17*r*ps,.25*r*ps,.25*r)@Sc(.19*r*ps,.21*r*ps,.06*r),line=0,flags=FL),I('ball',g@T(.19*r*ps,-.24*r*ps,.24*r)@Sc(.09*r*ps,.09*r*ps,.05*r),line=0,flags=FL)]
    if lid>0: o.append(I('lid',e@R(rotz(lidr))@T(0,r*1.12*(1-1.5*lid),0)@Sc(r*1.07,r*1.36,r*.74),lc,ls,line*.8,H_|NOSHADOW,rim=0))
    return o
def F(sh,line,rim=.4,**k): return dict(shade=sh,line=line*LK[0],flags=C_,rim=rim,**k)
def drops(G,pts,t,r=.05,sp=1.7):
    o=[]
    for i,(X,Y,Z) in enumerate(pts): w=(t*sp+i*.37)%1;o.append(I('ball',G@T(X*(1+.35*w),Y+.35*w-.55*w*w,Z)@Sc(r,r*1.5,r),(.55,.88,1),(.8,.9,1),2.4*LK[0],H_|NOSHADOW,rim=0,spec=.5))
    return o
# ---------------- the five ----------------
MSH=(.52,.62,.90)
def mouse(G,t,m='mscr',gx=0,gy=0,ps=.55,es=1.2,wind=0,lean=0,hy=0,hx=0,hz=0,pull=0,kick=0,st=1.,blink=0,sw=1,hang=0,hold=None):
    """returns instances and the place where he holds the rope"""
    G=G@Sc(.86);f=F(MSH,4.2);k=sc3(G);r=G@T(0,.30,0)@R(rotz(.20+lean))@Sc(1/math.sqrt(st),st,1/math.sqrt(st));o=[I('mbody',r,**f)]
    hd=r@T(-.02,.98,.05)@R(rotz(-.12+hz)@roty(hy)@rotx(hx))@Sc(1.12);o+=[I('mhead',hd,**f),I(m,hd,line=0,flags=FL,rim=0),I('mnose',hd@T(0,-.02,.405),**F((.7,.5,.7),2.4))]
    for g in(-1,1):
        fl=.10*math.sin(t*47+g)*wind;o.append(I('mear',hd@T(g*.24,.20,-.06)@R(rotz(-g*(.52-.42*wind+fl))@roty(-g*.15)@rotx(-.25*wind))@Sc(1.12,1.12*(1+.18*wind),1),**f))
        o+=eye(hd@T(g*.155,.10,.235)@R(roty(g*.28)@rotx(-.08)),.150*es,gx,gy,ps,line=2.8,blink=blink,lc=(.47,.80,1.))
    # one toe on the nose, the other foot in the air
    a=ap(r,V3(.09,.18,0));b=ap(G,V3(0,.08,-.02));o.append(tube(bez(a,(a+b)/2+V3(.05,0,.03),b),.060*k,md.MB,**f));o.append(I('mfoot',G@T(0,.0,-.02)@R(rotx(.10)),**f))
    q=V3(-.52-.10*kick,.38+.16*math.sin(t*19)*kick,.10);a=ap(r,V3(-.12,.18,0));b=ap(G,q);o.append(tube(bez(a,(a+b)/2+V3(-.02,.14*k,.1*k),b),.060*k,md.MB,**f));o.append(I('mfoot',G@T(*q)@R(rotz(-.9)@rotx(-.3)),**f))
    h=ap(G,V3(.50+.03*pull*math.sin(t*50),.66+.05*pull*math.sin(t*43),.34)) if hold is None else ap(G,hold)
    for g in(-1,1):
        a=ap(r,V3(g*.15,.64,.05));b=h+V3(-.075*g*0,(.10 if g<0 else -.04)*k,.02);o.append(tube(bez(a,(a+b)/2+V3(g*.05,-.10 if g<0 else .02,.16)*k,b),.052*k,md.MB,**f));o.append(I('blob',T(*b)@Sc(.095*k),(1,.60,.70),(.75,.55,.75),3.4*LK[0],C_,rim=.3))
    u=np.linspace(0,1,24);P=np.array([ap(r,V3(-.20-.55*x-.15*x*x,.18+(.15+1.0*wind)*x*x+.10*math.sin(x*6-t*24)*x,-.18-.1*x)) for x in u]);o.append(tube(P,np.linspace(.040,.016,24)*k,md.MP,**F((.75,.55,.75),3.0)))
    if sw: o+=drops(hd,((-.50,.18,.1),(.52,.22,.1),(-.55,-.10,.1),(.5,-.12,.1)),t,.042)
    return o,h
CSH=(.50,.42,.78);NOSE=V3(0,.02,.80)
def cat(G,t,o_=0,p=.6,hy=0,hz=0,gx=0,gy=.5,ps=.6,es=1.,lid=0,blink=0,st=1.,claws=1,puff=0,teng=None,tail=0,tear=0):
    f=F(CSH,4.8);k=sc3(G);r=G@Sc(1/math.sqrt(st),st,1/math.sqrt(st));o=[I('cbody',r,**f)]
    i=int(round(c01(o_)*(md.NC-1)));hd=r@T(0,2.02,.10)@R(rotz(hz)@roty(hy)@rotx(-p));o.append(I('ct%d'%i,hd,**f))
    if i: o.append(I('cf%d'%i,hd,**F((.80,.72,.86),2.6,.2)))
    if i: cy,a,b=md.mouthc(i/(md.NC-1.));tn=teng if teng is not None else 0;o.append(I('ctong',hd@T(.10*tn,cy-b*.55+.02*math.sin(t*22),.48+.22*c01(tn))@R(rotx(.25-.5*c01(tn)))@Sc(1,1,1.05),**F((.78,.46,.72),3.2,.4,spec=.5)))
    else:
        for g in(-1,1): P=np.array([ap(hd,V3(g*x,-.20-.085*math.sin(min(1,x/.30)*pi)-0,z)) for x,z in zip(np.linspace(.0,.36,11),md.surf(md.chead(0),[(x,-.20-.085*math.sin(min(1,x/.30)*pi)) for x in np.linspace(.0,.36,11)],2)+.012)]);o.append(tube(P,.024*k,(46,14,70),shade=(1,1,1),line=0,flags=FL,rim=0))
    o.append(I('blob',hd@T(0,-.07,md.surf(md.chead(0),[(0,-.07)],2)[0])@Sc(.115,.075,.07),(1,.42,.60),(.75,.5,.7),3*LK[0],C_,rim=.4,spec=.5))
    for g in(-1,1): o+=eye(hd@T(g*.40,.24,.56)@R(roty(g*.38)@rotx(-.18)),.27*es,gx-g*.35*(gy>.3)*(abs(gx)<.2),gy,ps,lid,g*-.35,(.36,.21,.63),CSH,3.6,blink,ec=(1.,.90,.22))
    for g in(-1,1):
        for j in range(3): a=ap(hd,V3(g*.42,-.22-.07*j,.62));b=ap(hd,V3(g*1.25,-.12-.20*j+.04*math.sin(t*30+j)*puff,.62));o.append(tube(np.linspace(a,b,6),np.linspace(.014,.005,6)*k,(240,225,255),shade=(1,1,1),line=0,flags=FL,rim=0))
        a=ap(r,V3(g*.34,1.05,.18));b=ap(G,V3(g*.46,.20,.26));o.append(tube(bez(a,(a+b)/2+V3(g*.12,0,.12)*k,b),np.linspace(.20,.15,18)*k,md.CV,**f));o.append(I('cpaw',G@T(g*.46,.06,.28)@R(rotx(.42)@roty(g*.15)),**f))
        if claws>0: o.append(I('claw',G@T(g*.46,.06,.28)@R(rotx(.42)@roty(g*.15))@Sc(1.1,.3+.75*claws,1+.2*claws),**F((.8,.75,.85),2.2,.2)))
    u=np.linspace(0,1,30);P=np.array([ap(G,V3(-.45-.75*x+.10*math.sin(x*5-t*9)-.25*math.sin(x*3),.30+1.35*x**1.3,-.40)) for x in u]);o.append(tube(P,(np.linspace(.13,.07,30)+.16*puff*np.sin(np.linspace(.1,pi,30)))*k,np.where((np.sin(u*26)>.4)[:,None],V3(60,30,112),md.CV),**f))
    if tear: o+=drops(hd,((-.62,.12,.55),(.62,.12,.55),(-.75,-.05,.45),(.75,-.05,.45)),t,.07,2.2)
    return o,hd
BSH=(.60,.70,.92)
def bear(G,t,m='bteeth',gx=0,gy=.6,ps=.55,es=1.,lid=0,blink=0,black=0,frz=0,st=1.,hz=0,hx=0,tw=0):
    c=(1,1,1) if not black else (.33,.28,.42);f=dict(col=c,**F(BSH if not black else (.6,.55,.8),5.,.4 if not black else .15));k=sc3(G);r=G@Sc(1/math.sqrt(st),st,1/math.sqrt(st));o=[I('bbody',r,**f)];sh=.03*math.sin(t*47)*tw
    hd=r@T(sh,2.72,.18)@R(rotz(hz+sh)@rotx(hx));o+=[I('bhead',hd,**f),I(m,hd,line=0,flags=FL,rim=0)]
    if frz: o+=[I('frizz',hd@T(0,.12,-.12)@Sc(1.22*frz),**f),I('frizzb',r@T(0,1.25,-.25)@Sc(1.12*frz,1.08*frz,.8),**f)]
    for g in(-1,1):
        o+=eye(hd@T(g*.33,.08,.60)@R(roty(g*.30)@rotx(-.12)),.200*es,gx,gy,ps,lid,-g*.45,c,BSH,3.4,blink)
        o.append(I('bfoot',G@T(g*.52,.02,.18)@R(roty(g*.3)),**f))
        a=ap(r,V3(g*.80,1.95,.05));b=ap(G,V3(g*.80+sh,3.36+sh,.52));o.append(tube(bez(a,(a+b)/2+V3(g*.80,-.15,.25)*k,b),np.linspace(.34,.24,18)*k,md.BW,**f));o.append(I('bhand',T(*b)@R(G[:3,:3]/k)@R(rotz(g*.45)@rotx(.3))@Sc(k),**f))
    return o,hd
ESH=(.60,.42,.72)
def elephant(G,t,trunk=0,cheek=0,gx=0,gy=.6,ps=.6,es=1.,lid=0,blink=0,o_=0,flap=0,st=1.,hz=0,hx=0,sw=1,wob=1):
    """trunk: 0 hangs and curls up, 1 pulled in (about to sneeze), 2 blown out"""
    f=F(ESH,5.4);k=sc3(G);r=G@T(0,.0,0)@Sc(1/math.sqrt(st),st,1/math.sqrt(st));o=[I('ebody',r,**f),I('efoot',G,**f),I('efoot',r@T(-1.05,1.10+.10*math.sin(t*7)*wob,.55)@R(rotz(-.95)@rotx(-.55)),**f)]
    hd=r@T(0,3.72,.20)@R(rotz(hz)@rotx(hx));o.append(I('ehead',hd@Sc(1+.10*cheek,1,1+.05*cheek),**f))
    for g in(-1,1):
        o.append(I('ear',hd@T(g*.62,.10,-.15)@R(roty(g*(-.25+.55*flap+.10*math.sin(t*6)))@rotz(g*.12))@Sc(g*1.05,1.05,1),**f))
        o+=eye(hd@T(g*.42,.18,.66)@R(roty(g*.38)@rotx(-.12)),.235*es,gx,gy,ps,lid,-g*.4,(1,.47,.69),ESH,3.8,blink)
        o.append(I('tusk',hd@T(g*.42,-.36,.66),**F((.82,.74,.86),3.,.3)))
        if cheek>.05: o.append(I('blob',hd@T(g*.66,-.28,.50)@Sc(.40*cheek+.05,.36*cheek+.05,.34*cheek+.05),(1,.42,.64),ESH,4*LK[0],C_,rim=.4))
        a=ap(r,V3(g*.95,2.70,.10));w=.18*math.sin(t*(13 if wob else 5)+g*1.2)*(.4+wob);b=ap(r,V3(g*2.15,2.55+w+.3*(g>0),.45));o.append(tube(bez(a,(a+b)/2+V3(0,.25,.1)*k,b),np.linspace(.44,.36,18)*k,md.EP,**f));o+=[I('blob',T(*(b+V3(g*.12,dy,.16)*k))@Sc(.13*k),(1,.94,.84),(.8,.7,.8),2.6*LK[0],C_,rim=0) for dy in(-.18,.0,.18)]
    n=26;u=np.linspace(0,1,n)
    A0=np.c_[.95*np.sin(u*2.6)*u+.10*np.sin(t*5)*u,-.15-1.05*np.sin(u*2.35)+0*u+.95*u**3,.90+.62*u];A1=np.c_[.18*np.sin(u*9),-.14+.10*u-.05*np.sin(u*9),.90+.60*u];A2=np.c_[.10*np.sin(u*20-t*60)*u,-.16-.25*u+.05*np.sin(u*17-t*55),.90+1.9*u]
    P=A0+(A1-A0)*c01(trunk) if trunk<=1 else A1+(A2-A1)*c01(trunk-1);rad=np.linspace(.30,.155,n)*(1+.35*c01(trunk)*(trunk<=1));K=np.where((np.sin(u*42)>.72)[:,None],V3(224,84,146),md.EP);P=np.array([ap(hd,q) for q in P]);o.append(tube(P,rad*k,K,**f))
    if o_>0: o.append(I('eo',hd@Sc(1,1,1.0),line=0,flags=FL,rim=0))
    if sw: o+=drops(hd,((-1.0,.75,.35),(1.05,.7,.35),(-1.2,.4,.35),(1.2,.35,.35)),t,.085)
    return o,hd,P[-1]
WSH=(.52,.56,.88)
def whale(G,t,cheek=0,gx=0,gy=.7,ps=.5,es=1.,blink=0,st=1.,sw=1,fl=1.,lid=0):
    f=F(WSH,6.);r=G@Sc((1+.10*cheek)/math.sqrt(st),st,(1+.10*cheek)/math.sqrt(st));o=[I('whale',r,**f)]
    for g in(-1,1):
        a=.30+.40*math.sin(t*(17 if fl>.5 else 3)+(g>0)*1.)*fl;o.append(I('fin',r@T(g*1.42,4.55,.15)@R(rotz(g*(a+.55)))@Sc(g*1.,1,1),**f))
        o+=eye(r@T(g*.98,6.98,1.02)@R(roty(g*.72)@rotx(-.42)),.34*es,gx-g*.25,gy,ps,lid,-g*.4,(.17,.27,.75),WSH,4.4,blink)
        if cheek>.05: o.append(I('blob',r@T(g*1.45,6.10,.75)@Sc(.95*cheek+.05,.80*cheek+.05,.75*cheek+.05),(.30,.42,.92),WSH,5*LK[0],C_,rim=.4)) 
    o.append(I('fluke',G@T(0,.42,.05)@R(rotz(.06*math.sin(t*9))),**f))
    if sw: o+=drops(r,((-2.0,7.2,.8),(2.0,7.1,.8),(-2.2,6.5,.8),(2.2,6.4,.8),(-1.9,7.8,.8),(1.9,7.7,.8)),t,.13)
    return o
def bucket(G,t,slosh=1.):
    o=[I('bucket',G@T(0,.10,0),**F((.60,.45,.72),5.4,.4,spec=.5))];P=np.array([ap(G,V3(1.08*math.cos(a)*math.cos(-.95)*0+x,y,z)) for a,(x,y,z) in ((0,q) for q in [])]) if 0 else None
    # the handle hangs over to the right, the rope is tied to its middle
    a=np.linspace(0,pi,30);H=np.array([ap(G,V3(.10+1.42*math.sin(q),.10+1.05*math.sin(q),1.05*math.cos(q))) for q in a]);o.append(tube(H,.060,(236,240,250),**F((.62,.66,.86),3.8,.4,spec=.7)));kn=ap(G,V3(1.52,1.15,0));o.append(I('knot',T(*kn),**F((.72,.50,.55),3.6)))
    for i in range(7): w=(t*1.6+i/7.)%1;an=i*2.4;o.append(I('ball',G@T(math.cos(an)*(.75+.5*w),.15+1.1*w-1.5*w*w,math.sin(an)*(.6+.4*w)+.2)@Sc(.075*slosh+.001,.11*slosh+.001,.075*slosh+.001),(.50,.86,1),(.8,.9,1),2.4*LK[0],H_|NOSHADOW,rim=0,spec=.5))
    return o,kn
def bee(p,t,k=1.):
    G=T(*p)@R(roty(-.5))@Sc(k);o=[I('bee',G,**F((.66,.5,.6),3.)),I('blob',G@T(0,.02,.17)@Sc(.13),(1,.82,.14),(.7,.5,.6),2.6*LK[0],C_)]
    for g in(-1,1): o.append(I('bwing',G@T(g*.06,.08,-.02)@R(rotz(-g*(.7+.5*math.sin(t*150)))),shade=(.8,.9,1),line=1.6*LK[0],flags=H_|NOSHADOW,rim=0,emis=.4));o+=eye(G@T(g*.06,.05,.27),.062,0,-.3,.9,line=1.8)
    return o
# ---------------- the tower ----------------
def fall(t,t0): a=t-t0;return 0. if a<=0 else 44*a*a
FT=(DROP,DROP+.11,DROP+.22,DROP+.33,YANK)   # whale, elephant, bear, cat, mouse
def tower(t):
    """frames of all five, each on top of the one below"""
    if t>=CUT: t_=t-TEND;fl=0
    else: t_=t;fl=1
    q=.013*math.sin(t_*2*pi/1.7)+.006*math.sin(t_*2*pi/.85+1);q+=.030*osc(t_-SNAP,15,2.6)+.035*osc(t_-BANG,17,3)+.030*osc(t_-LAND,13,2.4)
    if DROP-1.0<t: q*=.35
    w=(.25,.7,1.3,2.0,2.4);sq=lambda h,a=.12,d=5,f=17:1-a*math.exp(-(t_-h)*d)*math.cos((t_-h)*f)*(t_>h)
    stw=sq(LAND,.055,3.5,14);ste=sq(LAND,.12)*(1-.07*io(seg(t_,INH,SN-.1))*(t_<SN)+.10*win(t_,SN,LAND,.04));stb=sq(LAND+.02,.12)*sq(CLAW,.05);stc=sq(LAND+.04,.14)*sq(SNAP+.02,.10)
    G=[];g=R(rotz(q*w[0]));G.append(g);g=g@T(0,7.96*stw,0)@R(rotz(q*w[1]));G.append(g);u=seg(t_,SN+.02,LAND);hop=1.25*4*u*(1-u)
    g=g@T(0,4.56*ste+hop,.15)@R(rotz(q*w[2]+.10*math.sin(u*pi)*(hop>0)));G.append(g);u2=seg(t_,SN+.03,LAND+.05);h2=.9*4*u2*(1-u2)
    g=g@T(0,3.30*stb+h2,.05)@R(rotz(q*w[3]-.12*math.sin(u2*pi)*(h2>0)));G.append(g)
    return G,dict(w=stw,e=ste,b=stb,c=stc)
def ropepath(h,kn,t,slack=0.,taut=0.):
    dy=h[1]-kn[1];X=[(h[0],h[1],h[2]),(h[0]+.62*(1-taut)+.03,h[1]-.35,h[2]+.05)]
    for u,x in((.87,2.0),(.74,2.45),(.60,3.0),(.45,3.05),(.30,2.75),(.14,2.15)): X.append((mix(x,kn[0]+(h[0]-kn[0])*u,taut)+slack*.5*math.sin(u*14+t*9)+.025*math.sin(t*60+u*30)*(1-slack),kn[1]+dy*u,.7))
    X.append((kn[0],kn[1]+.05,kn[2]));return spl(X,150)
def rope(P,w=.085):
    u=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))];an=np.arange(18)*2*pi/18;tw=np.sin(u[:,None]*11+an[None]*2)>.35;K=np.where(tw[...,None],V3(206,130,44),V3(255,212,98));return tube(P,w,K,**F((.72,.52,.55),3.8,.25))
def cast(t,C):
    tl=t if t<CUT else t-TEND;fallc=t>=CUT;G,q=tower(t);G=[C@g for g in G];o=[]
    f=[0 if fallc else fall(t,x)*(4.5 if x==YANK else 1) for x in FT];D=lambda k,g:T(0,-f[k],0)@g
    cx,cy,ww=VIEW[:3];inn=lambda y0,y1:(y1+C[1,3]>-ww*.89-.8) and (y0+C[1,3]<ww*.89+.8)
    noticed=t>LOOK
    # whale and bucket
    down=io(seg(t,DROP-.42,DROP-.30))
    if fallc: kn=ap(C,V3(1.2,4,0))
    else:
        g0=D(0,G[0]);hit=math.exp(-max(0,t-LAND)*2.2)*(t>LAND);o_,kn=bucket(g0,t)
        if inn(-2,2): o+=o_
        if inn(0,8.2): o+=whale(g0,t,cheek=c01(.35+.75*hit),gy=mix(.75,-.9,down),gx=0,ps=.55-.15*hit,es=1.+.22*hit+.10*osc(t-LAND,30,6)+.2*down,blink=int(LAND<t<LAND+.10 or 7.28<t<7.36),st=q['w'],fl=1. if t<WIDE else .2)
        if inn(7.6,14): 
            sn=t-SN;tr=0. if t<INH else io(seg(t,INH,SN-.12)) if t<SN else 1+eo(seg(t,SN,SN+.07)) if t<LAND-.06 else 2-2*io(seg(t,LAND,LAND+.35));ih=io(seg(t,INH,SN-.10))*(t<SN);bz=win(t,BEE+.1,INH+.02,.12)
            oe,hd,tip=elephant(D(1,G[1]),t,trunk=tr,cheek=ih,gx=mix(.0,.75,bz),gy=mix(mix(.7,-.55,bz),-.9,down),ps=mix(.62,.5,ih),es=1+.15*bz+.2*down,lid=.0,blink=int(SN-.16<t<SN+.16),flap=-.8*ih+1.1*win(t,SN,LAND+.2,.05),st=q['e'],hx=-.22*ih+.30*win(t,SN,LAND+.1,.05,.2),o_=0,wob=1 if t<WIDE else .15);o+=oe;_c['tip']=(tip,hd)
            if BEE-.2<t<SN+.3:
                a=eo(seg(t,BEE-.2,BEE+.25));p0=ap(D(1,G[1]),V3(2.7,5.6,2.2));p1=tip+V3(.0,.20,.05);p=mix(p0,p1,a)+V3(.07*math.sin(t*21)*(1.2-a),.05*math.sin(t*27),0)
                if t>INH: p=p+V3(.10*ih*math.sin(t*30),.12*ih,0)
                if t>SN: p=p+V3(.5,-.4,3.5)*(t-SN)*9
                o+=bee(p,t,1.35)
        if inn(12,17.5):
            bl=t>BANG+XR-.02;dz=bl and t<BANG+1.2
            oo,_=bear(D(2,G[2]),t,m='bo' if bl else 'bteeth',gx=0 if dz else .0,gy=-.05 if dz else mix(.75,-.9,down),ps=.35 if dz else .55,es=(1.2 if dz else 1.+.15*(t>DARK))+.2*down,lid=0 if bl else .30*(t<DARK),blink=int(BANG+.62<t<BANG+.70 or BANG+.80<t<BANG+.88),black=int(bl),frz=(1+.5*osc(t-BANG-XR+.05,22,7)) if bl else 0,st=q['b'],tw=int(CLAW<t<BANG));o+=oo
    # cat and mouse
    bite=t>=SNAP and t<SNAP+.16 and not fallc
    if fallc: a=seg(t,CUT,TEND);op=mix(.35,.85,io(seg(t,CUT+.25,TEND)));pit=.62;gyc=.7
    else:
        op=keys(t,(0,.85),(.5,.62),(TOB+.1,.62),(GAPE,.62),(SNAP-.10,1.),(SNAP-.02,1.),(SNAP+.03,0),(CLAW-.03,0),(CLAW+.05,.8),(TOC+.3,.45),(BANG,.4));op=float(op);pit=mix(.62,.62,0);gyc=.7
    up=ei(1-seg(t,CUT,CUT+.62))*5.5 if fallc else 0
    gc=T(0,-up,0)@D(3,G[3]);scared=0 if fallc else io(seg(t,CLAW,CLAW+.08));tn=.5+.5*math.sin(tl*7) if (t<GAPE or fallc) else 0
    if inn(15,20) or fallc:
        ka=dict(o_=op,p=pit-.10*(scared)*(t<TOC+1),gx=0,gy=gyc if fallc or not down else mix(gyc,-.9,down),ps=mix(.95,.42,scared),es=1.+.15*scared+.05*osc(tl-SNAP,20,5),claws=scared,puff=scared,st=q['c'],teng=tn,lid=.32*(1-scared),blink=int(SNAP<=t<SNAP+.12),tear=int(CLAW<t<WIDE))
        if t>WIDE: ka.update(puff=0,claws=.3)
        co,hd=cat(gc,tl,**ka);o+=co
    else: _,hd=cat(gc,tl,o_=op,p=pit,st=q['c']);
    base=ap(hd,V3(0,.02,.80));mg=T(base[0],base[1]+up+f[3]-f[4],base[2]) if t>DROP or fallc else T(*base)
    if fallc: mg=T(0,.10*math.sin(tl*31)*(1-seg(t,CUT+.4,TEND)),0)@mg
    u=seg(t,SNAP-.07,CLAW);hop=1.15*4*u*(1-u) if not fallc else 0;mg=mg@T(0,hop,0)
    wind=1. if fallc else max(1-io(seg(t,.35,1.1)),.6*win(t,SNAP,CLAW,.08),0)
    M_=dict(m='mscr',gx=-.15,gy=-.75,ps=.42,es=1.28,wind=wind,kick=1.,pull=1.,hy=.10,lean=.05*math.sin(tl*11))
    if not fallc and MSE-.3<t:   # he has seen the rope
        l=io(seg(t,LOOK,LOOK+.10));c=io(seg(t,CAM_,CAM_+.08));rl=1-io(seg(t,CAM_-.05,CAM_+.1))
        M_.update(m='mscr' if t<LOOK-.05 else 'mo',gx=mix(mix(0,.85,l),0,c),gy=mix(mix(-.3,-.75,l),.0,c),ps=mix(mix(.6,.5,l),.42,c),es=1.15+.22*c+.1*osc(t-CAM_,30,7),hy=mix(.55*l,0,c),hx=mix(.18*l,0,c),pull=.4,kick=.15,wind=0,lean=0,sw=int(t<LOOK),blink=int(CAM_+.16<t<CAM_+.23 or ALONE+.24<t<ALONE+.32))
        if t>WIDE: M_.update(sw=0,gy=mix(-.0,-.9,win(t,ALONE-.02,ALONE+.20,.05)))
    if t>YANK-.02 and not fallc: M_.update(m='mscr',st=1.25,wind=1)
    om,h=mouse(mg,tl,**M_)
    if inn(17.5,22) or fallc: o+=om
    if fallc: P=spl([h,h+V3(.62,-.35,.05),h+V3(1.25,-1.9,-.2),h+V3(1.55,-4.5,-.4),h+V3(1.6,-8,-.5)],90)
    else: P=ropepath(h,kn,t,slack=win(t,DROP+.05,YANK,.2,.1)*.5*(1-c01(f[0]/20)),taut=c01(f[0]/14))
    n=np.abs(P[:,1])<ww*.89+2.;ix=np.nonzero(n)[0]
    if len(ix)>4: o.append(rope(P[max(0,ix[0]-1):ix[-1]+2],.085 if t<WIDE else .11))
    # smoke from the bear, spray from the sneeze, dust of the landing
    if BANG+XR-.05<t<BANG+1.6:
        a=t-BANG-XR+.05
        for i in range(9): w=(a*1.3+i/9.)%1;o.append(I('puff',G[2]@T((-.9+.225*i)+.15*math.sin(w*7+i),3.0+1.8*w,.5)@Sc((.10+.26*w)*min(1,(1-w)*4)),(.42,.38,.50),(.7,.7,.85),2.6*LK[0],H_|NOSHADOW,rim=0))
    if SN<=t<SN+.36:
        a=t-SN;g=np.random.default_rng(6);tip,hd=_c['tip']
        for i in range(26): v=V3(g.normal()*1.1,g.normal()*.9-.2,g.uniform(1.2,3.));o.append(I('ball',T(*(tip+v*a*5))@Sc(g.uniform(.05,.13)*(1+2*a)),(.62,.92,1),(.8,.9,1),2.4*LK[0],H_|NOSHADOW,rim=0,spec=.5))
    if LAND<=t<LAND+.5:
        a=(t-LAND)/.5;b=ap(G[2],V3(0,.05,.3))
        for i in range(12): an=i/12*2*pi;o.append(I('puff',T(*(b+V3(math.cos(an)*(.8+1.2*eo(a)),.12+.3*a,math.sin(an)*.8+.3)))@Sc(.26*math.sin(pi*min(1,a*.85+.15))+.01),(1,.95,.98),(.8,.7,.9),3*LK[0],H_|NOSHADOW,rim=0))
    return o,G,dict(h=h,kn=kn,P=P)
# ---------------- camera: x, y, width of the picture, pitch ----------------
VIEW=[0,0,3.,.0]
def cam(t):
    A_=(19.12,2.75,.10)
    if t>=CUT: return keys(t,(CUT,(19.35,3.6,.05)),(TEND,A_))
    if t<UPR: return keys(t,(0,A_),(TOB,(19.0,2.8,.10)),(GAPE,(18.75,3.25,.12)),(SNAP-.1,(18.80,3.05,.12)),(SNAP+.10,(18.85,3.6,.10)),(TOC,(18.3,3.7,.06)),(TOC+.36,(15.55,4.3,.0)),(DARK,(15.5,4.1,.0)),(BANG,(15.5,4.0,0)),(BANG+.08,(15.7,5.0,0)),(TOD,(15.5,4.6,0)),(TOD+.38,(11.9,6.0,.0)),(INH,(11.9,5.7,.0)),(SN-.03,(12.0,5.1,.0)),(SN+.10,(12.9,7.0,.0)),(LAND,(12.5,6.9,.0)),(TOE,(11.6,6.6,.0)),(TOE+.34,(6.75,5.6,.0)),(TOF,(6.6,5.3,.0)),(TOF+.52,(-.35,4.6,.24)),(UPR,(-.55,4.3,.30)))
    if t<WIDE:
        u=seg(t,UPR,MSE);return keys(t,(UPR,(-.55,4.3,.30)),(UPR+.16,(1.2,5.2,.1)),(MSE-.06,(18.6,4.6,.05)),(MSE+.08,(19.15,2.75,.05)),(LOOK,(19.15,2.7,.05)),(CAM_,(19.2,2.6,.05)),(WIDE,(19.25,2.45,.05)))
    return keys(t,(WIDE,(19.25,2.45,.05)),(WIDE+.42,(9.35,13.6,.0)),(DROP,(9.35,13.4,.0)),(ALONE-.05,(16.6,8.0,.0)),(ALONE+.16,(19.2,2.9,.0)),(YANK,(19.2,2.7,0)),(CUT,(19.1,2.75,0)))
FOV=.42
def shk(t):
    v=np.zeros(2)
    for h,a,d in((SNAP,26,9),(CLAW,22,8),(BANG,70,6),(SN,40,8),(LAND,75,6),(MSE,46,8),(DROP,16,5),(YANK,40,6)):
        if 0<=t-h<1.2: v+=a*math.exp(-(t-h)*d)*np.array([math.sin((t-h)*83+1),math.cos((t-h)*71)])
    r=3*(t<TOB)+7*seg(t,CUT,CUT+.1)*(1-.57*seg(t,CUT+.3,TEND))+3*win(t,INH,SN)+4*win(t,GAPE,SNAP);tl=t if t<CUT else t-TEND;return v+r*np.array([math.sin(tl*97),math.cos(tl*83)])
def setup(t):
    y,ww,p=cam(t);G,_=tower(t);ys=np.array([g[1,3] for g in G]+[20.]);xs=np.array([g[0,3] for g in G]+[G[3][0,3]-2.9*G[3][0,1]*-1*-1]);x=float(np.interp(y,ys,xs))+.12*(ww<5)*(y>17)+.5*seg(t,WIDE,WIDE+.4)*(1-seg(t,DROP,ALONE))
    if t>=CUT: x=.12
    VIEW[:]=[x,y,ww,p];LK[0]=min(1.15,max(.42,(4.6/ww)**.75));sh=shk(t);h=ww*16/9;ro=.05*math.sin((t if t<CUT else t-TEND)*2*pi/1.7+.5)*(ww<9)*(1-win(t,DARK,BANG))
    f=s.cam_frame([0,0,.2],h/2/math.tan(FOV/2),p,.0,FOV,46,ext=max(4.5,h*.62),light=(-.45,.70,.72),shake=sh,roll=ro);f.R=1e-4;return f,x,y,ww,sh,ro
# ---------------- sky ----------------
_c={};PX=88;X0,X1,Y0,Y1=-13.,13.,-10.,28.
BANDS=[(28,(150,16,60)),(23,(226,38,52)),(20,(255,96,40)),(18,(255,140,48)),(17.2,(240,70,96)),(16.6,(120,36,120)),(15.6,(44,28,92)),(13.6,(34,34,104)),(12.9,(20,96,140)),(11,(16,176,178)),(9,(70,216,196)),(7.8,(120,226,236)),(5,(74,190,255)),(1,(110,208,255)),(-1.5,(150,224,255)),(-4,(90,176,246)),(-10,(30,104,210))]
def sky():
    if 'sky' in _c: return _c['sky']
    H=int((Y1-Y0)*PX);W=int((X1-X0)*PX);yy=Y1-(np.arange(H)+.5)/PX;b=BANDS[::-1];im=np.stack([np.interp(yy,[a for a,_ in b],[c[k] for _,c in b]) for k in range(3)],1)[:,None].repeat(W,1).astype(np.float32)
    Y,X=np.mgrid[0:H,0:W].astype(np.float32);wx=X/PX+X0;wy=Y1-Y/PX;an=np.arctan2(wy-18.6,wx);r=np.hypot(wx,wy-18.6);ray=np.clip(.5+np.sin(an*13)/13*r*PX*.8,0,1)*np.clip(1-r/9,0,1)*np.clip((wy-17.2)/.8,0,1);im+=ray[...,None]*np.array([20,70,40]);im+=np.clip(1-r/3.2,0,1)[...,None]**1.5*np.array([10,90,60])*np.clip((wy-17)/.8,0,1)[...,None]
    g=np.random.default_rng(8);sp=lambda x,y:(int((x-X0)*PX*16),int((Y1-y)*PX*16))
    def cloud(x,y,w,c,d,n=9):
        q=[(x+g.uniform(-1,1)*w,0,g.uniform(.24,.42)*w*(1-.45*abs(i/(n-1)*2-1))) for i in range(n)];q=[(x+(i/(n-1)*2-1)*w,y+g.uniform(0,.22)*w*(1-abs(i/(n-1)*2-1)),k) for i,(_,_,k) in enumerate(q)]
        for a,b_,k in q: cv2.circle(im,sp(a,b_),int(k*PX*16),d,-1,cv2.LINE_AA,4)
        for a,b_,k in q: cv2.circle(im,sp(a-.05*w,b_+.09*w),int(k*.84*PX*16),c,-1,cv2.LINE_AA,4)
    for x,y,w in((-5.4,21.5,1.8),(5.6,20.6,2.),(-4.2,18.3,1.2),(4.6,17.9,1.4),(-9,19.6,2.2),(9.4,22.4,2.2),(-2.1,21.6,.5),(2.6,19.5,.45)): cloud(x,y,w,(255,186,110),(246,112,84))
    for i in range(26): x=g.uniform(-9,9);cloud(x,g.uniform(16.2,17.0),g.uniform(1.,1.9),(96,72,150),(58,40,112))
    for x,y,w in((-3.6,14.9,1.3),(3.9,15.4,1.4),(-6.6,14.2,1.8),(7.2,14.3,1.9)): cloud(x,y,w,(66,60,140),(42,36,104))
    for i in range(16): x=g.uniform(-9,9);cloud(x,g.uniform(12.9,13.4),g.uniform(.8,1.5),(70,120,176),(40,78,138))
    for x,y,w in((-4.3,11.7,1.),(4.8,10.3,1.2),(-6.8,9.4,1.6),(7.4,12.,1.4),(-4.6,8.0,.9)): cloud(x,y,w,(196,250,240),(110,214,206))
    for x,y,w in((4.4,7.2,1.1),(-4.4,5.6,1.3),(5.8,4.3,1.7),(-6.6,2.8,1.9),(3.6,1.9,.7),(-3.3,.7,.8),(7.6,.6,1.6)): cloud(x,y,w,(255,255,255),(196,230,255))
    for i in range(46): y=-2.6-7*g.random()**.8;k=(1.1+y*-.02)*(.35+.5*max(0,(y+10)/8));cloud(g.uniform(-10,10),y,k*.8,(226,244,255),(150,204,250),7)
    im=np.clip(im,0,255);_c['sky']=im.astype(np.uint8);return _c['sky']
def backdrop(x,y,ww,roll,sh,W,H,t):
    k=ww/W*PX;c,q=math.cos(roll),math.sin(roll);px=np.array([W/2+sh[0]*W/1080,H/2+sh[1]*W/1080]);dr=.10*math.sin(t*.9) if t<CUT else .1*math.sin((t-TEND)*.9)
    M_=np.float32([[k*c,k*q,0],[-k*q,k*c,0]]);M_[:,2]=[(x*.55+dr-X0)*PX-M_[0,:2]@px,(Y1-y)*PX-M_[1,:2]@px];return cv2.warpAffine(sky(),M_,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
def rush(t):   # how fast the air goes by, 0..1
    return max(1-io(seg(t,.10,1.0)),io(seg(t,YANK,CUT)))if t<CUT else 1.
def wind(im,t,front=0):
    a=rush(t)
    if a<.02: return im
    H,W=im.shape[:2];tl=t if t<CUT else t-TEND;g=np.random.default_rng(5+front);ov=np.zeros((H,W),np.uint8);n=11 if front else 34
    for i in range(n):
        x=g.random();x=(x*.24 if x<.5 else 1-(1-x)*.24)*1. if front else x
        v=g.integers(3,6)*(1.5 if front else 1);L=g.uniform(.18,.5);w=g.uniform(.003,.010)*(1.7 if front else 1);y=(g.random()-tl*v/1.36*1.36)%1.7-.35;X=x*W;Y=y*H;cv2.fillConvexPoly(ov,np.int32([((X-w*W)*16,Y*16),((X)*16,(Y-L*H*.5)*16),((X+w*W)*16,Y*16),(X*16,(Y+L*H*.5)*16)]),255,cv2.LINE_AA,4)
    A=(ov.astype(np.float32)/255*a*(.75 if front else .5))[...,None];return im*(1-A)+np.array([255,236,176],np.float32)*A
def bolt(im,p0,p1,seed,k):
    g=np.random.default_rng(seed);n=9;P=[np.array(p0)*(1-u)+np.array(p1)*u+np.array([g.normal()*k*3.2*math.sin(pi*u)*1.4,0]) for u in np.linspace(0,1,n)]
    for w,c in((3.2,(120,60,255)),(1.9,(255,236,90)),(.9,(255,255,255))):
        for i in range(n-1): d=norm(P[i+1]-P[i]);q=np.array([-d[1],d[0]])*k*w*(1-.35*i/n);cv2.fillConvexPoly(im,np.int32([(P[i]+q)*16,(P[i]-q)*16,(P[i+1]-q*.9)*16,(P[i+1]+q*.9)*16]),c,cv2.LINE_AA,4);cv2.circle(im,tuple(np.int32(P[i+1]*16)),int(k*w*.95*16*(1-.35*i/n)),c,-1,cv2.LINE_AA,4)
def bones(G,k,face,yh):   # white bones in front of a black body
    z=2.2;o=[];fl=dict(shade=(1,1,1),line=0,flags=FL,rim=0);W=(255,255,255);o.append(I('skull',G@T(0,yh,z)@Sc(k),(1,1,1),(1,1,1),0,FL))
    o.append(tube(np.linspace(ap(G,V3(0,yh-k*.7,z)),ap(G,V3(0,.5,z)),8),.075*k,W,**fl))
    for i in range(4):
        y=yh-k*(1.05+.33*i)
        if y>.4: a=np.linspace(-1,1,15);o.append(tube(np.array([ap(G,V3(x*k*(.80-.06*i),y-.16*k*x*x,z)) for x in a]),.055*k,W,**fl))
    return o
def base(t):
    f,x,y,ww,sh,ro=setup(t);H,W=s.GH,s.GW;C=T(-x,-y,0);_tn[0]=0;ins,G,q=cast(t,C);bg=backdrop(x,y,ww,ro,sh,W,H,t);xr=BANG<=t<BANG+XR and int((t-BANG)*30+.01)%4<2
    if xr:
        for i in ins: i['flags']=int(i['flags'])|FLAT;i['col']=(.0,.0,.0);i['emis']=0;i['spec']=0
        ins+=bones(G[2],.95,0,2.75)+bones(G[3],.95,0,2.1)
        for g in(-1,1): ins.append(tube(np.array([ap(G[2],V3(g*.75,1.85,2.2)),ap(G[2],V3(g*1.42,2.45,2.2)),ap(G[2],V3(g*.82,3.3,2.2))]),.10,(255,255,255),shade=(1,1,1),line=0,flags=FL,rim=0))
        bg=np.empty_like(bg);bg[:]=(255,238,70) if int((t-BANG)*30+.01)%8<4 else (120,240,255)
    if TOF+.3<t<UPR+.1: bg=plane2(bg,(t-TOF-.3)/.95,-(y+.4)*W/ww*.35)
    bg=wind(bg,t)
    st_=win(y,12.6,16.9,.8) if ww<9 and t<TOE else 0
    if st_>.05 and not xr: bg=rain(bg,t,st_,0)
    im,he=s.render(f,ins);h=he.astype(np.float32)[...,None]/255;a=im.astype(np.float32);e=(h>0)&(h<1);a=np.where(e,cv2.erode(im,np.ones((3,3),np.uint8)).astype(np.float32),a);im=bg*(1-h)+a*h
    im=wind(im,t,1)
    if st_>.05 and not xr: im=rain(im,t,st_,1)
    pj=lambda P:np.array([f.cx+f.focal*(P-np.array(f.cam[:]))@np.array(f.r[:])/((P-np.array(f.cam[:]))@np.array(f.f[:])),f.cy-f.focal*(P-np.array(f.cam[:]))@np.array(f.u[:])/((P-np.array(f.cam[:]))@np.array(f.f[:]))])
    im=np.ascontiguousarray(np.clip(im,0,255).astype(np.uint8))
    if DARK<t<BANG: d=io(seg(t,DARK,DARK+.10));im=(im*(1-d*np.array([.62,.60,.40]))).astype(np.uint8).copy()
    if BANG<=t<BANG+.24: bolt(im,(W*.72,-H*.05),pj(ap(G[3],V3(.1,2.7,.4))),int((t-BANG)*30+.01)//2,W*.011)
    for h_,P,r in((SNAP,ap(G[3],V3(0,2.1,1.6)),1.15),(LAND,ap(G[2],V3(0,.0,1.2)),2.4),(SN,_c.get('tip',(V3(0,0,0),0))[0],1.8)):
        a=t-h_
        if -1e-6<=a<.10 and VIEW[2]<9: bang(im,pj(P),r*W/ww,a,int(h_*7))
    return im
def plane2(bg,u,dy):   # an airliner far below, seen from above
    H,W=bg.shape[:2];im=np.ascontiguousarray(np.clip(bg,0,255).astype(np.uint8));k=W*.00115;c=np.array([W*(-.15+1.25*u),H*(.90-.13*u)]);an=-.24;R_=np.array([[math.cos(an),-math.sin(an)],[math.sin(an),math.cos(an)]])
    body=[(130,0),(118,-10),(90,-15),(-100,-13),(-130,-5),(-130,5),(-100,13),(90,15),(118,10)];wg=[(40,0),(-30,-125),(-52,-125),(-25,0),(-52,125),(-30,125)];tl=[(-95,0),(-128,-48),(-142,-48),(-125,0),(-142,48),(-128,48)]
    for off,cs in(((26,70),((92,160,214),)*3),((0,0),((226,234,250),(255,96,80),(255,255,255)))):
        for P,cc in((wg,cs[0]),(tl,cs[1]),(body,cs[2])):
            q=[(R_@np.array(p)+off)*k+c for p in P];Q=np.int32(np.array(q)*16)
            if off[0]==0: cv2.polylines(im,[Q],True,(50,30,70),max(2,int(W*.009)),cv2.LINE_AA,4)
            cv2.fillPoly(im,[Q],cc,cv2.LINE_AA,4)
    return im.astype(np.float32)
def rain(im,t,k,front):
    H,W=im.shape[:2];g=np.random.default_rng(int(t*30+.01)*2+front);ov=np.zeros((H,W),np.uint8)
    for i in range(26 if front else 70): x=g.random()*1.2-.1;y=g.random()*1.2-.1;L=g.uniform(.04,.10)*(1.6 if front else 1);cv2.line(ov,(int(x*W*16),int(y*H*16)),(int((x-L*.35)*W*16),int((y+L)*H*16)),255,max(1,int(W/1080*(4 if front else 2.4))),cv2.LINE_AA,4)
    A=(ov.astype(np.float32)/255*k*(.55 if front else .4))[...,None];return im*(1-A)+np.array([190,214,255],np.float32)*A
def bang(im,p,r,a,seed=0,col=((255,255,255),(255,240,110),(255,70,120))):
    k=[1.0,1.18,1.02,.62][min(3,int(a*30+.01))];g=np.random.default_rng(seed+int(a*30+.01))
    for sc,c in((1.22,(70,16,48)),(1.12,col[2]),(.86,col[1]),(.52,col[0])):
        n=13;P=[(p[0]+math.cos(i*pi/n)*r*k*sc*(1. if i%2==0 else .56)*g.uniform(.86,1.14),p[1]+math.sin(i*pi/n)*r*k*sc*(1. if i%2==0 else .56)*g.uniform(.86,1.14)) for i in range(2*n)];cv2.fillPoly(im,[np.int32(np.clip(np.array(P),-3e4,3e4)*16)],c,cv2.LINE_AA,4)
# ---------------- the number ----------------
Wt=(255,255,255);Yl=(255,232,80);Rd=(255,76,76);Cy=(110,240,255)
def text(tx,sz,co):
    if (tx,sz,co) not in _c:
        im=Image.new('RGBA',(1300,420),(0,0,0,0));ImageDraw.Draw(im).text((650,210),tx,font=ImageFont.truetype(md.FONT,sz),anchor='mm',fill=co,stroke_width=max(10,sz//7),stroke_fill=(44,14,60,255));_c[tx,sz,co]=np.asarray(im).astype(np.float32)
    return _c[tx,sz,co]
def put(im,tx,sz,co,yy,k=1.,rot=0,al=1.):
    H,W=im.shape[:2];k=k*W/1080;M_=cv2.getRotationMatrix2D((650,210),-rot,k);M_[:,2]+=np.array([W*.5-650,H*yy-210]);q=cv2.warpAffine(text(tx,sz,co),M_,(W,H),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR);h=int(H*.30);A=q[:h,:,3:]/255*al;im=im.copy();im[:h]=(im[:h]*(1-A)+q[:h,:,:3]*A).astype(np.uint8);return im
STEPS=[(-1,'0 KG',Yl),(TOB+.16,'20 G',Yl),(TOC+.20,'5 KG',Yl),(TOD+.22,'500 KG',Yl),(TOE+.18,'6 TONS',Rd),(TOF+.36,'150 TONS',Rd),(MSE,'150 TONS',Rd),(YANK+.02,'0 KG',Yl)]
def hud(im,t):
    if WIDE+.05<t<ALONE+.05: return im
    a,v,co=[q for q in STEPS if t>=q[0]-1e-6][-1];k=1+(.34-.08*(a==MSE))*math.exp(-(t-a)*10);im=put(im,'HOLDING',84,Wt,.055);return put(im,v,150,co,.124,k,3*math.sin(t*40)*(k-1)*6)
ZH=[(SNAP,.10),(CLAW,.07),(BANG,.14),(SN,.10),(LAND,.12),(MSE,.14),(CAM_,.07)]
def final(t):
    im=base(t);H,W=im.shape[:2];z=1.
    for h,am in ZH:
        a=t-h
        if 0<=a<.5: z=max(z,1+am*math.exp(-a*11))
    if any(-1e-6<=t-h<.032 for h in(BANG,LAND,MSE)): im=cv2.addWeighted(im,.4,np.full_like(im,255),.6,0)
    if z>1.002: im=cv2.warpAffine(im,np.float32([[z,0,W*.5*(1-z)],[0,z,H*.5*(1-z)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    dt=1/60.;ca=cam(t-dt) if t-dt>0 and not(t>=CUT>t-dt) else cam(t);cb=cam(t+dt) if not(t<CUT<=t+dt) else cam(t);sp=abs(cb[0]-ca[0])/cam(t)[1]*W*.55
    if WIDE+.3<t<CUT+.3: sp*=.15
    if sp>W*.012: n=int(sp)|1;im=cv2.blur(cv2.blur(im,(1,n)),(1,max(1,(n//2)|1)))
    if 'v' not in _c: Y,X=np.mgrid[0:H,0:W].astype(np.float32);_c['v']=(1-.18*np.clip(np.hypot((X/W-.5)*1.1,Y/H-.5)/.72,0,1)**2.6)[...,None].astype(np.float32)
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
