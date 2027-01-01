"""He just wants a hug. A cactus in a world of balloons: the dog, the elephant, the trees, the sun, and then he sits down on the planet.
The spiky thing that waves far away in the sky of every shot is the only one who can hug him back.
on(x,z) stands things on the planet; W(t) carries the whole planet with everything on it, hung from the point where the cactus sits, so it can fly off and shrink under him."""
import sys,math,subprocess,numpy as np,cv2,ctypes as ct
import models as md
import scene as s
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,norm
from PIL import Image,ImageDraw,ImageFont
FPS=30;pi=math.pi;V3=lambda *a:np.array(a,float);GLOSS=1024;H_=NOFOG|HERO;C_=H_|CAST;B_=C_|GLOSS;FL=H_|NOINK|FLAT|NOSHADOW
c01=lambda x:min(1.,max(0.,x));seg=lambda t,a,b:c01((t-a)/(b-a));io=lambda x:x*x*(3-2*x);eo=lambda x:1-(1-x)**3;ei=lambda x:x**3;mix=lambda a,b,u:a+(b-a)*u
osc=lambda a,w=24,d=8:0. if a<=0 else math.exp(-a*d)*math.sin(a*w)
win=lambda t,a,b,d=.1,e=None:min(io(seg(t,a,a+d)),1-io(seg(t,b-(e or d),b)))
def keys(t,*k):
    if t<=k[0][0]: return np.asarray(k[0][1],float)
    for (a,x),(b,y) in zip(k,k[1:]):
        if t<=b: return np.asarray(x,float)+(np.asarray(y,float)-np.asarray(x,float))*io((t-a)/(b-a))
    return np.asarray(k[-1][1],float)
from scipy.interpolate import CubicSpline
# ---------------- the clock ----------------
LUNGE=.78;HUG1=.98;POP1=1.48;LAND=1.86;PAN=2.30;BUB2=2.56;NO=2.80;LEAP=3.16;PSS=3.50;FLY=3.62;TP_=(3.86,3.99,4.12,4.25);SEE=4.40;SUN=4.86;BIG=5.36;NIGHT=5.82;SIT0=6.42;SIT=6.66;HISS=6.98;TAKE=7.30;WIDE=7.80;CUT2=8.80;LIMP=9.42
RISE=9.98;TURNB=10.40;ROAR=10.84;HUSH=11.30;SHY=11.46;FACE=12.00;HUGM=12.46;SQZ=12.72;POKE=13.22;LOOK=13.40;BANG=13.88;TEND=14.4;NF=432
RP=11.;CS=1.28;XS,ZS=2.35,-.9
# ---------------- helpers ----------------
_tn=[0];_sn=[0];_c={};EYES=[]
sc3=lambda G:abs(np.linalg.det(G[:3,:3]))**(1/3)
def setm(name,v,t): s.L.set_mesh(md.ID[name],len(v),v.ctypes.data_as(ct.c_void_p),len(t),t.ctypes.data_as(ct.c_void_p))
def tube(P,r,vc,seg=16,**f):
    i=_tn[0]%md.NT;_tn[0]+=1;v,t=md.tubemesh(P,r,vc,seg);setm('tube%d'%i,v,t);return I('tube%d'%i,T(),**f)
def spk(P,D,L,r,C=(255,246,214),tip=None,**f): i=_sn[0]%12;_sn[0]+=1;setm('spk%d'%i,*md.spikes(P,D,L,r,C,6,tip));return I('spk%d'%i,T(),**f)
def bez(a,b,c,n=18): u=np.linspace(0,1,n)[:,None];return a*(1-u)**2+2*b*u*(1-u)+c*u*u
def ap(M,p): return (M@np.r_[p,1.])[:3]
LK=[1.]
def eye(e,r,gx=0,gy=0,ps=1.,lid=0,lidr=0,lc=(1,1,1),ls=(.8,.6,.7),line=3.2,blink=0,ec=(1,1,1),wet=0):
    line*=LK[0]
    if blink: return [I('ball',e@Sc(r,r*1.05,r*.55),lc,ls,line,H_|NOSHADOW,rim=0)]+[I('blob',e@T(k*r*.17,blink*r*.25*(1-(k/5)**2)-blink*r*.1,r*.57)@Sc(r*.15,r*.11,r*.12),(.16,.07,.14),(1,1,1),0,FL) for k in range(-5,6)]
    g=e@T(gx*r*.42,gy*r*.42,r*.40)@R(roty(gx*.35)@rotx(-gy*.35));o=[I('ball',e@Sc(r,r*1.10,r*.60),ec,shade=(.84,.84,.97),line=line,flags=H_|NOSHADOW,rim=0)]
    o+=[I('ball',g@Sc(.52*r*ps,.62*r*ps,.27*r),(.10,.06,.15),(1,1,1),0,FL),I('ball',g@T(-.17*r*ps,.25*r*ps,.25*r)@Sc(.19*r*ps,.21*r*ps,.06*r),line=0,flags=FL),I('ball',g@T(.19*r*ps,-.24*r*ps,.24*r)@Sc(.09*r*ps,.09*r*ps,.05*r),line=0,flags=FL)]
    if wet: o.append(I('ball',e@T(0,-r*.80,r*.42)@Sc(r*.72,r*(.16+.03*math.sin(wet*9)),r*.18),(.62,.90,1),(1,1,1),0,FL))
    EYES.extend(o)
    if lid>0: o.append(I('lid',e@R(rotz(lidr))@T(0,r*1.12*(1-1.5*lid),0)@Sc(r*1.07,r*1.36,r*.74),lc,ls,line*.8,H_|NOSHADOW,rim=0));EYES.append(o[-1])
    return o
def F(sh,line,rim=.3,fl=C_,**k): return dict(shade=sh,line=line*LK[0],flags=fl,rim=rim,**k)
def BL(c,sh=(.66,.52,.80),line=4.,**k): return dict(col=tuple(np.array(c)/255.),**F(sh,line,.0,B_,spec=.95,**k))
def drops(G,pts,t,r=.05,sp=1.7):
    o=[]
    for i,(X,Y,Z) in enumerate(pts): w=(t*sp+i*.37)%1;o.append(I('ball',G@T(X*(1+.35*w),Y+.35*w-.55*w*w,Z)@Sc(r,r*1.5,r),(.45,.82,1),(.8,.9,1),2.4*LK[0],H_|NOSHADOW,rim=0,spec=.5))
    return o
def on(x,z,yaw=0,Rr=RP,h=0.):
    d=math.hypot(x,z)+1e-9;a=d/RP;n=V3(math.sin(a)*x/d,math.cos(a),math.sin(a)*z/d);r=norm(np.cross(n,V3(0,0,1)));f=np.cross(r,n);m=np.eye(4);m[:3,:3]=np.stack([r,n,f],1);m[:3,3]=n*(Rr+h)-V3(0,Rr,0);return m@R(roty(yaw))
# ---------------- the cactus ----------------
GR=(.44,.52,.74);ACOL=V3(74,200,92);RG=np.random.default_rng(6)
def cactus(G,t,arms,m='c_sad',yaw=0,lean=(0,0),sq=1.,gx=0,gy=0,ps=1.,es=1.,lid=0,blink=0,brow=.35,sit=0,step=0.,sweat=0,tear=0,wet=0,bow=None,legs=1,pin=1.,tw=0):
    """arms: two hands in the body's own space; pin: how long his needles are"""
    f=F(GR,4.8,.35);r=G@R(roty(yaw));up=(.24 if legs else .0)*(1-sit)-.16*sit;b=r@T(0,up,0)@R(rotx(lean[0])@rotz(lean[1])@roty(tw))@Sc(1/math.sqrt(sq),sq,1/math.sqrt(sq));k=sc3(G);sp=F((.80,.66,.70),2.2,0.,C_)
    o=[I('cbody',b,**f),I('cspin',b,**sp),I('flower',b@T(.10,2.47,.10)@R(rotz(-.2)@rotx(.25)),**F((.80,.55,.78),3.2))]
    o.append(I(m,b,line=0,flags=FL,rim=0))
    for j,g in enumerate((-1,1)):
        if legs:
            st=math.sin(step*pi*2+(0 if g<0 else pi)) if step else 0;ft=r@T(g*(.30+.12*sit),.16*max(0,st)+.10*sit,.10*st+.62*sit)@R(rotx(-1.0*sit));o.append(I('cfoot',ft,**f));o.append(tube(np.linspace(ap(ft,V3(0,.1,0)),ap(b,V3(g*.26,.42,.06)),5),.15*k,ACOL*.72,**f))
        o+=eye(b@T(g*.235,1.80,.515)@R(roty(g*.28)@rotx(-.05)),.225*es,gx,gy,ps,lid,g*-.35*(1 if brow>0 else -1),(.30,.79,.37),GR,3.8,blink,wet=wet)
        if not blink: o.append(I('blob',b@T(g*.26,1.80+.30*es,.60)@R(rotz(-g*brow))@Sc(.15,.040,.06),(.07,.34,.24),(1,1,1),0,FL))
        if blink>0 or m in('c_joy','c_bliss'): o.append(I('blob',b@T(g*.42,1.50,.47)@R(roty(g*.7))@Sc(.11,.07,.04),(1,.45,.55),(1,1,1),0,FL))
        h=V3(*arms[j]);a=V3(g*.50,1.22,.06);el=(a+h)/2+(V3(g*.42,-.24,.05) if bow is None else V3(g*bow[0],bow[1],bow[2]));P=np.array([ap(b,p) for p in bez(a,el,h,20)]);d=norm(P[-1]-P[-2]);P=np.r_[P,[P[-1]+d*.10*k,P[-1]+d*.17*k]];rr=np.r_[np.linspace(.215,.20,20),.165,.07]*k;ang=np.arange(16)*pi/8;K=np.where((np.cos(ang*4)<-.3)[None,:,None],ACOL*.66,ACOL)*np.ones((22,1,1));o.append(tube(P,rr,K,16,**f))
        Q=[];D=[];tn=norm(np.gradient(P[:20],axis=0));ref=b[:3,:3]@V3(0,0,1)
        for i in range(4,20,3):
            u=norm(np.cross(tn[i],ref));w=np.cross(tn[i],u)
            for q in range(6): a_=q*pi/3+i*.5;n=u*math.cos(a_)+w*math.sin(a_);Q.append(P[i]+n*.17*k);D.append(n+tn[i]*.25)
        for q in range(5): a_=q*2*pi/5;n=norm(d+.75*(u*math.cos(a_)+w*math.sin(a_)));Q.append(P[19]+n*.15*k);D.append(n)
        o.append(spk(Q,D,.27*k*pin,.032*k,**sp))
    if sweat: o+=drops(b,((-.75,2.2,.2),(.75,2.2,.2),(-.8,1.8,.2)),t,.055)
    if tear: o.append(I('ball',b@T(.30,1.60-.42*(tear%1)**1.5,.66)@Sc(.050,.075,.045),(.45,.82,1),(.85,.9,1),2.4*LK[0],H_|NOSHADOW,rim=0,spec=.6))
    return o
# ---------------- balloon people ----------------
def dog(G,t,op=1.,c=(40,190,255),gx=0,gy=0,ps=.45,es=1.,hx=0,hy=0,blink=0,sweat=0,flat=0):
    f=BL(c,(.50,.55,.86));o=[I('dbody',G,**f)];h=G@T(0,1.16,.46)@R(roty(hy)@rotx(hx))@T(0,-1.16,-.46);u=h@T(0,1.34,.5)@R(rotx(-.38*op))@T(0,-1.34,-.5);l=h@T(0,1.24,.5)@R(rotx(.62*op))@T(0,-1.24,-.5);o+=[I('dhead',u,**f),I('djaw',l,**f)]
    if op>.1: o.append(I('dmouth',h@T(0,0,.12*op),line=0,flags=H_|NOINK,rim=0))
    for g in(-1,1): o+=eye(u@T(g*.155,1.63,.78)@R(roty(g*.35)@rotx(-.25))@(Sc(1,1,1) if not flat else R(rotx(-1.2))),.165*es,gx,gy,ps,0,0,tuple(np.array(c)/255.),(.5,.55,.86),3.2,blink)
    if sweat: o+=drops(u,((-.4,1.9,.7),(.4,1.9,.7),(-.5,1.6,.7)),t,.05,2.3)
    return o
EC=(178,130,255)
def elephant(G,t,tr=0.,hx=0,hy=0,gx=0,gy=0,ps=.5,es=1.,lid=0,tip=0,sweat=0,trunk=None,blink=0):
    f=BL(EC,(.56,.50,.86),4.6);o=[I('ebody',G,**f)];h=G@T(0,1.9,.6)@R(roty(hy)@rotx(hx))@T(0,-1.9,-.6);o.append(I('ehead',h,**f));k=sc3(G)
    P=trunk or ((0,1.95,1.70),(0,1.45,2.15),(.0,.85,2.05),(.0,.75,2.42));P=CubicSpline(np.arange(4),np.array([ap(h,V3(*p)) for p in P]))(np.linspace(0,3,22));o.append(tube(P,np.linspace(.27,.15,22)*k,V3(255,255,255),**f))
    for g in(-1,1):
        o+=eye(h@T(g*.30,2.38,1.58)@R(roty(g*.35)@rotx(-.15)),.20*es,gx,gy,ps,lid,g*-.3,tuple(np.array(EC)/255.),(.56,.50,.86),3.4,blink);o.append(I('blob',h@T(g*.30,2.38+.28*es,1.58)@R(rotz(-g*.4))@Sc(.14,.035,.05),(.30,.16,.50),(1,1,1),0,FL))
    if sweat: o+=drops(h,((-.6,2.7,1.5),(.6,2.7,1.5),(-.7,2.3,1.5),(.7,2.3,1.5)),t,.07,2.2)
    return o
def monster(G,t,m='u_shy',op=0,dark=0.,arms=((-1.35,.35,.6),(1.35,.35,.6)),gx=0,gy=0,ps=.6,es=1.,lid=0,blink=0,brow=-.4,ink=5.,eyes=1,tiny=0):
    k_=1-.93*dark;col=(k_,k_,k_*(1+.3*dark));f=F((.46,.44,.74),ink,.5*(1-dark));f['col']=col;k=sc3(G);o=[I('uo' if op else 'uc',G,**f),I('uspin',G,**{**f,'line':f['line']*.7})]
    if op: o.append(I('uteeth',G,**F((.86,.74,.86),ink*.6)))
    elif dark<.5: o.append(I(m,G,line=0,flags=FL,rim=0))
    for j,g in enumerate((-1,1)):
        a=ap(G,V3(g*.82,-.10,.25));h=ap(G,V3(*arms[j]));el=(a+h)/2+G[:3,:3]@V3(g*.28,-.22,.0);P=bez(a,el,h,12);o.append(tube(P,np.linspace(.15,.11,12)*k,V3(176,110,250),**f))
        if not tiny: o.append(I('uhand',T(*h)@R(G[:3,:3]/k)@R(rotz(-g*.5)@rotx(-.2))@Sc(k),**f))
        if eyes:
            o+=eye(G@T(g*.33,.30,.84)@R(roty(g*.32)@rotx(-.25)),.255*es,gx,gy,ps,lid,g*-.4*(1 if brow<0 else -1),col=None,**{}) if 0 else eye(G@T(g*.33,.30,.84)@R(roty(g*.32)@rotx(-.25)),.255*es,gx,gy,ps,lid,g*(.45 if brow<0 else -.4),tuple(np.array((.52,.24,.84))*max(.12,k_)),(.46,.44,.74),ink*.7,blink,ec=(1,1,.92) if not dark else (1,.96,.5))
            if dark<.5 and not blink and not tiny: o.append(I('blob',G@T(g*.34,.30+.33*es,.86)@R(rotz(-g*brow))@Sc(.19,.055,.08),(.20,.06,.36),(1,1,1),0,FL))
            if (blink>0 or m in('u_shy','u_joy')) and not op and dark<.3 and not tiny: o.append(I('blob',G@T(g*.60,-.06,.74)@R(roty(g*.7))@Sc(.13,.08,.04),(1,.48,.62),(1,1,1),0,FL))
    return o
def scraps(c,t,t0,p,n=16,v=5.,r=.22,seed=0,g=9.,life=1.1):
    a=t-t0
    if not 0<=a<life: return []
    q=np.random.default_rng(seed);o=[]
    for i in range(n):
        d=norm(q.normal(size=3)*V3(1,1,.7)+V3(0,.35,.15));sp=v*q.uniform(.4,1.);x=V3(*p)+d*sp*(1-math.exp(-a*3.2))/3.2*1.6-V3(0,.5*g*a*a*.45,0);w=r*q.uniform(.6,1.3)*(1-seg(a,life-.25,life));o.append(I('scrap',T(*x)@R(rotx(q.uniform(4,14)*a+i)@roty(q.uniform(4,12)*a+i*2)@rotz(i))@Sc(w),tuple(np.array(c)/255.*(1. if i%3 else .8)),(.66,.52,.80),2.6*LK[0],H_|NOSHADOW,rim=0))
    return o
# ---------------- who stands where ----------------
TREES=[(5.3,-5.2,(40,205,235),1.25,TP_[0]),(3.2,-5.6,(255,150,40),1.4,TP_[1]),(1.0,-5.4,(150,225,50),1.25,TP_[2]),(-1.2,-5.0,(190,120,255),1.35,TP_[3]),(-2.5,-3.2,(40,205,235),1.05,99),(6.6,-3.6,(150,225,50),1.1,99),(-5.6,-3.2,(255,150,40),1.1,99),(8.3,-6.5,(40,205,235),1.3,99)]
CLOUDS=[(-3.2,7.3,-9,1.2),(4.6,8.3,-10,1.4),(-4.5,12.,-10,1.5),(6.,14.,-11,1.6),(-1.5,17,-11,1.4),(7.2,5.6,-10,1.0)]
SP=V3(1.3,12.2,-8);ES=1.55;EP=(4.35,-1.9)
_ek=[(FLY-.05,(4.35,0,-1.9)),(3.74,(5.4,1.2,-2.8)),(3.90,(5.0,2.2,-4.9)),(4.02,(3.0,1.6,-5.4)),(4.14,(.9,2.3,-5.3)),(4.27,(-1.3,2.4,-4.9)),(4.40,(-3.0,5.0,-5.5)),(4.52,(-1.2,8.0,-6.5)),(4.64,(3.4,8.6,-6.5)),(4.74,(3.6,11.,-6.5)),(4.86,(1.9,11.6,-6.9))]
EPATH=CubicSpline([a for a,_ in _ek],np.array([b for _,b in _ek],float))
def mon_far(t):   # where the thing in the sky waves from: closer every time
    if t<PAN or t>=BANG: return V3(1.72,4.02,-9.),.30
    if t<3.62: return V3(.55,5.35,-9.),.44
    return V3(-2.9,9.1,-9.),.85
def farmon(t,tl):
    if t>=SUN and t<BANG: return []
    p,r=mon_far(t);w=math.sin(tl*9);G=T(*p)@R(rotz(.12*math.sin(tl*4))@roty(-.15 if p[0]>0 else .2))@Sc(r);return monster(G,t,'u_shy',arms=((-1.5,.75+.35*w,.4),(1.5,.75-.35*w,.4)),ink=2.6,ps=.8,tiny=r<.5)
# ---------------- the flight of the planet ----------------
_pk=[(WIDE,(-3,0,0)),(7.95,(6,10,0)),(8.10,(1,20,-4)),(8.25,(-9,10,-6)),(8.40,(-6,-10,-3)),(8.54,(6,-13,8)),(8.66,(8,-1,48)),(8.80,(.6,2.5,121))]
OTHER=((8.00,(9.5,18.,-2),3.0,(40,205,235)),(8.20,(-9.5,20.,-7),2.5,(255,150,40)),(8.37,(-10.5,-4.,-2),2.8,(150,225,50)),(8.50,(9.5,-21.5,6),2.4,(255,226,70)))   # other planets, all balloons, all in the way
PPATH=CubicSpline([a for a,_ in _pk],np.array([b for _,b in _pk],float))
def rad(t): return float(keys(t,(TAKE,11.),(WIDE,9.6),(8.45,7.2),(CUT2,5.4))) if t<CUT2 else float(keys(t,(CUT2,2.3),(LIMP,.95)))
def frame_up(y,z=V3(0,0,1)): y=norm(y);x=norm(np.cross(y,z));z=np.cross(x,y);m=np.eye(4);m[:3,:3]=np.stack([x,y,z],1);return m
G0=on(XS,ZS)
def sit_frame(t):
    """where the cactus sits on the planet, t from SIT to LIMP"""
    if t<TAKE: return G0
    if t<WIDE: a=t-TAKE;return G0@R(rotz(.16*math.sin(a*19)*seg(a,0,.2))@rotx(.10*math.sin(a*15)))
    if t<CUT2: p=PPATH(t);v=PPATH(t,1);return T(*p)@frame_up(-v+V3(0,0,1e-3))
    a=t-CUT2;e=1-seg(t,CUT2+.1,LIMP);p=V3(2.3*math.sin(a*13+2.6)*e**.5,1.9*math.cos(a*10)*e-.1,0);return T(*p)@R(rotz((a*9+1.2)*e+(0 if e else 0)))
def W(t): return sit_frame(t)@np.linalg.inv(on(XS,ZS,Rr=rad(t)))
FLOAT=lambda t:T(0,-1.55+.07*math.sin(t*2.6),0)@R(rotz(.10*math.sin(t*1.7+1)))@Sc(CS)
def flat_eyes(G,c,t,r=.16,w=.17,gx=0,gy=.7,blink=0):
    o=[]
    for g in(-1,1): o+=eye(G@T(g*w,r*.55,.10)@R(rotx(-.35)),r,gx,gy,.6,0,0,tuple(np.array(c)/255.),line=3.,blink=blink)
    return o
def cast(t):
    tl=t if t<BANG else t-TEND;tw=tl if t>=BANG else t;o=[];space=LIMP<=t<BANG
    if t>=BANG: t=tl   # the next round starts behind the torn picture
    dark=SUN<=t<BANG;ww=VIEW[3]
    if not space:
        rr=rad(t);P=W(t) if t>=TAKE else np.eye(4);k=(rr/RP)**.8 if t>=CUT2 else max(.5,rr/RP);wb=.05*math.sin(t*47)*(t>TAKE)
        bulge=.0;pm='pl0' if t<8.35 else 'pl1' if t<CUT2+.25 else 'pl2';fl=dict(BL((255,255,255),(.60,.44,.78),4.));fl['spec']=.9 if t>=WIDE and t<CUT2 else 0;PG=P@T(0,-rr,0)@Sc(rr*(1+wb),rr*(1-wb),rr*(1+wb));o.append(I(pm,PG,**fl))
        # the needle goes in: a dent, and a whistle of air
        # --- trees, castle, clouds, flowers
        scr=t>TAKE-.02;nd=t>=SUN
        if t<CUT2+.2:
            for i,(x,z,c,sc,tp) in enumerate(TREES):
                if t>=tp: o+=scraps(c,t,tp,on(x,z)[:3,3]+V3(0,2.6,0),14,7,.34,i+20);continue
                G=P@on(x,z,-.12*x*.5,Rr=rr)@Sc(sc*k)@R(rotz(.04*math.sin(t*3+i)+(.25*math.sin(t*40+i) if scr else 0)));o+=[I('trunk',G,**BL((214,130,70),(.62,.5,.66),3.4)),I('crown',G,**BL(c,line=4.))]
                gx=max(-1,min(1,(.3-x)*.4)) if not nd else max(-1,min(1,(XS-x)*.5))
                for g in(-1,1): o+=eye(G@T(g*.28,2.35,.86)@R(roty(g*.3)),.20*(1.25 if scr else 1.),gx,-.3,.55,line=3.,lc=tuple(np.array(c)/255.))
            G=P@on(-4.9,-7.2,.35,Rr=rr)@Sc(1.45*k);o.append(I('castle',G,**F((.60,.50,.80),4.2,0.,B_,spec=.9)))
            for g in(-1,1): o+=eye(G@T(g*.55,1.72,1.02),.34*(1.2 if scr else 1),.7,-.1,.5,line=4.)
            o.append(I('blob',G@T(0,.62,.98)@Sc(.50,.62 if scr else .44,.12),(.34,.08,.30),(1,1,1),0,FL))
            for i,(x,z,c) in enumerate(((-1.7,1.5,(255,226,70)),(3.9,.9,(255,255,255)),(.2,-1.9,(255,255,255)),(5.2,-.2,(255,226,70)),(-2.6,-.9,(40,205,235)),(1.2,2.5,(255,255,255)))): o.append(I('flower',P@on(x,z,i,Rr=rr)@T(0,.10,0)@Sc(1.25*k),tuple(np.array(c)/255. if i%2 else (1,1,1)),**F((.72,.52,.80),3.)))
        if t<TAKE:
            for i,(x,y,z,sc) in enumerate(CLOUDS):
                G=T(x+.25*math.sin(t*.9+i),y,z)@Sc(sc);f=BL((255,255,255),(.86,.72,.84),3.6);f['flags']&=~CAST;o.append(I('cloud',G,**f))
                if nd: 
                    for g in(-1,1): o+=eye(G@T(g*.24,.25,.80),.20,(XS-x)*.15,-.8,.6,line=3.)
        o+=farmon(t if tl>=0 else BANG,tl)
        # --- the sun
        if t<SUN:
            up=t>SEE;G=T(*SP)@R(rotz(.08*math.sin(t*2)+.05*math.sin(t*50)*up))@Sc(1.75);f=BL((255,112,40),(.90,.56,.62),5.);f['flags']&=~CAST;o.append(I('sun',G,**f))
            for g in(-1,1): o+=eye(G@T(g*.34,.18,.88),.26*(1.25 if up else 1),.5 if up else 0,-.4 if up else -.8,.45 if up else .8,line=4.)
            o.append(I('blob',G@T(0,-.38,.92)@Sc(.17 if up else .24,.24 if up else .07,.10),(.42,.05,.14),(1,1,1),0,FL));o.append(tube(CubicSpline([0,1,2,3],np.array([ap(G,V3(0,-1.3,0)),SP+V3(.3+.2*math.sin(t*3),-3.2,0),SP+V3(-.2+.3*math.sin(t*3-1),-3.9,0),SP+V3(.2+.4*math.sin(t*3-2),-4.7,0)]))(np.linspace(0,3,16)),.035,(255,246,220),8,**F((.8,.7,.8),2.,0,H_)))
        o+=scraps((255,120,40),t,SUN,SP,26,13,.9,5,7.,.9)
    if WIDE<=t<CUT2:
        for i,(h_,p,r_,c) in enumerate(OTHER):
            if t>=h_: o+=scraps(c,t,h_,p,16,34,1.3,40+i,20,.6);continue
            G=T(*p)@R(rotz(.25*math.sin(t*5+i)))@Sc(r_)
            o+=[I('crown',G@T(0,-2.25,0),**BL(c,line=4.)),I('blob',G@T(0,-.30,.90)@Sc(.16,.20,.10),(.30,.06,.26),(1,1,1),0,FL)]
            for g in(-1,1): o+=eye(G@T(g*.32,.18,.84)@R(roty(g*.3)),.27,max(-1,min(1,(PPATH(t)[0]-p[0])*.1)),max(-1,min(1,(PPATH(t)[1]-p[1])*.1)),.45,line=3.)
    # --- the dog
    DG=on(.66+.04*math.sin(tl*70)*(t<HUG1)+.14*seg(t,0,LUNGE),1.25,.62)@Sc(1.16)
    if t<POP1:
        h=io(seg(t,HUG1,HUG1+.12));sq=h*(1+.15*math.sin(t*50)*(t>HUG1+.1));G=on(mix(DG[0,3],.86,h),mix(1.25,1.30,h),mix(.62,.34,h))@T(0,.30*h,0)@Sc(1.18)@Sc(1-.24*sq,1+.22*sq,1-.20*sq);o+=dog(G,t,op=mix(1.25+.15*math.sin(tl*40),.55,h),gx=mix(-.85,0,h),gy=mix(.25,.1,h),ps=.36,es=1.34+.35*h,hy=mix(-.22,0,h)+.10*math.sin(tl*47)*(1-h),hx=mix(-.02,.10,h),sweat=1)
    elif t<LAND+20 and t<TAKE and (t<PAN+.3 or t>=SUN):
        a=t-POP1;y=max(0.,1.5+1.6*a-9*a*a);w=.10*math.sin(a*30)*(y>0);G=on(1.05,1.05,-.55)@T(0,y+.02,0)@R(rotz(w))@Sc(1.05);f=BL((40,190,255),(.50,.55,.86));o+=[I('dbody',G@Sc(1.,.07,1.25),**f)];bl=int(LAND+.10<t<LAND+.17 or LAND+.26<t<LAND+.33);o+=flat_eyes(G@T(0,.04,.75),(40,190,255),t,.20,.21,gx=0,gy=.5,blink=-bl)
    o+=scraps((40,190,255),t,POP1,V3(.75,1.7,1.),18,7,.20,1)
    # --- the elephant
    eg=BL(EC)
    if PAN-.1<t<SUN or t<.0:
        if t<FLY:
            hug=t>LEAP;q=seg(t,PSS,FLY);tipy=.10*abs(math.sin(t*14))*(t<BUB2);no=win(t,NO,LEAP-.02,.08);G=on(EP[0],EP[1],-.50)@T(0,tipy,0)@Sc(ES*(1+.03*math.sin(t*60)*(t>PSS)));G=G@T(.04*math.sin(t*55)*hug,0,0)
            o+=elephant(G,t,hy=-.10+.42*math.sin(t*30)*no,gx=-.75 if t>BUB2 else .6,gy=-.45,ps=.34 if hug else .5,es=1.28 if hug else 1.05,sweat=1,hx=-.12*hug,trunk=((0,1.85,1.70),(.62,1.42,1.95),(1.30,1.85,1.85),(1.30,2.75,1.6)) if hug else None)
        else:
            p=EPATH(t);v=EPATH(t,1);sz=ES*mix(1,.50,seg(t,FLY,SUN));y=norm(v);ro=math.atan2(-v[0],v[1]);G=T(*p)@T(0,1.4*sz,0)@R(rotz(ro*.9)@rotx(-.5)@roty(t*9))@Sc(sz*(1+.07*math.sin(t*60)),sz*(1-.07*math.sin(t*60)),sz)@T(0,-1.4,0);o+=elephant(G,t,gx=.5*math.sin(t*31),gy=.5*math.cos(t*31),ps=.35,es=1.35,trunk=((0,1.95,1.70),(.3,1.8,2.3),(-.3,1.2,2.6),(.3,.7,2.8)))
            for i in range(9):
                u=t-.022*(i+1)
                if u>FLY: q=EPATH(u);o.append(I('puff',T(*(q+V3(.12*math.sin(i*5),1.4*sz,-.3)))@Sc((.24+.055*i)*(1-i/10.)),(1,.97,1),(.8,.74,.92),2.6*LK[0],H_|NOSHADOW,rim=0))
    if PSS<=t<FLY+.05:   # air
        for i in range(7): u=((t*7+i/7)%1);o.append(I('puff',on(EP[0],EP[1])@T(-.75-1.5*u,.75+.25*math.sin(i*4)*u*2,1.1+.2*u)@Sc(.06+.17*u*(1-u)*2),(1,.97,1),(.8,.74,.92),2.2*LK[0],H_|NOSHADOW,rim=0))
    if SUN<=t<TAKE:
        G=on(4.3,-.4,-.3);a=t-SUN-.25
        if a>0: y=max(0,4-16*a*a);o.append(I('ebody',G@T(0,y+.02,0)@Sc(1.0,.06,1.0),**BL(EC,(.56,.50,.86),4.6)));o+=flat_eyes(G@T(0,y+.06,.9),EC,t,.22,.24,gx=-.6,gy=.5)
    # --- the cactus
    o+=hero(t,tl)
    if space: o+=deep(t)
    return o
REST=((-.98,.80,.25),(.98,.80,.25));OPEN=((-1.42,1.80,.55),(1.42,1.80,.55));WRAP=((.02,1.18,1.02),(-.02,.98,1.12));WRAPB=((.10,1.35,1.28),(-.10,1.05,1.40))
mx=lambda P,Q,u:tuple(tuple(mix(np.array(a),np.array(b),u)) for a,b in zip(P,Q))
def hero(t,tl):
    if t<POP1:   # first hug
        ln=io(seg(t,LUNGE,HUG1));h=io(seg(t,HUG1-.10,HUG1+.10));st=t*2.6 if 0<=t<LUNGE else 0;x=-.98+.22*seg(t,0,LUNGE)+1.02*ln;w=.07*math.sin(tl*26);G=on(x,mix(.35,.15,h),0)@Sc(CS);A=mx(((-1.32,2.0+w,.80),(1.22,2.02-w,.95)),((-.20,1.02,1.46),(.22,.86,1.52)),h)
        an=win(t,LUNGE-.22,LUNGE+.02,.1)
        return cactus(G,t,A,'c_hope' if h<.5 else 'c_bliss',yaw=mix(.46,.30,h),lean=(.22+.02*ln-.22*an,.03*math.sin(tl*9)),sq=1+.03*math.sin(tl*18)*(t<LUNGE)-.10*an,gx=.5,gy=-.35,ps=1.25,es=1.16,brow=.42,step=st,blink=1 if h>.5 else 0,wet=tl+3)
    if t<PAN+.15:   # empty arms
        a=t-POP1;op=t>POP1+.26;dn=io(seg(t,POP1+.42,POP1+.66));G=on(.26,.15)@Sc(CS);A=mx(mx(((-.20,1.02,1.46),(.22,.86,1.52)),WRAP,seg(a,0,.10)),((-.75,1.0,.72),(.75,1.0,.72)),dn);rs=-.06*math.exp(-a*7)*math.cos(a*30)
        return cactus(G,t,A,'c_bliss' if not op else 'c_gasp' if t<LAND+.02 else 'c_sad',yaw=mix(.30,.38,io(seg(t,POP1+.24,POP1+.40))),lean=(.12,0),sq=1+rs,gx=.5,gy=-.85 if t>LAND-.1 else -.2,ps=.9,es=1.12+.12*osc(t-POP1-.26,26,7),blink=0 if op else 1,brow=.5)
    if t<SUN+.02 and t<LEAP:   # the elephant
        u=seg(t,PAN+.15,BUB2);ho=abs(math.sin(u*pi*2))*.22;G=on(mix(.2,1.05,u),mix(.2,.55,u))@T(0,ho,0)@Sc(CS);op=io(seg(t,BUB2-.12,BUB2));w=.06*math.sin(t*24);A=mx(REST,((-1.25,1.95+w,.75),(1.25,1.85-w,.85)),op)
        return cactus(G,t,A,'c_hope',yaw=1.0,lean=(.16*op,0),gx=.25,gy=.35,ps=1.25,es=1.16,brow=.42,sq=1+.04*math.sin(t*20),wet=t)
    if t<SUN:
        a=t-LEAP
        if t<FLY: G=on(2.62,-.35)@Sc(CS);return cactus(G,t,WRAPB,'c_bliss',yaw=.80,lean=(.10,.05*math.sin(t*10)),sq=1-.16*math.exp(-a*9)*math.cos(a*34),blink=1,brow=.4)
        G=on(2.62,-.35)@Sc(CS);l=io(seg(t,FLY+.05,FLY+.25));return cactus(G,t,mx(WRAPB,((-.7,1.5,.9),(.7,1.5,.9)),l),'c_gasp',yaw=mix(.80,.2,l),lean=(-.14*l,0),gx=0,gy=.9,ps=.7,es=1.2,brow=.5)
    if t<SIT:   # everybody stares; then alone
        G=on(XS,ZS)@Sc(CS);n=t>=NIGHT;si=ei(seg(t,SIT0,SIT));sg=win(t,NIGHT+.10,SIT0+.05,.18)
        return cactus(G,t,mx(((-.55,1.0,.78),(.55,1.0,.78)),REST,io(seg(t,NIGHT+.1,NIGHT+.35))*.9),'c_wob' if not n else 'c_sad',yaw=0 if not n else .22,lean=(.10*sg+.14*si,0),sq=1-.05*sg+.10*math.sin(pi*si),gx=(.9*math.sin((t-SUN)*9) if not n else .1),gy=0 if not n else -.75,ps=.7 if not n else 1.05,es=1.18,lid=0 if not n else .34,brow=.5,sit=si,sweat=int(not n and t>BIG-.3),tear=(t-NIGHT)*1.15 if n else 0,wet=t if n else 0,blink=int(NIGHT+.30<t<NIGHT+.37)*-1)
    if t<LIMP:   # on the planet
        G=sit_frame(t)@Sc(CS);a=t-SIT
        if t<TAKE:
            hs=t>HISS;jt=.03*math.sin(t*70)*hs
            return cactus(G,t,mx(REST,((-.92+jt,.75,.40),(.92-jt,.75,.40)),1),'c_sad' if t<SIT+.10 else 'c_wob',yaw=.22*(1-seg(t,SIT+.1,SIT+.2)),sit=1,sq=1-.13*math.exp(-a*9)*math.cos(a*30)+jt,gx=0 if t<HISS else .0,gy=-.2 if t<HISS else -1.,ps=.75 if t<SIT+.1 else .42,es=1.2+.14*osc(a-.08,30,7),brow=.5,lid=.30*(t<SIT+.1))
        w=math.sin(t*43);hold=1.
        return cactus(G,t,((-.95+.1*w,2.25-.2*w,.4),(.95+.1*w,2.25+.2*w,.4)) if t>=WIDE or 1 else REST,'c_scr',yaw=0 if t<WIDE else .2,sit=1,sq=1.12+.06*w,gx=.3*w,gy=.3,ps=.4,es=1.35,brow=.55,lean=(.1*w,.12*math.sin(t*29)))
    if t<FACE:   # alone in space, then not
        u=io(seg(t,TURNB,TURNB+.28));sc=t>ROAR;G=FLOAT(t)@T(-.55*io(seg(t,RISE,ROAR)),-.55*io(seg(t,RISE,ROAR)),0);cl=io(seg(t,HUSH,SHY));rg=1-seg(t,RISE,RISE+.25)
        A=mx(((-.45,1.0,.85),(.45,1.0,.85)),((-1.0,1.5,.45),(1.0,1.5,.45)),io(seg(t,TURNB-.1,TURNB+.1)));jt=.05*math.sin(t*70)*(ROAR<t<HUSH+.1);A=tuple((a+jt,b,c) for a,b,c in A)
        return cactus(G,t,A,'c_sad' if t<TURNB-.12 else 'c_gasp',yaw=mix(.15,2.35,u),legs=1,step=t*.25,gx=0 if t<TURNB-.12 else -.9,gy=-.7 if t<TURNB-.12 else .4,ps=.95 if t<TURNB-.12 else .5,es=1.16,brow=.5,lid=.3*(t<TURNB-.12),tear=(t-LIMP)*1.1 if t<RISE+.2 else 0,wet=t,lean=(.10-.18*(t>ROAR),0),blink=-int(LIMP+.28<t<LIMP+.35))
    if t<HUGM-.06:   # him?! me?!
        a=t-FACE;op=io(seg(t,FACE+.16,FACE+.30));G=FLOAT(t)@T(0,.06*abs(math.sin(a*16))*op,0);w=.10*math.sin(t*26)*op;return cactus(G,t,mx(((-.45,1.1,.80),(.45,1.1,.80)),((-1.15,2.0+w,.75),(1.15,2.0-w,.75)),op),'c_gasp' if a<.16 else 'c_joy',yaw=.0,gx=0,gy=.25,ps=1.15+.35*op,es=1.2+.16*osc(a-.1,26,6),brow=.45,wet=t+2,sq=1+.05*math.sin(t*26)*op,step=t*1.5)
    u=eo(seg(t,HUGM-.06,SQZ-.08));a=t-SQZ+.08;sq=1+(-.12*math.exp(-a*8)*math.cos(a*26) if a>0 else .05);lk=t>=LOOK;h=io(seg(t,SQZ-.18,SQZ));rk=.05*math.sin((t-SQZ)*7)*(SQZ<t<POKE)
    G=T(mix(-3.2,-.98,u),-1.75,0)@R(rotz(-.06*h+rk))@Sc(CS);return cactus(G,t,mx(OPEN,((.42,1.40,1.15),(-.10,1.05,1.30)),h),'c_joy' if t<SQZ else 'c_bliss' if not lk else 'c_gasp',yaw=.98,lean=(.14,0),sq=sq,blink=int(SQZ<=t and not lk),gx=-.35 if lk else .6,gy=.85 if lk else .2,ps=1.3 if not lk else .5,es=1.16+.15*osc(t-LOOK,30,7),brow=.45,step=t*1.5)
def deep(t):
    """what happens after the planet is gone"""
    o=[]
    if t<RISE+.3:   # the empty skin of the planet
        a=t-LIMP;G=FLOAT(t)@T(.1*math.sin(a*3),.10-.35*a-2.2*a*a*(a>.3)*.9,1.0)@R(rotz(.5*a)@rotx(.4))@Sc(.75,.34,.62);o.append(I('pl2',G,**F((.60,.44,.78),4.,0.,B_,spec=.5)))
    if t>=RISE and t<FACE:
        u=eo(seg(t,RISE,ROAR-.12));rr=3.05;op=ROAR<=t<HUSH+.04;dk=1-io(seg(t,ROAR-.03,ROAR+.05));cl=io(seg(t,HUSH,SHY));sh=.06*math.sin(t*67)*(ROAR<t<HUSH-.08);p=V3(.75,mix(-9.5,1.55,u)+sh+.05*math.sin(t*3),-6.5);tw=math.sin(t*21)*.07*cl
        big=((-1.45,1.15,.7),(1.45,1.15,.7));shy=((-.26+tw,-.72,1.22),(.26+tw,-.72,1.22));A=mx(big,shy,cl);G=T(*p)@R(roty(-.10)@rotz(.03*math.sin(t*5)+.07*cl))@Sc(rr*(1+.10*math.exp(-(t-ROAR)*9)*(t>ROAR)))
        o+=monster(G,t,'u_shy' if t>SHY-.03 else 'u_grr',op=int(op),dark=dk,arms=A,gx=-.25,gy=-.45 if not cl else -.55,ps=mix(.38,1.15,cl) if t>ROAR else .32,es=1.+.15*op+.08*cl,lid=.34 if t<ROAR else 0,brow=-.55 if t<HUSH+.05 else .45,ink=5.5)
    if t>=HUGM-.06:
        u=eo(seg(t,HUGM-.06,SQZ-.08));a=t-SQZ+.08;h=io(seg(t,SQZ-.18,SQZ));lk=t>=LOOK;sq=1+(-.09*math.exp(-a*8)*math.cos(a*26) if a>0 else 0);rk=.05*math.sin((t-SQZ)*7)*(SQZ<t<POKE)
        G=T(mix(4.6,1.32,u),.10,-.55)@R(rotz(.06*h+rk)@roty(-.72))@Sc(1.72/math.sqrt(sq),1.72*sq,1.72/math.sqrt(sq));o+=monster(G,t,'u_joy' if not lk else 'u_gasp',arms=mx(((-1.5,.8,.5),(1.5,.8,.5)),((-.55,-.42,1.42),(-.10,-.62,1.50)),h),gx=.15 if lk else -.3,gy=.9*lk,ps=1.1 if not lk else .5,es=1.05+.12*osc(t-LOOK,30,7),brow=.45,blink=int(SQZ<=t and not lk),ink=5.)
        for i in range(7):   # hearts
            a=t-SQZ-.04-i*.07
            if 0<a<1.: o.append(I('heart',T((-1)**i*(.35+.17*i)+.15+.15*math.sin(a*6+i),1.5+.9*(i%3)*.5+1.7*a,.8)@R(rotz(.25*math.sin(a*7+i)))@Sc(.30*eo(min(1,a*6))*(1-.0*a)),**F((.74,.46,.66),3.6,.4,H_|NOSHADOW,spec=.8)))
    return o
# ---------------- camera: x, y, z, width of the picture, pitch, yaw ----------------
VIEW=[0,0,0,3.,0,0];FOV=.42;CAMZ=[10.]
A_=(.18,2.12,.3,3.5,.05,0)
def cam(t):
    if t>=BANG: return np.array(A_,float)
    if TAKE<=t<WIDE: b=ap(sit_frame(t),V3(0,1.4,0));u=io(seg(t,TAKE,WIDE));return np.r_[b+V3(0,-.5*u,0),mix(5.0,8.5,u),.08,0]
    if WIDE<=t<CUT2: return np.array([0,2,0,34,0.,0],float)
    if CUT2<=t<LIMP: return np.array([0,.2,0,8.6,.05,0],float)
    if LIMP<=t<FACE: return keys(t,(LIMP,(0,.05,0,4.7,.03,0)),(RISE,(0,.05,0,4.4,.03,0)),(ROAR-.08,(.1,1.0,0,8.4,.03,0)),(ROAR+.06,(.1,1.1,0,9.0,.03,0)),(HUSH,(.1,1.1,0,8.6,.03,0)),(SHY,(.35,1.25,0,7.4,.03,0)),(FACE,(.35,1.2,0,7.0,.03,0)))
    if FACE<=t<HUGM-.06: return keys(t,(FACE,(0,.55,0,3.5,.03,0)),(HUGM,(0,.70,0,3.2,.03,0)))
    if t>=HUGM-.06: return keys(t,(HUGM,(.05,.50,0,6.4,.03,0)),(SQZ,(.1,.50,0,5.4,.03,0)),(POKE,(.1,.55,0,5.2,.03,0)),(LOOK,(.1,.45,0,4.7,.03,0)),(BANG,(.1,.5,0,4.5,.03,0)))
    if SUN+.10<=t<NIGHT: return keys(t,(SUN+.10,(1.5,4.5,0,8.2,.06,0)),(BIG,(1.5,4.5,0,8.0,.06,0)),(NIGHT,(1.5,4.7,0,8.4,.06,0)))
    if NIGHT<=t<TAKE: return keys(t,(NIGHT,(2.45,1.75,-.9,3.9,.05,0)),(SIT0,(2.45,1.70,-.9,3.6,.05,0)),(SIT,(2.45,1.25,-.9,3.9,.10,0)),(HISS,(2.45,1.20,-.9,3.6,.10,0)),(TAKE,(2.40,1.25,-.9,4.1,.10,0)))
    return keys(t,(0,A_),(LUNGE,(.10,2.0,.3,3.6,.05,0)),(HUG1+.05,(.45,1.95,.5,3.3,.05,0)),(POP1,(.55,1.95,.5,3.05,.05,0)),(POP1+.10,(.55,1.95,.5,3.9,.06,0)),(LAND,(.60,1.75,.5,3.9,.08,0)),(PAN,(.60,1.75,.5,3.7,.08,0)),(BUB2,(2.75,2.6,-.5,5.7,.06,0)),(LEAP-.02,(2.75,2.6,-.5,5.5,.06,0)),(LEAP+.10,(3.55,2.35,-.5,5.0,.06,0)),(FLY,(3.55,2.35,-.5,4.8,.06,0)),(FLY+.26,(1.9,4.2,-3,9.6,.05,0)),(TP_[3]+.05,(1.4,4.8,-3,10.,.05,0)),(SEE+.12,(1.4,10.3,-7,7.4,.0,0)),(SUN,(1.4,10.8,-7,7.0,.0,0)),(SUN+.2,(1.4,10.8,-7,7.6,.0,0)))
SHK=((HUG1,14,9),(POP1,52,7),(LAND,12,10),(LEAP,30,9),(FLY,26,8),(TP_[0],22,10),(TP_[1],22,10),(TP_[2],22,10),(TP_[3],22,10),(SUN,70,6),(BIG,16,6),(SIT,16,9),(TAKE,60,5),*[(h,30,10) for h,*_ in OTHER],(ROAR,80,5),(SQZ,40,7),(LOOK,10,9),(BANG,70,7))
def shk(t):
    v=np.zeros(2)
    for h,a,d in SHK:
        if 0<=t-h<1.2: v+=a*math.exp(-(t-h)*d)*np.array([math.sin((t-h)*83+1),math.cos((t-h)*71)])
    tl=t if t<BANG else t-TEND;r=4*(1-seg(t,POP1-.1,POP1))*(t<2)+4*(t>=BANG)+5*win(t,FLY,SUN)+3*win(t,HISS,TAKE)+14*win(t,TAKE,WIDE,.05)+9*win(t,CUT2,LIMP,.05,.3)+9*win(t,ROAR,HUSH,.03)+3*win(t,POKE,BANG,.1,.02);return v+r*np.array([math.sin(tl*97),math.cos(tl*83)])
def setup(t):
    x,y,z,ww,p,yw=cam(t);VIEW[:]=[x,y,z,ww,p,yw];LK[0]=min(1.25,max(.40,(4./ww)**.75));sh=shk(t);h=ww*16/9;tl=t if t<BANG else t-TEND
    ro=.04*math.sin(tl*5+.6)*(1-seg(t,POP1-.1,POP1) if t<3 else float(t>=BANG))+.05*math.sin(t*11)*win(t,FLY,SUN,.2)+.30*math.sin((t-TAKE)*9)*win(t,TAKE,WIDE,.1,.01)+.03*math.sin(t*40)*win(t,ROAR,HUSH,.03);D=h/2/math.tan(FOV/2);CAMZ[0]=D
    f=s.cam_frame([0,0,0],D,p,yw,FOV,46,ext=max(4.2,min(h*.62,40)),light=(-.45,.86,.62),shake=sh,roll=ro);f.R=1e-4;return f,V3(x,y,z)
# ---------------- skies ----------------
_st=np.random.default_rng(11);ST=_st.random((330,4))
def nightk(t): return 0. if t<SUN or t>=BANG else 1.
def daysky(t,W,H,tl):
    Y,X=np.mgrid[0:H,0:W].astype(np.float32);v=(Y/H)[...,None];c=np.array([255,196,34],np.float32)*(1-v)+np.array([255,236,120],np.float32)*v;cx,cy=W*.5,H*.62;a=np.arctan2(Y-cy,X-cx)+tl*.16;k=np.clip(np.sin(a*12)*6,-1,1)*.5+.5;return c+(k[...,None]*np.array([0,15,46],np.float32))*.75
def spacesky(t,W,H):
    if 'neb' not in _c:
        Y,X=np.mgrid[0:H,0:W].astype(np.float32);x=X/W;y=Y/W;n=sum(np.sin(x*a+y*b+c)*.5**i for i,(a,b,c) in enumerate(((3,2,1),(-4,6,2),(9,5,.5),(-13,11,4))));n=(n+1.4)/2.8;m=sum(np.sin(x*a+y*b+c)*.5**i for i,(a,b,c) in enumerate(((4,-3,2),(5,5,1),(-9,8,3))));m=(m+1.2)/2.4;_c['neb']=np.array([20,16,62],np.float32)+np.clip(n-.45,0,1)[...,None]*np.array([150,40,190],np.float32)+np.clip(m-.5,0,1)[...,None]*np.array([10,110,170],np.float32)
    im=np.ascontiguousarray(np.clip(_c['neb'],0,255).astype(np.uint8))
    if TAKE<=t<WIDE: v=np.array([0,-5.5*seg(t,TAKE,TAKE+.15)]);of=np.array([0,-5.5*max(0,t-TAKE)])
    elif WIDE<=t<LIMP: v=np.zeros(2);of=np.zeros(2)
    elif t>=LIMP: v=np.zeros(2);of=np.array([.02*(t-LIMP),.01*(t-LIMP)])+(np.array([.3,.4]) if FACE<=t<HUGM-.06 else 0)
    else: v=np.zeros(2);of=np.zeros(2)
    for a,b,d,q in ST:
        k=.3+.7*d;p=(np.array([a,b])+of*k*np.array([1,-1]))%1*np.array([W,H]);r=max(1.,(.9+2.6*q**4)*W/540);tw=.7+.3*math.sin(t*5+q*40);c=tuple(int(x*tw) for x in((255,250,225) if q<.8 else (190,220,255)))
        L=v*k/60*np.array([W,H])*1.1
        if abs(L).sum()>2: cv2.line(im,tuple(np.int32((p-L)*16)),tuple(np.int32((p+L)*16)),c,max(1,int(r)),cv2.LINE_AA,4)
        else: cv2.circle(im,tuple(np.int32(p*16)),int(r*16),c,-1,cv2.LINE_AA,4)
    return im.astype(np.float32)
def bang(im,p,r,a,seed=0,col=((255,255,255),(255,240,110),(255,90,60))):
    k=[1.0,1.18,.80][min(2,int(a*30+.01))];g=np.random.default_rng(seed+int(a*30+.01))
    for sc,c in((1.22,(70,16,48)),(1.12,col[2]),(.86,col[1]),(.52,col[0])):
        n=13;P=[(p[0]+math.cos(i*pi/n)*r*k*sc*(1. if i%2==0 else .56)*g.uniform(.86,1.14),p[1]+math.sin(i*pi/n)*r*k*sc*(1. if i%2==0 else .56)*g.uniform(.86,1.14)) for i in range(2*n)];cv2.fillPoly(im,[np.int32(np.clip(np.array(P),-3e4,3e4)*16)],c,cv2.LINE_AA,4)
def rays(im,t,k,c=(.5,.45),co=(255,250,226)):
    H,W=im.shape[:2];tl=t if t<BANG else t-TEND;g=np.random.default_rng(int(round((tl+2)*30))//2);ov=np.zeros((H,W),np.uint8);c=np.array([W*c[0],H*c[1]])
    for i in range(34): a=g.random()*2*pi;r0=g.uniform(.66,.90)*W;d=np.array([math.cos(a),math.sin(a)*1.35]);n=np.array([-d[1],d[0]]);w=g.uniform(.008,.024)*W;p=c+d*r0;q=c+d*W*1.6;cv2.fillConvexPoly(ov,np.int32([p*16,(q+n*w)*16,(q-n*w)*16]),255,cv2.LINE_AA,4)
    A=(ov.astype(np.float32)/255*.75*k)[...,None];return im*(1-A)+np.array(co,np.float32)*A
def trail(t):
    o=[]
    if WIDE<t<CUT2:
        for i in range(34):
            u=t-.012*(i+1)
            if u>WIDE-.1: p=PPATH(max(WIDE,u));q=np.random.default_rng(int(u*300)).normal(size=3)*.35*(1+i*.1);o.append(I('puff',T(*(p+q))@Sc(1.25+.085*i),(1,.90,.97),(.74,.62,.90),3*LK[0],H_|NOSHADOW,rim=0))
    if CUT2<=t<LIMP-.05:
        for i in range(12):
            u=t-.02*(i+1)
            if u>=CUT2: p=sit_frame(u)[:3,3];o.append(I('puff',T(*(p+V3(.1*math.sin(i*7),.1*math.cos(i*5),-1.)))@Sc(.24+.03*i),(1,.90,.97),(.74,.62,.90),3*LK[0],H_|NOSHADOW,rim=0))
    if HISS<=t<WIDE:
        n=7 if t<TAKE else 16;v=1. if t<TAKE else 3.4
        for i in range(n): u=((t*(5 if t<TAKE else 7)+i/n)%1);an=i*2.4;o.append(I('puff',sit_frame(t)@T(math.cos(an)*(.75+v*.5*u),.12+v*.55*u,math.sin(an)*(.55+v*.3*u)+.2)@Sc((.05 if t<TAKE else .16)+(.16 if t<TAKE else .50)*u*(1-u)*2),(1,.90,.97),(.74,.62,.90),2.4*LK[0],H_|NOSHADOW,rim=0))
    return o
def base(t):
    f,c=setup(t);H,W=s.GH,s.GW;_tn[0]=0;_sn[0]=0;EYES.clear();tl=t if t<BANG else t-TEND;ins=cast(t)+(trail(t) if t<BANG else []);C=T(-c[0],-c[1],-c[2]);seen=set()
    bige=[]
    if BIG<=t<NIGHT:   # something in the sky is looking too
        o_=eo(seg(t,BIG,BIG+.10))
        for g in(-1,1): bige+=eye(T(1.5+g*1.55,8.9,-9)@Sc(1,max(.05,o_),1),1.12,(.15-g*.1),-.9,.62,line=4,ec=(1,.95,.45),lid=.30,lidr=g*.35,lc=(.10,.05,.24),ls=(1,1,1))
        ins=ins+bige
    for i in ins:
        if id(i) in seen: continue
        seen.add(id(i));m=np.eye(4);m[:3]=np.array(i['m']).reshape(3,4);i['m']=(C@m)[:3].ravel()
    pj=lambda P:(lambda q:np.array([f.cx+f.focal*q@np.array(f.r[:])/(q@np.array(f.f[:])),f.cy-f.focal*q@np.array(f.u[:])/(q@np.array(f.f[:]))]))(np.array(P)-c-np.array(f.cam[:]))
    _c['pj']=pj;nk=nightk(t);bg=spacesky(t,W,H) if nk else daysky(t,W,H,tl)
    b=.8*(1-seg(t,.3,.7))*(t<1)+.8*(t>=BANG)+.7*win(t,LEAP,LEAP+.35,.05)+.9*win(t,ROAR,HUSH,.03)+.8*win(t,TAKE,WIDE,.05,.02)+.7*win(t,FACE+.14,HUGM-.06,.05)
    if b>.02: bg=rays(bg,t,min(1,b),co=(255,250,226) if not nk else (255,120,200) if t<WIDE or FACE<t<HUGM else (190,40,120))
    im,he=s.render(f,ins);h=he.astype(np.float32)[...,None]/255;a=im.astype(np.float32);e=(h>0)&(h<1);a=np.where(e,cv2.erode(im,np.ones((3,3),np.uint8)).astype(np.float32),a)
    dk=0.
    if nk: dk=seg(t,SUN+.03,SUN+.14) if t<NIGHT else .52 if t<TAKE else mix(.52,.16,seg(t,TAKE,TAKE+.3)) if t<LIMP else .10
    if dk>0:
        tint=1-dk*np.array([.90,.86,.62],np.float32)
        if NIGHT<=t<TAKE+.3:
            Y,X=np.mgrid[0:H,0:W].astype(np.float32);p=pj(ap(G0,V3(0,1.6,0)));l=np.exp(-(((X-p[0])/(W*.42))**2+((Y-p[1])/(W*.66))**2))[...,None];tint=tint+(1-tint)*l*.92;bg=bg*(1+.5*l)
        a=a*tint
    out=bg*(1-h)+a*h
    if SUN+.03<t<NIGHT and EYES:
        i2,h2=s.render(f,list(EYES));h2=(h2.astype(np.float32)/255*dk)[...,None];out=out*(1-h2)+i2.astype(np.float32)*h2
    if RISE<=t<ROAR:   # its eyes shine before the rest of it does
        L=[i for i in EYES if abs(i['m'][11]-(-6.5))<4. and i['m'][11]<-2];i2,h2=s.render(f,L) if L else (im,he*0);h2=(h2.astype(np.float32)/255)[...,None];cv=s.render(f,[i for i in ins if i['m'][11]>-2])[1].astype(np.float32)[...,None]/255;h2=h2*(1-cv);out=out*(1-h2)+i2.astype(np.float32)*h2
    im=np.ascontiguousarray(np.clip(out,0,255).astype(np.uint8))
    for h_,P_,r,co in((POP1,V3(.75,1.7,1.),.55,None),*[(TP_[i],on(TREES[i][0],TREES[i][1])[:3,3]+V3(0,3,0),.16,None) for i in range(4)],(SUN,SP,.85,None),*[(h,V3(*p),.17,None) for h,p,_,_ in OTHER]):
        if -1e-6<=t-h_<.095: bang(im,pj(P_),W*r,t-h_,int(h_*100))
    return im
# ---------------- the one word ----------------
def bubbleimg():
    if 'bub' not in _c:
        S=3;im=Image.new('RGBA',(620*S,420*S),(0,0,0,0));d=ImageDraw.Draw(im);ik=(44,14,60,255);f=ImageFont.truetype(md.FONT,150*S)
        for g,c in((0,ik),(13*S,(255,255,255,255))): d.rounded_rectangle((20*S+g,20*S+g,600*S-g,280*S-g),(110*S-g),fill=c);d.polygon([(250*S+g*1.3,262*S-g),(370*S-g*1.3,262*S-g),(310*S,395*S-g*2.4)],fill=c)
        d.text((310*S,148*S),'HUG?',font=f,anchor='mm',fill=(238,36,92,255));_c['bub']=np.asarray(im.resize((620,420),Image.LANCZOS)).astype(np.float32)
    return _c['bub']
def bubble(im,p,k,rot=0,tail=0.):
    """p: where the tail points (pixels), k: size, 1 = 620 px of 1080"""
    if k<=.02: return im
    H,W=im.shape[:2];q=bubbleimg();z=k*W/1080;M_=cv2.getRotationMatrix2D((310,392),-rot,z);M_[:,2]+=np.array([p[0]-310,p[1]-392]);M_[0]+=np.array([0,0,0])
    q=cv2.warpAffine(q,M_,(W,H),flags=cv2.INTER_AREA if z<1 else cv2.INTER_LINEAR);A=q[...,3:]/255;return (im*(1-A)+q[...,:3]*A).astype(np.uint8)
def hud(im,t):
    tl=t if t<BANG else t-TEND;W=im.shape[1];pj=_c['pj'];pop=lambda a:min(1.,eo(seg(a,0,.10)))*(1+.18*osc(a-.06,34,9))
    if tl<HUG1+.02 and (t<2 or t>=BANG):
        p=pj(V3(-.45+.3*seg(t,0,LUNGE)*(t<2)+.55*io(seg(t,LUNGE,HUG1))*(t<2),3.78,.5));im=bubble(im,p,.92*(1+.02*math.sin(tl*22))*(1-ei(seg(tl,HUG1-.08,HUG1+.02))),-3+2*math.sin(tl*16))
    if BUB2<=t<LEAP: im=bubble(im,pj(V3(1.45,3.95,.5)),.72*pop(t-BUB2)*(1-seg(t,LEAP-.06,LEAP)),-3+2*math.sin(t*16))
    if SHY<=t<FACE: im=bubble(im,pj(V3(.2,4.55,-5)),.98*pop(t-SHY),3*math.sin(t*5))
    return im
def tear(im,t):
    """the picture itself was rubber: a dent, then it bursts and the first frame is behind it"""
    H,W=im.shape[:2];C=np.array([W*.50,H*.27])
    if POKE<=t<BANG:
        k=io(seg(t,POKE+.03,LOOK+.05))*(1+.06*math.sin(t*60)*(t>LOOK));Y,X=np.mgrid[0:H,0:W].astype(np.float32);dx=X-C[0];dy=Y-C[1];r=np.hypot(dx,dy);s0=W*.20;g=.62*k*np.exp(-(r/s0)**1.6);im=cv2.remap(im,(C[0]+dx*(1+g*1.1)).astype(np.float32),(C[1]+dy*(1+g*1.1)).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT).astype(np.float32)
        an=np.arctan2(dy,dx);w=(np.sin(an*13+1.5*np.sin(an*3))*np.exp(-((r-s0*1.0)/(s0*.75))**2)*k)[...,None];im=im+w*34;ring=np.exp(-((r-s0*.42)/(s0*.16))**2)[...,None]*k;li=(-(dx+dy)/(r+1))[...,None];im=im+ring*li*60;im=np.ascontiguousarray(np.clip(im,0,255).astype(np.uint8))
        # the needle that does it: from the monster's head to the picture itself
        e=eo(seg(t,POKE-.02,POKE+.10));B=np.array([W*.80,H*.405]);Q=B+(C-B)*e;d=(Q-B)/np.linalg.norm(Q-B);n=np.array([-d[1],d[0]]);q=lambda *p:np.int32(np.array(p)*16);w0=W*.034;ag=math.degrees(math.atan2(d[1],d[0]));cv2.ellipse(im,(int(B[0]),int(B[1])),(int(W*.030),int(w0+W*.006)),ag,90,270,(44,14,70),-1,cv2.LINE_AA);cv2.ellipse(im,(int(B[0]),int(B[1])),(int(W*.024),int(w0)),ag,90,270,(120,62,206),-1,cv2.LINE_AA)
        cv2.fillPoly(im,[q(B+n*(w0+W*.006),Q+d*W*.016,B-n*(w0+W*.006))],(44,14,70),cv2.LINE_AA,4);cv2.fillPoly(im,[q(B+n*w0,Q,B-n*w0)],(120,62,206),cv2.LINE_AA,4);cv2.fillPoly(im,[q(B-n*w0*.1,Q,B-n*w0 if n[1]>0 else B+n*w0)],(176,112,250),cv2.LINE_AA,4);M_=B+(Q-B)*.62;cv2.fillPoly(im,[q(M_+n*w0*.38,Q,M_-n*w0*.38)],(255,206,250),cv2.LINE_AA,4)
        if t>POKE+.08:
            k=W*(.050+.012*math.sin(t*50))
            for u in range(8): a=u*pi/4+.2;l=k*(1 if u%2 else .55);d=np.array([math.cos(a),math.sin(a)]);n=np.array([-d[1],d[0]]);cv2.fillConvexPoly(im,q(C+n*k*.10,C+d*l,C-n*k*.10),(255,255,255),cv2.LINE_AA,4)
    return im
def burst(new,old,t):
    a=(t-BANG)*30+.6;H,W=new.shape[:2]
    if a>11: return new
    C=np.array([W*.50,H*.27]);R0=W*(.07+.155*a**1.18);Y,X=np.mgrid[0:H,0:W].astype(np.float32);dx=X-C[0];dy=Y-C[1];r=np.hypot(dx,dy);an=np.arctan2(dy,dx);ed=R0*(1+.30*np.abs(((an/(2*pi)*9+.3)%1)*2-1)**.8+.10*np.sin(an*5+1));k=np.clip(1-ed/np.maximum(r,1)*.82,0.02,1)
    o=cv2.remap(old,(C[0]+dx*k).astype(np.float32),(C[1]+dy*k).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT).astype(np.float32);d=r-ed;px=W/540;m=np.clip(d/px+.5,0,1)[...,None];rim=np.clip(1-np.abs(d-7*px)/(6*px),0,1)[...,None];ink=np.clip(1-np.abs(d-1*px)/(2.6*px),0,1)[...,None];o=o*(1-rim*.75)+np.array([255,225,245],np.float32)*rim*.75;n=new.astype(np.float32);sh=np.clip(1+d/(26*px),0,1)[...,None]*.45;n=n*(1-sh);q=n*(1-m)+o*m;q=q*(1-ink)+np.array([60,16,56],np.float32)*ink;im=np.ascontiguousarray(np.clip(q,0,255).astype(np.uint8))
    g=np.random.default_rng(4)   # flying bits of the old picture
    for i in range(20):
        b=g.uniform(0,2*pi);v=g.uniform(.10,.30);p=C+np.array([math.cos(b),math.sin(b)])*W*(.10+v*a)+np.array([0,W*.004*a*a]);z=W*g.uniform(.015,.045)*(1-a/12);n_=g.integers(5,8);ph=g.uniform(0,6)+a*g.uniform(-.5,.5);P=[p+z*g.uniform(.6,1.2)*np.array([math.cos(ph+j*2*pi/n_),math.sin(ph+j*2*pi/n_)*.7]) for j in range(n_)];c=[(132,60,214),(74,200,92),(44,30,104),(255,92,158)][i%4];P=np.int32(np.array(P)*16);cv2.fillPoly(im,[P],c,cv2.LINE_AA,4);cv2.polylines(im,[P],True,(50,14,50),max(2,int(2.2*px)),cv2.LINE_AA,4)
    return im
ZH=[(HUG1,.06),(POP1,.14),(LEAP,.08),(SUN,.14),(BIG,.05),(SIT+.10,.05),(TAKE,.10),(ROAR,.15),(SHY,.04),(FACE+.16,.06),(SQZ,.09),(LOOK,.05)]
CUTS=(SUN+.10,NIGHT,TAKE,WIDE,CUT2,LIMP,FACE,HUGM-.06,BANG)
def final(t):
    im=base(t);H,W=im.shape[:2];z=1.
    if t>=BANG:
        im=hud(im,t)
        if t-BANG<11/30:
            if 'old' not in _c: _c['old']=final(BANG-1/30)
            im=burst(im,_c['old'],t)
        if t-BANG<.03: im=cv2.addWeighted(im,.45,np.full_like(im,255),.55,0)
    for h,am in ZH:
        a=t-h
        if 0<=a<.5: z=max(z,1+am*math.exp(-a*11))
    if any(-1e-6<=t-h<.032 for h in(POP1,SUN,ROAR)): im=cv2.addWeighted(im,.45,np.full_like(im,255),.55,0)
    if z>1.002: im=cv2.warpAffine(im,np.float32([[z,0,W*.5*(1-z)],[0,z,H*.5*(1-z)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    dt=1/60.
    if not any(t-dt-1e-6<=c<=t+dt+1e-6 for c in CUTS) and t<BANG and not TAKE<=t<WIDE:
        d=(cam(t+dt)-cam(max(0,t-dt)))[:2]/cam(t)[3]*W*.5;n=float(np.hypot(*d))
        if n>W*.010:
            n=min(n,W*.10);k=int(n)|1;K=np.zeros((k,k),np.float32);u=d/np.hypot(*d);cv2.line(K,tuple(np.int32(np.round((k-1)/2-u*np.array([1,-1])*(k-1)/2))),tuple(np.int32(np.round((k-1)/2+u*np.array([1,-1])*(k-1)/2))),1.,1);im=cv2.filter2D(im,-1,K/K.sum())
    if 'v' not in _c: Y,X=np.mgrid[0:H,0:W].astype(np.float32);_c['v']=(1-.16*np.clip(np.hypot((X/W-.5)*1.1,Y/H-.5)/.72,0,1)**2.6)[...,None].astype(np.float32)
    im=(im*_c['v']).astype(np.uint8)
    if t>=BANG: return im
    return tear(hud(im,t),t)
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
