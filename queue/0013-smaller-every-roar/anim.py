"""Every roar makes him smaller. One set per size, nested: the picture zooms in after each roar and turns 70 degrees, so whoever he has just roared at stands behind him as a giant.
The last landing place is the first picture: the city on the red hill is on the ladybird's back (look for the feelers and the black dots at second 0).
He stands at F. Units: he is 1.1 high in every set; the set k is Q[k] times bigger than set k+1."""
import os,sys,math,subprocess,numpy as np,cv2
import models as md, scene as s
from rigs import *
import rigs
from PIL import Image,ImageDraw,ImageFont
FPS=30
def keys(t,*k):
    if t<=k[0][0]: return k[0][1]
    for (a,x),(b,y) in zip(k,k[1:]):
        if t<=b: return x+(y-x)*io((t-a)/(b-a))
    return k[-1][1]
osc=lambda a,w=24,d=8:0. if a<=0 else math.exp(-a*d)*math.sin(a*w)
bump=lambda t,a,b,e=.1: io(seg(t,a,a+e))*(1-io(seg(t,b-e,b)))
# ---------------- the clock ----------------
TEND=13.6;NF=408
ROAR=[(-.12,.72),(2.05,2.55),(4.12,4.64),(7.05,7.55),(9.20,9.32),(TEND-.12,TEND+.72)]
POP=[.78,2.62,4.70,7.62,9.72];ZOOM=[(.98,1.42),(2.84,3.24),(4.92,5.32),(7.84,8.24),(10.12,10.80)]
HONK=(1.52,1.76);CROW=(3.36,3.86);COVER=5.42;LICK,UNLICK=6.10,6.62;LAND=10.86
Q=[33.,7.5,8.,10.,11.7];V=[83.,2.5,.33,.042,.0042,.00036]
F=V3(-.40,0,.05);TURN=math.radians(70)
def tau(t): return t if t<TEND/2 else t-TEND
def stage(t):
    k=sum(t>=z[1] for z in ZOOM);return k
def zu(t,k): return (lambda x:x*x*x*(x*(6*x-15)+10))(seg(t,*ZOOM[k]))
def msize(t):   # his size in the units of the set he is in (before the zoom)
    for k,p in enumerate(POP):
        if p<=t<ZOOM[k][1]:
            a=t-p;L=[(0,1.12),(.04,.60),(.08,.60),(.11,.85),(.15,.85),(.18,.36),(.22,.36),(.25,.52),(.28,.52),(.33,1/Q[k])];x=L[0][1]
            for (u,b),(v,c) in zip(L,L[1:]):
                if u<=a: x=mix(b,c,seg(a,u,v))
            return x
    return 1.
pre_=lambda M,o:[_p(M,i) for i in o]
def _p(M,i): i['m']=(M@np.vstack([i['m'].reshape(3,4),[0,0,0,1]]))[:3].ravel();return i
def about(P,k,a=0): return T(*P)@Sc(k)@R(roty(a))@T(*(-V3(*P)))
# ---------------- the ladybird and the city on her back ----------------
K0=Q[4];LTOP=V3(0,md.TOP,0);LP=V3(.86,0,-.24);LYAW=-1.12
def lady_city(t,M,line,face,big):   # M: matrix of the ladybird
    ta=tau(t);o=lady(dict(L0,gx=keys(t,(8.4,-.5),(9.3,-.5),(9.45,-.2)),blink=any(a<t<a+.10 for a in(8.62,9.42)),smile=1,ant=.05*math.sin(t*5)+.25*osc(t-9.2,16,4),sq=1+.03*math.sin(t*6) if not big else 1),M,line,face,fog=not face)
    j=0
    if big: j=.07*osc(t-LAND,30,6) if t>LAND else 0
    for m,x,z,k,ry in CITY:
        y,n=md.onback(x,z);up=n;fx=norm(np.cross(up,V3(0,0,1.)));A=np.eye(4);A[:3,0]=fx;A[:3,1]=up;A[:3,2]=np.cross(fx,up);A[:3,3]=(x,y,z);q=1.
        if big:   # the roar bends them, the landing makes them hop
            d=math.hypot((x-F[0]*-1/K0)*K0,(z)*K0);bl=bump(ta,-.05,.85,.15);q=1-.10*bl*abs(math.sin(ta*40+d*3));A=A@T(0,max(0,osc(t-LAND-.03*d,20,7))*.5/K0*(t>LAND),0)@R(rotz(-(-1)*(.10*bl*math.sin(ta*37+d*2)+.10*osc(t-LAND-.03*d,22,5))))
        g=M@A@R(roty(ry))@Sc(k/K0*(2-q),k/K0*q,k/K0*(2-q))
        if m=='tree': o+=[I('trunk',g@Sc(.8),shade=s.SH,line=1.4 if big else 0,flags=N_|(0 if big else NOINK)),I('crown',g@T(0,1.5,0),shade=(.62,.74,.72),line=2.2 if big else 0,flags=N_|(0 if big else NOINK),rim=.2)]
        else: o.append(I(m,g,shade=(.72,.68,.90),line=2.6 if big else .8,flags=N_,rim=.12))
    return o
def _city():
    g=np.random.default_rng(23);L=[];oc=[(-.4,.05,.62),(.2,.4,.5)];i=0
    def ok(x,z,r):
        if any(math.hypot(x-a,z-b)<r+c for a,b,c in oc): return False
        for sx,sz,sr in md.SPOT:
            if math.hypot(x+sx*K0,z+sz*K0)<sr*K0+r*.7: return False
        oc.append((x,z,r));return True
    for w,n in((0,1500),(1,900)):
        for _ in range(n):
            if w==0:
                z=-g.uniform(.45,5.6);x=g.uniform(-1.,1.)*(1.15-z*.30);r=.21
                if abs(x)>5.2 or (z>-1.7 and -1.1<x<.35): continue
                if ok(x,z,r): b=g.integers(6);h=g.uniform(.50,.98)*(1 if z<-1 else .75);hh=(120,80,165,60,205,140)[b];k=h/hh*(.72 if hh<100 else 1);L.append(('bld%d'%b,x,z,min(k,.0062),g.choice([0,.2,-.2])))
            else:
                z=g.uniform(-2.2,2.3);x=g.uniform(-1.2,1.2)*(1.2-z*.05);r=.105
                if ok(x,z,r): L.append(('house%d'%g.integers(4),x,z,.0155,g.uniform(-.4,.4)) if g.random()<.6 else ('tree',x,z,.070,g.random()*6))
    return [(m,-x/K0,-z/K0,k,ry+pi) for m,x,z,k,ry in L]
CITY=_city()
LM0=T(0,0,0)@R(roty(pi))@Sc(K0)@T(*(-LTOP))
def helis(t):
    ta=tau(t);o=[];b=max(0,ta+.05)
    for i,(x,y,z,k,ph) in enumerate(((.56,1.62,.10,.46,0),(-.78,1.90,-.9,.42,2.),(.75,.98,.55,.34,4.))):
        inn=eo(seg(ta,-1.75+.12*i,-.75+.12*i));dx=(1 if x>0 else -1)*(1-inn)*2.2;w=.05*math.sin(ta*5+ph);bl=(1.9*b+2.6*b*b)*(.8+.2*i);sg=1 if x>0 else -1
        if ta<-1.8 or ta>1.25: continue
        A=T(x+dx+sg*bl*1.1,y+w+.7*bl*(1 if i<2 else .5),z-bl*.8)@R(roty(-1.9*sg if x>0 else 1.9)@rotx(.15-.5*min(1,b*2))@rotz(sg*(b*9)));o+=[I('heli',A@Sc(k),shade=(.80,.62,.70),line=3.2,flags=N_,rim=.3),I('blade',A@Sc(k)@T(0,.27,.0)@R(roty(t*47+ph)),line=2,flags=N_|NOSHADOW,rim=0)]
    return o
# ---------------- the other sets ----------------
_r=np.random.default_rng(8)
S1=[('bld%d'%b,x,z,k,ry) for b,x,z,k,ry in((0,-5.6,-17,.075,.1),(2,2.6,-22,.085,-.1),(5,9.5,-21,.080,.2),(4,-13,-30,.09,0),(1,-1.6,-26,.10,.15),(3,7.,-15.5,.06,-.2),(4,15,-34,.09,.1),(0,-20,-26,.08,0),(5,-9,-38,.12,0),(2,4,-44,.13,0))]
S2=[(('tuft','tuft2')[i%2],*q) for i,q in enumerate((x,z,k,_r.random()*6) for x,z,k in [(_r.uniform(-4,4),-_r.uniform(1.4,5.5),_r.uniform(.30,.55)) for _ in range(46)]+[(-1.05,1.0,.34),(1.05,1.25,.32),(.86,-.9,.36),(-1.2,-.4,.4)])]
S3=[(('tuft','tuft2')[i%2],x,z,k,_r.random()*6) for i,(x,z,k) in enumerate([(_r.uniform(-7,7),-_r.uniform(3.2,9),_r.uniform(1.6,3.2)) for _ in range(40)]+[(-1.75,-1.2,1.3),(1.75,-1.5,1.4)])]
S4=[(('bb0','bb1')[i%2],x,z,k,_r.random()*6) for i,(x,z,k) in enumerate([(-2.9,-5,11),(3.4,-7,13),(-1.6,-10,14),(5,-12,16),(-6,-11,15),(1.9,-15,18),(-4,-17,19),(8,-18,18),(-9,-19,20),(.3,-22,22)])]+[('crumb',_r.uniform(-4,4),z,_r.uniform(.05,.22),_r.random()*6) for z in np.linspace(1.2,-7,22)]
def set_(k,t):
    o=[]
    if k==0: return lady_city(t,LM0,4.2,0,1)+helis(t)+[I('back',T(0,3,-34)@Sc(9.5,14.5,1),line=0,flags=FL|NOSHADOW,rim=0)]
    if k==1:
        o=[I('road',T(0,-.001,0),shade=(.62,.62,.80),line=0,flags=N_|NOINK,rim=0)]+[I(m,T(x,0,z)@R(roty(ry))@Sc(q),shade=(.72,.68,.90),line=3,flags=NOSHADOW,rim=.1) for m,x,z,q,ry in S1]
        o+=[I('lamp',T(-1.55,0.05,-3.9),line=3,flags=N_,rim=.1)]
        for x,z,q in((2.35,-6.2,1.15),(-3.6,-7,1.3),(5.4,-8,1.4),(.2,-9.5,1.4)): o+=[I('trunk',T(x,0,z)@Sc(q),line=2.6,flags=CAST),I('crown',T(x,2.15*q,z)@Sc(1.12*q),shade=(.62,.74,.72),line=3,flags=CAST,rim=.25)]
    if k in(2,3):
        for m,x,z,q,ry in(S2 if k==2 else S3):
            w=.05*math.sin(t*3+x*3);o.append(I(m,T(x,0,z)@R(rotz(w)@roty(ry))@Sc(q),shade=(.66,.80,.72),line=2. if k==3 else 0,flags=(CAST if k==3 else CAST|NOINK),rim=0))
        D=((-1.0,-2.1,.75),(1.25,-3,.9),(-2.3,-4,.9),(2.8,-4.6,1.),(.2,-5,.9)) if k==2 else ((-2.0,-4.5,3.2),(3.2,-7,4.),(-4.6,-8,4.4))
        for i,(x,z,q) in enumerate(D): o.append(I('daisy',T(x,0,z)@R(rotz(.06*math.sin(t*2.4+i)))@Sc(q),((1,1,1),(1,.86,.95),(1,.98,.72))[i%3],line=1.6 if k==2 else 2.6,flags=CAST,rim=0))
        if k==2:
            for x,z,q in((-4.6,-15,4.2),(3.9,-16,4.6),(-.6,-19,5.),(9,-18,5),(-10,-19,5)): o+=[I('trunk',T(x,0,z)@Sc(q),line=2.6,flags=0),I('crown',T(x,2.15*q,z)@Sc(1.12*q),shade=(.62,.74,.72),line=3,flags=0,rim=.25)]
        else: o+=[I('mush',T(-1.42,0,-1.9)@Sc(1.7),shade=(.76,.66,.86),line=3.6,flags=N_,rim=.3),I('mush',T(1.9,0,-2.9)@Sc(1.3),(1.,.9,.7),(.76,.66,.86),3.4,N_,rim=.3)]
    if k==4:
        for m,x,z,q,ry in S4: o.append(I(m,T(x,0,z)@R(roty(ry))@Sc(*((q*1.6,q,q*1.6) if m!='crumb' else (q*1.3,q,q))),(1,1,1) if m!='crumb' else (.86,.66,.50),(.62,.76,.70) if m!='crumb' else (.72,.60,.80),3. if m!='crumb' else 2.4,CAST if m=='crumb' else 0,rim=.2))
        o+=[I('ball',T(-1.15,.20,-1.3)@Sc(.24,.21,.24),(.66,.90,1),(.8,.88,1),3,N_|NOSHADOW,spec=.9,emis=.25)]
    if k<4:
        for i in range(4): x=(-20,-3,14,30)[i];o.append(I('cl%d'%i,T(x+6*math.sin(k*2.1),(19,27,21,30)[i],-80)@Sc(11,7,5),shade=(.90,.92,1),line=0,flags=NOSHADOW|NOINK|NOFOG,emis=.45,rim=0))
    return o
# ---------------- the one he roars at: beside him first, behind him and huge after the zoom ----------------
A_={1:((.76,0,-.42),-.72,.98,(.55,0,-10.5),-.34,4.3),2:((.50,0,.0),-.80,1.02,(.95,0,-4.7),-.42,3.3),3:((.50,0,-.02),-.72,.84,(.30,0,-7.0),-.03,2.4)}
def place(k,t):
    p0,y0,s0,p1,y1,s1=A_[k];u=zu(t,k);p0=V3(*p0)-F;p1=V3(*p1)-F;r=math.exp(mix(math.log(np.hypot(p0[0],p0[2])),math.log(np.hypot(p1[0],p1[2])),u));a=mix(math.atan2(p0[2],p0[0]),math.atan2(p1[2],p1[0]),u);sc=math.exp(mix(math.log(s0),math.log(s1),u))
    return T(F[0]+r*math.cos(a),0,F[2]+r*math.sin(a))@R(roty(mix(y0,y1,u)))@Sc(sc),u,sc
def enter(t,k): return eo(seg(t,ZOOM[k-1][1]-.10,ZOOM[k-1][1]+.16))
def rival(k,t):
    o=rival_(k,t)
    if t>ZOOM[k][0]+.2:   # giants far behind throw no shadow into the picture
        for i in o: i['flags']&=~CAST
    return o
def rival_(k,t):
    if not 0<k<4 or not(ZOOM[k-1][0]+.25<t<ZOOM[k][1] or (k<4 and ZOOM[k][0]<=t<ZOOM[k+1][0]+.18)): return []
    G,u,sc=place(k,t);a,b=ROAR[k];r=bump(t,a+.02,b+.05,.08);tr=math.sin(t*88);e=enter(t,k);G=T((1-e)*1.6,0,0)@G;hide=1.
    if k==1:
        h=bump(t,HONK[0],HONK[0]+.15,.05)+bump(t,HONK[1],HONK[1]+.20,.05);push=.34*eo(seg(t,a,a+.3))*(1-zu(t,1))
        G=G@T(0,.05*h,-push)@R(rotx(-.10*r-.05*osc(t-b,18,6))@rotz(.03*tr*r))@Sc(1+.05*h,1-.06*h+.03*tr*r,1);o=bus(G,4.2,h if h>.05 else 0)
        if t>ZOOM[1][1]: o=bus(G,4.2,bump(t,3.30,3.42,.04)+bump(t,3.95,4.05,.03))
        return o
    if k==2:
        p=dict(R0);c=bump(t,CROW[0],CROW[1],.08);p['gx']=.25;p['gy']=.0
        if t<a: p.update(neck=c,open=c*(.8+.2*math.sin(t*50)),wing=.9*c+.3*c*math.sin(t*40),sq=1+.12*c,lid=mix(.25,.55,c),lean=-.12*c)
        else:
            p.update(bald=t>a+.24,lean=-.22*r,sq=1-.08*r+.04*tr*r,wing=1.1*r,lid=0,es=1.25,ps=.6,neck=.3*r)
            if t>b: p.update(lid=0 if t<P2L else .35,es=1.2 if t<P2L else 1.,ps=.55 if t<P2L else 1,blink=0,down=0)
            if t>ZOOM[2][0]: p['down']=.86*zu(t,2)+.10*math.sin((t-5.3)*2.4)*(t>5.3);p['lid']=.42;p['es']=1.;p['ps']=.9;p['gy']=-.7;p['gx']=-.5;p['open']=.0
            if any(q<t<q+.1 for q in(5.75,6.7)): p['blink']=1
        return rooster(p,G@T(0,0,-.16*r),4.2)
    if k==3:
        p=dict(F0);p['gx']=.2;br=.5+.5*math.sin(t*7);p['sq']=1+.02*br
        if any(q<t<q+.1 for q in(5.62,8.75)): p['blink']=1
        l=bump(t,LICK-.05,UNLICK+.06,.05);p['open']=.75*l;p['sq']-=.10*bump(t,LICK-.22,LICK,.08)
        if t>=a: p.update(sq=1-.16*r+.06*tr*r-.10*osc(t-b,20,6),wx=1+.16*r,blink=r>.3,lid=.0 if t<ZOOM[3][0] else .35,es=1.2 if a<t<ZOOM[3][0] else 1.,ps=.6 if t<ZOOM[3][0] else 1.)
        if t>ZOOM[3][0]: p['gy']=-.9;p['gx']=-.2
        return frog(p,G@T(0,0,-.12*r),4.2)
    return []
P2L=4.95
# ---------------- the monster ----------------
FACE=(.62,1.03,.42)
def mstate(t):
    p=dict(P0);ta=tau(t);k=stage(t);tr=math.sin(t*97)
    p['step']=0;br=.012*math.sin(t*7);p['sq']=1+br
    # what he does between the roars
    if t<2.0:
        if t>.9: p.update(lid=0,ps=.6,es=1.15,gx=0,gy=-.4,hp=.12)
        if t>1.40: p.update(gx=keys(t,(1.4,-.8),(1.52,.9)),gy=0,ps=.75,hp=0);p['hy']=.25*p['gx']-.1;p['sq']+=.10*osc(t-HONK[0],24,7)
        if t>HONK[1]: p.update(lid=.36,ps=.9,es=1.,hy=.1)
    elif t<4.05 and t>2.7:
        p.update(lid=0,ps=.55,es=1.18,gx=keys(t,(3.2,-.3),(3.38,.9)),gy=.4,hy=.1);c=bump(t,CROW[0],CROW[1],.08);p['lean']=-.16*c;p['tilt']=.10*c;p['A']=(.52,.62+.05*tr*c,.05);p['B']=(-.52,.62-.05*tr*c,.05)
        if t>CROW[1]: p.update(lid=.42,ps=.9,es=1.,lean=0,tilt=0,gy=0)
    elif 4.75<t<7.05:
        w=io(seg(t,COVER,COVER+.12));p.update(lid=0,ps=.6,es=1.2,gx=keys(t,(5.3,0),(5.36,.0),(5.75,.0),(5.85,.95),(6.6,.9),(6.72,0)),gy=keys(t,(5.3,-.5),(5.42,0)),yaw=mix(.62,.40,w))
        cov=w*(1-io(seg(t,6.98,7.05)));p['A']=tuple(mix(V3(.5,.34,.1),V3(.13,.66,.52),cov));p['B']=tuple(mix(V3(-.5,.34,.1),V3(-.13,.66,.52),cov));p['sq']+=.10*osc(t-COVER,26,7)
        l=bump(t,LICK+.05,UNLICK+.05,.04);p['hr']=-.13*l-.16*osc(t-LICK-.05,26,7);p['hy']=-.16*l;p['blink']=1 if LICK+.04<t<LICK+.36 else 0
        sw=io(seg(t,LICK+.30,7.0));p['puff']=sw*(1+.05*tr*sw);p['red']=.85*sw;p['ps']=mix(.6,.38,sw);p['es']=1.2+.25*sw;p['tilt']=.025*tr*sw;p['sq']+=.06*sw
    elif 7.62<t<ZOOM[4][1]:
        if t<8.30: p.update(lid=0,ps=.6,es=1.18,gy=-.3)
        else:
            cov=bump(t,8.34,9.16,.10);p.update(lid=.0,ps=.8,es=1.12,gx=.9,gy=-.35,yaw=mix(.62,.55,cov));p['A']=tuple(mix(V3(.5,.34,.1),V3(.13,.66,.52),cov));p['B']=tuple(mix(V3(-.5,.34,.1),V3(-.13,.66,.52),cov))
            h=bump(t,8.92,9.20,.08);p['puff']=.45*h;p['sq']+=.10*h-.18*osc(t-9.2,26,7)
            if t>9.34: p.update(gx=keys(t,(9.36,.9),(9.46,0)),gy=0,ps=.42,es=1.25,lid=0,yaw=mix(.62,.12,io(seg(t,9.36,9.48))),A=(.44,.40,.2),B=(-.44,.40,.2));p['blink']=1 if 9.56<t<9.64 else 0
    elif t>=ZOOM[4][1]:
        a=t-LAND;p['yaw']=.35
        if a<0: p.update(A=(.5,.95,.1),B=(-.5,.95,.1),lid=0,ps=.4,es=1.25,gy=-.8,sq=1.18,open=.35)
        else:
            p['sq']=1-.42*math.exp(-a*9)*math.cos(a*24)+br;d=1-seg(a,.45,.8);an=a*16
            if a<.8: p.update(gx=.8*math.cos(an)*d,gy=.8*math.sin(an)*d,lid=0,ps=.5,es=1.2,tilt=.10*math.sin(a*11)*d,A=(.5,.45,.1),B=(-.5,.45,.1))
            else:
                p.update(gx=keys(a,(.8,0),(.88,-.9),(1.08,-.9),(1.18,.9),(1.42,.9),(1.52,0)),gy=keys(a,(.8,0),(.88,-.7),(1.42,-.6),(1.52,0)),ps=keys(a,(1.42,.6),(1.55,1.)),es=keys(a,(1.42,1.2),(1.55,1.)),lid=keys(a,(1.45,0),(1.6,.44)));p['hy']=.35*p['gx'];p['hp']=.10*(-p['gy'])
                g=bump(a,1.52,2.14,.1);p['open']=.20*g+.05*g*abs(math.sin(a*19));p['low']=.22*g;p['sq']+=.035*g*abs(math.sin(a*19));p['A']=tuple(mix(V3(.5,.34,.1),V3(.40,.62,.30),g));p['B']=tuple(mix(V3(-.5,.34,.1),V3(-.40,.62,.30),g))
    # the roars
    for i,(a,b) in enumerate(ROAR):
        if i==4:
            if a-.02<t<b+.06: h=bump(t,a,b+.04,.05);p['open']=.26*h;p['hp']=-.08*h
            continue
        an=.34 if i!=3 else .0;y=.38 if i in(0,5) else .62;x=io(seg(t,a-an,a-.06))*(1-seg(t,a-.04,a+.04)) if an else 0
        if a-an<t<a: p['sq']+=.13*x;p['hp']=.22*x;p['lean']=-.14*x;p['A']=tuple(mix(np.array(p['A']),V3(.50,.80,-.05),x));p['B']=tuple(mix(np.array(p['B']),V3(-.50,.80,-.05),x))
        r=io(seg(t,a-.05,a+.05))*(1-io(seg(t,b-.05,b+.08)))
        if r>0:
            big=1. if i!=3 else .92;p.update(open=max(p['open'],big*r*(1+.05*tr)),lean=mix(p['lean'],.10,r),hp=mix(p['hp'],-.10,r),yaw=mix(p['yaw'],y,r),lid=mix(p['lid'],.40,r),ps=mix(p['ps'],.7,r),es=mix(p['es'],1.,r),gx=mix(p['gx'],.3,r),gy=0,blink=0,tilt=.02*tr*r,sq=p['sq']+.07*r+.02*tr*r,puff=p['puff']*(1-r),red=p['red']*(1-seg(t,a,b)));w=.05*math.sin(t*71)*r
            p['A']=tuple(mix(np.array(p['A']),V3(.56,.78+w,-.02),r));p['B']=tuple(mix(np.array(p['B']),V3(-.56,.78-w,-.02),r))
    for k_,q in enumerate(POP):   # each shrink
        if q-.06<t<q+.34: a=t-q;p.update(lid=0,ps=.45,es=1.3,gx=0,gy=0,open=.0 if a<0 else .22,sq=p['sq']+.12*math.sin(a*60),A=(.52,.70,.1),B=(-.52,.70,.1),tilt=.10*math.sin(a*46))
    if 0<seg(t,*ZOOM[3])<1 and False: pass
    return p
def lady_top():  # top of her back in the units of set 4
    return (T(*LP)@R(roty(LYAW))@np.array([*LTOP,1.]))[:3]
LT4=lady_top();FLY=(9.98,LAND)
def zoom4(t):   # set 4 (ladybird) -> set 0: about the top of her back, turning until she looks away from us
    u=zu(t,4);r=Q[4]**u;tgt=LT4;a=(pi-LYAW-2*pi)*u;e=io(u);scr=tgt*(1-e);return T(*scr)@Sc(r)@R(roty(a))@T(*(-tgt)),u,scr,r
def off4(t):    # keep the ground at y=0 while the camera goes up with him
    _,u,scr,r=zoom4(t);return max(0,r*LT4[1]-scr[1])
def monster(t):
    p=mstate(t);m=msize(t)
    if ZOOM[4][0]-.6<t<ZOOM[4][1]+.0 and t>POP[4]+.30:
        M,u,scr,r=zoom4(t);x=seg(t,*FLY);end=LT4+(R(roty(pi-(pi-LYAW-2*pi)))[:3,:3]@V3(0,0,0));land=np.linalg.inv(T(0,0,0)@Sc(Q[4])@R(roty(pi-LYAW-2*pi))@T(*(-LT4)))@np.array([*F,1.]);pos=mix(F,land[:3],x)+V3(0,1.15*4*x*(1-x),0);q=M@np.array([*pos,1.]);k=max(m,1/Q[4])*r;return mon(p,T(*q[:3])@R(rotz(-6.283*2*io(seg(t,FLY[0],FLY[0]+.62))))@Sc(k))
    if ZOOM[4][1]<=t<LAND: x=seg(t,*FLY);return mon(p,T(F[0],Q[4]*1.15*4*x*(1-x),F[2]))
    k=stage(t);u=zu(t,k) if k<4 else 0;sc=m*(Q[k]**u if k<4 else 1);j=0
    if k<5 and t<ZOOM[4][0]-.15 and t>POP[0]: j=0
    return mon(p,T(F[0],j,F[2])@Sc(sc))
# ---------------- effects ----------------
RN=np.random.default_rng(7).random((40,64,6))
def poof(t,h,x,y,z,r0,n=16,life=.42,sz=.22,col=(1,.95,.90),flat_=.35,hero=0):
    o=[];a=(t-h)/life
    if 0<=a<1:
        for i in range(n): r=RN[int(h*10)%40,i];an=i/n*6.283+r[0]*.5;rr=r0*(.35+.75*eo(a));k=sz*(.6+.8*r[2])*(1-a)**.6;o.append(I('puff',T(x+rr*math.cos(an),max(.03,y+rr*flat_*r[1]*1.6),z+rr*math.sin(an)*.6)@R(roty(r[4]*6))@Sc(max(k,.004)),col,(.88,.80,.92),2.2,NOFOG|NOSHADOW|hero,rim=0,emis=.15))
    return o
def fx(t):
    o=[]
    for i,(a,b) in enumerate(ROAR):
        if i==4 or not a<t<b+.4: continue
        y=.38 if i in(0,5) else .62;d=V3(math.sin(y),.10,math.cos(y));c=F+V3(.18*math.sin(y),1.02,.30)
        n=0;h=a+.03
        while h<b-.06:
            x=(t-h)/.36
            if 0<x<1: rr=.20+.62*x;o.append(I('ring',T(*(c+d*(.25+1.5*x)))@R(roty(y)@rotx(-.1))@Sc(rr,rr,rr*2.2*(1-x)+.01),(1,.97,.80),(1,1,1),0,FL|NOSHADOW,rim=0))
            h+=.12
    for i,q in enumerate(POP):
        o+=poof(t,q,F[0],.45,F[2]+.1,.75,16,.40,.17,(1,.80,.92),1.1)
    o+=poof(t,LAND,F[0],.05,F[2]+.1,1.0,22,.5,.20)
    a,b=ROAR[2];h=a+.20   # the feathers leave
    if h<t<h+1.0 and t<ZOOM[2][0]+.2:
        x=t-h
        for i in range(26): r=RN[5,i];v=V3(.6+2.2*r[0],1.6*r[1]+.5,(r[2]-.5)*2.4+.25);P=V3(.50,.35+.5*r[3],0)+v*(1-math.exp(-3*x))/2.2+V3(.05*math.sin(x*9+i),-.35*x*x,0);o.append(I('feath',T(*P)@R(rotz(r[4]*6+x*(5*r[0]-2.5))@roty(x*4+i))@Sc(.17+.10*r[5]),(1,.99,.95) if i%6 else (.15,.55,.48),(.82,.80,.95),2.2,N_|NOSHADOW,rim=0))
    if LICK-.02<t<UNLICK+.10:   # the tongue
        G,_,sc=place(3,t);m=(G@np.array([0,.50,.44,1.]))[:3];x=eo(seg(t,LICK-.02,LICK+.05))*(1-io(seg(t,UNLICK,UNLICK+.09)));e=mix(m,F+V3(.30,.98,.46),x);w=.04*math.sin((t-LICK)*30)*math.exp(-(t-LICK)*5);md_=(m+e)/2+V3(0,-.05+w,.10*x);o.append(tube(np.eye(4),md.spline([m,md_,e],14),np.linspace(.050,.060,14),(255,116,140),shade=(.84,.58,.72),line=3.4,flags=N_,rim=.2,spec=.4));o.append(I('blob',T(*e)@Sc(.105,.12,.085),(1,.455,.55),(.84,.58,.72),3.4,N_,rim=.3,spec=.5))
    if LICK+.35<t<7.05:   # steam: he is holding it in
        for g in(-1,1):
            for i in range(4): a=((t*2.8+i/4)%1);o.append(I('puff',T(F[0]+g*(.40+.45*a)+.05,1.18+.25*a,.05)@Sc(.03+.42*a*(1-a)*.5),(1,1,1),(.86,.84,.94),2.2,NOFOG|NOSHADOW,rim=0,emis=.2))
    for q,x0 in((HONK[0],0),(HONK[1],0)):
        a=(t-q)/.22
        if 0<a<1:
            for i in range(5): an=-.9+.45*i+2.6;d=V3(math.cos(an),math.sin(an),0);P=V3(.42,.55,.5)+d*(.34+.22*a);o+=rod(np.eye(4),P,P+d*.16*(1-a),.022,(1,1,1),shade=(1,1,1),line=2.6,flags=N_|NOSHADOW,rim=0)
    if LAND+.05<t<LAND+.85:
        for i in range(4): an=t*9+i*pi/2;o.append(I('ball',T(F[0]+.42*math.cos(an),1.32,F[2]+.30*math.sin(an))@Sc(.065),(1,.86,.25),(.9,.7,.5),2.6,N_|NOSHADOW,emis=.3))
    return o
# ---------------- camera ----------------
HITS=[(POP[0],16,9),(HONK[0],8,12),(HONK[1],10,12),(POP[1],18,9),(POP[2],18,9),(LICK+.05,20,9),(POP[3],22,9),(POP[4],10,10),(LAND,58,5)]
def cam(t):
    ta=tau(t);k=lambda *a:keys(t,*a)
    h=k((0,3.12),(.70,3.30),(.80,3.15),(.95,2.7),(1.42,3.3),(1.9,3.2),(2.05,3.0),(2.12,3.35),(2.6,3.4),(2.8,2.8),(3.24,3.2),(3.8,3.1),(4.1,2.95),(4.2,3.3),(4.62,3.35),(4.9,2.8),(5.32,3.1),(5.45,2.55),(6.0,2.5),(6.12,2.75),(6.9,2.35),(7.05,2.35),(7.12,3.3),(7.6,3.35),(7.82,2.8),(8.24,3.3),(8.9,3.1),(9.3,3.0),(9.46,2.9),(9.7,3.1),(10.1,3.3),(10.8,4.2),(LAND+.1,3.9),(11.7,3.25),(12.3,3.0),(13.0,2.75),(13.4,2.85),(TEND,3.12))
    x=k((0,-.12),(.75,-.12),(.95,-.30),(1.42,-.03),(2.6,.0),(2.8,-.30),(3.24,.02),(4.62,.05),(4.9,-.3),(5.32,-.02),(5.45,-.24),(5.75,-.22),(6.0,-.04),(6.6,-.08),(6.95,-.30),(7.05,-.28),(7.15,.0),(7.6,.0),(7.82,-.3),(8.24,.10),(9.3,.12),(9.46,.05),(9.7,.10),(10.8,-.2),(12.2,-.25),(13.,-.30),(TEND,-.12))
    y=k((0,.98),(.75,1.0),(.95,.55),(1.42,.86),(2.05,.84),(2.12,.92),(2.6,.92),(2.8,.55),(3.24,.86),(4.1,.84),(4.2,.92),(4.62,.92),(4.9,.55),(5.32,.86),(5.45,.80),(6.9,.80),(7.05,.80),(7.15,.92),(7.6,.92),(7.82,.55),(8.24,.86),(9.3,.76),(9.7,.86),(10.1,.95),(10.8,1.25),(LAND+.1,1.0),(11.7,.92),(13.,.86),(TEND,.98))
    sh=np.zeros(2)
    for q,am,d in HITS:
        a=t-q
        if 0<a<1.2: sh+=am*math.exp(-a*d)*np.array([math.sin(a*83),math.cos(a*71)])
    for i,(a,b) in enumerate(ROAR):
        if i!=4: sh+=(20 if i in(0,5) else 15 if i!=3 else 18)*bump(t,a,b+.1,.06 if i not in(0,5) else .10)*np.array([math.sin(t*97),math.cos(t*83)])
    return x,y,h,sh
FOV=.42
def frame(t):
    x,y,h,sh=cam(t);k=stage(t);u=zu(t,k) if k<5 else 0;ins=[];oy=0;rigs._tn[0]=0;grow=0;fl=1
    if k==5: ins+=set_(0,t);fl=0;L10=V[0]
    elif k==4:
        L10=V[4]*(V[5]/V[4])**u
        if u>0:
            M,_,_,r=zoom4(t);oy=off4(t) if u<.55 else 0;fl=u<.55
            W=M@T(*LP)@R(roty(LYAW))
            ins+=pre_(M,set_(4,t)+rival(3,t)) if u<.55 else [I('back',T(0,3,-34)@Sc(9.5,14.5,1),line=0,flags=FL|NOSHADOW,rim=0)]
            ins+=lady_city(t,W,4.2,1 if u<.8 else 0,u>.5)
        else: ins+=set_(4,t)+rival(3,t)+lady_city(t,T((1-enter(t,4))*1.8,0,0)@T(*LP)@R(roty(LYAW)),4.2,1,0)
    else:
        L10=V[k]*(V[k+1]/V[k])**u
        if u<.42: ins+=pre_(about(F,Q[k]**u,TURN*u),set_(k,t));fl=k>0
        if u>.30: ins+=pre_(about(F,Q[k]**(u-1),TURN*(u-1)),set_(k+1,t))
        if u<.42: ins+=pre_(about(F,Q[k]**u,TURN*u),rival(k-1,t))
        for j in(k,k+1):
            if 0<j<4: ins+=rival(j,t)
        if k==3 and u>.3: ins+=lady_city(t,T((1-enter(t,4))*1.8,0,0)@T(*LP)@R(roty(LYAW)),4.2,1,0)
    mo=monster(t);ins+=mo+fx(t)
    if oy: ins=pre_(T(0,oy,0),ins)
    f=s.cam_frame([x,y+oy,0],h/2/math.tan(FOV/2),.10,0,FOV,L10/.3,t=t,ext=3.4+oy,light=(-.46,.74,.56),shake=sh)
    if not fl: f.R=1e-4
    f.sand=keys(t,(ZOOM[3][0]+.1,0),(ZOOM[3][1]-.1,.85)) if t<12 else 0
    im,he=s.render(f,ins);bl=0
    for z in ZOOM:
        q=seg(t,z[0],z[1]+.04)
        if 0<q<1: bl=math.sin(pi*q)**1.2
    c=((F[0]-x)/(h*9/16)+.5,.5-(.45-y)/h);return im,he,bl,c
# ---------------- picture ----------------
_c={}
def text(tx,sz,co):
    if (tx,sz,co) not in _c:
        if len(_c)>60: _c.clear()
        im=Image.new('RGBA',(1300,420),(0,0,0,0));d=ImageDraw.Draw(im);ink=(58,18,58,255);d.text((650,96),'HEIGHT',font=ImageFont.truetype(md.FONT,54),anchor='mm',fill=(255,255,255),stroke_width=10,stroke_fill=ink);d.text((650,226),tx,font=ImageFont.truetype(md.FONT,sz),anchor='mm',fill=co,stroke_width=19,stroke_fill=ink);_c[tx,sz,co]=np.asarray(im).astype(np.float32)
    return _c[tx,sz,co]
VAL=[100.,3.,.40,.05,.005,.0004]
def fmt(v):
    if v>=.995: return '%d M'%round(v)
    if v>=.00995: return '%d CM'%round(v*100)
    if v>=.00095: return '%d MM'%round(v*1000)
    return '%.1f MM'%(v*1000)
BACK100=LAND+1.50
def counter(t):
    v=VAL[0];pop=0
    for k,q in enumerate(POP):
        if t>=q: u=seg(t,q,q+.40);v=VAL[k]*(VAL[k+1]/VAL[k])**u;pop=max(pop,math.sin(pi*seg(t,q+.30,q+.62))*.26)
    if t>=BACK100: u=seg(t,BACK100,BACK100+.30);v=VAL[5]*(VAL[0]/VAL[5])**u;pop=math.sin(pi*seg(t,BACK100+.22,BACK100+.6))*.32
    w=1-seg(t,TEND-.6,TEND-.05) if t>BACK100 else 0;co=(255,int(mix(255,222,w)),int(mix(255,70,w)));red=0
    for q in POP: red=max(red,bump(t,q,q+.7,.05))
    if red>0: co=(255,int(mix(255,120,red)),int(mix(255,130,red)))
    return fmt(v),1+pop,co
def final(t):
    im,he,g,(cx,cy)=frame(t);H,W=im.shape[:2];cx*=W;cy*=H
    if g>.05:
        w0=1-cv2.dilate(he,np.ones((5,5),np.uint8)).astype(np.float32)/255;src=im.astype(np.float32)*w0[...,None];acc=src.copy();wa=w0.copy()
        for i in range(1,8):
            k=1+.030*g*i;M_=np.float32([[k,0,cx*(1-k)],[0,k,cy*(1-k)]]);acc+=cv2.warpAffine(src,M_,(W,H),borderMode=cv2.BORDER_REPLICATE);wa+=cv2.warpAffine(w0,M_,(W,H),borderMode=cv2.BORDER_REPLICATE)
        bl=np.where(wa[...,None]>.4,acc/np.maximum(wa,.4)[...,None],im);a=cv2.GaussianBlur(he,(0,0),.8*W/1080).astype(np.float32)[...,None]/255;im=(bl*(1-a)+im*a).astype(np.uint8)
    ln=.9*g;z=1.
    for i,(a,b) in enumerate(ROAR):
        if i!=4: ln=max(ln,(.85 if i in(0,5) else .7)*bump(t,a,b+.12,.08));z=max(z,1+.05*math.exp(-abs(t-a-.03)*9)*(t>a)) if i not in(0,5) else z
    if t>LAND: z=max(z,1+.07*math.exp(-(t-LAND)*10));ln=max(ln,.8*(1-seg(t,LAND,LAND+.3)))
    for q in POP+[LAND]:
        if -.001<=t-q<.05: im=cv2.addWeighted(im,.68,np.full_like(im,255),.32,0)
    if z>1.002: im=cv2.warpAffine(im,np.float32([[z,0,cx*(1-z)],[0,z,cy*(1-z)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    if ln>.03:
        rg=np.random.default_rng(int(round(t*FPS))%NF//2);ov=np.zeros((H,W),np.uint8);c=np.array([cx,cy]);r0=W*(.62+.35*(1-ln))
        for i in range(46):
            an=(i+rg.random()*.8)/46*2*pi;d=np.array([math.cos(an),math.sin(an)*1.45]);n=np.array([-d[1],d[0]]);wd=W*rg.uniform(.006,.018);r1=r0*rg.uniform(.92,1.3);cv2.fillConvexPoly(ov,np.int32([(c+d*r1)*16,(c+d*W*2.4+n*wd)*16,(c+d*W*2.4-n*wd)*16]),255,cv2.LINE_AA,4)
        A=(ov[...,None]/255.)*min(1,ln*1.3)*.62*(1-he[...,None]/255.);im=(im*(1-A)+255*A).astype(np.uint8)
    if 'v' not in _v or _v['v'].shape[0]!=H: Y,X=np.mgrid[0:H,0:W];_v['v']=(1-.12*np.clip(np.hypot((X/W-.5)*1.1,Y/H-.5)/.72,0,1)**2.6)[...,None].astype(np.float32)
    im=(im*_v['v']).astype(np.uint8);sm=cv2.resize(im,(W//4,H//4),interpolation=cv2.INTER_AREA);b=cv2.GaussianBlur(cv2.subtract(sm,(225,225,225,0)),(0,0),W/108);im=cv2.add(im,cv2.resize(cv2.convertScaleAbs(b,alpha=.45),(W,H)))
    tx,k,co=counter(t);k*=W/1080*1.06;q=cv2.warpAffine(text(tx,150,co),np.float32([[k,0,W/2-650*k],[0,k,H*.118-180*k]]),(W,H),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR);h=int(H*.27);a=q[:h,:,3:]/255;im[:h]=(im[:h]*(1-a)+q[:h,:,:3]*a).astype(np.uint8)
    return im
_v={}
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
