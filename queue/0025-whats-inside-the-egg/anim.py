"""What is inside this egg? Whatever hatches turns out to stand on a bigger egg, and the last egg is the Earth. The hen who sits down on it is the hen of the first frame.
Every egg is a level: egg n stands on the cap of egg n+1 and is Q times smaller. The camera pulls back from level 0 to level 3, and level 3 is level 0 again."""
import sys,math,subprocess,numpy as np,cv2,ctypes as ct
import models as md
import scene as s
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,norm
from PIL import Image,ImageDraw,ImageFont
FPS=30;pi=math.pi;V3=lambda *a:np.array(a,float);H_=NOFOG|HERO;C_=H_|CAST;FL=H_|NOINK|FLAT|NOSHADOW
c01=lambda x:min(1.,max(0.,x));seg=lambda t,a,b:c01((t-a)/(b-a));io=lambda x:x*x*(3-2*x);eo=lambda x:1-(1-x)**3;ei=lambda x:x**3;mix=lambda a,b,u:a+(b-a)*u
osc=lambda a,w=24,d=8:0. if a<=0 else math.exp(-a*d)*math.sin(a*w)
win=lambda t,a,b,d=.1,e=None:min(io(seg(t,a,a+d)),1-io(seg(t,b-(e or d),b)))
bk=lambda u:1+2.7*(u-1)**3+1.7*(u-1)**2   # overshoot
# ---------------- the clock ----------------
Q=5.;TEND=12.2;NF=366;INF=1e3
CR=[-.66,3.30,6.42,TEND-.66,INF,INF];B=[.80,4.22,7.22,INF,INF,INF];LOOK=[1.66,4.98,8.02];MA=[1.86,5.16,8.20];ME=[2.72,5.92,8.86]
SHADE=8.92;PLOP=10.0;SIT=10.75
def zk(t): return io(seg(t,2.92,3.62))+io(seg(t,6.05,6.72))+.42*io(seg(t,SHADE-.05,9.45))+.58*io(seg(t,PLOP-.06,SIT))
def drop(t):
    if t<9.2: return mix(5.2,2.1,eo(seg(t,SHADE,9.2)))
    if t<PLOP-.16: return mix(2.1,1.42,io(seg(t,9.2,9.7)))+.05*math.sin((t-9.2)*20)
    return mix(1.42,0,ei(seg(t,PLOP-.16,PLOP)))
HATCHED=lambda n,t:t>=B[n]
def gap(n,t):
    a=t-CR[n]
    if a<0: return 0.
    b=t-B[n] if B[n]<INF else t-TEND-B[0];o=.27*bk(seg(a,0,.22))+.035*math.sin(t*2*pi/.2)*seg(a,.2,.4)
    return o*(1-io(seg(b,-.30,-.16)))+.03*(b>-.16)+.02*math.sin(t*70)*(b>-.16)
def rise(n,t): a=t-B[n];return bk(seg(a,0,.26)) if a>=0 else 0.
# ---------------- helpers ----------------
_tn=[0];LK=[1.];DK=[1.];_c={};GLOW=[]
def tube(P,r,vc,**f):
    i=_tn[0]%md.NT;_tn[0]+=1;v,t=md.tubemesh(P,r,vc);s.L.set_mesh(md.ID['tube%d'%i],len(v),v.ctypes.data_as(ct.c_void_p),len(t),t.ctypes.data_as(ct.c_void_p));return I('tube%d'%i,T(),**f)
def bez(a,b,c,n=16): u=np.linspace(0,1,n)[:,None];return a*(1-u)**2+2*b*u*(1-u)+c*u*u
ap=lambda M,p:(M@np.r_[p,1.])[:3]
sc3=lambda G:abs(np.linalg.det(G[:3,:3]))**(1/3)
def F(sh,line,rim=.4,**k): return dict(shade=sh,line=line*LK[0],flags=C_,rim=rim,**k)
def eye(e,r,gx=0,gy=0,ps=1.,lid=0,lidr=0,lc=(1,1,1),ls=(.8,.6,.7),line=3.2,blink=0,ec=(1,1,1),pc=(.10,.06,.15),iris=None):
    line*=LK[0]
    if blink: return [I('ball',e@Sc(r,r*1.1,r*.6),lc,ls,line,H_|NOSHADOW,rim=0)]+[I('blob',e@T(k*r*.17,-r*.25*(1-(k/5)**2)*(1 if blink==1 else -1),r*.62)@Sc(r*.15,r*.11,r*.12),(.16,.07,.14),(1,1,1),0,FL) for k in range(-5,6)]
    g=e@T(gx*r*.42,gy*r*.42,r*.40)@R(roty(gx*.35)@rotx(-gy*.35));o=[I('ball',e@Sc(r,r*1.10,r*.60),ec,shade=(.84,.84,.97),line=line,flags=H_|NOSHADOW,rim=0)]
    if iris is not None: o.append(I('ball',g@T(0,0,-.03*r)@Sc(.66*r*max(.7,ps),.70*r*max(.7,ps),.26*r),iris,(1,1,1),0,FL))
    o+=[I('ball',g@Sc(.52*r*ps,.62*r*ps,.27*r),pc,(1,1,1),0,FL),I('ball',g@T(-.17*r*ps,.25*r*ps,.25*r)@Sc(.19*r*ps,.21*r*ps,.06*r),line=0,flags=FL)]
    if ps>.8: o.append(I('ball',g@T(.20*r*ps,-.24*r*ps,.25*r)@Sc(.11*r*ps,.11*r*ps,.05*r),line=0,flags=FL))
    if lid>0: o.append(I('lid',e@R(rotz(lidr))@T(0,r*1.12*(1-1.5*lid),0)@Sc(r*1.07,r*1.36,r*.74),lc,ls,line*.8,H_|NOSHADOW,rim=0))
    return o
def drops(G,pts,t,r=.05,sp=1.7):
    o=[]
    for i,(a,b,c) in enumerate(pts): w=(t*sp+i*.37)%1;o.append(I('ball',G@T(a*(1+.35*w),b+.35*w-.55*w*w,c)@Sc(r,r*1.5,r),(.55,.88,1),(.8,.9,1),2.4*LK[0],H_|NOSHADOW,rim=0,spec=.5))
    return o
def puffs(o,p,a,n,r,col=(1,.97,.93),seed=0,up=1.,sh=(.80,.76,.90),flat_=1.):
    if not 0<a<1: return
    g=np.random.default_rng(seed)
    for i in range(n): d=norm(g.normal(size=3)*V3(1.2,.8,1));d[1]*=flat_;k=r*g.uniform(.35,.6)*math.sin(pi*min(1,a**.55))*(1-.3*a);o.append(I('puff',T(*(p+d*r*(.5+1.9*eo(a))+V3(0,up*a,0)))@Sc(max(.01,k)),col,sh,3*LK[0],H_|NOSHADOW,rim=0))
# ---------------- the hen ----------------
def hen(G,t):
    """t: 0 is the first frame; from PLOP-TEND to 0 she is the one who sat down on the Earth"""
    o=[];f=F((.74,.74,.93),4.4);l=t+TEND if t<0 else None;v=dict(op=0.,blink=0,gx=0,gy=0,ps=.55,es=1.,wing=.15,flap=0,hy=.25,hp=0,hr=0,hop=0,sq=1.,shake=0,sweat=0,leg=0)
    if l is not None:
        d=drop(l);v['hop']=d
        if l<PLOP: v.update(leg=1,wing=.9,flap=.35*math.sin(t*38),blink=2,hy=.5)
        else:
            a=l-PLOP;v.update(blink=2,sq=1-.42*math.exp(-a*7)*math.cos(a*22),hr=.10*math.sin(a*9)*(1-seg(a,1.,1.4)),hy=.3+.25*math.sin(a*4.5)*(1-seg(a,1.2,1.5)),wing=.15+.5*math.exp(-a*5));G=G@R(roty(.16*math.sin(a*15)*win(a,.35,1.15,.1)))@T(.05*math.sin(a*15)*win(a,.35,1.15,.1),0,0)
            q=l-(CR[3]-.62)
            if q>0: v.update(blink=0,ps=.6,gy=0,gx=0,hy=.2,hr=0,hop=.16*win(l,CR[3]-.62,CR[3]-.42,.08),es=1.1)
            if q>.22: v.update(gy=-.9,hp=.30,ps=.45,es=1.15)
            q=l-CR[3]
            if q>0: u=io(seg(q,.12,.34));v.update(op=u,hp=mix(.30,-.12,u),gy=mix(-.9,-.45,u),es=1.15+.25*u,ps=.40,hop=.30*win(q,0,.24,.1),wing=mix(.2,1.75,u),flap=.45*u*math.sin(t*2*pi/.14),sweat=u,shake=.02*u)
    elif t<B[0]: v.update(op=1,hp=-.12,gy=-.45,es=1.4,ps=.40,wing=1.75,flap=.45*math.sin(t*2*pi/.14),sweat=1,shake=.02)
    else:
        a=t-B[0];v.update(op=1-io(seg(t,1.5,1.62)),es=1.35,ps=.38,gy=-.9,hp=.32,wing=mix(1.9,.35,io(seg(t,1.4,1.7))),flap=.4*math.sin(t*45)*(1-seg(t,1.4,1.6)),sweat=1,hy=.2,hop=.3*math.sin(pi*seg(a,.0,.42)))
        if t>MA[0]: q=osc(t-MA[0]-.05,26,6);v.update(gx=0,gy=mix(-.9,0,seg(t,2.12,2.2)),hp=mix(.32,0,io(seg(t,2.10,2.25)))+.1*q,ps=.36,es=1.38,sweat=0,blink=int(2.38<t<2.45))
        if t>CR[1]-.40: v.update(op=.9,gy=-.8,hp=.2,sweat=1,wing=1.7,flap=.4*math.sin(t*45),es=1.4)
    G=G@T(v['shake']*math.sin(t*61),v['hop'],0)@Sc(.90,.84,.90)@Sc(1/math.sqrt(v['sq']),v['sq'],1/math.sqrt(v['sq']))
    o.append(I('hbody',G,**f));op=v['op']
    for g in(-1,1): o.append(I('hwing',G@T(g*.70,.80,.05)@R(rotz(g*(v['wing']+v['flap']))),**f))
    if v['leg']:
        for g in(-1,1): o.append(I('hleg',G@T(g*.34,-.02,.05)@R(rotx(.25*math.sin(t*16+g))@rotz(g*.12)),**F((.8,.6,.6),3.6)))
    hd=G@T(0,1.52,.36)@R(roty(v['hy'])@rotx(v['hp'])@rotz(v['hr']))@T(0,.10,0)@Sc(1.12);o.append(I('hhead',hd,**f));o.append(I('comb',hd,**F((.72,.5,.7),3.8,spec=.3)));o.append(I('wat',hd@T(0,-.16*op,-.02),**F((.72,.5,.7),3.2)))
    b=hd@T(0,-.06,.40);o.append(I('bku',b@R(rotx(-.55*op))@Sc(1+.25*op),**F((.82,.62,.6),3.6)));o.append(I('bkl',b@R(rotx(.75*op))@Sc(1+.25*op),**F((.82,.62,.6),3.6)))
    if op>.1: o.append(I('blob',b@T(0,-.02,.06)@Sc(.17,.17*op,.14),(.50,.06,.16),(1,1,1),0,FL))
    for g in(-1,1): o+=eye(hd@T(g*.22,.17,.34)@R(roty(g*.42)@rotx(-.12)),.165*v['es'],v['gx'],v['gy'],v['ps'],line=3.2,blink=v['blink'])
    for g in(-1,1):
        if v['blink']==2 : o.append(I('ball',hd@T(g*.36,-.05,.26)@R(roty(g*.8))@Sc(.08,.055,.02),(1,.62,.66),(1,1,1),0,FL))
    if v['sweat']: o+=drops(hd,((-.55,.45,.1),(.55,.42,.1),(-.62,.12,.1),(.62,.10,.1)),t,.055,2.2)
    return o
# ---------------- what is inside ----------------
def creature(n,G,t):
    """returns instances and the matrix that carries the cap"""
    a=t-B[n];r=rise(n,t);o=[];shs=((.70,.42,.62),(.55,.50,.80),(.66,.72,.94))[n];f=F(shs,4.6)
    roar=win(t,B[n]+.04,LOOK[n]-.10,.10,.14);look=win(t,LOOK[n],ME[n]+.05,.14,.1);cute=t>LOOK[n]+.04;scared=t>ME[n]+.05
    if n==2 and t>SHADE: cute=0;scared=1;look=0
    hap=osc(t-MA[n],22,3.)*.05;y=mix(-1.75,0,r)+(.24,.26,.40)[n]*roar+.12*abs(math.sin((t-MA[n])*11))*win(t,MA[n],ME[n],.1)
    shk_=.030*roar*math.sin(t*83)+(.018*math.sin(t*71) if scared else 0)
    sq=1+.10*osc(a-.10,20,5)+hap;X=G@T(shk_,y,0)@T(0,.9,0)@R(rotx(.10*roar-.16*look+(.10 if scared and n<2 else 0)+(-.22*io(seg(t,SHADE+.1,9.3)) if n==2 else 0))@rotz(.05*math.sin(t*9)*win(t,MA[n],ME[n],.1))@roty((.10*math.sin(t*23)*roar)+(.12,-.12,0)[n]*(1-roar)))@T(0,-.9,0)@Sc(1/math.sqrt(sq),sq,1/math.sqrt(sq))
    op=roar>.35;m='cr%d%s'%(n,'o' if op else 'c');o.append(I(m,X,**f))
    if op: o.append(I('te%d'%n,X,**F((.82,.74,.86),3.,.2)));o.append(I('blob',X@T(0,(1.52,1.45,1.24)[n]+.05*math.sin(t*41),(.80,.72,.72)[n])@R(rotx(.10))@Sc((.34,.28,.44)[n],.10,.34),(1,.45,.56),(.80,.5,.72),3.4*LK[0],H_|NOSHADOW,rim=.4,spec=.5))
    else: o.append(I(('wo%d' if scared or not cute else 'gr%d')%n,X,line=0,flags=FL,rim=0))
    ang=0 if cute or scared else 1;ps=.34 if scared else .42 if not cute else .95;es=1.18 if scared else 1.05 if not cute else 1.22;gx=0;gy=.1*ang+(.95 if look>.4 else 0)+(-.95 if scared and n<2 else 0)+(.95 if n==2 and t>SHADE else 0);bl=0
    if MA[n]+.40<t<MA[n]+.47: bl=1
    if n<2 and t>MA[n+1]: gy=-.9 if t<MA[n+1]+.25 else 0.
    if n==0:
        for g in(-1,1): o+=eye(X@T(g*.40,2.66,.56)@R(roty(g*.22)@rotx(-.10)),.30*es,gx,gy,ps,.25*ang,g*.50,(1,.33,.16),shs,3.6,bl,ec=(1,.97,.70) if ang else (1,1,1))
        o.append(I('fin0',X,**F((.8,.6,.6),3.6)))
        for g in(-1,1): u=ap(X,V3(g*.60,1.62,.40));w=math.sin(t*26+g)*.10*roar;v=ap(X,V3(g*(.84-.30*scared),1.40+.34*roar+w+.5*scared,.80));o.append(tube(bez(u,(u+v)/2+ap(X,V3(g*.12,0,0))-ap(X,V3(0,0,0)),v,10),np.linspace(.15,.11,10)*sc3(X),(255,86,40),**f));o.append(I('claw0',T(*v)@R(X[:3,:3]/sc3(X)@rotz(-g*.2))@Sc(1.15*sc3(X)),**f))
    if n==1:
        for g in(-1,1):
            o+=eye(X@T(g*.36,2.34,.80)@R(roty(g*.25)@rotx(-.05)),.32*es,gx,gy,ps,.25*ang,g*.50,(.32,.19,.75),shs,3.6,bl,ec=(.80,1,.36) if ang else (1,1,1))
            for x,yy,z,rr in((.78,2.52,.56,.16),(.93,2.18,.44,.13),(.72,1.98,.68,.11)): o+=eye(X@T(g*x,yy,z)@R(roty(g*.85)),rr*es,gx,gy,min(1.,ps*1.3),0,line=2.8,blink=bl,ec=(.80,1,.36) if ang else (1,1,1))
        kk=sc3(X)
        for g in(-1,1):
            for i in range(4):
                p=(i-1.5);wv=roar*math.sin(t*24+i*1.7+g)*.16+(1-roar)*math.sin(t*7+i)*.04;e=eo(seg(a,-.02+.03*i,.22+.03*i));u=V3(g*.78,1.72+.12*i,-.10+.1*p)
                kn=V3(g*mix(1.0,1.50+.12*i,e),mix(1.6,2.15+.42*i+.35*roar,e)+wv,.15+.10*p);ft=V3(g*mix(1.0,1.98+.10*math.sin(i*2)-.55*scared,e),mix(1.2,.55+.62*i+1.0*roar*(i>1),e)-wv,.55-.1*i);P=np.concatenate([bez(u,(u+kn)/2+V3(0,.18,0),kn,10),bez(kn,(kn+ft)/2+V3(g*.18,.10,0),ft,12)[1:]]);P=np.array([ap(X,q) for q in P]);k_=len(P);C=np.where((np.arange(k_)//3%3==2)[:,None],V3(150,255,60),V3(82,48,190));o.append(tube(P,np.r_[np.linspace(.17,.15,10),np.linspace(.15,.035,k_-10)]*kk,C,**f))
    if n==2:
        o+=eye(X@T(0,2.42,.86)@R(rotx(-.06)),.52*mix(1,es,.6),gx,gy,ps*.95,.42*ang,0,(.47,.75,.98),shs,4.,bl,iris=(.20,.62,1.) if not ang else (1.,.36,.20))
        kk=sc3(X)
        for g in(-1,1):
            o.append(I('yhorn',X@T(g*.86,2.70,-.05)@R(rotz(-g*.95))@Sc(-g if g<0 else -1,1,1),**F((.8,.6,.6),4.)))
            u=ap(X,V3(g*.95,1.85,.05));w=.14*math.sin(t*27+g)*roar;hi=max(roar,.0);v=ap(X,V3(g*mix(1.25,1.95,hi),mix(1.45,2.95,hi)+w,mix(.85,.45,hi)))
            if scared: v=ap(X,V3(g*.62,1.62+.03*math.sin(t*50),1.05))
            o.append(tube(bez(u,(u+v)/2+ap(X,V3(g*.35,-.25,0))-ap(X,V3(0,0,0)),v),np.linspace(.36,.27,16)*kk,(236,246,255),**f));o.append(I('yclaw',T(*v)@R(X[:3,:3]/kk@rotz(-g*.2))@Sc(kk),**F((.62,.68,.9),4.2)))
    if scared: o+=drops(X,((-1.,2.75,.3),(1.,2.75,.3),(-1.12,2.35,.3),(1.12,2.35,.3)),t,.085,2.2)
    if look>.5 and MA[n]<t<ME[n]:
        for i in range(6): w=((t-MA[n])*1.25+i/6.)%1;g=(-1)**i;o.append(I('heart',X@T(g*(1.25+.35*math.sin(i*2.1)+.12*math.sin(w*9+i)),2.2+1.5*w,.6)@R(roty(math.sin(t*5+i)*.5)@rotz(g*.2))@Sc(.26*math.sin(pi*w)**.6+.004),shade=(.8,.5,.75),line=3.*LK[0],flags=H_|NOSHADOW,rim=.4,spec=.6))
    cy=mix(0,(1.62,1.52,1.62)[n],min(1.15,r))+(.62,.9,.9)[n]*math.sin(pi*seg(a,.02,.46))*(a<.46)+.05*osc(a-.46,30,9);cap_=X@T(0,cy,-.05)@R(rotz((.09,-.07,.0)[n]*seg(a,.1,.4)+.03*math.sin(t*8)*(cute and not scared))@rotx(-.05));return o,cap_
def peep(n,G,t):
    """eyes in the dark of the crack"""
    k=n%3;o=[I('blob',G@T(0,1.22,-.02)@Sc(.88,.86,.86),(.07,.02,.10),(1,1,1),0,FL)];lk=.5+.5*seg(gap(n,t),.05,.2);sx=.10*math.sin(t*2*pi/1.05) if n%3 else 0;bl=max(.06,1-win(t,B[n]-.62,B[n]-.50,.05)) if n in(1,2) else 1.
    e=lambda x,y,z,r,co,sl=1,ir=None:o.extend([I('ball',G@T(x,y,z)@R(roty(x*.9))@Sc(r,r*1.0*lk*bl,.03),co,(1,1,1),0,FL)]+([I('ball',G@T(x*.94,y,z+.035)@R(roty(x*.9))@Sc(r*.68,r*.70*lk*bl,.03),ir,(1,1,1),0,FL)] if ir else [])+[I('ball',G@T(x*.94+sx*r,y,z+.06)@R(roty(x*.9))@Sc(r*(.20 if sl else .36),r*(.80 if sl else .42)*lk*bl,.03),(.07,.02,.10),(1,1,1),0,FL)])
    if k==0:
        for g in(-1,1):
            e(g*.30,1.47,.78,.225,(1,.80,.10),1,(1,.36,.08));o.append(I('box',G@T(g*.27,1.70,.86)@R(rotz(g*.46))@Sc(.62,.24,.05),(.07,.02,.10),(1,1,1),0,FL));GLOW.append((ap(G,V3(g*.30,1.45,.9)),.62*sc3(G),(255,110,20)))
            o.append(I('claw0',G@T(g*.66,1.30,.72)@R(roty(g*.7)@rotx(.5))@Sc(1.25),(1,1,1),**F((.7,.42,.62),3.4)))
    if k==1:
        for g in(-1,1):
            for x,y,r in((.21,1.46,.165),(.50,1.50,.105),(.68,1.42,.075),(.41,1.33,.07)): e(g*x,y,.84*math.sqrt(1-min(.96,x*x)),r,(.70,1,.15),0)
            GLOW.append((ap(G,V3(g*.3,1.45,.9)),.62*sc3(G),(120,255,30)))
            for i in(0,1): x=g*(.80-.22*i);z=math.sqrt(1.04-x*x);w=.05*math.sin(t*19+i*2+g);P=[ap(G,V3(*q)) for q in bez(V3(x*.8,1.35,z*.8),V3(x*1.1,1.95+w,z*1.15),V3(x*1.12+g*.05,1.0+w,z*1.12),14)];o.append(tube(P,np.linspace(.085,.03,14)*sc3(G),np.where((np.arange(14)//3%2==1)[:,None],V3(150,255,60),V3(82,48,190)),**F((.55,.5,.8),3.2)))
    if k==2:
        e(0,1.46,.82,.40,(1,.96,.92),0,(.20,.62,1.));GLOW.append((ap(G,V3(0,1.45,.9)),.75*sc3(G),(90,190,255)))
        for g in(-1,1): o.append(I('yclaw',G@T(g*.70,1.20,.66)@R(roty(g*.8)@rotx(.35))@Sc(.55),**F((.62,.68,.9),3.6)))
    return o
# ---------------- the stack ----------------
def stack(t):
    z=zk(t);ins=[];Gs={};G=Sc(Q**(5-z));lv={}
    for n in range(5,-1,-1):
        k=Q**(n-z);LK[0]=min(1.1,max(.12,k**.62));a=t-CR[n];sq=1.;o=[];kind=n%3;Gs[n]=G
        if t<B[n]: # little jumps of the egg
            j=sum(osc(t-h,34,9)*(t>h) for h in(CR[n]-.40,CR[n]-.02)) if n<4 else 0;tr=seg(gap(n,t),.0,.2);tb=t-B[n] if n<3 else t-TEND-B[0];qk=seg(tb,-.32,-.1) if n<3 else 0;sq=1-.09*max(0,j)+.05*min(0,j)*-1-.10*io(qk);E=G@T(0,-.03+.10*max(0,j)*(n<4),0)@R(rotz(.035*math.sin(t*2*pi/.2)*tr+.05*qk*math.sin(t*2*pi/.075)))@Sc(1/math.sqrt(sq),sq,1/math.sqrt(sq))
        else: sq=1+.08*osc(t-B[n],22,6);E=G@T(0,-.03,0)@Sc(1/math.sqrt(sq),sq,1/math.sqrt(sq))
        f=F(((.52,.56,.86),(.66,.48,.80),(.55,.62,.84))[kind],4.6,.28,spec=.35);
        if n>z+.9: f['flags']=H_;f['spec']=0
        f['col']=(DK[0],)*3 if n>=3 and t<PLOP else (1,1,1);g_=gap(n,t)
        if g_==0 and not HATCHED(n,t): o.append(I('egg%d'%kind,E,**f));cap_=E
        else:
            o.append(I('bot%d'%kind,E,**f));c2=dict(line=0,flags=FL)
            o.append(I('crb',E,**c2))
            if HATCHED(n,t): p,cap_=creature(n,E,t);o+=p
            else:
                cap_=E@T(0,1.3,-.98)@R(rotx(-g_))@T(0,-1.3,.98)
                if g_>.05: o+=peep(n,E,t)
            o.append(I('top%d'%kind,cap_,**f));o.append(I('crt',cap_,**c2))
        if k<9: o.append(I('nest',G@T(0,-.02,0)@Sc(1.12,1.0,1.12),(DK[0],)*3 if t<PLOP and n==3 else (1,1,1),**dict(F((.70,.52,.60),2.6,.2),flags=C_ if n<=z+.6 else H_)))
        if 0<=t-B[n]<1.4 and n<3:   # pieces of shell and dust
            b=t-B[n];g=np.random.default_rng(n+4);cols=[((40,130,230),(110,210,80),(255,244,226)),((255,64,140),(255,232,120),(255,244,226)),((0,186,186),(255,244,210),(0,120,150))][n]
            for i in range(34):
                an=g.uniform(0,2*pi);v0=V3(math.cos(an)*g.uniform(1.5,6),g.uniform(2.5,9.5),math.sin(an)*g.uniform(.5,4)+1.);p=V3(math.cos(an)*.9,1.5,math.sin(an)*.9)+v0*b-V3(0,10.5*b*b,0);sp=g.uniform(-12,12,3);r_=math.hypot(p[0],p[2]);fl=-.17*r_*r_/1.6+.03;z_=g.uniform(.10,.26)
                if p[1]<fl: p[1]=fl;sp=sp*0+V3(1.5,i,0)
                zz=z_*(1-seg(b,1.1,1.4));
                if zz>.01: o.append(I('shard',G@T(*p)@R(rotx(sp[0]*b)@roty(sp[1]*b)@rotz(sp[2]*b))@Sc(zz),tuple(V3(*cols[g.integers(3)])/255),(.68,.58,.8),2.8*LK[0],H_|NOSHADOW,rim=.1))
            if b<.6: w=[];puffs(w,V3(0,1.5,.3),b/.6,14,1.5,seed=n,up=.4);[i_.__setitem__('m',(G@np.r_[np.array(i_['m']).reshape(3,4),[[0,0,0,1]]])[:3].ravel()) for i_ in w];o+=w
        if n==3 and z<2.75 and z>1.2: # what grows on the Earth
            g=np.random.default_rng(6);sh_=1-io(seg(z,2.45,2.75))
            for i in range(90):
                x=g.uniform(-.62,.62);zz_=g.uniform(-.25,.60);rr=math.hypot(x,zz_);h=g.uniform(.030,.055)*sh_;ty=g.random();yy=1.2+1.2*math.sqrt(max(0,1-rr*rr/1.0))-.02
                if rr<.34 or h<.002: continue
                P_=G@T(x,yy-.012,zz_)@R(rotz(-x*.8)@rotx(zz_*.8))
                if ty<.75: o.append(I('puff',P_@T(0,h*.9,0)@Sc(h*.8,h*1.2,h*.8),tuple(V3(.26,.74,.30)*DK[0]),(.6,.7,.8),2.4,H_|NOSHADOW,rim=.2))
                else: o.append(I('puff',P_@T(0,h*3.4,0)@Sc(h*1.8,h*.9,h),(DK[0],)*3,(.82,.88,1),2.4,H_|NOSHADOW,rim=.0))
        if n in(0,3) and (n==0 or t>SHADE-.1): o+=hen(cap_@T(0,md.HE-.12,0),t if n==0 else t-TEND)
        lv[n]=o;d=drop(t)
        nx=cap_@T(0,md.HE-.03,0)@Sc(1/Q)
        if n==3 and t>PLOP-.2: nx=nx@Sc(1+.9*(1-c01(d/1.1)),max(.02,c01(d/1.1)),1+.6*(1-c01(d/1.1)))
        G=nx
    hide=3 if t>PLOP-.01 else 0
    for n in range(5,-1,-1):
        k=Q**(n-z)
        if n<hide or k<.0065 or k>150: continue
        for i in lv[n]:
            if DK[0]<1 and n<3 and not(int(i['flags'])&FLAT): i['col']*=DK[0]
        ins+=lv[n]
    return ins,Gs,z
def camera(t,Gs,z):
    """target, width"""
    def an(n):
        h=io(seg(t,B[n]-.02,B[n]+.30)) if n<3 else 0;y=mix(2.12,2.72,h);w=mix(3.75,4.75,h)
        if n<3: ro=win(t,B[n]+.1,LOOK[n],.2);w-=.35*ro+.0;w-=(0,.0,.0)[n];w-=.18*win(t,MA[n],ME[n],.3)
        return ap(Gs[n],V3(0,0,0))+Q**(n-z)*V3(0,y,0),w
    n=min(2,int(z));u=z-n;(a,w0),(b,w1)=an(n),an(n+1);
    if z>=3: return an(3)
    p=a+(b-a)*((1-Q**-u)/(1-1/Q));return p,mix(w0,w1,u)
def shk(t):
    v=np.zeros(2)
    for h,am,d in[(B[0],62,7),(B[1],70,7),(B[2],84,6),(PLOP,80,7)]+[(CR[i]-.40,12,12) for i in(1,2,3)]+[(CR[i],20,10) for i in(1,2,3)]:
        a=t-h
        if 0<=a<1.: v+=am*math.exp(-a*d)*np.array([math.sin(a*83+1),math.cos(a*71)])
    r=sum(k*win(t,B[n]+.05,LOOK[n]-.1,.1) for n,k in((0,10),(1,12),(2,18)))+sum(9*seg(t,B[n]-.32,B[n]-.05)*(t<B[n]) for n in range(3));return v+r*np.array([math.sin(t*97),math.cos(t*83)])
# ---------------- behind it all ----------------
def skies():
    if 'sky' in _c: return _c['sky']
    N=900;Y,X=np.mgrid[0:N,0:N].astype(np.float32);x=(X-N/2)/(N/2);y=(Y-N/2)/(N/2);r=np.hypot(x,y);a=np.arctan2(y,x);out=[]
    for k,(c0,c1,c2,am) in enumerate((((92,70,220),(38,26,120),(14,10,58),.10),((255,226,90),(255,178,40),(240,120,30),.20),((255,96,70),(214,30,66),(110,10,60),.20))):
        c0,c1,c2=(np.array(c,np.float32) for c in(c0,c1,c2));u=np.clip(r/.55,0,1)[...,None];v=np.clip((r-.55)/.6,0,1)[...,None];im=(c0*(1-u)+c1*u)*(1-v)+c2*v;n=(14,18,16)[k];ry=np.clip((np.sin(a*n)*r*60+.5),0,1);im=im*(1+am*(ry[...,None]-.4)*np.clip(r*3,0,1)[...,None]);out.append(im)
    im=np.clip(out[0],0,255).astype(np.uint8).copy();g=np.random.default_rng(4)
    for i in range(150): p=g.uniform(0,N,2);q=g.uniform(1.,3.6);cv2.circle(im,(int(p[0]*16),int(p[1]*16)),int(q*16),(255,250,220) if i%3 else (150,220,255),-1,cv2.LINE_AA,4)
    for (x,y,q,c,d) in((270,250,26,(255,150,90),(214,90,80)),(650,330,17,(120,230,200),(60,170,170)),(300,640,13,(255,220,110),(220,160,60))):
        cv2.circle(im,(x,y),q+3,(30,14,60),-1,cv2.LINE_AA);cv2.circle(im,(x,y),q,c,-1,cv2.LINE_AA);cv2.ellipse(im,(x+q//4,y+q//4),(int(q*.7),int(q*.62)),30,0,360,d,-1,cv2.LINE_AA)
    cv2.ellipse(im,(270,250),(46,11),-20,0,360,(255,226,170),4,cv2.LINE_AA);out[0]=im.astype(np.float32)
    for k,c in((1,(255,244,200)),(2,(150,14,58))):
        im=np.clip(out[k],0,255).astype(np.uint8).copy();lay=im.copy()
        for x,y,q in((250,330,40),(660,250,48),(230,600,34),(690,560,36),(450,150,38)):
            for dx,dy,e in((-1.1,.2,.7),(0,-.1,1.),(1.05,.2,.75),(.5,.35,.7),(-.5,.35,.7)): cv2.circle(lay,(int(x+dx*q),int(y+dy*q)),int(q*e),c,-1,cv2.LINE_AA)
        out[k]=cv2.addWeighted(im,.45,lay,.55,0).astype(np.float32)
    _c['sky']=[np.clip(o,0,255).astype(np.uint8) for o in out];return _c['sky']
def sky(t,z,cx,cy):
    W,H=s.GW,s.GH;S=skies();n=min(2,int(z)) if z<3 else 3;u=z-n;o=None
    def lay(k,sc,rot): m=cv2.getRotationMatrix2D((450,450),rot,sc);m[:,2]+=np.array([cx-450,cy-450]);return cv2.warpAffine(S[k%3],m,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT).astype(np.float32)
    b=H/900*1.35;rot=6*math.sin(t*2*pi/TEND);im=lay(n,b*(1.-.28*u),rot)
    if u>0: w=io(seg(u,.18,.75));im=im*(1-w)+lay(n+1,b*(1.5-.5*u),rot)*w
    return im
def burst(im,t,k,cy=.5,col=(255,246,214)):
    H,W=im.shape[:2];g=np.random.default_rng(int(t*30+.01));ov=np.zeros((H,W),np.uint8);c=np.array([W*.5,H*cy])
    for i in range(34): a=g.random()*2*pi;r0=g.uniform(.58,.85)*W;d=np.array([math.cos(a),math.sin(a)*1.35]);n=np.array([-d[1],d[0]]);w=g.uniform(.008,.022)*W;p=c+d*r0;q=c+d*W*1.6;cv2.fillConvexPoly(ov,np.int32([p*16,(q+n*w)*16,(q-n*w)*16]),255,cv2.LINE_AA,4)
    A=(ov.astype(np.float32)/255*.7*k)[...,None];return im*(1-A)+np.array(col,np.float32)*A
def bang(im,p,r,a,seed=0,col=((255,255,255),(255,240,110),(255,90,60))):
    k=[1.0,1.18,.80][min(2,int(a*30+.01))];g=np.random.default_rng(seed+int(a*30+.01))
    for sc,c in((1.22,(70,16,48)),(1.12,col[2]),(.86,col[1]),(.52,col[0])):
        n=13;P=[(p[0]+math.cos(i*pi/n)*r*k*sc*(1. if i%2==0 else .56)*g.uniform(.86,1.14),p[1]+math.sin(i*pi/n)*r*k*sc*(1. if i%2==0 else .56)*g.uniform(.86,1.14)) for i in range(2*n)];cv2.fillPoly(im,[np.int32(np.clip(np.array(P),-3e4,3e4)*16)],c,cv2.LINE_AA,4)
Wt=(255,255,255);Yl=(255,232,80);INK=(44,14,60,255)
def text(tx,sz,co):
    if (tx,sz,co) not in _c:
        im=Image.new('RGBA',(1300,420),(0,0,0,0));ImageDraw.Draw(im).text((650,210),tx,font=ImageFont.truetype(md.FONT,sz),anchor='mm',fill=co,stroke_width=max(10,sz//7),stroke_fill=INK);_c[tx,sz,co]=np.asarray(im).astype(np.float32)
    return _c[tx,sz,co]
def bubble(tx,sz,side):   # a speech bubble, tail down towards the middle
    if ('b',tx,sz,side) not in _c:
        im=Image.new('RGBA',(1300,420),(0,0,0,0));d=ImageDraw.Draw(im);f=ImageFont.truetype(md.FONT,sz);w=d.textlength(tx,font=f)/2+44;h=sz*.62+26
        for e,c in((13,INK),(0,(255,255,255,255))): d.polygon([(650+side*10-e*1.2,210+h*.55),(650+side*(w*.75)+side*e*1.6,210+h+72+e*2),(650+side*80+e*1.2,210+h*.55)],fill=c);d.ellipse((650-w-e,190-h-e,650+w+e,190+h+e),fill=c)
        d.text((650,186),tx,font=f,anchor='mm',fill=(230,30,90,255));_c['b',tx,sz,side]=np.asarray(im).astype(np.float32)
    return _c['b',tx,sz,side]
def put(im,p,xx,yy,k=1.,rot=0):
    H,W=im.shape[:2];k=k*W/1080;M_=cv2.getRotationMatrix2D((650,210),-rot,k);M_[:,2]+=np.array([W*xx-650,H*yy-210]);q=cv2.warpAffine(p,M_,(W,H),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR);h=int(H*.5);A=q[:h,:,3:]/255;im=im.copy();im[:h]=(im[:h]*(1-A)+q[:h,:,:3]*A).astype(np.uint8);return im
# ---------------- one frame ----------------
def base(t):
    _tn[0]=0;GLOW.clear();DK[0]=1-.42*io(seg(t,SHADE,9.3)) if t<PLOP else 1.;ins,Gs,z=stack(t);tg,w=camera(t,Gs,z);H,W=s.GH,s.GW;h=w*16/9;fo=.55;cy=.575
    ro=.014*math.sin(t*2*pi/2.44);f=s.cam_frame([0,0,0],h/2/math.tan(fo/2),.13,.0,fo,46,ext=max(5.,h*.62),light=(-.40,.80,.66),shake=shk(t),roll=ro,cy=cy);f.R=1e-4
    out=[]
    for i in ins:
        m=np.array(i['m'],float).reshape(3,4)
        out.append(i)
    # the matrices are float32: shift with the exact stack origin
    for i in out: m=np.array(i['m'],float).reshape(3,4);m[:,3]-=tg;i['m']=m.ravel()
    bg=sky(t,z,W*.5+(f.cx-W*.5)*.4,H*cy+(f.cy-H*cy)*.4)*mix(1,DK[0],.8);im,he=s.render(f,out);h_=he.astype(np.float32)[...,None]/255;a=im.astype(np.float32);e=(h_>0)&(h_<1);K=np.ones((3,3),np.uint8);ink=cv2.erode(im,K).astype(np.float32);res=np.where(h_>=1,a,np.where(h_<=0,bg,bg*(1-h_)+ink*h_))
    pj=lambda P:(lambda q:np.array([f.cx+f.focal*q@np.array(f.r[:])/(q@np.array(f.f[:])),f.cy-f.focal*q@np.array(f.u[:])/(q@np.array(f.f[:]))]))(np.array(P)-tg-np.array(f.cam[:]))
    for p,r,c in GLOW:
        q=pj(p);R_=r*W/w;x0,x1,y0,y1=int(max(0,q[0]-R_)),int(min(W,q[0]+R_)),int(max(0,q[1]-R_)),int(min(H,q[1]+R_))
        if x1>x0 and y1>y0: Y,X=np.mgrid[y0:y1,x0:x1].astype(np.float32);g=np.clip(1-np.hypot(X-q[0],Y-q[1])/R_,0,1)**2*.42;res[y0:y1,x0:x1]+=g[...,None]*np.array(c,np.float32)
    zv=abs(zk(t+.02)-zk(t-.02))/.04;b=max(.9*c01(zv/1.4),*[.8*win(t,B[n],LOOK[n]-.05,.05) for n in range(3)])
    if b>.03: res=burst(res,t,b,.5)
    im=np.ascontiguousarray(np.clip(res,0,255).astype(np.uint8))
    for n in range(3):
        if -1e-6<=t-B[n]<.066: bang(im,pj(ap(Gs[n],V3(0,1.45,.8))),1.55*W/w,t-B[n],n)
    if -1e-6<=t-PLOP<.066: bang(im,pj(ap(Gs[3],V3(0,2.3,.9))),.85*W/w*Q**(3-z),t-PLOP,9,((255,255,255),(255,250,220),(150,200,255)))
    return im,pj,Gs,z
def hud(im,t):
    q=max(1-seg(t,B[0]-.02,B[0]) if t<3 else 0,seg(t,CR[3]+.02,CR[3]+.16) if t>9 else 0)
    if q>0: k=bk(q)+.03*math.sin(t*2*pi/.61);im=put(im,text("WHAT'S INSIDE?",108,Yl),.5,.068,k,-2)
    for n,(x,y,sz,sd) in enumerate(((.785,.375,84,-1),(.23,.345,86,1),(.225,.345,86,1))):
        a=t-MA[n]
        if 0<=a and t<ME[n]: k=bk(seg(a,0,.16))*(1-ei(seg(t,ME[n]-.08,ME[n])));im=put(im,bubble('MAMA?',sz,sd),x,y,max(.02,k),(-5,5,-5)[n]+2*math.sin(t*14))
    return im
def final(t):
    im,pj,Gs,z=base(t);H,W=im.shape[:2];zz=1.
    for h,am in((B[0],.12),(B[1],.14),(B[2],.17),(PLOP,.12)):
        a=t-h
        if 0<=a<.5: zz=max(zz,1+am*math.exp(-a*10))
    if any(-1e-6<=t-h<.032 for h in B[:3]): im=cv2.addWeighted(im,.45,np.full_like(im,255),.55,0)
    if zz>1.002: im=cv2.warpAffine(im,np.float32([[zz,0,W*.5*(1-zz)],[0,zz,H*.5*(1-zz)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    if 'v' not in _c: Y,X_=np.mgrid[0:H,0:W].astype(np.float32);_c['v']=(1-.22*np.clip(np.hypot((X_/W-.5)*1.1,Y/H-.5)/.72,0,1)**2.6)[...,None].astype(np.float32)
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
