"""Something huge is under this duck, so he pulls the plug out of the sea. Whatever looked like a monster in the dark water was only having a bath.
At the bottom they are all there, and they are not amused. He lets the water back in, and the shark goes on with his song: that is the open mouth of the first frame."""
import sys,math,subprocess,numpy as np,cv2,ctypes as ct
import models as md,wall as wl
import scene as s
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,norm
from wall import SHF,OCF,ANF,LEV,BOT
from PIL import Image,ImageDraw,ImageFont
FPS=30;pi=math.pi;FOV=.30;V3=lambda *a:np.array(a,float);H_=NOFOG|HERO;C_=H_|CAST;FL=H_|NOINK|FLAT|NOSHADOW
c01=lambda x:min(1.,max(0.,x));seg=lambda t,a,b:c01((t-a)/(b-a));io=lambda x:x*x*(3-2*x);eo=lambda x:1-(1-x)**3;ei=lambda x:x**3;mix=lambda a,b,u:a+(b-a)*u
bk=lambda u:1+2.7*(u-1)**3+1.7*(u-1)**2
osc=lambda a,w=24,d=8:0. if a<=0 else math.exp(-a*d)*math.sin(a*w)
win=lambda t,a,b,d=.1,e=None:min(io(seg(t,a,a+d)),1-io(seg(t,b-(e or d),b)))
def keys(t,*k):
    if t<=k[0][0]: return k[0][1]
    for (a,x),(b,y) in zip(k,k[1:]):
        if t<=b: return x+(y-x)*io((t-a)/(b-a))
    return k[-1][1]
# ---------------- the clock ----------------
TEND=15.4;NF=462
YANK=.60;POP=.84;THUD=1.52;D1=2.62            # shark
REACH=3.12;SW1=4.02;D2=5.22                    # octopus
LAMP=5.72;JAW=6.30;SW2=6.62;D3=7.86            # anglerfish
EYE=8.78;SW3=9.42;CUKE=10.22;D4=10.86           # leviathan
DRY=11.42;GLARE=11.98;GRIN=12.55;PLUG=12.98;TAP=13.26;RISE=13.40;TOP=14.52;SING=14.72
SW=(POP+.04,SW1,SW2,SW3)
def level(t):
    if t>=RISE: return mix(BOT+.1,0,io(seg(t,RISE,TOP))**1.25)+.10*osc(t-TOP,14,5)
    return keys(t,(POP+.04,0),(1.62,-5.5),(D1,-6.3),(3.12,-9.75),(SW1,-9.95),(4.42,-14.8),(D2,-15.5),(5.72,-18.75),(SW2,-19.0),(7.06,-24.1),(D3,-24.7),(8.40,-30.3),(SW3,-30.45),(10.05,-38.2),(D4,-39.0),(DRY,BOT-.05),(DRY+.12,BOT-7))
def metres(t):
    L=level(t);k=[(0,0),(-5.7,30),(-15,400),(-24.2,2000),(-38.4,6000),(-45,10935)];L=max(-45,min(0,L))
    for (a,x),(b,y) in zip(k,k[1:]):
        if L>=b: u=(L-a)/(b-a);v=x+(y-x)*u**1.4;break
    r=1 if v<40 else 10 if v<400 else 50 if v<4000 else 100
    return 10935 if v>10900 else int(round(v/r)*r)
# ---------------- helpers ----------------
_tn=[0];_c={};GLOW=[];LIT=[]
def tube(G,P,r,vc,**f):
    i=_tn[0]%md.NT;_tn[0]+=1;v,t=md.tubemesh(P,r,vc);s.L.set_mesh(md.ID['tube%d'%i],len(v),v.ctypes.data_as(ct.c_void_p),len(t),t.ctypes.data_as(ct.c_void_p));return I('tube%d'%i,G,**f)
def bez(a,b,c,n=16): u=np.linspace(0,1,n)[:,None];return a*(1-u)**2+2*b*u*(1-u)+c*u*u
def bez3(a,b,c,d,n=22): u=np.linspace(0,1,n)[:,None];return a*(1-u)**3+3*b*u*(1-u)**2+3*c*u*u*(1-u)+d*u**3
ap=lambda M,p:(M@np.r_[p,1.])[:3]
def F(sh,line,rim=.4,**k): return dict(shade=sh,line=line,flags=C_,rim=rim,**k)
def eye(e,r,gx=0,gy=0,ps=1.,lid=0,lidr=0,lc=(1,1,1),ls=(.8,.6,.7),line=3.2,blink=0,ec=(1,1,1),pc=(.10,.06,.15),iris=None,glow=False,slit=1.,low=0):
    if blink: return [I('ball',e@Sc(r,r*1.1,r*.6),lc,ls,line,H_|NOSHADOW,rim=0)]+[I('blob',e@T(k*r*.17,-r*.25*(1-(k/5)**2)*(1 if blink==1 else -1),r*.62)@Sc(r*.15,r*.11,r*.12),(.16,.07,.14),(1,1,1),0,FL) for k in range(-5,6)]
    g=e@T(gx*r*.42,gy*r*.42,r*.40)@R(roty(gx*.35)@rotx(-gy*.35));o=[I('ball',e@Sc(r,r*1.10,r*.60),ec,shade=(.84,.84,.97),line=line,flags=H_|NOSHADOW,rim=0)]
    if iris is not None: o.append(I('ball',g@T(0,0,-.03*r)@Sc(.70*r,.74*r,.26*r),iris,(1,1,1),0,FL))
    o+=[I('ball',g@Sc(.52*r*ps*slit,.62*r*ps,.27*r),pc,(1,1,1),0,FL),I('ball',g@T(-.17*r*ps,.25*r*ps,.25*r)@Sc(.19*r*ps,.21*r*ps,.06*r),line=0,flags=FL)]
    if lid>0: o.append(I('lid',e@R(rotz(lidr))@T(0,r*1.12*(1-1.5*lid),0)@Sc(r*1.07,r*1.36,r*.74),lc,ls,line*.8,H_|NOSHADOW,rim=0))
    if low>0: o.append(I('lid',e@R(rotz(pi))@T(0,r*1.12*(1-1.5*low),0)@Sc(r*1.07,r*1.36,r*.74),lc,ls,line*.8,H_|NOSHADOW,rim=0))
    if glow: GLOW.extend(o)
    return o
def drops(G,pts,t,r=.05,sp=1.7):
    o=[]
    for i,(a,b,c) in enumerate(pts): w=(t*sp+i*.37)%1;o.append(I('ball',G@T(a*(1+.35*w),b+.35*w-.55*w*w,c)@Sc(r,r*1.5,r),(.55,.88,1),(.8,.9,1),2.4,H_|NOSHADOW,rim=0,spec=.5))
    return o
def foam(G,pts): return [I('puff',G@T(x,y,z)@R(roty(i))@Sc(k),(1,1,1),(.80,.88,1.),2.6,H_|NOSHADOW,rim=0) for i,(x,y,z,k) in enumerate(pts)]
# ---------------- the shark ----------------
def shark(G,t,p):
    v=dict(pitch=0,yaw=-.35,open=.12,gx=0,gy=0,ps=.6,lid=0,lidr=0,blink=0,byaw=-.15,arm=0,mic=0,sq=1.,glow=False,sweat=0,stub=0);v.update(p);o=[];f=F((.66,.70,.92),4.2)
    G=G@Sc(v.get('sc',1.));B=G@Sc(1/math.sqrt(v['sq']),v['sq'],1/math.sqrt(v['sq']));b=B@R(roty(v['byaw']));o.append(I('sbody',b,**f));o.append(I('dors',b@T(0,1.35,-.52),**f))
    hd=B@T(0,2.30,.05)@R(roty(v['yaw'])@rotx(-v['pitch']));up=hd@R(rotx(-.42*v['open']));lo=hd@R(rotx(.80*v['open']))
    o+=[I('shead',up,**f),I('steu',up,shade=(.8,.82,.95),line=2.4,flags=H_|NOSHADOW,rim=0),I('sjaw',lo,shade=(.74,.78,.94),line=4.2,flags=C_,rim=.3),I('stel',lo,shade=(.8,.82,.95),line=2.4,flags=H_|NOSHADOW,rim=0)]
    if v['open']>.2: o.append(I('stng',lo@T(0,.03,.12)@R(rotx(-.25*v['open']-.06*math.sin(t*38)*(v['open']>.8)))@Sc(1,1+v['open'],1),shade=(.8,.6,.76),line=2.8,flags=H_,rim=.2,spec=.3));o.append(I('ball',hd@R(rotx(.2*v['open']))@T(0,0,.12)@Sc(.50,.45*v['open'],.42),(.42,.05,.16),(.8,.7,.8),0,H_|NOSHADOW,rim=0))
    o.append(I('cap',up@T(0,.40,-.18)@R(rotx(-.42))@Sc(.66,.56,.64),**F((.80,.62,.86),3.8)))
    for q in(-1,1): o+=eye(up@T(q*.37,.62,.60)@R(roty(q*.35)@rotx(-.12)),.215,v['gx'],v['gy'],v['ps'],v['lid'],q*v['lidr'],(.25,.52,.77),(.66,.70,.92),3.2,v['blink'],glow=v['glow'])
    a,m=v['arm'],v['mic']   # arm 1: he covers himself
    for q in(-1,1):
        rz=mix(q*(.55+.10*math.sin(t*9)),-q*(.95 if q<0 else 1.10),a);rx=mix(-.2,-.42,a);A=b@T(q*.60,1.62-.18*a*(q>0),.30+.12*a)@R(rotz(rz)@rotx(rx))
        if m and q==v.get('mq',1):
            A=b@T(q*.60,1.75,.30)@R(rotz(mix(rz,q*2.35,m))@rotx(-.5*m));o.append(I('brush',A@T(.05,-.98,.05)@R(rotz(pi-q*.5*m))@Sc(1.05),**F((.74,.6,.72),3.2)))
        o.append(I('sfin',A@Sc(q,1,1),**f))
    if v.get('foam',1): o+=foam(b,[(-.35,2.0,.52,.16),(.40,1.05,.58,.18),(-.50,1.1,.42,.14),(.55,1.95,.40,.13),(.05,.62,.42,.13)])
    if v['sweat']: o+=drops(up,[(-.75,.7,.5),(.75,.7,.5),(-.6,1.0,.3),(.6,1.0,.3)],t,.07)
    return o
def shark_pose(t):
    """standing in his shower, or up at the surface with his mouth round the duck"""
    if t>=RISE: t-=TEND
    lift=mix(1.32,0,ei(seg(t,POP+.12,THUD))) if t>-1 else 1.32;op=1.0+.07*math.sin(t*2*pi/.385)
    if t<0:   # the song starts
        u=io(seg(t,SING-TEND,-.12));lift=mix(.75*io(seg(t+TEND,TOP-.15,SING)),1.32,u);op=mix(.10,1.0,io(seg(t,SING-TEND+.18,-.05)))+.07*math.sin(t*2*pi/.385)*seg(t,-.3,0)+.10*math.sin((t+TEND)*20)*win(t,SING-TEND-.25,SING-TEND+.2)
    if t<POP+.10:
        x=mix(-.9,.0,io(seg(t,SING-TEND,-.10))) if t<0 else 0.
        return (.10+x,SHF+lift,-.10),dict(sc=1.22 if t>-.05 else mix(1.,1.22,io(seg(t,SING-TEND,-.05))),pitch=1.74+.03*math.sin(t*5),yaw=1.02,open=op,blink=2,byaw=.75,mic=1,mq=-1,foam=1)
    u=seg(t,POP+.10,THUD);st=osc(t-THUD,26,7);see=t>1.72;a=io(seg(t,1.78,1.96))
    return (mix(.10,.62,io(u)),SHF+lift,-.10),dict(sc=mix(1.22,1,io(u)),pitch=mix(1.74,.02,io(u))-.06*a,yaw=mix(1.02,-.62,io(u)),open=mix(1.0,.10,io(seg(t,POP+.12,THUD-.1)))+.62*win(t,1.80,2.16,.08)+.04*math.sin(t*60)*see,blink=2 if t<1.12 else 0,ps=.42 if see else .75,gx=-.75 if see else 0,gy=-.55 if see else 0,byaw=mix(.75,-.25,u),arm=a,mic=1-io(seg(t,1.70,1.85)),mq=-1,sq=1-.30*abs(st)*(st>0)+.12*win(t,1.80,2.05,.08),sweat=t>1.9)
# ---------------- the octopus ----------------
TA=[V3(-.35,1.0,.55),V3(-.75,1.2,.25),V3(.75,1.2,.25),V3(-.6,1.1,-.1),V3(-.55,.7,.45),V3(.55,.7,.45),V3(-.8,.7,.1),V3(.8,.7,.1)]
def octo(G,t,p):
    v=dict(gx=0,gy=0,ps=.8,lid=0,lidr=0,reach=0.,glow=False,brush=1.,hold=1.,mouth=.16,sq=1.,sweat=0,blink=0);v.update(p);f=F((.80,.52,.66),4.4);sq=v['sq'];g=G@Sc(1/math.sqrt(sq),sq,1/math.sqrt(sq));o=[I('octo',g,**f)]
    for i,(x,y,z,a) in enumerate(((-.78,3.30,.25,.75),(0,3.62,.25,0),(.78,3.30,.25,-.75),(-.42,3.18,.72,.35),(.42,3.18,.72,-.35))): o.append(I('curl',g@T(x,y,z)@R(rotz(a)@rotx(.3))@Sc(1.12),**F((.62,.70,.94),3.2)))
    for q in(-1,1): o+=eye(g@T(q*.46,2.28,.86)@R(roty(q*.30)),.40,v['gx'],v['gy'],v['ps'],v['lid'],q*v['lidr'],(1,.41,.24),(.80,.52,.66),3.8,v['blink'],glow=v['glow'])
    br=math.sin(t*34)*.10*v['brush'];tb=V3(.30+br,1.45,1.32)
    REST=[(tb+V3(-.62,-.22,.25),V3(-1.7,.4,1.4),V3(-1.4,1.2,1.7)),(V3(-1.95,2.75,.75),V3(-1.7,.7,.5),V3(-2.6,1.7,.7)),(V3(1.98,3.20,.55),V3(1.8,.7,.5),V3(2.8,2.1,.6)),(V3(-1.35,3.85,.45),V3(-2.4,1.6,-.2),V3(-2.3,3.6,.1)),
        (V3(-1.75,.12,1.05),V3(-1.0,.1,.9),V3(-1.4,.0,1.3)),(V3(1.75,.12,1.05),V3(1.0,.1,.9),V3(1.4,.0,1.3)),(V3(-2.25,.42,.35),V3(-1.4,.0,.3),V3(-2.2,-.1,.4)),(V3(2.25,.42,.35),V3(1.4,.0,.3),V3(2.2,-.1,.4))]
    q=v['reach'];col=np.linspace(0,1,22)[:,None];VC=md.OC*(1-col)+md.OL*col;VC=np.where((np.arange(22)%4<1)[:,None]&(col>.25),VC*.86,VC)
    UP=[(-1.0,6.3),(-1.85,5.9),(1.90,6.1),(1.05,6.6),(-2.45,5.2),(2.45,5.4),(-1.4,5.3),(1.5,5.4)]
    for i in range(8):
        tip,c1,c2=REST[i]
        if v['hold']>0 and i in(1,2,3): tip=tip+V3(.05*math.sin(t*9+i),.06*math.sin(t*11+i*2),0)
        if q>0:
            w=t*7+i;x,y=UP[i];y=y*bk(c01(q*1.25-.03*i))*1.;tp=V3(x+.16*math.sin(w),y+.15*math.cos(w*.8)-.05,1.0+.2*(i%2));sg=np.sign(x);tip=tip*(1-c01(q*2))+tp*c01(q*2);c1=c1*(1-q)+V3(x*1.25,y*.35,.5)*q;c2=c2*(1-q)+V3(x*1.45+.3*math.sin(w+1),y*.75,.9)*q
        o.append(tube(g,bez3(TA[i],c1,c2,tip),np.r_[np.linspace(.27+.06*q,.10+.05*q,21),.07+.03*q],VC,**F((.80,.52,.66),3.8)))
        if v['hold']>0 and q<=0:
            h=g@T(*tip)
            if i==0: o.append(I('tbr',g@T(*tb)@R(rotz(-.16))@Sc(1.15),**F((.6,.68,.9),3.)))
            if i==1: o.append(I('mirr',h@T(0,.45,.15)@R(roty(.45))@Sc(1.15),**F((.72,.70,.92),3.2)))
            if i==2: o.append(I('dryer',h@T(-.05,.42,.15)@R(roty(pi-.35)@rotz(.25))@Sc(1.12),**F((.74,.55,.80),3.2)))
            if i==3: o.append(I('comb',h@T(.15,.10,.12)@R(rotz(.35))@Sc(1.0),**F((.85,.66,.62),3.)))
    m=v['mouth'];o.append(I('ball',g@T(.02,1.46,.86)@Sc(.27+.1*m,.02+m,.10),(.42,.05,.18),(.8,.7,.8),3.2,H_|NOSHADOW,rim=0))
    if v['hold']>0: o+=foam(g,[(-.24,1.36,.98,.13),(.02,1.24,1.02,.15),(.26,1.34,.98,.13),(.33,1.55,.95,.09),(-.30,1.55,.95,.09)])
    if v['sweat']: o+=drops(g,[(-1.15,2.9,.8),(1.15,2.9,.8),(-1.0,3.3,.6),(1.0,3.3,.6)],t,.08)
    return o
def octo_pose(t):
    if t>=RISE: return (0,OCF,0),dict(gy=.3,ps=1.,blink=1)
    if t<SW1: q=io(seg(t,REACH+.02,REACH+.62));return (0,OCF+.15*math.sin(t*5),0),dict(gy=.75,ps=.50,lid=.34,lidr=.40,reach=max(.001,q),glow=True,brush=0,hold=0,mouth=.30+.05*math.sin(t*30))
    u=seg(t,SW1+.10,SW1+.42);see=seg(t,4.52,4.60)
    return (0,OCF,0),dict(reach=0 if u>=1 else 1-eo(u),glow=t<SW1+.12,hold=1 if u>=1 else 0,brush=(1-see) if u>=1 else 0,gx=mix(0,-.95,see),gy=mix(.1,-.55,see),ps=mix(.9,.42,see),lid=.30*(1-u),lidr=.4*(1-u),mouth=.05+.24*see,sq=1+.10*osc(t-SW1-.42,24,7)+.14*win(t,4.54,4.80,.07),sweat=see>.5,blink=1 if .0<u and see<=0 and t>4.40 else 0)
# ---------------- the anglerfish ----------------
def lampat(t):   # local to his room
    if t<SW2+.02 and t>D2: 
        a=eo(seg(t,LAMP-.35,LAMP+.10));sw=t*3.1;x=mix(1.6,-.55,a)+.42*math.sin(sw)*(1-seg(t,JAW-.15,JAW));return V3(x,3.75+.45*a+.18*math.sin(sw*1.7),1.5)
    u=io(seg(t,SW2+.05,SW2+.45));return V3(.45,4.05,1.35)*u+V3(-.45,4.2,1.5)*(1-u)+V3(.03*math.sin(t*4),0,0)
def angler(G,t,p):
    v=dict(gx=0,gy=0,ps=.7,lid=0,lidr=0,blink=0,open=True,up=0.,tub=1,read=1.,sq=1.,sweat=0,lamp=None,glow=False);v.update(p);o=[];f=F((.52,.72,.84),4.4)
    A=G@T(.62,0,0)
    if v['tub']: o.append(I('tub',A@T(0,.12,0)@Sc(1.0),**F((.80,.84,.98),4.)));o+=foam(A,[(x,1.22+.05*(i%2),z,k) for i,(x,z,k) in enumerate(((-1.35,.3,.26),(-1.0,.72,.24),(1.3,.35,.28),(1.0,.75,.22),(-1.25,-.35,.25),(1.35,-.3,.24),(-.55,.86,.20),(.55,.86,.20)))])
    sq=v['sq'];B=A@T(0,.55+v['up'],-.05)@R(roty(-.30))@Sc(1/math.sqrt(sq),sq,1/math.sqrt(sq));o+=[I('angl',B,**f),I('atee',B,shade=(.82,.86,.95),line=2.6,flags=H_|NOSHADOW,rim=0)]
    for q in(-1,1): o+=eye(B@T(q*.52,1.98,.66)@R(roty(q*.34)@rotx(-.22)),.34,v['gx'],v['gy'],v['ps'],v['lid'],q*v['lidr'],(.15,.59,.55),(.52,.72,.84),3.6,v['blink'],ec=(1,.98,.80),glow=v['glow'])
    L=v['lamp'] if v['lamp'] is not None else lampat(t);iB=np.linalg.inv(B);a=V3(0,2.32,.25);b=ap(iB,ap(G,L+V3(0,.36,0)));o.append(tube(B,bez3(a,a+V3(.05,1.0,-.3),b+V3(.25,.75,-.2),b,24),np.linspace(.13,.055,24),md.AD,**f))
    g=G@T(*L)@R(rotz(.10*math.sin(t*4)));bulb=I('ball',g@T(0,-.10,0)@Sc(.17,.20,.17),(1,.96,.62),(1,1,1),2.4,H_|NOSHADOW,rim=0,emis=.8);o.append(bulb)
    if v['glow'] or v.get('bare'): GLOW.append(bulb)
    if v['glow']: GLOW.append([i for i in o if i['mesh']==md.ID['atee']][0])
    if not v.get('bare'): o.append(I('shade',g@R(rotx(.25))@Sc(1.25),**F((.80,.60,.70),3.4)))
    LIT.append((ap(G,L),1.))
    if v['read']>0:
        P_=B@T(0,.72-.62*(1-v['read']),1.55)@R(rotx(-.12));o.append(I('paper',P_@Sc(1.05),**F((.80,.80,.94),3.)))
        for q in(-1,1): o.append(I('ball',P_@T(q*.98,-.22,.05)@R(rotz(q*.3))@Sc(.16,.24,.12),(.15,.59,.55),**F((.52,.72,.84),3.4)))
    if v['sweat']: o+=drops(B,[(-1.1,2.2,.6),(1.1,2.2,.6),(-.9,2.6,.4),(.9,2.6,.4)],t,.08)
    return o
def ang_pose(t):
    if t>=RISE: return (0,ANF,0),dict(blink=1,read=1)
    if t<SW2: u=io(seg(t,JAW-.22,JAW));return (0,ANF,0),dict(up=1.0+.75*u,tub=0,read=0,ps=.42,lid=.36,lidr=.42,gx=-.3,gy=.7,glow=t>JAW-.10,bare=1,sq=1+.05*math.sin(t*20)*u)
    u=ei(seg(t,SW2+.05,SW2+.36));see=seg(t,7.20,7.28);rd=bk(seg(t,SW2+.42,SW2+.60));lw=win(t,7.22,7.62,.1)
    return (0,ANF,0),dict(up=1.75*(1-u)+.05*osc(t-SW2-.36,22,6),read=max(.001,rd*(1-.60*io(see))),ps=mix(.8,.36,see),gx=mix(0,-.95,see),gy=mix(-.45,-.35,see),sq=1+.10*osc(t-SW2-.36,24,7)+.12*lw,sweat=see>.5,lid=.42*(1-see)*seg(t,SW2+.4,SW2+.5),bare=t<SW2+.12)
# ---------------- the leviathan ----------------
def levi(G,t,p):
    v=dict(open=1.,gx=0,gy=0,ps=.7,cuke=1.,mouth='lsmil',glow=False,dark=0,lidr=0,cy=0.,sweat=0,turb=1,blink=0);v.update(p);f=F((.62,.56,.90),5.);o=[I('levi',G,**f),I(v['mouth'],G,shade=(.85,.8,.95),line=0,flags=H_|NOINK|NOSHADOW,rim=0)]
    if v['turb']: o.append(I('turb',G@T(0,3.55,.1)@R(rotz(.05)),**F((.82,.78,.96),4.6)))
    for q in(-1,1):
        e=G@T(q*1.75,1.50,1.95)@R(roty(q*.12))@Sc(1,max(.02,v['open']),1);k=v['cuke'] if q>0 else 0
        o+=eye(e,1.05,v['gx'],v['gy'],v['ps'],.34 if v['lidr'] else 0,q*v['lidr'],(.44,.28,.75),(.62,.56,.90),4.6,v['blink'],iris=(1,.80,.12),ec=(1,.99,.86),slit=.62,glow=v['glow'] and q<0 and v['open']>.03)
        if q>0 and v['cuke']>0: o.append(I('cuke',e@T(0,v['cy'],.80)@R(rotz(v['cy']*.5)@rotx(v['cy']*.25))@Sc(1.12),**F((.70,.80,.74),4.4)))
    if v['sweat']: o+=drops(G,[(-3.6,2.2,2.2),(3.6,2.2,2.2),(-3.2,3.0,2.0),(3.2,3.0,2.0)],t,.20,1.4)
    return o
def levi_pose(t):
    if t>=RISE: return (0,LEV,-1.2),dict(blink=1,cuke=1)
    if t<SW3+.25: return (0,LEV,-1.2),dict(open=max(.0,bk(seg(t,EYE,EYE+.16))*(1-.95*win(t,9.10,9.24,.05))),ps=mix(1.25,.45,io(seg(t,EYE+.10,EYE+.30))),gy=.55,gx=.1,glow=True)
    see=seg(t,10.06,10.14);return (0,LEV,-1.2),dict(gx=mix(.2,-.3,see),gy=mix(.3,-1.0,see),ps=mix(.9,.40,see),cy=-9*max(0,t-CUKE)**2-.12*seg(t,10.10,CUKE),mouth='lgrin' if see>.5 else 'lsmil',sweat=see>.5)
# ---------------- the duck, his chain, the plug, the tap ----------------
def duck_x(t):
    if t>=RISE: return mix(-.55,0,io(seg(t,RISE,RISE+.4)))
    return keys(t,(POP,0),(1.5,-1.15),(D1,-1.25),(REACH,0),(SW1+.06,0),(SW1+.36,-1.95),(D2,-1.95),(LAMP,-1.15),(SW2,-1.15),(7.0,-1.95),(D3,-1.95),(8.4,-1.6),(SW3,-1.6),(10.0,-1.9),(D4,-1.9),(DRY,-.2))
def dkpose(t):
    p=dict(s.P0);L=level(t);sp=(level(t+.03)-level(t-.03))/.06;fall=c01(-sp/9);x=duck_x(t);bob=.05*math.sin(t*2*pi/1.1)
    p.update(x=x,z=0. if t<POP+.2 or t>=TOP-.1 else 1.9,yaw=.55,hop=L-.27+bob*(t<DRY),wing=.12,ps=1.,tilt=.05*math.sin(t*2*pi/1.1))
    if t>=SING-.02 or t<POP+.3:   # above the jaws
        l=t if t<8 else t-TEND;look=io(seg(l,-.45,-.25));pl=io(seg(l,.30,YANK-.03))*(1-eo(seg(l,YANK,POP-.04)));go=eo(seg(l,YANK,POP-.06))*(1-io(seg(l,POP+.05,POP+.3)))
        p.update(yaw=mix(.55,.25,look),hp=mix(0,.26,look)-.55*go,lean=.14*look*(1-go)+.22*pl-.42*go,open=.14 if l>0 else .45*look,ps=mix(1,.58,look),wing=.25+.95*look*(1-pl)*(l<.4)+.35*math.sin(l*2*pi/.22)*look*(1-seg(l,.30,.40))+1.0*go,sq=1-.10*pl+.14*go,gy=-.022*look*(1-go),blink=.6*go,hop=p['hop']+.10*go-.06*pl)
    elif fall>.05: p.update(wing=mix(.2,1.35,fall)+.25*math.sin(t*50)*fall,open=.75*fall,ps=.62,sq=1+.10*fall,hp=-.15*fall,yaw=.35,lean=-.1*fall)
    # looks at whoever is there
    if 1.62<t<D1: p.update(yaw=.75,hp=-.42,open=.0,ps=.72,gx=.012,blink=win(t,2.28,2.42,.05))
    if REACH<t<SW1+.02: u=io(seg(t,REACH+.15,REACH+.4));p.update(yaw=mix(.4,0,u)+.5*math.sin(t*9)*u,ps=.50,open=.12+.10*math.sin(t*40)*u,wing=.1,sq=1-.08*u,gy=-.015,tilt=.04*math.sin(t*60)*u)
    if 4.48<t<D2: p.update(yaw=.95,hp=-.30,open=0,ps=.72,blink=win(t,4.90,5.02,.05))
    if LAMP-.1<t<SW2: u=io(seg(t,JAW-.12,JAW));la=lampat(t);p.update(yaw=.35+.25*(la[0]+.55),hp=-.35+.65*u,ps=mix(1.15,.42,u),open=.75*u,gy=.012-.03*u,wing=.1+1.1*u+.3*u*math.sin(t*45),tilt=.05*math.sin(t*60)*u)
    if 7.10<t<D3: p.update(yaw=.95,hp=-.32,open=0,ps=.72,blink=win(t,7.52,7.64,.05))
    if 8.35<t<SW3: u=eo(seg(t,EYE+.04,EYE+.14));p.update(yaw=.25+.35*math.sin(t*5)*(1-u),ps=mix(1,.42,u),hp=mix(0,.38,u),open=.55*u,wing=.1+.8*u,tilt=.05*math.sin(t*64)*u,sq=1+.12*osc(t-EYE,20,6))
    if 10.08<t<D4: p.update(yaw=.5,hp=-.55,open=0,ps=.75,z=3.2)
    if SW3<t<10.1: p['z']=3.2
    if DRY-.1<=t<RISE+.05:
        h=BOT+.34*0;hopy=0.;q=0
        p.update(hop=BOT+max(0,L-.27-BOT)*(t<DRY+.1),yaw=mix(.35,-.55,io(seg(t,DRY+.14,DRY+.3))),wing=.06,open=0,ps=1,tilt=0,lean=0,hp=0,sq=1-.16*win(t,DRY+.02,DRY+.2,.06),blink=win(t,DRY+.34,DRY+.44,.04),z=1.2)
        if t>GLARE-.12: u=io(seg(t,GLARE-.05,GLARE+.1));p.update(yaw=mix(-.55,.05,u),ps=mix(1,.46,u),sq=1+.10*osc(t-GLARE,22,6),hp=-.25*u*(1-io(seg(t,GRIN-.2,GRIN))))
        if t>GRIN: u=bk(seg(t,GRIN,GRIN+.12));p.update(yaw=.0,ps=.9,open=.30*u,hr=.18*u,hp=0,wing=.1+.55*u*(1+.3*math.sin(t*30)),blink=0,sq=1)
        if t>PLUG-.18: u=seg(t,PLUG-.18,PLUG);p.update(yaw=-.9,hr=0,open=0,x=mix(-.2,-.55,io(u)),hop=BOT+1.1*4*u*(1-u)*.6,sq=1-.25*win(t,PLUG,PLUG+.12,.05),wing=.1+.8*(u<1))
        if t>TAP-.16: u=seg(t,TAP-.16,TAP);p.update(yaw=.9,x=mix(-.55,.98,io(u)),hop=BOT+mix(0,1.62,u)+.7*4*u*(1-u)*.6,sq=1,wing=.9);
        if t>TAP: p.update(yaw=.9+(t-TAP)*22,wing=1.2,open=.4,ps=.6)
    if RISE+.05<=t<TOP: p.update(yaw=.35+(1-seg(t,RISE,RISE+.35))*6.28,open=.85,wing=1.0+.35*math.sin(t*48),ps=.6,sq=1.12,x=duck_x(t),hp=-.12,z=1.9)
    if TOP<=t<SING: p.update(yaw=.35,blink=1 if t<TOP+.1 else .0,hp=-.10,open=.30*(1-seg(t,TOP,SING)),sq=1+.12*osc(t-TOP,18,5),wing=.2)
    return p
def beakpt(p,off=(0,.685,.42)):
    q=p['sq'];x=1/math.sqrt(q);A_=T(p['x'],p['hop'],p['z'])@R(roty(p['yaw']))@T(0,.12,0)@R(rotx(p['lean'])@rotz(p['tilt']))@T(0,-.12,0)@Sc(x,q,x)@T(0,s.NY,s.NZ)@R(roty(p['hy'])@rotx(p['hp'])@rotz(p['hr']))@T(0,-s.NY,-s.NZ);return ap(A_,V3(*off))
def chain(P,n,o,off=0.):   # links along a curve
    P=np.asarray(P,float);L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))];d=.165
    k=0
    while k*d<L[-1] and k<n:
        u=k*d;a=V3(*[np.interp(u,L,P[:,i]) for i in range(3)]);b=V3(*[np.interp(u+.05,L,P[:,i]) for i in range(3)]);e=norm(b-a) if np.linalg.norm(b-a)>1e-6 else V3(0,-1,0)
        x=norm(np.cross(e,[.0,.0,1.])+1e-9);z=np.cross(x,e);m=np.eye(4);m[:3,0]=x;m[:3,1]=e;m[:3,2]=z;m[:3,3]=a;o.append(I('ring',m@R(roty(k%2*pi/2)),(.86,.89,.97),(.58,.60,.82),2.6,C_,rim=.3,spec=.5));k+=1
def props(t,o,p):
    l=t if t<8 else t-TEND
    if -.75<l<1.9:
        b=beakpt(p)
        if l<POP: P=[b+V3(-.10,.02,.04),b,V3(mix(b[0],.12,.6),b[1]-.35,b[2]*.6+.05),V3(.12,b[1]-.8,.10),V3(.12,-7,.05)];off=0
        else: y=b[1]-9*(l-POP)**2-.2*(l-POP);P=[V3(.12-.2*(l-POP),y,.3),V3(.12,y-7,.05)]
        u=seg(l,-.75,-.45);chain(P,44,o) if u>=1 else chain([V3(.12,-7*(1-u)-1,.05),V3(.12,-8,.05)],44,o) if 0 else (chain(P,44,o) if l>-.30 else None)
    if t>D4-.2 and t<RISE+.6:
        # the hole, the plug with the chain in a heap, a tap on its pipe
        x0=-.95;o.append(I('big',T(x0,BOT+.01,1.25)@R(rotx(pi/2-.0))@Sc(.50,.50,.5),(.88,.91,.98),(.6,.62,.84),3.,C_,rim=.3,spec=.5));o.append(I('ball',T(x0,BOT+.012,1.25)@Sc(.46,.012,.46),(.06,.03,.10),(1,1,1),0,FL))
        q=seg(t,PLUG-.10,PLUG);g=T(mix(x0-.75,x0,io(q)),BOT+mix(.18,.05,q)+.55*4*q*(1-q),1.25)@R(rotz(mix(1.1,0,q)));o.append(I('plug',g,**F((.72,.55,.70),3.4)));a=ap(g,V3(0,.36,0))
        th=np.linspace(0,9,60);chain(np.concatenate([[a],np.c_[x0-1.15+.32*np.cos(th)*(1-.03*th),BOT+.10+.035*th,1.0+.28*np.sin(th)]]),38,o)
        g=T(1.05,BOT+1.05,.75);wh=(t-TAP)*22 if t>TAP else 0;sh=.02*math.sin(t*70)*(t>TAP);o.append(tube(T(),[V3(1.05,BOT-.05,.25),V3(1.05,BOT+.5,.25),V3(1.05+sh,BOT+1.05,.25)],.17,(214,224,240),**F((.62,.66,.86),3.4)));o.append(I('tap',g@R(rotz(sh)),**F((.62,.66,.86),3.6,spec=.5)));o.append(I('knob',g@T(0,.46,0)@R(roty(wh))@Sc(1.05),**F((.72,.52,.68),3.2)))
        if t>TAP+.04: u=eo(seg(t,TAP+.04,TAP+.2));o.append(tube(T(),[V3(1.05,BOT+.62,1.45),V3(1.05,BOT+.62-.4*u,1.5),V3(1.05,BOT+.62-1.0*u,1.55)],[.20,.24+.05*math.sin(t*50),.34],(90,200,255),shade=(.8,.9,1),line=3,flags=H_|NOSHADOW,rim=.8,spec=.8));o+=foam(T(1.05,BOT+.05,1.55),[(.5*math.cos(i*1.3+t*20)*u,.12+.10*math.sin(i*2+t*33),.4*math.sin(i*1.3+t*20)*u,.22*u+.01) for i in range(8)])
def loom(t):   # everybody, down at the bottom
    if not(GLARE-.35<t<RISE+.25): return []
    a=lambda k:bk(seg(t,GLARE-.30+k,GLARE-.08+k));o=[];j=.02*math.sin(t*50)
    an=dict(lidr=.42,lid=.40,ps=.55);b=lambda k:dict(an,gx=k,gy=-.75)
    o+=levi(T(0,BOT+6.5+8*(1-a(0)),-6.2)@Sc(.92),t,dict(gx=0,gy=-1.0,ps=.6,lidr=.42,cuke=0,mouth='lgrin'))
    o+=angler(T(-.62,BOT+2.55+7*(1-a(.05)),-2.4),t,dict(b(-.0),tub=0,read=0,lamp=V3(1.55,1.25,3.6)+V3(.10*math.sin(t*5),0,0)))
    o+=shark(T(-2.05-3*(1-a(.10)),BOT-.05,-1.2)@Sc(1.08),t,dict(b(.7),yaw=.75,pitch=-.32,open=.30+j,byaw=.5,arm=1,foam=0,lid=.38))
    o+=octo(T(2.8+3.5*(1-a(.14)),BOT-.35,-1.2)@Sc(1.02),t,dict(b(-.8),brush=0,hold=1,mouth=.04))
    return o
def dust(t):
    o=[];g=np.random.default_rng(5)
    for t0,x,y,n,r in((THUD,.62,SHF+.05,14,.34),(DRY+.04,-.2,BOT,9,.2)):
        a=(t-t0)/.5
        if 0<a<1:
            for i in range(n): d=(i/n-.5)*2.6;o.append(I('ball',T(x+math.sin(d)*(.4+1.5*eo(a)),y+.9*eo(a)*math.cos(d)*(.5+g.random())-1.6*a*a*.5,1.+.3*g.random())@Sc(r*.42*(1-a)+.01),(.62,.90,1),(.8,.9,1),2.6,H_|NOSHADOW,rim=.6,spec=.8))
    return o
def splash(t):   # spray at the surface while it falls or rises, and the monsters' bubbles
    o=[]
    for k in range(2):
        l=t-(POP+.02) if k==0 else t-TOP;x0=0
        if 0<l<.65:
            g=np.random.default_rng(3+k)
            for i in range(26): a=g.uniform(-.9,.9);v=g.uniform(1.6,4.4);y=.1+v*math.cos(a)*l-6*l*l;o.append(I('ball',T(x0+math.copysign(.42,a)+math.sin(a)*v*l*.9,y+(0 if k else level(t)*.0),1.+.5*g.random())@Sc(g.uniform(.05,.12)*(1-l)),(.70,.93,1),(.8,.9,1),2.4,H_|NOSHADOW,rim=.6,spec=.8))
    return o
# ---------------- the camera ----------------
def cam(t):
    if t>=RISE+.0:
        L=level(t);u=io(seg(t,RISE,RISE+.35));e=io(seg(t,TOP-.35,TOP+.10));y=mix(mix(BOT+2.9,L-1.2,u),-.80,e);w=mix(mix(6.4,5.2,u),3.45,e);return 0,y,w
    P=(keys(t,(POP+.10,-.80),(1.42,-3.55),(D1,-3.75),(3.15,-11.3),(SW1,-11.45),(4.4,-12.55),(D2,-12.7),(5.75,-20.5),(SW2,-20.7),(7.0,-21.55),(D3,-21.7),(8.35,-31.2),(SW3,-31.5),(10.0,-32.6),(D4,-33.0),(DRY,BOT+1.35),(GLARE-.35,BOT+1.35),(GLARE+.02,BOT+2.9)))
    w=keys(t,(POP,3.45),(1.45,5.1),(1.9,4.75),(D1,4.6),(3.15,5.9),(SW1,5.5),(4.4,5.9),(D2,5.6),(5.75,5.8),(JAW-.1,5.2),(SW2,5.6),(7.0,5.9),(D3,5.6),(8.35,5.4),(EYE,5.0),(SW3,4.8),(10.0,10.4),(D4,10.0),(DRY,4.3),(GLARE-.35,3.9),(GLARE+.02,6.4),(RISE,6.2))
    x=keys(t,(D3,0),(8.35,-1.45),(SW3,-1.45),(9.95,0),(D4,0),(DRY,-.15),(GLARE-.35,-.15),(GLARE,0));return x,P,w
HIT=[(POP,26,8),(THUD,34,9),(SW1+.02,16,8),(4.54,10,10),(JAW,30,7),(SW2+.36,26,9),(EYE,30,7),(CUKE+.25,8,9),(GLARE,44,7),(PLUG,20,10),(TAP,14,9),(TOP,26,7)]
def shk(t):
    v=np.zeros(2)
    for h,am,d in HIT:
        a=t-h
        if 0<=a<.9: v+=am*math.exp(-a*d)*np.array([math.sin(a*83+1),math.cos(a*71)])
    return v+9*win(t,TAP,TOP,.1)*np.array([math.sin(t*97),math.cos(t*83)])*(t>TAP)
# ---------------- one frame ----------------
_t=[None]
def paint(x,y,w,sh):
    if _t[0] is None: _t[0]=wl.build()
    W,H=s.GW,s.GH;k=w/W*wl.PX;M_=np.float32([[k,0,(x-wl.X0)*wl.PX-k*(W/2+sh[0]*W/1080)],[0,k,(wl.YT-y)*wl.PX-k*(H/2+sh[1]*W/1080)]]);return cv2.warpAffine(_t[0],M_,(W,H),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
def shot(t):
    _tn[0]=0;GLOW.clear();LIT.clear();x,y,w=cam(t);W,H=s.GW,s.GH;px=W/w;h=w*16/9;sh=shk(t);C=V3(x,y,0);D=h/2/math.tan(FOV/2);f=s.cam_frame([0,0,0],D,0,0,FOV,46,ext=w*.95,light=(-.42,.72,.62),shake=sh);f.R=1e-4
    p=dkpose(t);ins=s.duck(p);props(t,ins,p);ins+=dust(t)+splash(t);see=lambda a,b:y-h/2-.6<b and y+h/2+.6>a
    dn=t>GLARE-.45 and t<RISE+.3
    if see(SHF-.1,SHF+6) and not dn: P,q=shark_pose(t);ins+=shark(T(*P),t,q)
    if see(OCF-.1,OCF+6) and not dn: P,q=octo_pose(t);ins+=octo(T(*P),t,q)
    if see(ANF-.1,ANF+6) and not dn: P,q=ang_pose(t);ins+=angler(T(*P),t,q)
    if see(LEV-4,LEV+6) and not dn: P,q=levi_pose(t);ins+=levi(T(*P),t,q)
    ins+=loom(t)
    def shift(L):
        for i in L: m=np.array(i['m'],float).reshape(3,4);m[:,3]-=C;i['m']=m.ravel()
        return L
    gl=[i.copy() for i in GLOW];shift(ins);shift(gl)
    bg=paint(x,y,w,sh);im,he=s.render(f,ins);K=np.ones((3,3),np.uint8);h_=he.astype(np.float32)[...,None]/255;a=im.astype(np.float32);ink=cv2.erode(im,K).astype(np.float32)
    # a soft shadow on the wall
    sm=cv2.resize(he,(W//4,H//4),interpolation=cv2.INTER_AREA);d=.12*px/4;sd=cv2.GaussianBlur(cv2.warpAffine(sm,np.float32([[1,0,d],[0,1,d*1.3]]),(W//4,H//4)),(0,0),max(.6,.035*px/4));un=np.clip((-(y-(np.arange(H)-H/2-sh[1]*W/1080)/px))/.05,0,1).astype(np.float32)[:,None,None];bg=bg*(1-cv2.resize(sd,(W,H))[...,None].astype(np.float32)/255*un*np.array([.42,.44,.30],np.float32))
    res=np.where(h_>=1,a,np.where(h_<=0,bg,bg*(1-h_)+ink*h_))
    X=(np.arange(W)-W/2-sh[0]*W/1080)/px+x;Y=y-(np.arange(H)-H/2-sh[1]*W/1080)/px;L=level(t)
    if dn: res=gloom(res,t,X,Y)
    nt=max(.45*win(t,5.3,SW2+.3,.5,.3),.82*win(t,D3+.1,SW3+.35,.5,.35));dm=np.exp(-((X[None]-p['x'])**2+(Y[:,None]-L-.3)**2)/(2*.55**2))[...,None].astype(np.float32);res=res*(1-nt*(1-.95*dm)*np.array([1,.96,.80],np.float32)) if nt>0 else res
    res=water(res,t,X,Y,L,px)
    if gl:
        g,hg=s.render(f,gl);m=hg.astype(np.float32)[...,None]/255*(Y[:,None,None]<L+.02 if t<9 else 1.);gi=cv2.erode(g,K).astype(np.float32);gg=np.where(hg[...,None]>=255,g.astype(np.float32),gi);sm=cv2.resize((gg*m).astype(np.float32),(W//8,H//8),interpolation=cv2.INTER_AREA);b=cv2.resize(cv2.GaussianBlur(sm,(0,0),.16*px/8),(W,H));v=(.93 if t<REACH or t>4.4 else .96);res=res*(1-m*v)+gg*m*v+b*.55*(1-m)
    if t<JAW+.6 and t>LAMP-.5:   # the lure in the dark
        for P,k in LIT: q=V3(P[0],P[1]-.1,0);r=np.exp(-((X[None]-q[0])**2+(Y[:,None]-q[1])**2)/(2*1.05**2))+.6*np.exp(-((X[None]-q[0])**2+(Y[:,None]-q[1])**2)/(2*.33**2));r=r*(1-seg(t,SW2,SW2+.2))*(.92+.08*math.sin(t*31));res=res+r[...,None].astype(np.float32)*np.array([120,104,34],np.float32)
    return np.clip(res,0,255),(x,y,w,sh)
def gloom(im,t,X,Y):
    u=io(seg(t,GLARE-.42,GLARE-.22))*(1-io(seg(t,RISE-.05,RISE+.2)));r=np.hypot((X[None]-.1)/2.5,(Y[:,None]-(BOT+.7))/1.7);g=np.clip(1.35-r,0,1)[...,None].astype(np.float32);k=mix(1,.62,u);return im*(k+(1.04-k)*g)*(1-(1-g)*u*np.array([.16,.10,0],np.float32))
DEEP=[(0,(16,132,216)),(-2.6,(6,38,112)),(-6,(8,38,108)),(-11,(12,58,140)),(-19,(8,24,72)),(-30,(6,8,34)),(-45,(8,30,90))]
def water(im,t,X,Y,L,px):
    H,W=im.shape[:2];up=t>=RISE;n=t*2*pi/1.1;sp=c01(abs(level(t+.02)-level(t-.02))/.04/12)
    wv=(.045*np.sin(X*3.1+n)+.03*np.sin(X*5.7-n*2)+sp*.10*np.sin(X*8+t*40)).astype(np.float32);d=(L+wv)[None]-Y[:,None].astype(np.float32)
    if d.max()<0: return im
    a0=mix(.10,.28,seg(t,.95,1.6));k=keys(t,(.95,1.0),(1.5,2.3),(D1,2.3),(3.0,.62),(D2,.62),(5.6,.50),(D3,.5),(8.3,.40),(SW3,.40),(10,1.4),(DRY,2.)) if not up else mix(1.6,1.0,seg(t,TOP-.3,TOP));am=keys(t,(.95,.985),(1.5,.86),(D1,.86),(3.0,.965),(8.3,.99),(SW3,.99),(10.2,.9)) if not up else mix(.72,.985,seg(t,TOP-.2,TOP+.2))
    if up: a0=mix(.28,.10,seg(t,TOP,TOP+.3))
    a=a0+(am-a0)*(1-np.exp(-np.maximum(d,0)/k));ks=np.array([q for q,_ in DEEP][::-1],float);cs=np.array([c for _,c in DEEP][::-1],float);y=Y-(0 if not up else -mix(0,0,0));col=np.stack([np.interp(y,ks,cs[:,i]) for i in range(3)],-1).astype(np.float32)[:,None]
    if up: z=1-io(seg(t,TOP-.2,TOP+.1));col=col*(1-.6*z)+np.array([24,150,222],np.float32)*.6*z
    # light shafts near the top
    s0=np.clip(1-np.maximum(-Y,0)/5.5,0,1)[:,None]*np.clip(np.sin(X[None]*2.6+Y[:,None]*.55+.5*np.sin(n))-.35,0,1);cc=col+s0[...,None].astype(np.float32)*np.array([60,70,40],np.float32)
    m=np.clip(d*px+.5,0,1)[...,None];A=a[...,None]*m;r=im*(1-A)+cc*A
    th=.055+.03*sp;e=np.clip(1-np.abs(d-th*.5)/(th*.5)*1.,0,1)*0+np.clip((th-np.abs(d-th))*px*.5,0,1)*(d>-.01);r=r*(1-e[...,None]*.9)+np.array([226,250,255],np.float32)*e[...,None]*.9;e=np.clip((.022-np.abs(d-.24-.03*np.sin(X[None]*4+n)))*px*.5,0,1)*(np.sin(X[None]*2.3+n)>-.2);r=r*(1-e[...,None]*.45)+np.array([200,244,255],np.float32)*e[...,None]*.45
    ink=np.clip((.018-np.abs(d+.004))*px*.6,0,1)[...,None];r=r*(1-ink*.75)+np.array([20,50,110],np.float32)*ink*.75;return r.astype(np.float32)
RD=np.random.default_rng(9).random((400,6))
def fx(im,t,cm):   # water running down, bubbles, notes, speed lines
    x,y,w,sh=cm;H,W=im.shape[:2];px=W/w;L=level(t);S=lambda a,b:(int((W/2+(a-x)*px+sh[0]*W/1080)*16),int((H/2-(b-y)*px+sh[1]*W/1080)*16));ov=im.copy();sc=W/1080
    v=(level(t+.02)-level(t-.02))/.04
    if v<-3:   # what the falling water leaves behind
        for i in range(70):
            r=RD[i];a=x+(r[0]-.5)*w*1.05;yy=L+(r[1]**1.5)*h_(w)*.8;l=(.3+r[2]*.9)*min(1,-v/10);yy+=((t*(3+4*r[3]))%1)*-.8;cv2.line(ov,S(a,yy),S(a,yy+l),(226,250,255) if i%3 else (120,206,250),max(1,int((3+7*r[4])*sc)),cv2.LINE_AA,4)
        im=cv2.addWeighted(ov,.75*min(1,-v/8),im,1-.75*min(1,-v/8),0)
    ov=im.copy();n=0
    for i in range(60):   # bubbles below the surface
        r=RD[100+i];sp=.6+1.6*r[2]+max(0,-v*.0);yy=L-((r[1]*5-t*sp*(1.8 if t<POP+.9 or t>RISE else .5))%5);a=x+(r[0]-.5)*w+.08*math.sin(t*6+i);q=(.025+.07*r[3]**2)*(1 if i%5 else 1.7)
        if i<(60 if (POP-.05<t<1.6 or t>RISE) else 16): cv2.circle(ov,S(a,yy),int(q*px*16),(190,236,255),max(1,int(3*sc)),cv2.LINE_AA,4);cv2.circle(ov,S(a-q*.35,yy+q*.35),int(q*px*16*.22),(255,255,255),-1,cv2.LINE_AA,4)
    im=cv2.addWeighted(ov,.8,im,.2,0)
    if t>RISE+.05 and t<TOP+.05:
        ov=im.copy();k=win(t,RISE+.05,TOP+.05,.12)
        for i in range(60): r=RD[200+i];a=x+(r[0]-.5)*w;yy=y+h_(w)*(.5-((r[1]+t*(3+2*r[2]))%1));cv2.line(ov,S(a,yy),S(a,yy+1.0+r[3]*1.6),(210,246,255),max(1,int((2+5*r[4])*sc)),cv2.LINE_AA,4)
        im=cv2.addWeighted(ov,.6*k,im,1-.6*k,0)
    l=t if t<8 else t-TEND
    if -.75<l<.75:   # the song: notes in bubbles
        for i,(b,a0,sz) in enumerate(((-.70,-1.0,.21),(-.38,1.25,.22),(-.12,-1.5,.17))):
            q=l-b
            if 0<q<.58: k=bk(seg(q,0,.14))*(1-ei(seg(q,.48,.58)));note(im,S(a0+.10*math.sin(q*9+i),-1.75+1.75*q*1.25),sz*px*k,i)
    return im
h_=lambda w:w*16/9
def note(im,c,r,i):
    if r<2: return
    c=(c[0]/16,c[1]/16);P=lambda a,b:(int((c[0]+a*r)*16),int((c[1]-b*r)*16));cv2.circle(im,P(0,0),int(r*1.10*16),(24,40,96),-1,cv2.LINE_AA,4);cv2.circle(im,P(0,0),int(r*16),(196,240,255),-1,cv2.LINE_AA,4);k=(230,30,100);w=max(1,int(r*.13));z=int(r*.21*16)
    if i%2: cv2.ellipse(im,P(-.10,-.38),(int(r*.27*16),z),-20,0,360,k,-1,cv2.LINE_AA,4);cv2.line(im,P(.14,-.34),P(.14,.55),k,w,cv2.LINE_AA,4);cv2.line(im,P(.14,.55),P(.46,.22),k,int(w*1.3),cv2.LINE_AA,4)
    else:
        for u in(-.36,.30): cv2.ellipse(im,P(u-.10,-.36),(int(r*.23*16),int(z*.9)),-20,0,360,k,-1,cv2.LINE_AA,4);cv2.line(im,P(u+.10,-.32),P(u+.10,.46),k,w,cv2.LINE_AA,4)
        cv2.line(im,P(-.26,.42),P(.40,.42),k,int(w*2),cv2.LINE_AA,4)
    cv2.circle(im,P(-.5,.5),int(r*.14*16),(255,255,255),-1,cv2.LINE_AA,4)
Wt=(255,255,255);INK=(22,18,66,255)
def text(tx,sz,co):
    if (tx,sz,co) not in _c:
        im=Image.new('RGBA',(1300,420),(0,0,0,0));ImageDraw.Draw(im).text((650,210),tx,font=ImageFont.truetype(md.FONT,sz),anchor='mm',fill=co,stroke_width=max(8,sz//7),stroke_fill=INK);_c[tx,sz,co]=np.asarray(im).astype(np.float32)
    return _c[tx,sz,co]
def put(im,p,xx,yy,k=1.):
    H,W=im.shape[:2];k=k*W/1080;M_=np.float32([[k,0,W*xx-650*k],[0,k,H*yy-210*k]]);h=int(H*.25);q=cv2.warpAffine(p,M_,(W,h),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR);A=q[...,3:]/255;im[:h]=(im[:h]*(1-A)+q[...,:3]*A).astype(np.uint8);return im
def hud(im,t):
    m=metres(t);im=put(im,text('SEA LEVEL',44,(150,232,255)),.5,.062);v=abs(level(t+.03)-level(t-.03))/.06;k=1+.05*min(1,v/8)*math.sin(t*60)+.16*max(osc(t-h,22,8) for h in(THUD,4.45,7.05,10.05,DRY,TOP));return put(im,text(('−' if m else '')+f'{m:,} m',104,(255,232,80) if m>=10935 else Wt),.5,.103,k)
def final(t):
    v=abs(level(t+.02)-level(t-.02))/.04;n=1 if v<7 or s.GW<700 and not BLUR[0] else 3 if v<16 else 5 if v<30 else 9
    if n==1: im,cm=shot(t)
    else: A_=[shot(t+(i/n-.5+.5/n)*.6/FPS) for i in range(n)];im=sum(a for a,_ in A_)/n;cm=cam(t)+(shk(t),)
    im=np.ascontiguousarray(im.astype(np.uint8));im=fx(im,t,cm);H,W=im.shape[:2];zz=1.
    for h,am in((POP,.07),(THUD,.06),(JAW,.12),(EYE,.12),(GLARE,.14)):
        a=t-h
        if 0<=a<.5: zz=max(zz,1+am*math.exp(-a*10))
    if zz>1.002: im=cv2.warpAffine(im,np.float32([[zz,0,W*.5*(1-zz)],[0,zz,H*.5*(1-zz)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    if 'v' not in _c: Y,X_=np.mgrid[0:H,0:W].astype(np.float32);_c['v']=(1-.20*np.clip(np.hypot((X_/W-.5)*1.1,Y/H-.5)/.72,0,1)**2.6)[...,None].astype(np.float32)
    return hud((im*_c['v']).astype(np.uint8),t)
BLUR=[0]
def sheet(out_,ts,co=8,w=270):
    n=len(ts);co=min(co,n);h=w*16//9;S_=Image.new('RGB',(w*co,h*((n+co-1)//co)))
    for i,t in enumerate(ts): S_.paste(Image.fromarray(final(t)).resize((w,h),Image.LANCZOS),(w*(i%co),h*(i//co)))
    S_.save(out_)
if __name__=='__main__':
    m=sys.argv[1]
    if m=='sheet': s.start(540,960);sheet(sys.argv[2],[float(x) for x in sys.argv[3:]])
    elif m=='still': s.start(1080,1920);Image.fromarray(final(float(sys.argv[3]))).save(sys.argv[2])
    else:
        a,b,o=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4];k=540 if m=='prev' else 1080;s.start(k,k*16//9);BLUR[0]=1;e=subprocess.Popen(f'ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s {k}x{k*16//9} -r {FPS} -i - -c:v libx264 -preset medium -crf 16 -pix_fmt yuv420p -threads 1 {o}'.split(),stdin=subprocess.PIPE)
        for i in range(a,b): e.stdin.write(final(i/FPS).tobytes())
        e.stdin.close();assert e.wait()==0
