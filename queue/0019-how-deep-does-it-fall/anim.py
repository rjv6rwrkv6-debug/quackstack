"""How deep does the lift fall? A round red lift drops past claws and a spider into a mouth, stops one tooth short, and shoots back up:
it is a yo-yo, the shaft is a mug, and the hand belongs to the same dog, who stands in a round red lift on a string. His lift drops, and that is the first frame.
The lift stays at the origin; the wall moves. S(t) is the way fallen in units, so a thing at depth s stands at y = S(t)-s."""
import sys,math,subprocess,numpy as np,cv2,ctypes as ct
import models as md
import scene as s
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,norm
from PIL import Image,ImageDraw,ImageFont
FPS=30;pi=math.pi;V3=lambda *a:np.array(a,float);H_=NOFOG|HERO;C_=H_|CAST;FL=H_|NOINK|FLAT|NOSHADOW
c01=lambda x:min(1.,max(0.,x));seg=lambda t,a,b:c01((t-a)/(b-a));io=lambda x:x*x*(3-2*x);eo=lambda x:1-(1-x)**3;ei=lambda x:x**3;mix=lambda a,b,u:a+(b-a)*u
osc=lambda a,w=24,d=8:0. if a<=0 else math.exp(-a*d)*math.sin(a*w)
bump=lambda t,a,b,e=.1:io(seg(t,a,a+e))*(1-io(seg(t,b-e,b)))
def keys(t,*k):
    if t<=k[0][0]: return np.asarray(k[0][1],float)
    for (a,x),(b,y) in zip(k,k[1:]):
        if t<=b: return np.asarray(x,float)+(np.asarray(y,float)-np.asarray(x,float))*io((t-a)/(b-a))
    return np.asarray(k[-1][1],float)
# ---------------- the clock ----------------
TEND=12.0;NF=360
CL1,CL2=.95,1.42;OUT=2.10;ON=2.62;DOWNLOOK=3.42;GONE=4.18;WIDE=4.72;STOP=6.10;SNAP=7.02;SPIT=7.62;CLAP=7.90;CUT=8.30;CATCH=8.72;PULL=9.42;TING=10.36;DROP=11.12
UP0=SNAP-.03
_vk=[(0,30),(.80,34),(.90,7),(1.62,8),(1.80,46),(2.05,46),(2.20,16),(2.60,14),(4.05,14),(4.30,40),(4.70,46),(4.75,24),(5.6,20),(STOP-.05,15),(STOP,0),(UP0,0),(UP0+.12,-40),(CUT,-60)]
_tt=np.linspace(0,TEND,int(TEND*600)+1);_v=np.array([keys(x,*_vk) if x<CUT else 0. for x in _tt]);_S=np.concatenate([[0],np.cumsum(_v[1:]+_v[:-1])/1200])
def S(t): return float(np.interp(t,_tt,_S)) if t<CUT else -30*ei(0) + (0 if t<DROP else 15*(t-DROP)**2/(TEND-DROP)-15*(TEND-DROP))
def vel(t): return float(np.interp(t,_tt,_v)) if t<CUT else (0. if t<DROP else 30*(t-DROP)/(TEND-DROP))
def depth(t):
    if t>=DROP: return 14*seg(t,DROP,TEND)**2
    if t>=UP0: return 11000*(1-seg(t,UP0,CUT+.18))**1.6 if t<CUT+.18 else 0
    k=[(0,14),(.85,90),(1.65,160),(2.10,900),(4.10,1800),(4.72,4200),(STOP,11000),(99,11000)]
    for (a,x),(b,y) in zip(k,k[1:]):
        if t<=b: return math.exp(mix(math.log(x),math.log(y),(t-a)/(b-a)))
# ---------------- helpers ----------------
_tn=[0]
def tube(P,r,col,M=None,**f):
    i=_tn[0]%md.NT;_tn[0]+=1;v,t=md.tubemesh(P,r,col);s.L.set_mesh(md.ID['tube%d'%i],len(v),v.ctypes.data_as(ct.c_void_p),len(t),t.ctypes.data_as(ct.c_void_p));return I('tube%d'%i,T() if M is None else M,**f)
def bez(a,b,c,n=22): u=np.linspace(0,1,n)[:,None];return a*(1-u)**2+2*b*u*(1-u)+c*u*u
def ap(M,p): return (M@np.r_[p,1.])[:3]
def eye(e,r,gx=0,gy=0,ps=1.,lid=0,lidr=0,lc=(1,1,1),ls=(.8,.6,.7),line=3.2,blink=0,low=0,ec=(1,1,1),ic=(.10,.06,.15)):
    if blink: return [I('blob',e@T(k*r*.17,-r*.25*(1-(k/5)**2),r*.62)@Sc(r*.15,r*.11,r*.12),(.16,.07,.14),(1,1,1),0,FL) for k in range(-5,6)]
    g=e@T(gx*r*.40,gy*r*.42,r*.40)@R(roty(gx*.35)@rotx(-gy*.35));o=[I('ball',e@Sc(r,r*1.10,r*.60),ec,shade=(.84,.84,.97),line=line,flags=H_|NOSHADOW,rim=0)]
    o+=[I('ball',g@Sc(.52*r*ps,.62*r*ps,.27*r),ic,(1,1,1),0,FL),I('ball',g@T(-.17*r*ps,.25*r*ps,.25*r)@Sc(.19*r*ps,.21*r*ps,.06*r),line=0,flags=FL),I('ball',g@T(.19*r*ps,-.24*r*ps,.24*r)@Sc(.09*r*ps,.09*r*ps,.05*r),line=0,flags=FL)]
    if lid>0: o.append(I('lid',e@R(rotz(lidr))@T(0,r*1.12*(1-1.5*lid),0)@Sc(r*1.07,r*1.36,r*.74),lc,ls,line*.8,H_|NOSHADOW,rim=0))
    if low>0: o.append(I('lid',e@R(rotz(pi))@T(0,r*1.12*(1-1.5*low),0)@Sc(r*1.05,r*1.36,r*.72),lc,ls,line*.8,H_|NOSHADOW,rim=0))
    return o
# ---------------- the dog ----------------
P0=dict(by=0,lean=0,tilt=0,yaw=0,sq=1,hx=0,hy=0,hz=0,ear=0.,earw=.05,tie=0.,m='mscr',es=1,ps=1,gx=0,gy=0,lid=0,lidr=0,low=0,blink=0,A=(-.42,.40,.16),B=(.42,.40,.16),FL=None,FR=None,sw=0,line=1.,t=0,dizzy=0)
TAN=(.949,.651,.33)
def dog(G,q):
    p={**P0,**q};sq=p['sq'];x=1/math.sqrt(sq);ln=p['line'];f=dict(shade=(.86,.62,.64),line=4.2*ln,flags=C_,rim=.4);sh=dict(shade=(.70,.72,.92),line=4*ln,flags=C_,rim=.2);sc=abs(np.linalg.det(G[:3,:3]))**(1/3);t=p['t']
    Y=G@T(0,p['by'],0)@R(roty(p['yaw']));r=Y@T(0,.5,0)@R(rotx(p['lean'])@rotz(p['tilt']))@T(0,-.5,0)@Sc(x,sq,x);hd=r@T(0,1.40,.04)@R(roty(p['hy'])@rotx(p['hx'])@rotz(p['hz']));big=p['m']=='mscr'
    o=[I('db',r,**sh),I('belt',r,shade=(.7,.6,.8),line=2.4*ln,flags=C_,rim=0),I('dhs' if big else 'dh',hd,**f),I('nose',hd@T(0,.005 if not big else .02,.555),shade=(.8,.6,.8),line=2*ln,flags=H_,rim=0,spec=.8),I(p['m'],hd,line=0,flags=FL,rim=0)]
    for g in(-1,1):
        o+=eye(hd@T(g*.185,.17,.355)@R(roty(g*.30)@rotx(-.14)),.140*p['es'],p['gx'],p['gy'],p['ps'],p['lid'],g*p['lidr'],TAN,(.86,.62,.64),3.2*ln,p['blink'],p['low'])
        a=p['ear']*2.55+p['earw']*math.sin(t*37+g)+(1-p['ear'])*.22;L=.66;n=16;u=np.linspace(0,1,n);an=a+p['earw']*2.2*np.sin(u*5-t*41+g)*u;dx=np.sin(an)*L/n;dy=-np.cos(an)*L/n;P=np.c_[np.cumsum(dx),np.cumsum(dy),0*u]
        o.append(tube(P,.085+.085*np.sin(u**.8*2.75),md.BR,hd@T(g*.40,.20,-.02)@R(roty(-.0*g))@Sc(g,1,.42),shade=(.70,.56,.80),line=4*ln,flags=C_,rim=.4))
    a=p['tie']*2.05;u=np.linspace(0,1,14);an=a+(.25*np.sin(u*6-t*44)*u if p['tie']>.2 else 0*u);an=an*np.minimum(1,.25+u*2.2);P=np.c_[-np.cumsum(np.sin(an))*.042,-np.cumsum(np.cos(an))*.042,0*u]
    o.append(tube(P,np.r_[np.linspace(.045,.085,11),.075,.045,.012],md.TIE,r@T(0,.98,.235+.08*p['tie'])@R(rotx(.10))@Sc(1,1,.35),shade=(.6,.58,.86),line=3.2*ln,flags=C_,rim=.3));o.append(I('knot',r@T(0,1.0,.235),shade=(.6,.58,.86),line=3*ln,flags=C_,rim=.3))
    for g,h in((-1,p['A']),(1,p['B'])):
        a=ap(r,V3(g*.26,.90,.02));h=ap(Y,V3(*h));e=(a+h)/2+r[:3,:3]@V3(g*.13,-.09,-.02);P=bez(a,e,h);o.append(tube(P,(.092-.012*np.linspace(0,1,22))*sc,md.SHI,**sh));d=norm(P[-1]-P[-4]);m=np.eye(4);m[:3,1]=d;xx=norm(np.cross(d,V3(.03,.05,1)));m[:3,0]=xx;m[:3,2]=np.cross(xx,d);m[:3,3]=h;o.append(I('paw',m@Sc(sc*1.12),**f))
        ft=V3(*(p['FL' if g<0 else 'FR'] or (g*.17,0,.05)));a=ap(r,V3(g*.15,.36,0));b=ap(Y,ft+V3(0,.09,0));o.append(tube(bez(a,(a+b)/2+Y[:3,:3]@V3(g*.03,0,.05),b),.105*sc,md.NV,shade=(.62,.60,.86),line=4*ln,flags=C_,rim=.2));o.append(I('shoe',Y@T(*ft)@R(roty(g*.25)),shade=(.7,.6,.85),line=3.6*ln,flags=C_,rim=.3))
    if p['sw']>0:
        for i,(X,Yy) in enumerate(((-.50,.36),(.52,.34),(-.58,.10),(.60,.08))): u=(p['sw']*1.7+i*.37)%1;o.append(I('ball',hd@T(X*(1+.3*u),Yy+(.45*u if p['ear']>.5 else .1*u-.4*u*u),.15)@Sc(.032,.052,.03),(.55,.86,1),(.8,.9,1),2.2*ln,H_|NOSHADOW,rim=0,spec=.5))
    if p['dizzy']:
        for i in range(3): an=t*8+i*2.1;o.append(I('ball',hd@T(.48*math.cos(an),.62,.40*math.sin(an))@Sc(.06),(1,.9,.2),(.9,.8,.6),2*ln,H_|NOSHADOW,rim=0))
    return o
# ---------------- the lift ----------------
def cabin(G,ln=1.,lamp=1.,red=0.,string=1,inner=1):
    f=dict(shade=(.60,.50,.72),line=5*ln,flags=C_,rim=.35);o=[I('cabb',G,**f),I('cab',G,(1,1,1),**{**f,'spec':.35}),I('floor',G,shade=(.6,.55,.8),line=2.4*ln,flags=C_,rim=0)]
    if inner: o+=[I('inner',G,shade=(.6,.62,.84),line=1.8*ln,flags=H_,rim=0),I('lamp',G@T(0,1.22,.0),(1,mix(.95,.25,red),mix(.7,.2,red)) if lamp>.5 else (.3,.3,.4),(1,1,1),2.6*ln,H_|NOSHADOW,rim=0,emis=1.)]
    if string: o.append(tube(np.array([ap(G,V3(0,y,-.80)) for y in np.linspace(0,16 if string==1 else string,12)]),.060*abs(np.linalg.det(G[:3,:3]))**(1/3),(255,250,236),shade=(.7,.66,.86),line=4*ln,flags=H_|NOSHADOW,rim=0))
    return o
DS=.88;FLR=-.95
def rider(G,p): return dog(G@T(0,FLR,.02)@Sc(DS),p)
def mini(G,t,k,ln=.4,**q):   # the lift again, as a toy
    M=G@Sc(k);return cabin(M,ln,string=0)+rider(M,dict(t=t,line=ln,**q))
KY=.118;MUG=V3(.74,-.95,.10)
def hand(p): return V3(p['B'][0]*DS,FLR+(p['B'][1]+p.get('by',0))*DS,p['B'][2]*DS+.02)   # where his right paw is, in the lift
def thread(a,b,sag=0,ln=1.,side=0): return tube(bez(a,(a+b)/2+V3(side,sag,0),b),.011,(255,250,236),shade=(.7,.66,.86),line=1.8*ln,flags=H_|NOSHADOW,rim=0)
def toys(G,t,p):   # yo-yo and mug float while he falls
    f=eo(seg(t,-.25,1.1)) if t<UP0 else 0;h=hand(p);up=vel(t)<-5;w=t if t<STOP else STOP;o=[];h0=h.copy();h=V3(max(h[0],.60),h[1],h[2])
    y=h+V3(.06,.10,.20)+V3(.10*math.sin(w*3.1),.34*f+.05*math.sin(w*5),.02)*(1 if t<STOP else 0) if t<STOP else V3(.50,FLR+.19,.30)
    m=MUG+V3(-.02,.62*f+.05*math.sin(w*4.1),.16*f) if t<STOP else MUG
    if t<STOP: o.append(thread(h0,y,.0,1,.12*f))
    else: o.append(thread(h,y,-.05,1,.1))
    ro=R(rotz(.4*math.sin(w*3.7)*f+0))if t<STOP else R(rotz(1.1))
    o+=mini(T(*y)@ro,t,KY,.42,m='mscr' if abs(vel(t))>1 else 'mo',ear=p['ear'],tie=p['tie'],es=1.3,ps=.45,A=(-.6,1.2,.3),B=(.6,1.2,.3))
    o.append(I('mug',T(*m)@R(rotz(-.9*f*math.sin(w*1.7+.4) if t<STOP else 0)@rotx(.5*f if t<STOP else 0)),shade=(.80,.60,.62),line=3,flags=C_,rim=.3))
    for i in o: i['m']=(G@np.vstack([i['m'].reshape(3,4),[0,0,0,1]]))[:3].ravel()
    return o
# ---------------- the neighbours ----------------
def claw(x,y,sg,op,z=.35,ro=0.,k=1.):   # comes in from the side sg, op: how far it is open
    G=T(x,y,z)@R(rotz(ro))@(Sc(-1,1,1) if sg>0 else np.eye(4))@Sc(k);f=dict(shade=(.60,.52,.86),line=5,flags=C_,rim=.45,spec=.35)
    return [I('claw1',G,**f),I('claw2',G@T(.72,.34,0)@R(rotz(op)),**f),tube(np.array([ap(G,V3(-.25-1.1*u,-.05-.25*math.sin(u*3),-.1)) for u in np.linspace(0,1,14)])[::1],np.linspace(.24,.30,14)*k,md.BL*.9,**f)]
def spider(t,y,gy=-1.,gx=0,es=1.,ps=.6,m=1,grip=1.,op=1.,lid=.3,ln=1.):
    G=T(0,y,.62);f=dict(shade=(.56,.46,.80),line=4.8*ln,flags=C_,rim=.35);br=1+.03*math.sin(t*23);o=[I('spa',G@T(0,.95,-1.25)@Sc(br),**f),I('sph',G,**f)]
    for g in(-1,1):
        for i,a in enumerate((.62,1.08,1.60,2.15)):
            w=(1-grip)*math.sin(t*46+i*1.9+g)*.5;e=V3(g*1.60*math.sin(a+w*.4),1.60*math.cos(a+w*.4)+(1-grip)*(.9+.5*math.sin(t*40+i*2+g)),.50);b=V3(g*.62,y+.05-.10*i,.35-.12*i);kn=V3(g*(1.75+.32*i),y+1.25-.62*i+.10*w,.55)
            P=np.concatenate([bez(b,(b+kn)/2+V3(0,.12,0),kn,10)[:-1],bez(kn,(kn+e)/2+V3(g*.10,.05,0),e,12)]);n=len(P);u=np.linspace(0,1,n);st_=(np.sin(u*30)>.1)[:,None];o.append(tube(P,.15-.105*u,np.where(st_,md.SP,md.SP*.68),**f))
    ey=[(.27,.12,.235,1),(.66,.17,.13,.9),(.42,.47,.12,.9)]
    for g in(-1,1):
        for x,yy,r,k in ey: o+=eye(G@T(g*x,yy,.55-.30*(x>.5)-.16*(yy>.4))@R(roty(g*(.25+.75*(x>.5)))@rotx(-.10-.35*(yy>.4))),r*mix(1,es,k),gx,gy,ps,lid if r>.2 else 0,g*.45,tuple(md.SP/255),(.56,.46,.80),3.*ln,ec=(.92,1,.35))
        o.append(I('fang',G@T(g*.24,-.50,.60)@Sc(g*1.05,.62*op,1.05),shade=(.72,.6,.8),line=3.4*ln,flags=C_,rim=.2))
    if m: o.append(I('msp',G,line=0,flags=FL,rim=0))
    return o
def fish(t,y,sh,gx=0,gy=1.,lid=.30,es=1.,ps=.6,k=1.):   # y: height of its lips, sh: 0 wide open .. 1 shut
    G=T(0,y,0)@Sc(k);f=dict(shade=(.50,.46,.78),line=5.5,flags=H_,rim=.40);a=.60*sh;B=G@T(0,-1.6,0)@R(rotx(.28*a))@T(0,1.6,0);F=G@T(0,-1.6,0)@R(rotx(-1.45*a))@T(0,1.6,0)
    o=[I('fbody',B@T(0,-2.6,-5.9),**f),I('jawb',B,**f),I('jawf',F,**f),I('tong',G@T(0,-1.75+.12*math.sin(t*9),.1),shade=(.72,.5,.72),line=3.5,flags=H_,rim=.2,spec=.5)]
    for g in(-1,1): o+=eye(B@T(g*1.55,1.75,-3.05)@R(roty(g*.15)@rotx(-.12)),1.22*es,gx,gy,ps,lid,g*.42,tuple(md.FI/255),(.50,.46,.78),5,ec=(1,.96,.55),ic=(.5,.04,.12))
    P=bez(ap(B,V3(.2,2.0,-4.2)),ap(B,V3(.6,6.6,-3.4)),ap(B,V3(2.55,4.4+.2*math.sin(t*5),-1.2)),24);o.append(tube(P,np.linspace(.22,.09,24)*k,md.FI,**f));e=P[-1]+V3(.08*math.sin(t*6),-.45,0);o.append(I('ball',T(*e)@Sc(.46*k),(.55,1,1),(.8,.95,1),4,H_|NOSHADOW,emis=1.,rim=0))
    return o,e
# ---------------- camera, light ----------------
def camera(e,g,fov,sh=(0,0),roll=0,light=(-.42,.72,.62),ext=4.):
    e=np.asarray(e,float);g=np.asarray(g,float);d=np.linalg.norm(e-g);v=(e-g)/d;f=s.cam_frame(list(g),d,math.asin(v[1]),math.atan2(v[0],v[2]),fov,46,ext=ext,light=light,shake=sh,roll=roll);f.R=1e-4;return f
def proj(f,P): q=np.array(P)-np.array(f.cam[:]);z=q@np.array(f.f[:]);return np.array([f.cx+f.focal*(q@np.array(f.r[:]))/z,f.cy-f.focal*(q@np.array(f.u[:]))/z]),f.focal/z
def shk(t,*L):
    v=np.zeros(2)
    for h,a,d in L:
        if 0<=t-h<1.2: v+=a*math.exp(-(t-h)*d)*np.array([math.sin((t-h)*83+1),math.cos((t-h)*71)])
    return v
rum=lambda t,a:a*np.array([math.sin(t*97),math.cos(t*83)])
# ---------------- the fall ----------------
def fallpose(t,**k):
    w=t*2*pi;p=dict(t=t,by=.13+.05*math.sin(t*13),tilt=.08*math.sin(t*9),ear=1.,tie=1.,m='mscr',es=1.22,ps=.45,gx=.12*math.sin(t*31),gy=.1,sw=t+1,A=(-.62,1.30+.08*math.sin(t*27),.30),B=(.62,1.16+.05*math.sin(t*23),.34),FL=(-.22,.02+.07*math.sin(t*25),.10),FR=(.22,.02-.07*math.sin(t*25),.10),hz=.05*math.sin(t*19));p.update(k);return p
def sway(t): return .055*math.sin(t*5.2+.3)
def shotF(t):   # 0 .. WIDE: down past the claws and the spider
    y1=S(t)-S(CL1)-.25;y2=S(t)-S(CL2)-.05;jolt=.30*osc(t-CL1,26,7)-.34*osc(t-CL2,26,7);G=T(0,0,0)@R(rotz(sway(t)*(t<STOP)+.10*osc(t-CL1,21,5)-.12*osc(t-CL2,21,5)+.05*osc(t-ON,30,5)))
    p=fallpose(t);dk=0;ex=[]
    if .82<t<1.72: g=-1 if t<1.18 else 1;p.update(gx=g*.95,hy=g*.28,ps=.38,es=1.34,A=(-.50,.78,.36) if t<1.18 else p['A'],B=p['B'] if t<1.18 else (.52,.80,.36),tilt=-g*.16)
    if t>OUT:
        dk=bump(t,OUT,ON,.045) if t<ON else 0;q=io(seg(t,ON-.14,ON))
        p.update(m='mo' if t<ON-.02 else 'mscr',gx=0,gy=mix(0,1,q),es=1.3,ps=.40,ear=mix(.55,1,seg(t,ON,ON+.1)),tie=.8,by=.05+.02*math.sin(t*13),hx=-.18*q,A=(-.36,.86,.36),B=(.40,.86,.38))
        if t>ON: p.update(hx=-.30,sq=1-.12*osc(t-ON,22,5),A=(-.20,.98,.44),B=(.24,.98,.46),tilt=.02*math.sin(t*90),by=.0)
        if t>DOWNLOOK+.16: q=io(seg(t,DOWNLOOK+.16,DOWNLOOK+.30));p.update(gy=mix(1,-1,q),hx=mix(-.30,.20,q),m='mo' if q>.5 else 'mscr')
        if t>GONE: p.update(fallpose(t),gy=-1,hx=.16,ps=.36,es=1.4)
    if .55<t<1.9:
        a=ei(seg(t,CL1-.16,CL1));b=ei(seg(t,CL2-.16,CL2));x1=mix(-3.6,-2.72,eo(seg(t,CL1-.40,CL1-.16)))+.95*a-.9*io(seg(t,CL1+.16,CL1+.4));x2=mix(3.6,2.72,eo(seg(t,CL2-.34,CL2-.16)))-.95*b+.9*io(seg(t,CL2+.16,CL2+.4))
        ex+=claw(x1,y1,-1,.75*(1-a)+.10*osc(t-CL1,40,9),ro=.10)+claw(x2,y2,1,.80*(1-b)+.10*osc(t-CL2,40,9),ro=-.12,k=1.08)
    if t>OUT+.10 and t<GONE+.3:
        land=ON-.20;y=mix(4.6,1.86,eo(seg(t,land-.12,land+.05)));lk=io(seg(t,DOWNLOOK,DOWNLOOK+.10));wd=eo(seg(t,DOWNLOOK+.26,DOWNLOOK+.36));fl=ei(seg(t,GONE-.16,GONE+.12));y+=7*fl-.12*bump(t,GONE-.30,GONE-.12,.08)
        sc=bump(t,ON,ON+.62,.06);ex+=spider(t,y-.16*sc,gy=mix(-.55,-1.,lk),gx=0 if t<DOWNLOOK else .15*math.sin(t*30)*wd,es=1+.10*sc+.38*wd,ps=mix(.62,.26,wd),grip=1-c01(fl*3),op=1+.35*sc-.4*wd,lid=.32*(1-wd))
    if t>GONE-.05 and t<GONE+.5: # its thread
        pass
    cx=0;D=keys(t,(0,5.15),(.75,4.85),(CL1,5.6),(1.6,5.9),(2.0,5.2),(OUT,5.0),(ON-.05,4.7),(ON+.04,6.7),(DOWNLOOK,6.1),(GONE,6.4),(WIDE,5.2));gy=keys(t,(0,.10),(CL1,.10),(OUT,.10),(ON-.05,.2),(ON+.04,.95),(DOWNLOOK,.88),(GONE,.85),(WIDE,.0));ey=keys(t,(0,-.75),(.8,-.5),(CL1,.1),(ON-.05,.0),(ON+.04,-.5),(DOWNLOOK,.1),(GONE,.6),(WIDE,1.1))
    f=camera((keys(t,(0,.35),(1.,-.2),(1.6,.2),(OUT,0)),gy+ey,D),(jolt*.2,gy,0),math.radians(58),rum(t,9 if vel(t)>25 else 5)+shk(t,(CL1,60,7),(CL2,80,7),(ON,95,5),(GONE,20,8)),roll=keys(t,(0,-.13),(CL1,.05),(CL2,-.07),(OUT,.0),(ON,.05),(DOWNLOOK,.0),(WIDE,.10)))
    if t<.8 or 1.8<t<2.05: pass
    G=T(jolt*.5,0,0)@G;fl_=1. if not(1.42<t<1.60 and int(t*30)%4<2) and not(1.95<t<OUT and int(t*30)%3==0) else .45
    o=cabin(G,1,1 if dk<.5 else 0,1)+rider(G,p)+toys(G,t,p)+ex
    return o,f,dict(dark=dk,flick=fl_,spark=t<OUT or t>GONE,hw=2.9,fx=[(CL1,V3(-.95,.10,1.),1.0),(CL2,V3(.95,.22,1.),1.15)],eyes=t>OUT+.02 and t<ON)
def stoppose(t):
    a=t-STOP;p=dict(t=t,ear=0.,tie=0.,m='mo',es=1.25,ps=.42,by=0,sq=1-.34*math.exp(-a*7)*math.cos(a*20),A=(-.40,.52,.30),B=(.42,.52,.30),sw=t,gy=-1 if a<.34 else -1,hx=.14)
    if a>.36: q=io(seg(a,.36,.46));p.update(gx=0,gy=mix(-1,.0,q),hx=mix(.14,0,q),m='mflat',ps=.55,blink=int(.56<a<.63))
    if t>UP0:
        b=t-UP0;p.update(m='mscr',ear=0.,sq=mix(1,.72,eo(seg(b,0,.1)))+.02*math.sin(t*70),es=1.3,ps=.35,A=(-.55,.22,.25),B=(.55,.22,.25),gx=.2*math.sin(t*50),gy=-.6,tilt=.05*math.sin(t*40),earw=.02)
    return p
def fishy(t):
    if t<STOP: return S(t)-S(STOP)-1.35+(-.0)
    if t<UP0: return -1.35
    a=t-UP0;return -1.35+keys(t,(UP0,0),(SNAP-.01,-.9),(SNAP+.06,-3.3),(SNAP+.30,-2.1),(SNAP+.42,-1.75),(SPIT-.04,-2.0),(SPIT+.22,-9))
def shut(t):
    if t<STOP: return .10+.10*math.sin(t*17)*seg(t,STOP-1.,STOP-.4)
    if t<UP0-.02: return keys(t,(STOP,.1),(STOP+.5,.0),(UP0-.12,-.12))
    k=SNAP+.06;return keys(t,(UP0-.02,-.12),(SNAP+.05,1.),(SNAP+.16,1),(SNAP+.28,.0),(SNAP+.40,1.),(SNAP+.47,1.),(SPIT-.06,.05),(SPIT+.03,1.))
def shotM(t):   # the bottom, and up again with it behind us
    st=t>=STOP;a=t-STOP;yy=-.55*math.exp(-a*6)*math.cos(a*17) if st and t<UP0 else 0;G=T(0,yy,0)@R(rotz(sway(t) if not st else .06*math.exp(-a*2)*math.sin(a*9)))
    p=fallpose(t,gy=-1,hx=.15,ps=.36,es=1.35) if not st else stoppose(t);up=t>UP0;ex,lure=fish(t,fishy(t),shut(t),gx=0,gy=.35 if st else .9,lid=.30 if not(SNAP+.04<t<SNAP+.24) else .05,ps=.6 if not st else .5,es=1.+.06*st) if t<SPIT+.3 else ([],None)
    fx=[(SNAP+.05,V3(0,-2.6,1.5),1.5),(SNAP+.40,V3(0,-2.3,1.5),1.3)]
    if t>UP0+.35:   # the claws clap behind him: they get the nose of the fish; the spider is taken along
        sy=S(t);y=mix(6.5,-2.2,seg(t,CLAP-.20,CLAP-.02))-3*seg(t,CLAP+.02,CLAP+.2);b=ei(seg(t,CLAP-.07,CLAP-.0))
        if CLAP-.22<t<CLAP+.22: ex+=claw(mix(-3.4,-1.9,b),y-.5,-1,.8*(1-b),ro=.1)+claw(mix(3.4,1.9,b),y-.5,1,.8*(1-b),ro=-.1)
        hit=SPIT+.02;ys=mix(7,1.55,seg(t,hit-.12,hit)) if t<hit else 1.55
        if t>hit-.12: q=osc(t-hit,30,6);ex+=spider(t,ys-.12*eo(seg(t,hit,hit+.08))+.1*q,gy=.2,es=1.42,ps=.24,lid=0,op=.7,grip=1 if t>hit else 0,gx=.1*math.sin(t*50))
        fx.append((hit,V3(0,1.6,1.2),1.0));fx.append((CLAP,V3(0,-2.6,1.2),1.0))
    D=keys(t,(WIDE,15.5),(STOP-.05,14.),(STOP+.06,11.8),(STOP+.36,6.3),(UP0-.05,5.7),(SNAP+.12,12.5),(SPIT-.1,12.),(SPIT+.10,8.6),(CUT,6.6));gy=keys(t,(WIDE,-1.7),(STOP-.05,.3),(STOP+.36,.12),(UP0-.05,.10),(SNAP+.12,-.7),(SPIT-.1,-.6),(SPIT+.1,.55),(CUT,.55));pt=keys(t,(WIDE,.40),(STOP-.4,.52),(STOP,.42),(STOP+.36,.16),(UP0,.14),(SNAP+.14,.42),(SPIT,.2),(CUT,-.1))
    ro=keys(t,(WIDE,.10),(STOP-.1,-.05),(STOP+.05,0),(UP0,0),(SNAP+.15,-.09),(SPIT,.08),(CUT,-.10));f=camera((0,gy+D*math.sin(pt),D*math.cos(pt)),(0,gy,0),math.radians(54),rum(t,(7 if t<STOP else 9 if up else 0))+shk(t,(STOP,90,7),(SNAP+.05,90,6),(SNAP+.40,70,7),(SPIT+.02,60,7),(CLAP,50,8)),roll=ro)
    o=cabin(G,.8 if D>9 else 1,1,1 if (t<STOP or up) else 0)+rider(G,{**p,'line':.75 if D>9 else 1})+toys(G,t,p)+ex
    return o,f,dict(hw=7.5 if t<SPIT-.25 else 2.9,lure=lure,cave=1 if t<UP0 else 1-seg(t,UP0,SPIT-.2),spark=t<STOP or up,fx=fx,calm=STOP<t<UP0)
# ---------------- whose hand it is ----------------
HB=(.60,1.18,.62)     # the paw that holds the yo-yo up to his face
def gpose(t):
    br=.012*math.sin(t*7);p=dict(t=t,ear=0,tie=0,m='mgrin',es=1.,ps=.95,gx=.75,gy=-.55,hx=.06,hy=.22,sq=1+br,A=(-.44,.46,.22),B=HB,lid=.12,lidr=-.2)
    if t<CATCH: u=t-CUT;p.update(B=(.74,1.02+.0*u,.40),gy=-.9,m='mgrin')
    else: q=eo(seg(t,CATCH,CATCH+.12));p.update(B=tuple(mix(V3(.74,1.02,.40),V3(*HB),io(seg(t,CATCH+.10,CATCH+.34)))+V3(0,.10*osc(t-CATCH,24,8),0)),gy=mix(-.9,-.25,q),sq=1+br+.05*osc(t-CATCH,24,7))
    if t>PULL+.28: u=t-PULL-.28;p.update(sq=1+br+.025*abs(math.sin(u*14))*(1-seg(t,TING-.3,TING-.1)),blink=int(.55<u<.62))
    if t>TING:
        q=io(seg(t,TING+.04,TING+.12));z=io(seg(t,TING+.42,TING+.52));p.update(m='mflat' if t<TING+.42 else 'mo',lid=0,gx=mix(.75,0,q),gy=mix(-.25,1,q)*(1-z)+0*z,hy=.22*(1-q),hx=mix(.06,-.26,q)*(1-z),ps=mix(.95,.5,q),es=1+.22*q+.1*z,sw=t if z>0 else 0)
        if t>DROP:
            f=fallpose(t-TEND);u=eo(seg(t,DROP,DROP+.22));w=io(seg(t,DROP+.2,TEND))
            for k in('by','tilt','ear','tie','es','ps','hx','hy','hz','gx','gy','A','B','FL','FR'):
                b=f.get(k,P0[k]);a=p.get(k,P0[k]);a=a if a is not None else {'FL':(-.17,0,.05),'FR':(.17,0,.05)}[k];p[k]=tuple(mix(np.array(a,float),np.array(b,float),u)) if np.ndim(b) else mix(a,b,u)
            p.update(m='mscr' if t>DROP+.07 else 'mo',sw=t-TEND+1,t=t-TEND,sq=mix(p['sq'],1,u),lid=0,blink=0)
    return p
def ypos(t,p):   # the yo-yo in the end scene
    h=hand(p);c=h+V3(-.02,.13,.20)
    if t<CATCH:
        x=seg(t,CUT,CATCH);y=mix(-1.15,c[1]-.02,x**.85);return V3(mix(MUG[0],c[0],io(seg(x,.35,1))),y,mix(MUG[2],c[2],io(seg(x,.35,1))))
    return c
def shotG(t):
    p=gpose(t);G=T(0,.045*osc(t-TING,40,7)-.03*bump(t,TING+.3,TING+.5,.05),0)@R(rotz(.012*math.sin(t*2)*(t<DROP)+sway(t-TEND)*io(seg(t,DROP,TEND))+.03*osc(t-TING,26,5)));o=cabin(G,1,1,0 if t<DROP else 1);o+=rider(G,p);h=hand(p)
    if t<DROP:
        y=ypos(t,p);sp=.25*math.sin(t*9)*(t<CATCH)+.5*osc(t-CATCH,22,5);z=keys(t,(CATCH,1.),(PULL,1.),(PULL+.4,0.));ln=mix(.45,.8,z)
        o+=mini(T(*y)@R(rotz(sp)),t,KY,ln,m='mscr' if t<CATCH+.02 else 'mo',ear=.0 if t<CATCH else .1,es=1.3,ps=.4,gx=.6*math.cos(t*16) if CATCH+.05<t<CATCH+.5 else 0,gy=.6*math.sin(t*16) if CATCH+.05<t<CATCH+.5 else .9,dizzy=int(t>CATCH+.05),A=(-.4,.4,.2),B=(.42,.4,.2),hx=0 if t<CATCH+.5 else -.2)
        if t<CATCH+.6:   # the spider came along; the catch throws it off
            u=max(0,t-CATCH);sp_=spider(t,1.62,gy=.3,es=1.42,ps=.24,lid=0,op=.7,grip=1 if u==0 else .2,ln=.36);P=T(*(y+V3(-.45*u,1.9*u-.6*u*u,.35*u)))@R(rotz(sp+9*u))@Sc(KY)
            for i in sp_: i['m']=(P@np.vstack([i['m'].reshape(3,4),[0,0,0,1]]))[:3].ravel()
            o+=sp_
        # fingers in front of it, and the thread
        if t<CATCH: o.append(thread(h+V3(0,-.02,.08),y+V3(0,.17,-.09),0,1))
        else: o.append(I('paw',T(*(y+V3(.17,-.10,.02)))@R(rotz(.9)@roty(-.5))@Sc(.88),shade=(.86,.62,.64),line=3.4,flags=C_,rim=.4));o.append(I('paw',T(*(y+V3(-.13,-.16,.03)))@R(rotz(-.5)@roty(.5))@Sc(.72),shade=(.86,.62,.64),line=3.4,flags=C_,rim=.4))
        o.append(I('mug',G@T(*MUG)@T(0,0,0)@Sc(1,1+.10*osc(t-CUT,30,7),1),shade=(.80,.60,.62),line=3.4,flags=C_,rim=.3))
    else:
        # hand over to the pose of the first frame
        q=toys(G,t-TEND,p);o+=q
    e=keys(t,(CUT,V3(.95,-.35,1.55)),(CUT+.14,V3(.95,-.10,1.60)),(CATCH,V3(.62,.38,1.95)),(PULL-.1,V3(.42,.30,1.90)),(PULL+.42,V3(.0,.30,5.7)),(TING,V3(0,.20,5.45)),(TING+.12,V3(0,.0,5.3)),(TING+.55,V3(0,.05,4.7)),(DROP,V3(0,.05,4.6)),(TEND,V3(.35,-.65,5.15)))
    g=keys(t,(CUT,V3(.74,-.62,.10)),(CUT+.14,V3(.74,-.40,.10)),(CATCH,V3(.50,.27,.3)),(PULL-.1,V3(.40,.28,.3)),(PULL+.42,V3(0,.16,0)),(TING,V3(0,.16,0)),(TING+.12,V3(0,.34,0)),(DROP,V3(0,.30,0)),(TEND,V3(0,.10,0)))
    f=camera(e,g,math.radians(58),shk(t,(CUT+.02,30,8),(CATCH,60,8),(TING,14,8),(DROP,40,6))+rum(t-TEND,9*io(seg(t,DROP,TEND))),roll=keys(t,(CUT,.12),(CATCH,-.05),(PULL,-.04),(PULL+.4,0),(DROP,0),(TEND,-.13)))
    return o,f,dict(hw=2.9,spark=t>DROP+.1,fx=[(CATCH,ap(np.eye(4),ypos(t,p))+V3(0,-.0,-.3),.30),(CUT+.05,V3(.74,-.45,.2),.26)],calm=t<DROP,rays=1)
def shot(t):
    _tn[0]=0
    return shotF(t) if t<WIDE else shotM(t) if t<CUT else shotG(t)
# ---------------- the wall ----------------
_c={};PU=110;TH,TW=8*PU,6*PU
def tile():
    m=Image.new('L',(TW,TH),200);d=ImageDraw.Draw(m);g=np.random.default_rng(3);col=Image.new('RGBA',(TW,TH),(0,0,0,0));k=ImageDraw.Draw(col);X=lambda x:int((x+3)*PU)
    for j in range(4):
        y=j*2*PU;d.rectangle((0,y,TW,y+16),fill=96);d.rectangle((0,y+16,TW,y+26),fill=240)
        for i in range(12): x=int((i+.5)*TW/12);d.ellipse((x-9,y+38,x+9,y+56),fill=112)
        for i in range(5): x=X(-3+i*1.2+(j%2)*.6);d.rectangle((x-4,y+16,x+4,y+2*PU),fill=150)
    for _ in range(26): x,y=g.integers(0,TW),g.integers(0,TH);r=g.integers(8,46);d.ellipse((x-r,y-r//2,x+r,y+r//2),fill=int(g.choice([178,216])))
    for q in(-1,1):
        x=X(q*1.95);d.rectangle((x-30,0,x+30,TH),fill=70);d.rectangle((x-20,0,x+4,TH),fill=236);d.rectangle((x+4,0,x+20,TH),fill=170)
        for j in range(16): d.rectangle((x-44,j*PU//2,x+44,j*PU//2+14),fill=60)
    for q,yy in((-.9,1.0),(.9,5.0)):   # lamps in cages
        x,y=X(q),int(yy*PU);k.rounded_rectangle((x-40,y-64,x+40,y+64),30,fill=(60,20,50,255));k.rounded_rectangle((x-28,y-52,x+28,y+52),24,fill=(255,250,200,255));k.line((x,y-60,x,y+60),fill=(60,20,50,255),width=7)
    for j in range(2):   # arrows down
        x,y=X(0),int((2.6+4*j)*PU)
        for a in range(2): yy=y+a*80;k.line((x-75,yy-40,x,yy+30,x+75,yy-40),fill=(255,255,255,150),width=26,joint='curve')
    a=np.asarray(col,np.float32);return np.dstack([np.asarray(m,np.float32)/200.]),a
STOPS=[(0,(255,204,40)),(16,(255,186,34)),(110,(255,112,26)),(700,(236,40,40)),(2200,(176,20,84)),(11000,(74,20,120))]
def tone(d):
    for (a,x),(b,y) in zip(STOPS,STOPS[1:]):
        if d<=b: u=(math.log(d+4)-math.log(a+4))/(math.log(b+4)-math.log(a+4));return np.array(x)*(1-u)+np.array(y,float)*u
    return np.array(STOPS[-1][1],float)
def wall(H,W,t,f,x):
    if 'tile' not in _c: _c['tile']=tile();Y,X=np.mgrid[0:H,0:W].astype(np.float32);_c['yx']=(Y,X)
    m,k=_c['tile'];v=vel(t);n=int(min(abs(v)/FPS*.75*PU,TH*.55))|1
    if n>2:
        pad=n//2+1;b=lambda q:cv2.blur(np.concatenate([q[-pad:],q,q[:pad]]),(1,n))[pad:-pad]
        kk=k.copy();kk[...,:3]*=k[...,3:]/255;m=b(m);kk=b(kk);kk[...,:3]/=np.maximum(kk[...,3:]/255,1e-3)
    else: kk=k
    Y,X=_c['yx'];Z=3.4;e=np.array(f.cam[:]);fw=np.array(f.f[:]);L=(e[2]+Z)/max(.2,-fw[2]);c=e+fw*L;sc=L/f.focal;r=np.array(f.r[:]);u=np.array(f.u[:]);dx,dy=X-f.cx,-(Y-f.cy)
    wx=(c[0]+(dx*r[0]+dy*u[0])*sc);wy=(c[1]+(dx*r[1]+dy*u[1])*sc);hw=x['hw'];big=2.0 if hw>5 else 1.
    mx=((wx/big+3)*PU).astype(np.float32);my=np.mod((S(t)-wy)/big*PU,TH).astype(np.float32)
    mm=np.pad(m[...,0] if m.ndim==3 else m,((0,2),(0,0)),'wrap');kp=np.pad(kk,((0,2),(0,0),(0,0)),'wrap');M=cv2.remap(mm,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)[...,None];K=cv2.remap(kp.astype(np.float32),mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
    co=tone(depth(t));ed=np.clip(1-(np.abs(wx)/(hw+.6))**3.2*.75,0.10,1)[...,None];M=1+(M-1)*(.62 if not x.get('calm') else .5)
    im=co*M*ed+(1-ed)*np.array([34,4,40.])*.6;a=K[...,3:]/255*np.clip(ed*1.2,0,1)*(.9 if not x.get('rays') else .5);im=im*(1-a)+K[...,:3]*a
    # light round the lift
    q=np.hypot((dx/W),(dy/H)*1.5)[...,None];im=im*(1.10+.28*c01((60-depth(t))/50)-.42*np.clip(q/.75,0,1))+np.array([255,232,130.])*np.clip(1-q/.62,0,1)**2*(.34 if not x.get('cave') else .16)
    cv=x.get('cave',0)
    if cv:
        lp=proj(f,x['lure'])[0];q=np.hypot(X-lp[0],Y-lp[1])[...,None]/W;im=im*(1-.25*cv)+np.array([60,230,255.])*np.exp(-(q/.24)**1.3)*.75*cv
    return im
def streaks(im,t,v,H,W,roll,front=0):
    if abs(v)<20: return im
    g=np.random.default_rng(int(round((t%TEND)*FPS))*2+front);ov=np.zeros((H,W),np.uint8);n=26 if not front else 7;al=min(1,(abs(v)-18)/14)
    for _ in range(n):
        x=g.random();x=(x*.20 if g.random()<.5 else 1-x*.20) if front else x;y=g.random()*1.3-.15;l=g.uniform(.10,.34)*min(1.4,abs(v)/34);w=W*g.uniform(.002,.007)*(1.6 if front else 1);p=np.array([x*W,y*H]);d=np.array([math.sin(roll),math.cos(roll)])*l*H/2;q=np.array([d[1],-d[0]]);q=q/np.linalg.norm(q)*w;cv2.fillConvexPoly(ov,np.int32(np.array([p-d,p+q,p+d,p-q])*16),255,cv2.LINE_AA,4)
    a=(ov/255.)[...,None]*(.62 if not front else .42)*al;return im*(1-a)+np.array([255,252,226.])*a
def sparks(im,t,f,H,W,v):   # the rim grinds along the rails
    g=np.random.default_rng(int(round((t%TEND)*FPS))+500);sg=1 if v>0 else -1
    for q in(-1,1):
        p,sc=proj(f,V3(q*1.60,-.1*sg,.1))
        for i in range(15):
            a=g.uniform(-.55,.55)+(-pi/2 if sg>0 else pi/2)+q*.25;r0=g.uniform(0,1.5)*sc;l=g.uniform(.12,.5)*sc;b=p+r0*np.array([math.cos(a),math.sin(a)]);e=b+l*np.array([math.cos(a),math.sin(a)]);cv2.line(im,tuple(int(z*16) for z in b),tuple(int(z*16) for z in e),(255,246,190) if i%3 else (255,170,40),max(1,int(W*g.uniform(.003,.008))),cv2.LINE_AA,4)
        if g.random()<.8: bang(im,p,sc*g.uniform(.20,.36),0,int(t*30)+q)
    return im
def bang(im,p,r,a,seed=0,col=((255,255,255),(255,232,90),(255,120,40))):
    k=[1.0,1.18,1.02,.62][min(3,int(a*30))];g=np.random.default_rng(abs(seed)+int(a*30))
    for sc,c in((1.22,(70,16,48)),(1.12,col[2]),(.86,col[1]),(.52,col[0])):
        n=12;P=[(p[0]+math.cos(i*pi/n)*r*k*sc*(1. if i%2==0 else .54)*g.uniform(.84,1.16),p[1]+math.sin(i*pi/n)*r*k*sc*(1. if i%2==0 else .54)*g.uniform(.84,1.16)) for i in range(2*n)];cv2.fillPoly(im,[np.int32(np.clip(np.array(P),-3e4,3e4)*16)],c,cv2.LINE_AA,4)
def grid(H,W):
    if 'g' not in _c: Y,X=np.mgrid[0:H,0:W].astype(np.float32);_c['g']=(Y/H,X/W)
    return _c['g']
def base(t):
    o,f,x=shot(t);H,W=s.GH,s.GW;v=vel(t);bg=wall(H,W,t,f,x);roll=math.atan2(-f.r[1],f.r[0]);bg=streaks(bg,t,v,H,W,-roll)
    im,he=s.render(f,o);h=he.astype(np.float32)[...,None]/255;a=im.astype(np.float32);a=np.where((h>0)&(h<1),cv2.erode(im,np.ones((3,3),np.uint8)).astype(np.float32),a);im=bg*(1-h)+a*h
    d=depth(t);red=c01((math.log(d+4)-math.log(60))/3) if t<STOP or t>UP0 else .45
    if t<CUT: im=im*(1-red*np.array([.0,.16,.10]))*(1+.04*red)
    if x.get('cave'):
        lp=proj(f,x['lure'])[0];Y,X=_c['yx'];q=np.hypot(X-lp[0],Y-lp[1])[...,None]/W;im=im*(1-.10*x['cave'])+np.array([40,190,230.])*np.exp(-(q/.20)**1.4)*.50*x['cave']
    im*=x.get('flick',1.)
    dk=x.get('dark',0)
    if dk>0:
        im=im*(1-.955*dk)+np.array([16,2,26.])*dk
        if x.get('eyes') and dk>.5:   # only eyes: his, and then somebody else's
            fl=[q for q in o if (q['emis']==0 and q['flags']&NOSHADOW and not(q['flags']&NOINK) and q['mesh']==md.ID['ball']) or (q['mesh']==md.ID['ball'] and q['flags']&FLAT)]
            fl=[q for q in fl if not(abs(q['col'][0]-.55)<.01)]
            if fl:
                fl=[q.copy() for q in fl]
                for q in fl: q['flags']=int(q['flags'])|FLAT|NOINK
                e,hh=s.render(f,fl);hh=hh.astype(np.float32)[...,None]/255;im=im*(1-hh)+e*hh
    im=np.ascontiguousarray(np.clip(im,0,255).astype(np.uint8))
    if x.get('spark') and abs(v)>20: sparks(im,t,f,H,W,v)
    for i,(hh,P,r) in enumerate(x.get('fx',[])):
        a=t-hh
        if -1e-6<=a<.13: q,sc=proj(f,P);bang(im,q,min(r*sc*.8,W*.42),a,i*7)
    im=streaks(im.astype(np.float32),t,v,H,W,-roll,1);return np.clip(im,0,255).astype(np.uint8)
Wt=(255,255,255);Yl=(255,232,70);Rd=(255,112,96);Cy=(130,240,255)
def text(tx,sz,co):
    if (tx,sz,co) not in _c:
        if len(_c)>160:
            for k in [k for k in _c if isinstance(k,tuple)]: del _c[k]
        im=Image.new('RGBA',(1300,420),(0,0,0,0));ImageDraw.Draw(im).text((650,210),tx,font=ImageFont.truetype(md.FONT,sz),anchor='mm',fill=co,stroke_width=max(9,sz//8),stroke_fill=(44,10,50,255));_c[tx,sz,co]=np.asarray(im).astype(np.float32)
    return _c[tx,sz,co]
def put(im,tx,sz,co,yy,k=1.,rot=0,al=1.):
    H,W=im.shape[:2];k=k*W/1080;M_=cv2.getRotationMatrix2D((650,210),-rot,k);M_[:,2]+=np.array([W*.5-650,H*yy-210]);q=cv2.warpAffine(text(tx,sz,co),M_,(W,H),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR);h=int(H*.30);A=q[:h,:,3:]/255*al;im=im.copy();im[:h]=(im[:h]*(1-A)+q[:h,:,:3]*A).astype(np.uint8);return im
def num(d):
    d=int(round(d))
    if d>=1000: d=d//10*10
    return f'{d:,} M'
def hud(im,t):
    tx=num(depth(t));up=UP0<t<CUT+.2;co=Yl if t<OUT else Rd if t<WIDE else Cy if t<STOP+.9 else Yl;al=1-bump(t,OUT-.05,ON,.05)*.0
    k=1+.16*osc(t-STOP,28,6)+.22*math.exp(-max(0,t-CUT-.18)*9)*(t>CUT+.18)*(t<DROP)+(.03*math.sin(t*60) if abs(vel(t))>25 else 0)
    if CUT+.9<t<DROP: al=1-io(seg(t,PULL-.35,PULL-.15))
    if t>=DROP: al=seg(t,DROP,DROP+.1)
    if al<=0: return im
    im=put(im,'DEPTH',74,Wt,.062,1,0,al);return put(im,tx,172 if len(tx)<8 else 150,co,.128,k,0,al)
ZH=[(CL1,.10),(CL2,.12),(ON,.20),(STOP,.16),(SNAP+.05,.16),(SNAP+.40,.10),(SPIT+.02,.10),(CATCH,.12),(DROP,.05)]
SWN=[(CL1-.12,CL1+.02),(CL2-.12,CL2+.02),(SNAP-.02,SNAP+.06),(CUT,CUT+.25),(GONE-.1,GONE+.1),(CLAP-.2,CLAP+.12)]
def final(t):
    if any(a<t<b for a,b in SWN): im=np.mean([base(t+j/FPS*.17) for j in(-1,0,1)],0,dtype=np.float32).astype(np.uint8)
    else: im=base(t)
    H,W=im.shape[:2];z=1.
    for h,am in ZH:
        a=t-h
        if 0<=a<.5: z=max(z,1+am*math.exp(-a*11))
    if any(-1e-6<=t-h<.032 for h in(ON,STOP,CATCH)): im=cv2.addWeighted(im,.45,np.full_like(im,255),.55,0)
    if z>1.002: im=cv2.warpAffine(im,np.float32([[z,0,W*.5*(1-z)],[0,z,H*.5*(1-z)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    if 'v' not in _c: Y,X=grid(H,W);_c['v']=(1-.22*np.clip(np.hypot((X-.5)*1.1,Y-.5)/.72,0,1)**2.6)[...,None].astype(np.float32)
    im=(im*_c['v']).astype(np.uint8);return hud(im,t)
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
