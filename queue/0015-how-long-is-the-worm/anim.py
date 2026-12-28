"""A duck pulls a worm. Follow the worm down to its other end: a mole's lamp, a train, bones, a dragon, and somebody on the other side who is pulling too."""
import sys,math,subprocess,numpy as np,cv2,ctypes as ct
import models as md,ground as gd
from PIL import Image,ImageDraw,ImageFont
import scene as s
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,norm
from ground import wx,MOLE,TRAIN,DINO,DRAG
FPS=30;TEND=16.8;NF=504;pi=math.pi;FOV=.30
c01=lambda x:min(1.,max(0.,x)); seg=lambda t,a,b:c01((t-a)/(b-a)); io=lambda x:x*x*(3-2*x); eo=lambda x:1-(1-x)**3; ei=lambda x:x**3; mix=lambda a,b,u:a+(b-a)*u
back=lambda x:1+2.70158*(x-1)**3+1.70158*(x-1)**2
def keys(t,*k):
    if t<=k[0][0]: return k[0][1]
    for (a,x),(b,y) in zip(k,k[1:]):
        if t<=b: return x+(y-x)*io((t-a)/(b-a))
    return k[-1][1]
win=lambda t,a,b,d=.1:min(seg(t,a,a+d),1-seg(t,b-d,b))
V4=lambda *a:np.r_[np.array(a,float),1.]
# --- the clock ---
Y1,Y2,PEEK,FALL=.50,1.12,1.62,2.02
M0,YM,W1=2.40,3.02,3.92
TR,HIT,SLING,W2=4.22,4.52,5.02,5.72
D0,YD,CRASH,W3=6.02,6.42,7.02,7.72
G0,YG,WAKE,INHA,FIRE=8.02,8.50,8.95,9.42,9.80
CORE,U1,DN1,U2,DN2=10.20,11.10,11.85,12.35,12.77
OUT,YA,YB_,BOTH,TURN=13.15,14.05,14.50,14.98,15.62
UP=[Y1,Y2,YM,SLING,YD,CRASH,YG,INHA+.12]   # every pull on the first end
H_=HERO|NOFOG;HN=H_|CAST;HG=H_|NOSHADOW
RN=np.random.default_rng(7).random((60,64,6))
xf=lambda G,o:[_m(G,i) for i in o]
def _m(G,i): i=i.copy();m=np.eye(4);m[:3]=i['m'].reshape(3,4);i['m']=(G@m)[:3].ravel();return i
def pull(t): return sum(.62*eo(seg(t,y,y+.20)) for y in UP)
def twang(t,at,a=.06,f=52,d=6): u=t-at;return a*math.exp(-u*d)*math.sin(u*f) if 0<u<1.2 else 0.
_w=[0]
def worm(P,r,s0,G=None,line=4.):
    i=_w[0];_w[0]+=1;v,t=md.wormmesh(P,r,s0);s.L.set_mesh(md.ID['worm%d'%i],len(v),v.ctypes.data_as(ct.c_void_p),len(t),t.ctypes.data_as(ct.c_void_p));return I('worm%d'%i,T() if G is None else G,shade=(.80,.60,.74),line=line,flags=HN,rim=.35,spec=.25)
def smooth(P,n,k=2):   # a round curve through a rough one, points at equal steps
    P=np.asarray(P,float)
    for _ in range(k): Q=np.empty((2*len(P)-2,3));Q[0::2]=.75*P[:-1]+.25*P[1:];Q[1::2]=.25*P[:-1]+.75*P[1:];P=np.concatenate([P[:1],Q,P[-1:]])
    L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))];u=np.linspace(0,L[-1],n);return np.stack([np.interp(u,L,P[:,i]) for i in range(3)],1),u
def duck_eyes(t): return 0
# --- the duck, hole at x=0
DX=-.86
def heave(t,y,a=.26,b=.22):   # crouch to the hole, then throw himself back
    pre=win(t,y-a,y+.03,.12) if t<y+.05 else 0;return io(seg(t,y-a,y-.05))*(1-eo(seg(t,y,y+.14))),eo(seg(t,y,y+.14))*(1-io(seg(t,y+.22,y+.22+b)))
def dpose(t,ys,peek=False):
    p=dict(s.P0);p.update(x=DX,z=0,yaw=1.12,open=.13,hy=.10,gx=.012,gy=-.020,ps=1.02);tr=math.sin(2*pi*t*133/TEND)
    c=h=0
    for y in ys: a,b=heave(t,y);c=max(c,a);h=max(h,b)
    p['lean']=-.30+.50*c-.15*h+.012*tr;p['hp']=.06+.34*c-.02*h;p['sq']=1-.13*c+.12*h;p['wing']=.42+.30*tr*.5+.9*h-.2*c;p['hop']=.10*h;p['x']=DX+.10*c-.12*h;p['blink']=.0+.62*min(1,h*1.6);p['wx']=.15*tr
    if peek:
        u=io(seg(t,PEEK,PEEK+.22));p['lean']=mix(p['lean'],.10,u);p['hp']=mix(p['hp'],.52,u);p['ps']=mix(p['ps'],.72,u);p['gy']=mix(p['gy'],-.026,u);p['wing']=mix(p['wing'],.12,u);p['sq']=mix(p['sq'],1.03,u);p['x']=mix(p['x'],DX+.04,u);p['blink']=max(p['blink'],win(t,PEEK+.14,PEEK+.24,.04))
    return p
def beak(p):
    q=p['sq'];x=1/math.sqrt(q);A=T(p['x'],p['hop'],p['z'])@R(roty(p['yaw']))@T(0,.12,0)@R(rotx(p['lean'])@rotz(p['tilt']))@T(0,-.12,0)@Sc(x,q,x)@T(0,s.NY,s.NZ)@R(roty(p['hy'])@rotx(p['hp'])@rotz(p['hr']))@T(0,-s.NY,-s.NZ);return A
WR=.098
def upper(p,L,t,tail_floor=0.):   # from the loose end, through the beak, to the hole
    A=beak(p);B=(A@V4(0,.690,.435))[:3];side=(A@V4(1,.69,.435))[:3]-B;s1=norm(side)*(1 if side[2]>0 else -1);sw=.05*math.sin(t*9)*0
    E=B+s1*.16+np.array([.0,-.05,0]);out=[]
    if L<.9: out=[E+np.array([-.02+sw,-.28*L/.4,.04]),E+np.array([-.05,-.13*L/.4,.03]),E]
    else:
        fl=[E+np.array([.08,-.16,.08]),np.array([E[0]+.13,.30,.50]),np.array([E[0]+.12,.10,.62])]
        for i in range(16):
            u=i/15.*(L-.9);fl.append(np.array([E[0]-.10-u*.75,.095,.74+.10*math.sin(u*7.5)]))
        out=fl[::-1]+[E]
    return out+[B,B+(np.array([0,.16,0])-B)*.12,B*.35+np.array([-.02,.16,0])*.65,np.array([-.012,.10,0]),np.array([0,-.12,0])]
def kink(t):   # how far the train pushes the worm sideways
    if t<HIT: return 0
    if t<SLING: return 1.02*eo(seg(t,HIT,SLING-.06))+.02*math.sin(t*70)
    return 1.02*(1-ei(seg(t,SLING,SLING+.07)))+(twang(t,SLING+.07,.30,38,4.6) if t>SLING+.07 else 0)
def column(t,y0,y1):
    n=int((y0-y1)/.032);y=np.linspace(y0,y1,n);x=wx(y);z=np.zeros(n);k=kink(t)
    if abs(k)>1e-3: c=TRAIN+.02;x=x+k*np.clip(1-np.abs(y-c)/(.88 if k>0 else 1.),0,1)**(.9 if k>.2 else 1.3)
    for q,c,h in((YM,MOLE,1.),(YD,DINO,1.2),(CRASH,DINO,1.2),(YG,DRAG,1.4)): a=twang(t,q,.055,58,7);x=x+a*np.cos((y-c)/h*pi/2)*(np.abs(y-c)<h)
    if y0>DINO+.5>y1 or y0>DINO-.9>y1: u=(y-DINO)-.33*rise(t);z=np.where(np.abs(y-DINO)<1.6,-.30+.62*np.array([io(c01((.42-q)/.22)) for q in u]),0)
    return np.stack([x,y,z],1),y-pull(t)
# --- the mole and his lamp
def mole(t):
    fx,fy=-.36,MOLE-.90;b=dict(line=4.2,flags=HN,rim=.3);u=t-YM;j=(.10*math.exp(-u*7)*abs(math.sin(u*16)) if u>.05 else 0);br=1+.012*math.sin(t*6);G=T(fx,fy,0)@R(roty(.42));o=[I('chair',G@Sc(.95),shade=(.62,.68,.86),line=4.2,flags=HN,rim=.2)]
    B=G@T(0,.20+j,.10)@Sc(1/br,br,1/br);o.append(I('mole',B,shade=(.70,.62,.84),**b))
    lk=.22*io(seg(t,YM+.02,YM+.14));h=B
    for q in(-1,1):
        o.append(I('ball',h@T(q*.093,.800,.262)@Sc(.050),shade=(.9,.9,1),line=2.6,flags=HG,rim=0));o.append(I('ball',h@T(q*.090+.012,.800+lk*.09,.305)@Sc(.022,.026,.012),col=(.1,.08,.12),line=0,flags=HG|NOINK|FLAT))
        o.append(I('bone' if 0 else 'ball',h@T(q*.13,.02,.38)@Sc(.11,.09,.15),col=(1,.66,.67),shade=(.85,.66,.76),line=3.4,flags=HN,rim=.2))
    o.append(I('ball',h@T(0,.70,.415)@Sc(.048,.042,.042),col=(1,.45,.52),shade=(.8,.6,.7),line=2.8,flags=HG,rim=0,spec=.6))
    sip=io(seg(t,M0+.05,M0+.30))*(1-io(seg(t,YM-.12,YM)));hd=h@T(.20,.36+.20*sip,.36-.02*sip)
    o.append(I('mug',hd@T(-.02,-.02,.03)@R(rotz(.25*sip))@Sc(1.15),col=(.98,.42,.38),shade=(.75,.6,.8),line=3.2,flags=HN,rim=.2));o.append(I('mhand',hd@T(.10,.06,.05)@R(rotz(.7))@Sc(.85),shade=(.85,.66,.76),line=3.,flags=HN,rim=.2));o.append(I('mhand',h@T(-.33,.34,.20)@R(rotz(1.2))@Sc(.9),shade=(.85,.66,.76),line=3.,flags=HN,rim=.2))
    return o
def lamp(t):
    y=MOLE-.10+3.4*ei(seg(t,YM,YM+.40))**.72;x=float(wx(y));sq=1-.45*seg(y,MOLE+.62,MOLE+.95);sw=.12*math.sin(t*3.4)*(t<YM);return T(x,y,.12)@R(rotz(sw)@roty(.3))@Sc(1.25*sq,1.25/sq**.5,1.25*sq),x,y
def dark(t): return io(seg(t,YM+.10,YM+.24))
# --- the train
def trainx(t):
    if t<HIT: return mix(-3.6,-.12,((t-TR)/(HIT-TR)))
    if t<SLING: return -.12+kink(t)-.0
    return .90-9.5*ei(seg(t,SLING,SLING+.55))**.62
def train(t):
    x=trainx(t);y=TRAIN-.80;ac=-.10*win(t,HIT,HIT+.25,.08)+.14*win(t,SLING,SLING+.4,.1);wob=.012*math.sin(t*60);G=T(x,y+wob,0)@R(rotz(-ac*.35));ho=1-.07*win(t,HIT,HIT+.22,.07)
    o=[I('train',G@T(0,.05,0)@Sc(ho,1/ho,1),shade=(.70,.62,.86),line=4.4,flags=HN,rim=.25)]
    for i in(-.62,-1.05,-2.3,-2.75,-3.6): o.append(I('wheel',G@T(i,.15,.36)@R(rotz(-x*6)),shade=(.7,.66,.86),line=3.4,flags=HN,rim=0))
    o.append(I('ball',G@T(-.02,.30,.27)@Sc(.055,.085,.085),col=(1,.96,.66),shade=(1,1,1),line=3,flags=HG,emis=.5))
    slam=.16*eo(seg(t,HIT,HIT+.08))*(1-io(seg(t,SLING-.05,SLING+.02)))-.17*eo(seg(t,SLING,SLING+.1));up=t>HIT
    for i in range(4):
        c=[(.55,.80,.45),(1,.72,.36),(.62,.60,.95),(.95,.55,.70)][i];X=-1.14-.78*i+slam;q=G@T(X,.70+.03*math.sin(t*14+i),.40);o.append(I('ball',q@Sc(.165,.175,.07),col=c,shade=(.7,.64,.84),line=3.2,flags=HG,rim=.2))
        for k in(-1,1): e=q@T(.045+k*.052,.055,.066);z=.046 if up else .036;o.append(I('ball',e@Sc(z,z*1.1,.02),line=2.2,flags=HG,rim=0));o.append(I('ball',e@T(.010,0,.02)@Sc(.017),col=(.1,.08,.12),line=0,flags=HG|NOINK|FLAT))
        if up: o.append(I('ball',q@T(.045,-.045,.070)@Sc(.030,.040,.014),col=(.35,.08,.16),line=0,flags=HG|NOINK|FLAT))
    return o
def sparks(t):
    o=[]
    for t0,x0,n,sp in((HIT,-.1,16,2.4),(SLING+.05,-.1,14,2.8)):
        a=t-t0
        if 0<a<.5:
            for i in range(n): r=RN[int(t0*3)%50,i];v=np.array([(r[0]-.4)*sp,.4+r[1]*sp*.8]);q=np.array([x0,TRAIN-.62])+v*a+[0,-3.2*a*a];o.append(I('ball',T(q[0],q[1],.5)@Sc(.034*(1-a/.5)),col=(1,.86,.36),line=0,flags=HG|NOINK|FLAT))
    return o
# --- the bones: they rise with the pull, look round, and fall apart
def rise(t): return back(seg(t,YD,YD+.26))*(1-seg(t,CRASH+.03,CRASH+.1)) if t>YD else 0.
def bones(t):
    r=rise(t);f=t-CRASH-.03;gy=DINO-1.08;o=[];b=dict(shade=(.74,.64,.80),flags=HN,rim=.25);dn=mix(-.62,.10,r)
    clk=.35*abs(math.sin((t-YD)*21))*win(t,YD+.18,CRASH,.08)+.10
    def put(me,x,y,z,rz,sc=1.,i=0,rx=0.,ry=0.,ln=3.6):
        X=np.array([x,DINO+y,z]);
        if f>0:
            q=RN[40,i];X[1]=max(gy+.06+.10*q[1]+(.12 if me=='skull' else 0),X[1]+(1.6*q[0]+.3)*f-7.5*f*f);h=abs(X[1]-(DINO+y));X[0]+=(q[2]-.5)*.55*min(f,.45)/.45;rz=rz+(q[3]-.5)*5*min(f,.38)*(me not in('skull','bjaw'))-(.0 if me!='bjaw' else 0)
        o.append(I(me,T(*X)@R(rotz(rz)@roty(ry)@rotx(rx))@Sc(*(sc if np.ndim(sc) else (sc,)*3)),line=ln,**b))
    # the spine hangs behind the skull
    for i in range(7): a=i/6;put('vert',-.36-.62*a+.10*r*math.sin(a*3),dn+.12-.62*a**1.3*(.4+.6*r)-.1*r*0,-.12,.5+.5*a*r,1.15-.05*i,i)
    for i in range(4): a=.22+.2*i;put('rib',-.40-.62*a,dn-.02-.62*a**1.3*(.4+.6*r),.02,-.25,(.62-.05*i,)*3,8+i)
    fl=math.sin((t-YD)*24)*win(t,YD+.1,CRASH,.1)
    for k,z in((0,.16),(1,-.22)): 
        sh=(-.50+.05*k,dn-.38);a1=2.2+.9*r+.5*fl*(1 if k else -1);put('bone',sh[0],sh[1],z,a1-pi*.0,(.26,.28,.26),13+k);e=(sh[0]-math.sin(a1)*.28,sh[1]+math.cos(a1)*.28);put('bone',e[0],e[1],z+.03,a1+1.7,(.22,.22,.22),15+k)
    for k,z in((0,.10),(1,-.25)): h=(-.86+.06*k,max(dn-.66,-.98));a1=mix(pi/2-.05,pi-.45,min(1,max(0,r)))+.3*fl*(1 if k else -1);put('bone',h[0],h[1],z,a1,(.42,.42,.42),18+k);put('bone',h[0]-math.sin(a1)*.42,h[1]+math.cos(a1)*.42,z,pi+.35,(.36,.36,.36),20+k)
    hx,hy=.36,dn+.30;rz=mix(-.12,.16,r)+.06*fl;ry=-.30*0;put('bjaw',hx-.42,hy-.10,0,rz-clk-.02,.98,22);put('skull',hx,hy,0,rz,1.,23,ln=4.2)
    if r>.4 and f<0:   # two little lights where the eyes were
        c=T(hx,DINO+hy,.02)@R(rotz(rz))@T(-.20,.10,.02);o.append(I('ball',c@Sc(.125,.12,.10),col=(.13,.07,.16),line=0,flags=HG|NOINK|FLAT));o.append(I('ball',c@T(.02+.02*math.sin(t*9),-.0,.12)@Sc(.045),col=(1,.92,.5),line=0,flags=HG|NOINK|FLAT))
    return o
# --- the dragon
def dragon(t):
    b=dict(shade=(.56,.62,.86),line=4.6,flags=HN,rim=.45);br=math.sin((t-G0)*4.6)*(1-seg(t,YG,YG+.1));wk=io(seg(t,WAKE,WAKE+.10));inh=io(seg(t,INHA,INHA+.26));fi=eo(seg(t,FIRE,FIRE+.10));tk=win(t,YG,WAKE,.08)
    G=T(-.62+.10*wk-.10*inh+.14*fi,DRAG-.42+.02*br+.16*wk+.10*inh-.05*fi,-.15)@R(roty(mix(1.02,.62,wk)-.30*fi)@rotx(.10-.10*wk-.30*inh+.36*fi)@rotz(.02+.05*tk*math.sin(t*45)))@Sc(.98)
    q=1+.03*inh;op=.02+.05*wk+.22*inh+.42*fi;o=[I('dneck',G@T(0,0,0),**b),I('dhead',G@Sc(q),**b),I('dhorn',G,shade=(.80,.66,.70),line=4,flags=HN,rim=.2),I('dear',G@R(rotz(0)),shade=(.80,.60,.70),line=4,flags=HN,rim=.2),I('dteu',G@T(0,.02,0),shade=(.8,.8,.95),line=2.6,flags=HG,rim=0)]
    J=G@R(rotx(op));o+=[I('djaw',J,**b),I('dtel',J,shade=(.8,.8,.95),line=2.6,flags=HG,rim=0)]
    if op>.12: o.append(I('ball',G@R(rotx(op*.5))@T(0,-.03,.50)@Sc(.27,.30*op,.42),col=(.55,.08,.18),shade=(.8,.7,.8),line=0,flags=HG|NOINK,rim=0))
    for k in(-1,1):
        e=G@T(k*.262,.36,.33)@R(roty(k*.62)@rotx(-.20));o.append(I('ball',e@Sc(.145,.155,.10),col=(1,.90,.30),shade=(.92,.76,.60),line=3.8,flags=HG,rim=0))
        o.append(I('ball',e@T(.02,-.03,.082)@Sc(mix(.03,.055,1-wk)*.9,.105,.03),col=(.12,.06,.12),line=0,flags=HG|NOINK|FLAT));o.append(I('ball',e@T(-.03,.05,.102)@Sc(.024),line=0,flags=HG|NOINK|FLAT))
        up=mix(-.06,-1.05,wk)+.42*inh*.8;o.append(I('lid',e@R(rotx(up+pi*.0))@R(rotx(pi*.5+.55))@Sc(.158,.158,.158),shade=(.56,.62,.86),line=3.4,flags=HG,rim=.2)) if t<WAKE+.10 or inh>0 else None
    if t<YG+.16:   # sleep bubble
        z=(.17+.07*br)*(1 if t<YG+.10 else 1.35);n=G@T(.17,.23,1.20);o.append(I('ball',n@T(.05,z*.35,z*.75)@Sc(z),col=(.66,.90,1),shade=(.84,.9,1),line=3.4,flags=HG,rim=.9,spec=.9))
    if WAKE<t<FIRE:
        for i in range(8):
            a=((t-WAKE)*1.9+RN[3,i,0])%1;n=G@T((-1)**i*.17,.32+.45*a,1.16+.3*a);o.append(I('puff',n@R(roty(i))@Sc(.10*math.sin(pi*a)+.01),(1,1,1),(.8,.76,.9),2.2,HG,rim=0))
    return o,G
def fire(t,G):
    o=[];a=t-FIRE
    if a<0: return o
    for i in range(54):
        r=RN[5+i%6,i];t0=.34*r[0];u=(a-t0)/.24
        if 0<u<1.4: 
            b=(G@V4(0,.0,1.05))[:3];q=b+np.array([(.55+.9*(r[1]-.5)*2.2)*u,(.1+(r[2]-.5)*4.6*u)*u,.5+2.2*u]);z=(.12+1.05*u)*(.7+.6*r[3]);c=((1,.93,.55),(1,.72,.22),(1,.44,.16))[i%3];o.append(I('puff',T(*q)@R(roty(r[4]*6+a*4))@Sc(z),c,(1,.70,.55),3.,HG,rim=0,emis=.4))
    return o
# --- the two worms, holding on to each other in the middle of the planet
def knot(t):   # how far the knot is dragged up (+) or down (-)
    k=0
    for y,g in((U1,.30),(DN1,-.34),(U2,.28),(DN2,-.30),(YA,.30),(YB_,-.34)): u=t-y;k+=g*eo(seg(t,y,y+.12))*(1-io(seg(t,y+.26,y+.50)))
    return k+(.03*math.sin(t*70)*win(t,BOTH,TURN,.1))
def stretch(t): return 1+.10*sum(eo(seg(t,y,y+.1))*(1-io(seg(t,y+.2,y+.45))) for y in(U1,DN1,U2,DN2,YA,YB_))+.20*io(seg(t,BOTH,BOTH+.25))*(1-io(seg(t,TURN+.05,TURN+.35)))
def half(t,Rp,top,sgn,sh,dx,G,k):   # one worm: from the surface to its face. local frame: hole at 0, planet centre at (0,-Rp)
    st=stretch(t);kk=k*sgn;ph=pi/2;w=5.2;rho=.112;yy=np.linspace(.52,-.40,40)*st**.6;H=np.stack([rho*np.sin(w*yy/st**.6*1.35+ph),yy,rho*np.cos(w*yy/st**.6*1.35+ph)],1)
    q=.018*math.sin(t*31+sgn);end=[[-.06,-.52*st**.6,.10],[-.26,-.60,.16],[-.45,-.47,.20],[-.52+q,-.28,.22]];C=np.concatenate([H,np.array(end)]);C[:,1]+=kk;C=C+np.array([0,-Rp,0])
    P=list(top)+[np.array([.012*math.sin(8*v)*0,v,0]) for v in np.linspace(-.25,-Rp+.95+kk,8)]+[c for c in C];P,u=smooth(P,int(60+min(Rp,8)*34));i=np.argmin(np.abs(P[:,1])+9*(np.arange(len(P))<8));o=[worm(P,WR/st**.5,-(u-u[-1])*1.0+sh,G)]
    hm=T(-.53+q,-Rp-.16+kk,.24)
    return o,G@hm
def face(M,t,sgn,Gs):   # always upright on the screen: Gs undoes the turn of the frame
    m=np.eye(4);m[:3,3]=M[:3,3];h=m@Gs@R(rotz(.10*sgn*0)@roty(.22*sgn));hurt=max([win(t,y,y+.32,.05) for y in(U1,DN1,U2,DN2,YA,YB_)]+[win(t,BOTH,TURN+.2,.06)]);o=[I('whead',h@Sc(1.12),shade=(.80,.60,.74),line=4.,flags=HN,rim=.35,spec=.2)]
    for k in(-1,1):
        e=h@T(k*.078,.075,.150);o.append(I('ball',e@Sc(.070,.078*(1-.0*hurt),.040),shade=(.88,.88,1),line=2.8,flags=HG,rim=0))
        if hurt<.5: o.append(I('ball',e@T(.022*sgn+.006*math.sin(t*30),-.004,.032)@Sc(.026),col=(.1,.08,.12),line=0,flags=HG|NOINK|FLAT))
        else: o.append(I('ball',e@Sc(.074,.082,.044),col=(1,.60,.64),shade=(.82,.62,.74),line=2.8,flags=HG,rim=0));o.append(I('bar',e@T(-k*.045,.0,.046)@R(rotz(-pi/2*k+.35*k))@Sc(.011,.085,.011),col=(.2,.08,.14),line=0,flags=HG|NOINK|FLAT));o.append(I('bar',e@T(-k*.045,-.0,.046)@R(rotz(-pi/2*k-.35*k))@Sc(.011,.085,.011),col=(.2,.08,.14),line=0,flags=HG|NOINK|FLAT))
    o.append(I('ball',h@T(.0,-.068,.176)@R(rotx(.2))@Sc(.050+.02*hurt,.022+.035*hurt,.018),col=(.46,.08,.18),line=2,flags=HG,rim=0))
    for i in range(3): u=(t*1.6+i*.33+.2*sgn)%1;a=(.9 if i%2 else -.9)+(i-1)*.3;o.append(I('ball',h@T(math.sin(a)*(.21+.16*u),.12+.14*math.cos(a)+.10*u-.2*u*u,.08)@Sc(.024,.036,.02),col=(.5,.84,1),shade=(.8,.9,1),line=1.8,flags=HG,rim=0,spec=.4))
    return o
# --- cameras
CX0,CY0,WW0=-.40,-.08,2.44
def cam_col(t):
    if t>TEND-2: return CX0,CY0,WW0
    y=keys(t,(0,CY0),(FALL,CY0-.03),(M0,MOLE+.02),(W1,MOLE-.06),(TR,TRAIN),(W2,TRAIN),(D0,DINO+.02),(W3,DINO-.02),(G0,DRAG+.02),(FIRE,DRAG-.03),(CORE,DRAG-.1));x=keys(t,(PEEK,CX0),(M0,.0),(W1,.0),(TR,.0),(W2,.0),(D0,.0),(W3,.0),(G0,-.08))
    w=keys(t,(FALL,WW0),(FALL+.2,2.9),(M0,2.42),(W1-.05,2.34),(W1+.15,2.9),(TR,2.75),(W2,2.68),(W2+.15,2.9),(D0,2.62),(W3-.05,2.52),(W3+.15,3.),(G0,2.72),(YG,2.62),(WAKE,2.52),(FIRE,2.24),(CORE,2.9))
    for y0 in(Y1,Y2): w*=1-.035*win(t,y0,y0+.32,.07)
    return x,y,w
SHK=[(Y1,8),(Y2,11),(YM,9),(HIT,20),(SLING,13),(YD,10),(CRASH+.36,16),(YG,7),(WAKE,14),(FIRE,24),(U1,12),(DN1,20),(U2,12),(DN2,14),(YA,12),(YB_,14),(BOTH+.06,18)]
def shake(t):
    x=y=0
    for h,a in SHK:
        q=t-h
        if 0<=q<.45: e=a*math.exp(-q*11);x+=e*math.sin(q*88);y+=e*math.cos(q*80)
    if t>TURN+.3: k=1-seg(t,TURN+.3,TURN+.6);x*=k;y*=k
    return x,y
RP=1.95;K0=.85
def setcam(x,y,ww,roll,sh):
    D=ww*16/9/2/math.tan(FOV/2);f=s.cam_frame([x,y,0],D,0,0,FOV,46,t=0,roll=roll,ext=3.4,shake=sh);r=np.array(f.r[:]);u=np.array(f.u[:]);b=-np.array(f.f[:]);f.L[:]=norm(-.42*r+.72*u+.60*b);f.R=1e-4;f.fogc[:]=(0,0,0);return f,r,u
def comp(f,ins,bg,px,under):   # cast over the painting, with its shadow on the wall
    im,he=s.render(f,ins);sky,_=s.render(f,[]);a=he.astype(np.float32)[...,None]/255;fg=im.astype(np.float32)-sky*(1-a);W=s.GW;H=s.GH
    sm=cv2.resize(he,(W//4,H//4),interpolation=cv2.INTER_AREA);d=px/360*W/1080*1.;dx,dy=.050*px/4,.060*px/4;sd=cv2.GaussianBlur(cv2.warpAffine(sm,np.float32([[1,0,dx],[0,1,dy]]),(W//4,H//4)),(0,0),max(.6,.014*px/4));sd=cv2.resize(sd,(W,H))[...,None].astype(np.float32)/255*under
    bg=bg*(1-sd*np.array([.46,.50,.36],np.float32));return fg+bg*(1-a),he
_tex=[None]
def wall(x,y,ww,roll,sh,W,H):
    if _tex[0] is None: _tex[0]=gd.build()
    k=ww/W*gd.PX;c,q=math.cos(roll),math.sin(roll);ax=k*c;ay=k*q   # screen x -> world (c,q), screen y -> world -(−q,c)
    M_=np.float32([[ax,k*q,0],[-ay,k*c,0]]);M_[:,2]=[(x-gd.X0)*gd.PX-M_[0]@np.array([W/2+sh[0]*W/1080,H/2+sh[1]*W/1080,0]),(gd.YT-y)*gd.PX-M_[1]@np.array([W/2+sh[0]*W/1080,H/2+sh[1]*W/1080,0])]
    t=_tex[0];return cv2.warpAffine(t,M_,(W,H),flags=(cv2.INTER_AREA if 0 else cv2.INTER_LINEAR)|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
def dust(t,y0,n=10,x0=0.,yb=.05):
    o=[];a=(t-y0)/.45
    if 0<a<1:
        for i in range(n): r=RN[int(y0*7)%30,i];an=(i/n-.5)*2.6;z=.085*(.6+.8*r[0])*math.sin(pi*min(1,a*1.05))**.6;o.append(I('puff',T(x0+math.sin(an)*(.12+.42*eo(a)*(.6+.6*r[1])),yb+.30*eo(a)*math.cos(an)*(.5+r[2])-.15*a*a,.15+.2*r[3])@R(roty(r[4]*6))@Sc(z),(.80,.58,.44),(.78,.68,.78),2.4,HG,rim=0))
    return o
def mound(): return [I('puff',T(x,y,z)@R(roty(a))@Sc(k),(.66,.44,.34),(.72,.62,.74),3.,HG,rim=0) for x,y,z,a,k in((-.25,.03,.12,0,.10),(.24,.04,.14,2,.12),(-.17,.02,.26,1,.075),(.15,.02,.27,3,.08),(.37,.02,.10,4,.065))]
def tufts(Rp=1e9):
    C=lambda x,z:T(0,-Rp,0)@R(rotz(-x/Rp))@T(0,Rp,z)
    return [I(('tuft','tuft2')[i%2],C(x,z)@R(roty(i))@Sc(k),(1,1,1),(.66,.80,.72),0,HG|NOINK,rim=0) for i,(x,z,k) in enumerate(((-1.62,.1,.17),(-1.38,-.2,.13),(-1.12,.3,.11),(-.42,-.25,.13),(.55,.1,.16),(.80,-.2,.20),(.98,.2,.13),(1.3,0,.2),(-2.,0,.2)))]+[I('daisy',C(x,z)@R(roty(i))@Sc(k),c,(.66,.80,.72),0,HG|NOINK,rim=0) for i,(x,z,k,c) in enumerate(((.68,.1,.20,(1,1,1)),(-1.50,.15,.18,(1,.86,.95)),(.88,.1,.15,(1,.98,.72))))]
def surface(t,p,L):   # frame of the first shot, also the last
    return s.duck(p)+mound()+tufts()
def solve(t0):
    """returns image, mask and camera speed data"""
    t=t0;_w[0]=0;W,H=s.GW,s.GH;sh=shake(t)
    if t<CORE:
        x,y,ww=cam_col(t);px=W/ww;f,_,_=setcam(x,y,ww,0,sh);top=y+ww*.95+.3;bot=y-ww*.95-.3;ins=[]
        if top>-1:
            p=dpose(t,(Y1,Y2),True);L=.34+(2.6)*(eo(seg(t,Y1,Y1+.2))*.45+eo(seg(t,Y2,Y2+.2))*.55) if t>=Y1 else .34
            if .34<L<.92: L=.92
            U=upper(p,L,t);P,u=smooth(U,90 if L<.9 else 150);C,sC=column(t,-.14,bot);j=u-u[-1];ins+=[worm(np.concatenate([P,C]),WR,np.concatenate([-j-.12-pull(t),sC]))]+surface(t,p,L)+dust(t,Y1)+dust(t,Y2)
        else: C,sC=column(t,top,bot);ins+=[worm(C,WR*(1-.12*max(win(t,a,a+.2,.06) for a in UP)),sC)]
        inn=lambda c,h:abs(y-c)<ww*.89+h
        if inn(MOLE,1.1): ins+=mole(t)
        if inn(MOLE,1.1) and t<YM+.40: G,lx,ly=lamp(t);ins+=[I('lampb',G,shade=(.7,.66,.86),line=3.4,flags=HN,rim=.2),I('lampg',G,shade=(1,1,1),line=2.4,flags=HG,emis=.6)]
        if inn(TRAIN,1.) and TR-.1<t<SLING+.6: ins+=train(t)+sparks(t)
        if inn(DINO,1.3): ins+=bones(t)
        if CRASH+.2<t<CRASH+.9: ins+=[_c for _c in dust(t,CRASH+.34,12,-.3,DINO-1.05)]
        if inn(DRAG,1.5): o,G=dragon(t);ins+=o+fire(t,G)
        bg=wall(x,y,ww,0,sh,W,H);un=np.clip(((np.arange(H)-H/2-sh[1]*W/1080)/px-(y-.0))/.03,0,1).astype(np.float32)[:,None,None] if top>-1 else 1.
        im,he=comp(f,ins,bg,px,un);SX=lambda a,b:(W/2+sh[0]*W/1080+(a-x)*px,H/2+sh[1]*W/1080-(b-y)*px)
        if inn(MOLE,1.1): im=lamplight(im,t,SX,px)
        if inn(TRAIN,1.) and TR-.2<t<SLING+.5: im=beam(im,SX(trainx(t)+.03,TRAIN-.45),px)
        if inn(DRAG,1.5) and t>FIRE: k=seg(t,FIRE+.12,CORE-.03);im=im*(1-k)+np.array([255,226,130],np.float32)*k
        return im,he
    # the planet
    if t<TURN: roll=0.;Rp=RP;k=K0;x=0;ww=keys(t,(CORE,1.62),(U1,1.72),(OUT,1.75),(OUT+.62,4.60),(TURN,4.50));y=-Rp+keys(t,(OUT,-.02),(OUT+.6,.08));fr=0
    else:
        q=seg(t,TURN,TEND-.10);e=io(q);e=io(e)**.9 if 0 else e;roll=pi*(1-io(seg(t,TURN,TEND-.28)));Rp=RP*math.exp(4.2*ei(seg(t,TURN+.12,TEND-.12)));k=K0*(1+(Rp/RP-1)*.18)
        ww=math.exp(mix(math.log(4.50),math.log(WW0),e**1.9));u=io(seg(t,TURN,TEND-.30));x=CX0*io(seg(t,TURN+.1,TEND-.10));y=mix(-RP-.08,CY0,u);fr=1
        if u>=1: y=CY0
    f,r,u=setcam(x,y,ww,roll,sh);px=W/ww;kn=knot(t);st=stretch(t);ins=[]
    # frame of duck 1 seen from the frame we are in, and the same for duck 2
    turn=T(0,-Rp,0)@R(rotz(pi))@T(0,Rp,0);G1=turn if fr else T();G2=T() if fr else turn
    bul=1+.9*(st-1);hy=math.sqrt(bul)   # the planet is squeezed along the pull
    ya=[a for a in(U1,U2,YA,BOTH)];yb=[a for a in(DN1,DN2,YB_,BOTH)];lt=t-TEND
    for G,ys,sg,Lt in((G1,ya,1,1),(G2,yb,-1,0)):
        if fr and sg==1 and Rp>6: continue
        p=dpose(t if t<TURN+.4 else lt,ys if t<TURN+.4 else ());lift=T(0,Rp*(hy-1),0);p['hop']-=0
        if t>=TURN+.28: p=blend(dpose(t,ys),dpose(lt,()),io(seg(t,TURN+.05,TURN+.45)))
        p['hop']-=Rp-math.sqrt(Rp*Rp-min(.86,Rp*.9)**2) if Rp<200 else 0
        pl=.5*sum(eo(seg(t,q,q+.2)) for q in ys);U=upper(p,.34,t if 0 else lt);
        if Rp<9: o,hm=half(t,Rp,U,sg,.1+pl,0,G@lift*1.,kn);ins+=o;ins+=face(hm,t,sg,R(rot_up(r,u)))
        else: P,uu=smooth(U,90);C,sC=column(0,-.14,-3.2);ins+=[worm(np.concatenate([P,C]),WR,np.concatenate([-(uu-uu[-1])-.12,sC]))]
        ins+=xf(G@lift,s.duck(p)+mound()+tufts(Rp))
        for q in ys: ins+=xf(G@lift,dust(t,q))
    j=1
    HH,WWh=H//j,W//j;X,Y=np.meshgrid((np.arange(WWh)+.5-W/2-sh[0]*W/1080)/px,-(np.arange(HH)+.5-H/2-sh[1]*W/1080)/px);X=X.astype(np.float32);Y=Y.astype(np.float32);wX=x+X*r[0]+Y*u[0];wY=y+X*r[1]+Y*u[1]+Rp
    a_=1/hy;bg=gd.planet(wX*hy,wY*a_,Rp,pi if fr else 0,k,t=t);rad=np.hypot(wX*hy,wY*a_)
    b=((np.abs(wX+.0)<.150)&(np.abs(wY)<Rp)&(np.abs(wY)>.30));ed=np.abs(np.abs(wX)-.150)<.012;bo=np.clip((.150-np.abs(wX))*px+.5,0,1)*(np.abs(wY)<Rp*hy)*np.clip((np.abs(wY)-max(.1,Rp-1.62*k))/.03,0,1);bg=bg*(1-bo[...,None])+np.array([66,38,48],np.float32)*bo[...,None]
    un=(rad<Rp).astype(np.float32)[...,None]*.8
    # stars, and a thin blue air
    if Rp<30:
        d=rad-Rp;out_=d>0;air=np.clip(1-d/(.55*k),0,1)**2*out_;bg+=air[...,None]*np.array([70,150,235],np.float32)*.75
        for i in range(110):
            a,b_=RN[20+i%8,i%64,0]*2*pi+i,RP*1.0+3.6*RN[30+i%7,i%64,1];sx,sy=b_*math.cos(a),b_*math.sin(a)
            if fr: sx,sy=-sx,-sy
            v=np.array([sx-x,sy-Rp-y]);X_=W/2+(v@r[:2])*px;Y_=H/2-(v@u[:2])*px
            if 0<X_<W and 0<Y_<H and b_>Rp+.05: cv2.circle(bg,(int(X_*16),int(Y_*16)),int((1.2+2.6*RN[21,i%64,2])*W/1080*16*(.7+.3*math.sin(t*5+i))),(255,250,225),-1,cv2.LINE_AA,4)
    if fr:
        z=io(seg(t,TEND-.55,TEND-.16))
        if z>0: bg=bg*(1-z)+wall(x,y,ww,roll,sh,W,H)*z;un=un*(1-z)+z*np.clip(-wY_(wY,Rp)/.03,0,1)[...,None]
    im,he=comp(f,ins,bg.astype(np.float32),px,un)
    if t<CORE+.4: a=1-io(seg(t,CORE,CORE+.38));im=im*(1-a)+np.array([255,226,130],np.float32)*a
    return im,he
wY_=lambda wY,Rp:wY-Rp
def rot_up(r,u): m=np.eye(3);m[:,0]=r;m[:,1]=u;m[:,2]=np.cross(r,u);return m
def blend(a,b,u): return {k:mix(a[k],b[k],u) for k in a}
def lamplight(im,t,SX,px):
    H,W=im.shape[:2]
    if 'g' not in _c or _c['g'][0].shape!=(H,W): _c['g']=np.mgrid[0:H,0:W].astype(np.float32)
    Y,X=_c['g'];d=dark(t);cx,cy=SX(-.0,MOLE);m=np.clip((1-(np.abs((X-cx)/(1.17*px))**3.2+np.abs((Y-cy)/(1.11*px))**3.2))*6,0,1)[...,None]
    if t<YM+.4: _,lx,ly=lamp(t);a,b=SX(lx,ly+.22);g=np.exp(-((X-a)**2+(Y-b)**2)/(2*(.62*px)**2))[...,None]*(1-d);im=im*(1+.0*g)+g*np.array([96,66,14],np.float32)*(m*.8+.2);im=im*(1-m*(1-g)*.30)
    if d>0:
        im=im*(1-m*d)+(im*np.array([.13,.12,.22],np.float32)+np.array([10,8,26],np.float32))*m*d;im=np.ascontiguousarray(im.astype(np.float32))
        bl=max(win(t,YM+.42,YM+.52,.04),win(t,YM+.60,YM+.70,.04));
        for q in(-1,1):   # only the eyes are left
            a,b=SX(-.24+q*.095,MOLE+.13);ry=.082*(1-.92*bl)*back(d)
            cv2.ellipse(im,(int(a*16),int(b*16)),(int(.072*px*16),int(ry*px*16)),0,0,360,(255,255,255),-1,cv2.LINE_AA,4)
            if bl<.5: cv2.circle(im,(int((a+.018*px)*16),int((b-.012*px)*16)),int(.030*px*16),(30,22,40),-1,cv2.LINE_AA,4)
    return im
def beam(im,c,px):
    H,W=im.shape[:2];m=np.zeros((H//4,W//4),np.uint8);a=np.array(c)/4;L=1.7*px/4;cv2.fillPoly(m,[np.int32([a+[0,-.04*px/4],a+[L,-.36*px/4],a+[L,.30*px/4],a+[0,.04*px/4]])],255);X=np.arange(W//4);m=m*np.clip(1-(X-a[0])/L,0,1)[None];m=cv2.resize(cv2.GaussianBlur(m.astype(np.float32),(0,0),3*W/1080),(W,H))[...,None]/255;return im+m*np.array([150,135,70],np.float32)
# --- the counter
def metres(t):
    k=[(0,1),(Y1,1),(Y1+.2,2),(Y2,2),(Y2+.2,3),(FALL,3),(M0,8),(W1,8),(TR,40),(W2,40),(D0,900),(W3,900),(G0,100e3),(FIRE,100e3),(CORE+.3,6371e3),(OUT,6371e3),(OUT+.6,12742e3)]
    return math.exp(keys(t,*[(a,math.log(b)) for a,b in k])) if t<TEND-.35 else 1.
_c={}
def label(a,b,co):
    if (a,b,co) not in _c:
        if len(_c)>60: _c.clear()
        im=Image.new('RGBA',(1200,360),(0,0,0,0));d=ImageDraw.Draw(im);ink=(52,28,40,255);d.text((600,74),a,font=ImageFont.truetype(md.FONT,56),anchor='mm',fill=co,stroke_width=10,stroke_fill=ink);d.text((600,200),b,font=ImageFont.truetype(md.FONT,136),anchor='mm',fill=(255,255,255),stroke_width=17,stroke_fill=ink);_c[a,b,co]=np.asarray(im).astype(np.float32)
    return _c[a,b,co]
def flow(t):   # screen speed of the ground, for blur
    if t<CORE-.05: a=cam_col(t-.012);b=cam_col(t+.012);return (b[0]-a[0])/.024/a[2],(b[1]-a[1])/.024/a[2]
    return 0,0
def final(t):
    im,he=solve(t);im=np.clip(im,0,255).astype(np.uint8);H,W=im.shape[:2];vx,vy=[v*W/30*.5 for v in flow(t)];m=max(abs(vx),abs(vy))
    if m>W*.012:
        n=int(min(m,W*.16))|1;K=np.zeros((n,n),np.float32);cv2.line(K,(int(n/2-vx/m*n/2),int(n/2-vy/m*n/2)),(int(n/2+vx/m*n/2),int(n/2+vy/m*n/2)),1);im=cv2.filter2D(im,-1,K/K.sum())
    z=0
    if OUT<t<OUT+.62: z=math.sin(pi*seg(t,OUT,OUT+.62))
    if t>TURN+.05: z=.9*math.sin(pi*seg(t,TURN+.05,TEND-.12))**1.5
    if z>.05:   # turn and zoom blur away from the middle
        acc=im.astype(np.float32);an=4.2 if t>TURN else 0
        for i in range(1,6): acc+=cv2.warpAffine(im,cv2.getRotationMatrix2D((W/2,H/2),an*z*i/5*1.0,1+.035*z*i/5*(1 if t>TURN else 1.6)),(W,H),borderMode=cv2.BORDER_REPLICATE)
        im=(acc/6).astype(np.uint8)
    pu=1.;ln=0
    for h,a in((HIT,.07),(YD,.04),(WAKE,.08),(DN1,.06),(BOTH,.05)):
        q=t-h
        if 0<=q<.5: pu=max(pu,1+a*math.exp(-q*11));ln=max(ln,(1-q/.4) if h in(HIT,WAKE,DN1) else 0)
    if pu>1.002: im=cv2.warpAffine(im,np.float32([[pu,0,W*.5*(1-pu)],[0,pu,H*.5*(1-pu)]]),(W,H),flags=cv2.INTER_LINEAR)
    if ln>.03:
        rg=np.random.default_rng(int(t*15));ov=np.zeros((H,W),np.uint8);c=np.array([W*.5,H*.5]);r0=W*(.56+.35*(1-ln))
        for i in range(44):
            an=(i+rg.random()*.8)/44*2*pi;d=np.array([math.cos(an),math.sin(an)*1.45]);n=np.array([-d[1],d[0]]);wd=W*rg.uniform(.005,.016);r1=r0*rg.uniform(.95,1.3);cv2.fillConvexPoly(ov,np.int32([(c+d*r1)*16,(c+d*W*2+n*wd)*16,(c+d*W*2-n*wd)*16]),255,cv2.LINE_AA,4)
        A=(ov[...,None]/255.)*min(1,ln*1.3)*.7;im=(im*(1-A)+255*A).astype(np.uint8)
    if 'v' not in _c or _c['v'].shape[0]!=H: Y,X=np.mgrid[0:H,0:W];_c['v']=(1-.13*np.clip(np.hypot((X/W-.5)*1.1,Y/H-.5)/.72,0,1)**2.6)[...,None].astype(np.float32)
    im=(im*_c['v']).astype(np.uint8);sm=cv2.resize(im,(W//4,H//4),interpolation=cv2.INTER_AREA);b=cv2.GaussianBlur(cv2.subtract(sm,(226,226,226,0)),(0,0),W/108);im=cv2.add(im,cv2.resize(cv2.convertScaleAbs(b,alpha=.5),(W,H)))
    v=metres(t);tx=f'{int(round(v)):,} m' if v<1000 else f'{int(round(v/1000)):,} km';two=CORE+.25<t<TURN+.4;al=(1-seg(t,TURN+.25,TURN+.4)) if t<TURN+.45 else seg(t,TEND-.25,TEND-.12)
    if al>0:
        pop=1.
        for q in(Y1,Y2,M0,TR,D0,G0,CORE+.35,OUT+.55): a=seg(t,q,q+.3);pop=max(pop,1+.30*math.sin(pi*a)*(1-a))
        L=label('WORMS' if two else 'WORM',tx,(255,222,70) if two else (255,190,198));wd=io(seg(t,OUT+.1,OUT+.5))*(t<TURN+.5);k=pop*W/1080*(1-.30*wd);q=cv2.warpAffine(L,np.float32([[k,0,W/2-600*k],[0,k,H*(.120-.042*wd)-150*k]]),(W,H),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR);h=int(H*.32);A=q[:h,:,3:]/255*al;im=im.copy();im[:h]=(im[:h]*(1-A)+q[:h,:,:3]*A).astype(np.uint8)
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
