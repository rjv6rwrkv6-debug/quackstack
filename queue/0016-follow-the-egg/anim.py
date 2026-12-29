"""Follow the egg: the cup you follow is the right one, the tail is quicker, and the wallpaper has been watching the whole time.
Everything stands in 'table space' (top of the table = 0). The raccoon's table is that space at size 1, the bird's table is the same space at size 8."""
import sys,math,subprocess,numpy as np,cv2,ctypes as ct
import models as md
from PIL import Image,ImageDraw,ImageFont
from scipy.interpolate import CubicSpline
import scene as s
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,norm
FPS=30;TEND=18.0;NF=540;pi=math.pi;K8=8.;TH=.62;SX=md.SX
c01=lambda x:min(1.,max(0.,x)); seg=lambda t,a,b:c01((t-a)/(b-a)); io=lambda x:x*x*(3-2*x); eo=lambda x:1-(1-x)**3; ei=lambda x:x**3; mix=lambda a,b,u:a+(b-a)*u
def keys(t,*k):
    if t<=k[0][0]: return k[0][1]
    for (a,x),(b,y) in zip(k,k[1:]):
        if t<=b: return x+(y-x)*io((t-a)/(b-a))
    return k[-1][1]
V3=lambda *a:np.array(a,float)
win=lambda t,a,b,d=.1:min(seg(t,a,a+d),1-seg(t,b-d,b))
# --- the clock ---
OUT=.42;COV=.70
def deal(t0,n,d,gap): return [(t0+i*(d+gap),t0+i*(d+gap)+d) for i in range(n)]
S1=[(a,b,*p) for (a,b),p in zip(deal(.95,3,.46,.08),((0,1),(0,2),(0,1)))]                       # the egg: 1 > 0 > 2
S2=[(a,b,*p) for (a,b),p in zip(deal(4.75,7,.27,.055),((1,2),(0,1),(0,2),(1,2),(0,2),(0,1),(1,2)))]  # 2 > 1 > 0 > 2 > 1 (here it leaves) > 1 > 0
S3=[(a,b,*p) for (a,b),p in zip(deal(13.05,6,.40,.07),((0,1),(1,2),(0,2),(0,1),(1,2),(0,2)))]     # the raccoon: 1 > 0 > 2 > 1
ASK1,SHOW1,CL1=2.55,3.40,4.35
ASK2,SHOW2,BACK2,BOTH,DOWN2=7.02,7.92,8.46,8.66,9.55
STEAL=S2[3][0]-.06;STEALE=STEAL+.56
TAILUP=9.22;SHADE,NOTICE,FALL,BAM=10.30,10.50,10.98,11.14
ZOUT=11.24;FACE=12.02;PULLT=12.62;ASK3,DIVE,LIFT=15.92,17.02,17.16
HN=HERO|NOFOG|CAST;HG=HERO|NOFOG|NOSHADOW
RS=(.66,.64,.88);BSH=(.60,.70,.88);CS=(.72,.56,.70);TSH=(.70,.62,.80)
# --- cups
def cups(t,sw,arc=(.20,.42)):   # slot of the three cups at t: x, z, lean and who is where
    at=[0,1,2];P=[[(i-1)*SX,0.,0.] for i in range(3)]
    for n,(a,b,p,q) in enumerate(sw):
        if t<=a: break
        ca,cb=at.index(p),at.index(q);u=io(seg(t,a,b));f=arc[1] if abs(p-q)>1 else arc[0];sg=1 if n%2 else -1
        for c,x0,x1,z in((ca,p,q,sg),(cb,q,p,-sg)): P[c]=[(mix(x0,x1,u)-1)*SX,z*f*math.sin(pi*u),-(x1-x0)*.10*math.sin(pi*u)]
        if t>=b:
            at[ca],at[cb]=q,p
            for c in(ca,cb): P[c]=[(at[c]-1)*SX,0.,0.]
    return P,at
def wherecup(sw,c0,t=99): return cups(t,sw)[1][c0]
assert wherecup(S1,1)==2 and wherecup(S2,2)==0 and wherecup(S3,1)==1 and wherecup(S2[:3],2)==2
def small(t):    # table space of the raccoon: matrices of the cups by slot order, and what the hands hold
    sw=S1 if t<CL1+.2 else S2;P,at=cups(t,sw);y=[0,0,0];r=[0,0,0]
    def up(c,a,b,h=.40,ro=.0,d=.14):
        u=eo(seg(t,a,a+d))*(1-ei(seg(t,b-.12,b)));y[c]+=h*u;r[c]+=ro*u
    if t<COV: y[1]+=.42*(1-ei(seg(t,OUT+.10,COV)))+.03*math.sin(t*5)*(1-seg(t,.3,.5));r[1]+=-.16*(1-seg(t,OUT+.1,COV))
    if t<CL1+.2: up(at.index(2),SHOW1,CL1,.42,-.16)
    else:
        up(at.index(0),SHOW2,BACK2,.42,.18);up(at.index(1),BOTH,DOWN2,.40,.10);up(at.index(2),BOTH,DOWN2,.40,-.16)
    M_=[]
    for c in range(3):
        x,z,ln=P[c];pop=0
        if at[c]==1: x+=y[c]*(.80 if t<2 else -.85)   # do not hide the face behind the cup
        for h in(COV,CL1,BACK2,DOWN2): a=t-h;pop+=.10*math.exp(-a*16)*math.cos(a*45) if 0<=a<.35 and (h!=COV or c==1) else 0
        tl=.42*math.sin(pi*seg(t,STEAL+.02,STEAL+.30)) if (t>CL1+.2 and c==2) else 0   # the cup tips back for a moment
        if ASK2-.0<t<SHOW2 or ASK1<t<SHOW1: w=(t-(ASK1 if t<5 else ASK2))*2.2-at[c]*.33;ln+=.09*math.sin(w*13)*win(w,0,.45,.1)
        M_.append(T(x,y[c],z)@T(0,.2,0)@R(rotz(ln+r[c]))@T(0,-.2,0)@T(0,0,-.19)@R(rotx(-tl))@T(0,0,.19)@Sc(1+pop*.5,1-pop,1+pop*.5))
    return M_,at
top=lambda m,h=.40:(m@np.r_[0,h,0,1.])[:3]
def handseg(t,L):   # L: (a,b,function of time). Between two holds the hand hops over.
    if t<=L[0][0]: return L[0][2](L[0][0])
    for i,(a,b,f) in enumerate(L):
        if a<=t<=b: return f(t)
        if i+1<len(L) and b<t<L[i+1][0]:
            u=seg(t,b,L[i+1][0]);p=f(b);q=L[i+1][2](L[i+1][0]);d=L[i+1][0]-b;return mix(p,q,io(u))+V3(0,min(.16,.10+d*.05)*math.sin(pi*u),0)
    return L[-1][2](L[-1][1])
REST=lambda x,y=.06,z=.30:(lambda t:V3(x,y+.012*math.sin(t*4),z))
def swaphands(sw,cupf):   # left hand on the cup that starts further left
    A_,B_=[],[]
    for a,b,p,q in sw:
        m=(a+b)/2;at=cups(a+1e-4,sw)[1];ca,cb=at.index(min(p,q)),at.index(max(p,q))
        A_.append((a,b,lambda t,c=ca:top(cupf(t)[c])));B_.append((a,b,lambda t,c=cb:top(cupf(t)[c])))
    return A_,B_
sc=lambda t:small(t)[0]
def bycup(sl,late): return lambda t:top(sc(t)[small(t)[1].index(sl)])
a1,b1=swaphands(S1,sc);a2,b2=swaphands(S2,sc)
SHR=lambda x:(lambda t:V3(x*(1+.06*math.sin(t*17)),.50+.02*math.sin(t*17),.05))
HL=[(-9,.80,REST(-.66,.02,.20))]+a1+[(ASK1+.12,CL1+.05,REST(-.62,.02,.22))]+a2+[(ASK2+.12,SHOW2-.10,REST(-.64,.02,.24)),(SHOW2-.02,BACK2+.02,bycup(0,1)),(BOTH-.04,DOWN2,bycup(1,1)),(9.72,NOTICE,lambda t:V3(-.60,.30+.05*math.sin(t*22),.10)),(NOTICE+.12,99,lambda t:V3(-.40+.02*math.sin(t*60),.66,.12))]
HR=[(-9,COV+.04,bycup(1,0))]+b1+[(ASK1+.12,SHOW1-.10,REST(.64,.02,.22)),(SHOW1-.02,CL1+.02,bycup(2,0))]+b2+[(ASK2+.12,BOTH-.14,REST(.64,.02,.24)),(BOTH-.04,DOWN2,bycup(2,1)),(9.72,NOTICE,lambda t:V3(.60,.30-.05*math.sin(t*22),.10)),(NOTICE+.12,99,lambda t:V3(.40+.02*math.sin(t*63),.66,.12))]
def big(t):
    P,at=cups(t,S3);y=[0,0,0];r=[0,0,0]
    if t<1: y[1]=.27+1.5*t*(1+1.2*t)
    elif t<BAM+.001: y[1]=.95*(1-seg(t,FALL,BAM)**2)
    if t>LIFT: u=seg(t,LIFT,TEND);y[at.index(1)]=.27*u**1.7+0;
    q=.05*math.sin(t*47)*win(t,FACE-.3,PULLT+.3,.15)*(1 if int(t*5)%2 else .4)
    M_=[]
    for c in range(3):
        x,z,ln=P[c];pop=0
        for h in(BAM,)+tuple(b for _,b,p,q_ in S3): a=t-h;pop+=(.06 if h==BAM else .02)*math.exp(-a*13)*math.cos(a*38) if 0<=a<.4 and(h!=BAM or c==1) else 0
        if ASK3<t<DIVE: w=(t-ASK3)*1.9-at[c]*.33;ln+=.06*math.sin(w*12)*win(w,0,.5,.12)
        M_.append(T(x,y[c],z)@T(0,.2,0)@R(rotz(ln+(q if c==1 else 0)))@T(0,-.2,0)@Sc(1+pop*.5,1-pop,1+pop*.5))
    return M_,at
bc=lambda t:big(t)[0]
a3,b3=swaphands(S3,bc)
BL=[(-9,BAM+.7,REST(-.62,.13,.18)),(FACE+.10,12.85,REST(-.62,.13,.18))]+a3+[(ASK3+.15,99,REST(-.66,.13,.18))]
BR=[(-9,FACE,lambda t:top(bc(t)[1])),(FACE+.30,12.85,lambda t:V3(.60,.42+.03*math.sin(t*9),.20))]+b3+[(ASK3+.15,DIVE-.10,REST(.66,.13,.18)),(LIFT-.02,99,lambda t:top(bc(t)[big(t)[1].index(1)]))]
# --- drawing
_tn=[0]
def tube(P,r,col,shade,line=3.6,fl=HN):
    i=_tn[0];_tn[0]+=1;v,t=md.tubemesh(P,r,col);s.L.set_mesh(md.ID['tube%d'%i],len(v),v.ctypes.data_as(ct.c_void_p),len(t),t.ctypes.data_as(ct.c_void_p));return I('tube%d'%i,T(),shade=shade,line=line,flags=fl,rim=.3)
def curve(K,n=34): K=np.array(K,float);d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(K,axis=0),axis=1)+1e-4)];return CubicSpline(d/d[-1],K)(np.linspace(0,1,n))
def eyes(h,ps,sz,p,brow,turn=.25,bs=(.8,.8,.9)):
    o=[];eh=max(.07,1-p['blink']);k=p['es']
    for q in(-1,1):
        e=h@T(q*ps[0],ps[1],ps[2])@R(roty(q*turn)@rotx(-.08));o.append(I('ball',e@Sc(sz[0]*k,sz[1]*k*eh,sz[2]),shade=(.86,.86,.97),line=3.0,flags=HG,rim=0))
        if eh>.25:
            r=p['ps']*sz[0]/.080;f=dict(line=0,flags=HG|NOINK|FLAT);lx=sz[0]*k-.040*r;ly=max(.0,sz[1]*k-.055*r);g=e@T(max(-lx,min(lx,p['gx']-q*.010)),max(-ly,min(ly,p['gy']))*eh,sz[2]*.68)
            o+=[I('ball',g@Sc(.050*r,.064*r*eh,.026),col=(.10,.07,.15),shade=(1,1,1),**f),I('ball',g@T(-.015*r,.024*r,.021)@Sc(.018*r,.021*r,.009),**f),I('ball',g@T(.016*r,-.026*r,.021)@Sc(.009*r,.010*r,.008),**f)]
        if p['lid']>0: o.append(I('knob',e@T(0,sz[1]*(1-.55*p['lid']),.004)@Sc(sz[0]*1.13*k,sz[1]*(.25+.45*p['lid']),sz[2]*1.2),col=p['lc'],shade=(.7,.7,.85),line=2.6,flags=HG,rim=0))
        if p['brow'] is not None: o.append(I('knob',e@T(0,sz[1]*k*(1.12+.40*p['bup'])+(.05*p['one'] if q>0 else 0),.012)@R(rotz(q*p['brow']))@Sc(sz[0]*1.12,.025,.03),col=brow,shade=bs,line=2.4,flags=HG,rim=0))
    return o
P0=dict(x=0,y=0,yaw=0,tilt=0,lean=0,sq=1,hy=0,hr=0,hp=0,gx=0,gy=0,ps=1,es=1,blink=0,lid=0,lc=(.42,.38,.55),brow=None,bup=0,one=0,open=0,smile=1,grin=0,sweat=0,hat=0,wink=0)
def arm(G,sh,hand,side,r,col,shade,k):
    a=V3(*sh);b=V3(*hand)+V3(0,.055,-.02);d=np.linalg.norm(b-a);ow=c01((side*b[0]-.56)/.06)*c01((b[2]-.02)/.14);e=(a+b)/2+V3(side*(.10+.10*max(0,1-d)+.30*ow),.02+.10*max(0,1.-d),-.02);P=curve([a,mix(a,e,.55)+V3(side*.03,0,0),e,b],26);W=(G[:3,:3]@P.T).T+G[:3,3];return tube(W,r*k,col,shade,3.8)
def raccoon(G,p,hl,hr,t):
    q=p['sq'];x=1/math.sqrt(q);B=G@T(p['x'],-TH+p['y'],-1.0)@Sc(1.10);r=B@R(roty(p['yaw']))@R(rotx(p['lean'])@rotz(p['tilt']))@Sc(x,q,x);b=dict(shade=RS,flags=HN,line=4.2,rim=.4);o=[I('rbody',r,**b)]
    h=r@T(0,1.045,.02)@R(roty(p['hy'])@rotx(p['hp'])@rotz(p['hr']));o.append(I('rhead',h,**b));o.append(I('bow',r@T(0,.800,.235)@R(rotx(-.15)),col=(1,.80,.25),shade=(.86,.62,.55),line=3.2,flags=HN,rim=.3))
    o.append(I('hat',h@T(.0,.235+p['hat'],-.02)@R(rotz(-.16+p['hat']*.8)@rotx(-.10)),shade=(.62,.58,.82),line=4.0,flags=HN,rim=.5));o.append(I('nose',h@T(0,-.028,.372),shade=(.8,.8,.9),line=2.6,flags=HG,rim=0,spec=.7))
    f=dict(line=0,flags=HG|NOINK|FLAT,shade=(1,1,1))
    if p['open']>.08: o+=[I('ball',h@T(0,-.128,.335)@R(rotx(.35))@Sc(.082,.074*p['open'],.030),col=(.45,.09,.20),shade=(1,1,1),line=2.8,flags=HG|FLAT),I('ball',h@T(0,-.128-.034*p['open'],.352)@R(rotx(.35))@Sc(.05,.030*p['open'],.024),col=(1,.46,.52),**f)]
    elif p['grin']: 
        o.append(I('ball',h@T(0,-.116,.338)@R(rotx(.35))@Sc(.112,.040,.030),col=(1,1,1),shade=(1,1,1),line=3.0,flags=HG|FLAT));o+=[I('ball',h@T(u*.036,-.114,.368-.012*abs(u))@Sc(.0032,.034,.003),col=(.45,.40,.52),**f) for u in(-2,-1,0,1,2)]+[I('ball',h@T(.054,-.114,.366)@Sc(.015,.026,.003),col=(1,.78,.20),**f)]
    else: o+=[I('ball',h@T(u*.085,-.105+p['smile']*.035*(u*u-.5),.362-.030*u*u)@Sc(.013,.011,.010),col=(.25,.18,.32),**f) for u in np.linspace(-1,1,27)]
    o+=eyes(h,(.148,.045,.225),(.082,.096,.05),p,(.99,.98,1.),bs=(.82,.80,.95))
    if p['sweat']>0:
        for i,(X,Y) in enumerate(((-.38,.22),(.38,.18),(-.42,.02))): u=(p['sweat']*1.9+i*.37)%1;o.append(I('ball',h@T(X*(1+.3*u),Y-.25*u*u,.12)@Sc(.026,.040,.022),col=(.50,.84,1),shade=(.8,.9,1),line=2.0,flags=HG,rim=0,spec=.4))
    sp=[(k*.25,.79*q-TH*0,.05) for k in(-1,1)];iG=np.linalg.inv(G)
    for k,hd in((-1,hl),(1,hr)):
        a=(iG@r@np.r_[k*.215,.80,.03,1.])[:3];o.append(arm(G,a,hd,k,.062,md.GR,RS,1.));tl=np.clip((hd[0]-a[0])*-.10,-.3,.3);o.append(I('paw',G@T(*hd)@R(rotz(tl)),shade=(.66,.62,.84),line=3.6,flags=HN,rim=.3))
    return o
IDLE=[(.22,-.42,-1.22),(.52,-.44,-1.20),(.80,-.22,-1.15),(.80,.08,-1.10),(.66,.26,-1.08)]
SNK=[(.22,-.42,-1.22),(.62,-.30,-1.15),(.88,.10,-.95),(.72,.42,-.62),(.40,.24,-.36)]
HIDE=[(.18,-.42,-1.28),(.32,-.40,-1.36),(.36,-.25,-1.45),(.30,-.1,-1.48),(.22,.0,-1.48)]
FLAG=[(.24,-.42,-1.24),(.60,-.36,-1.24),(.86,.10,-1.20),(.80,.78,-1.12),(.52,1.18,-1.05)]
def tailpts(t):
    I_=np.array(IDLE);w=np.array([0,.2,.6,1,1.4]);I_=I_+np.stack([.05*np.sin(t*2*pi*6/18+w*-1.),.02*np.sin(t*2*pi*9/18+w),0*w],1)*w[:,None]
    S_,H_,F_=map(np.array,(SNK,HIDE,FLAG))
    if t<STEAL-.30: return I_
    if t<STEAL+.16: return mix(I_,S_,io(seg(t,STEAL-.30,STEAL+.06)))
    if t<TAILUP: return mix(mix(S_,np.array(IDLE)+V3(.08,-.06,0),io(seg(t,STEAL+.16,STEAL+.36))),H_,io(seg(t,STEAL+.32,STEALE)))
    a=t-TAILUP;u=eo(seg(t,TAILUP,TAILUP+.30));F2=F_+np.stack([.07*np.sin(a*9-w),0*w,0*w],1)*w[:,None]*u*(t<NOTICE);return mix(H_,F2,u)+V3(0,0,0)
def tail(G,t):
    P=curve(tailpts(t),44);u=np.linspace(0,1,44);r=(.055+.075*np.sin(pi*np.clip(u*.80+.08,0,1))**.8)*np.sqrt(np.clip((1.012-u)/.10,0,1));c=np.where((np.sin(u*2*pi*3.6+.2)>.05)[:,None],md.DK*1.15,md.A(206,200,224));W=(G[:3,:3]@P.T).T+G[:3,3];return [tube(W,np.maximum(r,.004),c,RS,4.0)],P
def p_rac(t):
    p=dict(P0);p['tilt']=.02*math.sin(t*2*pi*7/18);p['hr']=.03*math.sin(t*2*pi*7/18+1);bl=max(win(t,.55,.68,.05),win(t,3.05,3.18,.05),win(t,7.45,7.58,.05));p['blink']=.92*bl
    for sw in(S1,S2):
        for a,b,i,j in sw:
            if a-.05<t<b+.05: u=seg(t,a,b);p['tilt']+=.05*math.sin(2*pi*u);p['sq']=1-.035*math.sin(pi*u);p['hy']=.16*math.sin(2*pi*u);p['gx']=.03*math.sin(2*pi*u);p['gy']=-.03
    if t<COV+.2: u=1-seg(t,.18,.40);p.update(gy=.045*u-.010*(1-u),gx=-.008*u,hp=-.12*u,ps=1-.2*u,grin=1 if t>.36 else 0,smile=-.2,brow=.10,bup=.7*u+.2,one=1-u)
    elif t<ASK1: p.update(brow=-.18,bup=.1,smile=1.)
    elif t<SHOW1: p.update(lid=.75,grin=1,brow=.05,one=1,hr=.10,gx=.012*math.sin(t*7))
    elif t<CL1+.2: a=t-SHOW1;p.update(gx=.035*win(t,SHOW1+.05,CL1-.25),gy=-.045*win(t,SHOW1+.05,CL1-.25),smile=-1,brow=.18,bup=.5,lid=.35 if a>.45 else 0)
    elif t<ASK2: 
        p.update(brow=-.25,bup=.1,smile=1.)
        if STEAL-.12<t<STEALE+.1: p.update(gx=-.04,gy=.05,smile=-.3,lid=0,brow=.12,bup=.8,hy=-.22)   # whistling
    elif t<SHOW2: p.update(lid=.75,grin=1,brow=.05,one=1,hr=-.10,gx=-.012*math.sin(t*7))
    elif t<TAILUP+.12: u=1 if t>BOTH else 0;p.update(brow=.30,bup=1,smile=-.6,es=1.1,gx=.035*math.sin((t-SHOW2)*5.5),open=.28,tilt=.07*u,y=.035*u,hr=.14*u)
    elif t<NOTICE: a=t-TAILUP-.12;h=abs(math.sin(a*pi/.20));p.update(open=.85+.15*h,blink=.90,brow=.12,bup=.8,y=.05*h,sq=1+.05*(h-.5),hp=-.14,hr=.07*math.sin(a*pi/.4))
    if NOTICE<=t<BAM+.2: a=t-NOTICE;p.update(es=1.24,ps=.45,gy=.05*io(seg(a,0,.10)),hp=-.16*io(seg(a,0,.12)),open=.45+.5*seg(t,FALL-.1,BAM),brow=.35,bup=1.1,sweat=a+.01,tilt=.022*math.sin(t*75),x=.008*math.sin(t*88),hat=.10*math.sin(pi*seg(a,0,.25))+.10*seg(t,FALL,BAM),sq=1+.14*math.exp(-a*8)*math.cos(a*25)-.22*seg(t,FALL,BAM))
    return p
def eggs(G,t):
    if t<CL1+.2: P,at=cups(t,S1);c=1
    else: P,at=cups(t,S2);c=2
    x,z,_=P[c];tp=None
    if t>=STEAL+.10:
        p=tailpts(t);tp=p[-1]+V3(-.02,-.035,.05)
        if t<STEAL+.24: tp=mix(V3(x,0,z),tp,io(seg(t,STEAL+.10,STEAL+.24)))
        rt=T(*tp)@R(rotz(.25*math.sin(t*9)*(t>TAILUP)))
    else: rt=T(x,0,z)
    hid=(COV+.05<t<SHOW1-.03) or (CL1+.03<t<STEAL+.04)
    if hid: return []
    w=.05*math.sin(t*16)*math.exp(-max(0,t-SHOW1)*4) if SHOW1<t<CL1 else 0
    return [I('egg',G@rt@R(rotz(w))@Sc(1.22),shade=(.70,.72,.90),line=3.6,flags=HN,rim=.5,spec=.6)]
def bird(G,p,hl,hr,t,full):
    q=p['sq']*(1+.007*math.sin(t*2*pi*8/18));B=G@T(p['x'],-TH+p['y'],-1.0)@Sc(1.22);r=B@R(roty(p['yaw']))@R(rotx(p['lean'])@rotz(p['tilt']))@Sc(1/math.sqrt(q),q,1/math.sqrt(q));fl=HN if full else NOFOG|CAST;o=[I('bbody',r,shade=BSH,line=4.6,flags=fl,rim=.30)]
    if not full: return o
    bk=r@T(0,.985,.285)@R(rotx(.05));op=p['open'];o+=[I('bbu',bk@R(rotx(-.40*op))@Sc(1.12),shade=(.92,.68,.60),line=3.6,flags=HG,rim=.25,spec=.4)]+([I('bbl',bk@R(rotx(.55*op))@Sc(1.05),shade=(.9,.66,.60),line=3.2,flags=HG,rim=0)] if op>.05 else [])
    for i,a in enumerate((-.42,0,.40)): o.append(I('plume',r@T(.17*a,1.285-.04*abs(a)*2,-.02)@R(rotz(-a+.10*math.sin(t*6+i)+p['hat']*a)@rotx(-.1))@Sc(1.15 if a==0 else 1),shade=(.70,.62,.86),line=3.6,flags=HN,rim=.3))
    for a in (np.linspace(-1.05,1.05,11) if zoom(t)>1.25 else ()): o.append(I('ball',r@T(.285*math.sin(a),.80-.075*math.cos(a),.02+.335*math.cos(a))@Sc(.040),col=(1,.96,.90),shade=(.80,.74,.90),line=2.8,flags=HN,rim=.3,spec=.8))
    o+=eyes(r,(.135,1.105,.225),(.092,.112,.055),p,(.06,.36,.44),bs=(.7,.8,.9))
    for k in(-1,1): o.append(I('ball',r@T(k*.235,.965,.225)@R(roty(k*.75))@Sc(.048,.030,.012),col=(1,.48,.52),shade=(1,1,1),line=0,flags=HG|NOINK,rim=0))
    iG=np.linalg.inv(G)
    for k,hd in((-1,hl),(1,hr)): a=(iG@r@np.r_[k*.315,.76,.05,1.])[:3];o.append(arm(G,a,hd,k,.072,md.TEAL,BSH,K8));o.append(I('wing',G@T(*hd)@R(rotz(np.clip((hd[0]-a[0])*-.10,-.3,.3))),shade=BSH,line=4.0,flags=HN,rim=.3))
    return o
def p_bird(t):
    p=dict(P0,lc=(.10,.56,.62),brow=-.42,bup=.05);p['tilt']=.015*math.sin(t*2.2);a=t-FACE
    if t<FACE+.10: p.update(gy=-.045,lid=.35)
    elif t<S3[0][0]: p.update(lid=.62,gx=0,gy=.0,brow=-.30,one=.9*io(seg(t,FACE+.10,FACE+.25)),hat=0,open=.55*abs(math.sin((t-FACE)*13))*win(t,FACE+.08,FACE+.62,.05),tilt=.06*io(seg(t,FACE+.1,FACE+.3)));p['blink']=.92*win(t,FACE+.66,FACE+.80,.05)
    elif t<ASK3:
        for a,b,i,j in S3:
            if a-.05<t<b+.05: u=seg(t,a,b);p['tilt']=.055*math.sin(2*pi*u);p['sq']=1-.03*math.sin(pi*u);p['gx']=.035*math.sin(2*pi*u);p['gy']=-.04
        p.update(brow=-.45,lid=.30)
    else: u=io(seg(t,ASK3,ASK3+.25));p.update(lid=.62,brow=-.25,one=1.*u,lean=.10*u,tilt=-.07*u,gx=.0,gy=.0,open=.0,y=.0);p['blink']=.92*win(t,16.42,16.56,.05)
    return p
def tip(t):   # the end of his tail, caught under the giant cup
    if not BAM<=t<PULLT+.12: return []
    x0=bc(t)[1][0,3]*K8;u=1-ei(seg(t,PULLT,PULLT+.10));w=math.sin(t*26)*.22*u;P=curve([(x0+.9,.2,1.0),(x0+1.0+.60*u,.2,1.45),(x0+1.1+1.25*u,.24+.10*u,1.75+w*.5),(x0+1.1+1.85*u,.34+.62*u,1.8+w)],36);v=np.linspace(0,1,36);r=(.17+.14*np.sin(pi*v))*np.sqrt(np.clip((1.012-v)/.12,0,1))*1.25;c=np.where((np.sin(v*2*pi*2.4)>.0)[:,None],md.DK*1.15,md.A(206,200,224));return [tube(P,np.maximum(r,.01),c,RS,4.0)]
# --- camera: the view of the big table is the view of the small one, eight times the size
CY=TH*K8/(K8-1)
def zoom(t):
    if t<ZOUT: return 1.
    if t<DIVE: return math.exp(math.log(K8*1.0)*(1-(1-seg(t,ZOUT,FACE))**2.6))
    return math.exp(math.log(K8)*(1-io(seg(t,DIVE,TEND-.02))**1.15))
def cam(t):
    w=1.90;y=1.06;k=zoom(t);r=0
    w*=keys(t,(0,1),(.7,1),(ASK1,.965),(SHOW1,.93),(SHOW1+.3,.86),(CL1,.88),(4.8,1),(ASK2,.965),(SHOW2,.94),(BOTH+.2,.95),(TAILUP,.98),(TAILUP+.3,1.05),(NOTICE,1.05),(NOTICE+.2,.94),(BAM,1.0),(FACE,1.),(FACE+.3,.96),(13,1.),(ASK3,1),(DIVE,.93),(TEND,1));y+=keys(t,(SHOW1,0),(SHOW1+.3,-.05),(CL1,-.05),(4.8,0),(TAILUP,0),(TAILUP+.3,.05),(NOTICE,.05),(NOTICE+.2,0))
    sh=np.zeros(2)
    for h,am,q in((COV,10,14),(SHOW1,8,10),(CL1,8,14),(SHOW2,8,10),(BOTH,8,10),(DOWN2,8,14),(NOTICE,14,9),(BAM,70,4.5),(FACE,6,8))+tuple((b,9,14) for _,b,_,_ in S3):
        a=t-h
        if 0<a<1.3: sh+=am*math.exp(-a*q)*np.array([math.sin(a*83)*.6,math.cos(a*71)])
    r=5*win(t,SHADE+.1,BAM,.3);return w,y,k,sh+r*np.array([math.sin(t*61),math.cos(t*53)])
FOV=.30;PITCH=.23
def frame(t):
    _tn[0]=0;w,y,k,sh=cam(t);W,H=s.GW,s.GH;D=w*k*16/9/2/math.tan(FOV/2);ty=CY+(y-CY)*k;near=t<BAM+.10 or t>LIFT-.02;st=t if t<17 else t-TEND
    f=s.cam_frame([0,ty,0],D,PITCH,0,FOV,46,t=0,ext=2.6 if near and k<1.6 else 13.5,shake=(0,0),light=(-.42,.80,.56));f.R=1e-4;f.cx+=sh[0]*0
    small_=near and (t<BAM+.02 or t>LIFT);bigon=t<.5 or t>=SHADE
    ins=[I('tent',T(),line=0,flags=NOFOG|NOINK|FLAT|NOSHADOW),I('table',Sc(K8),shade=TSH,line=4,flags=NOFOG|CAST if k<1.5 else HN,rim=.1)]
    G=Sc(K8);ins+=bird(G,p_bird(t),handseg(t,BL),handseg(t,BR),t,bigon)
    if bigon:
        m,at=big(t)
        for c in range(3):
            if k>1.02 or c==1: ins.append(I('cup',G@m[c],shade=CS,line=4.4,flags=HN&~(CAST if k<1.6 else 0),rim=.35,spec=.25))
    ins+=tip(t)
    if small_:
        g=T(0,TH,0);ins.append(I('table',g,shade=TSH,line=4.2,flags=HN,rim=.15));m,_=small(st);ins+=[I('cup',g@q,shade=CS,line=4.0,flags=HN,rim=.4,spec=.3) for q in m]
        ins+=raccoon(g,p_rac(st),handseg(st,HL),handseg(st,HR),st)+tail(g,st)[0]+eggs(g,st)
    im,he=s.render(f,ins)
    b=(1-seg(k,1.1,2.6))*W*.016   # the far world is out of focus while we look at the little table
    if b>.6:
        a=(he<128).astype(np.float32);q=cv2.GaussianBlur(im.astype(np.float32)*a[...,None],(0,0),b);n=cv2.GaussianBlur(a,(0,0),b);h=he[...,None].astype(np.float32)/255;im=np.clip(im*h+(1-h)*(q/np.maximum(n,.02)[...,None]*.93+np.array([255,246,226])*.07*0),0,255).astype(np.uint8)
    d=.50*io(seg(t,SHADE,FALL+.06))*(1-seg(t,BAM-.02,BAM+.10))+.09*(1-seg(t,.0,.30))*(t<1)+.09*seg(t,LIFT,TEND)*(k<3)*seg(3-k,0,1.5)
    if d>.01: Y,X=np.mgrid[0:H,0:W];m_=1-d*np.clip(1.25-.5*np.hypot((X/W-.5),(Y/H-.6))*1.2,0,1)[...,None];im=(im*(m_**np.array([1.15,1.1,.85]))).astype(np.uint8)
    if abs(sh).sum()>.2: im=cv2.warpAffine(im,np.float32([[1.03,0,-.015*W+sh[0]*W/1080],[0,1.03,-.015*H+sh[1]*W/1080]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    return im,he
_c={}
def text(tx,sz,co):
    if (tx,sz,co) not in _c:
        im=Image.new('RGBA',(1300,520),(0,0,0,0));ImageDraw.Draw(im).multiline_text((650,260),tx,font=ImageFont.truetype(md.FONT,sz),anchor='mm',align='center',spacing=4,fill=co,stroke_width=sz//7,stroke_fill=(44,24,74,255));_c[tx,sz,co]=np.asarray(im).astype(np.float32)
    return _c[tx,sz,co]
Wt=(255,255,255);Yl_=(255,218,60);Rd=(255,92,84);FT='FOLLOW\nTHE EGG'
TXT=[(-9,2.42,FT,138,Wt,.115,-3),(ASK1,SHOW1,'WHERE?',184,Wt,.110,3),(SHOW1+.10,CL1,'EASY.',215,Yl_,.110,-4),(ASK2,SHOW2,'WHERE?',184,Wt,.110,-3),(SHOW2+.10,BACK2+.10,'NOPE.',215,Yl_,.110,4),(BOTH+.08,TAILUP+.02,'NOPE.\nNOPE.',160,Yl_,.115,-4),(TAILUP+.16,NOTICE+.02,'THIEF!',190,Rd,.092,4),(FACE+.08,12.95,'MY TURN.',172,Yl_,.090,-4),(ASK3,DIVE+.10,'WHERE?',184,Wt,.090,3),(TEND-.36,99,FT,138,Wt,.115,-3)]
def final(t):
    im,he=frame(t);H,W=im.shape[:2];ln=0.;z=1.
    vz=abs(math.log(zoom(t+.012)/zoom(t-.012)))/.024/30 if .1<t<TEND-.05 else 0
    if vz>.03:
        acc=im.astype(np.float32)
        for i in range(1,7): k=1+min(vz,.3)*.09*i;acc+=cv2.warpAffine(im,np.float32([[k,0,W/2*(1-k)],[0,k,H*.5*(1-k)]]),(W,H),borderMode=cv2.BORDER_REPLICATE)
        im=(acc/7).astype(np.uint8)
    for h,am,l in((SHOW1,.04,0),(SHOW2,.04,0),(BOTH,.04,0),(TAILUP+.1,.05,.7),(BAM,.09,1)):
        a=t-h
        if 0<=a<.5: z=max(z,1+am*math.exp(-a*11));ln=max(ln,l*(1-a/.40))
    if 0<=t-BAM<.05: im=cv2.addWeighted(im,.55,np.full_like(im,255),.45,0)
    if z>1.002: im=cv2.warpAffine(im,np.float32([[z,0,W*.5*(1-z)],[0,z,H*.5*(1-z)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    if ln>.03:
        rg=np.random.default_rng(int(t*15));ov=np.zeros((H,W),np.uint8);c=np.array([W*.5,H*.5]);r0=W*(.56+.35*(1-ln))
        for i in range(44):
            an=(i+rg.random()*.8)/44*2*pi;d=np.array([math.cos(an),math.sin(an)*1.45]);n=np.array([-d[1],d[0]]);wd=W*rg.uniform(.005,.016);r1=r0*rg.uniform(.95,1.3);cv2.fillConvexPoly(ov,np.int32([(c+d*r1)*16,(c+d*W*2+n*wd)*16,(c+d*W*2-n*wd)*16]),255,cv2.LINE_AA,4)
        A=(ov[...,None]/255.)*min(1,ln*1.3)*.7;im=(im*(1-A)+255*A).astype(np.uint8)
    if 'v' not in _c or _c['v'].shape[0]!=H: Y,X=np.mgrid[0:H,0:W];_c['v']=(1-.14*np.clip(np.hypot((X/W-.5)*1.1,Y/H-.5)/.72,0,1)**2.6)[...,None].astype(np.float32)
    im=(im*_c['v']).astype(np.uint8);sm=cv2.resize(im,(W//4,H//4),interpolation=cv2.INTER_AREA);b=cv2.GaussianBlur(cv2.subtract(sm,(232,232,232,0)),(0,0),W/108);im=cv2.add(im,cv2.resize(cv2.convertScaleAbs(b,alpha=.4),(W,H)))
    for a,b,tx,sz,co,yy,rot in TXT:
        if a<=t<b:
            q=1 if a<0 else seg(t,a,a+.2);k=(.4+.6*eo(q)+.12*math.sin(pi*q))*W/1080
            if tx=='WHERE?': k*=1+.035*math.sin((t-a)*14)
            al=1-seg(t,b-.08,b);M_=cv2.getRotationMatrix2D((650,260),-rot,k);M_[:,2]+=np.array([W*.5-650,H*yy-260]);q=cv2.warpAffine(text(tx,sz,co),M_,(W,H),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR);h=int(H*.36);A=q[:h,:,3:]/255*al;im=im.copy();im[:h]=(im[:h]*(1-A)+q[:h,:,:3]*A).astype(np.uint8)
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
