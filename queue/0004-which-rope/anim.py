import os,sys,math,subprocess,numpy as np,cv2
import props
from props import tube,F as FONT
from PIL import Image,ImageDraw,ImageFont
import scene as s
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,norm
FPS=30;TEND=17.0;NF=510;H_=HERO|CAST|NOFOG
c01=lambda x:min(1.,max(0.,x)); seg=lambda t,a,b:c01((t-a)/(b-a)); io=lambda x:x*x*(3-2*x); eo=lambda x:1-(1-x)**3
def keys(t,k):
    if t<=k[0][0]: return k[0][1]
    for (a,x),(b,y) in zip(k,k[1:]):
        if t<=b: return x+(y-x)*io((t-a)/(b-a))
    return k[-1][1]
# --- the clock: snips, hits ---
S=dict(cactus=2.70,anvil=5.40,whale=9.70,duck=13.40)
HIT=dict(cactus=3.12,anvil=5.86,whale=11.05)
EGG0,EGG1,UPT,PAN=15.22,15.60,16.12,16.50
COL=[-1.2,-.4,.4,1.2];PEG=dict(duck=0,cactus=1,whale=2,anvil=3);TO=dict(cactus=0,duck=1,anvil=2,whale=3);ORDER=['duck','cactus','whale','anvil']
YW=4.12;YC=1.74;ZR=-.17
# --- the tangle: x slots from the pegs up to the pulleys (one real solution, every rope can be followed) ---
WAY=dict(duck=[-1.2,-.42,1.16,.42,-.4],cactus=[-.4,-1.18,-.42,-1.16,-1.2],whale=[.4,1.18,.40,1.18,1.2],anvil=[1.2,.42,-1.16,-.40,.4])
LV=[1.90,2.15,2.43,2.71,2.96]
def smooth(P,n=26):
    P=np.array(P,float);Q=np.vstack([2*P[0]-P[1],P,2*P[-1]-P[-2]]);o=[]
    for i in range(1,len(Q)-2):
        u=np.linspace(0,1,n,endpoint=False)[:,None];a,b,c,d=Q[i-1:i+3];o.append(.5*(2*b+(c-a)*u+(2*a-5*b+4*c-d)*u*u+(3*b-a-3*c+d)*u**3))
    return np.vstack(o+[P[-1:]])
def resample(P,st=.028):
    s_=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))];n=max(3,int(s_[-1]/st));q=np.linspace(0,s_[-1],n);return np.stack([np.interp(q,s_,P[:,k]) for k in range(3)],1),q
PATH={}
for k,n in enumerate(ORDER):
    w=WAY[n];z=[[0,.05,-.05,.05,0],[0,-.05,.05,-.05,0],[0,.05,-.03,.0,0],[0,-.05,.05,.0,0]][k]
    P=[[w[0],1.46,ZR],[w[0],1.75,ZR]]+[[x,y,ZR+.02+q] for x,y,q in zip(w,LV,z)]+[[w[-1],3.3,-.12],[w[-1],YW if n!='whale' else 7.5,-.10]]
    P,q=resample(smooth(P));PATH[n]=(P,q,float(np.interp(YC,P[:14,1],q[:14])))
RING=dict(cactus=(.245*1.15,.24*1.15),duck=(.345*.92,.40*.92),anvil=(.21*.98,.20*.98))   # radius, height on the item
REST=dict(cactus=3.02,duck=2.98,anvil=3.10)
G_=26.
def drop(n,t):
    a=t-S[n]-.07
    if a<=0 or n=='duck': return 0.
    return .5*G_*a*a
LAND=dict(cactus=1.27,anvil=.98)
for n in LAND: HIT[n]=S[n]+.07+math.sqrt(2*(REST[n]-LAND[n])/G_)
def swing(n,t): k=dict(cactus=0,duck=1,anvil=2,whale=3)[n];return .035*math.sin(t*2*math.pi*2/17*3+k*1.9)*(1.25 if n=='duck' else 1)
def ropes(t):
    o=[]
    for k,n in enumerate(ORDER):
        P,q,sc=PATH[n];cut=t>=S[n];a=t-S[n]
        st=P[q<=sc] ;ln=dict(shade=(.74,.66,.72),line=2.9,rim=.2)
        if cut:
            st=st.copy();e=(np.arange(len(st))/len(st))**2;st[:,0]+=e*(.13*(1-math.exp(-a*9))+.06*math.exp(-a*5)*math.sin(a*34));st[:,1]-=e*.10*(1-math.exp(-a*7))
            tube(s.L,'stub%d'%k,st,.036);o.append(I('stub%d'%k,np.eye(4),flags=H_,**ln))
        d=drop(n,t);fall=0
        if n=='whale':
            M_=P[q>=(sc+max(0,a-.10)**2*16 if cut else 0)]
            if len(M_)<4: continue
        else:
            r,hy=RING[n];ang=swing(n,t);end=np.array([COL[TO[n]],REST[n]+hy-d,.08])
            if n!='duck' or not cut: L0=YW-end[1];end=np.array([COL[TO[n]]+L0*math.sin(ang),YW-L0*math.cos(ang),.08])
            hit=HIT.get(n,S[n]+.10)
            if cut and t>hit: fall=t-hit;d=drop(n,hit);end[1]=REST[n]+hy-d
            M_=P[q>=(sc+d if cut else 0)]
            arc=np.array([[COL[TO[n]],YW+.10*math.sin(u),-.10*math.cos(u)] for u in np.linspace(.3,math.pi-.2,7)])
            Ln=np.linspace([COL[TO[n]],YW,.09],end,max(4,int((YW-end[1])/.10)));M_=np.vstack([M_,arc,Ln])
        if cut and not fall and len(M_)>8:
            e=np.exp(-np.arange(len(M_))/11.);M_=M_.copy();M_[:,0]+=e*.10*math.sin(t*44+1)
        if fall:
            i=np.arange(len(M_))/len(M_);M_=M_.copy();M_[:,1]-=.5*17*np.maximum(0,fall-.10*(1-i))**2;M_[:,0]+=.07*np.sin(i*13+fall*9)*min(1,fall*4);M_[:,2]-=.05
            if M_[:,1].max()<-.2: continue
        M_,_=resample(M_,.03);tube(s.L,'rope%d'%k,M_,.036,s0=(sc+d) if cut else 0);o.append(I('rope%d'%k,np.eye(4),flags=H_ if not fall else H_&~HERO,**ln))
    return o
# --- crocodile ---
C0=dict(x=0,y=0,z=.42,yaw=.8,sq=1,sx=None,lean=0,tilt=0,hp=0,hy=0,hr=0,open=.05,gx=0,gy=0,ps=1,blink=0,lid=0,wag=0,body=1,A=None,B=None)
CS=(.62,.62,.78)
def croc(p):
    o=[];sq=p['sq'];sx=p['sx'] or 1/math.sqrt(sq);f=dict(shade=CS,line=4.2,flags=H_,rim=.45);root=T(p['x'],p['y'],p['z'])@R(roty(p['yaw']))@R(rotx(p['lean'])@rotz(p['tilt']))@Sc(sx,sq,sx)
    if p['body']: o+=[I('cbody',root,**f),I('ctail',root@T(0,0,-.10)@R(roty(p['wag'])),**f)]
    h=root@T(0,.86,.03)@R(roty(p['hy'])@rotx(p['hp'])@rotz(p['hr']))@Sc(1.12);op=p['open'];u=h@R(rotx(-.42*op));j=h@R(rotx(.62*op))
    o+=[I('chead',u,**f),I('cteeu',u,shade=(.85,.85,.95),line=2.4,flags=H_,rim=0),I('cjaw',j,**f),I('cteel',j,shade=(.85,.85,.95),line=2.4,flags=H_,rim=0)]
    if op>.12: o+=[I('ctong',j@T(0,.012,0)@R(rotx(-.10*op)),shade=(.86,.7,.8),line=2.2,flags=H_,rim=0,spec=.3),I('limb',h@T(0,.0,.03)@Sc(.165,.15*min(1,op*1.3),.13),col=(1.5,.13,.30),shade=(.7,.6,.7),line=0,flags=H_|NOINK,rim=0)]
    eh=max(.07,1-p['blink'])
    for q in(-1,1):
        e=u@T(q*.115,.268,.098)@R(roty(q*.28)@rotx(-.10));o.append(I('ball',e@Sc(.078,.088*eh,.050),shade=(.86,.86,.97),line=3.0,flags=H_,rim=0))
        if eh>.25:
            g=e@T(p['gx']-q*.010,p['gy']*eh,.034);ps=p['ps'];K=dict(line=0,flags=H_|NOINK|FLAT);o+=[I('ball',g@Sc(.041*ps,.054*eh*ps,.024),col=(.12,.09,.13),shade=(1,1,1),**K),I('ball',g@T(-.012*ps,.020*ps,.021)@Sc(.0145*ps,.017*ps,.008),**K)]
        if p['lid']>0: o.append(I('limb',e@T(0,.062-.045*p['lid'],.004)@R(rotz(-q*.42*p['lid']))@Sc(.094,.036+.02*p['lid'],.062),col=(.86,.9,.88),shade=CS,line=2.6,flags=H_,rim=.2))
    for q,nm,tg in((1,'armL',p['A']),(-1,'armR',p['B'])):
        if tg is None: continue
        a=(root@np.array([q*.17,.60,.03,1]))[:3] if p['body'] else np.array(p['from']);b=np.array(tg,float);m=(a+b)/2+np.array([.10*np.sign(b[0]-a[0]+1e-6),-.07,.06]);P=smooth([a,m,b],12);tube(s.L,nm,P,np.linspace(.068,.052,len(P)),'arm');o+=[I(nm,np.eye(4),**f),I('limb',T(*b)@Sc(.078),**f)]
    return o
def scissors(x,y,z,d,op,rot=0):
    A=T(x,y,z)@R(rotz(rot))@Sc(d,1,1);o=[]
    for q in(1,-1):
        B=A@T(0,0,q*.014)@R(rotz(q*op*.52))@Sc(1,q,1);o+=[I('blade',B,shade=(.66,.70,.88),line=2.8,flags=H_,spec=.6,rim=.2),I('grip',B,shade=(.80,.52,.66),line=3.2,flags=H_,spec=.4)]
    return o+[I('screw',A@T(0,0,.03),line=2,flags=H_)]
hand=lambda x,y,z,d,rot=0:(x-d*.29*math.cos(rot),y-.02-d*.29*math.sin(rot),z+.03)
def scx(t):   # where the scissors are (pivot x), facing, how far open
    P0,P1,P2,P3=COL;o=.24
    x=keys(t,[(0,P0+o),(1.02,P0+o),(1.42,P2-o),(1.90,P2-o),(2.28,P1-o),(3.30,P1-o),(3.9,P1-o),(4.45,P2-o),(4.72,P2-o),(5.02,P3-o),(6.9,P3-o),(7.4,P0+.42),(7.75,P0+o),(8.12,P0+o),(8.50,P2-o),(8.98,P2-o),(9.0,P2-o)])
    d=-1 if t<1.20 or 7.10<t<8.30 else 1
    op=keys(t,[(0,1),(.30,1),(.42,.42),(.56,1),(.98,1),(1.1,.5),(1.5,1),(1.68,.42),(1.84,1),(2.36,1),(S['cactus']-.07,1.18),(S['cactus'],0),(3.0,.1),(4.0,.3),(4.5,1),(4.62,.42),(4.76,1),(5.1,1),(S['anvil']-.07,1.18),(S['anvil'],0),(6.8,.1),(7.8,1),(7.92,.42),(8.04,1),(8.6,1),(9.55,1),(S['whale']-.07,1.2),(S['whale'],0),(11,.15)])
    return x,d,op
def crocpose(t):
    p=dict(C0);x,d,op=scx(t);bob=0
    # body x: under its own guess, always one column off, so that the falling thing finds it
    p['x']=keys(t,[(0,-.40),(1.05,-.42),(1.45,-.22),(1.88,-.25),(2.28,-1.14),(4.0,-1.14),(4.45,-.35),(4.72,-.35),(5.02,.40),(6.95,.40),(7.45,-.40),(8.1,-.42),(8.45,-.20),(12,-.20)])
    v=abs(p['x']-crocx(t-.05)) if t>.05 else 0
    if v>.004: bob=.055*abs(math.sin(t*19));p['tilt']=.07*math.sin(t*19)
    p['y']=bob;p['yaw']=keys(t,[(0,-.62),(1.08,-.62),(1.34,.72),(2.0,.72),(2.3,.80),(7.05,.80),(7.35,-.62),(8.15,-.62),(8.42,.66)]);p['wag']=.30*math.sin(t*5.2)
    p['hp']=keys(t,[(0,-.42),(.9,-.30),(1.3,-.12),(1.7,-.35),(2.3,-.16),(S['cactus'],-.10),(S['cactus']+.14,-.80),(HIT['cactus'],-.80)]);p['gy']=.026;p['gx']=.012*d
    p['open']=keys(t,[(0,.42),(.42,.20),(.7,.42),(1.4,.2),(2.3,.30),(S['cactus'],.12),(S['cactus']+.14,1.05),(HIT['cactus'],1.1)]);p['lid']=.55
    a=t-HIT['cactus']
    if a>=0:  # cactus lands on its head
        p['sq']=1-.42*math.exp(-a*13)*math.cos(a*34);p['hp']=keys(a,[(0,-.5),(.06,.18),(.35,-.05),(.9,.02)]);p['open']=keys(a,[(0,.6),(.10,.02),(.24,1.05),(.80,.95),(.95,.12),(1.5,.15)]);p['lid']=0 if a<.85 else .7
        p['ps']=.55 if a<.85 else 1;p['gx']=0 if a<.85 else p['gx'];p['gy']=.02
        if .16<a<.88: u=(a-.16)/.72;p['y']=.34*abs(math.sin(u*math.pi*2));p['hr']=.12*math.sin(a*50);p['tilt']=.10*math.sin(a*42)
    if t>4.4: p['hp']=keys(t,[(4.4,.02),(4.7,-.08),(S['anvil'],-.05),(S['anvil']+.14,-.62),(HIT['anvil'],-.62)]);p['open']=keys(t,[(4.4,.12),(5.0,.28),(S['anvil'],.12),(S['anvil']+.14,1.0),(HIT['anvil'],1.05)]);
    a=t-HIT['anvil']
    if a>=0:  # flat
        p['sq']=keys(a,[(0,.55),(.04,.24),(.60,.24),(.74,1.38),(.86,.80),(.98,1.12),(1.1,1)]);p['sx']=keys(a,[(0,1.1),(.04,1.34),(.60,1.34),(.74,.86),(.86,1.10),(.98,.96),(1.1,1)]);p['open']=.05 if a<.7 else keys(a,[(.7,.5),(1.2,.2)]);p['hp']=.05;p['lid']=0 if a<1.3 else .5;p['ps']=.6 if a<.9 else 1
        if a<1.25: p['gx']=.03*math.cos(a*17);p['gy']=.03*math.sin(a*17);p['hr']=.10*math.sin(a*12) if a>.7 else 0
        p['blink']=1 if .30<a<.36 else 0
    if t>7.3:
        p['hp']=keys(t,[(7.3,.05),(7.7,-.18),(8.2,-.18),(8.5,-.12),(8.75,-.50),(9.05,-.50),(9.3,-.12),(S['whale'],-.08),(S['whale']+.16,-.80),(10.55,-.80),(10.8,-.92)])
        p['open']=keys(t,[(7.3,.10),(8.6,.10),(9.05,.05),(9.25,.42),(S['whale'],.35),(S['whale']+.14,1.1),(10.40,1.1),(10.62,.45),(10.9,.62)])
        p['lid']=keys(t,[(7.3,.4),(8.7,.4),(8.8,1),(9.7,.9),(9.85,.2),(10.4,0)]);p['gx']=keys(t,[(8.3,.012),(8.7,-.02),(9.05,-.02),(9.15,.014)]);p['ps']=keys(t,[(10.45,1),(10.65,.45)]);p['gy']=.028
        if 9.18<t<9.55: p['y']=.02*abs(math.sin(t*30))
        if t>10.7: p['tilt']=.03*math.sin(t*70)
    rot=0;y=YC
    up=keys(t,[(S['cactus'],0),(S['cactus']+.16,1),(3.95,1),(4.4,0),(S['anvil'],0),(S['anvil']+.16,1),(7.2,1),(7.6,0),(S['whale'],0),(S['whale']+.18,1)])
    hx,hy,hz=hand(x,y,ZR+.10,d);rx=p['x']+(.40 if d>0 else -.40);ry=.50+p['y'];bx=x+(rx-x)*up;by=y+(ry-y)*up;bz=ZR+.10+(.72)*up;rot=-.5*up*d
    if HIT['anvil']-.02<t<HIT['anvil']+.62: by=.10
    p['sc']=(bx,by,bz,d,op,rot);p['A' if d>0 else 'B']=hand(bx,by,bz,d,rot)
    o_=np.array([p['x']+(-.36 if d>0 else .36),.42+p['y'],p['z']+.22]);u=up if not(HIT['cactus']<t<4.1) else 1
    if S['cactus']+.1<t<HIT['cactus'] or S['anvil']+.1<t<HIT['anvil'] or S['whale']+.1<t<HIT['whale']: o_=o_+np.array([0,.34+.03*math.sin(t*16),0])
    if HIT['cactus']+.12<t<HIT['cactus']+.88: o_=o_+np.array([.04*math.sin(t*60),.42,0])
    if HIT['anvil']<t<HIT['anvil']+.62: o_[1]=.08
    p['B' if d>0 else 'A']=tuple(o_);return p
def crocx(t): return keys(t,[(0,-.40),(1.05,-.42),(1.45,-.22),(1.88,-.25),(2.28,-1.14),(4.0,-1.14),(4.45,-.35),(4.72,-.35),(5.02,.40),(6.95,.40),(7.45,-.40),(8.1,-.42),(8.45,-.20),(12,-.20)])
def croclate(t):   # flat under the whale, one arm and a head
    o=[];e=io(seg(t,12.05,12.45))
    if e>0:
        x=keys(t,[(12.05,-.30),(12.5,-.62),(12.95,-.62),(13.12,COL[0]+.24)]);y=keys(t,[(12.05,.55),(12.42,1.30),(12.95,1.30),(13.12,YC),(13.6,YC),(14.0,1.42),(15.60,1.42),(15.95,1.16)]);x=x if t<13.6 else keys(t,[(13.6,x),(14.0,-.66),(15.6,-.66),(15.95,-.72)])
        op=keys(t,[(12.45,.2),(12.55,1),(12.66,.05),(12.78,1),(12.90,.05),(13.02,1),(S['duck']-.07,1.2),(S['duck'],0),(14,.1)]);z=keys(t,[(12.95,.75),(13.12,ZR+.10),(13.6,ZR+.10),(14.,.75)]);rot=keys(t,[(12.4,-.9),(12.95,-.9),(13.12,0),(13.6,0),(14.,-.75),(15.6,-.75),(15.95,.75)])
        A=hand(x,y,z,-1,rot)
        p=dict(C0);p.update(x=-.30-.10*io(seg(t,12.6,12.9)),y=-.80,z=.86,yaw=-.80,body=0,B=A,**{'from':(-.20,.72,.62)});h=seg(t,13.42,13.62)
        p['x']+=.55*(1-eo(seg(t,12.5,12.85)));p['hp']=keys(t,[(12.8,0),(13.45,0),(13.62,-.42),(14.0,-.40),(14.3,-.16),(15.5,-.16),(EGG1,-.16),(EGG1+.05,.10),(16,.03)]);p['open']=keys(t,[(12.8,.06),(13.45,.12),(13.62,1.0),(14.05,1.0),(14.35,.30),(EGG1,.30),(EGG1+.06,.0)]);p['y']+=.05*(h)*(1-seg(t,EGG1,EGG1+.05))
        p['lid']=keys(t,[(13.3,.8),(13.6,.2),(14.1,0)]);p['ps']=keys(t,[(13.9,1),(14.1,.5)]);p['gy']=keys(t,[(13.4,0),(13.6,.034),(EGG1,.034),(EGG1+.05,0)]);p['blink']=1 if 14.42<t<14.48 or 14.62<t<14.68 else keys(t,[(EGG1,0),(EGG1+.04,.95)]) if t<EGG1+.2 else keys(t,[(EGG1+.2,.95),(EGG1+.3,.3),(EGG1+.4,1)])
        if 14.4<t<EGG1: p['hr']=.02*math.sin(t*55)
        o+=croc(p)+scissors(x,y,z,-1,op,rot)
    return o
# --- things that fall ---
def ringi(n,A,ex=1.): r,h=RING[n];return I('ringr',A@T(0,h,0)@Sc(r*ex,r*1.1,r),shade=(.74,.66,.72),line=2.9,flags=H_,rim=.2)
def items(t):
    o=[];f=dict(line=3.6,flags=H_,shade=(.66,.70,.78),rim=.35)
    # cactus
    n='cactus';d=drop(n,t);cx=COL[0]
    def cac(A): return [I('cactus',A,**f),I('cspin',A,shade=(.85,.8,.85),line=1.3,flags=H_,rim=0),I('pot',A,line=3.6,flags=H_,shade=(.74,.62,.72)),I('ringr',A@T(0,.245,0)@Sc(.245,.25,.245),shade=(.74,.66,.72),line=2.6,flags=H_)]
    if t<HIT[n]:
        L0=YW-REST[n]+d;fl=io(seg(t,S[n]+.08,HIT[n]-.02));z=.08+RING[n][0]+.10*fl;A=T(cx,YW,z)@R(rotz(swing(n,t)))@T(0,-L0,0)@Sc(1.15);A=A@T(0,.4,0)@R(rotz(math.pi*fl))@T(0,-.4,0);o+=cac(A)
    elif t<HIT['anvil']+.9:
        a=t-HIT['anvil'];p=crocpose(min(t,HIT['anvil']-.01))
        root=T(p['x'],p['y'],p['z'])@R(roty(p['yaw']))@R(rotx(p['lean'])@rotz(p['tilt']))@Sc(1,p['sq'],1)@T(0,.86,.03)@R(rotx(p['hp'])@rotz(p['hr']))
        if a<0: o+=cac(root@T(0,.98+.0,-.03)@R(rotx(.10)@rotz(math.pi+.12))@Sc(1.05))
        else: o+=cac(T(p['x']-1.2*a*1.6,1.35+4.6*a-9*a*a,p['z']+.8*a)@R(rotz(math.pi+a*9))@T(0,-.4,0)@Sc(1.05))
    # anvil
    n='anvil';d=drop(n,t);A=None;fa=dict(shade=(.62,.62,.84),line=4.0,flags=H_,spec=.4,rim=.5)
    if t<HIT[n]: L0=YW-REST[n]+d;A=T(COL[2],YW,.30+.12*seg(t,S[n],HIT[n]))@R(rotz(swing(n,t)))@T(0,-L0,0)@Sc(.98)
    else:
        a=t-HIT[n]
        if a<.60: y=keys(a,[(0,LAND[n]),(.04,.27),(.10,.31),(.16,.27)]);A=T(COL[2],y,.42)@Sc(.98)
        elif a<1.35: b=a-.60;y=.27+7.4*b-9.5*b*b;A=T(COL[2]+3.0*b,y,.42+.7*b)@R(rotz(-b*8))@Sc(.98)
    if A is not None: o+=[I('anvil',A,**fa),ringi(n,A)]
    # whale
    if t>HIT['whale']-.30:
        a=t-HIT['whale'];y=max(0,-a*26) if a<0 else 0;sq=1 if a<0 else 1-.40*math.exp(-a*6.5)*math.cos(a*21);bl=1 if (11.9<t<12.0 or 13.9<t<14.0 or 15.1<t<15.2) else 0;br=.012*math.sin(t*5)
        W=T(.56,y,.55)@R(roty(.22))@Sc(.86/math.sqrt(sq),.86*sq*(1+br),.86/math.sqrt(sq));fw=dict(shade=(.62,.66,.86),line=4.6,flags=H_,rim=.45);o.append(I('whale',W,**fw));o.append(I('ringr',W@T(.42,.80,0)@R(rotz(math.pi/2))@Sc(.80,.55,.80),shade=(.74,.66,.72),line=3,flags=H_,rim=.2))
        o.append(I('wfin',W@T(-.12,.52,.74)@R(rotx(-.75)@rotz(.35+.25*math.sin(t*6)*math.exp(-max(0,a-1.2)*0)*.4)),**fw))
        e=W@T(-.80,.90,.60)@R(roty(-.50)@rotx(-.06));o.append(I('ball',e@Sc(.085,.10*max(.08,1-bl),.05),shade=(.86,.86,.97),line=3,flags=H_,rim=0))
        if not bl: K=dict(line=0,flags=H_|NOINK|FLAT);o+=[I('ball',e@T(-.012,-.004,.034)@Sc(.050,.064,.024),col=(.12,.09,.13),**K),I('ball',e@T(-.026,.022,.056)@Sc(.018,.021,.008),**K)]
        if a<0 or a<.5: pass
    # egg
    if t>=EGG0:
        x,y=EGGX,DUCKY(EGG0)-.02;a=t-EGG0;y1=.24
        if t<EGG1: u=a/(EGG1-EGG0);o.append(I('egg',T(x,y+(y1-y)*u*u,.98)@R(rotz(a*3)),line=3,flags=H_,shade=(.84,.80,.86),spec=.5))
        else:
            b=t-EGG1;w=1-.5*math.exp(-b*14);o+=[I('yolk',T(x+.03,.215,1.05)@Sc(.17*w,.038,.15*w),col=(1,1,1),line=2.6,flags=H_,shade=(.9,.7,.7),spec=.6),I('yolk',T(x+.03,.24,1.07)@Sc(.075,.055,.07),line=2,flags=H_,shade=(.9,.7,.7),spec=.8)]
            if b<.8:
                for i in range(9): r=RN[30,i];v=np.array([(r[0]-.5)*2.6,1.2+1.8*r[1],.3+r[2]]);q=np.array([x,.22,1.])+v*b+np.array([0,-4.5*b*b,0]);o.append(I('crumb',T(*q)@R(roty(r[3]*6+b*9)@rotx(b*11))@Sc(.022+.02*r[4],.006,.025),col=(1,.98,.92),line=1.6,flags=H_|NOSHADOW,rim=0))
    return o
EGGX=-.80
def DUCKY(t): return keys(t,[(S['duck'],REST['duck']),(S['duck']+.18,REST['duck']-.16),(S['duck']+.5,REST['duck']-.35),(14.6,1.98),(UPT-.12,1.95),(UPT,1.80)])+(.05*math.sin((t-S['duck'])*9)*seg(t,S['duck']+.2,S['duck']+.6))+(9*max(0,t-UPT)**1.6)
def duck(t):
    p=dict(s.P0);p['x']=0;n='duck';p['yaw']=.34+.10*math.sin(t*1.48);fly=seg(t,S[n],S[n]+.12)
    p['gy']=-.022;p['hp']=.16;p['gx']=-.010;p['open']=0;p['wing']=.10+.04*math.sin(t*4.4)
    k=lambda *a:keys(t,a)
    # calm, a little too calm
    p['blink']=max(1 if a<t<a+.09 else 0 for a in(.62,2.05,4.3,7.0,8.05,12.25))
    p['gx']=k((0,-.012),(1.05,-.012),(1.4,.012),(2.2,-.014),(4.2,-.016),(4.6,.010),(5.2,.016),(6.8,.016),(7.4,-.012),(8.2,-.012),(8.5,.01),(11.4,.014),(12.3,.012),(12.7,-.014),(13.3,-.014))
    for h in(HIT['cactus'],HIT['anvil']):   # quacks with laughter
        a=t-h-.30
        if 0<a<.80: p['open']=.42*abs(math.sin(a*11.8));p['hp']=.05;p['blink']=.80;p['sq']=1+.035*math.sin(a*23.6);p['wing']=.35+.15*math.sin(a*23)
    if 8.40<t<9.12:   # points at the right answer
        x=io(seg(t,8.40,8.52))*(1-io(seg(t,8.98,9.12)));p['wing']=.10;p['point']=x;p['open']=.40*max(0,math.sin((t-8.50)*14)) if t<8.95 else 0;p['gx']=-.016;p['hp']=.12
    if 10.15<t<S['whale']+4: # looks up, looks down, shuts its eyes
        p['hp']=k((10.15,.16),(10.32,-.40),(10.62,-.40),(10.76,.18),(11.5,.10));p['gy']=k((10.15,-.022),(10.32,.024),(10.62,.024),(10.76,-.022));p['ps']=k((10.2,1),(10.36,.62),(11.3,.62),(11.6,1));p['blink']=k((10.86,0),(10.93,1),(11.30,1),(11.42,0)) if t<11.5 else p['blink'];p['wing']+=k((10.8,0),(10.95,.35),(11.3,.35),(11.6,0))
    G=None
    if t<S[n]:
        a=t-HIT['whale'];bounce=.10*math.exp(-a*3)*math.sin(a*15) if a>0 else 0
        L0=YW-REST[n];G=T(COL[1],YW,.08+RING[n][0])@R(rotz(swing(n,t)))@T(0,-L0+bounce,0)@Sc(.92)
    else:
        a=t-S[n];x=k((S[n],COL[1]),(14.7,EGGX));p['wing']=.55+.75*math.sin(a*2*math.pi*7.5)*fly;p['hp']=k((S[n],.16),(S[n]+.25,.20),(14.25,.20),(14.45,0),(15.0,0),(15.15,.22),(16.1,.2),(16.2,-.3));p['yaw']=k((S[n],.3),(14.2,-.25),(14.45,.10),(15.05,.10),(15.2,-.15));p['gy']=k((14.25,-.022),(14.45,0),(15.0,0),(15.15,-.022));p['gx']=k((S[n],-.01),(14.4,0));p['blink']=1 if 14.72<t<14.80 else 0
        p['sq']=k((EGG0-.16,1),(EGG0-.05,.84),(EGG0+.05,1.12),(EGG0+.2,1),(UPT-.12,1),(UPT,.82),(UPT+.12,1.2));p['open']=k((EGG1+.10,0),(EGG1+.18,.5),(EGG1+.30,0))
        if t>EGG0-.2: p['blink']=1 if EGG0-.12<t<EGG0+.02 else p['blink']
        G=T(x,DUCKY(t),.08+RING[n][0]+.35*seg(t,S[n],14.6))@R(rotz(.05*math.sin(a*5)))@Sc(.92)
    pt=p.pop('point',0);o=s.duck(p)
    if pt:   # the wing on the screen's left points down at rope 1
        for q in o:
            if q['mesh']==s.ID['wing'] and q['m'][3]<0: b=np.eye(4);b[:3]=q['m'].reshape(3,4);c=b[:3,3].copy();b=T(*c)@R(rotz(-.75*pt))@Sc(1+.75*pt)@T(*-c)@b;q['m']=b[:3].ravel()
    if fly:
        for q in o:
            if q['mesh']==s.ID['wing']: b=np.eye(4);b[:3]=q['m'].reshape(3,4);c=b[:3,3].copy();b=T(*c)@Sc(1+.6*fly)@T(*-c)@b;q['m']=b[:3].ravel()
    o.append(I('ringr',T(0,.40,-.015)@Sc(.325,.36,.355),shade=(.74,.66,.72),line=2.9,flags=H_,rim=.2))
    for q in o: b=np.eye(4);b[:3]=q['m'].reshape(3,4);q['m']=(G@b)[:3].ravel()
    return o
RN=np.random.default_rng(7).random((40,64,6))
def fx(t):
    o=[]
    for h,x,n,r0,z0 in((HIT['cactus'],-1.14,0,.0,.0),(HIT['anvil'],.40,14,.55,.10),(HIT['whale'],.55,26,1.5,.17)):
        a=(t-h)/.75
        if n and 0<a<1:
            for i in range(n): r=RN[n%30,i];an=i/n*6.283+r[0]*.4;rr=.25+r0*eo(a)*(.8+.5*r[1]);z=z0*(.6+.7*r[2])*math.sin(math.pi*min(1,a*1.02))**.7;o.append(I('puff',T(x+rr*math.cos(an)*1.15,.04+.30*a*r[3]+z*.4,.55+rr*math.sin(an)*.7)@R(roty(r[4]*6))@Sc(z),(1,1,1),(.86,.84,.94),2.2,NOFOG|NOSHADOW|HERO,rim=0,emis=.2))
    for n in S:   # snip sparks: little straws of rope
        a=t-S[n]
        if 0<=a<.45:
            for i in range(9): r=RN[33,i];x=COL[PEG[n]];v=np.array([(r[0]-.5)*2.4,.4+1.6*r[1],.4*r[2]]);q=np.array([x,YC,ZR+.1])+v*a+np.array([0,-4*a*a,0]);o.append(I('crumb',T(*q)@R(rotz(r[3]*6+a*14))@Sc(.034,.009,.009),col=(.96,.80,.52),line=1.4,flags=H_|NOSHADOW,rim=0))
    a=t-HIT['anvil']-.75
    if 0<a<.62:   # dizzy
        for i in range(4): an=a*7+i*1.571;o.append(I('ball',T(.40+.27*math.cos(an),1.50+.03*math.sin(an*2),.45+.27*math.sin(an))@Sc(.036),col=(1,.85,.25),shade=(.9,.7,.6),line=2.2,flags=H_|NOSHADOW,spec=.6))
    return o
def gantry():
    o=[I('frame',np.eye(4),shade=(.70,.62,.76),line=3.8,flags=H_,rim=.25)]
    for n in('cactus','duck','anvil'): o.append(I('wheel',T(COL[TO[n]],YW+.02,0)@Sc(1.05),line=3,flags=H_,shade=(.66,.66,.84)))
    for i in range(4): A=T(COL[i],1.42,-.10);o+=[I('tag',A,line=3.0,flags=H_,rim=0),I('dig%d'%(i+1),A@T(0,0,.03),line=0,flags=H_|NOINK|FLAT)]
    return o
def cam(t):
    k=lambda *a:keys(t,a);h1,h2,h3=HIT['cactus'],HIT['anvil'],HIT['whale']
    D=k((0,11.35),(2.0,11.1),(S['cactus'],10.9),(h1,10.9),(h1+.25,10.2),(3.9,10.2),(4.5,11.1),(S['anvil'],10.9),(h2,10.9),(h2+.25,10.1),(6.7,10.1),(7.4,11.1),(9.7,10.5),(10.1,10.9),(h3-.05,10.6),(h3+.12,11.3),(12.2,10.9),(13.3,10.5),(14.3,9.0),(15.5,8.7),(UPT,8.9),(TEND,11.35))
    x=k((h1,0),(h1+.25,-.13),(3.9,-.13),(4.5,0),(h2,0),(h2+.25,.10),(6.7,.10),(7.4,0),(12.2,0),(13.3,-.12),(14.3,-.28),(UPT,-.28),(TEND,0))
    y=k((0,2.25),(h1,2.25),(h1+.25,2.12),(3.9,2.12),(4.5,2.25),(h2,2.25),(h2+.25,2.08),(6.7,2.08),(7.4,2.25),(13.3,2.12),(14.3,1.62),(15.5,1.55),(UPT,1.6))
    sh=np.zeros(2)
    for h,am,q in((S['cactus'],4,18),(S['anvil'],4,18),(S['whale'],4,18),(S['duck'],4,18),(h1,16,11),(h2,30,8),(h3,64,5.5),(EGG1,5,14)):
        a=t-h
        if 0<a<1: sh+=am*math.exp(-a*q)*np.array([math.sin(a*83),math.cos(a*71)])
    return D,x,y,sh
_w={}
def world():
    if 'w' not in _w: _w['w']=[q for q in s.world(46,np.array([0,.72,11.]),6.371e6/(.3*46),0,s.GH/2/math.tan(.265)) if not(q['m'][11]>-1.3 and abs(q['m'][3])<3)]
    return _w['w']
def frame(t):
    D,x,y,sh=cam(t);pitch=-.137*(y/2.25)
    f=s.cam_frame([x,y,0],D,pitch,.0,.53,46,t=0,ext=4.4,shake=sh,light=(-.36,.80,.62));f.cloudT=1
    a=seg(t,10.15,HIT['whale']);bl=.95*io(a) if t<HIT['whale'] else .7*(1 if t<PAN else 1);f.blob[:]=(crocx(min(t,12)) if t<HIT['whale'] else .7,.45,.45+.9*a if t>10.1 else .42,bl if t>10.15 else .45)
    ins=world()+gantry()+ropes(t)+duck(t)+items(t)+fx(t)
    if t<HIT['whale']: p=crocpose(t);ins+=croc(p)+scissors(*p['sc'])
    else: ins+=croclate(t)
    im,he=s.render(f,ins);return im,he
_c={}
def text(lines):
    if lines not in _c:
        im=Image.new('RGBA',(1200,420),(0,0,0,0));d=ImageDraw.Draw(im);ink=(52,28,40,255);y=100
        for tx,sz,co in lines: d.text((600,y),tx,font=ImageFont.truetype(FONT,sz),anchor='mm',fill=co,stroke_width=max(12,sz//8),stroke_fill=ink);y+=int(sz*1.12)
        _c[lines]=np.asarray(im).astype(np.float32)
    return _c[lines]
W_=(255,255,255);Y_=(255,214,64)
TXT=[(-1,2.62,(('WHICH ROPE',86,W_),('DROPS THE DUCK?',86,Y_)),0),(7.45,9.62,(('50 / 50',132,Y_),),0),(14.30,16.2,(('DUCKS CAN FLY',98,Y_),),0)]
def compose(im,t):
    H,W=im.shape[:2]
    dark=.30*io(seg(t,10.35,HIT['whale']-.05)) if t<HIT['whale'] else .30*(1-seg(t,HIT['whale'],HIT['whale']+.12))
    if dark>0: im=(im*(1-dark*np.array([1,.95,.75]))).astype(np.uint8)
    sm=cv2.resize(im,(W//4,H//4),interpolation=cv2.INTER_AREA);b=cv2.GaussianBlur(cv2.subtract(sm,(222,222,222,0)),(0,0),W/108);im=cv2.add(im,cv2.resize(cv2.convertScaleAbs(b,alpha=.6),(W,H)))
    for a,b,l,_ in TXT:
        if a<=t<b:
            y=seg(t,a,a+.28);k=(1 if a<0 else (.4+.6*eo(y))+.16*math.sin(math.pi*y))*(1-.5*seg(t,b-.10,b));al=1-seg(t,b-.10,b);k*=W/1080
            q=cv2.warpAffine(text(l),np.float32([[k,0,W*.5-600*k],[0,k,H*(.118 if len(l)>1 else .125)-150*k]]),(W,H),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR);h=int(H*.4);A=q[:h,:,3:]/255*al;im=im.copy();im[:h]=(im[:h]*(1-A)+q[:h,:,:3]*A).astype(np.uint8)
    return im
def vblur(im,n,off):   # slide down by off pixels with a vertical blur of n pixels
    H=im.shape[0];p=cv2.copyMakeBorder(im,H,H,0,0,cv2.BORDER_REPLICATE)
    if n>2: p=cv2.blur(p,(1,int(n)|1))
    y=int(H-off);y=min(max(0,y),2*H);return p[y:y+H]
_f={}
def final(t):
    if t>=PAN:   # whip pan up, out of this scene and into the first frame
        u=(t-PAN)/(TEND-PAN);g=lambda v:v**2*.5/.5**1 if v<.5 else 0
        e=(2*u*u if u<.5 else 1-2*(1-u)**2);v=4*u if u<.5 else 4*(1-u);H=s.GH;off=e*2*H;n=v/(TEND-PAN)/FPS*H*2*.8
        if '0' not in _f or _f['0'].shape[0]!=H: _f['0']=compose(frame(0.)[0],0.)
        a=compose(frame(t)[0],t) if off<H else None;z=np.empty_like(_f['0']);b=_f['0']
        tall=np.vstack([b,sky2(b,a if a is not None else b),a if a is not None else b]);o=int(2*H-off)
        if n>2: tall=cv2.blur(tall,(1,int(n)|1),borderType=cv2.BORDER_REPLICATE)
        return tall[o:o+H]
    return compose(frame(t)[0],t)
def sky2(b,a):  # sky between the two scenes, matched to both edges
    H,W=b.shape[:2];top=np.array([232,246,252.]);x=np.linspace(0,1,H)[:,None,None];lo=a[:4].mean((0,1));up=b[-4:].mean((0,1));k=np.clip(x/.16,0,1);k=k*k*(3-2*k);m=top*(1-x)+lo*x;return np.clip(np.broadcast_to(up*(1-k)+m*k,b.shape),0,255).astype(np.uint8)
if __name__=='__main__':
    m=sys.argv[1]
    if m=='sheet':
        s.start(540,960);ts=[float(x) for x in sys.argv[3:]];n=len(ts);co=min(6,n);ro=(n+co-1)//co;w,h=(324,576);S_=Image.new('RGB',(w*co,h*ro))
        for i,t in enumerate(ts): S_.paste(Image.fromarray(final(t)).resize((w,h),Image.LANCZOS),(w*(i%co),h*(i//co)))
        S_.save(sys.argv[2])
    elif m=='still': s.start(1080,1920);Image.fromarray(final(float(sys.argv[3]))).save(sys.argv[2])
    elif m=='pv':
        a,b,st,o=int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]),sys.argv[5];s.start(540,960);os.makedirs(o,exist_ok=True)
        for i in range(a,b,st): cv2.imwrite(f'{o}/{i:04d}.jpg',cv2.cvtColor(final(i/FPS),cv2.COLOR_RGB2BGR),[1,90])
    else:
        a,b,o=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4];s.start(1080,1920);e=subprocess.Popen(f'ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s 1080x1920 -r {FPS} -i - -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -threads 1 {o}'.split(),stdin=subprocess.PIPE)
        for i in range(a,b): e.stdin.write(final(i/FPS).tobytes())
        e.stdin.close();assert e.wait()==0
