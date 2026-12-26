"""Under the fur. A crab barber shaves something enormous; every lock is one object that is cut, blown about and put on again."""
import os,sys,math,subprocess,numpy as np,cv2,glob
H0=os.path.dirname(os.path.abspath(__file__));sys.path.insert(0,H0)
import models as md
from PIL import Image,ImageDraw,ImageFont
import scene as s
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,norm,ID,IT
FONT=(glob.glob('/usr/share/fonts/**/ArchivoBlack-Regular.ttf',recursive=True)+['/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'])[0]
FPS=30;H_=HERO|CAST|NOFOG;pi=math.pi;V3=lambda *a:np.array(a,float)
c01=lambda x:min(1.,max(0.,x));seg=lambda t,a,b:c01((t-a)/(b-a));io=lambda x:x*x*(3-2*x);eo=lambda x:1-(1-x)**3;mix=lambda a,b,u:a+(b-a)*u
el=lambda a,w=20,d=6.5:0. if a<=0 else 1-math.exp(-a*d)*math.cos(a*w)
def keys(t,*k):
    if t<=k[0][0]: return k[0][1]
    for (a,x),(b,y) in zip(k,k[1:]):
        if t<=b: return x+(y-x)*io((t-a)/(b-a))
    return k[-1][1]
# ---------------- the clock ----------------
SNIP=[.10,.36,.62,.88, 1.62,1.86, 2.86,3.06,3.26];CONE,TREE=1.02,2.02
DOOR,KNOCK,OPEN,RUN,SLAM=3.34,[3.72,3.86,4.00],4.36,5.10,5.62
TOR,REV=6.10,7.55
TURN,WAKE,LOOK,ROAR,LEAP=8.65,9.05,10.15,10.55,11.15
BACK=11.62;OPEN2,SHUT2=12.35,13.75;NEXT=14.0;TEND=14.8
NF=int(round(TEND*FPS))
C0_=V3(0,1.74,.0);R0_=V3(.86,.86,.80)
# ---------------- crab ----------------
P0=dict(yaw=0,sq=1,tilt=0,lean=0,gx=0,gy=0,ps=1,blink=0,open=0,A=(.62,.62,.22),B=(-.62,.62,.22),da=(.2,1,.2),db=(-.2,1,.2),ca=.5,cb=.5,walk=0,lid=0,es=1,old=0)
S1=(.62,.62,.84)
def seg_(root,a,b,r,mesh='seg',**f):
    a=V3(*a);b=V3(*b);d=b-a;l=np.linalg.norm(d)+1e-6;y=d/l;x=norm(np.cross(y,V3(.1,.2,1)));z=np.cross(x,y);A=np.eye(4);A[:3,0]=x*r/.16;A[:3,1]=y*l;A[:3,2]=z*r/.16;A[:3,3]=a;return I(mesh,root@A,**f)
def crab(p,G):
    o=[];q=p['sq'];x=1/math.sqrt(q);col=(3.3,1.12,.78) if p['old'] else (1,1,1);f=dict(col=col,shade=S1,line=4.2,flags=H_,rim=.5)
    root=G@R(roty(p['yaw']))@R(rotx(p['lean'])@rotz(p['tilt']))@Sc(x,q,x);o.append(I('crab',root,**f))
    for k in(-1,1):
        for j in range(3): o.append(I('cleg',root@T(k*(.25+.03*(j==1)),.22,.13-.14*j)@R(roty((0 if k>0 else pi)+k*(.35-.35*j)*-1)@rotz(.22*math.sin(p['walk']+j*2.1+(k>0)*pi)*(p['walk']!=0))),**f))
        ex=root@T(k*.13,.58,.10);h=.22*p['es'];o.append(I('stalk',ex@R(rotz(-k*.16)@rotx(.15))@Sc(1,h,1),**f));e=ex@T(k*.035,h+.055,.035);bl=max(.08,1-p['blink'])
        o.append(I('ball',e@Sc(.112,.128,.10),shade=(.86,.86,.97),line=3.4,flags=H_,rim=0) if bl>.3 else I('blob',e@Sc(.114,.112,.102),col=tuple(md.BL/255*np.array(col)),shade=S1,line=3.4,flags=H_,rim=.4))
        if bl<=.3: o.append(I('blob',e@T(0,-.022,.088)@R(rotx(.25))@Sc(.082,.013,.022),col=(.10,.12,.28),shade=(1,1,1),line=0,flags=H_|NOINK|FLAT))
        if bl>.3:
            n=e@T(p['gx']-k*.012,p['gy'],.072);z=p['ps'];g=dict(line=0,flags=H_|NOINK|FLAT);o+=[I('ball',n@Sc(.052*z,.064*z*bl,.040),col=(.10,.08,.14),shade=(1,1,1),**g),I('ball',n@T(-.016*z,.024*z,.034)@Sc(.018*z,.021*z,.010),**g)]
        if p['lid']>0: o.append(I('blob',e@T(0,.085-.055*p['lid'],.0)@R(rotz(-k*.25))@Sc(.124,.070,.115),col=tuple(md.BL/255*np.array(col)),shade=S1,line=3,flags=H_,rim=.2))
    m=root@T(0,.385,.255);op=p['open']
    if op>.03: o+=[I('blob',m@T(0,-.075-.03*op,-.03)@R(rotx(.15))@Sc(.13+.05*op,.03+.115*op,.055),col=(.55,.10,.18),shade=(.8,.7,.8),line=3,flags=H_,rim=0),I('blob',m@T(0,-.115-.08*op,.008)@Sc(.075+.02*op,.045*op+.01,.028),col=(1,.48,.54),shade=(.9,.8,.9),line=0,flags=H_|NOINK,rim=0)]
    mc_=(1,1,1) if p['old'] else (.20,.15,.20)
    o.append(I('must',m@T(0,.03+.03*op,.02)@Sc(1.12),col=mc_,shade=(.78,.80,.92) if p['old'] else (.7,.7,.8),line=3,flags=H_,rim=.3))
    if p['old']: o.append(I('beard',m@T(0,-.05,-.02)@R(rotx(-.10+.25*op))@Sc(1.05),shade=(.78,.80,.92),line=3.4,flags=H_,rim=.3))
    for k,tg,dr,c in((1,p['A'],p['da'],p['ca']),(-1,p['B'],p['db'],p['cb'])):
        a=V3(k*.36,.40,.08);b=V3(*tg);mid=(a+b)/2+V3(k*.10,-.10,.05);o+=[seg_(root,a,mid,.052,**f),seg_(root,mid,b,.050,**f)]
        y=norm(V3(*dr));zf=V3(0,0,1.);xx=norm(np.cross(y,zf)+1e-6)*(1);A=np.eye(4);A[:3,0]=xx*k*-1*-1;A[:3,1]=y;A[:3,2]=np.cross(A[:3,0],y);A[:3,3]=b;W=root@A@Sc(1.28);o+=[I('clawA',W,**f),I('clawB',W@T(-.055,.20,.0)@R(rotz(.15+.95*c)),**f)]
    return o
# ---------------- the fur: N locks ----------------
N=560;rg=np.random.default_rng(6)
_i=np.arange(N)+.5;_y=1-2*_i/N;_a=_i*2.399963;_r=np.sqrt(1-_y*_y);DIR=np.stack([_r*np.cos(_a),_y,_r*np.sin(_a)],1);DIR=norm(DIR+rg.normal(size=(N,3))*.035)
LEN=rg.uniform(.86,1.18,N);TW=rg.uniform(-.5,.5,N);RND=rg.random((N,6));TINT=np.where((RND[:,0]<.33)[:,None],np.array([1.,.60,.20]),np.where((RND[:,0]<.72)[:,None],np.array([1.,.52,.16]),np.array([1.,.70,.32])))
# where the crab cuts: direction on the coat and how wide a bite
BITE=[(V3(.62,-.42,.66),.46),(V3(-.60,-.35,.72),.46),(V3(-.80,.25,.55),.44),(V3(.82,.22,.52),.46),(V3(.45,.74,.50),.50),(V3(-.30,.86,.40),.56),(V3(.18,.30,.94),.36),(V3(-.20,.10,.97),.40),(V3(.12,-.22,.97),.52)]
CUT=np.full(N,99.)
for h,(d,w) in zip(SNIP,BITE):
    m=(np.linalg.norm(DIR-norm(d),axis=1)<w)&(CUT>50);CUT[m]=h+RND[m,1]*.07
DOORD=(np.abs(DIR[:,0])<.52)&(DIR[:,1]>-.70)&(DIR[:,1]<.70)&(DIR[:,2]>.3);m=DOORD&(CUT>50);CUT[m]=SNIP[8]+RND[m,1]*.07
def smst(t,a,b): return np.clip((t-a)/(b-a),0,1)
def body(t):   # centre, radii, size of the locks of the whole coat, when it is one thing
    if t<WAKE-.05 and t>REV-.3: # a heap behind the chair
        b=.04*math.sin(t*3);return V3(0,.55,-1.55),V3(1.55,.95+b,.85),1.55
    if REV<t<BACK:
        u=el(t-WAKE,7.5,3.2);br=.03*math.sin(t*5);c=V3(0,mix(.55,2.10,u),-1.55);r=V3(mix(1.55,1.62,u),mix(.95,1.62+br,u),mix(.85,1.0,u))
        if t>ROAR: a=t-ROAR;k=1+.10*el(a,16,5);r=r*k;c=c+V3(.035*math.sin(a*70),.10*k,0)*(t<LEAP)
        if t>LEAP: v=seg(t,LEAP,BACK-.04);w=v*v;an=math.sin(pi*seg(t,LEAP,LEAP+.16));c=c+V3(0,-.35*an+.55*math.sin(pi*v),-.3*an)+w*V3(0,-.10,4.2);r=r*(1+.55*w)
        return c,r,1.7
    a=t-BACK if t>BACK else t+TEND-BACK;q=1+.16*math.exp(-a*5)*math.cos(a*19);b=.012*math.sin(t*2*pi/TEND*7);return C0_+V3(0,.80*(q-1),0),R0_*V3(1/math.sqrt(q)+b,q+b,1/math.sqrt(q)+b),1.
def coat(C,Rr): return C+DIR*Rr
def ballistic(t):
    a=np.clip(t-CUT,0,None)[:,None];p0=coat(C0_,R0_);v=DIR*V3(3.2,1.7,1.3)+np.stack([(RND[:,2]-.5)*1.6,1.6+1.8*RND[:,3],.0+(RND[:,4])*.7],1);p=p0+v*a+V3(0,-4.6,0)*a*a;fl=.07+.10*RND[:,5];p[:,1]=np.maximum(p[:,1],fl);a2=np.minimum(a[:,0],(v[:,1]+np.sqrt(v[:,1]**2+18.4*np.maximum(p0[:,1]-fl,0)))/9.2)[:,None];q=p0+v*a2;p[:,0]=q[:,0];p[:,2]=q[:,2];return p,a2[:,0]
def locks(t):
    """positions, directions of growth, spin, size"""
    if t<REV+.9 and t>=0:
        p,a=ballistic(t);d=DIR.copy();spin=a*(6+8*RND[:,2]);sz=np.ones(N);cut=t>=CUT
        sz=np.where(cut,.80,1.)
        if t>TOR-.12:
            a=t-TOR;u=smst(t,TOR+RND[:,1]*.42,TOR+.32+RND[:,1]*.42);u=u*u*(3-2*u);w=11.5;h=.15+3.7*((RND[:,3]+a*(.25+.35*RND[:,4]))%1);an=_a+w*a*(1+.25*RND[:,2])+0;rad=(.95+.75*RND[:,5])*(.75+.30*h/2)*(1+.15*math.sin(a*9))
            q=np.stack([rad*np.cos(an),h,rad*np.sin(an)*.92],1);p=p*(1-u[:,None])+q*u[:,None];spin=np.maximum(spin,u*a*14);td=np.stack([-np.sin(an),RND[:,0]*.4,np.cos(an)],1);d=norm(d*(1-u[:,None])+td*u[:,None]+1e-6);sz=sz*(1-u)+u*.95
        if t>REV-.05:
            C,Rr,k=body(REV+.5);z=smst(t,REV-.05+RND[:,1]*.25,REV+.45+RND[:,1]*.40);z=z*z*(3-2*z);q=coat(C,Rr);p=p*(1-z[:,None])+q*z[:,None]+np.stack([DIR[:,0]*1.2,1.3+0*z,0*z],1)*(np.sin(pi*z))[:,None];spin=spin*(1-z);sz=sz*(1-z)+k*z;d=norm(d*(1-z[:,None])+DIR*z[:,None]+1e-6)
        return p,d,spin*(t>=CUT.min()),sz,cut|(t>TOR+.1)
    C,Rr,k=body(t);p=coat(C,Rr);d=DIR.copy();sz=np.full(N,k);
    if t>=BACK:   # the coat closes again; the door stays open as long as they look out
        m=DOORD;o=io(seg(t,OPEN2-.22,OPEN2-.02))*(1-io(seg(t,SHUT2+.02,SHUT2+.20)));sz=np.where(m,1-o,sz)
    if WAKE+.35<t<BACK:
        o=io(seg(t,WAKE+.40,WAKE+.56));e=np.minimum(np.linalg.norm(DIR-norm(V3(.31,.34,.9)),axis=1),np.linalg.norm(DIR-norm(V3(-.31,.34,.9)),axis=1));sz=np.where(e<.235,sz*(1-o),sz)
        o=io(seg(t,ROAR-.04,ROAR+.06));e=np.hypot(DIR[:,0]/.60,(DIR[:,1]+.32)/.46);sz=np.where((e<1)&(DIR[:,2]>0),sz*(1-o),sz)
    return p,d,np.zeros(N),sz,np.zeros(N,bool)
def fur(t):
    p,d,sp,sz,loose=locks(t);wob=.10*np.sin(t*2*pi/TEND*34+_a*3)*(~loose);fl=np.where(loose,0,1.)
    y=norm(d+np.stack([0*fl,-.62*fl,.10*fl],1));y=norm(y+np.stack([wob*.6,0*wob,0*wob],1));z=norm(np.cross(np.cross(y,V3(0,1,0)+0*y)+1e-5,y));x=np.cross(y,z)
    # spin loose locks about a slanted axis
    c,s_=np.cos(sp),np.sin(sp);y2=y*c[:,None]+x*s_[:,None];x2=x*c[:,None]-y*s_[:,None];ct,st=np.cos(TW),np.sin(TW);x3=x2*ct[:,None]+z*st[:,None];z3=z*ct[:,None]-x2*st[:,None]
    keep=sz>.03;k=(.50*LEN*sz);a=np.zeros(N,IT);m=np.zeros((N,3,4),'f4');wd=k*np.where(loose,.66,1.)
    m[:,:,0]=x3*wd[:,None];m[:,:,1]=y2*(k*1.02)[:,None];m[:,:,2]=z3*wd[:,None];m[:,:,3]=p-y2*(k*.10)[:,None];a['mesh']=ID['lock'];a['flags']=H_;a['m']=m.reshape(N,12);a['col']=TINT;a['shade']=(.80,.60,.66);a['line']=2.6;a['rim']=.25
    return list(a[keep])
def core(t):
    o=[]
    if t<TOR+1.0:
        k=1-io(seg(t,TOR+.45,TOR+.95))
        if k>.02: b=body(0.)[1]*.97;o.append(I('coreh',T(*C0_)@R(roty(14*max(0,t-TOR)**2))@Sc(*(b*k)),shade=(.72,.58,.66),line=3,flags=H_,rim=.15))
    elif t>REV+.55:
        C,Rr,k=body(t)
        if t<BACK: o.append(I('core',T(*C)@Sc(*(Rr*.97)),shade=(.72,.58,.66),line=0,flags=H_|NOINK,rim=0))
        else: o.append(I('coreh',T(*C)@Sc(*(Rr*.97)),shade=(.72,.58,.66),line=3,flags=H_,rim=0))
    return o
def feet(t):
    if t>=BACK or t<TOR+.6:
        w=.25*math.sin(t*2*pi/TEND*18);return [I('foot',T(k*.34,.74,.74)@R(rotx(-.55+w*k)@roty(k*.2))@Sc(1.05),shade=(.86,.62,.74),line=3.6,flags=H_,rim=.2) for k in(-1,1)]
    return []
DP=C0_+V3(0,-.06*.86,.80)
def door(t):
    o=[];S=keys(t,(DOOR-.10,.01),(DOOR,1));a1=0
    if DOOR-.1<t<TOR+.75:
        a1=keys(t,(OPEN,0),(OPEN+.22,1.95),(SLAM-.06,1.95),(SLAM,0));S=min(1,S)*(1-io(seg(t,TOR+.45,TOR+.75)))
        for h in KNOCK: a1+=.05*math.exp(-abs(t-h)*40)
    elif OPEN2-.25<t<SHUT2+.3: a1=keys(t,(OPEN2,0),(OPEN2+.20,1.95),(SHUT2-.08,1.95),(SHUT2,0));S=io(seg(t,OPEN2-.24,OPEN2-.12))*(1-io(seg(t,SHUT2+.12,SHUT2+.26)))
    else: return o
    A=T(*DP)@Sc(max(.02,S));f=dict(line=3.4,flags=H_,rim=0);return [I('dfr',A,shade=(.74,.70,.84),**f),I('door',A@T(-md.DW/2,0,.02)@R(roty(-a1)),shade=(.60,.66,.80),**f)]
# ---------------- things that were in there ----------------
def things(t):
    o=[]
    if CONE<=t<TOR+.8:
        a=t-CONE;T1=.62;p=V3(-.70,1.40,.70);q=V3(-.86,0,1.62)
        if a<T1: u=a/T1;P_=p+(q-p)*u+V3(0,2.2*u*(1-u),0);rx=-6.2832*u*1;sq=1
        else: P_=q;rx=0;sq=1-.30*math.exp(-(a-T1)*11)*math.cos((a-T1)*28)
        k=1.05*min(1,.3+a*6);z=io(seg(t,TOR+.05,TOR+.7));P_=P_+V3(-3.5*z,2.5*z,0);o.append(I('cone',T(*P_)@R(rotz(-rx+z*9))@T(0,0,0)@Sc(k/math.sqrt(sq),k*sq,k/math.sqrt(sq)),shade=(.74,.62,.76),line=3.6,flags=H_,rim=.3))
    if TREE<=t<TOR+.9:
        a=t-TREE;e=el(a,17,4.6);z=io(seg(t,TOR+.05,TOR+.8));A=T(3.6*z,2.45+1.6*z,-.05)@R(rotz(.10*math.sin(a*15)*math.exp(-a*3)-z*4))@Sc(.52*(1.12-.12*e),.62*max(.04,e),.52*(1.12-.12*e));o+=[I('trunk',A,shade=s.SH,line=3.2,flags=H_,rim=.2),I('crown',A@T(0,2.15,0)@Sc(1.12),shade=(.62,.74,.72),line=3.6,flags=H_,rim=.3)]
        for i in range(3): an=i*2.1+.5;o.append(I('apple',A@T(.95*math.cos(an),1.9+.35*(i%2),.75*abs(math.sin(an))+.55)@Sc(.17),shade=(.7,.5,.65),line=2.4,flags=H_,rim=.3))
    return o
def crab_at(x,y,z,k): return T(x,y,z)@Sc(k)
def hop(t,L):   # L: list of (land time, x,y,z); parabola between places
    if t<=L[0][0]: return V3(*L[0][1:]),0,0
    for a,b in zip(L,L[1:]):
        if t<b[0]:
            d=min(.24,(b[0]-a[0])*.9);u=(t-(b[0]-d))/d
            if u<=0: return V3(*a[1:]),0,t-a[0]
            p=V3(*a[1:]);q=V3(*b[1:]);h=.30+.25*np.linalg.norm(q-p)*.5;return p+(q-p)*u+V3(0,4*h*u*(1-u),0),1,u
    return V3(*L[-1][1:]),0,t-L[-1][0]
KC=.84
SPOT_=[(.0,.46,.12,1.30),(.30,-.50,.12,1.30),(.56,-.56,.30,1.24),(.82,.50,.90,1.52),(1.56,.45,2.36,.66),(1.82,-.45,2.36,.66),(2.30,.60,.85,1.55),(2.80,.50,.95,1.28),(3.00,-.50,.95,1.28),(3.20,.46,.60,1.25),(3.42,.62,.10,1.40)]
def snipping(p,t,times,amp=1.):
    for h in times:
        a=t-h
        if -.10<a<.10: p['ca']=p['cb']=keys(a,(-.10,1.),(-.02,1.),(.015,0),(.10,.5))
def hero(t):
    p=dict(P0);k=KC;p['blink']=1 if any(h<t<h+.09 for h in(3.62,4.75,8.0)) else 0
    if t<DOOR+.08:
        P_,air,u=hop(t,SPOT_);side=1 if P_[0]>0 else -1;p['yaw']=-side*.45;p['tilt']=.12*side*(1 if air else 0);p['walk']=t*40 if air else 0
        r=.09*math.sin(t*31);p['A']=(.52,.86+r,.42);p['B']=(-.52,.86-r,.42);p['da']=(-.25,1,.15);p['db']=(.25,1,.15);p['open']=.35;p['gy']=.02;p['gx']=-.025*side;snipping(p,t,SNIP)
        if side>0:p['B']=(-.62,.95+r,.30);p['db']=(-.45,1,.0)
        else: p['A']=(.62,.95+r,.30);p['da']=(.45,1,.0)
        if not air: p['sq']=1-.22*math.exp(-u*14)*math.cos(u*30)
        if 1.10<t<1.36: p['yaw']=-.5;p['open']=.1;p['gx']=-.03
        if TREE+.03<t<2.72: a=t-TREE-.03;p['yaw']=-.25;p['open']=.85*(1-seg(a,.35,.6));p['ps']=.55;p['es']=1+.9*math.exp(-a*4);p['gy']=.045;p['lean']=-.18;P_=P_+V3(0,.22*max(0,math.sin(pi*seg(a,0,.25))),0);p['A']=(.60,.95,.1);p['B']=(-.60,.95,.1)
        return crab(p,crab_at(*P_,k))
    if t<TOR-.02:
        P_=V3(.62,.10,1.40);p['yaw']=-.62;p['A']=(.60,.50,.25);p['B']=(-.56,.52,.35)
        P_=P_+V3(-.10*io(seg(t,3.50,3.62))+.10*io(seg(t,4.15,4.3)),.62*io(seg(t,3.48,3.62))*(1-io(seg(t,4.10,4.26))),-.10*io(seg(t,3.5,3.62)))
        if 3.45<t<4.15:
            kn=max([math.exp(-abs(t-h)*26) for h in KNOCK]);p['B']=(-.62,.70,.40+.12*kn);p['db']=(-.9,.55,.0+.3*kn);p['cb']=0;p['gx']=-.03
        if t>4.28: p['gx']=-.035;p['ps']=.8;p['es']=1.15;p['sq']=1+.03*math.sin(t*7)
        if t>RUN: a=t-RUN;p['ps']=.5;p['es']=1+.8*math.exp(-a*5);p['open']=.4*math.exp(-a*3);p['lean']=-.15*math.exp(-a*3)
        if t>SLAM+.06: a=t-SLAM-.06;u=io(seg(a,.0,.14));p['yaw']=mix(-.62,.05,u);p['gx']=0;p['ps']=.9;p['es']=1;p['lean']=0;sh=math.sin(pi*seg(a,.12,.42));p['A']=(.62,.50+.22*sh,.25);p['B']=(-.62,.50+.22*sh,.25);p['da']=(.9,.7,.1);p['db']=(-.9,.7,.1);p['tilt']=.16*sh;p['open']=0
        return crab(p,crab_at(*P_,k))
    if t<REV+.02:   # the crab is a whirlwind of its own
        a=t-TOR;an=1.0+a*13.5*min(1,.4+a);r=1.30;y=.1+1.9*io(seg(a,.05,.6))+.3*math.sin(a*8);y=mix(y,.2,io(seg(t,REV-.35,REV)));p['yaw']=an*1.7;p['A']=(.72,.72,.1);p['B']=(-.72,.72,.1);p['da']=(1,.5,0);p['db']=(-1,.5,0);p['ca']=p['cb']=.5+.5*math.sin(t*70);p['open']=.8;p['walk']=t*50;p['tilt']=.25
        return crab(p,crab_at(r*math.cos(an),y,r*math.sin(an)*.8+.35,k))
    if t<LEAP+.30:
        a=t-REV;P_=V3(.56,.10,1.25);p['yaw']=keys(t,(REV,2.2),(REV+.14,.05),(TURN+1.25,.05),(LOOK+.05,-.05),(LOOK+.42,-2.55),(ROAR+.10,-2.55),(ROAR+.20,-.1))
        td=seg(a,.05,.18)*(1-seg(t,LOOK-.3,LOOK));w=.03*math.sin(t*20);p['sq']=1-.24*math.exp(-a*10)*math.cos(a*24)
        p['A']=(mix(.60,.66,td),mix(.50,.80,td)+w,.2);p['B']=(mix(-.60,-.60,td),mix(.50,.62,td)-w,.2);p['da']=(mix(.2,.5,td),1,.1);p['db']=(mix(-.2,-.9,td),mix(1,.45,td),.1);p['open']=.42*td;p['lid']=.0
        if REV+.45<t<LOOK-.05: p['blink']=.80
        if LOOK-.05<=t<ROAR+.12: p['open']=0;p['es']=1.1;p['ps']=.7;p['A']=(.55,.42,.25);p['B']=(-.55,.42,.25)
        if t>=ROAR+.12: p['ps']=.35;p['es']=1.55;p['open']=.95;p['A']=(.36,1.0+.05*math.sin(t*60),.1);p['B']=(-.36,1.0-.05*math.sin(t*60),.1);p['ca']=p['cb']=1;P_=P_+V3(.10+.02*math.sin(t*75),0,0)
        return crab(p,crab_at(*P_,k)) if t<LEAP+.26 else []
    if t>NEXT:   # the next barber
        b=TEND-t;u=1-seg(t,NEXT,TEND);L=[(NEXT,2.1,.02,1.75),(NEXT+.27,1.20,.02,1.55),(NEXT+.54,.80,.02,1.42),(TEND,.46,.12,1.30)];P_,air,v=hop(t,L);p['yaw']=-.45;p['walk']=t*40 if air else 0;w=seg(t,TEND-.25,TEND);r=.09*math.sin((t-TEND)*31);p['A']=(.52,mix(.70,.86+r,w),.42);p['B']=(mix(-.55,-.62,w),mix(.66,.95+r,w),mix(.4,.30,w));p['da']=(-.25,1,.15);p['db']=(mix(-.2,-.45,w),1,0);p['open']=.35;p['gx']=-.025;p['gy']=.02;p['ca']=p['cb']=.5+.5*math.sin((t-TEND)*24+1.5);snipping(p,t-TEND,SNIP[:1])
        if not air:p['sq']=1-.16*math.exp(-v*14)*math.cos(v*30)
        return crab(p,crab_at(*P_,k))
    return []
def lit(o):
    for i in o:i['emis']=max(i['emis'],.55)
    return o
def inside(t):
    o=[]
    if OPEN-.03<t<SLAM+.02 or OPEN2-.03<t<SHUT2+.02: o.append(I('plate',T(0,1.68,-.04)@Sc(11.4,15.2,.4),line=0,flags=H_|NOINK|FLAT|NOSHADOW))
    if OPEN-.03<t<SLAM+.02:
        p=dict(P0,old=1);a=t-OPEN;x=.0;p['yaw']=keys(t,(OPEN,0),(OPEN+.36,0),(OPEN+.50,.55),(RUN-.06,.55),(RUN,.45));p['A']=(.50,.38,.25);p['B']=(-.50,.38,.25);p['lid']=1.;p['gx']=.0;p['blink']=1 if OPEN+.24<t<OPEN+.33 else 0
        if t>RUN: b=t-RUN;p['lid']=0;p['ps']=.45;p['es']=1.+.3*math.exp(-b*6);p['open']=1.*(1-seg(b,.30,.42))+.05;p['sq']=1+.12*math.exp(-b*8);p['A']=(.46,.95+.04*math.sin(t*50),.25);p['B']=(-.46,.95-.04*math.sin(t*50),.25)
        o+=lit(crab(p,crab_at(0,1.335,.40,.50)))
    if OPEN2-.03<t<SHUT2+.02:
        a=t-OPEN2;p=dict(P0,old=1);p['lid']=1.;sh=seg(a,.62,.72)*(1-seg(a,1.25,1.32));p['yaw']=.05+.38*math.sin((a-.62)*15)*sh;p['A']=(.42,.34,.25);p['B']=(-.42,.34,.25);o+=lit(crab(p,crab_at(-.075,1.52,.22,.40)))
        p=dict(P0);p['ps']=keys(a,(.1,.4),(.8,.4),(.95,.9));p['es']=1.0;p['yaw']=-.20;p['open']=0;p['A']=(.40,.40,.28);p['B']=(-.40,.40,.28);p['gx']=keys(a,(.3,0),(.42,-.04),(.9,-.04),(1.,0));p['sq']=1+.02*math.sin(t*60);o+=lit(crab(p,crab_at(.075,1.325,.52,.36)))
    return o
def bald(t):   # what was under all of it
    if not TOR+.7<t<BACK: return []
    a=t-REV;k=1.02;p=T(0,.745,.10)@R(roty(keys(t,(TURN,0),(TURN+.18,.7),(TURN+.55,.7),(TURN+.75,.0))));sh=.012*math.sin(t*75)*(1-seg(t,TURN,TURN+.2));q=1-.18*math.exp(-max(0,a)*9)*math.cos(a*24)
    hop_=0
    if t>WAKE+.5: hop_=.16*abs(math.sin((t-WAKE)*9))*(t<LEAP)
    root=p@T(sh,hop_,0)@Sc(k/math.sqrt(q),k*q,k/math.sqrt(q));f=dict(shade=(.86,.62,.74),line=4,flags=H_,rim=.45);o=[I('crit',root,**f)];wv=t>WAKE+.4;bl=.95 if any(h<t<h+.10 for h in(REV+.42,REV+.62,TURN+.02)) else 0
    for s_ in(-1,1):
        e=root@T(s_*.098,.505,.150)@R(roty(s_*.22));eh=max(.08,1-bl);o.append(I('ball',e@Sc(.098,.112,.070),shade=(.86,.86,.97),line=3.2,flags=H_,rim=0) if not bl else I('blob',e@T(0,-.02,.045)@Sc(.080,.012,.02),col=(.32,.12,.2),shade=(1,1,1),line=0,flags=H_|NOINK|FLAT))
        if not bl: g=dict(line=0,flags=H_|NOINK|FLAT);n=e@T(0,0,.050);o+=[I('ball',n@Sc(.070,.084,.034),col=(.12,.07,.16),shade=(1,1,1),**g),I('ball',n@T(-.022,.032,.030)@Sc(.025,.030,.010),**g),I('ball',n@T(.024,-.034,.028)@Sc(.013,.014,.008),**g)]
        o.append(I('ball',root@T(s_*.165,.41,.150)@R(roty(s_*.75))@Sc(.034,.020,.012),col=(1,.44,.52),shade=(1,1,1),line=0,flags=H_|NOINK,rim=0))
        up=wv*(1);o.append(seg_(root,(s_*.19,.30,.06),(s_*(.30+.03*up),mix(.20,.50+.05*math.sin(t*26+s_),up),.12),.042,'segw',**f))
    m=.055 if wv else 0
    o.append(I('blob',root@T(0,.388-.02*wv,.200)@Sc(.026+.030*wv,.012+m*.8,.02),col=(.52,.10,.2),shade=(1,1,1),line=2,flags=H_,rim=0))
    w=.35*math.sin(a*17)*math.exp(-max(0,a-.1)*2.2);A=root@T(0,.685,0)@R(rotz(w)@rotx(.1))@Sc(.07,.27,.07);o.append(I('lock',A,col=(1.,.52,.16),shade=(.8,.6,.66),line=3,flags=H_,rim=.2));return o
def face(t):   # the coat wakes up
    if not WAKE<t<BACK: return []
    C,Rr,_=body(t);o=[];g=dict(line=0,flags=H_|NOINK|FLAT);op=keys(t,(ROAR-.02,0),(ROAR+.12,1),(LEAP,.85),(LEAP+.2,1.25),(BACK,1.6));ey=keys(t,(WAKE+.42,0),(WAKE+.58,.62),(ROAR,.55),(ROAR+.1,1));bl=1 if WAKE+.80<t<WAKE+.88 else 0;ey*=1-bl
    G=T(*C)@Sc(Rr[0]/1.62,Rr[1]/1.62,1);z=Rr[2]
    for k in(-1,1):
        e=G@T(k*.50,.60,z*1.12)@R(rotx(-.25)@roty(k*.22));
        if ey>.05:
            o.append(I('ball',e@Sc(.36,.36*max(.1,ey),.24),col=(1,.98,.86),shade=(.86,.80,.90),line=5,flags=H_,rim=0));n=e@T(-k*.05,keys(t,(LOOK-.4,-.04),(LOOK-.2,-.10),(ROAR,-.06),(ROAR+.1,0)),.19);o.append(I('ball',n@Sc(.10,.15*min(1,ey*1.3),.08),col=(.12,.05,.10),shade=(1,1,1),**g));o.append(I('ball',n@T(-.03,.05,.07)@Sc(.03,.035,.02),**g))
        for j in range(5): o.append(I('lock',e@T(k*(-.32+.17*j),mix(.30,.28,ey)+.05*j-.06*(j==4),.10)@R(rotz(k*(1.25-.12*j))@rotx(.35))@Sc(.42,.52,.42),col=(.86,.36,.10),shade=(.8,.6,.66),line=3.4,flags=H_,rim=.1))
    if op>.03:
        m=G@T(0,-.50-.10*op,z*1.10);mw,mh=.78+.10*op,.60*op;o+=[I('blob',m@Sc(mw,mh,.30),col=(.42,.05,.12),shade=(.62,.5,.7),line=6,flags=H_,rim=0),I('blob',m@T(0,-.55*mh,.16)@Sc(mw*.60,mh*.40,.20),col=(1,.42,.50),shade=(.8,.62,.78),line=3,flags=H_,rim=.1)]
        for j in range(7):
            u=(j-3)/3.;yy=math.sqrt(max(0,1-(u*.88)**2));L_=.30*(1.25 if j in(1,5) else .9)*min(1,op*1.2);o.append(I('tooth',m@T(u*mw*.88,yy*mh*.96,.17)@R(rotx(pi-.25))@Sc(.36,L_,.30),shade=(.84,.82,.94),line=3.4,flags=H_,rim=0))
            if j%2==1 or j in(0,6): o.append(I('tooth',m@T(u*mw*.86,-yy*mh*.92,.18)@R(rotx(.25))@Sc(.34,L_*.8,.30),shade=(.84,.82,.94),line=3.4,flags=H_,rim=0))
    return o
RN=np.random.default_rng(7).random((40,64,6))
def poof(t,h,x,y,z,r0,n=16,life=.42,sz=.22,col=(1,1,1)):
    o=[];a=(t-h)/life
    if 0<=a<1:
        for i in range(n): r=RN[int(h*10)%40,i];an=i/n*6.283+r[0]*.5;rr=r0*(.35+.75*eo(a));e=(r[1]-.4)*1.6;k=sz*(.6+.8*r[2])*(1-a)**.6;o.append(I('puff',T(x+rr*math.cos(an)*math.cos(e*.7),max(.05,y+rr*math.sin(e)),z+rr*math.sin(an)*.6)@R(roty(r[4]*6))@Sc(max(k,.004)),col,(.86,.84,.94),2.2,NOFOG|NOSHADOW|HERO,rim=0,emis=.2))
    return o
def fx(t):
    o=poof(t,CONE,-.70,1.45,.8,.5,10,.3,.14)+poof(t,TREE,0,2.6,.1,.8,14,.36,.18)+poof(t,DOOR-.06,0,1.68,.95,.65,16,.34,.15)+poof(t,SLAM,0,1.68,.95,.6,12,.3,.12)+poof(t,REV,0,1.45,.5,1.75,30,.50,.34)+poof(t,BACK,0,1.6,.5,1.6,26,.45,.32)+poof(t,OPEN2-.14,0,1.68,.95,.6,12,.3,.12)+poof(t,SHUT2,0,1.68,.95,.6,12,.3,.12)
    if RUN<t<SLAM-.05:   # spit
        for i in range(8): r=RN[9,i];a=(t-RUN)*1.6+r[0]*.2;a%=.4;o.append(I('ball',T(-.02+(r[1]-.2)*a*1.6,1.50+(r[2]-.3)*a*1.2,.62+a*2.2)@Sc(.012+.012*r[3]),col=(.75,.93,1),shade=(.9,.9,1),line=1.6,flags=H_|NOSHADOW,rim=0))
    return o
def shop(t):
    f=dict(flags=HERO|NOFOG|CAST);w=0;b=lambda n,m,l=2.4,**k:I(n,m,shade=k.pop('sh',(.70,.70,.88)),line=l,rim=k.pop('rim',.1),**k,**f)
    A=T(-1.42,2.45,md.WZ+.45)
    return [b('wall',T(),0),b('floor',T(),0),b('mirror',T(1.10,3.25,md.WZ+.12)@Sc(.80)),b('pole',A@R(roty(t*2*pi/TEND*6))@Sc(1,1.,1),3),b('pcap',A,3,rim=.4),b('shelf',T(1.12,1.55,md.WZ+.10)@Sc(.92),2.6),b('seat',T(),4,rim=.35,sh=(.66,.52,.76)),*([] if WAKE+.22<t<BACK else [b('sback',T(),4,rim=.35,sh=(.66,.52,.76))]),b('chrome',T(),3.4,rim=.4,sh=(.62,.64,.82))]
def cam(t):
    k=lambda *a:keys(t,*a)
    D=k((0,7.7),(TREE-.05,7.7),(TREE+.22,9.7),(2.72,9.3),(DOOR,7.4),(OPEN-.05,6.2),(OPEN+.30,4.5),(RUN-.08,4.1),(RUN+.05,3.7),(SLAM-.05,3.8),(SLAM+.22,7.6),(TOR,7.6),(TOR+.5,9.2),(REV-.1,9.2),(REV+.10,7.2),(TURN-.05,6.3),(WAKE+.05,6.5),(WAKE+.65,9.6),(LOOK,9.0),(ROAR,8.6),(ROAR+.12,9.3),(BACK-.05,8.2),(BACK+.02,7.8),(OPEN2-.1,7.4),(OPEN2+.25,3.6),(SHUT2-.1,3.3),(SHUT2+.28,7.7),(TEND,7.7))
    y=k((0,1.62),(TREE-.05,1.62),(TREE+.22,2.35),(2.72,2.2),(DOOR,1.66),(OPEN+.3,1.72),(SLAM,1.72),(SLAM+.22,1.62),(TOR+.5,1.9),(REV-.1,1.9),(REV+.1,1.32),(TURN,1.22),(WAKE+.05,1.30),(WAKE+.65,2.05),(BACK,1.9),(BACK+.05,1.65),(OPEN2+.25,1.70),(SHUT2-.1,1.70),(SHUT2+.28,1.62),(TEND,1.62))
    x=k((0,.02),(DOOR,.02),(OPEN-.05,.12),(OPEN+.3,.13),(SLAM,.13),(SLAM+.22,.02),(REV,.06),(WAKE+.6,.04),(BACK,0),(OPEN2+.3,.02),(TEND,.02));sh=np.zeros(2)
    for h,am,q_ in [(h,9,14) for h in SNIP]+[(TREE,22,8),(DOOR-.06,16,10),(RUN,20,7),(SLAM,26,9),(REV,34,7),(ROAR,40,2.6),(BACK,44,6),(SHUT2,26,9)]+[(h,8,20) for h in KNOCK]:
        a=t-h
        if 0<a<1.1: sh+=am*math.exp(-a*q_)*np.array([math.sin(a*83),math.cos(a*71)])
    if TOR<t<REV: sh+=9*seg(t,TOR,REV)*np.array([math.sin(t*61),math.cos(t*53)])
    if WAKE<t<WAKE+.6: sh+=10*np.array([math.sin(t*61),math.cos(t*53)])
    return x,y,D,sh
def frame(t):
    x,y,D,sh=cam(t);f=s.cam_frame([x,y,0],D,.085,.0,.53,5.2,ext=4.0,shake=sh,light=(-.42,.72,.80));f.cloudT=1
    ins=shop(t)+feet(t)+core(t)+fur(t)+door(t)+things(t)+hero(t)+inside(t)+bald(t)+face(t)+fx(t);im,_=s.render(f,ins);return im
_c={}
def text(tx,sz,co):
    if (tx,sz) not in _c:
        im=Image.new('RGBA',(1300,520),(0,0,0,0));ImageDraw.Draw(im).multiline_text((650,260),tx,font=ImageFont.truetype(FONT,sz),anchor='mm',align='center',spacing=6,fill=co,stroke_width=sz//7,stroke_fill=(52,28,40,255));_c[tx,sz]=np.asarray(im).astype(np.float32)
    return _c[tx,sz]
Q_="WHAT'S UNDER\nTHE FUR?";TXT=[(-9,1.42,Q_,112,(255,255,255),.13),(RUN,SLAM+.03,'RUN.',250,(255,72,72),.165),(NEXT+.05,TEND-.12,'NEXT!',210,(255,214,64),.13)]
def final(t):
    im=frame(t);H,W=im.shape[:2]
    for h in (CONE,TREE,DOOR-.06,REV,SHUT2):
        if -.001<=t-h<.06: im=cv2.addWeighted(im,.66,np.full_like(im,255),.34,0)
    z=1.;ln=0.
    for h,am in [(q,.018) for q in SNIP]+[(CONE,.04),(TREE,.05),(RUN,.06),(SLAM,.05),(REV,.06),(ROAR,.06),(BACK,.06)]:
        a=t-h
        if 0<=a<.5:
            z=max(z,1+am*math.exp(-a*11))
            if am>.045: ln=max(ln,.8*(1-a/.32))
    if ROAR<t<LEAP: ln=max(ln,.75)
    if LEAP<t<BACK: ln=1
    if z>1.002: im=cv2.warpAffine(im,np.float32([[z,0,W*.5*(1-z)],[0,z,H*.5*(1-z)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    if ln>0:
        g=np.random.default_rng(int(t*15));ov=np.zeros((H,W),np.uint8);c=np.array([W*.5,H*.5]);R0=W*(.46+.35*(1-ln))
        for i in range(46):
            an=(i+g.random()*.8)/46*2*pi;d=np.array([math.cos(an),math.sin(an)*1.45]);n=np.array([-d[1],d[0]]);wd=W*g.uniform(.006,.020);r1=R0*g.uniform(.92,1.3);cv2.fillConvexPoly(ov,np.int32([(c+d*r1)*16,(c+d*W*2+n*wd)*16,(c+d*W*2-n*wd)*16]),255,cv2.LINE_AA,4)
        A=(ov[...,None]/255.)*min(1,ln*1.3)*.80;im=(im*(1-A)+255*A).astype(np.uint8)
    dk=seg(t,BACK-.12,BACK-.03)*(1-seg(t,BACK,BACK+.10))   # inside the mouth
    if dk>0: im=(im*(1-dk)+np.array([70,8,22])*dk).astype(np.uint8)
    if 'v' not in _c or _c['v'].shape[0]!=H: Y,X=np.mgrid[0:H,0:W];_c['v']=(1-.09*np.clip(np.hypot((X/W-.5)*1.1,Y/H-.5)/.72,0,1)**2.6)[...,None].astype(np.float32)
    im=(im*_c['v']).astype(np.uint8);sm=cv2.resize(im,(W//4,H//4),interpolation=cv2.INTER_AREA);b=cv2.GaussianBlur(cv2.subtract(sm,(222,222,222,0)),(0,0),W/108);im=cv2.add(im,cv2.resize(cv2.convertScaleAbs(b,alpha=.5),(W,H)))
    for a,b,tx,sz,co,yy in TXT:
        if a<=t<b:
            y=seg(t,a,a+.2);k=(1 if a<0 else .4+.6*eo(y)+.25*math.sin(pi*y))*W/1080;al=1-seg(t,b-.08,b);M_=np.float32([[k,0,W*.5-650*k],[0,k,H*yy-260*k]]);q=cv2.warpAffine(text(tx,sz,co),M_,(W,H),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR);h=int(H*.36);A=q[:h,:,3:]/255*al;im=im.copy();im[:h]=(im[:h]*(1-A)+q[:h,:,:3]*A).astype(np.uint8)
    return im
def sheet(out,ts,co=8,w=270):
    n=len(ts);co=min(co,n);h=w*16//9;S_=Image.new('RGB',(w*co,h*((n+co-1)//co)))
    for i,t in enumerate(ts): S_.paste(Image.fromarray(final(t)).resize((w,h),Image.LANCZOS),(w*(i%co),h*(i//co)))
    S_.save(out)
if __name__=='__main__':
    m=sys.argv[1]
    if m=='sheet': s.start(540,960);sheet(sys.argv[2],[float(x) for x in sys.argv[3:]])
    elif m=='still': s.start(1080,1920);Image.fromarray(final(float(sys.argv[3]))).save(sys.argv[2])
    elif m=='prev':
        a,b,o=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4];s.start(540,960)
        for i in range(a,b): cv2.imwrite(f'{o}/{i:04d}.jpg',cv2.cvtColor(final(i/FPS),cv2.COLOR_RGB2BGR),[1,90])
    else:
        a,b,o=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4];s.start(1080,1920);e=subprocess.Popen(f'ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s 1080x1920 -r {FPS} -i - -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -threads 1 {o}'.split(),stdin=subprocess.PIPE)
        for i in range(a,b): e.stdin.write(final(i/FPS).tobytes())
        e.stdin.close();assert e.wait()==0
