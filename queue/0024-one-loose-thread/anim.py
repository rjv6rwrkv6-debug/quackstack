"""Never pull a loose thread. A kitten pulls one: the wolf's vest comes undone, then the house, the trees, the sun, the sky, the hill, and the last end of the thread is his own tail.
The wolf in the first frame is not attacking. He knitted all of this, and he does it again at the end.
und(t) says how much of each thing is gone; part() draws what is left, with the live row on its edge; the thread always runs from that edge to the kitten's paws."""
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
V0,V1=.14,1.60;SHY=1.66;TUG2=2.30;H0,H1=2.62,3.55;PIG=3.42;TR0,TR1=3.98,4.40;SEE=4.62;S0,S1=4.80,5.52;DARK=5.56;YANK=6.28;K0,K1=6.32,7.16;G0,G1=6.95,7.86;THUD=8.36;LOOK=8.95;TAIL=9.30;CAM_=9.62;GRIN=9.92;Z0,Z1=10.26,11.02;CLINK=11.16;STARE=11.42;KNIT=11.86;POP=12.42;DONE=13.10;SPOT=13.26;GRAB=13.62;TURN=13.70;TEND=14.2;NF=426
# ---------------- helpers ----------------
_tn=[0];_c={};EYES=[]
sc3=lambda G:abs(np.linalg.det(G[:3,:3]))**(1/3)
def setm(name,v,t): s.L.set_mesh(md.ID[name],len(v),v.ctypes.data_as(ct.c_void_p),len(t),t.ctypes.data_as(ct.c_void_p))
def tube(P,r,vc,**f):
    i=_tn[0]%md.NT;_tn[0]+=1;v,t=md.tubemesh(P,r,vc);setm('tube%d'%i,v,t);return I('tube%d'%i,T(),**f)
def bez(a,b,c,n=18): u=np.linspace(0,1,n)[:,None];return a*(1-u)**2+2*b*u*(1-u)+c*u*u
def spl(P,n=60):
    from scipy.interpolate import CubicSpline
    P=np.asarray(P,float);u=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1)+1e-4)];return CubicSpline(u,P)(np.linspace(0,u[-1],n))
def ap(M,p): return (M@np.r_[p,1.])[:3]
LK=[1.]
def eye(e,r,gx=0,gy=0,ps=1.,lid=0,lidr=0,lc=(1,1,1),ls=(.8,.6,.7),line=3.2,blink=0,ec=(1,1,1),pc=(.10,.06,.15)):
    line*=LK[0]
    if blink: return [I('ball',e@Sc(r,r*1.1,r*.6),lc,ls,line,H_|NOSHADOW,rim=0)]+[I('blob',e@T(k*r*.17,-r*.25*(1-(k/5)**2),r*.62)@Sc(r*.15,r*.11,r*.12),(.16,.07,.14),(1,1,1),0,FL) for k in range(-5,6)]
    g=e@T(gx*r*.42,gy*r*.42,r*.40)@R(roty(gx*.35)@rotx(-gy*.35));o=[I('ball',e@Sc(r,r*1.10,r*.60),ec,shade=(.84,.84,.97),line=line,flags=H_|NOSHADOW,rim=0)]
    o+=[I('ball',g@Sc(.52*r*ps,.62*r*ps,.27*r),pc,(1,1,1),0,FL),I('ball',g@T(-.17*r*ps,.25*r*ps,.25*r)@Sc(.19*r*ps,.21*r*ps,.06*r),line=0,flags=FL),I('ball',g@T(.19*r*ps,-.24*r*ps,.24*r)@Sc(.09*r*ps,.09*r*ps,.05*r),line=0,flags=FL)]
    EYES.extend(o)
    if lid>0: o.append(I('lid',e@R(rotz(lidr))@T(0,r*1.12*(1-1.5*lid),0)@Sc(r*1.07,r*1.36,r*.74),lc,ls,line*.8,H_|NOSHADOW,rim=0));EYES.append(o[-1])
    return o
def F(sh,line,rim=.4,**k): return dict(shade=sh,line=line*LK[0],flags=C_,rim=rim,**k)
def drops(G,pts,t,r=.05,sp=1.7):
    o=[]
    for i,(X,Y,Z) in enumerate(pts): w=(t*sp+i*.37)%1;o.append(I('ball',G@T(X*(1+.35*w),Y+.35*w-.55*w*w,Z)@Sc(r,r*1.5,r),(.55,.88,1),(.8,.9,1),2.4*LK[0],H_|NOSHADOW,rim=0,spec=.5))
    return o
WSH_=(.72,.60,.78)
def part(name,G,gone,t,line=4.,sh=WSH_,edge=True,rate=3.3,er=.045,inside=True,cast=True):
    """what is left of a knitted thing; returns instances and the point where the thread leaves"""
    if gone>=.999: return [],None
    v,tr=md.M[name];n=int(len(tr)*(1-gone));k=max(1,n)
    key=(name,k)
    if _c.get('cur_'+name)!=k: setm(name,v,tr[:k]);(setm(name+'_',md.M[name+'_'][0],md.M[name+'_'][1][:k]) if name+'_' in md.M else 0);_c['cur_'+name]=k
    f=F(sh,line,.18)
    if not cast: f['flags']=H_
    o=[I(name,G,**f)]
    if gone<=.0005: return o,None
    if inside and name+'_' in md.M: o.append(I(name+'_',G,**{**f,'line':0,'flags':H_|NOINK|NOSHADOW,'rim':0}))
    kn=md.KN[name];cut=kn['o'][min(n,len(tr)-1)];m=np.abs(kn['row']+kn['spin']-cut)<.55;V=kn['v'][m]
    if len(V)<12: return o,ap(G,V[0,:3]) if len(V) else ap(G,V3(0,0,0))
    c=V[:,:3].mean(0)*V3(1,0,1);a=np.arctan2(V[:,0]-c[0],V[:,2]-c[2]);rr=np.hypot(V[:,0]-c[0],V[:,2]-c[2]);nb=44;b=((a+pi)/(2*pi)*nb).astype(int)%nb;P=[]
    for i in range(nb):
        q=np.nonzero(b==i)[0]
        if len(q): P.append(V[q[np.argmax(rr[q])],:3])
    P=np.array(P);an=(t*rate)%1
    if edge and len(P)>8:
        K=V[np.argmax(rr),9:12];w=np.arange(len(P));Q=P.copy();Q[:,1]+=.022*np.sin(w*2.4+t*40);Q=np.array([ap(G,p) for p in np.r_[Q,Q[:1]]]);o.append(tube(Q,er*sc3(G),np.clip(np.median(V[:,9:12],0)*1.12,0,255),**F(sh,3.)))
    return o,ap(G,P[int(an*len(P))])
# ---------------- how much of everything is gone ----------------
def tugs(u,n): x=u*n;i=math.floor(x);return min(1,(i+io(min(1,(x-i)*1.25)))/n)
def und(t):
    q=dict(vest=tugs(seg(t,V0,V1),4),house=ei(seg(t,H0,H1)*.55+.0)/.166 if 0 else seg(t,H0,H1)**1.25,tree=seg(t,TR0,TR0+.27),tree2=seg(t,TR0+.16,TR1),sun=seg(t,S0,S1)**1.4,sky=seg(t,K0,K1)**1.35,hill=seg(t,G0,G1)**1.1,cat=seg(t,Z0,Z1))
    b=lambda a,c:1-io(seg(t,a,c))
    if t>KNIT: q.update(cat=b(KNIT+.08,POP-.06),hill=b(12.36,12.72),sky=b(12.44,12.90),house=b(12.52,12.86),tree=b(12.62,12.86),tree2=b(12.68,12.92),sun=b(12.72,13.0),vest=b(12.80,DONE))
    return q
ROOM=dict(vest=.13,house=.32,tree=.36,tree2=.40,sun=.53,sky=.80,hill=1.)
def heapn(t):
    q=und(t);p=0;l=0
    for k in('vest','house','tree','tree2','sun','sky','hill'): p+=q[k]*(ROOM[k]-l);l=ROOM[k]
    return p
FY=-1.15
def fally(t,z):   # height of whoever stands at depth z: hangs in the air for a moment, then drops
    if t>12.36: return FY*(1-io(seg(t,12.40,12.66)))
    if z<-2: t0=G0+.45
    else: t0=THUD-.27-(.05 if z<0 else 0)
    a=t-t0
    if a<=0: return 0.
    y=-16*a*a;return y if y>FY else FY+.16*abs(math.sin(min(pi,(t-t0-.268)*13)))*math.exp(-(t-t0-.268)*7)
def land(t,z): t0=(G0+.45 if z<-2 else THUD-.27-(.05 if z<0 else 0))+.268;return 1-.30*math.exp(-(t-t0)*8)*math.cos((t-t0)*22)*(t>t0)*(t<12)
KP,WP,HP,PP=V3(-.80,0,1.05),V3(.85,0,-.45),V3(-2.35,0,-4.4),V3(-2.3,0,-4.3);TP=[V3(2.1,0,-4.6),V3(3.5,0,-6.)];SP=V3(.9,7.6,-7.)
# ---------------- the wolf ----------------
WSHD=(.50,.50,.80);FVc=(84,84,150)
def wolf(G,t,o_=0,m='wo',arms=None,rot=((0,0),(0,0)),needles=1,hy=0,hx=0,hz=0,gx=0,gy=0,ps=.6,es=1.,lid=0,blink=0,st=1.,ear=0,lean=(0,0),vest=0.,brow=None,sw=0,blush=0,tail=1.,bend=0):
    f=F(WSHD,4.8);k=sc3(G);r=G@T(0,.75,0)@R(rotx(lean[0])@rotz(lean[1]))@T(0,-.75,0)@Sc(1/math.sqrt(st),st,1/math.sqrt(st));o=[I('wbody',r,**f),I('boxer',r,**F((.74,.70,.88),3.6,.2))];E=None
    p,E=part('vest',r,vest,t,4.4,(.66,.48,.70),er=.05);o+=p
    for g in(-1,1): a=ap(r,V3(g*.27,.82,0));b=ap(G,V3(g*.36,.16,.02));o.append(tube(bez(a,(a+b)/2+V3(g*.05,0,.10+bend),b,10),np.linspace(.19,.14,10)*k,FVc,**f));o.append(I('wfoot',G@T(g*.38,0,.06)@R(roty(g*.25)),**f))
    i=int(round(c01(o_)*(md.NC-1)));hd=r@T(0,2.92,.14)@R(rotz(hz)@roty(hy)@rotx(hx))@Sc(1.06);o.append(I('wh%d'%i,hd,**f))
    if i: cy,a_,b_=md.mouthc(i/(md.NC-1.));o.append(I('wf%d'%i,hd,**F((.80,.72,.86),2.6,.2)));o.append(I('wtong',hd@T(0,cy-b_*.55+.02*math.sin(t*50),.62)@R(rotx(.22)),**F((.78,.46,.72),3.,.4,spec=.5)))
    else: o.append(I(m,hd,line=0,flags=FL,rim=0))
    nz=md.surf(md.whead(i/(md.NC-1.)),[(0,-.02)],2)[0];o.append(I('blob',hd@T(0,.0,nz)@Sc(.15,.105,.10),(.16,.10,.22),(.7,.6,.8),3*LK[0],C_,rim=.6,spec=.7))
    for g in(-1,1):
        o+=eye(hd@T(g*.25,.26,.47)@R(roty(g*.30)@rotx(-.14)),.195*es,gx,gy,ps,lid,g*-.35,(.33,.33,.59),WSHD,3.6,blink,ec=(1,1,1))
        w=hd@T(g*.27,.26+.24*es+.10*es*(o_>.3),.55)@R(rotz(g*(brow if brow is not None else .42 if o_<.3 and not blush else -.42)));o.append(I('blob',w@Sc(.17,.045,.07),(.16,.14,.32),(1,1,1),0,FL))
        if blush: o.append(I('blob',hd@T(g*.42,-.04,.52)@R(roty(g*.7))@Sc(.13,.08,.04),(1,.38,.52),(1,1,1),0,FL))
    A_=arms or ((-1.25,2.9,.5),(1.25,2.9,.5));w=[]
    for j,g in enumerate((-1,1)):
        a=ap(r,V3(g*.62,2.12,.05));b=ap(r,V3(*A_[j]));out=norm(b-a);el=(a+b)/2+V3(g*.42,-.22,.18)*k;o.append(tube(bez(a,el,b),np.linspace(.20,.135,18)*k,FVc,**f));q=T(*b)@R(r[:3,:3]/np.cbrt(np.linalg.det(r[:3,:3])))@R(rotz(rot[j][0])@rotx(rot[j][1]))@Sc(k);o.append(I('wpaw',q@R(rotx(.2)),**f));w.append(q)
        if needles: o.append(I('needle',q@T(0,-.62,.17),**F((.62,.70,.88),3.4,.5,spec=.8)))
    u=np.linspace(0,1,22);P=np.array([ap(r,V3(.35+.95*x,.95+.75*x*x+.16*math.sin(x*5-t*9*tail),-.42-.15*x)) for x in u]);o.append(tube(P,(.10+.20*np.sin(np.clip(u*1.02,0,1)**1.3*pi))*k,np.where((u>.74)[:,None],V3(214,218,250),V3(*FVc)),**f))
    if sw: o+=drops(hd,((-.75,.35,.2),(.75,.35,.2),(-.85,.0,.2),(.85,.05,.2)),t,.06)
    return o,E,w,hd
# ---------------- the kitten ----------------
KSH=(.78,.56,.62)
def kitten(G,t,gone=0.,m='kgrin',yaw=0,hy=0,hx=0,hz=0,gx=0,gy=0,ps=.75,es=1.,lid=0,blink=0,st=1.,lean=0,paws=((-.16,.44,.36),(.16,.44,.36)),tail=1.,feye=None,hop=0.):
    """gone: tail 0-.18, body .18-.52, head .52-1. What is left sinks as it loses its rows"""
    f=F(KSH,4.);tg,bg,hg=seg(gone,0,.18),seg(gone,.18,.52),seg(gone,.52,1.);E=None
    r=G@T(0,hop,0)@R(roty(yaw)@rotx(lean))@Sc(1/math.sqrt(st),st,1/math.sqrt(st));sink=.60*bg+.40*hg;o=[];rb=r@T(0,-.60*bg,0)
    if bg<.999:
        p,E=part('kbody',rb,bg,t,4.,KSH,er=.034,rate=4.1);o+=p
        for g in(-1,1):
            if bg<.25: o.append(I('kfoot',r@T(g*.17,0,.10)@R(roty(g*.3)),**f))
            a=ap(rb,V3(g*.17,.52,.06));b=ap(rb,V3(*paws[0 if g<0 else 1]));o.append(tube(bez(a,(a+b)/2+V3(g*.08,-.08,.03),b,12),.072*sc3(G),(255,158,36),**f));o.append(I('blob',T(*b)@Sc(.088*sc3(G)),(1,.93,.78),KSH,3.4*LK[0],C_,rim=.3))
    hd=r@T(0,.92-sink,.03)@R(rotz(hz)@roty(hy)@rotx(hx))
    if hg<.999:
        p,e2=part('khead',hd,hg,t,4.2,KSH,er=.036,rate=4.7);o+=p;E=e2 if bg>=.999 else E
        if hg<.30: o.append(I(m,hd,line=0,flags=FL,rim=0))
        if hg<.42: o.append(I('knose',hd@T(0,-.055,.445),**F((.7,.5,.7),2.4)))
        if hg<.25:
            for g in(-1,1):
                for j in(0,1): a=ap(hd,V3(g*.24,-.12-.05*j,.36));b=ap(hd,V3(g*.66,-.06-.13*j+.02*math.sin(t*20+j),.30));o.append(tube(np.linspace(a,b,5),np.linspace(.011,.004,5),(120,70,40),shade=(1,1,1),line=0,flags=FL,rim=0))
    if gone<.999 or feye is not None:
        for j,g in enumerate((-1,1)):
            e=hd@T(g*.185,.085,.345)@R(roty(g*.30)@rotx(-.08))
            if feye is not None: e=feye[j]
            o+=eye(e,.150*es,gx,gy,ps,lid,g*-.3,(1,.62,.14),KSH,3.,blink,pc=(.08,.30,.16) if 0 else (.10,.06,.15))
    if tg<.999 and bg<.5:
        n=26;u=np.linspace(0,1,n);P=np.array([ap(r,V3(-.10-.52*x+.05*math.sin(x*6-t*8*tail),.16+.10*x+.66*x**2.2,-.20-.10*x)) for x in u]);k=max(3,int(n*(1-tg)));K=np.where((np.sin(u*46)>0)[:,None],V3(255,158,36),V3(255,190,84));K[u>.80]=V3(255,236,196);TIP[:]=[P[k-1]];o.append(tube(P[:k],.078*sc3(G),K[:k],**f))
        if tg>0: E=P[k-1]
    return o,E,hd,r
TIP=[V3(0,0,0)]
def pig(G,t,scream=0,gy=0,gx=0,ps=.5):
    f=F((.78,.50,.66),4.);o=[I('tub',G,**F((.70,.76,.90),4.4,.3,spec=.5)),I('foam',G,**F((.80,.84,.96),2.6,.2)),I('pbody',G@T(0,1.12,-.05),**f)];b=.05*math.sin(t*34)*scream;hd=G@T(0,1.86+.12*scream+b,.0)@R(rotz(.10*math.sin(t*28)*scream));o+=[I('phead',hd,**f),I('pcap',hd@T(0,.10,-.04),**F((.66,.70,.90),3.4))]
    if scream: o.append(I('pscr',hd,line=0,flags=FL,rim=0))
    for g in(-1,1):
        o+=eye(hd@T(g*.16,.10,.31)@R(roty(g*.3)),.115*(1+.3*scream),gx,gy,ps,line=2.6);a=ap(G,V3(g*.38,1.30,.1));b=ap(G,V3(g*(.20 if scream else .62),1.22 if scream else 1.55+.12*math.sin(t*12+g),.48));o.append(tube(bez(a,(a+b)/2+V3(g*.22,-.05,.1),b,10),.095,(255,158,184),**f))
    return o
COL=dict(vest=(238,40,52),house=(255,236,200),tree=(34,164,96),sun=(255,206,40),sky=(84,176,250),hill=(112,206,70),cat=(255,158,36))
def yarn(P,r,c): 
    P=np.asarray(P);u=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))];an=np.arange(10)*2*pi/10;tw=np.sin(u[:,None]*9/r*.07+an[None]*2)>.3;c=V3(*c);K=np.where(tw[...,None],c*.72,np.clip(c*1.06+8,0,255));v=md.tubemesh(P,r,K,10);i=_tn[0]%md.NT;_tn[0]+=1;setm('tube%d'%i,*v);return I('tube%d'%i,T(),**F(WSH_,3.2,.1))
def skypt(t): g=und(t)['sky'];return V3(9.*math.sin(t*19),SY1-(SY1-SY0)*g,SZ)
def cast(t):
    q=und(t);o=[];tl=t if t<TURN else t-TEND;E=dict();ww=VIEW[2]
    # --- what stands on the hill
    if q['hill']<.999:
        n=1-q['hill'];p,_=part('hill',T(),q['hill'],t,3.4,(.60,.66,.80),edge=False,cast=False);o+=p;zc=-md.KN['hill']['o'][min(int(len(md.M['hill'][1])*n),len(md.M['hill'][1])-1)]
        if q['hill']>0: x=np.linspace(-md.HX,md.HX,90);P=np.c_[x,md.hy(x,zc)+.03*np.sin(x*9+t*30),np.full(90,zc)];o.append(tube(P,.085,(150,232,100),**F((.60,.66,.80),3.4)));xe=6.5*math.sin(t*21);E['hill']=V3(xe,md.hy(xe,zc)+.1,zc)
    if G0+.40<t<12.60: o.append(I('floor',T(0,FY-.01,0),(1/1.05,.976/1.05,.925/1.05),(.80,.78,.90),0,H_|NOINK,rim=0))
    HG=T(*(HP+V3(0,md.hy(HP[0],HP[2]),0)));wb=.012*math.sin(t*50)*(0<q['house']<1)
    p,E['house']=part('house',HG@R(roty(.16)@rotz(wb)),q['house'],t,4.6,(.70,.60,.80),er=.07,rate=2.6);o+=p
    if q['house']>.30 or t<1:
        sc=int(PIG<t<DARK or G0+.2<t<THUD+.3);o+=pig(T(PP[0],md.hy(PP[0],PP[2])+fally(t,-4) if t>G0 else md.hy(PP[0],PP[2]),PP[2])@R(roty(.12))@Sc(1.12),t,scream=sc,gx=.5,gy=-.3 if not sc else .1,ps=.45 if sc else .65) if q['house']>.05 and (t<12.6) else []
    for j,k in enumerate(('tree','tree2')):
        p_=TP[j];g=q[k]
        if g<.999:
            G=T(p_[0],md.hy(p_[0],p_[2]),p_[2])@Sc(1.1)
            if _c.get('cur_tree') is not None and j==1 and abs(q['tree']-q['tree2'])>1e-3 and q['tree']<.999: g=q['tree']   # one mesh, one state per frame
            p,e=part('tree',G,g,t,4.2,(.52,.62,.78),er=.06);o+=p;E['tree']=e if e is not None else E.get('tree')
    if q['sun']<.999 and (VIEW[1]+VIEW[2]*.89*1.6>SP[1]-2.5):
        g=q['sun'];wo=.10*math.sin(t*46)*(0<g<1);G=T(*SP)@R(rotz(.06*math.sin(t*2)+wo))@Sc(1.25);p,E['sun']=part('sun',G,g,t,5.,(.86,.62,.62),er=.075,rate=4,cast=False);o+=p;up=t>SEE and t<8
        if g<.80: o.append(I('steeth' if S0<t<8 else 'so' if up else 'sgrin',G,line=0,flags=FL,rim=0))
        for k in(-1,1): o+=eye(G@T(k*.36,.22,.56),.24*(1.25 if up else 1),0 if up else .1,(.9 if g<.35 else .2) if up else -.7,.45 if up else .8,line=4,blink=int(not up and t<1))
    if S1-.05<t<DARK+.5 : pass
    # --- the wolf
    wy=fally(t,WP[2]);sh=0;ka={}
    st=land(t,WP[2])
    if t<SHY or t>=TURN:
        a=io(seg(t,TURN,TURN+.22)) if t>=TURN else 1.;b=io(seg(t,V1-.25,SHY)) if t<SHY else 0
        tr=math.sin(tl*61)*.03*a
        A0=((-1.10+tr,3.02,.75),(1.20-tr,3.12,.55));P0=((-.62,1.75,.72),(.95,1.55,.55))
        ka=dict(brow=mix(-.15,-.42,a),o_=mix(0,.86+.14*math.sin(tl*24),a),m='wsm',arms=tuple(tuple(mix(np.array(P0[j]),np.array(A0[j]),a)) for j in(0,1)),rot=((mix(.2,.42,a),0.25*a),(mix(-.3,-.30,a),.2*a)),lean=(.20*a,.13*a),hx=.16*a,hy=-.25*a,gx=-.55*a,gy=-.85*a,ps=mix(.75,.38,a),es=1+.28*a,sw=int(a>.5),lid=.35*(1-a))
        if b>0: ka['o_']*=1-b
    elif t<K0+9 and t<LOOK-.2:   # in his boxers
        a=io(seg(t,SHY,SHY+.12));j=.02*math.sin(t*44);dn=seg(t,SHY,SHY+.35)
        up=win(t,YANK+.05,THUD-.05,.12);hang=win(t,THUD-.62,THUD-.10,.06)
        look=t>TUG2
        ka=dict(o_=.95*up*(1-hang),m='wteeth' if not hang else 'wo',arms=tuple(tuple(mix(np.array(P),np.array(Q),up)) for P,Q in(((.34+j,1.72,.70),(-1.35,2.6+.2*math.sin(t*30),.5)),((-.30+j,1.42,.76),(1.35,2.6-.2*math.sin(t*30),.5)))),rot=((-.9*(1-up)+.3*up,0),(.9*(1-up)-.3*up,0)),needles=1 if up>.5 else 0,lean=(.06,-.06*(1-up)),hy=mix(-.18,.0,up),hx=.05,hz=.06*(1-up),gx=-.5 if up<.5 else 0,gy=-.8 if t<TUG2 else (.7 if DARK-1<t<YANK else .0),ps=.45,es=1.22+.12*osc(t-SHY,26,6),blush=int(up<.5),blink=int(1.98<t<2.06 or 5.86<t<5.94),st=1-.10*math.exp(-(t-SHY)*7)*math.cos((t-SHY)*24))
        if hang>.3: ka.update(gx=0,gy=-.9 if t>THUD-.42 else 0,ps=.4,o_=0)
    elif t<KNIT:   # no no no; then alone
        no=win(t,TAIL+.12,Z1-.05,.12);sad=io(seg(t,CLINK-.05,CLINK+.1));sg=win(t,STARE+.02,KNIT,.10);x=.16*math.sin(t*27)*no
        ka=dict(o_=0,m='wteeth' if no>.3 else 'wo',arms=((-.62+x,mix(1.6,2.25,no),.85),(.62+x,mix(1.6,2.25,no),.85)),rot=((.2+x*2,-.2),(-.2+x*2,-.2)),needles=0,brow=mix(-.42,.0,sg),hy=.42*math.sin(t*27)*no*(1-sad),hx=.10*(1-sg)+.12*sg,gx=-.5*(1-sg),gy=mix(mix(-.8,-.95,sad),0,sg),ps=mix(.45,.55,sg),es=1.2-.1*sg,lid=.42*sg,blink=int(STARE+.18<t<STARE+.25),blush=0)
    else:   # knits the world
        d=io(seg(t,DONE,DONE+.12));k_=1-d;w=t*pi*2*7.5;up=.0
        A0=((-.52+.10*math.sin(w),1.62+.10*math.cos(w),1.05),(.52-.10*math.sin(w+1),1.62+.10*math.sin(w),1.05));P0=((-.62,1.75,.72),(.95,1.55,.55));u=seg(t,KNIT-.0,KNIT+.12)
        ka=dict(o_=0,m='wteeth' if d<.5 else 'wsm',arms=tuple(tuple(mix(np.array(A0[j]),np.array(P0[j]),d)) for j in(0,1)),brow=mix(.42,-.15,d),rot=((mix(-.85+.25*math.sin(w),.2,d),mix(.5,0,d)),(mix(.85+.25*math.sin(w+1),-.3,d),mix(.5,0,d))),lean=(.10*k_,.03*math.sin(t*25)*k_),hx=.22*k_,hz=.05*math.sin(t*31)*k_,gx=0 if d<.5 else .2,gy=-.9*k_+.1*d,ps=.5+.25*d,es=1.1,lid=.30*k_+.5*d*(t<TURN),sw=int(k_>.5),blink=int(DONE+.12<t<DONE+.5))
    leanx=V3(-.0,0,0);hopw=.0
    p,E['vest'],wp,whd=wolf(T(WP[0],wy,WP[2])@R(roty(-.18)),t,vest=q['vest'],st=ka.pop('st',st),**ka);o+=p;_c['whd']=whd
    # --- the kitten
    ky=fally(t,KP[2]);kst=land(t,KP[2]);kx=1.55*(1-io(seg(t,POP+.02,POP+.24)))*(t>KNIT);KG=T(KP[0]+kx,ky,KP[2]+.15*(kx>0))@Sc(1.12);G_=q['cat'];k2={}
    pulling=(V0<=t<V1) or (H0-.3<t<S1) or (YANK<t<G1);ph=math.sin(t*2*pi*3.3);bk=0.
    if t<SHY or t>=GRAB-.36:
        a=1. if t<SHY else io(seg(t,GRAB,GRAB+.10));w=ph if V0<=t<V1 else 0;pre=0
        s0=0 if t<SHY else 1-a
        k2=dict(m='kgrin',yaw=mix(.25,.62,a),hy=mix(.35,-.38,a),lean=-.16*a-.10*w*(t<SHY)+.10*pre,gx=mix(.9,.55,a),gy=mix(.25,.75,a) if t<SHY or t>GRAB+.12 else .5,ps=.95,es=1.12,paws=((mix(-.20,.10,a),.52+.05*w,mix(.32,.42,a)-.10*w),(mix(.20,.22,a),.60-.05*w,mix(.34,.52,a)+.08*w)),hz=-.06*a)
    elif t<YANK:
        w=ph*(t>TUG2);lg=t<TUG2;dk=t>DARK
        k2=dict(m='kgrin' if not dk else 'ko',yaw=.30,hy=-.1 if lg else -.2,lean=-.08-.10*w,gx=.4 if lg else -.3,gy=.6 if lg else (.8 if not dk else .2),ps=.95 if not dk else .8,es=1.1+.15*dk,blink=int(lg and t<TUG2-.12 and t>SHY+.12 or 6.02<t<6.09),hop=.10*abs(math.sin(t*16))*(lg and t>SHY+.1),paws=((-.05,.50+.06*w,.42-.08*w),(.14,.56-.06*w,.46+.08*w)),hz=.10*math.sin(t*16)*lg)
    elif t<LOOK:
        w=ph*(t<G1);hang=win(t,THUD-.62,THUD-.05,.06)
        k2=dict(m='kgrin' if t<G1-.02 else 'ko',yaw=.25*(1-hang),hy=-.12*(1-hang),lean=-.10*(1-hang)-.13*w,gx=0,gy=(.5 if t<G1 else 0) if hang<.5 else (-.9 if t>THUD-.42 else 0),ps=.95 if t<G1 else .55,es=1.1+.2*hang,paws=((-.05,.50+.08*w,.42-.10*w),(.14,.56-.08*w,.46+.10*w)),blink=int(THUD<=t<THUD+.16))
    elif t<KNIT:
        l=io(seg(t,TAIL-.12,TAIL));c=io(seg(t,CAM_-.05,CAM_+.03));gr=t>GRIN;w=seg(t,Z0-.16,Z0)*(t<Z0);z=t>=Z0
        k2=dict(m='kscr' if z else 'kgrin' if gr else 'ko',yaw=.25,hy=mix(mix(-.15,-.62,l),-.22,c),hx=mix(.12*l,0,c),gx=mix(mix(.2,-.9,l),0,c),gy=mix(mix(-.6,-.55,l),.0,c),ps=.62 if z else .95 if gr else .75,es=1.12+.22*z+.10*osc(t-CAM_,30,7),lid=.30*(gr and not z),lean=.05-.16*w,paws=((-.05,.50+.07*w,.42-.08*w),(.14,.56+.10*w,.46)),blink=int(CAM_+.12<t<CAM_+.19))
        if t>Z1-.02:
            a=t-Z1;o_e=[]
            for j,g in enumerate((-1,1)):
                y0=.47;tc=CLINK-Z1+.07*j;y=y0-(y0-.180)*min(1,(a/tc)**2) if a<tc else .180+.10*abs(math.sin((a-tc)*15))*math.exp(-(a-tc)*7);o_e.append(KG@T(g*.19+.06*g*c01(a/tc),y,.42)@R(rotz(.35*g*c01(a/tc))))
            k2['feye']=o_e;k2.update(gx=0 if t<STARE else .5,gy=.0 if t<STARE else .8,ps=.6,lid=0,es=1.12,blink=0)
        if z and t<Z1: k2.update(gx=.7*math.sin(t*40),gy=-.5)
    else:   # hangs from the needles while he grows, then gets his eyes back
        u=io(seg(t,POP+.02,POP+.20));lift=.34*(1-u)+.55*4*u*(1-u);e=t>=POP-.06
        k2=dict(m='ko' if t<DONE-.2 else 'kgrin',yaw=.0+.25*u,gx=0 if t<SPOT-.08 else .9,gy=0 if t<SPOT-.08 else .2,ps=.8 if t<SPOT else 1.15,es=1.12+.14*osc(t-POP,30,6)+.15*osc(t-SPOT,28,6),hop=lift*(t>KNIT+.05),blink=int(12.80<t<12.87),hy=0 if t<SPOT-.08 else .35)
        if not e:
            k2['feye']=[]
            for j,g in enumerate((-1,1)): v=io(seg(t,POP-.30+.08*j,POP-.10+.06*j));a=np.r_[KP+V3(-.05+g*.28,ky+.20,.47),1.];b=KG@V4(g*.185,.92+.085+lift,.40);p_=a[:3]*(1-v)+b[:3]*v;k2['feye'].append(T(*p_)@Sc(1.12))
    p,E['cat'],khd,kr=kitten(KG,t,gone=G_,st=kst if G1<t<12 else 1.,**k2);o+=p;_c['khd']=khd
    pw=[ap(kr,V3(*x)) for x in k2.get('paws',((-.16,.44,.36),(.16,.44,.36)))]
    # --- the heap
    hp=heapn(t)
    HB=V3(-1.62,0,.05)
    if hp>.004:
        sz=.62+1.05*hp**.6;L_=len(md.HEAPN);k=int(md.HEAPN[min(L_-1,int(hp*L_))]);
        if _c.get('hp')!=k: setm('heap',md.M['heap'][0],md.M['heap'][1][:k]);_c['hp']=k
        zz=.05-.55*hp;o.append(I('heap',T(-1.55-.28*hp,(ky if t>G0 else 0)+md.hy(1.5,0),zz)@Sc(sz,sz*land(t,KP[2]),sz)@R(roty(0)),**F((.62,.56,.76),3.2,.1)))
    # --- the thread
    r=min(.10,max(.036,ww*.0088));act=None
    if t<V1 or t>=GRAB: act='vest'
    elif TUG2<t<H1: act='house'
    elif H1<=t<TR1: act='tree'
    elif TR1<=t<S1: act='sun'
    elif S1<=t<K1 : act='sky'
    elif K1<=t<G1: act='hill'
    if act:
        e=E.get(act)
        if e is None:
            hem=ap(whd,V3(0,0,0))
            e={'vest':_c.get('hem'),'house':HP+V3(.75,3.4,0),'tree':TP[1]+V3(0,2.5,0),'sun':SP+V3(-.2,1.8,0),'sky':None,'hill':V3(0,0,-9)}[act]
            if act=='vest': e=ap(T(WP[0],0,WP[2])@R(roty(-.18)),V3(-.42,.86,.42))
            if act=='sky': e=skypt(max(t,K0))
        a,b=pw;taut=1-.5*win(t,DARK,YANK,.1);w=.05*math.sin(t*70)*pulling
        d=e-b;Lg=np.linalg.norm(d);mid=(b+e)/2+V3(0,-.10*min(Lg,3)*(1-taut)-.02,0);side=V3(-d[1],d[0],0)/max(Lg,1e-6)
        u=np.linspace(0,1,40)[:,None];P=b*(1-u)**2+2*mid*u*(1-u)+e*u*u+side*(w*np.sin(u*pi*5)*min(Lg*.5,1.6));tail_=spl([a+V3(-.55,-.42,-.25),a+V3(-.30,-.22,-.05),a,b],14)
        o.append(yarn(np.r_[tail_[:-1],P],r,COL[act]))
    elif THUD-.6<t<Z1:   # the last thread goes to his own tail
        a,b=pw;gc_=KP+V3(0,ky,0);tp=(E['cat'] if E.get('cat') is not None and t>Z0 else TIP[0]);pu=seg(t,Z0-.16,Z0)
        P=spl([b,b+V3(.32,-.18*(1-pu),.10),gc_+V3(.78,.10,.35),gc_+V3(.30,.045,.72),gc_+V3(-.45,.045,.62),gc_+V3(-.98,.10,.20),gc_+V3(-.96,.42,-.10),tp],70);o.append(yarn(P,.036,COL['cat']))
    if KNIT<t<DONE:   # yarn flying from the heap to the needles
        for j in(0,1):
            a=V3(-1.7,ky+1.0,.1);b=wp[j][:3,3]+V3(0,.1,.3);w=t*26+j*2;P=spl([a,(a+b)/2+V3(-.2,.75+.25*math.sin(w),.3),b],30);c=list(COL.values())[int(t*14+j*3)%7];o.append(yarn(P,.040,c))
    if GRAB-.55<t<GRAB+.05 or DONE<t<=GRAB:   # the loose end below the hem
        e=ap(T(WP[0],0,WP[2])@R(roty(-.18)),V3(-.42,.86,.42));x=.07*math.sin(t*9);o.append(yarn(spl([e,e+V3(-.06+x*.3,-.18,.10),e+V3(-.16+x,-.30,.16),e+V3(-.12+x*1.3,-.44,.18)],16),.036,COL['vest']))
    # puffs
    for h_,c,rr in((THUD,V3(-.8,FY,1.3),1.),(THUD-.05,V3(.85,FY,0),1.3),(G0+.72,V3(PP[0],FY,PP[2]),1.3)):
        if h_<=t<h_+.45:
            a=(t-h_)/.45
            for i in range(10): an=i/10*2*pi;o.append(I('puff',T(*(c+V3(math.cos(an)*(.5+.8*eo(a))*rr,.10+.2*a,math.sin(an)*.5)))@Sc(.20*rr*math.sin(pi*min(1,a*.85+.15))+.01),(1,.95,.98),(.8,.7,.9),3*LK[0],H_|NOSHADOW,rim=0))
    return o
V4=lambda x,y,z:np.array([x,y,z,1.])
# ---------------- camera: x, y, width of the picture, pitch ----------------
VIEW=[0,0,3.,.0];FOV=.42
A_=(.22,1.98,3.75,.05)
def cam(t):
    return keys(t,(0,A_),(V0,(.16,1.95,3.6,.05)),(V1,(.20,1.95,3.9,.05)),(SHY+.12,(.28,2.05,3.55,.05)),(TUG2,(.25,2.0,3.6,.05)),(H0+.05,(-1.35,1.6,5.3,.12)),(PIG,(-1.45,1.4,5.0,.12)),(PIG+.14,(-1.8,1.25,3.9,.12)),(TR0-.03,(-1.8,1.25,3.7,.12)),(TR0+.24,(1.5,2.6,5.2,.08)),(SEE-.05,(.9,7.1,4.3,.0)),(S0,(.9,7.3,3.9,.0)),(S1,(.9,7.0,4.4,.0)),(DARK+.05,(.9,6.9,4.6,.0)),(DARK+.06,(-.25,1.9,5.2,.10)),(YANK,(-.25,1.9,4.9,.10)),(YANK+.25,(-.2,3.0,8.6,.20)),(G0,(-.2,2.7,8.4,.22)),(G1,(-.1,1.35,5.6,.16)),(THUD-.12,(.0,1.3,4.6,.10)),(THUD+.05,(.0,.75,4.8,.10)),(LOOK-.1,(-.2,.75,4.7,.10)),(TAIL,(-.75,-.25,2.75,.10)),(CAM_-.03,(-.72,-.22,2.65,.10)),(CAM_+.17,(-.12,.42,3.75,.10)),(Z0-.05,(-.16,.38,3.6,.10)),(Z0+.10,(-.05,.40,3.8,.10)),(CLINK,(-.05,.40,3.8,.10)),(STARE,(.1,.62,3.9,.08)),(KNIT-.08,(.1,.65,3.8,.08)),(KNIT+.15,(.2,.72,3.8,.10)),(12.36,(.1,.8,4.0,.10)),(12.72,(-.1,2.9,7.8,.14)),(DONE-.05,(-.1,2.9,7.4,.12)),(DONE+.18,(.2,1.95,4.1,.05)),(TEND,A_))
def shk(t):
    v=np.zeros(2)
    for h,a,d in((V0,14,9),(SHY,24,9),(PIG,34,8),(SEE,14,9),(S1,40,7),(YANK,46,6),(THUD,70,7),(G0+.72,20,8),(Z0,30,7),(POP,18,9),(DONE,18,9),(TURN+.12,30,8)):
        if 0<=t-h<1.2: v+=a*math.exp(-(t-h)*d)*np.array([math.sin((t-h)*83+1),math.cos((t-h)*71)])
    tl=t if t<TURN else t-TEND;r=5*(1-seg(t,V1-.2,V1))*(t<V1)+5*seg(t,TURN,TURN+.15)+4*win(t,H0,H1)+6*win(t,S0,S1)+9*win(t,K0,G1)+5*win(t,Z0,Z1,.05)+5*win(t,KNIT,DONE);return v+r*np.array([math.sin(tl*97),math.cos(tl*83)])
def setup(t):
    x,y,ww,p=cam(t);VIEW[:]=[x,y,ww,p];LK[0]=min(1.2,max(.42,(4./ww)**.75));sh=shk(t);h=ww*16/9
    tl=t if t<TURN else t-TEND;ro=.045*math.sin(tl*5+.6)*(1-seg(t,V1-.2,V1) if t<3 else seg(t,TURN,TEND))+.03*math.sin(t*9)*win(t,K0,G1,.2)
    f=s.cam_frame([0,0,0],h/2/math.tan(FOV/2),p,.0,FOV,46,ext=max(4.2,h*.62),light=(-.45,.86,.62),shake=sh,roll=ro);f.R=1e-4;return f,V3(x,y,0)
# ---------------- the knitted sky ----------------
SZ=-13.;SX=13.;SY0,SY1=-5.,15.;PX=60;SST=.44;CREAM=V3(255,249,236)
def skytex():
    if 'sky' in _c: return _c['sky']
    H=int((SY1-SY0)*PX);W=int(2*SX*PX);Y,X=np.mgrid[0:H,0:W];y=SY1-(Y+.5)/PX;x=X/PX-SX;b,ri,ci=md.stitch(-y/SST,x/SST);yc=-(ri+.2)*SST;xc=(ci+.5)*SST
    k=np.clip((yc+1)/14,0,1)[...,None];C=V3(150,226,255)*(1-k)+V3(44,140,240)*k
    for cx,cy,w in((-4.6,5.2,1.7),(4.9,4.0,1.5),(-3.4,9.6,1.5),(5.4,8.7,1.9),(-7.6,7.6,2.),(8.8,6.3,1.8),(-1.,12.6,1.8),(-9.6,3.2,2.),(9.2,11.5,2.),(4.,13.2,1.4)):
        d=np.minimum.reduce([np.hypot((xc-cx-a*w)/1.15,yc-cy-e*w)-r_*w for a,e,r_ in((-.7,0,.42),(0,.18,.62),(.7,0,.45),(.3,-.05,.5))]);d=np.where(yc<cy-.42*w,1,d);C=np.where((d<0)[...,None],V3(255,255,255),C)
    C=C*(V3(.66,.70,.80)+(1.04-V3(.66,.70,.80))*np.clip(b*1.25,0,1)[...,None]);_c['sky']=np.clip(C,0,255).astype(np.float32);return _c['sky']
def backdrop(t,pj,W,H,dark):
    g=und(t)['sky'];tx=skytex()
    if g>.995: return np.tile(CREAM.astype(np.float32),(H,W,1))
    if dark>0: tx=tx*(1-dark*np.array([.90,.88,.70],np.float32))
    if g>0:
        tx=tx.copy() if dark<=0 else tx;h=tx.shape[0];n=int(SST*PX);cut=int(g*h);cut=cut//n*n;fr=(g*h-cut)/n;w=tx.shape[1];tx[:cut]=CREAM;xe=int(w*fr) if (cut//n)%2==0 else int(w*(1-fr))
        if (cut//n)%2==0: tx[cut:cut+n,:xe]=CREAM
        else: tx[cut:cut+n,xe:]=CREAM
        a=np.arange(0,w,4);cv2.polylines(tx,[np.int32(np.c_[a,cut+n*((a<xe) if (cut//n)%2==0 else (a>xe))+4*np.sin(a*.12)])],False,(20,40,90),13,cv2.LINE_AA);cv2.polylines(tx,[np.int32(np.c_[a,cut+n*((a<xe) if (cut//n)%2==0 else (a>xe))+4*np.sin(a*.12)])],False,(110,196,255),7,cv2.LINE_AA)
        _c['skye']=V3(xe/PX-SX,SY1-(cut+n)/PX,SZ)
    q=[(-SX,SY1),(SX,SY1),(SX,SY0),(-SX,SY0)];D=np.float32([pj(V3(a,b,SZ)) for a,b in q]);hh,w=tx.shape[:2];M_=cv2.getPerspectiveTransform(np.float32([(0,0),(w,0),(w,hh),(0,hh)]),D);return cv2.warpPerspective(tx.astype(np.float32),M_,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=tuple(CREAM))
def skypt(t):
    g=und(t)['sky'];h=(SY1-SY0)*PX;n=int(SST*PX);cut=int(g*h)//n*n;fr=(g*h-cut)/n;w=2*SX*PX;xe=w*fr if (cut//n)%2==0 else w*(1-fr);return V3(max(-7,min(7,xe/PX-SX)),SY1-(cut+n)/PX,SZ+.1)
def lights(t): return io(seg(t,S1-.12,DARK))*(1-io(seg(t,YANK+.10,YANK+.75))) if t<8 else 0.
def bang(im,p,r,a,seed=0,col=((255,255,255),(255,240,110),(255,90,60))):
    k=[1.0,1.18,.80][min(2,int(a*30+.01))];g=np.random.default_rng(seed+int(a*30+.01))
    for sc,c in((1.22,(70,16,48)),(1.12,col[2]),(.86,col[1]),(.52,col[0])):
        n=13;P=[(p[0]+math.cos(i*pi/n)*r*k*sc*(1. if i%2==0 else .56)*g.uniform(.86,1.14),p[1]+math.sin(i*pi/n)*r*k*sc*(1. if i%2==0 else .56)*g.uniform(.86,1.14)) for i in range(2*n)];cv2.fillPoly(im,[np.int32(np.clip(np.array(P),-3e4,3e4)*16)],c,cv2.LINE_AA,4)
def rays(im,t,k,c=(.5,.42)):   # lines from the middle
    H,W=im.shape[:2];tl=t if t<TURN else t-TEND;g=np.random.default_rng(int(round((tl+2)*30))//2);ov=np.zeros((H,W),np.uint8);c=np.array([W*c[0],H*c[1]])
    for i in range(34): a=g.random()*2*pi;r0=g.uniform(.66,.90)*W;d=np.array([math.cos(a),math.sin(a)*1.35]);n=np.array([-d[1],d[0]]);w=g.uniform(.008,.024)*W;p=c+d*r0;q=c+d*W*1.6;cv2.fillConvexPoly(ov,np.int32([p*16,(q+n*w)*16,(q-n*w)*16]),255,cv2.LINE_AA,4)
    A=(ov.astype(np.float32)/255*.75*k)[...,None];return im*(1-A)+np.array([255,250,226],np.float32)*A
def base(t):
    f,c=setup(t);H,W=s.GH,s.GW;_tn[0]=0;EYES.clear();ins=cast(t);C=T(-c[0],-c[1],-c[2]);seen=set()
    for i in ins:
        if id(i) in seen: continue
        seen.add(id(i));m=np.eye(4);m[:3]=np.array(i['m']).reshape(3,4);i['m']=(C@m)[:3].ravel()
    pj=lambda P:(lambda q:np.array([f.cx+f.focal*q@np.array(f.r[:])/(q@np.array(f.f[:])),f.cy-f.focal*q@np.array(f.u[:])/(q@np.array(f.f[:]))]))(np.array(P)-c-np.array(f.cam[:]))
    dk=lights(t);bg=backdrop(t,pj,W,H,dk)
    im,he=s.render(f,ins);h=he.astype(np.float32)[...,None]/255;a=im.astype(np.float32);e=(h>0)&(h<1);a=np.where(e,cv2.erode(im,np.ones((3,3),np.uint8)).astype(np.float32),a)
    if dk>0: a=a*(1-dk*np.array([.88,.86,.68],np.float32))
    tl=t if t<TURN else t-TEND;b=max((1-seg(t,.25,.6))*.9 if t<1 else 0,seg(t,TURN,TURN+.2),.9*win(t,Z0,Z1,.05),.8*win(t,KNIT+.05,12.4,.1))
    if b>.02 and tl<1: bg=rays(bg,t,b)
    if t>G0:   # no line where the white floor ends
        for zz in(-60,7):
          yh=int(pj(V3(0,FY-.01,zz))[1]);yh=yh if yh<H*1.02 else 0;q=slice(max(0,yh-int(W*.05)),max(0,yh+int(W*.05)));z=e[q]&(np.abs(im[q].astype(int).max(2)-im[q].astype(int).min(2))[...,None]<200)&(cv2.dilate(im[q],np.ones((5,5),np.uint8)).min(2)[...,None]>200) if yh>0 else None
          if z is not None: a[q]=np.where(z,CREAM,a[q])
    out=bg*(1-h)+a*h
    if dk>.05 and EYES:
        i2,h2=s.render(f,list(EYES));h2=(h2.astype(np.float32)/255*dk)[...,None];out=out*(1-h2)+i2.astype(np.float32)*h2
    im=np.ascontiguousarray(np.clip(out,0,255).astype(np.uint8));_c['pj']=pj
    if -1e-6<=t-(CLINK)<.066: P_=pj(KP+V3(-.2,FY+.35,.4));[cv2.line(im,tuple(np.int32((P_+W*.10*np.array([math.cos(q),math.sin(q)]))*16)),tuple(np.int32((P_+W*.16*np.array([math.cos(q),math.sin(q)]))*16)),(70,30,60),max(3,int(W*.010)),cv2.LINE_AA,4) for q in(-2.5,-1.9,-1.2,-.6)]
    if SPOT<=t<GRAB:   # the loose end twinkles
        P_=pj(ap(T(WP[0],0,WP[2])@R(roty(-.18)),V3(-.56,.44,.62)));k=W*.075*(.6+.4*math.sin((t-SPOT)*24))*io(seg(t,SPOT,SPOT+.08))
        for q,l in((0,1),(pi/4,.5)):
            for u in range(4): an=q+u*pi/2;d=np.array([math.cos(an),math.sin(an)]);n=np.array([-d[1],d[0]]);cv2.fillConvexPoly(im,np.int32([(P_+n*k*.13)*16,(P_+d*k*l)*16,(P_-n*k*.13)*16]),(255,246,120),cv2.LINE_AA,4)
    return im
# ---------------- three words ----------------
Wt=(255,255,255);Yl=(255,232,80);Rd=(255,76,76)
def text(tx,sz,co):
    if (tx,sz,co) not in _c:
        im=Image.new('RGBA',(1300,420),(0,0,0,0));ImageDraw.Draw(im).text((650,210),tx,font=ImageFont.truetype(md.FONT,sz),anchor='mm',fill=co,stroke_width=max(10,sz//7),stroke_fill=(44,14,60,255));_c[tx,sz,co]=np.asarray(im).astype(np.float32)
    return _c[tx,sz,co]
def put(im,tx,sz,co,xx,yy,k=1.,rot=0):
    H,W=im.shape[:2];k=k*W/1080;M_=cv2.getRotationMatrix2D((650,210),-rot,k);M_[:,2]+=np.array([W*xx-650,H*yy-210]);q=cv2.warpAffine(text(tx,sz,co),M_,(W,H),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR);h=int(H*.34);A=q[:h,:,3:]/255;im=im.copy();im[:h]=(im[:h]*(1-A)+q[:h,:,:3]*A).astype(np.uint8);return im
def hud(im,t):
    tl=t if t<TURN else t-TEND;a0=TURN+.10-TEND
    if a0<=tl<1.30:
        k=min(1,.3+.7*eo(seg(tl,a0,a0+.12)))*(1+.03*math.sin(tl*40))*(1-ei(seg(tl,1.2,1.3)));im=put(im,"DON'T",128,Wt,.5,.070,k,-2+1.5*math.sin(tl*43));im=put(im,'PULL IT!',168,Yl,.5,.142,k,-2+1.5*math.sin(tl*43+1))
    return im
ZH=[(SHY,.08),(PIG,.12),(SEE,.06),(S1,.10),(YANK,.12),(THUD,.12),(CAM_,.07),(Z0,.10),(POP,.06),(DONE,.06),(TURN+.12,.08)]
def final(t):
    im=base(t);H,W=im.shape[:2];z=1.
    for h,am in ZH:
        a=t-h
        if 0<=a<.5: z=max(z,1+am*math.exp(-a*11))
    if any(-1e-6<=t-h<.032 for h in(PIG,THUD,Z0)): im=cv2.addWeighted(im,.45,np.full_like(im,255),.55,0)
    if z>1.002: im=cv2.warpAffine(im,np.float32([[z,0,W*.5*(1-z)],[0,z,H*.5*(1-z)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    dt=1/60.;jump=DARK+.05
    if not(t-dt<jump<t+dt or abs(t-jump)<.02):
        d=(cam(min(TEND,t+dt))-cam(max(0,t-dt)))[:2]/cam(t)[2]*W*.5;n=float(np.hypot(*d))
        if n>W*.010:
            n=min(n,W*.10);k=int(n)|1;K=np.zeros((k,k),np.float32);u=d/np.hypot(*d);cv2.line(K,tuple(np.int32(np.round((k-1)/2-u*np.array([1,-1])*(k-1)/2))),tuple(np.int32(np.round((k-1)/2+u*np.array([1,-1])*(k-1)/2))),1.,1);im=cv2.filter2D(im,-1,K/K.sum())
    if 'v' not in _c: Y,X=np.mgrid[0:H,0:W].astype(np.float32);_c['v']=(1-.16*np.clip(np.hypot((X/W-.5)*1.1,Y/H-.5)/.72,0,1)**2.6)[...,None].astype(np.float32)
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
