"""An elephant must not sneeze: the whole world is built of playing cards. He sneezes four times.
deck() holds every card of the world as arrays (home, size, colours, when it is blown away, when it comes down again) and cards(t) turns them into a few meshes.
The cards fall back into place by pure luck, and the last thing to come down is the feather that started it: that is the first frame."""
import sys,math,subprocess,numpy as np,cv2,ctypes as ct
import models as md
import scene as s
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,norm
from PIL import Image,ImageDraw,ImageFont
from scipy.interpolate import CubicSpline
FPS=30;pi=math.pi;V3=lambda *a:np.array(a,float);GLOSS=1024;H_=NOFOG|HERO;C_=H_|CAST;FL=H_|NOINK|FLAT|NOSHADOW
c01=lambda x:min(1.,max(0.,x));seg=lambda t,a,b:c01((t-a)/(b-a));io=lambda x:x*x*(3-2*x);eo=lambda x:1-(1-x)**3;ei=lambda x:x**3;mix=lambda a,b,u:a+(b-a)*u
osc=lambda a,w=24,d=8:0. if a<=0 else math.exp(-a*d)*math.sin(a*w)
win=lambda t,a,b,d=.1,e=None:min(io(seg(t,a,a+d)),1-io(seg(t,b-(e or d),b)))
def keys(t,*k):
    if t<=k[0][0]: return np.asarray(k[0][1],float)
    for (a,x),(b,y) in zip(k,k[1:]):
        if t<=b: return np.asarray(x,float)+(np.asarray(y,float)-np.asarray(x,float))*io((t-a)/(b-a))
    return np.asarray(k[-1][1],float)
# ---------------- the clock ----------------
PFF=.86;CARD1=1.06;AH1=1.56;CH1=2.10;SEEQ=2.52;CUC=2.96;AH2=3.30;TIE=3.62;TIED=3.92;SWELL=4.14;EARS=5.26;POP=5.72;INH=6.20;HUSH=7.30;CH3=7.76;VOID=9.16;LOOKK=9.44;BLESS=9.92;THX=10.62;ONE=11.08;RAIN=11.34;SUNB=12.72;FEA=12.86;LAND=14.02;SCR=14.20;TEND=14.5;NF=435
# ---------------- helpers ----------------
_tn=[0];_c={};LK=[1.]
sc3=lambda G:abs(np.linalg.det(G[:3,:3]))**(1/3)
def setm(name,v,t): s.L.set_mesh(md.ID[name],len(v),v.ctypes.data_as(ct.c_void_p),len(t),t.ctypes.data_as(ct.c_void_p))
def tube(P,r,vc,seg=16,**f):
    i=_tn[0]%md.NT;_tn[0]+=1;v,t=md.tubemesh(P,r,vc,seg);setm('tube%d'%i,v,t);return I('tube%d'%i,T(),**f)
def bez(a,b,c,n=18): u=np.linspace(0,1,n)[:,None];return a*(1-u)**2+2*b*u*(1-u)+c*u*u
def ap(M,p): return (M@np.r_[p,1.])[:3]
def eye(e,r,gx=0,gy=0,ps=1.,lid=0,lidr=0,lc=(1,1,1),ls=(.8,.6,.7),line=3.2,blink=0,ec=(1,1,1),wet=0,star=0):
    line*=LK[0]
    if blink: return [I('ball',e@Sc(r,r*1.05,r*.55),lc,ls,line,H_|NOSHADOW,rim=0)]+[I('blob',e@T(k*r*.17,blink*r*.25*(1-(k/5)**2)-blink*r*.1,r*.57)@Sc(r*.15,r*.11,r*.12),(.16,.07,.14),(1,1,1),0,FL) for k in range(-5,6)]
    g=e@T(gx*r*.42,gy*r*.42,r*.40)@R(roty(gx*.35)@rotx(-gy*.35));o=[I('ball',e@Sc(r,r*1.10,r*.60),ec,shade=(.84,.84,.97),line=line,flags=H_|NOSHADOW,rim=0)]
    if star: o+=[I('coin',e@T(0,0,r*.74)@R(roty(star)@rotx(pi/2))@Sc(r*1.9),shade=(.86,.66,.60),line=line,flags=H_|NOSHADOW,rim=0,spec=.6)]
    else: o+=[I('ball',g@Sc(.52*r*ps,.62*r*ps,.27*r),(.10,.06,.15),(1,1,1),0,FL),I('ball',g@T(-.17*r*ps,.25*r*ps,.25*r)@Sc(.19*r*ps,.21*r*ps,.06*r),line=0,flags=FL),I('ball',g@T(.19*r*ps,-.24*r*ps,.24*r)@Sc(.09*r*ps,.09*r*ps,.05*r),line=0,flags=FL)]
    if wet: o.append(I('ball',e@T(0,-r*.80,r*.42)@Sc(r*.72,r*(.16+.03*math.sin(wet*9)),r*.18),(.62,.90,1),(1,1,1),0,FL))
    if lid>0: o.append(I('lid',e@R(rotz(lidr))@T(0,r*1.12*(1-1.5*lid),0)@Sc(r*1.07,r*1.36,r*.74),lc,ls,line*.8,H_|NOSHADOW,rim=0))
    return o
def F(sh,line,rim=.3,fl=C_,**k): return dict(shade=sh,line=line*LK[0],flags=fl,rim=rim,**k)
def drops(G,pts,t,r=.05,sp=1.7):
    o=[]
    for i,(X,Y,Z) in enumerate(pts): w=(t*sp+i*.37)%1;o.append(I('ball',G@T(X*(1+.35*w),Y+.35*w-.55*w*w,Z)@Sc(r,r*1.5,r),(.45,.82,1),(.8,.9,1),2.4*LK[0],H_|NOSHADOW,rim=0,spec=.5))
    return o
def polar(x,z): return math.hypot(x,z)
mx=lambda P,Q,u:tuple(tuple(mix(np.array(a,float),np.array(b,float),u)) for a,b in zip(P,Q))
# ---------------- the cards ----------------
R_=np.random.default_rng(21)
WHT=(255,253,246);REDP=(236,40,70);BLKP=(58,44,86)
def deck():
    D={k:[] for k in('p','R','s','k','c','g','tr','v','w','tl','dr')}
    def add(p,Rm,s,k,back,light,g,tr,v,w,tl,pip=None,paper=WHT):
        D['p'].append(p);D['R'].append(Rm);D['s'].append(s);D['k'].append(k);D['c'].append((paper,back,light,pip or (REDP if k<2 else BLKP)));D['g'].append(g);D['tr'].append(tr);D['v'].append(v);D['w'].append(w);D['tl'].append(tl);D['dr'].append(R_.normal(size=3)*V3(.9,0,.9))
    rw=lambda a: norm(R_.normal(size=3))*R_.uniform(.5,1.)*a
    BL=((232,44,70),(255,150,160));GR=((72,182,92),(128,220,120));SK=((72,172,246),(128,206,255));YE=((255,204,40),(255,232,120));BR=((168,104,66),(206,146,96));VI=((126,84,226),(178,146,255))
    # the house: the front shows faces, the roof backs
    hx,hz,hk=HOUSE;Hm=T(hx,0,hz)@R(roty(-.38))@Sc(hk);cs=1.0
    def house(p,Rm,s,back,light,k,pip=None,paper=WHT):
        q=ap(Hm,V3(*p));d=q[0]-1.5;add(q,Hm[:3,:3]/hk@Rm,s*hk,k,back,light,'house',CH1+.012*max(0,d)+R_.uniform(0,.07),V3(R_.uniform(9,17),R_.uniform(1.,9),R_.uniform(-3,4)),rw(17),11.95+.16*p[1]+R_.uniform(0,.12),pip,paper)
    for j in range(2):
        for i in range(3):
            if (i,j)==(1,0): continue
            house(((i-1)*1.03,.74+j*1.47,1.02+.02*j),rotz(R_.normal()*.018),1.,*BL,(i+2*j)%4)
        for i in range(2):
            for sx in(-1,1): house((sx*1.56,.74+j*1.47,.5-i*1.03),roty(sx*pi/2)@rotz(R_.normal()*.02),1.,*BL,(i+j+1)%4)
    house((.0,.74,1.0),roty(pi)@rotz(.02),1.,*VI,1)
    for j in range(2):
        for i in range(4): house(((i-1.5)*.95,3.18+j*.82+.03*(i%2),1.02-j*.88),rotx(-pi/4+.0)@roty(pi)@rotz(R_.normal()*.04),1.02,*BL,i%4);house(((i-1.5)*.95,2.92+j*.82,-1.10+j*.88),rotx(pi/4)@rotz(R_.normal()*.04),1.02,*BL,i%4)
    for g in(-1,1): house((.85+.0*g,4.15,.10+.2*g),rotz(.02*g),.62,*YE,2);
    # the pines
    for n,(tx,tz,tk,yw) in enumerate(TREES):
        G=T(tx,0,tz)@Sc(tk)
        def tree(p,Rm,s,back,light,k): q=ap(G,V3(*p));add(q,Rm,s*tk,k,back,light,'tree',EARS+.06+.08*n+R_.uniform(0,.07),V3(-R_.uniform(9,16),R_.uniform(1,9),R_.uniform(-3,4)),rw(17),11.9+.17*p[1]+R_.uniform(0,.12))
        for i in range(4): a=i*pi/2+yw;tree((.20*math.sin(a),.45,.20*math.cos(a)),roty(a+pi),.62,*BR,0)
        for lv,(y,r,m,s) in enumerate(((1.05,.72,9,.92),(1.85,.52,8,.80),(2.55,.30,6,.66))):
            for i in range(m): a=i*2*pi/m+yw+lv*.4;tree((r*math.sin(a),y+.03*(i%2),r*math.cos(a)),roty(a+pi)@rotx(.50),s,(24,128,92),(70,182,120),i%4)
    # two card pyramids far away: the mountains
    for n,(px,pz,pk,yw,rows) in enumerate(PYR):
        G=T(px,0,pz)@R(roty(yw))@Sc(pk);an=.30;hh=1.45*math.cos(an);ww=1.45*math.sin(an)
        def mt(p,Rm,k,lie=0): q=ap(G,V3(*p));add(q,G[:3,:3]/pk@Rm,pk,k,*VI,'mt',EARS+.20+R_.uniform(0,.12),V3((1 if px>0 else -1)*R_.uniform(7,14),R_.uniform(2,10),R_.uniform(0,6)),rw(13),11.9+.15*p[1]+R_.uniform(0,.1))
        for j in range(rows):
            for i in range(rows-j):
                x=(i-(rows-j-1)/2)*(2*ww+.08)
                for sg in(-1,1): mt((x+sg*ww/2,j*(hh+.05)+hh/2,0),rotz(sg*an)@roty(sg*pi/2),(i+j)%4)
                if i<rows-j-1: mt((x+ww+.04,(j+1)*(hh+.05)-.03,0),roty(pi/2)@rotx(pi/2),0)
    # the sun: two stars of cards
    for i in range(24):
        a=i*2*pi/12+(pi/12 if i>=12 else 0);r=(1.0 if i<12 else .55);s=1.05 if i<12 else .95;q=V3(SUN[0]+r*math.sin(a),SUN[1]+r*math.cos(a),SUN[2]+(.10 if i>=12 else 0)+.016*(i%12));add(q,rotz(-a)@roty(pi),s,0,*YE,'sun',CH3+.17+R_.uniform(0,.05),V3(math.sin(a)*R_.uniform(6,12),math.cos(a)*9+R_.uniform(2,7),R_.uniform(6,20)),rw(18),SUNB-.30+.012*i)
    # the sky: a wall of blue backs, and clouds of white ones
    def vs(x,y): d=norm(V3(x-SUN[0],y-SUN[1]+.01,0));return V3(d[0]*R_.uniform(3,9),d[1]*6+R_.uniform(1,7),R_.uniform(16,34))
    for j in range(14):
        for i in range(17):
            x=(i-8)*1.36+.5*(j%2);y=-.6+j*1.92;d=math.hypot(x-SUN[0],y-SUN[1]);add(V3(x,y,-13+.05*(i%2)+.02*(j%3)),rotx(-.05)@rotz(R_.normal()*.025)@roty(pi),1.44,i%4,*SK,'sky',CH3+.20+d*.050+R_.uniform(0,.06),vs(x,y),rw(11),11.72+.040*y+.05*R_.random()+.012*abs(x))
    for cx,cy,ck in((-4.6,8.3,1.15),(4.6,6.7,1.),(-3.4,15.2,1.2),(5.2,13.8,1.1)):
        for n,(dx,dy,a) in enumerate(((-1.5,-.15,.45),(-.75,.25,.18),(0,.55,-.04),(.8,.28,-.22),(1.5,-.12,-.5),(-.3,-.2,1.5),(.6,-.25,1.62))): x,y=cx+dx*ck,cy+dy*ck;add(V3(x,y,-12.4+.05*n),rotz(a),1.05*ck,n%4,*SK,'sky',CH3+.18+math.hypot(x-SUN[0],y-SUN[1])*.050,vs(x,y),rw(13),12.35+.03*n,pip=(150,208,250))
    # the ground
    for j in range(24):
        for i in range(17):
            x=(i-8)*1.12+.55*(j%2);z=-12.6+j*1.18;y=hill(z)-.085-.035*(i%2);s=-math.atan(2*.055*max(0,z-2));d=math.hypot(x,z);dr=norm(V3(x,0,z)+1e-3)
            add(V3(x,y,z),rotx(-s)@rotx(pi/2+.06)@rotz(R_.normal()*.05),1.22,i%4,*(GR if (i*7+j*3)%5 else ((96,200,96),(150,232,130))),'ground',CH3+.34+d*.040+R_.uniform(0,.05),V3(dr[0]*R_.uniform(4,9),R_.uniform(6,13),dr[2]*6+R_.uniform(4,14)),rw(12),RAIN+.10+d*.040+R_.uniform(0,.1))
    o={k:np.array(v,float) if k not in('g','k') else np.array(v) for k,v in D.items()};o['v']=o['v']*1.;return o
hill=lambda z:-.055*max(0,z-2)**2
HOUSE=(4.15,-2.3,1.0);TREES=((-3.05,-1.2,1.05,.3),(-4.5,-3.4,1.25,1.1));PYR=((3.5,-9.6,1.40,-.5,3),(-3.9,-9.8,1.2,.55,3));SUN=(.9,9.6,-7.)
DK=deck()
# one card of the roof comes down first (after the smallest sneeze), one lands on the king's head before all the others
ROOF1=int(np.nonzero(DK['g']=='house')[0][16])
def axang(w,a):
    """rotation matrices for the vectors w*a"""
    v=w*a[:,None];n=np.linalg.norm(v,axis=1)+1e-9;k=v/n[:,None];K=np.zeros((len(v),3,3));K[:,0,1]=-k[:,2];K[:,0,2]=k[:,1];K[:,1,0]=k[:,2];K[:,1,2]=-k[:,0];K[:,2,0]=-k[:,1];K[:,2,1]=k[:,0];return np.eye(3)+np.sin(n)[:,None,None]*K+(1-np.cos(n))[:,None,None]*(K@K)
def tremor(t):
    tl=t-TEND if t>=SCR else t
    return .030*(tl<PFF)+.05*seg(t,AH1,CH1)*(t<CH1)+.045*seg(t,SWELL,EARS)*(t<EARS)+.05*seg(t,INH,HUSH-.1)*(t<HUSH)
def cards(t):
    n=len(DK['p']);p=DK['p'].copy();Rm=DK['R'].copy();s=DK['s'].copy();g=DK['g'];a=t-DK['tr'];b=DK['tl']-t;on=np.ones(n,bool);fly=(a>0)&(b>0)
    tm=tremor(t)
    if tm>0:
        i=(~fly)&(g!='ground')&(g!='sky');h=np.arange(n);Rm[i]=(axang(np.c_[.3*np.sin(h*1.7),.3*np.cos(h*2.3),np.ones(n)]*tm,np.sin(t*55+h*1.3)*(.4+.12*np.clip(p[:,1],0,5)))@Rm)[i]
    # the inhale drags at everything
    pull=seg(t,INH+.1,HUSH-.05)*(t<CH3)-.0
    if pull>0:
        i=(g!='ground')&(~fly);tp=V3(0,3.9,.9);d=tp-p;h=np.arange(n);p[i]=(p+d*(.035*pull*(1+.5*np.sin(t*38+h*1.1)))[:,None])[i];Rm[i]=(axang(np.c_[np.sin(h*2.1),np.cos(h*1.3),np.sin(h*.7)]*.16*pull,np.sin(t*44+h))@Rm)[i]
    life=np.where((g=='sky')|(g=='ground')|(g=='sun'),.95,1.5);i=fly&(a<life)
    if i.any():
        q=a[i][:,None];k=1.1;G_=np.array([9. if x in('house','tree','mt') else 5. for x in g[i]])[:,None];p[i]=p[i]+DK['v'][i]*(1-np.exp(-k*q))/k-V3(0,1,0)*G_*q*q*.5*(1+0*q);Rm[i]=axang(DK['w'][i],a[i])@Rm[i];s[i]*=1-np.clip((a[i]-life[i]+.15)/.15,0,1)
    dn=.62;j=fly&(b<dn)&(a>life)
    if j.any(): q=b[j][:,None];p[j]=p[j]+V3(0,1,0)*(15*q+14*q*q)+DK['dr'][j]*q*2;Rm[j]=axang(DK['w'][j]*.55,b[j])@Rm[j]
    c=-b;k=(c>0)&(c<.35)&(a>0)
    if k.any(): Rm[k]=axang(DK['w'][k]*.02,np.sin(c[k]*40)*np.exp(-c[k]*11))@Rm[k]
    on=(~fly)|i|j
    # the first card: tips off the roof and slides down
    if PFF<t<CH1:
        u=t-CARD1+.14
        if u>0: f=min(u,.62);z=V3(-.55*f*1.7,.28*math.sin(min(1,u/.2)*pi)-4.2*max(0,f-.12)**1.2,1.3*f*1.6);p[ROOF1]+=z;p[ROOF1,1]=max(p[ROOF1,1],.06);Rm[ROOF1]=rotz(1.6*f)@rotx(1.3*f*1.6)@Rm[ROOF1]
    o=[]
    for kk in range(4):
        P,N,O,K,Tt=md.CARD[kk];m=len(P)
        for nm,gs,fl in(('a',('house','tree','mt'),C_),('b',('ground',),H_),('c',('sky','sun'),H_|NOSHADOW)):
            i=on&(DK['k']==kk)&np.isin(g,gs)
            if nm=='b' and LK[0]<0: continue
            c_=int(i.sum());key='deck%s%d'%(nm,kk)
            if not c_: continue
            r=Rm[i];V=np.einsum('nij,mj->nmi',r,P)*s[i][:,None,None]+p[i][:,None];NN=np.einsum('nij,mj->nmi',r,N);OO=np.einsum('nij,mj->nmi',r,O);C=DK['c'][i][:,K]
            vv=np.concatenate([V,NN,OO,C],2).reshape(-1,12).astype(np.float32);tt=(Tt[None]+(np.arange(c_)*m)[:,None,None]).reshape(-1,3).astype(np.int32);vv=np.ascontiguousarray(vv);tt=np.ascontiguousarray(tt);setm(key,vv,tt);o.append(I(key,T(),**F((.70,.64,.82) if nm!='b' else (.58,.68,.78),2.3 if nm!='b' else 1.9,0,fl)))
    return o
for kk in range(4):
    for nm in 'abc': md.ID['deck%s%d'%(nm,kk)]=len(md.ID)
assert len(md.ID)<256
# ---------------- the elephant ----------------
ES=(.66,.60,.84)
TR=dict(rest=((0,1.42,1.10),(.02,.98,1.14),(.08,.82,1.38)),hold=((.0,1.74,1.28),(.04,1.70,1.66),(.10,1.98,1.92)),blow=((0,1.84,1.45),(0,1.80,1.95),(0,1.80,2.45)),up=((0,2.62,1.18),(0,3.25,1.12),(0,3.92,.98)),up2=((.26,2.02,1.46),(.66,2.60,1.36),(.56,3.36,1.06)),droop=((0,1.50,1.16),(0,1.06,1.20),(.0,.62,1.10)))
def tp(a,b=None,u=0.):
    a=np.array(TR[a] if isinstance(a,str) else a,float);return a if b is None else a+(np.array(TR[b] if isinstance(b,str) else b,float)-a)*u
def heat(red): return tuple(mix(np.ones(3),V3(1.30,.56,.52),red))
def knotpath(root,d0,t):
    """a trunk with a knot in it"""
    w=.03*math.sin(t*40);c=V3(.0,1.36+w,1.40);P=[root,root+d0*.30,V3(-.10,1.70,1.34),V3(-.27,1.40,1.30),V3(-.04,1.12,1.34),V3(.27,1.34,1.52),V3(.06,1.62,1.62),V3(-.16,1.38,1.66),V3(.08,1.10,1.50),V3(.20,.84,1.42),V3(.30,.66,1.62)];return np.array(P)
def elephant(G,t,trunk,m='e_scr',yaw=0,lean=(0,0),sq=1.,puff=0,hp=(0,0,0),hs=1.,gx=0,gy=0,ps=1.,es=1.,lid=0,blink=0,brow=.4,red=0,tip=1.,earf=0,arms=None,sweat=0,wet=0,tr0=1.,bulge=None,knot=0,step=None,air=0,cross=0):
    """hp: head pitch, yaw, roll; hs: how far the head is blown up; puff: how far the belly is; earf: ears out; bulge: (where 0..1, how much)"""
    hc=heat(red);f=F(ES,4.6,.35,C_,col=hc);g_=F(ES,4.2,.3,C_,col=hc);f0=F(ES,4.6,.35);g0=F(ES,4.2,.3);r=G@R(roty(yaw));k=sc3(G);b=r@T(0,.15,0)@R(rotx(lean[0])@rotz(lean[1]))@Sc(1/math.sqrt(sq),sq,1/math.sqrt(sq))@T(0,-.15,0)
    o=[I('ebody',b@T(0,.14*puff,0)@Sc(1+.34*puff,1+.20*puff,1+.34*puff),**f0)]
    hd=b@T(0,2.02+.34*puff+.30*(hs-1),.10)@R(roty(hp[1])@rotx(hp[0])@rotz(hp[2]))@Sc(hs);o.append(I('ehead',hd,**f));o.append(I(m,hd,line=0,flags=FL,rim=0))
    for g in(-1,1):
        fl=earf*1.0;o.append(I('ear',hd@T(g*.66,.12,-.06)@Sc(g,1,1)@R(roty(.62-.62*min(1,fl))@rotz(.06+.16*fl)),**g_));j=0 if g<0 else 1
        o+=eye(hd@T(g*.275,.20,.575)@R(roty(g*.25)@rotx(-.10)),.235*es,gx-cross*g*.55,gy,ps,lid,g*-.3,tuple(V3(.745,.69,.91)*hc),ES,3.6,blink,wet=wet)
        if not blink or brow>.5: o.append(I('blob',hd@T(g*.30,.20+.33*es,.60)@R(rotz(-g*brow))@Sc(.17,.045,.07),(.30,.20,.42),(1,1,1),0,FL))
        a=0 if step is None else step*2*pi+(0 if g<0 else pi);ft=r@T(g*.40,0,(.10 if step is None else .1+.4*math.cos(a)))@T(0,-.12*air,0);o+=[I('efoot',ft,**g0),tube(np.linspace(ap(ft,V3(0,.16,-.03)),ap(b,V3(g*.38,.55,0)),5),.235*k,md.EL*.97,**g0)]
        h=V3(*(arms[j] if arms else (g*1.0,.72,.42)));q=V3(g*(.66+.2*puff),1.28+.1*puff,.06);el=(q+h)/2+V3(g*.26,-.14,.05);P=np.array([ap(b,p) for p in bez(q,el,h,14)]);o.append(tube(P,np.linspace(.20,.155,14)*k,md.EL*.98,**g0));o.append(I('ehand',T(*P[-1])@R(b[:3,:3]/k)@Sc(k),**g0))
    # the trunk
    rt=ap(hd,V3(0,-.06,.50));d0=(hd[:3,:3]@V3(0,-.05,1.))/sc3(hd)
    if knot: P=np.array([rt]+[ap(r,q) for q in knotpath(ap(np.linalg.inv(r),rt),norm(V3(0,-.1,1)),t)[1:]])
    else: P=np.array([rt,rt+d0*.34*k]+[ap(r,q) for q in trunk])
    L=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))];n=64;u=np.linspace(0,1,n);C=CubicSpline(L/L[-1],P)(u);rad=np.interp(u,(0,.25,.8,.93,1.),(.285,.235,.175,.175+.05*tip,.19+.05*tip))*tr0
    if knot: rad=np.interp(u,(0,.2,1),(.25+.17*(hs-1),.17,.125))
    if bulge: rad=rad+bulge[1]*np.exp(-((u-bulge[0])/.10)**2)
    ring=(np.abs((u*15)%1-.5)<.11)[:,None]*(u>.12)[:,None];col=np.where(ring,md.ED,md.EL)*hc;tc=V3(255,92,110);e=md.st(.66,1.0,u)[:,None]*min(1,.35+.65*tip);col=np.minimum(255,col*(1-e)+tc*e*np.where(ring,.86,1.))
    v,tt=md.tubemesh(C,rad*k,col,22);setm('trunk',v,tt);o.append(I('trunk',T(),**F(ES,4.4,.3)))
    tg=norm(C[-1]-C[-3]);ax=norm(np.cross(tg,V3(0,1,.01)));up=np.cross(ax,tg);Mt=np.eye(4);Mt[:3,0]=ax;Mt[:3,1]=up;Mt[:3,2]=tg;Mt[:3,3]=C[-1];rr=rad[-1]*k
    o.append(I('ball',Mt@Sc(rr*1.0,rr*1.0,rr*.34),(1,.46,.52),ES,0,H_|NOINK|CAST,rim=0))
    for g in(-1,1): o.append(I('blob',Mt@T(g*rr*.38,0,rr*.25)@Sc(rr*.22*(1+.4*tip),rr*.34*(1+.4*tip),rr*.16),(.42,.06,.18),(1,1,1),0,FL))
    _c['tip']=C[-1];_c['tg']=tg;_c['ear']=[ap(hd,V3(g*.85,.1,0)) for g in(-1,1)];_c['tipM']=Mt
    if sweat: o+=drops(hd,((-.72,.60,.35),(.72,.60,.35),(-.86,.25,.3),(.86,.25,.3)),t,.06,2.1)
    return o
# ---------------- the king, the queen ----------------
KSH=(.72,.66,.84)
def royal(G,t,m='k_scr',arms=((-.8,1.2,.2),(.8,1.2,.2)),yaw=0,lean=(0,0),sq=1.,gx=0,gy=0,ps=1.,es=1.,lid=0,blink=0,brow=.4,who='king',crown=(0,0,0,0),legs=None,sweat=0,blank=0,mask=0,cuc=(0,0),cover=0,soot=0,nocrown=0):
    k=sc3(G);r=G@R(roty(yaw));b=r@T(0,.34,0)@R(rotx(lean[0])@rotz(lean[1]))@Sc(1/math.sqrt(sq),sq,1/math.sqrt(sq))@T(0,.75,0);f=F(KSH,4.,.0);o=[I(who,b,**f)]
    if not blank: o.append(I('kpip' if who=='king' else 'qpip',b,line=0,flags=FL,rim=0))
    if mask: o.append(I('mask',b,**F(KSH,2.4,0)))
    zf=.10 if mask else .075
    o.append(I(m,b@T(0,0,.045 if mask else 0),line=0,flags=FL,rim=0))
    for j,g in enumerate((-1,1)):
        o+=eye(b@T(g*.20,.20,zf),.185*es,gx,gy,ps,lid,g*-.25,(1,.99,.96) if not mask else (.47,.86,.59),KSH,3.,blink)
        if mask and cuc[j]<1: o.append(I('cuc',b@T(g*.20,.20-1.6*cuc[j]**2,zf+.14+.10*cuc[j])@R(rotx(pi/2+2*cuc[j])),**F(KSH,2.6,0)))
        if (not blink or brow>.5) and not mask: o.append(I('blob',b@T(g*.215,.20+.265*es,.085)@R(rotz(-g*abs(brow)))@Sc(.13,.038,.04),(.36,.20,.16),(1,1,1),0,FL))
        ft=r@T(g*.24,0,.02) if legs is None else r@T(*legs[j]);o+=[I('boot',ft,**f),tube(np.linspace(ap(ft,V3(0,.2,0)),ap(b,V3(g*.24,-.72,0)),5),.062*k,(90,60,120),10,**f)]
        h=V3(*arms[j])-V3(0,1.09,0);q=V3(g*.52,-.02,0);el=(q+h)/2+V3(g*.16,-.12,.06);P=np.array([ap(b,p) for p in bez(q,el,h,12)]);o+=[tube(P,.062*k,(90,60,120),10,**f),I('glove',T(*P[-1])@R(b[:3,:3]/k)@Sc(k*1.1),**f)]
    if who=='king': o.append(I('must',b@T(0,-.13,.13)@Sc(1.0,1.,1.),**F(KSH,2.6,.2)))
    if who=='queen': o.append(I('hair',b@T(0,.68,0),**F(KSH,3.6,.3)))
    if not nocrown: o.append(I('crown' if who=='king' else 'tiara',b@T(crown[0],.72+crown[1]+(.45 if who=='queen' else 0),crown[3])@R(rotz(crown[2]))@Sc(1. if who=='king' else .72),**F(KSH,3.4,.4,C_,spec=.8)))
    if sweat: o+=drops(b,((-.55,.45,.2),(.55,.45,.2)),t,.05,2.3)
    return o
KG=.94;KX=(1.90,.0,.66)   # where the king stands
# ---------------- air ----------------
def puffs(c,d,t,t0,n=12,v=8.,r=.26,sp=.35,seed=0,life=.5):
    a=t-t0
    if not 0<=a<life: return []
    q=np.random.default_rng(seed);o=[]
    for i in range(n): e=norm(d+q.normal(size=3)*sp);x=c+e*v*q.uniform(.25,1.)*(1-math.exp(-4*a))/4*1.9;w=r*q.uniform(.5,1.3)*min(1,a/.05)*(1-seg(a,life*.45,life));o.append(I('puff' if 0 else 'ball',T(*x)@Sc(max(w,1e-3)),(1,1,1),(.78,.86,1),2.6*LK[0],H_|NOSHADOW,rim=0))
    return o
# ---------------- who does what ----------------
def frameking(t,tl):   # hangs on the trunk, and screams
    j=.03*math.sin(tl*60);return royal(T(KX[0]+j*.5,.0,KX[2])@Sc(KG),t,'k_scr',((-.72,1.98+j,.42),(.78,1.86-j*2,.20)),yaw=-.42,lean=(-.05,.10+.03*math.sin(tl*47)),gx=-.55,gy=.55,ps=.5,es=1.26,brow=-.5,sweat=1,sq=1.02+.03*math.sin(tl*50),crown=(.06,.06+.03*math.sin(tl*40),-.18,0))
def actors(t):
    tl=t-TEND if t>=SCR else t;o=[];G=T();K_=T(*KX)@Sc(KG)
    queen=None
    # ---- 1 the tickle, and the smallest sneeze
    if tl<AH1:
        a=t-PFF
        if t>=SCR or t<PFF:
            j=.03*math.sin(tl*70);b_=.5+.5*math.sin(tl*11);o+=elephant(G,t,tp('hold')+V3(0,j+.05*b_,0),'e_wob',yaw=.62,lean=(-.05-.10*seg(tl,.3,PFF),.02),hp=(-.14-.20*seg(tl,.35,PFF),.05,.05+.02*math.sin(tl*50)),gx=.25,gy=.18,ps=.62,es=1.22+.08*seg(tl,.3,PFF),lid=.34*seg(tl,.45,PFF),brow=.62,red=.30+.35*seg(tl,0,PFF),earf=.55+.25*b_,arms=((-1.02,1.25,.5),(.72,1.15,.85)),sweat=1,wet=tl+9,sq=1+.03*math.sin(tl*50),puff=.18+.30*seg(tl,0,PFF),cross=.55)
            o+=frameking(t,tl)
        else:
            s_=math.exp(-a*9);r_=io(seg(a,.16,.34));o+=elephant(G,t,tp('hold','rest',.75*r_)+V3(0,-.25*s_*(1-r_),.2*s_),'e_gasp' if a<.18 else 'e_sm',yaw=.62,lean=(.12*s_,0),hp=(.10*s_,0,0),gx=.35,gy=.35*(1-r_)+.1,ps=.95,es=1.08,lid=.0,blink=-1 if a<.10 else 0,brow=.35,red=.3*(1-r_),earf=.2+.6*s_,sq=1-.10*osc(a,26,9),wet=0,arms=((-1.0,.8,.5),(.95,.8,.6)),cross=0)
            w=io(seg(t,CARD1+.30,CARD1+.42));lk=io(seg(t,CARD1-.05,CARD1+.05))*(1-w);o+=royal(K_,t,'k_wob' if w<.5 else 'k_joy',mx(((-.72,1.75,.42),(.72,1.35,.30)),((-.72,.9,.25),(.42,1.62,.36)),w),yaw=mix(-.35,.1,lk+w),gx=mix(-.4,.75,lk),gy=mix(.3,.45,lk),ps=.6 if w<.5 else 1,es=1.2-.1*w,brow=-.45 if w<.5 else .2,sweat=1,sq=1-.06*osc(t-CARD1-.3,22,7),blink=int(w>.9 and t<AH1-.03),crown=(.06,0,-.14,0))
            o+=puffs(_c['tip'],_c['tg'],t,PFF,5,2.6,.12,.3,3,.3)
    # ---- 2 the one that takes the house
    elif t<AH2:
        if t<CH1:
            u=seg(t,AH1,CH1-.10);w=.03*math.sin(t*70);o+=elephant(G,t,tp('rest','hold',io(u))+V3(0,.25*u+w,-.2*u),'e_gasp' if u<.55 else 'e_scr',yaw=.62,lean=(-.20*io(u),0),hp=(-.42*io(u),0,w),gx=.1,gy=.6,ps=.6,es=1.15,lid=.55*u,brow=.62,red=.5*u,earf=.3+.9*u,puff=.75*io(u),arms=((-1.15,1.3,.3),(1.1,1.3,.3)),wet=t,sq=1+.06*u)
            v=eo(seg(t,AH1+.05,AH1+.16));o+=royal(K_,t,'k_gasp' if t<AH1+.14 else 'k_scr',mx(((-.72,.9,.25),(.42,1.62,.36)),((-.95,1.45,.45),(.95,1.45,.45)),v),yaw=-.55*v,gx=-.5*v,gy=.5*v,ps=.5,es=1.1+.18*v,brow=-.5,sweat=1,lean=(-.12*v,.08*v),sq=1+.10*osc(t-AH1-.05,26,8),crown=(.04,.10*v,-.1,0))
        else:
            a=t-CH1;e=math.exp(-a*5);r_=io(seg(a,.42,.66));turn=io(seg(t,SEEQ-.10,SEEQ+.05));o+=elephant(G@T(-.22*eo(seg(a,0,.14)),0,-.1),t,tp('blow','rest',r_)+V3(0,.05*math.sin(a*70)*e,0),'e_gasp',yaw=.66,lean=(.30*e,0),hp=(.20*e-.02,0,0),gx=.6*r_,gy=.15*r_,ps=.55,es=1.18,blink=-1 if a<.36 else 0,brow=.5,red=.5*e,earf=.2+1.0*e,sq=1-.16*osc(a,24,7),arms=mx(((-1.1,.9,-.2),(1.1,.9,-.1)),((-.72,1.5,.62),(.72,1.5,.62)),r_),bulge=(min(1,a*9),.16*e),sweat=int(a>.4),tr0=1+.25*e)
            o+=puffs(_c['tip'],_c['tg']+V3(.5,0,0),t,CH1,26,17,.36,.28,5,.62);bl=math.exp(-a*3.2)
            o+=royal(K_,t,'k_scr' if a<.34 else 'k_gasp' if t<CUC else 'k_wob',mx(((-.60,1.0,.3),(1.15,1.5,-.2)),((-.62,1.0,.5),(.62,1.0,.5)),io(seg(a,.35,.5))),yaw=mix(-.3,.70,turn),gx=.3 if a<.34 else .55,gy=.0,ps=.42,es=1.24,brow=-.5,sweat=1,lean=(0,-.42*bl*(a<.5)-.0),sq=1+.05*math.sin(t*40)*bl,crown=(.16*bl+.05,.10*bl,-.5*bl-.12,0))
            c0=eo(seg(t,CUC,CUC+.25));c1=seg(t,CUC+.03,CUC+.36);queen=dict(cuc=(c1,0 if t<CUC+.12 else seg(t,CUC+.12,CUC+.42)),m='k_line' if t<CUC+.10 else 'k_gasp')
    # ---- 3 a knot
    elif t<INH:
        if t<SWELL:
            u=seg(t,AH2,TIE);kn=t>=TIE+.16;w=.03*math.sin(t*70)
            if not kn: o+=elephant(G,t,tp('rest','hold',io(u))+V3(0,w,0),'e_wob',yaw=.50,lean=(-.14*u,0),hp=(-.25*u,0,w),gx=.2,gy=.5,ps=.55,es=1.18,brow=.62,red=.45*u,earf=.3+.6*u,puff=.45*u,wet=t,sweat=1,arms=((-1.1,1.2,.3),(1.1,1.2,.3)))
            else: a=t-TIED;o+=elephant(G,t,None,'e_wob' if a<.1 else 'e_sm',yaw=.50,hp=(0,0,.04*osc(a,30,6)),gx=.15,gy=-.75 if t<SWELL-.06 else 0,ps=.8,es=1.16,brow=.45,red=.35,earf=.4,knot=1,puff=.35,sq=1-.08*osc(a,26,8),arms=((-1.0,.8,.5),(1.0,.8,.5)))
            hop=.55*math.sin(pi*seg(t,TIE-.04,TIED));sp=t*60;tie=TIE<=t<TIED
            A_=((-.55+.24*math.cos(sp),1.50+.24*math.sin(sp),.50),(.10+.24*math.cos(sp+2),1.50+.24*math.sin(sp+2),.55)) if tie else ((-.9,1.3,.4),(.7,1.3,.4)) if t<TIE else ((-.66,.95,.30),(.70,1.72,.40))
            o+=royal(T(mix(KX[0],KX[0]-.35,seg(t,TIE-.1,TIE+.05)*(1-seg(t,TIED,TIED+.12))),hop,KX[2]+.25)@Sc(KG),t,'k_scr' if t<TIED else 'k_joy',A_,yaw=-.5 if t<TIED else .15,gx=-.4 if t<TIED else 0,gy=.2 if t<TIED else 0,ps=.6 if t<TIED else 1.05,es=1.2 if t<TIED else 1.08,brow=-.5 if t<TIED else .25,sweat=int(t<TIED),sq=1+.10*osc(t-TIED,26,8),blink=int(TIED+.06<t<TIED+.20),crown=(.05,.1*hop,-.12,0))
        elif t<EARS:
            u=seg(t,SWELL,EARS);p=u**1.3;w=math.sin(t*70)*(.3+u);o+=elephant(G@T(.02*w,0,0),t,None,'e_wob',yaw=.40-.30*io(u),hp=(-.05,0,.035*w),hs=1+.62*p+.02*math.sin(t*26),gx=.22*math.sin(t*30)*u,gy=-.1,ps=.75-.40*u,es=1.15+.22*p,brow=.66,red=.35+.65*p,earf=.4+.25*math.sin(t*26)*u+.3*u,knot=1,puff=.35+.35*p,sweat=1,wet=t,arms=mx(((-1.0,.8,.5),(1.0,.8,.5)),((-1.35,1.05,.55),(1.35,1.05,.55)),p),sq=1+.03*w,air=0)
            bk=.55*io(u);o+=royal(T(KX[0]+bk+.25*p,0,KX[2])@Sc(KG),t,'k_joy' if u<.14 else 'k_wob' if u<.6 else 'k_scr',mx(((-.66,.95,.30),(.70,1.72,.40)),((-.50,1.15,.58),(.50,1.15,.58)),io(seg(u,.14,.3))),yaw=-.48*seg(u,.1,.2),gx=-.4,gy=.45,ps=1.05 if u<.14 else .5,es=1.08+.2*u,brow=.25 if u<.14 else -.5,sweat=int(u>.14),lean=(-.12*p,-.10*p),sq=1+.02*w,crown=(.02,.02+.05*abs(w)*u,-.1,0))
        else:
            a=t-EARS;e=math.exp(-a*3.2);un=t>=POP;q=t-POP
            o+=elephant(G@T(0,.30*math.sin(pi*seg(a,0,.3)),0),t,tp('blow','droop',io(seg(q,.1,.3)))+V3(.20*math.sin(q*60),.1*math.sin(q*50),0)*math.exp(-max(0,q)*6) if un else None,'e_scr' if a<.36 else 'e_gasp',yaw=.08,lean=(.0,.05*math.sin(a*60)*e),hp=(0,0,.10*math.sin(a*70)*e),hs=1+.62*math.exp(-a*7),gx=.5*math.sin(a*34)*e,gy=0,ps=.35,es=1.28,brow=.4,red=math.exp(-a*3),earf=1.5*max(e,.2)+.35*math.sin(a*90)*e,knot=0 if un else 1,arms=((-1.15,1.5,.4),(1.15,1.5,.4)),sq=1+.14*osc(a,28,6),air=int(a<.3))
            for j,g in enumerate((-1,1)): o+=puffs(_c['ear'][j],V3(g,.06,.05),t,EARS,16,17,.34,.22,11+j,.7);o+=puffs(_c['ear'][j],V3(g,.06,.05),t,EARS+.12,12,15,.30,.24,15+j,.6)
            d=eo(seg(a,.04,.2));o+=royal(T(KX[0]+.55+.25,0,KX[2]+.3)@Sc(KG),t,'k_scr' if a<.45 else 'k_wob',((-.85,.55,.45),(.85,.55,.45)),yaw=-.35,lean=(-.25*d*(1-seg(a,.5,.7)),0),sq=1-.42*d*(1-io(seg(a,.5,.7))),gx=-.3,gy=.4,ps=.4,es=1.2,brow=-.5,sweat=1,crown=(.15*d,.25*d*(1-seg(a,.3,.6)),-.35*d,0))
    # ---- 4 the breath before, and the big one
    elif t<VOID:
        if t<CH3:
            u=seg(t,INH,HUSH);p=io(u);w=math.sin(t*75)*u;hu=t>=HUSH
            o+=elephant(G@T(.015*w,0,0),t,tp('droop','up2' if not hu else 'up',eo(seg(t,INH,INH+.45)) if not hu else 1)+V3(.03*w,.05*w,0),'e_scr' if not hu else 'e_wob',yaw=.08,lean=(-.10*p,0),hp=(-.30*p,0,.02*w),hs=1+.16*p,gx=0,gy=.85 if not hu else -.05,ps=.6-.25*p,es=1.18+.14*p,blink=0,lid=.30*p*(not hu),brow=.64,red=.25+.75*p,earf=.4+.5*p+.2*w,puff=1.45*p,sq=1+.06*p-.10*seg(t,CH3-.10,CH3),arms=mx(((-1.15,1.5,.4),(1.15,1.5,.4)),((-1.5,1.35,.35),(1.5,1.35,.35)),p),sweat=1,wet=t,bulge=None,tr0=1+.15*p+.08*w)
            o+=royal(T(KX[0]+.35*(1-p),.0,KX[2]+.25)@Sc(KG),t,'k_scr' if not hu else 'k_wob',mx(((-1.0,1.5+.1*w,.25),(-.9,1.1-.1*w,.5)),((-.40,1.30,.42),(.40,1.30,.42)),float(hu)),yaw=-.30 if not hu else 0,lean=(0,.42*p*(not hu)+.05*w*(not hu)),gx=-.5*(not hu),gy=.5*(not hu),ps=.42,es=1.25,brow=-.55,sweat=1,blink=int(hu),legs=((-.05,0,.05),(.42,0,.0)) if not hu else None,crown=(-.20*p*(not hu),.20*p*(not hu)+.05*w,.30*p*(not hu),0),sq=1-.12*hu)
        else:
            a=t-CH3;e=math.exp(-a*2.2);w=math.sin(a*95)*e;sh=eo(seg(a,0,.9));o+=elephant(G@T(.03*w,0,0),t,tp('up','rest',io(seg(t,VOID-.42,VOID-.1)))+V3(.07*w,.15*osc(a,40,4),0),'e_scr' if a<.9 else 'e_gasp',yaw=.08*(1-sh),lean=(-.05*e,0),hp=(-.34*(1-io(seg(t,VOID-.42,VOID-.1))),0,.03*w),hs=1+.16*math.exp(-a*5),blink=-1 if a<1.05 else 0,brow=.6,red=math.exp(-a*2),earf=.3+1.1*e+.3*w,puff=1.45*math.exp(-a*5)-.0,es=1.15,ps=.5,gy=.1,sq=1-.24*math.exp(-a*5)+.03*w,arms=((-1.25,.75,.2),(1.25,.75,.2)) if a<.9 else ((-1.0,.8,.5),(1.0,.8,.5)),bulge=((a*6)%1.2,.16*e),tr0=1+.4*e,wet=0)
            for i in range(8): o+=puffs(_c['tip'],V3(.02,1,-.25),t,CH3+i*.07,9,26,.50,.16,30+i,.5)
            o+=royal(T(KX[0]+.1,0,KX[2]+.25)@Sc(KG),t,'k_wob',((-.40,1.30,.42),(.40,1.30,.42)) if a<1.1 else ((-.62,.85,.3),(.62,.85,.3)),blink=int(a<1.18),brow=-.55,ps=.4,es=1.25,sq=1-.30*math.exp(-a*3)+.03*w,lean=(0,-.18*e+.04*w),blank=int(a>.30),crown=(.1*e,.5*e,-.5*e,0),nocrown=int(a>.42),gx=0,gy=0)
            if .30<a<1.0: b=a-.30;o.append(I('crown',T(KX[0]+.3+2.5*b,2.0+9*b-3*b*b,KX[2]+6*b)@R(rotz(-9*b)@rotx(5*b)),**F(KSH,3.4,.4,C_,spec=.8)))
    # ---- 5 nothing left but manners
    elif t<FEA+.10:
        look=io(seg(t,VOID+.10,VOID+.25));l2=io(seg(t,LOOKK-.08,LOOKK+.08));nod=.06*math.sin(pi*seg(t,BLESS,BLESS+.25));sm=t>THX;up=io(seg(t,ONE+.05,ONE+.20))*(1-io(seg(t,SUNB+.1,SUNB+.25)));joy=t>SUNB+.02;rn=win(t,RAIN+.05,SUNB,.15);jv=(t-SUNB);hp_=.30*abs(math.sin(jv*pi/.24))*joy*(1-seg(t,FEA-.02,FEA+.08))
        o+=elephant(G@T(0,hp_,0),t,mx(TR['rest'],TR['up2'],.55*rn) if not joy else mx(TR['rest'],TR['up2'],.8*(1-seg(t,FEA-.04,FEA+.10))),'e_gasp' if t<LOOKK+.05 or (up>.5) else 'e_sm' if not joy else 'e_joy',yaw=mix(0,.42,l2)*(1-.6*up),hp=(-.30*up+.0,-.45*win(t,VOID+.12,LOOKK-.02,.10),0),gx=(-.8*look*(1-l2)+.60*l2)*(1-up),gy=.30*l2*(1-up)*0+.0+.9*up-.15*l2*(1-up),ps=.50 if t<THX else .9,es=1.16-.06*(t>THX),lid=.12*(sm and not up),brow=.45,red=.45*io(seg(t,LOOKK,LOOKK+.2))*(1-up),earf=.05+.25*up+.5*hp_,arms=((-.34,1.02,.86),(.34,1.02,.86)) if t<ONE+.1 else ((-1.0,1.0+.9*joy,.5),(1.0,1.0+.9*joy,.5)),sq=1+.02*math.sin(t*6)-.07*osc(t-THX,20,6),blink=int(THX+.14<t<THX+.30),air=hp_,tip=.6)
        hit=t-ONE;f_=t>=BLESS;o+=royal(T(KX[0]+.1,0,KX[2]+.25)@Sc(KG)@T(0,hp_*1.2,0),t,'k_line' if (t<BLESS or BLESS+.62<t<ONE) else 'k_gasp' if t<ONE else 'k_wob' if t<SUNB else 'k_joy',((-.62,.80,.25),(.62,.80,.25)) if t<BLESS or t>THX-.05 and t<SUNB else ((-.62,.80,.25),(.66,1.60,.45)) if t<SUNB else ((-.8,1.95,.3),(.8,1.95,.3)),yaw=-.45*l2*(1-up),gx=-.35*l2*(1-up),gy=.15*l2*(1-up)+.9*up,ps=.62,es=1.06+.16*up,lid=.42*(1-up)*(t<ONE),brow=-.06-.3*up,blank=int(t<12.35),nocrown=int(t<12.45),sq=1+.10*osc(hit,30,8)+nod*0,blink=int(VOID+.26<t<VOID+.33 or THX+.3<t<THX+.37),crown=(0,4*max(0,12.60-t)*(t<12.60),-.06,0),lean=(nod,0))
        if t>=ONE-.35 and t<RAIN+.35:   # the first card that comes down
            b=ONE-t;tx,ty=KX[0]+.1,2.02*KG-.18
            M_=T(tx+.3*max(0,b),ty+9*b,KX[2]+.25)@R(rotx(-pi/2+.08)@rotz(.4+6*b)) if b>0 else T(tx,ty+.02,KX[2]+.25)@R(rotz(.10*osc(-b,24,5)-.0)@rotx(-pi/2+.08)@rotz(.4)) if t<RAIN+.06 else T(tx+1.8*(t-RAIN-.06),ty-6*(t-RAIN-.06)**2,KX[2]+.5)@R(rotz(-5*(t-RAIN-.06))@rotx(-pi/2)@rotz(.4))
            o.append(CARD1M(M_@Sc(.72)))
    # ---- 6 the feather
    else:
        u=seg(t,FEA,LAND);h=io(seg(t,LAND-.30,LAND));fp=_c['fp'](t);d=fp-V3(.9,2.3,.6);gx_=float(np.clip(d[0]*.5+.15,-1,1));gy_=float(np.clip(d[1]*.55,-.9,1));aft=t-LAND;s_=max(0,1-aft*99)
        o+=elephant(G,t,tp('rest','hold',io(seg(t,FEA+.25,LAND-.25)))+V3(0,-.10*osc(aft,24,8),0),'e_sm' if t<LAND-.42 else 'e_gasp',yaw=.42+.20*h,lean=(-.05*h,0),hp=(-.16*max(gy_,0)-.14*h*0,0,0),gx=gx_*.6,gy=gy_,ps=.9-.3*h,es=1.10+.12*h,brow=.45,red=.30*h,earf=.05+.5*h,arms=mx(((-1.0,1.0,.5),(1.0,1.0,.5)),((-1.02,1.25,.5),(.72,1.15,.85)),h),cross=.55*h,puff=.18*h,sweat=0)
        o+=royal(T(KX[0]+.1*(1-h),0,KX[2]+.25*(1-h))@Sc(KG),t,'k_line' if t<LAND-.42 else 'k_wob' if t<LAND+.03 else 'k_gasp',mx(((-.62,.80,.25),(.62,.80,.25)),((-.5,1.15,.5),(.5,1.15,.5)),h),yaw=-.35,gx=float(np.clip((fp[0]-KX[0])*.5,-1,1)),gy=float(np.clip((fp[1]-1.5)*.5,-1,1)),ps=.8-.35*h,es=1.10+.16*h,brow=.1-.5*h,crown=(0,0,-.06-.1*h,0),sweat=int(h>.5))
    # the queen sits in her house the whole time
    if t<EARS+.9 or t>12.75:
        q=queen or dict(cuc=(0,0),m='k_line');fl=t-EARS
        if t>=AH2 and t<TEND-2: q=dict(cuc=(1,1),m='k_wob' if t<EARS else 'k_scr')
        hx,hz=HOUSE[:2];Q=T(hx-.55,0,hz+.10)@R(roty(-.25))@Sc(.98)
        if 0<fl<2: Q=T(hx-.55+13*fl,3.*fl,hz+.1+2*fl)@R(rotz(-9*fl))@Sc(.98)
        o+=royal(Q,t,q['m'],((-.50,.95,.4),(.50,.95,.4)) if t<CUC+.15 else ((-.78,1.5,.3),(.78,1.5,.3)),yaw=0,ps=.42,es=1.22 if t>CUC+.1 else 1.,gx=-.35,gy=.1,brow=.3,who='queen',mask=1,cuc=q['cuc'],sq=1+.10*osc(t-CUC-.14,26,8))
    return o
def CARD1M(M_):
    P,N,O,K,Tt=md.CARD[1];c=V3(*((WHT,(232,44,70),(255,150,160),REDP)))[:] if 0 else np.array((WHT,(232,44,70),(255,150,160),REDP),float)
    v=np.concatenate([P,N,O,c[K]],1).astype(np.float32);v=np.ascontiguousarray(v);setm('dA',v,np.ascontiguousarray(Tt));return I('dA',M_,**F((.70,.64,.82),2.6,0))
# ---------------- the feather: on the nose, in the air, on the nose ----------------
TIP0=V3(1.22,2.10,1.50)
def fpath(t):
    u=seg(t,FEA-.4,LAND);e=1-u;return V3(TIP0[0]+1.15*math.sin(u*pi*3.0)*e**.8,TIP0[1]+.10+6.2*e**1.25+.22*abs(math.sin(u*pi*3.))*e,TIP0[2]+.2*e)
_c['fp']=fpath
def feather(t):
    tl=t-TEND if t>=SCR else t;f=F((.80,.62,.80),3.2,0,C_)
    if t<PFF or t>=LAND:   # it stands on the tip and trembles
        p=_c['tip'];q=_c['tg'];wb=.10*math.sin(tl*33)+.10*math.sin(tl*9);return [I('feather',T(*(p+q*.06))@R(roty(-.25)@rotz(-.42+wb+(.5*osc(t-LAND,18,7) if t>=LAND else 0)))@Sc(1.22),**f)]
    if t<PFF+.9: a=t-PFF;p=TIP0+V3(.2+1.0*a,7.5*(1-math.exp(-2.6*a)),0);return [I('feather',T(*p)@R(rotz(-.4-7*a)@roty(9*a))@Sc(1.22),**f)]
    if t>=FEA-.4: u=seg(t,FEA-.4,LAND);e=1-u;p=fpath(t);return [I('feather',T(*p)@R(roty(-.25)@rotz(-.42+1.15*math.cos(u*pi*3.)*min(1,e*3)))@T(0,-.0*e,0)@Sc(1.22),**f)]
    return []
def sunface(t):
    if CH3+.19<t<SUNB-.02: return []
    y=SUN[1];tl=t-TEND if t>=SCR else t;w=seg(t,INH,INH+.25)*(t<CH3);sc=1+.25*osc(t-SUNB,24,7) if t>=SUNB else 1;Q=T(SUN[0],y,SUN[2]+.45)@R(rotx(.10))@Sc(sc);o=[]
    for g in(-1,1): o+=eye(Q@T(g*.42,.14,.0),.33*(1+.45*w),-.1,-.8 if t<CH3 else -.3,.9-.45*w,line=3.4)
    o.append(I('blob',Q@T(0,-.48,.0)@Sc(.16+.06*w,.09+.15*w,.08),(.55,.16,.12),(1,1,1),0,FL));return o
def cast(t): o=actors(t);return cards(t)+o+feather(t)+sunface(t)
# ---------------- camera: x, y, z, width of the picture, pitch, yaw ----------------
FOV=.42;VIEW=[0]*6
A_=(.80,1.98,0,4.30,.17,0)
def cam(t):
    if t>=SCR: return np.array(A_,float)
    return keys(t,(0,A_),(PFF-.05,(.86,2.05,0,3.85,.17,0)),(PFF+.10,(.95,2.3,0,4.6,.17,0)),(CARD1+.05,(1.75,2.35,0,5.3,.17,0)),(AH1,(1.15,1.95,0,4.3,.17,0)),(CH1-.08,(.90,2.1,0,4.0,.17,0)),(CH1+.14,(1.9,2.6,0,6.7,.17,0)),(SEEQ-.05,(2.3,2.2,0,5.4,.17,0)),(SEEQ+.25,(2.75,1.45,0,3.5,.17,0)),(AH2-.02,(2.75,1.45,0,3.3,.17,0)),(AH2+.24,(.90,1.85,0,4.2,.17,0)),(TIED,(.90,1.75,0,4.0,.17,0)),(SWELL,(.85,1.8,0,4.1,.17,0)),(EARS-.35,(.78,2.1,0,5.2,.17,0)),(EARS-.05,(-.1,2.5,0,6.9,.17,0)),(EARS+.14,(-.05,2.9,0,8.0,.17,0)),(POP,(.2,2.7,0,7.0,.17,0)),(INH,(.55,2.1,0,5.0,.17,0)),(HUSH-.02,(.50,2.6,0,5.0,.15,0)),(HUSH+.26,(.5,6.5,0,11.4,.13,0)),(CH3-.02,(.5,6.5,0,11.2,.13,0)),(CH3+.14,(.5,6.8,0,12.6,.13,0)),(CH3+.75,(.5,6.8,0,12.9,.13,0)),(VOID-.02,(.9,1.9,0,5.6,.17,0)),(LOOKK,(.95,1.65,0,4.8,.17,0)),(BLESS,(.95,1.9,0,4.3,.17,0)),(ONE-.1,(.95,1.9,0,4.2,.17,0)),(ONE+.14,(.95,2.0,0,4.5,.17,0)),(RAIN+.35,(.9,4.0,0,9.0,.15,0)),(SUNB,(.9,4.8,0,10.2,.14,0)),(FEA+.16,(.9,3.3,0,6.3,.16,0)),(LAND-.12,(.84,2.2,0,4.4,.17,0)),(SCR,A_))
SHK=((PFF,12,12),(CH1,85,5),(TIED,20,10),(EARS,95,4.5),(POP,26,9),(CH3,130,2.6),(ONE,10,12),(SUNB,16,9),(LAND,5,12))
def shk(t):
    v=np.zeros(2)
    for h,a,d in SHK:
        if 0<=t-h<1.6: v+=a*math.exp(-(t-h)*d)*np.array([.5*math.sin((t-h)*83+1),math.cos((t-h)*71)])
    r=5*(t<PFF)+5*(t>=SCR)+6*win(t,AH1,CH1,.3,.01)+9*win(t,SWELL+.2,EARS,.5,.01)+10*win(t,INH,HUSH,.5,.01)+5*win(t,RAIN,SUNB,.1);tl=t if t<SCR else t-TEND;return v+r*np.array([math.sin(tl*97),math.cos(tl*83)])
def setup(t):
    x,y,z,ww,p,yw=cam(t);VIEW[:]=[x,y,z,ww,p,yw];LK[0]=min(1.25,max(.42,(4.4/ww)**.75));h=ww*16/9;tl=t if t<SCR else t-TEND;ro=.040*math.sin(tl*5+.9)*((1-seg(t,PFF-.05,PFF)) if t<3 else float(t>=SCR))+.05*win(t,AH1,CH1,.4,.02)-.04*win(t,SWELL,EARS,.8,.02)+.03*math.sin(t*9)*win(t,INH,HUSH,.3)
    f=s.cam_frame([0,0,0],h/2/math.tan(FOV/2),p,yw,FOV,46,ext=max(5.2,min(h*.62,15)),light=(-.45,.90,.62),shake=shk(t),roll=ro);f.R=1e-4;return f,V3(x,y,z),ro
# ---------------- what is behind the cards: the table they were built on ----------------
def felt(f,c,H,W):
    if 'felt' not in _c:
        g=np.random.default_rng(4).random((H//2,W//2)).astype(np.float32);_c['felt']=cv2.resize(cv2.GaussianBlur(g,(0,0),.8),(W,H))-.5
    Y,X=np.mgrid[0:H,0:W].astype(np.float32);q=f.focal/VIEW[3]/ (f.focal/ (VIEW[3])) ;r=np.hypot((X-W*.5)/W,(Y-H*.52)/H*1.25);k=np.exp(-(r/.52)**2)[...,None];return np.array([6,50,46],np.float32)*(1-k)+np.array([34,158,104],np.float32)*k+_c['felt'][...,None]*26
def bang(im,p,r,a,seed=0,col=((255,255,255),(255,240,110),(255,90,60))):
    k=[1.0,1.18,.80][min(2,int(a*30+.01))];g=np.random.default_rng(seed+int(a*30+.01))
    for sc,c in((1.22,(70,16,48)),(1.12,col[2]),(.86,col[1]),(.52,col[0])):
        n=13;P=[(p[0]+math.cos(i*pi/n)*r*k*sc*(1. if i%2==0 else .56)*g.uniform(.86,1.14),p[1]+math.sin(i*pi/n)*r*k*sc*(1. if i%2==0 else .56)*g.uniform(.86,1.14)) for i in range(2*n)];cv2.fillPoly(im,[np.int32(np.clip(np.array(P),-3e4,3e4)*16)],c,cv2.LINE_AA,4)
def rays(im,t,k,c=(.5,.45),co=(255,250,226)):
    H,W=im.shape[:2];tl=t if t<SCR else t-TEND;g=np.random.default_rng(int(round((tl+2)*30))//2);ov=np.zeros((H,W),np.uint8);c=np.array([W*c[0],H*c[1]])
    for i in range(34): a=g.random()*2*pi;r0=g.uniform(.62,.86)*W;d=np.array([math.cos(a),math.sin(a)*1.35]);n=np.array([-d[1],d[0]]);w=g.uniform(.008,.024)*W;p=c+d*r0;q=c+d*W*1.6;cv2.fillConvexPoly(ov,np.int32([p*16,(q+n*w)*16,(q-n*w)*16]),255,cv2.LINE_AA,4)
    A=(ov.astype(np.float32)/255*.8*k)[...,None];return im*(1-A)+np.array(co,np.float32)*A
def gust(im,p,d,wd,t,k,n=26,seed=0,inward=0,ln=.5):
    """white streaks that leave p in the direction d (pixels), or run into it"""
    H,W=im.shape[:2];ov=np.zeros((H,W),np.uint8);q=np.random.default_rng(seed);d=np.array(d,float);L=np.hypot(*d);u=d/L;nn=np.array([-u[1],u[0]])
    for i in range(n):
        a=q.uniform(-1,1);ph=(q.random()+t*q.uniform(2.6,4.2))%1;ph=1-ph if inward else ph;s0=ph;s1=min(1.25,ph+ln*q.uniform(.2,.6));f=lambda s_:np.array(p)+u*L*s_+nn*a*wd*(.10+s_**1.05);w=W*q.uniform(.003,.011)*(.5+s1);x0,x1=f(s0),f(s1);cv2.fillConvexPoly(ov,np.int32(np.clip([x0*16,(x1+nn*w)*16,(x1-nn*w)*16],-5e5,5e5)),255,cv2.LINE_AA,4)
    A=(ov.astype(np.float32)/255*k)[...,None];return im*(1-A)+255*A
def base(t):
    f,c,ro=setup(t);H,W=s.GH,s.GW;_tn[0]=0;ins=cast(t);C=T(-c[0],-c[1],-c[2]);seen=set()
    for i in ins:
        if id(i) in seen: continue
        seen.add(id(i));m=np.eye(4);m[:3]=np.array(i['m']).reshape(3,4);i['m']=(C@m)[:3].ravel()
    pj=lambda P:(lambda q:np.array([f.cx+f.focal*q@np.array(f.r[:])/(q@np.array(f.f[:])),f.cy-f.focal*q@np.array(f.u[:])/(q@np.array(f.f[:]))]))(np.array(P)-c-np.array(f.cam[:]));_c['pj']=pj
    bg=felt(f,c,H,W)
    if CH3+.3<t<12.2:   # soft shadows on the felt
        Y,X=np.mgrid[0:H,0:W].astype(np.float32);px=W/VIEW[3]
        for x,z,r in((.25,.05,1.35),(KX[0]+.35,KX[2]+.15,.72)): p=pj(V3(x,0,z));bg=bg*(1-.55*np.exp(-(((X-p[0])/(r*px))**2+((Y-p[1])/(r*px*.26))**2)**1.5))[...,None]
    im,he=s.render(f,ins);h=he.astype(np.float32)[...,None]/255;a=im.astype(np.float32);e=(h>0)&(h<1);a=np.where(e,cv2.erode(im,np.ones((3,3),np.uint8)).astype(np.float32),a);im=bg*(1-h)+a*h
    # heat, darkness round the elephant, light
    red=.0;dk=.42*win(t,SWELL+.2,EARS,.7,.01)+.45*win(t,INH+.1,CH3,.7,.01)+.16*win(t,AH1,CH1,.4,.01)
    if t<PFF or t>=SCR: dk=.20
    if dk>0:
        Y,X=np.mgrid[0:H,0:W].astype(np.float32);p=pj(V3(.5,2.1,.5));l=np.exp(-(((X-p[0])/(W*.56))**2+((Y-p[1])/(W*.72))**2)**1.5)[...,None];im=im*(1-dk*np.array([.45,.95,.90],np.float32)*(1-l)*1.15)
    im=np.clip(im,0,255).astype(np.float32);tip=pj(_c['tip'])
    if CH1<=t<CH1+.42: im=gust(im,tip,(W*.95,-W*.10),W*.46,t,.9*(1-seg(t,CH1+.2,CH1+.42)),34,1)
    if PFF<=t<PFF+.16: im=gust(im,tip,(W*.2,-W*.14),W*.08,t,.8,8,1)
    if EARS<=t<EARS+.62:
        for j,g in enumerate((-1,1)): im=gust(im,pj(_c['ear'][j]),(g*W*.72,-W*.02),W*.34,t,.9*(1-seg(t,EARS+.35,EARS+.62)),30,2+j)
    if INH+.05<t<HUSH:
        k=seg(t,INH+.05,INH+.35)*.75
        for j,a_ in enumerate((-2.75,-2.2,-1.57,-.95,-.40)): im=gust(im,tip,(W*1.1*math.cos(a_),W*1.1*math.sin(a_)),W*.30,t,k,13,7+j,1)
    if CH3<=t<CH3+1.1: im=gust(im,tip,(W*.02,-H*.62),W*.42,t,.95*(1-seg(t,CH3+.7,CH3+1.1)),46,5)
    if t<PFF or t>=SCR: im=rays(im,t,.75)
    if INH<t<HUSH: im=rays(im,t,.5*seg(t,INH,INH+.3))
    im=np.ascontiguousarray(np.clip(im,0,255).astype(np.uint8))
    for h_,r,sd in((CH1,.34,1),(EARS,.0,2),(CH3,.42,3)):
        if r and -1e-6<=t-h_<.095: bang(im,tip,W*r*(.7 if h_==CH3 else 1),t-h_,sd)
    if -1e-6<=t-EARS<.095:
        for j in(0,1): bang(im,pj(_c['ear'][j]),W*.17,t-EARS,4+j)
    return im
# ---------------- words ----------------
def words(lines,size,key):
    if key not in _c:
        S=2;im=Image.new('RGBA',(1080*S,620*S),(0,0,0,0));d=ImageDraw.Draw(im);y=300*S-(len(lines)-1)*size*S*.54
        for tx,c in lines: f=ImageFont.truetype(md.FONT,int(size*S*(1.0 if len(tx)<10 else .86)));d.text((540*S,y+10*S),tx,font=f,anchor='mm',fill=(40,8,44,255),stroke_width=17*S,stroke_fill=(40,8,44,255));d.text((540*S,y),tx,font=f,anchor='mm',fill=c,stroke_width=3*S,stroke_fill=c);y+=size*S*1.10
        _c[key]=np.asarray(im.resize((1080,620),Image.LANCZOS)).astype(np.float32)
    return _c[key]
def put(im,q,x,y,k,rot=0):
    if k<.02: return im
    H,W=im.shape[:2];z=k*W/1080;M_=cv2.getRotationMatrix2D((q.shape[1]/2,300 if q.shape[0]==620 else q.shape[0]/2),-rot,z);M_[:,2]+=np.array([x*W-q.shape[1]/2,y*H-(300 if q.shape[0]==620 else q.shape[0]/2)]);q=cv2.warpAffine(q,M_,(W,H),flags=cv2.INTER_AREA if z<1 else cv2.INTER_LINEAR);A=q[...,3:]/255;return (im*(1-A)+q[...,:3]*A).astype(np.uint8)
def bubbleimg(tx,col,w=620):
    if tx not in _c:
        S=3;im=Image.new('RGBA',(w*S,420*S),(0,0,0,0));d=ImageDraw.Draw(im);ik=(44,14,60,255);f=ImageFont.truetype(md.FONT,(146 if len(tx)<7 else 118)*S);m=w*S//2
        for g,c in((0,ik),(13*S,(255,255,255,255))): d.rounded_rectangle((20*S+g,20*S+g,(w-20)*S-g,280*S-g),(110*S-g),fill=c);d.polygon([(m-60*S+g*1.3,262*S-g),(m+60*S-g*1.3,262*S-g),(m,395*S-g*2.4)],fill=c)
        d.text((m,148*S),tx,font=f,anchor='mm',fill=col);_c[tx]=np.asarray(im.resize((w,420),Image.LANCZOS)).astype(np.float32)
    return _c[tx]
def hud(im,t):
    tl=t if t<SCR else t-TEND;pop=lambda a:min(1.,eo(seg(a,0,.10)))*(1+.18*osc(a-.06,34,9))
    if tl<PFF+.05: im=put(im,words([("DON'T",(255,255,255,255)),('SNEEZE!',(255,226,60,255))],168,'w1'),.5,.135,(1 if t<SCR else 1)*(1+.03*math.sin(tl*40))*(1-ei(seg(tl,PFF-.02,PFF+.05))),-3+1.2*math.sin(tl*31))
    if BLESS<=t<ONE: im=put(im,bubbleimg('BLESS YOU.',(44,30,70,255),1000),.56,.215,.78*pop(t-BLESS)*(1-seg(t,ONE-.10,ONE)),1.5*math.sin(t*5))
    return im
ZH=[(CH1,.12),(TIED,.05),(EARS,.14),(CH3,.18),(SUNB,.05)]
CUTS=(SCR,)
def final(t):
    im=base(t);H,W=im.shape[:2];z=1.
    for h,am in ZH:
        a=t-h
        if 0<=a<.5: z=max(z,1+am*math.exp(-a*11))
    if any(-1e-6<=t-h<.032 for h in(CH1,EARS,CH3)): im=cv2.addWeighted(im,.5,np.full_like(im,255),.5,0)
    if z>1.002: im=cv2.warpAffine(im,np.float32([[z,0,W*.5*(1-z)],[0,z,H*.5*(1-z)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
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
