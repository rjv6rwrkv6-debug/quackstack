"""Do not press. The duck jumps on the button; every press does something new to the crocodile."""
import os,sys,math,subprocess,numpy as np,cv2
H0=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[os.path.join(H0,'../../tools/toon'),os.path.join(H0,'../0004-which-rope')]
import props
from props import tube
import meshes as q_
from meshes import M,ID,lathe,sphere,join,box,move
def base():
    n=720;pr=[(.001,0),(.62,0),(.66,.02)]+[(.66,.02+.23*i/40) for i in range(1,40)]+[(.66,.25),(.62,.28),(.50,.28),(.001,.27)];v,t=lathe(pr,n,(255,206,54));v=v.copy();a=np.arctan2(v[:,2],v[:,0]);k=(np.sin(a*11+v[:,1]*11)>0)&(v[:,1]>.03)&(v[:,1]<.245)&(np.hypot(v[:,0],v[:,2])>.6);v[k,9:12]=(52,44,60);return v,t
M['bbase']=base()
M['bdome']=lathe([(.47,-.11),(.47,.02),(.455,.09),(.40,.15),(.28,.19),(.12,.205),(.001,.208)],40,(244,54,58))
M['bring']=lathe([(.50,.24),(.54,.30),(.50,.33),(.47,.30)],40,(214,222,236))
_p=props
M['chead']=q_.mc(lambda p:np.maximum(_p.UP(p),-p[:,1]),(-.26,-.03,-.24),(.26,.40,.66),.0058,lambda V,N:(lambda m:_p.GR*(1-m)+q_.MOUTH*m)(np.clip((.004-V[:,1])/.004,0,1)[:,None]*(N[:,1:2]<-.6)))
M['cjaw']=q_.mc(lambda p:np.maximum(_p.JW(p),p[:,1]),(-.26,-.18,-.24),(.26,.03,.64),.0050,lambda V,N:(lambda m:(_p.CR*.35+_p.GR*.65)*(1-m)+q_.MOUTH*m)((np.clip((-.008-_p.JW(V*np.array([1,0,1])+np.array([0,-.004,0])))/.005,0,1)*(V[:,1]>-.006))[:,None]))
M['limb']=sphere((0,0,0),1,props.GR,40,26)
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<256
from PIL import Image,ImageDraw,ImageFont
import scene as s
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,norm
FPS=30;H_=HERO|CAST|NOFOG
c01=lambda x:min(1.,max(0.,x)); seg=lambda t,a,b:c01((t-a)/(b-a)); io=lambda x:x*x*(3-2*x); eo=lambda x:1-(1-x)**3
def keys(t,k):
    if t<=k[0][0]: return k[0][1]
    for (a,x),(b,y) in zip(k,k[1:]):
        if t<=b: return x+(y-x)*io((t-a)/(b-a))
    return k[-1][1]
el=lambda a,w=20,d=6.5:0. if a<=0 else 1-math.exp(-a*d)*math.cos(a*w)      # springy 0 -> 1
# --- the clock ---
HEAD,TINY,TALL,BALL=.27,1.80,3.30,5.10
MUL=[7.00,7.50,7.95,8.35];LOOK=9.15;STEP=[9.85,10.30,10.75]
MASH=[11.25,11.43,11.60,11.76,11.91,12.05,12.18];GIANT=12.38;BOOP=14.55;SWAP=14.75;TEND=15.5;NF=465
PRESS=[HEAD,TINY,TALL,BALL]+MUL+MASH+[GIANT]
BX,BZ=-.42,1.0;CX,CZ=.50,-1.0;KS=1.75
def smooth(P,n=10):
    P=np.array(P,float);Q=np.vstack([2*P[0]-P[1],P,2*P[-1]-P[-2]]);o=[]
    for i in range(1,len(Q)-2):
        u=np.linspace(0,1,n,endpoint=False)[:,None];a,b,c,d=Q[i-1:i+3];o.append(.5*(2*b+(c-a)*u+(2*a-5*b+4*c-d)*u*u+(3*b-a-3*c+d)*u**3))
    return np.vstack(o+[P[-1:]])
# --- crocodile, rebuilt so that body, head and arms can be any size ---
C0=dict(yaw=-.18,sq=1,bw=1,bh=1,hs=1,tilt=0,lean=0,hp=0,hy=0,hr=0,open=.05,gx=0,gy=0,ps=1,blink=0,lid=0,wag=0,A=(.36,.44,.12),B=(-.36,.44,.12),tail=1,ar=1)
CS=(.60,.64,.80)
def croc(p,Gs,far=False):
    H_=HERO|CAST|NOFOG|(NOSHADOW if len(Gs)<=2 else 0)
    """p: pose, Gs: one matrix for every copy."""
    o=[];q=p['sq'];x=1/math.sqrt(q);f=dict(shade=CS,line=4.2,flags=H_,rim=.45);bw,bh=p['bw'],p['bh']
    root=R(roty(p['yaw']))@R(rotx(p['lean'])@rotz(p['tilt']))@Sc(x,q,x)
    o+=[I('cbody',root@Sc(bw,bh,bw),**f)]
    if p['tail']: o.append(I('ctail',root@T(0,0,-.10-.24*(bw-1))@R(roty(p['wag'])),**f))
    fat=max(0,bw-1);h=root@T(0,.86*bh+.10*fat,.03+.30*fat)@R(roty(p['hy'])@rotx(p['hp'])@rotz(p['hr']))@Sc(1.12*p['hs']);op=p['open'];u=h@R(rotx(-.42*op));j=h@R(rotx(.62*op));g=dict(shade=(.85,.85,.95),line=2.4,flags=H_,rim=0)
    o+=[I('chead',u,**f),I('cteeu',u,**g),I('cjaw',j,**f),I('cteel',j,**g)]
    if op>.12: o+=[I('ctong',j@T(0,.012,0)@R(rotx(-.10*op)),shade=(.86,.7,.8),line=2.2,flags=H_,rim=0,spec=.3),I('limb',h@T(0,0,.03)@Sc(.165,.15*min(1,op*1.3),.13),col=(1.5,.13,.30),shade=(.7,.6,.7),line=0,flags=H_|NOINK,rim=0)]
    eh=max(.07,1-p['blink'])
    for k in(-1,1): o.append(I('ball',u@T(k*.043,.1415,.581)@R(rotx(-.72)@roty(k*.35))@Sc(.0185,.0235,.0065),col=(.09,.25,.21),shade=(1,1,1),line=0,flags=H_|NOINK|FLAT))
    for k in(-1,1):
        e=u@T(k*.115,.268,.098)@R(roty(k*.28)@rotx(-.10));o.append(I('ball',e@Sc(.078,.088*eh,.050),shade=(.86,.86,.97),line=3.0,flags=H_,rim=0))
        if eh>.25:
            n=e@T(p['gx']-k*.010,p['gy']*eh,.034);z=p['ps'];K=dict(line=0,flags=H_|NOINK|FLAT);o+=[I('ball',n@Sc(.041*z,.054*eh*z,.024),col=(.12,.09,.13),shade=(1,1,1),**K),I('ball',n@T(-.012*z,.020*z,.021)@Sc(.0145*z,.017*z,.008),**K)]
        if p['lid']>0: o.append(I('limb',e@T(0,.062-.045*p['lid'],.004)@R(rotz(-k*.42*p['lid']))@Sc(.094,.036+.02*p['lid'],.062),col=(.86,.9,.88),shade=CS,line=2.6,flags=H_,rim=.2))
    for k,nm,tg in((1,'armL',p['A']),(-1,'armR',p['B'])):
        a=np.array([k*(.17*bw+.02*(bw-1)),.60*bh,.03]);b=np.array(tg,float)+np.array([k*.24*(bw-1),.60*(bh-1),0]);m=(a+b)/2+np.array([.05*k,-.05,.05])
        w=p['ar'];tube(s.L,nm,smooth([a,m,b]),np.linspace(.068,.052,21)*w,'arm');o+=[I(nm,root,**f),I('limb',root@T(*b)@Sc(.082*w),**f)]
        d=norm(b-m) if not(p.get('pt') and k<0) else np.array([.0,-1,.10]);sx_=norm(np.cross(d,[0,0,1.])+1e-6)
        for z in(-1,0,1):
            l=(.21 if z==0 else .085) if p.get('pt') and k<0 else .095
            e=b+d*l*.62*w+sx_*z*.050*w;y_=norm(d+sx_*z*.35);A_=np.eye(4);A_[:3,1]=y_;A_[:3,0]=norm(np.cross(y_,[0,0,1.])+1e-6);A_[:3,2]=np.cross(A_[:3,0],A_[:3,1]);A_[:3,3]=e;o.append(I('limb',root@A_@Sc(.034*w,l*.72*w,.036*w),**f))
    if len(Gs)==1 and Gs[0] is None: return o
    out=[]
    for G in Gs:
        for i in o: b=np.eye(4);b[:3]=i['m'].reshape(3,4);c=i.copy();c['m']=(G@b)[:3].ravel();out.append(c)
    return out
at=lambda x,z,k,y=0:T(x,y,z)@Sc(k)
def flail(t,p,am=1.):
    p['A']=(.42,.95+.10*math.sin(t*38)*am,.10);p['B']=(-.42,.95-.10*math.sin(t*38)*am,.10)
def form(k,a,t):   # the look of one effect, a seconds after the press
    p=dict(C0);G=(CX,CZ,KS,0)
    if k=='head':
        e=el(a,17,4.2);G=(CX+.22,CZ-1.0,KS,0);p['hs']=1+1.25*e;p['bw']=1-.10*c01(a*6);w=math.exp(-max(0,a-.1)*1.3);p['hr']=.26*math.sin(a*6.5)*w;p['tilt']=-.10*math.sin(a*6.5)*w;p['hp']=.10+.10*math.sin(a*9)*w;p['open']=keys(a,[(0,.9),(.35,.75),(.8,.10)]);p['ps']=.6;flail(t,p,w);p['A']=(.46,.62+.05*math.sin(a*13),.2);p['B']=(-.46,.62-.05*math.sin(a*13),.2)
    elif k=='tiny':
        e=el(a,20,7);G=(CX-.05*0,CZ+1.7*io(seg(a,0,.18)),KS*(1-.80*min(1.04,e)),0);p['ps']=.7;hop=abs(math.sin(a*13));G=(CX+.05,.75,G[2],.10*hop*seg(a,.35,.45));p['open']=.9*abs(math.sin(a*13)) if a>.35 else .3;p['hp']=-.40;p['yaw']=-.75;flail(t,p)
    elif k=='tall':
        e=el(a,11,3.6);p['bh']=1+2.35*e;p['bw']=1-.22*min(1,e);sw=math.sin(a*4.2)*seg(a,.3,.6);p['tilt']=.045*sw;p['hr']=-.10*sw;p['hp']=keys(a,[(0,-.4),(.55,-.2),(.85,.42),(1.6,.45)]);p['open']=keys(a,[(0,.8),(.5,.6),(.85,.1),(1.1,.55),(1.6,.5)]);p['ps']=keys(a,[(.8,1),(.95,.45)]);p['gy']=-.02;p['A']=(.40,.50+.04*math.sin(a*20),.1);p['B']=(-.40,.50-.04*math.sin(a*20),.1)
    elif k=='ball':
        e=el(a,15,4.5);p['bw']=1+1.15*e;p['bh']=1+.28*e;p['hs']=1-.08*e;y=0
        fl=max(0,a-.55);y=1.15*io(seg(a,.5,1.35))+.05*math.sin(a*7)*seg(a,.6,.9);p['tilt']=.16*math.sin(a*3.4)*seg(a,.5,.8);p['open']=keys(a,[(0,.7),(.3,.05),(.8,.05),(1.0,.6),(1.9,.6)]);p['ps']=.55;p['hp']=.15;w=.10*math.sin(a*24);p['A']=(.44,.70+w,.1);p['B']=(-.44,.70-w,.1);G=(CX-.16,CZ-.5,KS*.95,y)
    return p,G
def grid(n):   # places for n crocodiles, nearest first, spread like a crowd
    P=[(CX,CZ)]
    if n==1: return P
    P=[(CX+.32,CZ),(-1.05,CZ-.35)]
    if n==2: return P
    r=np.random.default_rng(4)
    for row in range(1,12):
        z=CZ-1.45*row;w=1.75+.50*row;m=int(w*2/1.22)
        for i in range(m): P.append((-w+(i+.5)*2*w/m+(.3 if row%2 else -.1)*.5+.25*(r.random()-.5),z+.3*(r.random()-.5)))
        if len(P)>=n: break
    P=P[:2]+sorted(P[2:],key=lambda c:(-round(c[1]/1.45),abs(c[0])));return P[:n]
def crowd(t):
    n=(1,2,4,16,64)[sum(t>=m for m in MUL)];a=t-[m for m in MUL if t>=m][-1];P=grid(n);old=n//(2 if n<=4 else 4);p=dict(C0);e=el(a,19,6)
    p['open']=keys(a,[(0,.8),(.4,.1)]) if t<LOOK else .05;p['hr']=.10*math.sin(t*9)*(t<LOOK-.2);p['yaw']=keys(t,[(LOOK-.3,.05),(LOOK-.08,.05),(LOOK+.04,-.06)])
    if t<LOOK-.1: p['gx']=.03*math.sin(t*11);p['ps']=.7;p['hy']=.35*math.sin(t*7) ;p['A']=(.38,.55+.06*math.sin(t*20),.2);p['B']=(-.38,.55-.06*math.sin(t*20),.2)
    else: p['lid']=seg(t,LOOK,LOOK+.07);p['gy']=-.022;p['hp']=.12;p['open']=keys(t,[(LOOK+.4,.03),(LOOK+.55,.22)]) if t<STEP[2]+.3 else .5
    fw=0;hop=0
    for h in STEP: fw+=.34*io(seg(t,h-.16,h));hop+=.16*math.sin(math.pi*seg(t,h-.18,h))
    G=[]
    for i,(x,z) in enumerate(P):
        k=KS if i<old else KS*max(.02,e);d=.05*(i%5)*0;j=0
        if t<LOOK-.1 and i>=old: j=.35*max(0,math.sin(math.pi*min(1,a/.28)))
        G.append(at(x*(1-.05*fw),z+fw,k,hop+j))
    return croc(p,G)
FORMS=['head','tall','tiny','ball','head','tiny','tall']
def mash(t):
    i=sum(t>=m for m in MASH)-1;a=t-MASH[i];p,_=form(FORMS[i],a+.10,t);k=KS*(.35 if FORMS[i]=='tiny' else 1);p['yaw']=-.05;p['lid']=0;p['open']=.9;p['ps']=.5;p['hp']=0
    return croc(p,[at(x*.95+(.35*np.sign(x) if FORMS[i]=='head' else 0),z+(-.5 if FORMS[i]=='head' else 1.02),k,.1*math.sin(math.pi*seg(a,0,.15))) for x,z in grid(64)[:(64,40,26,16,8,4,2)[i]]])
FIN=(BX+.02,1.02,BZ+.05)
def giant(t):
    a=t-GIANT;e=el(a,10,3.4);p=dict(C0);k=1.75+5.0*e;p['yaw']=-.08;p['lean']=keys(a,[(.7,0),(1.25,.36)]);p['hp']=keys(a,[(0,-.3),(.5,-.05),(1.25,.26)]);p['lid']=keys(a,[(.45,0),(.6,.95)]);p['gy']=-.03;p['gx']=-.006;p['ps']=.8
    p['open']=keys(a,[(0,.95),(.55,.9),(.75,.06),(1.35,.06),(1.5,.40),(BOOP-GIANT,.34)]);p['hr']=keys(a,[(1.3,0),(1.6,-.10)]);p['blink']=1 if .98<a<1.05 else 0
    G=at(CX+.10,-4.2-1.0*e,k,-.9*seg(a,.7,1.25));inv=np.linalg.inv(G@R(roty(p['yaw']))@R(rotx(p['lean'])@rotz(p['tilt'])))
    y=keys(t,[(GIANT+1.25,5.4),(BOOP-.42,3.15),(BOOP-.12,3.45),(BOOP,2.02),(SWAP,1.98)]);u=io(seg(a,.95,1.35));g=np.array([BX+.02-.80*(1-io(seg(t,BOOP-.42,BOOP-.10))),y,.55]);tip=(inv@np.r_[g,1])[:3];lo=np.array(C0['B']);p['B']=tuple(lo*(1-u)+tip*u);p['ar']=1.0;p['pt']=1 if u>.3 else 0
    return croc(p,[G])
# --- duck ---
GR=30.
def jump(t):   # height of the feet above the button, by the last and next press
    if t<HEAD: return .5*GR*(HEAD**2-t**2) if t<HEAD else 0
    nx=[q for q in PRESS if q>t]
    if not nx: return 0
    n=nx[0];pv=[q for q in PRESS if q<=t][-1];d=min(.46,(n-pv)*.86)
    if t<n-d: return 0
    u=(t-(n-d))/d;return GR*d*d/2*.62*u*(1-u)*(1 if d>.3 else 1.4)
def down(t):   # how far the button is in
    v=0
    for h in PRESS+[BOOP]:
        if h-.02<=t: a=t-h;v=max(v,(seg(a,-.02,.02))*(1-io(seg(a,.10,.24))))
    return v
SM=.92
def duck_at(p,G,wing=1.):
    o=s.duck(p)
    for i in o:
        b=np.eye(4);b[:3]=i['m'].reshape(3,4)
        if wing!=1 and i['mesh']==s.ID['wing']: c=b[:3,3].copy();b=T(*c)@Sc(wing)@T(*-c)@b
        i['m']=(G@b)[:3].ravel();i['flags']|=NOSHADOW
    return o
def duck(t):
    p=dict(s.P0);p['x']=0;k=lambda *a:keys(t,a);j=jump(t);p['yaw']=.22;w=1.
    pv=[q for q in PRESS if q<=t];nx=[q for q in PRESS if q>t];a=t-pv[-1] if pv else 9;b=nx[0]-t if nx else 9
    p['sq']=1
    if a<.40: p['sq']=1-.36*math.exp(-a*14)*math.cos(a*26)
    if j<=0 and nx and b<.62 and b-min(.46,(nx[0]-(pv[-1] if pv else 0))*.86)<.12: p['sq']*=1-.16*io(1-c01((b-min(.46,(nx[0]-pv[-1])*.86))/.12)) if pv else 1
    if j>0: p['sq']=1.10;p['wing']=.9+.5*math.sin(t*40);w=1.35;p['open']=.5;p['lean']=-.05
    def laugh(t0,t1):
        if t0<t<t1: x=t-t0;p['open']=.55*abs(math.sin(x*12.5));p['blink']=.8;p['sq']*=1+.04*math.sin(x*25);p['wing']=.4+.2*math.sin(x*25);p['yaw']=.05
    look=lambda t0,t1,yaw,hp,gx=0,gy=0:(p.update(yaw=yaw,hp=hp,gx=gx,gy=gy) if t0<t<t1 else None)
    look(HEAD+.18,HEAD+.55,2.2,-.1);laugh(HEAD+.60,TINY-.44)
    look(TINY+.12,TINY+.62,1.25,.45,.02,-.03);laugh(TINY+.66,TALL-.44)
    look(TALL+.12,TALL+1.2,2.3,-.75);laugh(TALL+1.22,BALL-.44)
    look(BALL+.12,BALL+.95,2.2,-.30);laugh(BALL+1.0,MUL[0]-.42)
    if MUL[-1]+.12<t<LOOK+.35: p['yaw']=.1;laugh(MUL[-1]+.14,LOOK+.08)
    if LOOK+.08<t<MASH[0]-.3:
        p['yaw']=k((LOOK+.10,.05),(LOOK+.45,1.5),(LOOK+.62,2.6),(9.95,2.6),(10.2,.05));p['ps']=k((10.1,1),(10.3,.42));p['open']=0;p['hp']=k((LOOK+.45,0),(LOOK+.6,-.15),(9.95,-.15),(10.2,.05));p['tilt']=.03*math.sin(t*70)*seg(t,10.2,10.4);p['sq']*=1-.12*seg(t,10.2,10.7);p['wing']=0
        if 10.45<t<10.62: p['sq']*=1.05
    if t>=MASH[0]-.3 and t<GIANT: p['ps']=.42;p['open']=.9;p['wing']=1.0+.5*math.sin(t*45);w=1.4;p['yaw']=.1;p['tilt']=.08*math.sin(t*30)
    if t>GIANT+.1:
        p['yaw']=k((GIANT+.1,.1),(GIANT+.45,.1),(GIANT+.75,2.7),(GIANT+1.45,2.7),(GIANT+1.65,.05));p['hp']=k((GIANT+.45,0),(GIANT+.8,-.55),(GIANT+1.45,-.55),(GIANT+1.65,-.05));p['ps']=k((GIANT+1.4,1),(GIANT+1.6,.4));p['gy']=k((GIANT+1.6,0),(GIANT+1.75,.03));p['sq']=k((GIANT+1.5,1),(BOOP-.05,.82));p['tilt']=.03*math.sin(t*66)*seg(t,GIANT+1.4,GIANT+1.6);p['wing']=0;p['open']=0
    top=.468-.13*down(t);G=T(BX,top+j,BZ)
    if t>=BOOP-.015: q=c01((t-BOOP+.015)/.05);p['sq']=1-.82*q;p['open']=0;p['blink']=0;p['ps']=.35
    return duck_at(p,G@Sc(SM),w)
def button(t):
    A=T(BX,0,BZ);d=down(t);return [I('bbase',A,line=3.8,flags=H_,shade=(.74,.62,.72)),I('bring',A,line=3,flags=H_,shade=(.70,.70,.86)),I('bdome',A@T(0,.26-.13*d,0),line=3.8,flags=H_,shade=(.70,.46,.62),spec=.75,emis=.25*d)]
def swapped(t):   # the other way round: the crocodile in the air, the duck where the crocodile was
    a=t-SWAP;b=TEND-t;p=dict(C0);y=.468+.5*GR*(HEAD**2)*1.02 if 0 else 0
    up=keys(a,[(0,0),(.24,.0),(.50,.0)]);j=0
    d=.62;u=c01((t-(TEND-.36))/.50);j=5.4*u*(1-u)
    p.update(yaw=.15,lid=1,open=.25,gy=0);p['sq']=1.08 if j>0 else 1-.16*io(seg(t,TEND-.50,TEND-.37));flail(t,p) if j>0 else None
    if j>0: p['open']=.9
    p['bw']=1;k=.92*max(.05,el(a,18,7))
    o=croc(p,[at(BX,BZ,k,.468+j)]);q=dict(s.P0);q.update(x=0,yaw=-.15,ps=.45,tilt=.03*math.sin(t*66),gx=-.012,gy=-.02,open=.0);return o+duck_at(q,at(CX,CZ,KS*1.15*max(.05,el(a,18,7))))
RN=np.random.default_rng(7).random((40,64,6))
def poof(t,h,x,y,z,r0,n=16,life=.42,sz=.22):
    o=[];a=(t-h)/life
    if 0<=a<1:
        for i in range(n): r=RN[int(h*10)%40,i];an=i/n*6.283+r[0]*.5;rr=r0*(.35+.75*eo(a));e=(r[1]-.4)*1.6;k=sz*(.6+.8*r[2])*(1-a)**.6;o.append(I('puff',T(x+rr*math.cos(an)*math.cos(e*.7),max(.05,y+rr*math.sin(e)),z+rr*math.sin(an)*.6)@R(roty(r[4]*6))@Sc(max(k,.004)),(1,1,1),(.86,.84,.94),2.2,NOFOG|NOSHADOW|HERO,rim=0,emis=.2))
    return o
def fx(t):
    o=[]
    for h in(HEAD,TINY,TALL,BALL): o+=poof(t,h,CX,1.2,CZ+.5,1.35)
    for i,h in enumerate(MUL): o+=poof(t,h,-.1 if i else .1,1.0,CZ+.4,1.7,18)
    for h in MASH: o+=poof(t,h,.1,1.0,CZ+1.2,2.0,8,.2,.20)
    o+=poof(t,GIANT,CX,1.8,-1.4,2.8,26,.6,.55)+poof(t,SWAP,.1,1.1,1.2,1.9,30,.45,.42)
    return o
_w={}
def world(S=5.2):
    if S not in _w: _w[S]=[q for q in s.world(S,np.array([0,1.2,10.]),6.371e6/(.3*S),0,s.GH/2/math.tan(.265)) if not(q['m'][11]>-17 and abs(q['m'][3])<9)]
    return _w[S]
def cam(t):
    k=lambda *a:keys(t,a);x=k((TINY,0),(TINY+.25,-.02),(TALL-.1,0));
    D=k((0,8.3),(TINY,8.0),(TINY+.25,6.6),(TALL-.12,6.4),(TALL+.12,8.4),(TALL+.6,11.7),(BALL-.3,11.5),(BALL,8.6),(BALL+1.2,10.0),(MUL[0]-.1,9.0),(MUL[1],9.4),(MUL[2],10.4),(MUL[3]+.15,12.6),(LOOK,12.2),(MASH[0]-.1,10.4),(GIANT-.05,9.4),(GIANT+.30,15.2),(GIANT+.80,15.0),(GIANT+1.4,11.8),(BOOP-.4,11.4),(BOOP,11.2),(SWAP,8.7),(TEND,8.3))
    y=k((0,1.62),(TINY,1.62),(TINY+.25,1.15),(TALL-.12,1.15),(TALL+.12,1.8),(TALL+.6,2.95),(BALL-.4,2.9),(BALL,1.7),(BALL+1.2,2.2),(MUL[0]-.05,1.7),(MUL[3]+.15,1.55),(MASH[0],1.6),(GIANT,1.7),(GIANT+.30,4.3),(GIANT+.80,4.2),(GIANT+1.4,2.75),(BOOP-.3,2.65),(BOOP,2.6),(SWAP,1.7),(TEND,1.62))
    pt=k((MUL[0],.06),(MUL[3]+.15,.27),(LOOK+.2,.25),(MASH[0],.22),(GIANT,.10),(GIANT+.5,-.02),(BOOP,.02),(TEND,.06)) if t>6 else .06
    sh=np.zeros(2)
    for h,am,q in [(h,13,12) for h in PRESS[:8]]+[(h,16,14) for h in MASH]+[(h,20,9) for h in STEP]+[(GIANT,46,4.5),(BOOP,40,8)]:
        a=t-h
        if 0<a<1: sh+=am*math.exp(-a*q)*np.array([math.sin(a*83),math.cos(a*71)])
    return x,y,D,pt,sh
def subject(t):
    if t<HEAD:
        p=dict(C0);p.update(lid=.9,gx=-.02,gy=-.01,yaw=-.35,open=.05,hr=.03);return croc(p,[at(CX,CZ,KS)])
    if t<MUL[0]:
        k,h=[(n,h) for n,h in(('head',HEAD),('tiny',TINY),('tall',TALL),('ball',BALL)) if t>=h][-1];p,g=form(k,t-h,t);return croc(p,[at(g[0],g[1],g[2],g[3])])
    if t<MASH[0]: return crowd(t)
    if t<GIANT: return mash(t)
    return giant(t)
def frame(t):
    x,y,D,pt,sh=cam(t);f=s.cam_frame([x,y,0],D,pt,0,.53,5.2,t=0,ext=(9. if MUL[1]<t<GIANT else 7.),shake=sh,light=(-.34,.66,.80));f.cloudT=1;f.blob[:]=[BX,BZ,.8,.4]
    ins=world()+button(t)+fx(t)+(subject(t)+duck(t) if t<SWAP else swapped(t));im,_=s.render(f,ins);return im
_c={}
def text(tx,sz,co):
    if (tx,sz) not in _c:
        im=Image.new('RGBA',(1300,340),(0,0,0,0));ImageDraw.Draw(im).text((650,170),tx,font=ImageFont.truetype(props.F,sz),anchor='mm',fill=co,stroke_width=sz//7,stroke_fill=(52,28,40,255));_c[tx,sz]=np.asarray(im).astype(np.float32)
    return _c[tx,sz]
TXT=[(-1,1.15,'DO NOT PRESS',112,(255,255,255))]+[(a,b,'×%d'%n,230,(255,214,64)) for a,b,n in zip(MUL,MUL[1:]+[LOOK],(2,4,16,64))]+[(SWAP+.05,99,'DO NOT PRESS',112,(255,255,255))]
def final(t):
    im=frame(t);H,W=im.shape[:2]
    for h in PRESS+[SWAP]:
        a=t-h
        if -.001<=a<.07 and h not in MASH: im=cv2.addWeighted(im,.62,np.full_like(im,255),.38,0)
    z=1.;ln=0.
    for h in PRESS+[BOOP,SWAP]:
        a=t-h
        if 0<=a<.5: z=max(z,1+(.03 if h in MASH else .065)*math.exp(-a*11));ln=max(ln,(.45 if h in MASH else .9)*(1-a/.30))
    if GIANT<t<GIANT+.7: ln=max(ln,1-(t-GIANT)/.7)
    if z>1.002: im=cv2.warpAffine(im,np.float32([[z,0,W*.5*(1-z)],[0,z,H*.55*(1-z)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    if ln>0:
        g=np.random.default_rng(int(t*15));ov=np.zeros((H,W),np.uint8);c=np.array([W*.5,H*.52]);R0=W*(.43+.35*(1-ln))
        for i in range(46):
            an=(i+g.random()*.8)/46*2*math.pi;d=np.array([math.cos(an),math.sin(an)*1.45]);n=np.array([-d[1],d[0]]);wd=W*g.uniform(.006,.020);r1=R0*g.uniform(.92,1.3);cv2.fillConvexPoly(ov,np.int32([(c+d*r1)*16,(c+d*W*2+n*wd)*16,(c+d*W*2-n*wd)*16]),255,cv2.LINE_AA,4)
        A=(ov[...,None]/255.)*min(1,ln*1.3)*.85;im=(im*(1-A)+255*A).astype(np.uint8)
    if 'v' not in _c or _c['v'].shape[0]!=H: Y,X=np.mgrid[0:H,0:W];_c['v']=(1-.07*np.clip(np.hypot((X/W-.5)*1.1,Y/H-.5)/.72,0,1)**2.6)[...,None].astype(np.float32)
    im=(im*_c['v']).astype(np.uint8)
    sm=cv2.resize(im,(W//4,H//4),interpolation=cv2.INTER_AREA);b=cv2.GaussianBlur(cv2.subtract(sm,(222,222,222,0)),(0,0),W/108);im=cv2.add(im,cv2.resize(cv2.convertScaleAbs(b,alpha=.6),(W,H)))
    for a,b,tx,sz,co in TXT:
        if a<=t<b:
            y=seg(t,a,a+.2);k=(1 if a<0 else .4+.6*eo(y)+.25*math.sin(math.pi*y))*W/1080;al=1-seg(t,b-.08,b)
            M_=np.float32([[k,0,W*.5-650*k],[0,k,H*.135-170*k]]);q=cv2.warpAffine(text(tx,sz,co),M_,(W,H),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR);h=int(H*.32);A=q[:h,:,3:]/255*al;im=im.copy();im[:h]=(im[:h]*(1-A)+q[:h,:,:3]*A).astype(np.uint8)
    return im
if __name__=='__main__':
    m=sys.argv[1]
    if m=='sheet':
        s.start(540,960);ts=[float(x) for x in sys.argv[3:]];n=len(ts);co=min(8,n);ro=(n+co-1)//co;w,h=(243,432);S_=Image.new('RGB',(w*co,h*ro))
        for i,t in enumerate(ts): S_.paste(Image.fromarray(final(t)).resize((w,h),Image.LANCZOS),(w*(i%co),h*(i//co)))
        S_.save(sys.argv[2])
    elif m=='still': s.start(1080,1920);Image.fromarray(final(float(sys.argv[3]))).save(sys.argv[2])
    else:
        a,b,o=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4];s.start(1080,1920);e=subprocess.Popen(f'ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s 1080x1920 -r {FPS} -i - -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -threads 1 {o}'.split(),stdin=subprocess.PIPE)
        for i in range(a,b): e.stdin.write(final(i/FPS).tobytes())
        e.stdin.close();assert e.wait()==0
