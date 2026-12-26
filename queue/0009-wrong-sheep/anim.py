"""Which one is the wolf? The lamp stands to the left, so every shadow falls one place to the right of its owner."""
import os,sys,math,subprocess,numpy as np,cv2
import models as md
from PIL import Image,ImageDraw,ImageFont
import scene as s
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,SPOT,SHONLY,norm
FPS=30;TEND=17.0;NF=510;pi=math.pi
c01=lambda x:min(1.,max(0.,x)); seg=lambda t,a,b:c01((t-a)/(b-a)); io=lambda x:x*x*(3-2*x); eo=lambda x:1-(1-x)**3; mix=lambda a,b,u:a+(b-a)*u
def keys(t,*k):
    if t<=k[0][0]: return k[0][1]
    for (a,x),(b,y) in zip(k,k[1:]):
        if t<=b: return x+(y-x)*io((t-a)/(b-a))
    return k[-1][1]
V3=lambda *a:np.array(a,float)
# --- the clock ---
POINT,CL1,BALD=.62,1.25,2.15
KICK,ARR=4.05,5.05
CL2,WOLF=5.75,6.55
LOOK,MASK,JAW=7.95,9.35,10.10
GROWL,PAN=11.10,11.55
SWELL,POP,HUG=12.75,13.30,13.85
OUT,ON=15.05,16.05
def lineup(t): return t-TEND if t>=ON else t     # the last second is the first frame again
S0=1.12;SX=[-S0,0.,S0];PH=md.PH;DP=V3(-1.50,0,1.15);DK=.96
shift=lambda t:S0*(1 if t>=OUT+.3 else 1-io(seg(t,KICK,ARR)))
lampx=lambda t:-1.18+1.75*(1-shift(t)/S0)
H_=HERO|NOFOG|NOSHADOW
SKS=(.90,.70,.76);WS=(.74,.76,.92);GS=(.68,.66,.86);DS=(.72,.60,.68);RS=(.78,.56,.66)
def limb(a,b,r,col,sh=SKS,r2=None):
    a=np.array(a,float);b=np.array(b,float);d=b-a;L=np.linalg.norm(d)+1e-6;d/=L;x=norm(np.cross(d,[.1,.2,1.]));z=np.cross(x,d);m=np.eye(4);m[:3,0]=x*r;m[:3,1]=d*L;m[:3,2]=z*r;m[:3,3]=a
    return [I('bar',m,col=col,shade=sh,line=3.4,flags=H_,rim=.2),I('knob',T(*a)@Sc(r),col=col,shade=sh,line=0,flags=H_|NOINK,rim=.0),I('knob',T(*b)@Sc(r2 or r*1.35),col=col,shade=sh,line=3.4,flags=H_,rim=.2)]
def arm(root,a,b,bend,r,col,sh=SKS,hand=None):   # two bones; a and b are local
    a=np.array(a,float);b=np.array(b,float);m=(a+b)/2+np.array(bend,float);P=[(root@np.r_[q,1])[:3] for q in(a,m,b)];k=np.linalg.norm(root[:3,0])
    u=limb(P[0],P[1],r*k,col,sh,r*k);v=limb(P[1],P[2],r*k,col,sh,(hand or r*1.4)*k);return u+v
def eyes(h,ps,sz,p,iris=None,brow=None,sh=(.86,.86,.97)):
    o=[];eh=max(.07,1-p['blink']);k=p['es']
    for q in(-1,1):
        e=h@T(q*ps[0],ps[1],ps[2])@R(roty(q*.30)@rotx(-.12))
        o.append(I('ball',e@Sc(sz[0]*k,sz[1]*k*eh,sz[2]),col=iris or (1,1,1),shade=sh,line=3.2,flags=H_,rim=0))
        if eh>.25:
            g=e@T(p['gx']-q*.012,p['gy']*eh,sz[2]*.66);r=p['ps']*sz[0]/.080;f=dict(line=0,flags=H_|NOINK|FLAT);o+=[I('ball',g@Sc(.048*r,.064*r*eh,.026),col=(.13,.08,.16),shade=(1,1,1),**f),I('ball',g@T(-.014*r,.023*r,.021)@Sc(.017*r,.020*r,.009),**f)]
        if brow and p['brow'] is not None: o.append(I('knob',e@T(0,sz[1]*(1.05+.45*p['bup']),.0)@R(rotz(q*p['brow']))@Sc(sz[0]*1.15,.026,.035),col=brow,shade=sh,line=2.6,flags=H_,rim=0))
        if p['lid']>0: o.append(I('knob',e@T(0,sz[1]*(1-.55*p['lid']),.004)@Sc(sz[0]*1.12,sz[1]*(.25+.45*p['lid']),sz[2]*1.15),col=p['lc'],shade=SKS,line=2.6,flags=H_,rim=0))
    return o
P0=dict(yaw=0,sq=1,lean=0,tilt=0,hp=0,hy=0,hr=0,gx=0,gy=0,ps=1,es=1,blink=0,lid=0,lc=(1,.78,.70),brow=None,bup=0,open=.05,smile=0,A=None,B=None,sweat=0,y=0,wool=1,feet='hoof',tail=None,swell=0,mask=1)
def rootm(G,p): q=p['sq'];x=1/math.sqrt(q);return G@T(0,p['y'],0)@R(roty(p['yaw']))@R(rotx(p['lean'])@rotz(p['tilt']))@Sc(x,q,x)
def headm(root,p,py): return root@T(0,py,.02)@R(roty(p['hy'])@rotx(p['hp'])@rotz(p['hr']))@T(0,-py,-.02)
DARK=(98/255,72/255,88/255);SK=(1,.79,.73)
def mouth(h,p,y=1.035,z=.340):   # sheep mouth
    o=[];op=p['open'];f=dict(line=0,flags=H_|NOINK|FLAT,shade=(1,1,1))
    if op>.12: o+=[I('ball',h@T(0,y-.025*op,z-.01)@R(rotx(.25))@Sc(.052+.03*op,.075*op,.026),col=(.50,.10,.20),shade=(1,1,1),line=2.4,flags=H_|FLAT)]
    else:
        c=p['smile']
        for i in range(7): u=(i-3)/3.;o.append(I('ball',h@T(u*.062,y+c*.030*(u*u-.5),z-.022*u*u)@Sc(.0135,.0095,.010),col=(.48,.22,.28),**f))
    return o
def sheep(G,p):
    o=[];root=rootm(G,p);g=G@T(0,p['y'],0)@R(roty(p['yaw']));h=headm(root,p,1.0);b=dict(line=4,flags=H_,rim=.4)
    for q in(-1,1):
        x=q*.14;o+=limb((g@V3(x,.30,0).tolist().__add__([1]))[:3] if 0 else (g@np.r_[x,.30,0,1])[:3],(g@np.r_[x,.06,0,1])[:3],.052,DARK if p['wool'] else SK,SKS,.05);o.append(I(p['feet'],g@T(x*(1.15 if p['feet']=='claws' else 1),0,.02)@Sc(1.15 if p['feet']=='claws' else 1),shade=RS,**b))
    if p['wool']: w=1+p['swell'];o.append(I('wool',root@T(0,.62,0)@Sc(w,1+.55*p['swell'],w)@T(0,-.62,0),shade=WS,**b))
    else: o+=[I('bald',root,shade=SKS,**b)]
    ac=DARK if p['wool'] else SK
    for q,nm in((-1,'B'),(1,'A')):
        e=p[nm] if p[nm] is not None else (q*.40,.40,.24);o+=arm(root,(q*(.36 if p['wool'] else .22),.74,.06),e,(q*.07,-.03,.02),.046,ac)
    o+=[I('shead',h,shade=SKS,**b),I('wcap',h,shade=WS,**b)]+eyes(h,(.110,1.255,.215),(.080,.098,.050),p,brow=(.70,.42,.40))+mouth(h,p)
    for q in(-1,1): o.append(I('ball',h@T(q*.185,1.115,.205)@R(roty(q*.8))@Sc(.040,.024,.012),col=(1,.52,.50),shade=(1,1,1),line=0,flags=H_|NOINK,rim=0))
    if p['tail']=='wolf': o.append(I('wtail',root@T(.16,-.02,.02)@R(roty(-1.15+.22*p.get('wag',0))),shade=GS,**b))
    if p['tail']=='rex':
        a=[(root@np.r_[q,1])[:3] for q in((.30,.30,-.2),(.52,.24,-.16),(.66,.36+.03*p.get('wag',0),-.10),(.70,.52+.06*p.get('wag',0),-.08))]
        for i in range(3): o+=limb(a[i],a[i+1],.10-.032*i,(.95,.42,.235),RS,(.10-.032*(i+1)))
    if p['sweat']>0:
        for i,(x,y) in enumerate(((-.30,1.45),(.31,1.40),(-.36,1.28))): u=(p['sweat']*1.7+i*.37)%1;o.append(I('ball',h@T(x*(1+.25*u),y-.30*u*u,.12)@Sc(.026,.040,.022),col=(.52,.84,1),shade=(.8,.9,1),line=2.2,flags=H_,rim=0,spec=.4))
    return o
def wolf(G,p):
    o=[];root=rootm(G,p);b=dict(shade=GS,line=4.2,flags=H_,rim=.4);h=root@T(0,1.16,.06)@R(roty(p['hy'])@rotx(p['hp'])@rotz(p['hr']))@Sc(1.12);op=p['open'];u=h@R(rotx(-.38*op));j=h@R(rotx(.58*op))
    o+=[I('wbody',root,**b),I('wtail',root@R(roty(p.get('wag',0)*.3)),**b),I('whead',u,**b),I('wnose',u,shade=(.8,.8,.9),line=3,flags=H_,spec=.6),I('wjaw',j,**b),I('wteeu',u,shade=(.85,.85,.95),line=2.2,flags=H_,rim=0),I('wteel',j,shade=(.85,.85,.95),line=2.2,flags=H_,rim=0)]
    if op>.2: o+=[I('tong',j@T(0,-.005,.04)@Sc(.55,.6,.52),shade=(.86,.7,.8),line=2.2,flags=H_,rim=0),I('knob',h@T(0,.0,.03)@Sc(.15,.17*min(1,op),.12),col=(.45,.08,.17),shade=(.7,.6,.7),line=0,flags=H_|NOINK,rim=0)]
    o+=eyes(u,(.105,.215,.165),(.068,.080,.045),p,iris=(1,.92,.40),brow=(.24,.26,.40))
    gc=(112/255,124/255,158/255)
    for q,nm in((-1,'B'),(1,'A')):
        e=p[nm] if p[nm] is not None else (q*.36,.52,.18);o+=arm(root,(q*.21,.86,.02),e,(q*.09,-.05,.02),.055,gc,GS,.088)
        for i in(-1,0,1): c=(root@np.r_[V3(*e)+V3(i*.045,.05,.05),1])[:3];o.append(I('knob',T(*c)@Sc(.022,.05,.022),col=(1,.97,.9),shade=(.9,.9,.95),line=2,flags=H_,rim=0))
    return o
def dog(G,p):   # the deputy; mask 1 = on, otherwise mask is a matrix for the flying head
    o=[];root=rootm(G,p);g=G@T(0,p['y'],0)@R(roty(p['yaw']));b=dict(shade=DS,line=4,flags=H_,rim=.4);h=headm(root,p,1.0);BRN=(190/255,122/255,70/255)
    for q in(-1,1): o+=limb((g@np.r_[q*.14,.30,0,1])[:3],(g@np.r_[q*.14,.06,0,1])[:3],.075,BRN,DS,.07);o.append(I('hoof',g@T(q*.14,0,.03)@Sc(1.15),col=(1.7,1.6,1.1),**b))
    o+=[I('suit',root,**b),I('star',root@T(.13,.80,.232)@R(rotx(-.25)),shade=(.8,.7,.7),line=2.4,flags=H_)]
    for i,(x,y,z,r) in enumerate(((0,.42,-.30,.13),(.09,.48,-.34,.09),(-.09,.47,-.34,.09),(0,.55,-.36,.09))): o.append(I('knob',root@T(x,y,z)@Sc(r),col=(1,.985,.95),shade=WS,line=3.4,flags=H_,rim=.3))
    for q,nm in((-1,'B'),(1,'A')): e=p[nm] if p[nm] is not None else (q*.42,.42,.20);o+=arm(root,(q*.25,.80,.04),e,(q*.09,-.05,.02),.060,BRN,DS,.085)
    on=isinstance(p['mask'],int);m=h if on else G@p['mask'];q_=dict(p) if on else dict(p,gx=0,gy=0,blink=0,ps=.9,es=1,brow=None)
    o+=[I('dhead',m,**b),I('dnose',m,shade=(.8,.8,.9),line=3,flags=H_,spec=.6),I('hat',m@T(0,1.44,.0)@R(rotx(-.10)),shade=(.62,.60,.84),line=4,flags=H_,rim=.4)]+[I('dear',m@T(q*.27,1.40,.0)@Sc(q,1,1)@R(rotz(p.get('ear',0))),**b) for q in(-1,1)]+eyes(m,(.120,1.30,.262),(.074,.090,.045),q_,brow=(.36,.20,.14))
    f=dict(line=0,flags=H_|NOINK|FLAT,shade=(1,1,1))
    if on and p['open']>.12: o.append(I('ball',m@T(0,1.035,.430)@R(rotx(.35))@Sc(.075,.085*p['open'],.05),col=(.50,.10,.20),shade=(1,1,1),line=2.4,flags=H_|FLAT))
    else: o+=[I('ball',m@T(u*.10,1.045+.03*(u*u-.4),.462-.06*u*u)@Sc(.016,.010,.010),col=(.36,.2,.2),**f) for u in(-1,-.66,-.33,0,.33,.66,1)]
    if not on: o+=[I('shead',h,shade=SKS,line=4,flags=H_,rim=.4),I('wcap',h,shade=WS,line=4,flags=H_,rim=.4)]+eyes(h,(.110,1.255,.215),(.080,.098,.050),p,brow=(.70,.42,.40))+mouth(h,p)
    if p['sweat']>0 and not on:
        for i,(x,y) in enumerate(((-.30,1.45),(.31,1.40),(-.36,1.28))): u=(p['sweat']*1.7+i*.37)%1;o.append(I('ball',h@T(x*(1+.25*u),y-.30*u*u,.12)@Sc(.028,.042,.022),col=(.52,.84,1),shade=(.8,.9,1),line=2.2,flags=H_,rim=0))
    return o
def rex(G,p):
    o=[];root=rootm(G,p);b=dict(shade=RS,line=5,flags=H_,rim=.35);h=root@T(0,1.74,.24)@R(roty(p['hy'])@rotx(p['hp'])@rotz(p['hr']));op=p['open'];u=h@R(rotx(-.27*op));j=h@R(rotx(.60*op))
    o+=[I('rbody',root,**b),I('rhead',u,**b),I('rjaw',j,**b),I('rteeu',u,shade=(.85,.85,.95),line=2.6,flags=H_,rim=0),I('rteel',j,shade=(.85,.85,.95),line=2.6,flags=H_,rim=0)]
    if op>.2: o+=[I('tong',j@T(0,.0,.10)@Sc(1.05,1,.95),shade=(.86,.7,.8),line=2.4,flags=H_,rim=0),I('knob',h@T(0,.02,.02)@Sc(.22,.26*min(1,op),.16),col=(.45,.08,.17),shade=(.7,.6,.7),line=0,flags=H_|NOINK,rim=0)]
    o+=eyes(u,(.185,.47,.245),(.105,.120,.07),p,iris=(1,.97,.72),brow=(.60,.20,.20))
    for q,nm in((-1,'B'),(1,'A')): e=p[nm] if p[nm] is not None else (q*.34,1.08,.66);o+=arm(root,(q*.30,1.28,.34),e,(q*.09,-.03,.0),.060,(.95,.42,.235),RS,.075)
    return o
# --- who does what ---
def wv(t,f,a): return a*math.sin(t*f)
def giggle(t): return max(seg(t,2.95,3.05)*(1-seg(t,3.75,3.9)),0)
def p_sheep1(t):   # the wolf in wool. He laughs when the wrong one is shorn
    p=dict(P0,tail='wolf',wag=wv(t,7,1));p['smile']=1;p['gx']=.028;p['yaw']=.10;p['tilt']=wv(t,3.1,.02)
    lk=math.sin(pi*seg(t,-.6,-.1)) if t<0 else 0
    if BALD<t<KICK: g=giggle(t);p['blink']=.85*(g>.4);p['y']=.05*abs(math.sin(t*21))*g;p['hr']=.10*math.sin(t*21)*g;p['open']=.5*g;p['B']=(-.10,.98,.40) if g>.3 else None;p['yaw']=.35
    if KICK<=t<CL2+2: u=seg(t,ARR-.12,ARR+.10);p['smile']=1-2*u;p['gx']=mix(.028,0,u);p['gy']=.0;p['ps']=1-.55*u;p['es']=1+.22*u;p['yaw']=.1*(1-u);p['sweat']=max(0,t-ARR+.01) if u>0 else 0;p['tilt']=.012*math.sin(t*70)*u;p['wag']=0
    if ARR+.25<t<CL2: p['gx']=-.03*math.sin(seg(t,ARR+.25,ARR+.45)*pi/2)
    return p
def p_sheep2(t):
    p=dict(P0);p['gx']=.0
    if t<BALD:   # looks up at the shadow behind him, then at the clipper
        u=io(seg(t,.10,.30))*(1-io(seg(t,.86,1.0)));p['hy']=.55*u;p['hp']=-.34*u;p['gy']=.03*u;p['gx']=.03*u-.03*seg(t,1.,1.15);p['ps']=1-.5*seg(t,.2,.4);p['es']=1+.18*seg(t,.2,.4);p['smile']=-.6-.4*seg(t,.2,.4);p['sweat']=t+.4;p['tilt']=.012*math.sin(t*66)*seg(t,.2,.4)
        if t>POINT+.1: q=seg(t,POINT+.1,POINT+.25);p['A']=(mix(.40,.34,q),mix(.40,1.0,q),mix(.24,.30,q));p['B']=(mix(-.40,-.34,q),mix(.40,1.0,q),mix(.24,.30,q))
        if t>CL1+.1: p['open']=.9;p['blink']=.9;p['tilt']=.05*math.sin(t*75);p['sq']=1+.03*math.sin(t*63)
    else:
        a=t-BALD;p['wool']=0;p['sq']=1-.25*math.exp(-a*8)*math.cos(a*26);p['A']=(-.10,.36,.30);p['B']=(.10,.52,.29);p['blink']=1 if .75<a<.85 or 6.9<a<7. else 0;p['gx']=keys(t,(BALD,0),(BALD+.4,0),(BALD+.55,-.03),(KICK,-.03));p['smile']=-1;p['tilt']=.018*math.sin(t*40);p['ps']=.7
        if t>WOLF: p['es']=1.2;p['ps']=.5;p['yaw']=-.3;p['hy']=-.3
        if t>PAN: p['yaw']=.35;p['hy']=.35;p['gx']=.03
        if t>POP: p['open']=.9;p['A']=(.30,1.12,.2);p['B']=(-.30,1.12,.2);p['yaw']=.1;p['gy']=.03
    return p
def p_sheep3(t):   # far too calm
    p=dict(P0,feet='claws',tail='rex',wag=wv(t,4.2,1));p['smile']=1;p['lid']=.55;p['tilt']=wv(t,2.2,.025);p['blink']=1 if 1.0<t<1.1 or 3.4<t<3.5 else 0
    if t>PAN: 
        p['lid']=.55*(1-seg(t,12.25,12.35));p['gx']=keys(t,(PAN,0),(11.95,0),(12.05,-.034),(12.45,-.034),(12.55,0));q=seg(t,12.1,12.25)*(1-seg(t,12.6,12.7));p['A']=(mix(.40,.50,q),mix(.40,1.12+.0*t,q),.24);
        if q>.9: p['A']=(.50+.07*math.sin(t*22),1.12,.24)
    if t>SWELL: u=seg(t,SWELL,POP);p['swell']=.10*math.sin(u*22)*u+.55*u**2;p['tilt']=.05*math.sin(t*60)*u;p['blink']=0;p['ps']=1-.6*u;p['smile']=1
    return p
def p_dog(t):
    p=dict(P0);p['yaw']=.55;p['gx']=.026;p['gy']=.012;p['brow']=.25;p['hp']=-.05;tip=None;p['ear']=.05*math.sin(t*9)
    p['A']=(.38,.86,.32)
    if t<BALD+.05:
        a=t-POINT;q=seg(t,POINT-.16,POINT-.05)*(1-seg(t,POINT-.02,POINT+.06));p['lean']=-.10*q+.10*seg(t,POINT,POINT+.08);p['open']=.7*math.sin(pi*seg(t,POINT-.02,POINT+.30));p['tilt']=.02*math.sin(t*60)*(t>CL1)
    elif t<KICK-.55: p['yaw']=.35;p['brow']=-.3;p['bup']=.8;p['es']=1.1;p['ps']=.7;p['hr']=.18*io(seg(t,3.0,3.15));p['gy']=mix(.012,-.0,seg(t,2.5,2.6));p['blink']=1 if 2.75<t<2.84 else 0
    elif t<ARR+.1:   # the lamp!
        u=io(seg(t,KICK-.55,KICK-.40));p['yaw']=mix(.35,.35,u);p['hp']=.30*u;p['gy']=-.034*u;p['gx']=.01;p['brow']=-.3;p['bup']=1;p['es']=1.1
        if t>KICK-.14: v=seg(t,KICK-.14,KICK-.04);w=seg(t,KICK,KICK+.25);p['lean']=-.18*v*(1-w)+.10*w*(1-seg(t,KICK+.25,KICK+.5));p['hp']=.3*(1-w);p['gy']=-.034*(1-w)+.012*w;p['brow']=.25
    elif t<WOLF: p['lean']=.08;p['tilt']=.02*math.sin(t*60)*(t>CL2+.1);p['brow']=.4
    elif t<LOOK+.35:   # got him
        a=t-WOLF;u=seg(a,.12,.24);p['y']=.20*abs(math.sin(a*9))*(a<1.05);p['A']=(.40,1.40,.12) if u>.5 else p['A'];p['B']=(-.42,1.36,.12) if u>.5 else None;p['blink']=.85*(u>.5)*(a<1.1);p['open']=.8*(a<1.1);p['yaw']=.25;p['brow']=-.2;p['bup']=.6
        if a>1.1: p['blink']=0;p['A']=(.50,.95,.30);p['yaw']=.45;p['open']=.05
    elif t<MASK:   # turns to the wall
        u=io(seg(t,LOOK+.35,LOOK+.60));v=io(seg(t,8.95,9.12));p['A']=None;p['yaw']=mix(mix(.45,-2.25,u),.15,v);p['hp']=-.22*u*(1-v);p['ps']=mix(1,.45,v);p['es']=1+.25*v;p['brow']=-.35;p['bup']=1;p['gx']=0;p['gy']=0
        if t>9.12: p['tilt']=.015*math.sin(t*70)
    else:
        a=t-MASK;p.update(yaw=.15,gx=0,gy=0,brow=-.4,bup=.6,smile=-1,ps=.55,es=1.18,sweat=a+.01);p['A']=p['B']=None;p['tilt']=.014*math.sin(t*70)
        u=min(a,1.2);p['mask']=T(-.75*u,2.6*u-3.4*u*u,.9*u)@T(0,1.2,0)@R(rotx(-u*3.0)@rotz(u*3.2))@T(0,-1.2,0)
        if t>JAW: u=io(seg(t,JAW,JAW+.4));p['yaw']=mix(.15,.75,u);p['hp']=-.28*u;p['gy']=.03*u;p['gx']=.02*u;p['sq']=1-.20*u;p['A']=(.12,.62,.36);p['B']=(-.12,.62,.36);p['open']=.35*u
        if t>GROWL+.12: p['yaw']=.95;p['hp']=-.18
        if t>HUG-.3: p.update(yaw=.2,sq=1.,hp=-.15,open=.9,es=1.35,ps=.4,gx=.03);p['A']=(.36,.92,.40);p['B']=(-.02,.80,.46);p['sq']=1-.2*math.exp(-max(0,t-HUG)*9)*math.cos((t-HUG)*24)
    return p
WG=lambda t:T(SX[0],PH,0)
def p_wolf(t):
    a=t-WOLF;p=dict(P0,brow=-.1,bup=.6,wag=wv(t,8,1));G=WG(t);p['sq']=1-.28*math.exp(-a*8)*math.cos(a*25);p['yaw']=-.35;p['gx']=-.012;p['open']=.12
    if a<.75: p['A']=(.46,1.18+.0*a,.18) if a>.1 else None;p['blink']=1 if .4<a<.48 else 0;p['A']=(.46+.06*math.sin(t*20),1.20,.18);p['es']=1.15;p['ps']=.7
    elif t<MASK: u=io(seg(t,WOLF+.75,WOLF+.95));p['yaw']=mix(-.35,-.72,u);p['brow']=mix(-.1,.35,u);p['lid']=.55*u;p['lc']=(.44,.49,.62);p['B']=(mix(-.36,-.55,u),mix(.52,1.12+.03*math.sin(t*16),u),mix(.18,-.12,u));p['open']=.12+.30*u*abs(math.sin(t*11))*(t>LOOK+.4)
    elif t<HUG-.35:
        u=io(seg(t,MASK+.35,JAW+.1));w=io(seg(t,GROWL,GROWL+.18));p['yaw']=mix(-.72,-.62,u);p['lean']=.34*u;p['open']=mix(.12,1.15*seg(t,JAW,JAW+.35)+.12,u)*(1-.8*w);p['brow']=.42*(1-w)-.4*w;p['hp']=.12*u;p['A']=(.46,1.20,.30) if u>.4 else None;p['B']=(-.46,1.20,.30) if u>.4 else None;p['hy']=1.35*io(seg(t,GROWL+.12,GROWL+.40));p['ps']=1-.6*w;p['es']=1+.3*w;p['tilt']=.015*math.sin(t*70)*w;p['bup']=w
        G=T(SX[0]-.06*u,PH,.10*u)
        if t>PAN+.5: p['yaw']=.35;p['hy']=.5;p['lean']=0;p['hp']=-.12;p['A']=(.16,.92,.30);p['B']=(-.16,.92,.30)
    else:   # jumps into the arms of the sheep he was about to eat
        u=seg(t,HUG-.35,HUG);A=V3(SX[0],PH,0);B=V3(DP[0]+.20,.50,DP[2]+.30);P=A+(B-A)*io(u)+V3(0,.75*math.sin(pi*u),0);G=T(*P)@R(rotz(-.55*u))@Sc(mix(1,.92,u));p.update(yaw=.25,hy=.2,hp=-.10,open=.85,es=1.4,ps=.35,brow=-.5,bup=1,gx=.02);p['A']=(.34,1.30,.16);p['B']=(-.40,1.16,.22);p['tilt']=.015*math.sin(t*75);p['sq']=1-.18*math.exp(-max(0,t-HUG)*9)*math.cos((t-HUG)*24)
    return G,p
def shw(o):
    for q in o: q['flags']=CAST|SHONLY
    return o
SZ=md.WZ+.62
def shadows(t0):
    t=lineup(t0);o=[];d=shift(t0);k=1.38;y=PH-.25;sh=lambda x,kk=1.:T(x,y,SZ)@Sc(k*kk,k*kk,.55)
    if t0<OUT or t0>ON:
        # the deputy: a sheep
        p=p_dog(t);q=dict(P0,yaw=.25*math.sin(p['yaw']),y=p['y'],tilt=p['tilt'],lean=0);
        if p['A'] is not None and t<MASK: q['A']=(p['A'][0]+.10,p['A'][1],.2)
        q['B']=p['B'] if t<MASK else None
        if WOLF+.1<t<WOLF+1.1: q['A']=(.62,1.42,.1);q['B']=(-.62,1.42,.1)
        if t>JAW: q['sq']=p['sq']
        o+=sheep(sh(SX[0]-S0+d-.02,.94),q)
        # number one: the wolf, in profile
        q=dict(P0,yaw=-1.12,hp=-.10);g=giggle(t) if t>0 else 0;q['open']=.55+.35*math.sin(t*2*pi/1.0+.9) if t<BALD else .55
        if g: q['open']=.35+.5*abs(math.sin(t*21));q['y']=.06*abs(math.sin(t*21))*g
        q['A']=(.16,.66+.05*math.sin(t*5),.50);q['B']=(-.16,.52+.05*math.sin(t*5+1),.50);G=sh(SX[0]+d+.30,1.42)
        if ARR-.1<t<WOLF: q['open']=.10;q['A']=(.1,.6,.3);q['B']=(-.1,.6,.3)
        if t>WOLF:
            gg,pw=p_wolf(t);q=dict(pw);q['yaw']=pw['yaw']-.55 if t<MASK else -1.2;q['hy']=pw['hy']*.7
            if t>JAW-.2: G=sh(SX[0]+d+.34,mix(1.42,1.62,io(seg(t,MASK+.35,JAW+.2))))
        if t<HUG-.3: o+=wolf(G,q)
        # number two: a sheep
        q=p_sheep2(t);o+=sheep(sh(SX[1]+d),dict(q,sweat=0))
        # number three
        if t>KICK-.1 or t<-.0*1:
            q=dict(P0,yaw=-1.05,open=.35+.28*math.sin(t*2.6),tilt=0,hp=.05*math.sin(t*2.6));kk=1.17
            if t>POP: pass
            elif t>0: o+=rex(sh(SX[2]+d+.22+1.9*(1-io(seg(t,KICK+.2,CL2))),kk),q)
    return shw(o)
def blob_(x,z,y,r,a=1): return I('knob',T(x,y,z)@Sc(r,.004,r*.62),col=(.36,.30,.50) if y<.5 else (.80,.52,.34),shade=(1,1,1),line=0,flags=H_|NOINK|FLAT)
def tool(t):   # the clipper on its telescopic pole
    p=p_dog(t);G=T(*DP)@Sc(DK);
    if t>WOLF+.12: return []
    h=(rootm(G,p)@np.r_[p['A'],1])[:3] if p['A'] is not None else V3(-1.1,.85,1.4)
    rest=h+V3(.16,.52,.10)
    def target(c,a,b,ti): u=seg(ti,a,b);return V3(c+.17*math.sin(ti*13),PH+.35+.75*u+.05*math.sin(ti*31),.62)
    q=rest
    if POINT-.05<t<CL1: u=eo(seg(t,POINT-.02,POINT+.12));q=mix(rest,V3(-.36,PH+.62,.80),u)+V3(.05*math.sin(t*24),0,0)*u
    if CL1<=t<BALD+.3: q=mix(target(0,CL1,BALD,t),V3(-.36,PH+.62,.80),1-seg(t,CL1,CL1+.1));q=mix(q,rest,io(seg(t,BALD,BALD+.3)))
    if CL2-.15<=t<WOLF+.2: q=mix(rest,target(SX[0]+.02,CL2,WOLF,t),io(seg(t,CL2-.15,CL2+.02)));q=mix(q,rest,io(seg(t,WOLF,WOLF+.2)))
    if KICK-.55<t<KICK+.35: q=mix(rest,V3(lampx(t)-.24,.62,2.2),io(seg(t,KICK-.30,KICK-.06))*(1-io(seg(t,KICK+.12,KICK+.35))))
    d=norm(q-h);x=norm(np.cross(d,[0,0,1.]));z=np.cross(x,d);m=np.eye(4);m[:3,0]=x;m[:3,1]=d;m[:3,2]=z;m[:3,3]=q
    bz=.012*math.sin(t*190) if (CL1<t<BALD or CL2<t<WOLF) else 0
    return limb(h-d*.22,q-d*.1,.022,(.86,.89,.96),(.66,.70,.88),.03)+[I('clip',m@T(bz,.06,0),shade=(.62,.66,.86),line=3.4,flags=H_,rim=.3,spec=.3)]
RN=np.random.default_rng(7).random((60,90,8))
def poof(t,h,x,y,z,r0,n=16,life=.42,sz=.22):
    o=[];a=(t-h)/life
    if 0<=a<1:
        for i in range(n): r=RN[int(h*10)%60,i];an=i/n*6.283+r[0]*.5;rr=r0*(.35+.75*eo(a));e=(r[1]-.4)*1.6;k=sz*(.6+.8*r[2])*(1-a)**.6;o.append(I('puff',T(x+rr*math.cos(an)*math.cos(e*.7),y+rr*math.sin(e),z+rr*math.sin(an)*.6)@R(roty(r[4]*6))@Sc(max(k,.004)),(1,.99,.96),(.80,.82,.95),2.4,H_,rim=0,emis=.1))
    return o
def flakes(t):   # wool that comes off, and stays where it lands
    o=[]
    def one(i,k,tb,x,y,z,vx,vy,vz,s_,fl):
        a=t-tb
        if a<0 or t>OUT: return
        g=5.2;disc=vy*vy+2*g*(y-fl);tl=(vy+math.sqrt(max(disc,0)))/g;b=min(a,tl);P=(x+vx*b,max(fl,y+vy*b-.5*g*b*b),z+vz*b);r=RN[k,i];o.append(I('puff',T(*P)@R(rotx(r[5]*6+b*6)@rotz(r[6]*6+b*5))@Sc(s_*min(1,a*14+.2)),(1,.99,.96),(.76,.78,.94),2.4,H_,rim=.1))
    for k,(c,a0,b0,n) in enumerate(((0.,CL1+.04,BALD,52),(SX[0],CL2+.04,WOLF,46))):
        for i in range(n): r=RN[k+3,i];u=(i+r[0])/n;tb=mix(a0,b0,u);one(i,k+3,tb,c+(r[1]-.5)*.6,PH+.35+.75*u,.42,(r[2]-.5)*2.6,1.2+1.6*r[3],.9+1.5*r[4],.055+.075*r[5],.05)
    for i in range(80): r=RN[8,i];one(i,8,POP+.01*r[0],SX[2]+(r[1]-.5)*.8,PH+.3+1.2*r[6],.35,(r[2]-.6)*6.5,1.5+4.5*r[3],.6+3.2*r[4],.08+.13*r[5],.05)
    return o
def cast(t0):
    t=lineup(t0);o=[]
    if OUT<=t0<ON: return dark(t0)
    f=PH+.004
    for x in SX: o.append(blob_(x,.03,f,.42))
    o.append(blob_(DP[0],DP[2],.006,.44))
    G=lambda i:T(SX[i],PH,0)
    if t<WOLF: o+=sheep(G(0),p_sheep1(t))
    else: g,p=p_wolf(t);o+=wolf(g,p)
    o+=sheep(G(1),p_sheep2(t))
    if t<POP: o+=sheep(G(2)@Sc(1.05),p_sheep3(t))
    else:
        a=t-POP;k=1.66*(1-math.exp(-a*13)*math.cos(a*17)*.62);ro=seg(t,POP+.38,POP+.52);p=dict(P0,yaw=-.36,hp=mix(-.35,.22,ro),open=mix(.1,1.12+.05*math.sin(t*47),ro),brow=.42,ps=.62,lean=mix(-.10,.17,ro),hr=.05*math.sin(t*39)*ro,tilt=.010*math.sin(t*50)*ro,hy=-.10+.16*math.sin(a*3));p['A']=(.36,1.10+.06*math.sin(t*30),.68);p['B']=(-.36,1.10-.06*math.sin(t*30),.68);o+=rex(T(SX[2]-.16,PH-.02,-.25)@Sc(k),p)
    o+=dog(T(*DP)@Sc(DK),p_dog(t))+tool(t)+flakes(t)
    o+=poof(t,BALD,0,PH+.7,.35,.55,16,.40,.22)+poof(t,WOLF,SX[0],PH+.75,.35,.6,18,.42,.24)+poof(t,POP,SX[2],PH+1.0,.4,1.0,30,.5,.34)
    return o
def dark(t):   # everybody hurries back
    o=[];a=(t-OUT)/(ON-OUT);W=[(DP[0]+.15,1.55,1.4,DP[0],1.10,1.15,.075),(DP[0]+.35,1.0,1.4,SX[0],PH+1.25,.2,.080),(0,PH+1.25,.2,0,PH+1.25,.2,.080),(SX[2]-.5,3.75,.9,SX[2],PH+1.30,.2,.150)]
    for i,(x,y,z,x1,y1,z1,r) in enumerate(W):
        st=.16+.05*i;u=io(seg(a,st,st+.42));k=mix(r,.080,u);P=V3(mix(x,x1,u),mix(y,y1,u)+(.30 if i==1 else .1)*math.sin(pi*u)+.05*abs(math.sin(a*34+i))*(.05<u<.95),mix(z,z1,u));bl=any(b<a<b+.06 for b in(.07,.80+.03*i))
        for q in(-1,1):
            e=T(*P)@T(q*k*1.35,0,0);f=dict(shade=(1,1,1),line=0,flags=H_|NOINK|FLAT);eh=.12 if bl else 1
            o.append(I('ball',e@Sc(k,k*1.2*eh,.04),col=((1,.92,.40) if i==1 else (1,1,1)),**f))
            if not bl: g=.35*k*math.sin(a*30+i*2)*(u<1);o.append(I('ball',e@T(g,0,.05)@Sc(k*.55,k*.72,.02),col=(.05,.04,.10),**f))
    return o
def room(t):
    f=dict(line=0,flags=HERO|NOFOG|NOINK|SPOT,rim=0);o=[I('wall',T(),shade=(.30,.34,.60),**f),I('floor',T(),shade=(.62,.56,.76),**f)]
    g=dict(flags=H_,shade=(.80,.62,.62),rim=.1);o.append(I('plat',T(),line=3.6,**g))
    for i,x in enumerate(SX): o+=[I('card',T(x,.41,.53),line=3,**g),I('n%d'%(i+1),T(x,.41,.57)@Sc(1.0),line=0,flags=H_|NOINK|FLAT,shade=(1,1,1))]
    x=lampx(t);w=0
    if KICK<t<ARR: w=.10*math.sin((t-KICK)*24)*(1-seg(t,KICK,ARR))
    L=T(x,.45,2.35);g=dict(flags=H_,shade=(.66,.56,.78),rim=.3);o+=[I('rail',T(0,0,2.35),line=2.4,**g),I('lbase',L,line=3.2,**g),I('lamp',L@R(rotx(w)),line=3.6,**g)]
    return o
def cam(t0):
    k=lambda *a:keys(t0,*a)
    D=k((0,12.4),(CL1,11.8),(BALD,11.2),(BALD+.15,10.6),(3.4,10.4),(KICK-.5,11.6),(ARR,11.4),(CL2,9.4),(WOLF,9.0),(WOLF+.12,9.6),(LOOK,9.4),(LOOK+.35,10.0),(MASK,9.4),(JAW,9.2),(GROWL,8.6),(PAN,8.8),(PAN+.45,9.4),(SWELL,8.4),(POP,8.0),(POP+.14,13.0),(OUT,12.0),(OUT+.02,12.4),(TEND,12.4))
    x=k((0,-.17),(CL1,-.17),(BALD+.15,-.06),(KICK-.5,-.15),(KICK,-.15),(ARR,-.40),(CL2,-1.0),(WOLF+.12,-1.12),(LOOK,-1.15),(LOOK+.35,-1.72),(MASK,-1.72),(JAW,-1.42),(PAN,-1.35),(PAN+.45,1.0),(SWELL,1.06),(POP,1.1),(POP+.14,-.05),(OUT,-.05),(OUT+.02,-.17),(TEND,-.17))
    y=k((0,2.10),(BALD,2.10),(BALD+.15,2.02),(KICK-.5,2.05),(ARR,2.05),(CL2,1.95),(LOOK,1.95),(LOOK+.35,2.15),(MASK,2.0),(JAW,2.0),(PAN,2.0),(PAN+.45,2.35),(SWELL,2.1),(POP,2.0),(POP+.14,2.62),(OUT,2.55),(OUT+.02,2.10),(TEND,2.10));sh=np.zeros(2)
    for h,am,q in((POINT,9,14),(BALD,24,8),(KICK,14,10),(ARR,16,10),(WOLF,26,8),(MASK,10,10),(GROWL,26,4),(POP,46,5),(POP+.45,34,1.8),(HUG,14,9),(ON,8,12)):
        a=t0-h
        if 0<a<1.3: sh+=am*math.exp(-a*q)*np.array([math.sin(a*83),math.cos(a*71)])
    if CL1<t0<BALD or CL2<t0<WOLF: sh+=2.5*np.array([math.sin(t0*97),math.cos(t0*83)])
    if SWELL<t0<POP: sh+=12*seg(t0,SWELL,POP)*np.array([math.sin(t0*61),math.cos(t0*53)])
    return x,y,D,sh
def frame(t):
    x,y,D,sh=cam(t);f=s.cam_frame([x,y,0],D,.045,0,.53,46,t=0,ext=4.4,shake=sh,light=(-.25,.62,.80));f.cloudT=1
    LP=V3(-1.2,1.9,11.5);AX=norm(V3(-.2,2.1,md.WZ)-LP);f.lp[:]=[*LP,1];f.ax[:]=AX;f.spot[:]=[.40,.52,.52]
    dk=OUT<=t<ON
    if dk: f.spot[:]=[.0001,.0002,.5]
    ins=([] if dk else room(t)+shadows(t))+cast(t);im,_=s.render(f,ins)
    if dk: return darkfix(im,ins,f)
    H,W=im.shape[:2];q=V3(lampx(t),.62,2.05)-np.array(f.cam[:]);z=q@np.array(f.f[:]);u=f.cx+f.focal*(q@np.array(f.r[:]))/z;v=f.cy-f.focal*(q@np.array(f.u[:]))/z
    Y,X=np.mgrid[0:H:4,0:W:4];d=np.hypot(X-u,(Y-v)*.8)/W;k=12/D;g=(.50*np.exp(-(d/(.075*k))**2)+.26*np.exp(-d/(.13*k)))[...,None]*np.array([255,226,150.]);g=cv2.resize(g.astype(np.float32),(W,H));return np.clip(255-(255-im.astype(np.float32))*(1-g/255),0,255).astype(np.uint8)
def darkfix(im,ins,f):   # only the eyes are lit
    m=s.render(f,[I('wall',T(),col=(0,0,0),shade=(0,0,0),line=0,flags=H_|NOINK|FLAT),I('floor',T(),col=(0,0,0),shade=(0,0,0),line=0,flags=H_|NOINK|FLAT)]+list(ins))[0];return np.maximum(m,np.array([14,13,31],np.uint8))
_c={}
def text(tx,sz,co):
    if (tx,sz) not in _c:
        im=Image.new('RGBA',(1300,520),(0,0,0,0));ImageDraw.Draw(im).multiline_text((650,260),tx,font=ImageFont.truetype(md.FONT,sz),anchor='mm',align='center',spacing=4,fill=co,stroke_width=sz//7,stroke_fill=(40,30,70,255));_c[tx,sz]=np.asarray(im).astype(np.float32)
    return _c[tx,sz]
Wt=(255,255,255);Yl=(255,214,64);Rd=(255,84,76);Q_="WHICH ONE\nIS THE WOLF?"
TXT=[(-9,BALD-.05,Q_,122,Wt,.125,0),(BALD+.05,3.95,'NOPE.',210,Yl,.125,-5),(WOLF+.05,LOOK-.05,'WOLF!',210,Yl,.125,5),(LOOK+.30,MASK-.02,'WAIT...',170,Wt,.115,0),(ON,TEND+9,Q_,122,Wt,.125,0)]
def final(t):
    im=frame(t);H,W=im.shape[:2]
    vx=abs(cam(t+.017)[0]-cam(t-.017)[0])/(2*cam(t)[2]*math.tan(.265)*.5625)*W if .1<t<TEND-.1 and abs(t-OUT)>.05 else 0
    if vx>8: im=cv2.blur(im,(int(vx*.6)|1,1))
    for h in(BALD,WOLF,POP):
        if -.001<=t-h<.06: im=cv2.addWeighted(im,.66,np.full_like(im,255),.34,0)
    z=1.;ln=0.
    for h,am in((POINT,.03),(BALD,.05),(ARR,.05),(WOLF,.06),(MASK,.03),(GROWL,.05),(POP,.07)):
        a=t-h
        if 0<=a<.5:
            z=max(z,1+am*math.exp(-a*11))
            if am>.045: ln=max(ln,.8*(1-a/.32))
    if POP+.42<t<OUT: ln=max(ln,.7)
    if z>1.002: im=cv2.warpAffine(im,np.float32([[z,0,W*.5*(1-z)],[0,z,H*.5*(1-z)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    if ln>0:
        g=np.random.default_rng(int(t*15));ov=np.zeros((H,W),np.uint8);c=np.array([W*.5,H*.5]);R0=W*(.50+.35*(1-ln))
        for i in range(44):
            an=(i+g.random()*.8)/44*2*pi;d=np.array([math.cos(an),math.sin(an)*1.45]);n=np.array([-d[1],d[0]]);wd=W*g.uniform(.005,.017);r1=R0*g.uniform(.95,1.3);cv2.fillConvexPoly(ov,np.int32([(c+d*r1)*16,(c+d*W*2+n*wd)*16,(c+d*W*2-n*wd)*16]),255,cv2.LINE_AA,4)
        A=(ov[...,None]/255.)*min(1,ln*1.3)*.75;im=(im*(1-A)+255*A).astype(np.uint8)
    if 'v' not in _c or _c['v'].shape[0]!=H: Y,X=np.mgrid[0:H,0:W];_c['v']=(1-.10*np.clip(np.hypot((X/W-.5)*1.1,Y/H-.5)/.72,0,1)**2.6)[...,None].astype(np.float32)
    im=(im*_c['v']).astype(np.uint8);sm=cv2.resize(im,(W//4,H//4),interpolation=cv2.INTER_AREA);b=cv2.GaussianBlur(cv2.subtract(sm,(226,226,226,0)),(0,0),W/108);im=cv2.add(im,cv2.resize(cv2.convertScaleAbs(b,alpha=.4),(W,H)))
    for a,b,tx,sz,co,yy,rot in TXT:
        if a<=t<b:
            y=1 if a<0 or a==ON else seg(t,a,a+.2);k=(.4+.6*eo(y)+.25*math.sin(pi*y))*W/1080;al=1-seg(t,b-.08,b);M_=cv2.getRotationMatrix2D((650,260),-rot,k);M_[:,2]+=np.array([W*.5-650,H*yy-260]);q=cv2.warpAffine(text(tx,sz,co),M_,(W,H),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR);h=int(H*.36);A=q[:h,:,3:]/255*al;im=im.copy();im[:h]=(im[:h]*(1-A)+q[:h,:,:3]*A).astype(np.uint8)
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
