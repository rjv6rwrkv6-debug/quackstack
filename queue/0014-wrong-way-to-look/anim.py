"""What is under the fin? What is under the tentacles? And what is under the penguin? One water line: the guess is above it, the answer below."""
import sys,math,subprocess,numpy as np,cv2,ctypes as ct
import models as md
from PIL import Image,ImageDraw,ImageFont
from scipy.interpolate import CubicSpline
import scene as s
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,norm
FPS=30;TEND=16.0;NF=480;pi=math.pi
c01=lambda x:min(1.,max(0.,x)); seg=lambda t,a,b:c01((t-a)/(b-a)); io=lambda x:x*x*(3-2*x); eo=lambda x:1-(1-x)**3; mix=lambda a,b,u:a+(b-a)*u
def keys(t,*k):
    if t<=k[0][0]: return k[0][1]
    for (a,x),(b,y) in zip(k,k[1:]):
        if t<=b: return x+(y-x)*io((t-a)/(b-a))
    return k[-1][1]
V3=lambda *a:np.array(a,float)
win=lambda t,a,b,d=.1:min(seg(t,a,a+d),1-seg(t,b-d,b))
# --- the clock ---
DUNK1,REV1,SPIN,UP1=1.20,1.62,2.55,3.30
TENT,DUNK2,REV2,UP2=3.90,5.15,5.58,7.05
SAFE,RUM,DIVE=7.45,8.60,9.30
EYE,PULL,GRIN,INH,BLAST=10.20,10.95,11.45,11.95,12.90
LO,LT,LAND,FINUP=14.85,15.02,15.10,15.22
ON=15.45
lt=lambda t:t-TEND if t>=ON else t
H_=HERO|NOFOG;HN=H_|CAST;HG=H_|NOSHADOW
PS=(.66,.66,.90);WS=(.72,.80,.96);TS=(.62,.72,.78);OS=(.80,.58,.74);IS=(.62,.74,.94)
EX=2.3;EYY=-4.25;ER=1.42
_tn=[0]
def tube(P,r,col,shade,line=3.6):
    i=_tn[0];_tn[0]+=1;v,t=md.tubemesh(P,r,col);s.L.set_mesh(md.ID['tube%d'%i],len(v),v.ctypes.data_as(ct.c_void_p),len(t),t.ctypes.data_as(ct.c_void_p));return I('tube%d'%i,T(),shade=shade,line=line,flags=HN,rim=.3)
def limb(a,b,r,col,sh,line=3.2):
    a=V3(*a);b=V3(*b);d=b-a;L=np.linalg.norm(d)+1e-6;d/=L;x=norm(np.cross(d,[.1,.2,1.]));z=np.cross(x,d);m=np.eye(4);m[:3,0]=x*r;m[:3,1]=d*L;m[:3,2]=z*r;m[:3,3]=a;return I('bar',m,col=col,shade=sh,line=line,flags=HN,rim=.2)
def eyes(h,ps,sz,p,brow=None,turn=.30):
    o=[];eh=max(.07,1-p['blink']);k=p['es']
    for q in(-1,1):
        e=h@T(q*ps[0],ps[1],ps[2])@R(roty(q*turn)@rotx(-.10));o.append(I('ball',e@Sc(sz[0]*k,sz[1]*k*eh,sz[2]),shade=(.86,.86,.97),line=3.0,flags=HG,rim=0))
        if eh>.25:
            r=p['ps']*sz[0]/.080;f=dict(line=0,flags=HG|NOINK|FLAT);lim=sz[0]*k-.036*r;g=e@T(max(-lim,min(lim,p['gx']-q*.012)),p['gy']*eh,sz[2]*.68)
            o+=[I('ball',g@Sc(.050*r,.066*r*eh,.026),col=(.10,.07,.15),shade=(1,1,1),**f),I('ball',g@T(-.015*r,.024*r,.021)@Sc(.018*r,.021*r,.009),**f),I('ball',g@T(.016*r,-.026*r,.021)@Sc(.009*r,.010*r,.008),**f)]
        if p['lid']>0: o.append(I('knob',e@T(0,sz[1]*(1-.55*p['lid']),.004)@Sc(sz[0]*1.13,sz[1]*(.25+.45*p['lid']),sz[2]*1.18),col=p['lc'],shade=(.7,.7,.85),line=2.6,flags=HG,rim=0))
        if brow and p['brow'] is not None: o.append(I('knob',e@T(0,sz[1]*(1.10+.40*p['bup']),.01)@R(rotz(q*p['brow']))@Sc(sz[0]*1.05,.024,.03),col=brow,shade=(.8,.8,.9),line=2.2,flags=HG,rim=0))
    return o
P0=dict(yaw=0,tilt=0,lean=0,sq=1,gx=0,gy=0,ps=1,es=1,blink=0,lid=0,lc=(.20,.24,.44),brow=None,bup=0,open=0,A=.25,B=.25,Af=0,Bf=0,smile=0,sweat=0,feet=0,scarf=0)
def drops(h,p,pts):
    o=[]
    if p['sweat']>0:
        for i,(x,y) in enumerate(pts): u=(p['sweat']*1.8+i*.37)%1;o.append(I('ball',h@T(x*(1+.30*u),y-.28*u*u,.10)@Sc(.026,.040,.022),col=(.50,.84,1),shade=(.8,.9,1),line=2.0,flags=HG,rim=0,spec=.4))
    return o
def penguin(G,p):
    q=p['sq'];x=1/math.sqrt(q);r=G@R(roty(p['yaw']))@R(rotx(p['lean'])@rotz(p['tilt']))@Sc(x,q,x);b=dict(line=4.2,flags=HN,rim=.45);o=[I('pen',r,shade=PS,**b)]
    for i,k in enumerate((-1,1)):
        o.append(I('pfoot',G@R(roty(p['yaw']+k*.25))@T(k*.17,0,.10)@R(rotx(p['feet']*math.sin(i*pi+p['feet']*9)*.0+.9*p['feet'])),shade=(.90,.68,.66),**b))
        a,f=(p['B'],p['Bf']) if k<0 else (p['A'],p['Af']);o.append(I('flip',r@T(k*.335,.76,.02)@R(rotz(k*a)@rotx(-f)),shade=PS,**b))
    o+=[I('scarf',r@T(0,.795,.0)@R(rotx(.06)),shade=(.74,.58,.74),line=3.6,flags=HN,rim=.3),I('tail',r@T(.17,.76,.29)@R(rotz(.10+p['scarf'])@rotx(-.12)),shade=(.74,.58,.74),line=3.4,flags=HN,rim=.3)]
    bk=r@T(0,.945,.225);op=p['open']
    o+=[I('beaku',bk@R(rotx(-.42*op)),shade=(.92,.70,.66),line=3.2,flags=HG,rim=.2,spec=.3),I('beakl',bk@R(rotx(.62*op)),shade=(.92,.70,.66),line=3.0,flags=HG,rim=0)]
    if op>.15: o.append(I('ball',bk@T(0,-.005,.03)@Sc(.072,.075*op,.09),col=(.55,.10,.22),shade=(.8,.7,.8),line=0,flags=HG|NOINK,rim=0))
    o+=eyes(r,(.112,1.075,.250),(.086,.108,.050),p,brow=(.16,.18,.36))+drops(r,p,((-.33,1.30),(.33,1.26),(-.38,1.10)))
    for k in(-1,1): o.append(I('ball',r@T(k*.205,.945,.222)@R(roty(k*.75))@Sc(.042,.026,.012),col=(1,.60,.56),shade=(1,1,1),line=0,flags=HG|NOINK,rim=0))
    return o
def turtle(G,p,legs=0.,t=0.):
    b=dict(line=4.0,flags=HN,rim=.4,shade=TS);r=G@R(roty(p['yaw'])@rotz(p['tilt']));o=[I('tshell',r,line=4.0,flags=HN,rim=.4,shade=(.70,.62,.76)),I('tbelly',r,line=3.4,flags=HN,rim=.3,shade=(.80,.72,.74))]
    h=r@T(0,.40,0)@R(roty(p.get('hy',0))@rotx(p.get('hp',0))@rotz(p.get('hr',0)))@T(0,-.40,0);o.append(I('thead',h,**b))
    for k,nm in((-1,'B'),(1,'A')):
        o.append(I('tflip',r@T(k*.33,.20,.06)@R(rotz(k*p[nm])@rotx(-p[nm+'f']))@Sc(k,1,1),**b));o.append(I('tflip',r@T(k*.24,-.34,.02)@R(rotz(k*.45)@rotx(.75*math.sin(t*13+k*1.57)*legs))@Sc(k*.95,.85,1),**b))
    o+=eyes(h,(.125,.715,.232),(.088,.112,.05),p,brow=(.28,.46,.24))+drops(h,p,((-.32,.92),(.32,.88),(-.36,.72)));f=dict(line=0,flags=HG|NOINK|FLAT,shade=(1,1,1))
    if p['open']>.1: o.append(I('ball',h@T(0,.49,.345)@Sc(.075,.080*p['open'],.03),col=(.45,.10,.20),shade=(1,1,1),line=2.4,flags=HG|FLAT))
    else: o+=[I('ball',h@T(u*.085,.505+p['smile']*.035*(u*u-.5),.352-.022*u*u)@Sc(.014,.011,.010),col=(.22,.36,.18),**f) for u in np.linspace(-1,1,9)]
    if p['smile']>1.2:   # a very guilty grin
        o.append(I('ball',h@T(0,.500,.340)@Sc(.105,.042,.03),col=(1,1,1),shade=(1,1,1),line=2.6,flags=HG|FLAT));o+=[I('ball',h@T(u*.05,.50,.370)@Sc(.0035,.038,.004),col=(.3,.4,.3),**f) for u in(-1,0,1)]
    return o
def octo(G,p,arms,rin=1.):
    o=[];r=G@R(roty(p['yaw'])@rotz(p['tilt']))@Sc(1/math.sqrt(p['sq']),p['sq'],1/math.sqrt(p['sq']));o.append(I('ohead',r,line=4.2,flags=HN,rim=.45,shade=OS))
    if rin>0: o.append(I('ring',r@T(0,-.30,.02)@R(rotx(.10)),line=3.8,flags=HN,rim=.3,shade=(.72,.74,.94)))
    o+=eyes(r,(.160,.075,.335),(.115,.140,.055),p,brow=(.72,.16,.24))+drops(r,p,((-.42,.40),(.42,.36),(-.46,.2)));f=dict(line=0,flags=HG|NOINK|FLAT,shade=(1,1,1))
    if p['open']>.1: o.append(I('ball',r@T(0,-.115,.352)@R(rotx(.1))@Sc(.085,.075*p['open'],.03),col=(.45,.08,.20),shade=(1,1,1),line=2.6,flags=HG|FLAT))
    else: o+=[I('ball',r@T(u*.075,-.105+p['smile']*.035*(u*u-.5),.362-.02*u*u)@Sc(.014,.012,.010),col=(.5,.1,.16),**f) for u in np.linspace(-1,1,9)]
    for q in(-1,1): o.append(I('ball',r@T(q*.300,-.055,.262)@R(roty(q*.8))@Sc(.05,.030,.012),col=(1,.44,.52),shade=(1,1,1),line=0,flags=HG|NOINK,rim=0))
    for K,r0,band,side in arms:
        K=np.array(K,float);u=np.linspace(0,1,len(K));cs=CubicSpline(u,K);v=np.linspace(0,1,34);P=cs(v);rad=r0*(1-.80*v**1.3);o.append(tube(P,rad,md.CO,OS))
        d=norm(cs(v,1))
        for j in range(5,32,3 if r0>.1 else 4):
            n=norm(np.cross(d[j],[0,0,1.]))*side;c=P[j]+n*rad[j]*.80+V3(0,0,rad[j]*.55);k=rad[j]*.42;o.append(I('knob',T(*c)@Sc(k),col=(1,.76,.66),shade=OS,line=1.6,flags=HG,rim=0))
        if band is not None:
            j=int(band*33);y=d[j];x=norm(np.cross(y,[0,0,1.]));z=np.cross(x,y);m=np.eye(4);k=rad[j]/.105;m[:3,0]=x*k;m[:3,1]=y*k;m[:3,2]=z*k;m[:3,3]=P[j];o.append(I('band',m,line=3.2,flags=HN,rim=.3,shade=(.84,.68,.70)))
    return o
# --- the clock of everybody
wv=lambda t,f,a,p=0.:a*math.sin(t*f+p)
bob=lambda t:.0
def fly(t,t1,h,y0=.30): a=c01((t-BLAST)/(t1-BLAST));return y0+4*h*a*(1-a)
def dunk(t,a,b,up): return io(seg(t,a,b))*(1-io(seg(t,up,up+.28)))
def p_pen(t0):
    t=lt(t0);p=dict(P0);x,y,z,rot=.0,.30,.18,0.
    p['scarf']=wv(t,3,.10)
    if t<DUNK1+.5:                         # the fin
        p.update(yaw=.42,gx=.030,gy=.022,ps=.62,es=1.12,brow=-.35,bup=1,sweat=t+3,A=.55+.05*math.sin(t*60),B=.35,open=.22+.12*math.sin(t*31));p['tilt']=.022*math.sin(t*70)+.05
        if .55<t<1.0: u=seg(t,.55,1.0);p['sq']=1-.10*math.sin(pi*u);p['gx']=.030*(1-win(t,.60,.98));p['blink']=.9*win(t,.66,.76,.04)
        if t0>=ON: a=t0-LAND;p['sq']=1-.34*math.exp(-a*7)*math.cos(a*24)
    elif t<TENT:
        u=seg(t,UP1+.2,UP1+.35);p.update(yaw=.15*(1-u),smile=1,A=2.35*win(t,3.52,3.95),B=.25,blink=.85*win(t,3.5,3.9));p['tilt']=-.10*win(t,3.5,3.95)
    elif t<DUNK2+.5:                       # the arms
        a=t-TENT;p.update(yaw=.25*math.sin(a*7),gx=.036*math.sin(a*7),gy=.030,ps=.50,es=1.22,brow=-.4,bup=1,sweat=a+.01,A=1.0+.1*math.sin(t*55),B=1.0-.1*math.sin(t*55),open=.75);p['tilt']=.03*math.sin(t*72);p['sq']=1+.16*math.exp(-a*7)*math.cos(a*22);y+=.20*max(0,math.sin(pi*seg(a,0,.28)))
    elif t<RUM:                            # party
        a=t-SAFE;h=abs(math.sin(a*pi/.40)) if a>0 else 0;p.update(A=2.5+.3*math.sin(t*15),B=2.5-.3*math.sin(t*15),blink=.88 if a>0 else 0,open=.7,yaw=.12*math.sin(a*7.8));y+=.22*h;p['sq']=1+.10*(h-.4);x=-.28
        if a<0: p.update(A=.6,B=.6,blink=0)
    elif t<BLAST:                          # oh
        a=t-RUM;u=io(seg(a,0,.35));x=-.28;p.update(A=mix(2.5,.35,u),B=mix(2.5,.35,u),ps=.45,es=1.22,brow=-.35,bup=1,open=.10);p['gx']=keys(a,(.1,0),(.22,.038),(.42,.038),(.5,-.038),(.62,-.038),(.72,0));p['gy']=-.052*io(seg(a,.70,.85));p['tilt']=.028*math.sin(t*75);p['lean']=.14*io(seg(a,.70,.85));p['sweat']=a+.01
        if t>EYE: p.update(open=.8,A=1.2+.3*math.sin(t*41),B=1.2-.3*math.sin(t*41))
    if t0>=BLAST and t0<ON:                # up, and down again
        a=(t0-BLAST)/(LAND-BLAST);u=c01(a);y=fly(t0,LAND,12.4);x=mix(-.28,0,io(u));z=.4*win(t0,BLAST,LAND,.3)+.18;rot=-4*pi*io(u);p.update(yaw=.42*seg(u,.8,1),A=1.7+.8*math.sin(t0*33),B=1.7-.8*math.sin(t0*33),es=1.25,ps=.45,open=1,brow=-.45,bup=1,blink=0,scarf=.9*(1 if u<.5 else -1)+wv(t0,40,.2),gx=0,gy=0,sq=1.08,lean=0,tilt=0,sweat=0)
        if t0>LAND: q=t0-LAND;rot=0;w=seg(t0,LAND,ON);p.update(sq=1-.34*math.exp(-q*7)*math.cos(q*24),yaw=.42,open=.3,scarf=0,A=.8,B=.5,ps=.62,es=1.12,gx=.030*w,gy=.022*w)
    d=dunk(t,DUNK1,REV1,UP1) if t<TENT else dunk(t,DUNK2,REV2,UP2) if t<SAFE else 0
    if d>0:
        ant=math.sin(pi*seg(t,DUNK1,DUNK1+.15)) if t<TENT else math.sin(pi*seg(t,DUNK2,DUNK2+.15))
        x=mix(x,.80,d);y=mix(y,.42,d)+.34*math.sin(pi*d)*(1 if t<UP1 or TENT<t<UP2 else .6);z=mix(z,.80,d);rot=-2.36*d;rv=REV1 if t<TENT else REV2
        if d>.6: p.update(yaw=0,A=1.5+.25*math.sin(t*9),B=1.5-.25*math.sin(t*9),open=.05,es=1.15,sweat=0,sq=1,feet=.0,scarf=-.5+wv(t,5,.15),tilt=wv(t,5,.05),brow=None);p['ps']=.8;p['gx']=.030;p['gy']=.02;p['blink']=win(t,rv+.42,rv+.52,.03);p['lid']=.85*io(seg(t,rv+.62,rv+.75))
    return T(x,y,z)@T(0,.0,0)@R(rotz(rot if t0<BLAST else rot)) if not(BLAST<=t0<LAND) else T(x,y+.65,z)@R(rotz(rot))@T(0,-.65,0),p
FX=1.60
def finpose(t0):   # x, y of the bottom, yaw, roll
    t=lt(t0)
    if t<TENT:
        x=FX+keys(t,(-.8,.42),(DUNK1,-.06),(REV1,0))+wv(t,2.3,.03);y=-.10+wv(t,3.3,.05);y+=-2.75*(1-io(seg(t,FINUP-TEND,-.05))) if t<0 else 0;ya=wv(t,2.3,.10)
        y=mix(y,-.10+wv(t,3.3,.03),seg(t,REV1,REV1+.2));ya+=pi*io(seg(t,SPIN,SPIN+.28));ro=.05*math.sin(t*2.3)+ -.42*eo(seg(t,SPIN+.42,SPIN+.60))
        y-=2.9*io(seg(t,UP1,UP1+.42));return x,y,ya,ro
    return None
def p_tur(t0):
    t=lt(t0);p=dict(P0,lc=(.42,.68,.34),yaw=0,hy=0,hp=0,hr=0)
    if t<TENT:
        x,y,ya,ro=finpose(t0);a=t-REV1;q=win(t,REV1+.35,9,.12);p.update(B=2.75,A=2.0+.1*math.sin(t*9),Bf=.0,sweat=t+3,hp=-.18*(1-q),hy=-.55*q,gx=-.034*q,gy=.03*(1-q)+.022*q,brow=-.3,bup=.6+.4*q,es=1+.20*q,ps=1-.40*q,smile=-1+0*q,tilt=.05*math.sin(t*6));p['smile']=-1 if t<REV1+.62 else 2
        if t>SPIN+.42: p.update(ps=.55,smile=-1,hy=0,gx=0,hr=.12)
        return T(x+.38,y-1.42,.42),p
    if t0<BLAST:
        a=t0-SAFE;y=-.20+wv(t0,4,.04)-1.5*(1-eo(seg(t0,SAFE-.15,SAFE+.15)));p.update(A=2.4+.4*math.sin(t0*14),B=2.4-.4*math.sin(t0*14),smile=1,blink=.85,yaw=-.15,open=.6,hr=.12*math.sin(t0*7.8))
        if t0>RUM: a=t0-RUM;u=io(seg(a,.05,.35));p.update(A=mix(2.4,.7,u),B=mix(2.4,.7,u),blink=0,open=.0,smile=-1,es=1.2,ps=.45,gy=-.045*io(seg(a,.75,.9)),gx=keys(a,(.1,0),(.25,-.035),(.5,-.035),(.7,0)),hr=0,sweat=a+.01,brow=-.35,bup=1);p['tilt']=.02*math.sin(t0*70)
        if t0>EYE: p.update(open=.9)
        return T(1.62,y,.55),p
    u=c01((t0-BLAST)/(LT-BLAST));p.update(A=1.8+.8*math.sin(t0*31),B=1.8-.8*math.sin(t0*31),open=1,es=1.25,ps=.5,brow=-.4,bup=1);return T(1.62+.25*math.sin(pi*u),fly(t0,LT,11.2,-.2)-(1.6*seg(t0,LT-.02,LT+.12)),.55)@R(rotz(-2*pi*io(u))),p
def octarms(t0,c):
    t=t0;cx,cy,cz=c;o=[]
    if t<SAFE-.1:
        up=1-io(seg(t,UP2,UP2+.35));AR=((-.62,1.85,-1.45,-1,0.),(-.10,2.25,-.95,-1,.8),(.42,2.25,.62,1,1.9),(1.02,1.75,1.05,1,2.7))   # x at the water line, height, tip lean
        for i,(sx,h,tip,sd,ph) in enumerate(AR):
            g=eo(seg(t,TENT+.10*i,TENT+.10*i+.34))*up;w=lambda k,a:a*math.sin(t*5.2+ph-k);h=h*g-(1-g)*.9;bx=cx+sx*.34;X=cx+sx*.80
            o.append(([(bx,cy-.10,cz-.12),(mix(bx,X,.75)+w(0,.04),cy+.38,cz-.05),(X+w(.5,.06),-.18*g-.5*(1-g),cz),(X+.10*sd+w(1.1,.12),h*.42,cz),(X-.02*sd+w(1.7,.20)+tip*.25,h*.80,cz),(X+tip*.52+w(2.3,.26),h,cz),(X+tip*.78+w(2.7,.28),h*.86,cz+.02)],.135,.31,-sd))
        for i,x in enumerate((-.30,-.10,.12,.31)): w=.10*math.sin(t*9+i*1.7);o.append(([(cx+x*.7,cy-.32,cz),(cx+x*1.2+w*.5,cy-.62,cz+.03),(cx+x*1.7+w,cy-.86,cz+.02),(cx+x*2.1+w*1.6,cy-.98,cz)],.085,None,1 if x>0 else -1))
        return o
    fl=t0>=BLAST;cl=seg(t0,RUM+.1,RUM+.4)
    for i,(dx,e) in enumerate(((-.62,.2),(-.36,.5),(.36,.5),(.62,.2))):
        sd=1 if dx>0 else -1;w=.05*math.sin(t0*8+i*1.7)
        if fl: w=.28*math.sin(t0*24+i*1.9);o.append(([(cx+dx*.4,cy-.28,cz),(cx+dx*1.0,cy-.55+w*.4,cz),(cx+dx*1.6,cy-.80+w,cz),(cx+dx*2.1,cy-.95-w,cz)],.10,.30,sd))
        else: o.append(([(cx+dx*.5,cy-.26,cz+.05),(cx+dx*.95,cy-.30,cz+.10),(cx+dx*1.15,cy-.37+.0*w,cz+.16),(cx+dx*1.45,cy-.36+abs(w),cz+.14)],.088,None,sd))
    if not fl:
        v=1-cl;o.append(([(cx+.26,cy-.18,cz+.05),(cx+.55,cy+.02,cz+.05),(cx+.72+wv(t0,14,.08)*v,cy+.40*v,cz+.05),(cx+.62+wv(t0,14,.22)*v,cy+.85*v+.1,cz+.05)],.088,.42,1));o.append(([(cx-.26,cy-.18,cz+.05),(cx-.48,cy+.02,cz+.10),(cx-.58+wv(t0,14,.05)*v,cy+.40*v,cz+.10),(cx-.44+wv(t0,14,-.20)*v,cy+.85*v+.1,cz+.10)],.088,.42,-1))
    return o
def p_oct(t0):
    p=dict(P0,lc=(1,.36,.34));t=t0
    if t<SAFE-.1:
        a=t-REV2;q=seg(t,REV2+.45,REV2+.58);c=(1.92+wv(t,3,.05),-1.55+wv(t,6.5,.07)-1.6*io(seg(t,UP2,UP2+.35)),.42);p.update(es=1.15,ps=.55,gy=.05*(1-q)+.02*q,gx=-.045*q,open=1-.25*math.sin(t*19)**2,brow=-.45,bup=.8,tilt=.09*math.sin(t*6.5),sweat=0)
        return T(*c),p,octarms(t,c)
    if t<BLAST:
        a=t-SAFE;c=(.52,.72+.05*abs(math.sin(a*pi/.40))+1.2*max(0,math.sin(pi*seg(t,SAFE-.1,SAFE+.15)))*0,.20);p.update(blink=.86,open=.8,smile=1,tilt=.10*math.sin(a*7.8))
        if t>RUM: b=t-RUM;c=(.52,.72,.20);p.update(blink=0,open=0,smile=-1,es=1.2,ps=.42,brow=-.4,bup=1,tilt=.02*math.sin(t*70),gx=keys(b,(.1,0),(.22,-.05),(.45,-.05),(.52,.05),(.66,.05),(.78,0)),gy=-.06*io(seg(b,.78,.92)),sweat=b+.01)
        if t>EYE: p.update(open=.9)
        return T(*c),p,octarms(t,c)
    u=c01((t-BLAST)/(LO-BLAST));c=(.52+1.6*io(u),fly(t,LO,13.3,.72)-1.9*seg(t,LO-.05,LO+.15),.3);p.update(open=1,es=1.25,ps=.45,brow=-.4,bup=1,tilt=2*pi*io(u)*.0+.25*math.sin(t*9));return T(*c),p,octarms(t,c)
# --- the thing below
def lids(t): 
    b=1-seg(t,BLAST-.10,BLAST-.02);h=io(seg(t,INH+.05,INH+.5))*.0;r=eo(seg(t,EYE,EYE+.13))*(1-win(t,EYE+.34,EYE+.48,.05));l=eo(seg(t,PULL+.12,PULL+.25))
    bl=1-.97*win(t,GRIN+.28,GRIN+.40,.05);return l*(1-h)*b*bl,r*(1-h)*b*bl
def jaw(t): return (.16*eo(seg(t,GRIN,GRIN+.18))+.30*io(seg(t,INH,INH+.38))*(1-.5*win(t,INH+.38,INH+.55,.08))+.62*io(seg(t,INH+.50,BLAST-.10)))*(1-seg(t,BLAST-.06,BLAST))
def giant(t):
    o=[];b=dict(shade=IS,flags=HG,rim=.25);j=jaw(t);qk=.03*math.sin(t*90)*win(t,INH+.4,BLAST+.4,.2);G=T(qk,.10*math.sin(t*1.9)*seg(t,PULL,PULL+.5)*(1-seg(t,BLAST,BLAST+.4))*0,0)
    o.append(I('gup',G,line=5,**b));J=G@T(0,-2.7*j,0);o.append(I('gjaw',J,line=5,**b))
    if j>.01: o+=[I('gthroat',G,shade=(.6,.5,.7),line=0,flags=HG|NOINK,rim=0),I('gtong',J@T(0,.9,0),shade=(.75,.62,.80),line=3.5,flags=HG,rim=0),I('gtu',G,shade=(.72,.80,.94),line=3.4,flags=HG,rim=0),I('gtl',J,shade=(.72,.80,.94),line=3.4,flags=HG,rim=0)]
    L=lids(t)
    for q,op in((-1,L[0]),(1,L[1])):
        e=G@T(q*EX,EYY,-.35)@R(roty(q*.10));ln=0 if op<.02 else 4.5
        if op>.01:
            o.append(I('ball',e@Sc(ER),col=(1,.90,.38),shade=(.92,.74,.55),line=0,flags=HG|NOINK,rim=0,emis=.55))
            gz=keys(t,(EYE,0),(EYE+.55,0),(EYE+.68,.40),(INH,.42),(INH+.4,.50));gxx=keys(t,(EYE,0),(EYE+.14,0),(EYE+.24,.30),(EYE+.34,.30),(EYE+.55,-.05),(EYE+.68,-.30 if q>0 else .30),(TEND,-.30 if q>0 else .30));k=keys(t,(EYE,1.15),(EYE+.12,.8),(EYE+.55,.8),(EYE+.70,.52),(PULL,.52),(GRIN,.85));f=dict(line=0,flags=HG|NOINK|FLAT)
            u=e@R(roty(gxx)@rotx(-gz));o+=[] if op<.6 else [I('ball',u@T(0,0,ER-.12)@Sc(.80,.80,.13),col=(1,.55,.12),shade=(1,1,1),**f),I('ball',u@T(0,0,ER-.03)@Sc(.62*k,.72*k,.12),col=(.12,.05,.14),shade=(1,1,1),**f),I('ball',u@T(-.24*k,.28*k,ER+.07)@Sc(.20*k,.23*k,.05),shade=(1,1,1),**f)]
        o+=[I('lid',e@R(rotx(.0-1.25*op))@Sc(ER*1.05),line=ln,shade=IS,flags=HG,rim=.2),I('lid',e@R(rotx(pi+.72*op))@Sc(ER*1.05),line=ln,shade=IS,flags=HG,rim=0)]
        if op<.05: o.append(I("ball",e@T(0,-.02,0)@Sc(ER*1.052,.035,ER*1.06),col=(.36,.56,.76),shade=(.9,.9,1),line=0,flags=HG|NOINK,rim=0))
    return o
# --- water, bubbles, spray
RN=np.random.default_rng(7).random((60,120,8))
SPL=[(REV1-.14,1.35,.8,18,1.),(UP1+.08,1.2,.8,20,1.),(UP1+.20,FX,.6,10,.8)]+[(TENT+.10*i,1.92+x*.8,.45,13,1.) for i,x in enumerate((-.62,-.10,.42,1.02))]+[(REV2-.14,1.35,.8,18,1.),(UP2+.08,1.2,.8,18,1.),(SAFE-.05,1.62,.6,16,1.),(LO,2.0,.6,26,1.3),(LT,1.62,.6,26,1.3),(FINUP+.02,FX+.3,.5,16,.8)]
def spray(t0):
    o=[]
    for k,(h,x,z,n,v) in enumerate(SPL):
        a=t0-h
        if not 0<=a<.95: continue
        for i in range(n):
            r=RN[k,i];vx=(r[0]-.5)*3.0*v;vy=(1.8+2.8*r[1])*v;y=vy*a-6.8*a*a
            if y<-.05: continue
            q=(.035+.065*r[2])*(1-.35*a);o.append(I('ball',T(x+vx*a+(r[3]-.5)*.3,y,z+(r[4]-.3)*.5)@Sc(q,q*1.15,q),col=(.80,.95,1),shade=(.72,.88,1),line=1.1,flags=HG,rim=0,spec=.6,emis=.4))
    a=t0-BLAST
    if 0<=a<1.35:    # the spout
        gp=fly(t0,LAND,12.4);w=.62*min(1,a*14+.4)*(1-seg(a,.55,1.2));top=gp+.15 if a<.75 else gp+.15-9*(a-.75)**1.2
        if w>.02 and top>.4:
            o.append(I('bar',T(0,-.3,-.05)@Sc(w,top+.2,w*.8),col=(.66,.90,1),shade=(.70,.86,1),line=0,flags=HG|NOINK,rim=.5,emis=.3));o.append(I('bar',T(-.12,-.3,.0)@Sc(w*.5,top+.2,w*.7),col=(.90,.98,1),shade=(.84,.94,1),line=0,flags=HG|NOINK,rim=0,emis=.6))
            for i in range(46):
                r=RN[30,i];y=((i+r[0])/46+a*1.4)%1*top;an=r[1]*6.283;k=(.16+.20*r[2])*w/.62*(1.25 if y>top*.8 else 1);o.append(I('puff',T(w*1.02*math.cos(an),y,w*.8*math.sin(an))@R(roty(r[3]*6))@Sc(k),(1,1,1),(.74,.88,1),2.4,HG,rim=0,emis=.2))
            for i in range(16): r=RN[31,i];an=i/16*6.283;k=(.24+.20*r[2])*w/.62;o.append(I('puff',T(.62*math.cos(an),top-.25+.25*r[0],.5*math.sin(an))@Sc(k),(1,1,1),(.74,.88,1),2.4,HG,rim=0,emis=.2))
        for i in range(70):
            r=RN[32,i];b=a-r[5]*.35
            if b<=0: continue
            vy=9+15*r[1];y=.3+vy*b-9.8*b*b
            if y>0: q=.05+.11*r[2];o.append(I('ball',T((r[0]-.5)*5.5*b+(r[3]-.5)*.5,y,.8*r[4])@Sc(q,q*1.25,q),col=(.80,.95,1),shade=(.72,.88,1),line=1.1,flags=HG,rim=0,spec=.6,emis=.4))
    return o
BUB=[(REV1-.1,1.37,-.55,.9,20),(REV2-.1,1.37,-.55,.9,20),(REV2+.2,1.92,-1.2,1.0,16),(REV2+.9,1.92,-1.2,1.0,16),(RUM+.1,.9,-1.3,.9,26),(RUM+.5,-.9,-1.3,.9,22)]
def bubbles(t):
    o=[]
    def one(x,y,z,k): o.append(I('ball',T(x,y,z)@Sc(k),col=(.72,.93,1),shade=(.80,.92,1),line=1.8,flags=HG,rim=.8,spec=.9,emis=.3))
    for k,(h,x,y,z,n) in enumerate(BUB):
        for i in range(n):
            r=RN[k+20,i];b=t-h-r[0]*.5
            if 0<b<1.6:
                yy=y+(r[1]-.5)*.4+(.9+1.1*r[2])*b
                if yy<-.03: one(x+(r[3]-.5)*.9+.05*math.sin(b*9+i),yy,z,.022+.045*r[4])
    if PULL+.3<t<BLAST:   # swallowed water: everything streams to the mouth
        for i in range(60):
            r=RN[40,i];b=(t*(.9+.5*r[0])+r[1])%1;w=io(seg(t,INH,INH+.3));an=r[2]*6.283;d=mix(7.5,.6,b) if w>.5 else 6;x=d*math.cos(an);y=-9.4+d*.8*math.sin(an)
            if w>.5 and y<-.3: one(x,y,1.9,.07+.12*r[3])
    return o
def opaq(t):
    a=.0
    for u,v in((REV1-.16,UP1+.10),(REV2-.16,UP2+.10),(DIVE+.10,BLAST+.75)): a=max(a,io(seg(t,u,u+(.18 if u<DIVE else .55)))*(1-io(seg(t,v,v+.18))))
    return 1-a
def cam(t0):
    t=t0;SH=(1.02,3.30,.88);RV=(1.30,3.65,-.95);PT=(.55,3.7,.85)
    K=[(0,SH),(DUNK1+.02,(1.05,3.2,.80)),(REV1+.04,RV),(UP1-.02,(1.38,3.45,-.95)),(UP1+.30,SH),(TENT-.02,SH),(TENT+.35,(1.05,4.1,1.05)),(DUNK2+.02,(1.08,3.95,1.0)),(REV2+.04,(1.34,3.9,-1.02)),(UP2-.02,(1.42,3.7,-1.02)),(UP2+.36,PT),(RUM,PT),(DIVE,(.50,3.6,.85)),(EYE-.12,(1.95,4.6,-4.0)),(EYE+.02,(2.15,4.3,-4.15)),(PULL,(2.15,4.0,-4.10)),(PULL+.42,(0,13.2,-5.2)),(BLAST-.02,(0,12.4,-5.0)),(BLAST+.60,(.10,5.4,0)),(LAND-.15,(1.02,3.5,.88)),(LAND+.05,(1.02,3.4,.88)),(TEND,SH)]
    x,lw,y=[keys(t,*[(a,(k[0],math.log(k[1]),k[2])[i]) for a,k in K]) for i in range(3)]
    if t>BLAST: g=fly(t,LAND,12.4)+.75;y=mix(y if t<14 else .88,mix(-5.0,g,io(seg(t,BLAST,BLAST+.42))),1-io(seg(t,LAND-.38,LAND+.02)))
    sh=np.zeros(2)
    for h,am,q in((REV1,16,9),(UP1+.1,8,10),(TENT,14,9),(TENT+.2,10,9),(REV2,16,9),(EYE,34,6),(PULL+.42,16,7),(GRIN,14,8),(BLAST,60,4),(LAND,26,8)):
        a=t-h
        if 0<a<1.4: sh+=am*math.exp(-a*q)*np.array([math.sin(a*83),math.cos(a*71)])
    r=7*win(t,RUM,DIVE+.8,.15)+10*win(t,INH+.5,BLAST,.2);sh+=r*np.array([math.sin(t*61),math.cos(t*53)]);return x,math.exp(lw),y,sh
FOV=.30;WC=[(0,(66,190,222)),(3,(34,140,196)),(7,(20,92,158)),(12,(14,52,112)),(18,(8,24,66))]
_g={}
def grid(W,H):
    if 'g' not in _g or _g['g'][0].shape!=(H,W): Y,X=np.mgrid[0:H,0:W].astype(np.float32);_g['g']=(X,Y)
    return _g['g']
def lut(y,tab): a=np.array([k for k,_ in tab],float);c=np.array([v for _,v in tab],float);return np.stack([np.interp(y,a,c[:,i]) for i in range(3)],-1).astype(np.float32)
CLD=[(-1.5,2.6,.62,.55),(2.4,3.3,.75,.5),(.2,5.6,.9,.6),(3.4,6.9,.8,.62),(-2.2,7.6,1.,.55),(1.4,9.3,.9,.6),(-1.6,11.1,1.1,.6),(2.5,12.4,1.,.55),(.0,14.2,1.2,.6)]
def back(t,x0,ww,y0,W,H,px):   # painted sky and sea behind everything. px = pixels per unit
    ys=y0-(np.arange(H)-H/2)/px;c=np.where((ys>=0)[:,None],lut(np.maximum(ys,0),[(0,(255,238,206)),(.7,(206,240,246)),(2.2,(120,212,250)),(5,(74,176,244)),(14,(38,108,214))]),lut(np.maximum(-ys,0),WC));im=np.repeat(c[:,None],W,1)
    P=lambda x,y,f:(int((W/2+(x-x0*f)*px)*16),int((H/2-(y-y0*mix(1,f,.5 if y0>2 else 0))*px)*16))
    if y0+H/2/px>0 and ww<9:
        for i,(x,w,h) in enumerate(((-2.1,1.5,.75),(-.6,1.2,.42),(1.0,1.6,.62),(2.9,1.8,.95))):   # far ice
            q=np.array([P(x+a*w,b*h,.35) for a,b in((-.5,0),(-.38,.45),(-.22,.55),(-.08,1),(.08,.86),(.2,.5),(.36,.42),(.5,0))],np.int32);cv2.fillPoly(im,[q],(226,240,250),cv2.LINE_AA,4);q=np.array([P(x+a*w,b*h,.35) for a,b in((.0,.93),(.08,.86),(.2,.5),(.36,.42),(.5,0),(.12,0))],np.int32);cv2.fillPoly(im,[q],(176,212,238),cv2.LINE_AA,4)
    for x,y,k,f in CLD:
        for dy,co in((-.07,(196,226,246)),(0,(255,255,255))):
            for a,b,r in((-.62,0,.26),(-.28,.14,.36),(.12,.20,.42),(.48,.06,.32),(.78,-.02,.20)): cv2.circle(im,P(x+a*k,y+b*k+dy,1.),int(r*k*px*16),co,-1,cv2.LINE_AA,4)
    return im
def under(im,t,x0,y0,W,H,px):   # light shafts
    X,Y=grid(W//4,H//4);wy=y0-(Y*4-H/2)/px;wx=x0+(X*4-W/2)/px;k=1. if px*13>W*1.2 else .35;u=(wx+wy*.32)*k;r=np.clip(np.sin(u*2.1+t*.35)+.6*np.sin(u*4.7-t*.5)-.55,0,1)*np.exp(np.minimum(wy,0)*.16)*(wy<0)*.30;r=cv2.GaussianBlur(cv2.resize(r,(W,H)),(0,0),W/160)[...,None];return im+(np.array([190,240,255],np.float32)-im)*r
def frame(t):
    _tn[0]=0;x,ww,y,sh=cam(t);W,H=s.GW,s.GH;D=ww*16/9/2/math.tan(FOV/2);f=s.cam_frame([x,y,0],D,0,0,FOV,46,t=0,ext=3.6,shake=(0,0),light=(-.42,.72,.62));f.R=1e-4;f.fogc[:]=(0,0,0);px=W/ww
    op=opaq(t);ins=[I('floe',T(),shade=IS,line=4.2,flags=HG&~NOSHADOW,rim=.3)]
    if op<.97 or t<0: ins+=giant(t)
    G,p=p_pen(t);ins+=penguin(G,p);fp=finpose(t)
    if t<TENT-.05 or t>=FINUP:
        if t<FINUP or t>=FINUP:
            if t>=ON or t<TENT: a=fp
            else: a=finpose(t) if t<TENT else None
            if t>=FINUP and t<ON: a=finpose(ON);a=(a[0],a[1]-2.6*(1-io(seg(t,FINUP,ON)))*0-.0,a[2],a[3])
            if a:
                if t>=FINUP: a=(FX+.42*1+wv(t-TEND,2.3,.03),mix(-2.75,-.10+wv(t-TEND,3.3,.05),eo(seg(t,FINUP,FINUP+.42))),wv(t-TEND,2.3,.10),.05*math.sin((t-TEND)*2.3))
                m=T(a[0],a[1]-.55,.50)@R(rotz(a[3]))@T(0,.55,0)@R(roty(a[2]));ins.append(I('fin',m,shade=(.66,.66,.86),line=4.6,flags=HN,rim=.25))
                if op<.97:
                    st=limb((m@V4(.0,.35,-.05))[:3],(T(a[0],a[1],.46)@V4(0,-1.72,0))[:3],.040,(.80,.56,.32),(.7,.6,.7));ins.append(st);ins.append(I('bar',m@T(0,.02,-.09)@R(rotz(.5))@T(0,-.02,0)@Sc(.20,.12,.02),col=(1,.93,.55),shade=(.9,.8,.7),line=2,flags=HG,rim=0))
                    G2,q=p_tur(t if t<TENT else t);ins+=turtle(G2,q,1,t)
    if TENT-.05<=t<LO+.2: G3,q,ar=p_oct(t);ins+=octo(G3,q,ar)
    if SAFE-.2<t<LT+.15:
        G2,q=p_tur(t);ins+=turtle(G2,q,1,t)
        if t<BLAST: ins.append(I('fin',G2@R(roty(q['yaw'])@rotz(q['hr']))@T(.0,.80,.02)@Sc(.30),shade=(.66,.66,.86),line=3.4,flags=HN,rim=.2))
    ins+=spray(t)+(bubbles(t) if op<.97 else [])
    im,he=s.render(f,ins);sky,_=s.render(f,[]);a=he.astype(np.float32)[...,None]/255;fg=im.astype(np.float32)-sky*(1-a)   # premultiplied
    X,Y=grid(W,H);bg=back(t,x,ww,y,W,H,px);wy=y-(Y[:,0]-H/2)/px
    sx=np.arange(W);wxs=x+(sx-W/2)/px;amp=min(1,ww/6);wl=(.045*np.sin(wxs*3.1+t*2.2*pi/1.0*.5)+.028*np.sin(wxs*6.7-t*3.7))+(.05*np.sin(wxs*19+t*37)*win(t,RUM,DIVE+.5,.2));wl=wl if t<ON else wl*1.
    if t>=ON or t<.5:   # the sea has to meet itself at the seam
        q=lambda z:.045*np.sin(wxs*3.1+z*2.2*pi*.5)+.028*np.sin(wxs*6.7-z*3.7);wl=q(t) if t<.5 else q(t)*(1-seg(t,ON,TEND-.05))+q(t-TEND)*seg(t,ON,TEND-.05)
    Yl=(H/2-(wl-y)*px).astype(np.float32);d=Y-Yl[None];below=np.clip(d+.5,0,1)[...,None]
    if y-H/2/px<.2:
        bg=under(bg,t,x,y,W,H,px);dep=np.maximum(-wy,0);tint=(np.clip(.07+.030*dep,0,.44))[:,None,None].astype(np.float32);col=lut(dep,WC)[:,None];fg=fg*(1-tint*below)+col*tint*below*a
    out=fg+bg*(1-a)
    if y-H/2/px<.2:
        dd=np.maximum(d,0)/px;sf=lut(np.linspace(0,4,256),[(0,(58,176,222)),(.5,(34,138,204)),(1.6,(22,98,172)),(4,(16,66,136))])[np.minimum(dd/4*255,255).astype(int)]
        if op>.02:
            for k in range(26):   # glints
                r=RN[50,k];gx=((r[0]*7+t*(.12+.2*r[1])*(1 if k%2 else -1)*0+.10*math.sin(t*pi/2+k))%7)-3+0;gy=-.22-2.6*r[2]**1.4;wd=(.10+.30*r[3])*(1+.25*math.sin(t*pi*5/8+k*2));cx=int((W/2+(gx-x+.5)*px)*16);cy=int((H/2-(gy-y)*px)*16)
                if -W*16<cx<2*W*16 and -H*16<cy<2*H*16: cv2.ellipse(sf,(cx,cy),(int(wd*px*16),int(.020*px*16)),0,0,360,(104,206,236) if k%3 else (180,236,248),-1,cv2.LINE_AA,4)
        w=below*op;out=out*(1-w)+sf*w;fo=np.clip(1-np.abs(d-px*.018)/(px*.030),0,1)[...,None]**.6;out=out*(1-fo)+255*fo;fo=(np.clip(1-np.abs(d-px*.095)/(px*.016),0,1)*(np.sin(X*7./px+t*1.1+x*7)>.1)*.6)[...,None];out=out*(1-fo)+np.array([214,246,252],np.float32)*fo
    im=np.clip(out,0,255).astype(np.uint8)
    if abs(sh).sum()>.2: im=cv2.warpAffine(im,np.float32([[1.03,0,-.015*W+sh[0]*W/1080],[0,1.03,-.015*H+sh[1]*W/1080]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    return im,he
V4=lambda *a:np.r_[np.array(a,float),1.]
_c={}
def text(tx,sz,co):
    if (tx,sz,co) not in _c:
        im=Image.new('RGBA',(1300,520),(0,0,0,0));ImageDraw.Draw(im).multiline_text((650,260),tx,font=ImageFont.truetype(md.FONT,sz),anchor='mm',align='center',spacing=4,fill=co,stroke_width=sz//7,stroke_fill=(34,30,74,255));_c[tx,sz,co]=np.asarray(im).astype(np.float32)
    return _c[tx,sz,co]
Wt=(255,255,255);Yl_=(255,218,60);Rd=(255,92,84)
TXT=[(-9,REV1-.10,'SHARK?',205,Wt,.125,-3),(REV1+.10,UP1+.02,'NOPE.',215,Yl_,.115,4),(TENT+.12,REV2-.10,'KRAKEN?',160,Wt,.105,3),(REV2+.42,UP2+.02,"CAN'T SWIM.",128,Yl_,.112,-4),(SAFE+.05,RUM+.02,'ALL SAFE!',146,Yl_,.115,3),(INH+.05,INH+.46,'AH...',190,Wt,.105,-3),(INH+.52,BLAST-.03,'AAAH...',180,Wt,.105,3),(BLAST+.04,BLAST+1.15,'CHOO!',235,Yl_,.125,-5),(ON,TEND+9,'SHARK?',205,Wt,.125,-3)]
def final(t):
    im,he=frame(t);H,W=im.shape[:2];x0,w0,y0,_=cam(t-.012);x1,w1,y1,_=cam(t+.012)
    vy=(y1-y0)/.024/w0*W/30*.45;vx=(x1-x0)/.024/w0*W/30*.45;vz=(w1-w0)/.024/w0/30
    if t>.05 and max(abs(vx),abs(vy))>W*.012:   # camera blur, on the background more than on the cast
        n=int(min(max(abs(vx),abs(vy)),W*.10))|1;K=np.zeros((n,n),np.float32);m=max(abs(vx),abs(vy));cv2.line(K,(int(n/2-vx/m*n/2),int(n/2-vy/m*n/2)),(int(n/2+vx/m*n/2),int(n/2+vy/m*n/2)),1);K/=K.sum();b=cv2.filter2D(im,-1,K);a=he[...,None]/255.*(.75 if t<BLAST else .85);im=(im*a+b*(1-a)).astype(np.uint8)
    if vz>.05:
        acc=im.astype(np.float32)
        for i in range(1,6): k=1+min(vz,.4)*.05*i;acc+=cv2.warpAffine(im,np.float32([[k,0,W/2*(1-k)],[0,k,H*.35*(1-k)]]),(W,H),borderMode=cv2.BORDER_REPLICATE)
        im=(acc/6).astype(np.uint8)
    ln=0.;z=1.
    for h,am in((REV1,.04),(TENT,.05),(REV2,.04),(EYE,.09),(BLAST,.08),(LAND,.05)):
        a=t-h
        if 0<=a<.5: z=max(z,1+am*math.exp(-a*11));ln=max(ln,(.9 if h in(EYE,BLAST) else 0)*(1-a/.40))
    for h in(EYE,BLAST):
        if -.001<=t-h<.05: im=cv2.addWeighted(im,.55,np.full_like(im,255),.45,0)
    if BLAST+.3<t<LAND-.3: ln=max(ln,.35)
    if z>1.002: im=cv2.warpAffine(im,np.float32([[z,0,W*.5*(1-z)],[0,z,H*.5*(1-z)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    if ln>.03:
        rg=np.random.default_rng(int(t*15));ov=np.zeros((H,W),np.uint8);c=np.array([W*.5,H*.5]);r0=W*(.56+.35*(1-ln))
        for i in range(44):
            an=(i+rg.random()*.8)/44*2*pi;d=np.array([math.cos(an),math.sin(an)*1.45]);n=np.array([-d[1],d[0]]);wd=W*rg.uniform(.005,.016);r1=r0*rg.uniform(.95,1.3);cv2.fillConvexPoly(ov,np.int32([(c+d*r1)*16,(c+d*W*2+n*wd)*16,(c+d*W*2-n*wd)*16]),255,cv2.LINE_AA,4)
        A=(ov[...,None]/255.)*min(1,ln*1.3)*.7;im=(im*(1-A)+255*A).astype(np.uint8)
    if 'v' not in _c or _c['v'].shape[0]!=H: Y,X=np.mgrid[0:H,0:W];_c['v']=(1-.12*np.clip(np.hypot((X/W-.5)*1.1,Y/H-.5)/.72,0,1)**2.6)[...,None].astype(np.float32)
    im=(im*_c['v']).astype(np.uint8);sm=cv2.resize(im,(W//4,H//4),interpolation=cv2.INTER_AREA);b=cv2.GaussianBlur(cv2.subtract(sm,(232,232,232,0)),(0,0),W/108);im=cv2.add(im,cv2.resize(cv2.convertScaleAbs(b,alpha=.4),(W,H)))
    for a,b,tx,sz,co,yy,rot in TXT:
        if a<=t<b:
            q=1 if a<0 else seg(t,a,a+.2);k=(.4+.6*eo(q)+.12*math.sin(pi*q))*W/1080
            if tx[0]=='A' and tx[-1]=='.': k*=1+.12*seg(t,a,b);rot+=2*math.sin(t*50)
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
