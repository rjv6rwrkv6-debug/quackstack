"""Every scream doubles his speed: a snail runs from a very big mouth, breaks the sound barrier, gets away - and the planet is small, so he hits it from behind.
It was screaming because it is running too. It flees once round the planet, and that brings it up behind him: the first frame."""
import sys,math,subprocess,numpy as np,cv2,ctypes as ct
import models as md
import scene as s
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,norm
from PIL import Image,ImageDraw,ImageFont
FPS=30;pi=math.pi;V3=lambda *a:np.array(a,float);H_=NOFOG|HERO;C_=H_|CAST;FL=H_|NOINK|FLAT|NOSHADOW;RW=md.RW
c01=lambda x:min(1.,max(0.,x));seg=lambda t,a,b:c01((t-a)/(b-a));io=lambda x:x*x*(3-2*x);eo=lambda x:1-(1-x)**3;ei=lambda x:x**3;mix=lambda a,b,u:a+(b-a)*u
osc=lambda a,w=24,d=8:0. if a<=0 else math.exp(-a*d)*math.sin(a*w)
def keys(t,*k):
    if t<=k[0][0]: return np.asarray(k[0][1],float)
    for (a,x),(b,y) in zip(k,k[1:]):
        if t<=b: return np.asarray(x,float)+(np.asarray(y,float)-np.asarray(x,float))*io((t-a)/(b-a))
    return np.asarray(k[-1][1],float)
# ---------------- the clock ----------------
S1,S2,S3,S4,S5,S6,BOOM=.55,1.20,2.02,2.62,3.22,3.74,4.30;SCR=[S1,S2,S3,S4,S5,S6]
CB,CC,CD,CE=1.72,2.92,4.32,4.86;BACK,NOB,CF=5.10,5.62,6.02          # side; face; boom from the side; quiet; he looks back; nobody; over his shell
SEE,TURN,HIT,CG,WIDE=6.38,6.86,7.34,7.40,8.02;PUFF=9.72;HOME=10.24;PHEW=10.62;SHADE=11.06;S0=11.62;TEND=12.0;NF=360
OM=[(0,.55),(S1,.55),(S1+.06,.8),(S2,.8),(S2+.06,1.15),(S3,1.15),(S3+.06,1.6),(S4,1.6),(S4+.06,2.1),(S5,2.1),(S5+.06,2.8),(S6,2.8),(S6+.06,3.7),(BOOM,3.7),(BOOM+.05,5.2),(HIT,5.2),(HIT+.05,2.2),(WIDE,2.7),(PUFF,2.7),(HOME,.8),(PHEW,.42),(SHADE,.38),(S0,.45),(TEND,.55)]
_g=np.arange(int(TEND*600)+1)/600.;_o=np.interp(_g,*zip(*OM));_p=np.concatenate([[0],np.cumsum((_o[1:]+_o[:-1])/2)/600]);_k=round(_p[-1]/(2*pi))*2*pi/_p[-1];_p=_p*_k
phi=lambda t:float(np.interp(t%TEND,_g,_p));om=lambda t:float(np.interp(t%TEND,_g,_o))
KM=[10,20,40,80,160,320,640,1280]
def speed(t):
    if t<PUFF: return KM[sum(t>=h for h in SCR+[BOOM])]
    return KM[max(0,7-int(seg(t,PUFF,HOME+.25)*7.999))]
# ---------------- helpers ----------------
_tn=[0]
def tube(P,r,col,**f):
    i=_tn[0]%md.NT;_tn[0]+=1;v,t=md.tubemesh(P,r,col);s.L.set_mesh(md.ID['tube%d'%i],len(v),v.ctypes.data_as(ct.c_void_p),len(t),t.ctypes.data_as(ct.c_void_p));return I('tube%d'%i,T(),**f)
def bez(a,b,c,n=22): u=np.linspace(0,1,n)[:,None];return a*(1-u)**2+2*b*u*(1-u)+c*u*u
ap=lambda M,p:(M@np.r_[p,1.])[:3]
_w=[RW]   # the radius in use: 13 close up, a toy planet in the wide shot
def on(th,x=0,h=0): return T(0,-_w[0],0)@R(rotx(th))@R(rotz(-x/_w[0]))@T(0,_w[0]+h,0)   # th: angle ahead of the snail
turnall=lambda a:T(0,-_w[0],0)@R(rotx(a))@T(0,_w[0],0)
def eye(e,r,gx=0,gy=0,ps=1.,lid=0,lidr=0,lc=(1,1,1),ls=(.8,.6,.7),line=3.2,blink=0,low=0):
    if blink: return [I('ball',e@Sc(r,r*1.10,r*.60),lc,ls,line,H_|NOSHADOW,rim=0)]+[I('blob',e@T(k*r*.15,-r*.25*(1-(k/5)**2),r*.62)@Sc(r*.13,r*.10,r*.10),(.16,.07,.14),(1,1,1),0,FL) for k in range(-5,6)]
    g=e@T(gx*r*.42,gy*r*.42,r*.40)@R(roty(gx*.35)@rotx(-gy*.35));o=[I('ball',e@Sc(r,r*1.10,r*.60),shade=(.84,.84,.97),line=line,flags=H_|NOSHADOW,rim=0)]
    o+=[I('ball',g@Sc(.52*r*ps,.62*r*ps,.27*r),(.10,.06,.15),(1,1,1),0,FL),I('ball',g@T(-.17*r*ps,.25*r*ps,.25*r)@Sc(.19*r*ps,.21*r*ps,.06*r),line=0,flags=FL),I('ball',g@T(.19*r*ps,-.24*r*ps,.24*r)@Sc(.09*r*ps,.09*r*ps,.05*r),line=0,flags=FL)]
    if lid>0: o.append(I('lid',e@R(rotz(lidr))@T(0,r*1.12*(1-1.5*lid),0)@Sc(r*1.07,r*1.36,r*.74),lc,ls,line*.8,H_|NOSHADOW,rim=0))
    if low>0: o.append(I('lid',e@R(rotz(pi))@T(0,r*1.12*(1-1.5*low),0)@Sc(r*1.05,r*1.36,r*.72),lc,ls,line*.8,H_|NOSHADOW,rim=0))
    return o
P0=dict(t=0,yaw=0,lean=0,sq=1,sz=1,by=0,hy=0,hx=0,hz=0,m='sopen',sweep=0,gx=0,gy=0,ps=1,es=1,lid=0,lidr=0,blink=0,sw=0,line=1.,red=0,wob=0,up=1.,ey=None,tong=0,spark=0)
def snail(G,q):
    p={**P0,**q};sq=p['sq'];x=1/math.sqrt(sq);t=p['t'];ln=p['line'];k=p['red'];co=(1,1-.35*k,1-.45*k);f=dict(shade=(.86,.64,.72),line=4.4*ln,flags=C_,rim=.4);sc=abs(np.linalg.det(G[:3,:3]))**(1/3)
    r=G@T(0,p['by'],0)@R(roty(p['yaw']))@R(rotx(p['lean']))@Sc(x,sq,x*p['sz']);o=[I('sfoot',r,co,**f)]
    o.append(I('shell',r@T(0,.72+.02*math.sin(t*40),-.36)@R(rotx(-.10+.04*math.sin(t*33)))@Sc(1.0),shade=(.70,.50,.74),line=4.6*ln,flags=C_,rim=.45,spec=.5))
    hc=V3(0,1.02*p['up'],.72);o.append(tube(np.array([ap(r,q_) for q_ in bez(V3(0,.18,.30),V3(0,.45,.72),hc-V3(0,.10,.06),16)]),np.linspace(.27,.25,16)*sc,np.array([255,238,196.])*np.array(co),**f))
    hd=T(*ap(r,hc))@R(r[:3,:3]/sc)@R(roty(p['hy'])@rotx(p['hx'])@rotz(p['hz']))@Sc(sc);o.append(I('shead',hd,co,**f));o.append(I(p['m'],hd,line=0,flags=FL,rim=0))
    if p['tong']: o.append(I('blob',hd@T(.07,-.24-.03*math.sin(t*20),.42)@R(rotx(.35))@Sc(.075,.14*p['tong'],.045),(1,.42,.52),(.86,.6,.7),2.6*ln,H_|NOSHADOW,rim=0))
    for g in(-1,1):
        w=p['sweep'];a=.10*math.sin(t*37+g)*w+.05*math.sin(t*9+g);b=ap(hd,V3(g*.17,.24,.02));L=.60;d=norm(V3(g*(.34+a),math.cos(w*1.15),-math.sin(w*1.15)+.10));e=b+hd[:3,:3]@(d*L);c=b+hd[:3,:3]@V3(g*.03,L*.55,.03)
        o.append(tube(bez(b,c,e,14),np.linspace(.085,.065,14)*sc,np.array([255,238,196.])*np.array(co),**{**f,'line':3.4*ln}))
        rot=hd[:3,:3]/sc@roty(g*.12);rot=rot if p['ey'] is None else roty(p['ey'][g>0]);o+=eye(T(*e)@R(rot)@Sc(sc),.215*p['es'],p['gx'],p['gy'],p['ps'],p['lid'],g*p['lidr'],(1*co[0],.90*co[1],.72*co[2]),(.86,.64,.72),3.4*ln,p['blink'])
    if p['sw']>0:
        for i,(X,Y) in enumerate(((-.50,.30),(.52,.26),(-.56,.02),(.56,.0))): u=(p['sw']*1.7+i*.37)%1;o.append(I('ball',hd@T(X*(1+.4*u),Y+.12*u-.35*u*u,.12-.5*u*p['sweep'])@Sc(.034,.052,.030),(.55,.86,1),(.8,.9,1),2.4*ln,H_|NOSHADOW,rim=0,spec=.5))
    if p['spark']:
        g=np.random.default_rng(int(t*30))
        for i in range(12): u=g.random();o.append(I('blob',r@T(g.uniform(-.45,.45),.04+.55*u*g.random(),-1.0-1.7*u)@Sc(.055*(1-u*.7)*p['spark']),((1,.95,.5),(1,.7,.2))[i%2],(1,1,1),0,FL))
    return o
def big(G,q):
    p={**dict(t=0,o=0,by=0,yaw=0,lean=0,tilt=0,sq=1,run=0,arms=1,wave=1,gx=0,gy=0,ps=1,es=1,lid=0,lidr=0,blink=0,sw=0,line=1.,pant=0,hands=None,feet=1),**q};t=p['t'];ln=p['line'];o_=c01(p['o']);i=int(round(o_*(md.NL-1)));oo=i/(md.NL-1.);sq=p['sq'];x=1/math.sqrt(sq);f=dict(shade=(.56,.44,.82),line=5.2*ln,flags=C_,rim=.4);sc=abs(np.linalg.det(G[:3,:3]))**(1/3)
    B=G@R(roty(p['yaw']));r=B@T(0,p['by']+.25,0)@R(rotx(p['lean'])@rotz(p['tilt']))@Sc(x,sq,x);o=[I('big%d'%i,r,**f)];cy,a,b=md.mouthp(oo);iv=dict(shade=(.86,.74,.84),line=3.8*ln,flags=H_|NOSHADOW,rim=.2)
    if oo>.2: o.append(I('uvula',r@T(0,cy+b*.62,.25)@R(rotz(.35*math.sin(t*46)*oo))@Sc(.9*oo+.2),shade=(.76,.4,.6),line=3*ln,flags=H_|NOSHADOW,rim=0)); 
    o.append(I('tongue',r@T(0,cy-b*.80,1.05)@R(rotx(-.12+.08*math.sin(t*40)*oo))@Sc(1,.6+.6*oo,1),shade=(.80,.5,.66),line=3*ln,flags=H_|NOSHADOW,rim=0,spec=.3))
    for X,Y,Z,up,h in md.TOOTH[i]: k=.42+.58*min(1,oo*1.6);o.append(I('tooth',r@T(X,Y,Z)@R(rotz(pi if up>0 else 0))@Sc(1,h*k*.95,1),**iv))
    for g in(-1,1):
        e=r@T(g*.82,5.58+1.0*oo,.78)@R(roty(g*.14)@rotx(-.04));o+=eye(e,.62*p['es'],p['gx'],p['gy'],p['ps'],p['lid'],g*p['lidr'],(.44,.243,.84),(.56,.44,.82),4.4*ln,p['blink'])
        # legs and big flat feet
        ph=p['run']*2*pi+(pi if g>0 else 0);fz=.95*math.sin(ph) if p['run'] else 0;fy=.75*max(0,math.cos(ph)) if p['run'] else 0;ft=V3(g*.98,fy+(p['by'] if not p['feet'] else 0),fz);ank=ap(B,ft+V3(0,.35,-.1));hip=ap(r,V3(g*.95,1.35,0))
        o.append(tube(bez(hip,(hip+ank)/2+B[:3,:3]@V3(g*.1,0,.35),ank),np.linspace(.62,.42,22)*sc,md.VI,**f));o.append(I('bfoot',B@T(*ft)@R(roty(g*.2)@rotx(-.5*min(1,fy)))@Sc(1.05),**{**f,'line':4.4*ln}))
        sh=ap(r,V3(g*1.45,3.30,-.05));w=p['wave'];up=V3(g*(3.0+.25*math.sin(t*31+g)*w),5.5+.5*oo+.45*math.sin(t*27+g*1.7)*w,1.0);dn=V3(g*2.5,1.7,.7) if p['hands'] is None else V3(*p['hands'])*V3(g,1,1);h=ap(r,mix(dn,up,p['arms']))
        o.append(tube(bez(sh,(sh+h)/2+r[:3,:3]@V3(g*.75,-.55,-.1),h),np.linspace(.46,.30,22)*sc,md.VI,**f));o.append(I('bhand',T(*h)@R(r[:3,:3]/sc)@R(rotz(-g*(.15+.3*math.sin(t*29+g)*w))@rotx(.25))@Sc(g*1.15*sc,1.15*sc,1.15*sc),**{**f,'line':4.4*ln}))
    for k,(y,z,q_) in enumerate(((5.55+.8*oo,-1.05,.95),(4.55+.4*oo,-1.62,1.15),(3.35,-1.84,1.2),(2.2,-1.76,1.0))): o.append(I('spike',r@T(0,y,z)@R(rotx(-1.05-.22*k))@Sc(q_),shade=(.60,.66,.62),line=4*ln,flags=C_,rim=.3))
    tl=[ap(r,V3(.22*math.sin(t*12+u*3)*u,1.35+.9*u*u,-1.55-1.35*u)) for u in np.linspace(0,1,16)];o.append(tube(np.array(tl),np.linspace(.42,.08,16)*sc,md.VI,**f))
    if p['sw']>0:
        for j,(X,Y) in enumerate(((-1.7,6.4),(1.75,6.3),(-2.1,5.3),(2.1,5.2),(0,7.3))): u=(p['sw']*1.6+j*.37)%1;o.append(I('ball',r@T(X*(1+.35*u),Y+oo+.5*u-1.5*u*u,.6)@Sc(.15,.25,.14),(.55,.86,1),(.8,.9,1),3.2*ln,H_|NOSHADOW,rim=0,spec=.5))
    return o
def world(t,ga=0.,lim=9.,lv=None,props=1):
    w=om(t) if lv is None else lv;q=0 if w<1.0 else 1 if w<2. else 2 if w<4.5 else 3;a=phi(t);o=[I('pl%d'%q,T(0,-RW,0)@R(rotx(-a))@Sc(RW),shade=(.50,.48,.80),line=5,flags=H_,rim=.15)]
    if props:
        for m,th,x,k,ry in md.PROPS:
            d=(th-a+ga+pi)%(2*pi)-pi-ga
            if abs((d+ga+pi)%(2*pi)-pi)<lim: o.append(I(m,on(d,x)@R(roty(ry))@Sc(k),shade=(.64,.52,.80),line=3.6,flags=H_,rim=.25))
    return o
def spin(A,o): G=turnall(A);return [(lambda a:(a.__setitem__('m',(G@np.vstack([a['m'].reshape(3,4),[0,0,0,1]]))[:3].ravel()),a)[1])(q.copy()) for q in o]
def fire(t,L,k=1.,r=.40):   # blue fire behind the shell, along the curve of the planet
    o=[];n=30
    for i in range(1,n):
        u=i/n;z=-.75-L*u;j=r*.35*u;c=ap(on(z/RW,j*math.sin(i*2.1+t*50)*1.4,.72+j*math.cos(i*1.7+t*43)),V3(0,0,0));co=np.array([1,1,.92])*(1-min(1,u*2.2))+np.array([.10,.52,1.])*min(1,u*2.2);o.append(I('blob',T(*c)@Sc(k*r*(1-u)**.75+.01),tuple(co),(1,1,1),0,FL))
    return o
def dust(c,a,n=7,k=1.,seed=1,up=.6,life=.55,back=0):
    o=[]
    if 0<=a<life:
        g=np.random.default_rng(seed)
        for i in range(n): d=g.uniform(-1,1);z=g.uniform(-1,1);u=a/life;S_=k*.30*math.sin(pi*min(1,u*.8+.2))**.8*g.uniform(.6,1.1);o.append(I('puff',T(c[0]+d*k*eo(u)*1.5,c[1]+k*(.1+up*eo(u)*g.uniform(.3,1)),c[2]+z*k*eo(u)-back*a)@Sc(max(.01,S_)),(1.,.92,.84),(.84,.72,.86),2.8,H_|NOSHADOW,rim=0))
    return o
def camera(e,g,fov,sh=(0,0),ext=9.,roll=0,light=(-.45,.80,.50)):
    e=np.asarray(e,float);g=np.asarray(g,float);d=np.linalg.norm(e-g);v=(e-g)/d;f=s.cam_frame(list(g),d,math.asin(v[1]),math.atan2(v[0],v[2]),fov,46,ext=ext,light=light,shake=sh,roll=roll);f.R=1e-4;return f
def proj(f,P): q=np.array(P)-np.array(f.cam[:]);z=q@np.array(f.f[:]);return np.array([f.cx+f.focal*(q@np.array(f.r[:]))/z,f.cy-f.focal*(q@np.array(f.u[:]))/z]),f.focal/z
def shk(t,*L):
    v=np.zeros(2)
    for h,a,d in L:
        if 0<=t-h<1.2: v+=a*math.exp(-(t-h)*d)*np.array([math.sin((t-h)*83+1),math.cos((t-h)*71)])
    return v
# ---------------- how wide the mouth is: a scream at every number ----------------
def openm(t):
    v=1-io(seg(t,.20,.36)) if t<.45 else 0
    for h in SCR: v=max(v,io(seg(t,h-.12,h-.01))*(1-io(seg(t,h+.24,h+.40))))
    return max(v,.12)
def boost(t):  # 0..1 just after each doubling
    return max([math.exp(-(t-h)*7) for h in SCR+[BOOM] if t>=h],default=0.)
def chased(t,**k):
    b=boost(t);w=[0.20,.32,.44,.55,.66,.76,.84,.9][KM.index(speed(t))];return {**dict(t=t,m='sopen',sweep=w+.12*b,ps=.48,es=1.18+.1*b,gx=.25*math.sin(t*3),gy=.35,sz=1+.25*b,sq=1-.10*b,by=.03*abs(math.sin(t*22)),lean=-.10*b,sw=t+.1,hz=.05*math.sin(t*31)),**k}
def after(t,rel,**k):   # it: arms in the air, eyes everywhere but on the snail
    r=t*2.0;o_=openm(t);return big(on(rel),{**dict(t=t,o=o_,run=r if r else 1e-6,by=.35*abs(math.sin(r*2*pi)),lean=.34-.10*o_,tilt=.06*math.sin(r*2*pi),arms=1,gx=.55,gy=.50,ps=.42,es=1.10+.12*o_,sw=t+.3,sq=1+.05*o_),**k})
EA,GA,FA=V3(1.10,.55,4.40),V3(.0,3.02,-1.1),math.radians(69)
def relA(t): return keys(t,(0,-.262),(S1,-.245),(S1+.25,-.285),(S2,-.248),(S2+.25,-.30),(S3,-.25),(S3+.2,-.30),(S4,-.262),(S4+.2,-.33),(S5,-.29),(S5+.25,-.40),(S6,-.42),(S6+.3,-.72),(BOOM,-1.0))
def shotA(t):
    o=world(t)+snail(on(0),chased(t))+after(t,float(relA(t)));e=EA+V3(-.15,0,-.35)*io(seg(t,0,CB));f=camera(e,GA,FA,shk(t,(-.1,30,5),(S1,46,7),(S2,56,7)),roll=.05*math.sin(t*2*pi/TEND*4));return o,f,dict(c=proj(f,V3(0,3.6,-3))[0])
def shotB(t):
    o=world(t)+snail(on(.02*math.sin(t*9)),chased(t,spark=1.,m='sgrit' if t>S4 else 'sopen'))+after(t,float(relA(t)))+(fire(t,1.4*boost(t)+.2) if t>S3 else [])
    f=camera(V3(-5.3,1.0,5.0)+V3(.3,0,.5)*seg(t,CB,CC),V3(-.1,3.0,-1.15),math.radians(70),shk(t,(S3,56,7),(S4,66,7)),roll=-.10);return o,f,dict(c=proj(f,V3(0,3.6,-3))[0])
def shotC(t):
    q=seg(t,S5,BOOM);o=world(t)+snail(on(0),chased(t,spark=1.2,m='sgrit' if t>S6 else 'sopen',hz=.10*math.sin(t*47)*q,red=.8*q,hx=-.1*q))+fire(t,1.2+2.2*boost(t)+q)+after(t,float(relA(t)))
    e=keys(t,(CC,V3(-1.25,.72,3.9)),(S6,V3(-1.05,.75,3.3)),(BOOM,V3(-.8,.85,2.7)));f=camera(e,V3(-.05,1.75,.35),math.radians(72),shk(t,(S5,60,7),(S6,70,6))+10*q*np.array([math.sin(t*93),math.cos(t*81)]),roll=.09);return o,f,dict(c=proj(f,V3(0,1.6,-3))[0],line=.5+.4*q)
def shotD(t):   # the sound barrier, from the side
    a=t-CD;o=world(t,lv=9,props=0)+snail(on(0),chased(t,m='sgrit',sz=1.7,sq=.74,sweep=1.35,red=.7))+fire(t,8.,1.35)
    f=camera(V3(-6.3+.6*a,1.5,2.4),V3(0,1.35,-.35-.9*a),math.radians(64),shk(t,(CD,110,6)),roll=-.07);return o,f,dict(c=proj(f,V3(0,1,-1))[0],ring=(a,V3(0,1.0,.9)),fx=[(CD,V3(0,1,-1.6),1.7)],line=.9)
def shotE(t):   # quiet. He looks back: nobody
    lb=io(seg(t,BACK,BACK+.13))*(1-io(seg(t,NOB-.02,NOB+.10)));hp=io(seg(t,NOB,NOB+.12))
    o=world(t,lv=9,props=0)+snail(on(0),dict(t=t,m='ssmile' if hp>.5 else 'so',sweep=.60-.35*hp-.35*lb,hy=-1.45*lb,sw=0,es=1.15,ps=.6+.25*hp,gy=.1,sz=1.12,sq=1-.03*math.sin(t*20),hz=.10*hp,blink=int(hp>.6 and t<CF-.05),hx=-.12*hp))+fire(t,3.6,.9)
    f=camera(V3(.95,1.05,3.55-.3*io(seg(t,CE,CF))),V3(.0,1.25,-.5),math.radians(57),2*np.array([math.sin(t*90),math.cos(t*80)]),roll=.02);return o,f,dict(c=(s.GW*.5,s.GH*.45),calm=1)
def relF(t): return keys(t,(CF,1.55),(SEE,.92),(TURN,.48),(HIT,.235))
def shotF(t):   # over his shell: somebody stands there, out of breath
    tr=io(seg(t,TURN,TURN+.20));pn=math.sin(t*17);see=io(seg(t,SEE,SEE+.10));sc=io(seg(t,HIT-.10,HIT))
    o=world(t,lv=9 if t<TURN-.2 else 3,props=0)+snail(on(0),dict(t=t,m='so',sweep=.55-.45*see,es=1.1+.3*see,ps=1-.5*see,gy=.5*see,sz=1.12,sq=1+.08*osc(t-SEE,28,7)))+fire(t,1.3,.62)
    o+=big(on(float(relF(t))),dict(t=t,o=mix(.12+.10*max(0,pn)*(1-tr),1,sc),yaw=mix(0,pi-.02,tr) if t>=TURN else 0,lean=mix(.32+.04*pn,-.15,tr),sq=1+.035*pn*(1-tr)+.08*sc,arms=sc,wave=sc,hands=(1.35,1.35,1.35) if tr<.5 else (2.5,1.7,.7),gx=0,gy=-.75,ps=mix(.9,.34,seg(t,TURN+.16,TURN+.28)),es=mix(1,1.28,seg(t,TURN+.16,TURN+.28)),lid=.30*(1-tr),sw=t))
    e=keys(t,(CF,V3(1.0,2.25,-4.4)),(TURN,V3(.8,2.0,-4.1)),(HIT,V3(.65,1.7,-3.9)));f=camera(e,keys(t,(CF,V3(0,1.5,3)),(TURN,V3(0,2.6,3)),(HIT,V3(0,3.2,3))),math.radians(62),(0,0) if t<HIT else shk(t,(HIT,120,5)),light=(-.75,.75,-.12));return o,f,dict(c=proj(f,V3(0,3.5,5))[0],calm=1,fx=[(HIT,V3(0,2.0,1.6),2.2)],line=0 if t<HIT-.1 else .8)
def shotG(t):   # and THAT is why it screams
    a=t-CG;y=2.5*math.sin(pi*seg(t,CG-.05,WIDE+.05))**.9;rel=.30+.10*a
    o=world(t,lv=2.5)+snail(on(0),dict(t=t,m='sopen',sweep=.3,es=1.3,ps=.4,sw=t,sz=1-.25*math.exp(-a*9)))+fire(t,1.5)+big(on(rel),dict(t=t,o=1,by=y,feet=0,run=t*3.2,arms=1,gx=.55,gy=.5,ps=.34,es=1.28,lean=.42,sw=t+.3,sq=1+.12*math.exp(-a*6)))+dust(ap(on(rel),V3(0,.3,0)),a,14,2.2,4)
    f=camera(V3(2.6,.7,15.5),V3(.35,5.1,3.0),math.radians(68),shk(t,(CG,110,5)),roll=.08);return o,f,dict(c=proj(f,ap(on(rel),V3(0,3.6+y,1)))[0],line=.9)
# ---------------- once round ----------------
rho=lambda t:-(2*pi)*0+2*pi*mix(seg(t,WIDE,HOME)**.92,eo(seg(t,WIDE,HOME)),.45)
relW=lambda t:keys(t,(WIDE,.40),(WIDE+.5,1.15),(PUFF,4.55),(HOME,5.05))
RS=3.5
def shotW(t):   # a toy planet that stands still, both of them run round it
    _w[0]=RS;ro=rho(t);gone=seg(t,PUFF,PUFF+.22);ln=.62
    o=[I('pl0',T(0,-RS,0)@R(rotx(.9))@Sc(RS),shade=(.50,.48,.80),line=6,flags=H_,rim=.25)]
    for i in range(9): m,_,_,kk,ry=md.PROPS[i];o.append(I(m,on(2*pi*i/9+.2,(2.9,3.3,3.0)[i%3])@R(roty(ry))@Sc(kk*.7),shade=(.64,.52,.80),line=2.8,flags=H_,rim=.25))
    k=1.75;sn=snail(on(0)@Sc(k),dict(t=t,m='sopen' if t<PUFF+.1 else 'so',sweep=.8*(1-gone),es=1.3,ps=.5,sw=t,line=ln,yaw=-.35,hy=-.45))+(fire(t,6.*(1-gone)+.3,1.5*(1-gone)+.05,.62) if gone<1 else [])
    for i in range(3):
        u=t-PUFF-.10*i
        if u>0: sn+=dust(V3(0,1.2,-1.2),u,4,1.1,i,.9,.5,3)
    r=t*2.6;bg=big(on(float(relW(t)))@Sc(.86),dict(t=t,yaw=-.80,o=.80+.2*math.sin(t*19),run=r,by=.9*abs(math.sin(r*2*pi)),lean=.25,tilt=.12*math.sin(r*2*pi),arms=1,gx=.5,gy=.4,ps=.4,es=1.2,sw=t,line=.70))
    for i in range(1,9):   # the dust it kicks up, lying along the ground it has covered
        u=((t*7.5)%1+i)/9.;bg.append(I('puff',on(float(relW(t))-.32-.75*u,.5*math.sin((int(t*7.5)-i)*2.3),.35+.5*u)@Sc(.95*(1-u)**.7*math.sin(pi*min(1,u*3+.25))**.5 if u<.25 else .95*(1-u)**.7),(1.,.92,.84),(.84,.72,.86),2.6,H_|NOSHADOW,rim=0))
    o+=spin(ro,sn+bg);_w[0]=RW;f=camera(V3(-float(keys(t,(WIDE,34),(WIDE+.35,40),(PUFF,39),(HOME,35))),-RS+5,5),V3(0,-RS+.9+2.2*io(seg(t,PUFF,HOME)),-1.2*io(seg(t,PUFF,HOME))),math.radians(52),shk(t,(WIDE,40,6)),ext=18,light=(-.70,.62,.36));return o,f,dict(c=(s.GW*.5,s.GH*.5),line=.25)
def shotH(t):   # empty tank. Peace. Then a shadow
    u=eo(seg(t,HOME,HOME+.34));sh=io(seg(t,SHADE,SHADE+.22));lk=io(seg(t,SHADE+.26,SHADE+.38));go=io(seg(t,S0-.05,S0+.10));ph=io(seg(t,PHEW-.1,PHEW+.05))*(1-sh);br=math.sin((t-HOME)*13)
    rel=float(keys(t,(HOME,-1.15),(SHADE-.1,-1.02),(SHADE+.2,-.60),(S0,-.29),(TEND,-.262)));o_=io(seg(t,S0-.10,S0+.04))
    A=chased(0) if go>.5 else dict(t=t,m='so' if sh>.3 else 'ssmile',sweep=.10+.12*sh,es=mix(1.02,1.18,sh),ps=mix(.9,.48,sh),gy=mix(0,.5,sh),gx=mix(0,.1,sh),sq=1+.04*br*(1-sh),blink=int(ph>.6),sw=t if sh>.3 else 0,tong=.9*(1-sh),lid=.3*(1-sh)*(ph<.6))
    if go>.5: A.update(t=t-TEND+0,sweep=mix(0,.25+.2,go),sw=t-TEND+.1+10/1.7*0+1,es=1.28,by=.03*abs(math.sin((t-TEND)*22)),hz=.05*math.sin((t-TEND)*31),gx=.25*math.sin((t-TEND)*3),lean=-.10*(1-seg(t,S0+.1,TEND)))
    else: A.update(hx=-.18*lk+.10*(1-sh))
    r=(t-TEND)*2.0;w=world(t)+snail(on(0),A)+big(on(rel),dict(t=t-TEND,o=max(.12,o_),run=r-3,by=.35*abs(math.sin(r*2*pi)),lean=.34-.10*o_,tilt=.06*math.sin(r*2*pi),arms=1,gx=.55,gy=.5,ps=.42,es=1.10+.12*o_,sw=t-TEND+.3+20/1.6*0+5,sq=1+.05*o_))
    for i in range(3): w+=dust(ap(on(0),V3(.25*(i-1),.9,-1.1)),t-HOME-.05-.16*i,3,.55,i+3,1.4,.6,1)
    e=keys(t,(HOME,V3(-2.6,1.2,4.6)),(HOME+.36,V3(1.0,.80,3.7)),(SHADE,V3(1.0,.78,3.55)),(S0,V3(1.1,.66,3.9)),(S0+.2,EA));g=keys(t,(HOME,V3(0,1.45,-.4)),(SHADE,V3(0,1.55,-.4)),(S0,V3(-.03,2.9,-1.0)),(S0+.2,GA));fv=float(keys(t,(HOME,.95),(SHADE,.95),(S0+.2,FA)))
    f=camera(e,g,fv,shk(t,(S0,60,5))+(7*sh*np.array([0,abs(math.sin(r*2*pi))**8*2-.3]) if t<S0 else 0),roll=.05*math.sin(t*2*pi/TEND*4)*seg(t,SHADE,TEND));return w,f,dict(c=proj(f,V3(0,3.6,-3))[0],dark=.55*sh*(1-go),calm=t<S0)
def shot(t):
    _tn[0]=0
    return (shotA if t<CB else shotB if t<CC else shotC if t<CD else shotD if t<CE else shotE if t<CF else shotF if t<CG else shotG if t<WIDE else shotW if t<HOME else shotH)(t)
# ---------------- sky ----------------
_c={}
def grid(H,W):
    if 'g' not in _c or _c['g'][0].shape!=(H,W): Y,X=np.mgrid[0:H,0:W].astype(np.float32);_c['g']=(Y/H,X/W)
    return _c['g']
def sky(H,W,c,t,calm):
    Y,X=grid(H,W);cx,cy=c[0]/W,c[1]/H;d=np.hypot((X-cx),(Y-cy)*16/9);a=np.arctan2((Y-cy)*16/9,X-cx);u=np.clip(d/1.0,0,1)[...,None]
    A,B,C=(np.array([255,250,170.]),np.array([255,226,40.]),np.array([255,168,20.]));im=np.where(u<.4,A+(B-A)*(u/.4),B+(C-B)*np.clip((u-.4)/.6,0,1))
    k=np.sin(a*12+2*pi*round((.5 if calm else 2)*TEND/6)*t/TEND+.6*np.sin(a*3));w=np.clip(k*6+.5,0,1)[...,None]*np.clip((d-.10)/.25,0,1)[...,None]*(.16 if calm else .34);return im*(1-w)+np.array([255,255,210.])*w
def bang(im,p,r,a,seed=0,col=((255,255,255),(255,240,110),(255,70,60))):
    k=[1.0,1.18,1.02,.62][min(3,int(a*30))];g=np.random.default_rng(seed+int(a*30))
    for sc,c in((1.22,(70,16,48)),(1.12,col[2]),(.86,col[1]),(.52,col[0])):
        n=13;P=[(p[0]+math.cos(i*pi/n)*r*k*sc*(1. if i%2==0 else .56)*g.uniform(.86,1.14),p[1]+math.sin(i*pi/n)*r*k*sc*(1. if i%2==0 else .56)*g.uniform(.86,1.14)) for i in range(2*n)];cv2.fillPoly(im,[np.int32(np.clip(np.array(P),-3e4,3e4)*16)],c,cv2.LINE_AA,4)
def base(t):
    o,f,x=shot(t);H,W=s.GH,s.GW;bg=sky(H,W,x['c'],t,x.get('calm'));im,he=s.render(f,o);h=he.astype(np.float32)[...,None]/255;a=im.astype(np.float32);e=(h>0)&(h<1);a=np.where(e,cv2.erode(im,np.ones((3,3),np.uint8)).astype(np.float32),a);im=bg*(1-h)+a*h
    dk=x.get('dark',0)
    if dk: Y,X=grid(H,W);m=np.clip(1-np.hypot((X-.5)*1.1,(Y-.62))/.55,0,1)[...,None];im=im*(1-dk*(1-.6*m))+im*np.array([.55,.25,.95])*dk*(1-.6*m)*.5
    im=np.ascontiguousarray(np.clip(im,0,255).astype(np.uint8))
    if 'ring' in x:
        a,P=x['ring'];p,sc=proj(f,P);q=eo(c01(a/.5))
        for k,c,wd in((1.,(255,255,255),.040),(.80,(120,220,255),.024),(.58,(255,255,255),.012)):
            if a<.5: ov=im.copy();cv2.ellipse(ov,(int(p[0]-W*.35*q*k),int(p[1])),(int(W*.34*q*k)+1,int(W*1.15*q*k)+1),4,0,360,c,max(1,int(W*wd*(1.25-q))),cv2.LINE_AA);im=cv2.addWeighted(ov,1-q**3,im,q**3,0)
    for i,(h,P,r) in enumerate(x.get('fx',[])):
        a=t-h
        if -1e-6<=a<.13: q,sc=proj(f,P);bang(im,q,min(r*sc*.95,W*.6),a,i*7)
    return im,x.get('line',.35 if t<CC else 0)
Wt=(255,255,255);Yl=(255,222,60);Rd=(255,84,84);Cy=(110,232,255)
def text(tx,sz,co):
    if (tx,sz,co) not in _c: im=Image.new('RGBA',(1300,420),(0,0,0,0));ImageDraw.Draw(im).text((650,210),tx,font=ImageFont.truetype(md.FONT,sz),anchor='mm',fill=co,stroke_width=max(10,sz//7),stroke_fill=(44,14,60,255));_c[tx,sz,co]=np.asarray(im).astype(np.float32)
    return _c[tx,sz,co]
def put(im,tx,sz,co,yy,k=1.,rot=0,al=1.):
    H,W=im.shape[:2];k=k*W/1080;M_=cv2.getRotationMatrix2D((650,210),-rot,k);M_[:,2]+=np.array([W*.5-650,H*yy-210]);q=cv2.warpAffine(text(tx,sz,co),M_,(W,H),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR);h=int(H*.30);A=q[:h,:,3:]/255*al;im=im.copy();im[:h]=(im[:h]*(1-A)+q[:h,:,:3]*A).astype(np.uint8);return im
def hud(im,t):
    if CG<=t<WIDE: return im   # nothing in front of that face
    n=KM.index(speed(t));hs=SCR+[BOOM];a=t-hs[n-1] if n and t<PUFF else 9;k=1+.34*math.exp(-a*12);im=put(im,'SPEED',84,Wt,.055);v='%s KM/H'%f'{KM[n]:,}';return put(im,v,150 if n<7 else 130,Yl if n<4 else Rd if n<7 else Cy,.122,k,-3*math.exp(-a*9)*(1 if n%2 else -1))
ZH=[(h,.12) for h in SCR]+[(BOOM+.02,.20),(HIT,.24),(CG,.10),(S0,.14)]
def final(t):
    im,ln=base(t)
    H,W=im.shape[:2];z=1.
    for h,am in ZH:
        a=t-h
        if 0<=a<.5: z=max(z,1+am*math.exp(-a*11));ln=max(ln,1-a/.30)
    if any(0<=t-h<.034 for h in(CD,HIT)): im=cv2.addWeighted(im,.30,np.full_like(im,255),.70,0)
    if z>1.002: im=cv2.warpAffine(im,np.float32([[z,0,W*.5*(1-z)],[0,z,H*.5*(1-z)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    if ln>.03:
        rg=np.random.default_rng(int(t*15));ov=np.zeros((H,W),np.uint8);c=np.array([W*.5,H*.5]);r0=W*(.62+.35*(1-ln))
        for i in range(44):
            an=(i+rg.random()*.8)/44*2*pi;d=np.array([math.cos(an),math.sin(an)*1.45]);n=np.array([-d[1],d[0]]);wd=W*rg.uniform(.004,.014);r1=r0*rg.uniform(.95,1.3);cv2.fillConvexPoly(ov,np.int32([(c+d*r1)*16,(c+d*W*2+n*wd)*16,(c+d*W*2-n*wd)*16]),255,cv2.LINE_AA,4)
        A=(ov[...,None]/255.)*min(1,ln*1.3)*.6;im=(im*(1-A)+255*A).astype(np.uint8)
    if 'v' not in _c or _c['v'].shape[0]!=H: Y,X=grid(H,W);_c['v']=(1-.16*np.clip(np.hypot((X-.5)*1.1,Y-.5)/.72,0,1)**2.6)[...,None].astype(np.float32)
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
        a,b,o=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4];k=540 if m=='prev' else 1080;s.start(k,k*16//9);e=subprocess.Popen(f'ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s {k}x{k*16//9} -r {FPS} -i - -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -threads 1 {o}'.split(),stdin=subprocess.PIPE)
        for i in range(a,b): e.stdin.write(final(i/FPS).tobytes())
        e.stdin.close();assert e.wait()==0
