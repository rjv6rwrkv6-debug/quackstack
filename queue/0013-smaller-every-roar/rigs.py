"""How the cast moves: every function takes a matrix and a pose and gives back the parts to draw."""
import math,numpy as np,ctypes as ct
import models as md
import scene as s
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,norm
pi=math.pi;H_=HERO|NOFOG|CAST;N_=NOFOG|CAST;V3=lambda *a:np.array(a,float);FL=NOFOG|NOINK|FLAT
c01=lambda x:min(1.,max(0.,x));seg=lambda t,a,b:c01((t-a)/(b-a));io=lambda x:x*x*(3-2*x);eo=lambda x:1-(1-x)**3;mix=lambda a,b,u:a+(b-a)*u
_tn=[0]
def tube(G,P,r,col,**f):
    i=_tn[0]%md.NT;_tn[0]+=1;v,t=md.tubemesh(P,r,col);s.L.set_mesh(md.ID['tube%d'%i],len(v),v.ctypes.data_as(ct.c_void_p),len(t),t.ctypes.data_as(ct.c_void_p));return I('tube%d'%i,G,**f)
def rod(root,a,b,r,col,**f):
    a=V3(*a);b=V3(*b);d=b-a;l=np.linalg.norm(d)+1e-6;y=d/l;x=np.cross(y,V3(0,0,1.) if abs(y[2])<.9 else V3(1.,0,0));x=norm(x);A=np.eye(4);A[:3,0]=x;A[:3,1]=y;A[:3,2]=np.cross(x,y);A[:3,3]=a;k=r/.16
    return [I('seg',root@A@Sc(k,l,k) if l>1.2*r else root@A@Sc(k,max(l,.3*r),k),col,**f)]
def limb(root,a,b,L,r,bend,col,**f):
    a=V3(*a);b=V3(*b);d=b-a;l=np.linalg.norm(d);n=d/(l+1e-6);w=V3(*bend);w=norm(w-n*(w@n));h=math.sqrt(max(0,(L/2)**2-(l/2)**2));m=(a+b)/2+w*h;return rod(root,a,m,r,col,**f)+rod(root,m,b,r*.94,col,**f)+[I('blob',root@T(*m)@Sc(r*1.0),col,**f)]
def eye(e,r,gx=0,gy=0,ps=1.,lid=0,lidr=0,blink=0,lc=(1,1,1),ls=(.8,.6,.7),line=3.2,low=0,hero=HERO):
    fl=FL|hero
    if blink: return [I('blob',e@T(k*r*.17,-r*.25*(1-(k/5)**2)*blink,r*.42)@Sc(r*.15,r*.11,r*.12),(.16,.07,.14),(1,1,1),0,fl) for k in range(-5,6)]
    g=e@T(gx*r*.40,gy*r*.42,r*.40)@R(roty(gx*.35)@rotx(-gy*.35));o=[I('ball',e@Sc(r,r*1.14,r*.60),shade=(.84,.84,.97),line=line,flags=N_|hero|NOSHADOW,rim=0)]
    o+=[I('ball',g@Sc(.56*r*ps,.68*r*ps,.26*r),(.11,.07,.15),(1,1,1),0,fl),I('ball',g@T(-.17*r*ps,.25*r*ps,.24*r)@Sc(.19*r*ps,.21*r*ps,.06*r),line=0,flags=fl),I('ball',g@T(.19*r*ps,-.24*r*ps,.23*r)@Sc(.09*r*ps,.09*r*ps,.05*r),line=0,flags=fl)]
    if lid>0: o.append(I('lid',e@R(rotz(lidr))@T(0,r*1.14*(1-1.5*lid),0)@Sc(r*1.07,r*1.36,r*.74),lc,ls,line*.8,N_|hero|NOSHADOW,rim=0))
    if low>0: o.append(I('lid',e@R(rotz(pi))@T(0,r*1.14*(1-1.2*low),0)@Sc(r*1.07,r*1.36,r*.74),lc,ls,line*.8,N_|hero|NOSHADOW,rim=0))
    return o
# ---------------- the monster ----------------
SP=(.80,.56,.74);PK=(1.,.408,.659)
P0=dict(yaw=.62,lean=0,tilt=0,sq=1,A=(.50,.34,.10),B=(-.50,.34,.10),hy=0,hp=0,hr=0,open=0,gx=0,gy=0,ps=1,es=1,lid=.36,lidr=.30,low=0,blink=0,puff=0,red=0,step=0,shake=0)
def mon(p,G):
    q=p['sq'];x=1/math.sqrt(q);k=p['red'];c=(1+.0*k,1-.50*k,1-.55*k);f=dict(shade=SP,line=4.6,flags=H_,rim=.45);B=G@R(roty(p['yaw']));root=B@R(rotx(p['lean'])@rotz(p['tilt']))@Sc(x,q,x);pu=p['puff'];o=[I('mb',root@Sc(1+.10*pu,1,1+.10*pu),c,**f)];pc=tuple(np.array(PK)*np.array(c))
    for g in(-1,1): u=max(0,g*p['step']);o.append(I('mfoot',B@T(g*.165,.10*u,.05+.05*u)@R(roty(g*.25)),**f))
    op=p['open'];hd=root@T(0,.70+.13*op,-.30)@R(roty(p['hy'])@rotx(p['hp'])@rotz(p['hr']))@Sc(1+.34*pu,1+.10*pu,1+.16*pu);u=hd@R(rotx(-.74*op-.02))@Sc(1+.16*op,1+.10*op,1+.10*op);l=hd@R(rotx(.40*op+.02))@Sc(1+.14*op,1+.18*op,1+.12*op)
    o+=[I('mup',u,c,**f),I('mlo',l,c,**f),I('lipu',u,c,**f),I('lipl',l,c,**f)]
    if op>.06: 
        o.append(I('blob',hd@T(0,.0,.16)@Sc(.33,.34*min(1,op*1.15),.12),(.42,.05,.16),(.8,.7,.8),0,H_|NOINK|NOSHADOW,rim=0));o.append(I('tong',l@T(0,.005,.34)@R(rotx(-.12*op))@Sc(.20,.12,.28),shade=(.82,.56,.72),line=3,flags=H_|NOSHADOW,rim=0,spec=.4))
        for i in range(7): a=mix(-1.15,1.15,i/6);o.append(I('tooth',u@T(.350*math.sin(a),.01,.32+.355*math.cos(a))@R(roty(a)@rotz(pi))@Sc(.13,(.13 if i%2 else .095)*min(1,op*2.5),.13),shade=(.85,.82,.95),line=2.4,flags=H_|NOSHADOW,rim=0))
        for i in range(6): a=mix(-1.0,1.0,i/5);o.append(I('tooth',l@T(.350*math.sin(a),-.01,.32+.365*math.cos(a))@R(roty(a))@Sc(.12,.10*min(1,op*2.5),.12),shade=(.85,.82,.95),line=2.4,flags=H_|NOSHADOW,rim=0))
    for g in(-1,1):
        o.append(I('tooth',l@T(g*.215,-.02,.32+.385)@R(roty(g*.55)@rotx(-.12))@Sc(.17,.155,.17),shade=(.85,.82,.95),line=3,flags=H_|NOSHADOW,rim=0))
        o.append(I('horn',u@T(g*.20,.335,.24)@R(rotz(-g*.30))@Sc(g*1.12,1.12,1.12),shade=(.90,.66,.62),line=3.8,flags=H_,rim=.3))
        o+=eye(u@T(g*.148,.200,.622)@R(roty(g*.30)@rotx(-.16+.42*op)),.108*p['es'],p['gx'],p['gy'],p['ps'],p['lid'],g*p['lidr'],p['blink'],pc,SP,3.6,p['low'])
        o.append(I('blob',u@T(g*.30,.075,.560)@R(roty(g*.85))@Sc(.050,.030,.014),(1,.36+.1*k,.42),(1,1,1),0,FL|HERO|NOSHADOW,rim=0))
        o.append(I('blob',u@T(g*.040,.115,.712)@Sc(.014,.012,.008),(.52,.10,.32),(1,1,1),0,FL|HERO,rim=0))
    for g,t_ in((1,p['A']),(-1,p['B'])):
        t_=V3(*t_);sh=V3(g*.25,.56,.03);L=max(.46,np.linalg.norm(t_-sh)*1.04);o+=limb(root,sh,t_,L,.072,(g,-.7,-.2),pc,**f);d=norm(t_-sh-V3(0,-.16,0));a=math.atan2(-d[0],d[1]);o.append(I('hand',root@T(*t_)@R(rotz(a))@Sc(g*1.12,1.12,1.12),c,**f))
    return o
# ---------------- the others. k scales the ink, bald: how much the roar has taken off
def bus(G,line=4.2,flash=0): 
    f=dict(shade=(.80,.66,.70),line=line,flags=N_,rim=.3);o=[I('bus',G,**f)]
    for g in(-1,1): o.append(I('ball',G@T(g*.27,.47,1.03)@Sc(.085,.085,.045),(1,1,.80) if not flash else (1,1,.95),(.85,.85,.9) if not flash else (1,1,1),line*.8,N_|NOSHADOW,emis=flash,rim=0))
    if flash:
        for g in(-1,1): o.append(I('ball',G@T(g*.27,.47,1.05)@Sc(.15*flash,.15*flash,.02),(1,1,.75),(1,1,1),0,FL,rim=0))
    return o
R0=dict(neck=0,down=0,open=0,bald=0,gx=0,gy=0,ps=1,lid=.25,lidr=.35,blink=0,wing=0,sq=1,es=1,lean=0)
def rooster(p,G,line=4.2):
    q=p['sq'];x=1/math.sqrt(q);b=p['bald']>0;f=dict(shade=(.80,.76,.94) if not b else (.84,.62,.66),line=line,flags=N_,rim=.3);O=dict(shade=(.86,.62,.60),line=line*.85,flags=N_,rim=.2);root=G@T(0,.30,0)@R(rotx(p['lean']))@T(0,-.30,0)@Sc(x,q,x);o=[I('rbald' if b else 'rbody',root,**f)];CP=(1,.72,.643) if b else (1,.98,.94)
    for g in(-1,1): o.append(I('rfoot',G@T(g*.10,0,0)@R(roty(g*.2)),**O));o+=rod(G,(g*.10,.02,0),(g*.10,.34,-.01),.022,(1,.73,.16),**O)
    dn=p['down'];h=mix(V3(0,.92+.06*p['neck'],.10),V3(0,.40,.62),dn);m=mix(V3(0,.74,.20),V3(0,.78,.42),dn);r=np.linspace(.135,.088,14)*(1 if not b else .62)
    c=(255,250,240) if not b else (255,184,164);o.append(tube(root,md.spline([(0,.52,.10),m,h],14),r,c,**f));hd=root@T(*h)@R(rotx(-.45*p['neck']+.40*dn));o+=[I('blob',hd@Sc(.118,.118,.122),CP,**f),I('comb',hd@T(0,.095,-.0)@Sc(1.25),**O),I('beaku',hd@T(0,.0,.095)@R(rotx(-.5*p['open']))@Sc(1.25),**O),I('beakl',hd@T(0,-.012,.095)@R(rotx(.55*p['open']))@Sc(1.25),**O),I('wat',hd@T(0,-.08,.095)@Sc(1.15),**O)]
    if p['open']>.2: o.append(I('blob',hd@T(0,-.01,.105)@Sc(.045,.05*p['open'],.06),(.55,.08,.18),(1,1,1),0,FL))
    for g in(-1,1):
        o+=eye(hd@T(g*.075,.030,.082)@R(roty(g*.62)),.050*p['es'],p['gx'],p['gy'],p['ps'],p['lid'],g*p['lidr'],p['blink'],CP,f['shade'],line*.75,hero=0)
        if b: o+=rod(root,(g*.17,.58,.03),(g*(.27+.1*p['wing']),.46+.16*p['wing'],.08),.035,CP,**f)
        else: o.append(I('rwing',root@T(g*.20,.56,.0)@R(rotz(g*(.12+p['wing']))),**f))
    if not b:
        for i,(a,c) in enumerate(((-.55,(.10,.42,.42)),(-.28,(.15,.55,.48)),(0,(.10,.36,.46)),(.28,(.15,.55,.48)),(.55,(.10,.42,.42)))): o.append(I('plume',root@T(0,.62,-.30)@R(roty(a)@rotx(.12*abs(a)))@Sc(1.15),c,**f))
    else: o.append(I('plume',root@T(0,.62,-.31)@R(rotx(.3))@Sc(.8),(.15,.55,.48),**f))
    return o
F0=dict(sq=1,open=0,gx=0,gy=0,ps=.8,lid=.30,blink=0,wx=1,hp=0,es=1)
def frog(p,G,line=4.2):
    q=p['sq'];x=1/math.sqrt(q);f=dict(shade=(.72,.80,.62),line=line,flags=N_,rim=.35);root=G@Sc(x*p['wx'],q,x);o=[I('frog',root,**f)];lc=(.588,.84,.173)
    for g in(-1,1): o.append(I('fleg',root@T(g*.27,0,.24)@Sc(g,1,1),**f));o+=eye(root@T(g*.20,.79,.205)@R(roty(g*.22)),.098*p['es'],p['gx'],p['gy'],p['ps'],p['lid'],-g*.10,p['blink'],lc,(.72,.8,.62),line*.8,hero=0)
    if p['open']>.05: o+=[I('blob',root@T(0,.50,.30)@Sc(.20+.10*p['open'],.02+.11*p['open'],.17),(.52,.07,.18),(.8,.7,.8),line*.8,N_|NOSHADOW,rim=0)]
    else:
        for k in range(-26,27): a=k/26;o.append(I('blob',root@T(.33*a,.475+.055*a*a,.10+.352*math.sqrt(1-(.33*a/.445)**2))@Sc(.017,.0095,.012),(.20,.30,.10),(1,1,1),0,FL,rim=0))
    for g in(-1,1): o.append(I('blob',root@T(g*.055,.60,.428)@Sc(.012,.009,.008),(.22,.34,.1),(1,1,1),0,FL,rim=0))
    return o
L0=dict(gx=0,gy=0,blink=0,smile=1,sq=1,ant=0,lid=0)
def lady(p,G,line=4.2,face=1,fog=0):
    N=N_;q=p['sq'];f=dict(shade=(.74,.48,.62),line=line,flags=N,rim=.35);root=G@Sc(1/math.sqrt(q),q,1/math.sqrt(q));K=dict(shade=(.70,.62,.86),line=line,flags=N,rim=.35)
    o=[I('shell',root,**f),I('lspots',root,line=0,shade=(.7,.6,.8),flags=NOFOG|NOINK,rim=0),I('seam',root,line=0,flags=NOFOG|NOINK,rim=0),I('lhead',root,**K),I('ant' if not fog else 'ant2',root@T(0,.44,.66)@R(rotx(p['ant']))@T(0,-.44,-.66),**(K if not fog else dict(K,line=2.2,shade=(.84,.86,.96),emis=.25)))]
    for g in(-1,1):
        for z in(-.32,.0,.32): o+=rod(root,(g*.44,.16,z),(g*.68,.02,z*1.15+.03),.040,(.24,.17,.29),**K)
    if face:
        for g in(-1,1): o+=eye(root@T(g*.120,.335,.815)@R(roty(g*.30)@rotx(-.14)),.105,p['gx'],p['gy'],1.05,.70 if p['blink'] else p['lid'],0,0,(.24,.17,.29),(.7,.62,.86),line*.8,hero=0);o.append(I('blob',root@T(g*.225,.205,.78)@R(roty(g*.8))@Sc(.04,.024,.012),(1,.45,.50),(1,1,1),0,FL,rim=0))
        for k in range(-5,6): a=k/5;o.append(I('blob',root@T(.062*a,.182+.028*a*a*p['smile'],.858-.010*a*a)@Sc(.013,.010,.010),(1,.93,.90),(1,1,1),0,FL,rim=0))
    return o
