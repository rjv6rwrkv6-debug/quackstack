"""The crocodile, as in 0004 (same model, same rig)."""
import os,sys,math,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../0004-which-rope'))
import props
from props import tube
import scene as s
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,norm
H_=HERO|CAST|NOFOG|NOSHADOW
def smooth(P,n=26):
    P=np.array(P,float);Q=np.vstack([2*P[0]-P[1],P,2*P[-1]-P[-2]]);o=[]
    for i in range(1,len(Q)-2):
        u=np.linspace(0,1,n,endpoint=False)[:,None];a,b,c,d=Q[i-1:i+3];o.append(.5*(2*b+(c-a)*u+(2*a-5*b+4*c-d)*u*u+(3*b-a-3*c+d)*u**3))
    return np.vstack(o+[P[-1:]])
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
