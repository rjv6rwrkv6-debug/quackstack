"""Sound, locked to the clock in anim.py."""
import sys,numpy as np
import anim as A
from synth import *
m=Mix(A.TEND);R=np.random.default_rng(8)
def voice(d,f,o1=900,g=1.,up=.25): u=tt(d);x=u/d;ff=f*(1+.05*np.sin(pi2*7*u)+up*np.sin(np.pi*x)-.12*x);return fade(lowpass(saw(ff,u,30),o1*(.6+1.5*np.sin(np.pi*x)),2.4)*np.sin(np.pi*x)**.5,.006,.03)*.6*g
def strain(d,f=92): u=tt(d);x=u/d;ff=f*(1+.25*x+.05*np.sin(pi2*24*u));return fade(np.tanh(2*lowpass(saw(ff,u,34),620+500*x,2.4))*(.6+.4*np.sin(pi2*24*u)),.04,.08)*.42
def yell(d,f): u=tt(d);x=u/d;return fade(np.tanh(2.5*lowpass(saw(f*(1+.45*np.sin(np.pi*x**.6)+.05*np.sin(pi2*17*u)),u,30),900+1700*np.sin(np.pi*x),2.5))*np.sin(np.pi*np.clip(x,0,1)**.4)**.7,.01,.06)*.5
def moo(d,f): u=tt(d);x=u/d;ff=f*(1+.18*np.sin(np.pi*x**.7)-.15*x+.015*np.sin(pi2*6*u));return fade(lowpass(saw(ff,u,34),350+900*np.sin(np.pi*x**.8),2.6),.06,.12)*.6
def trumpet(d): u=tt(d);x=u/d;ff=430*(1+.55*np.sin(np.pi*x**.8)+.05*np.sin(pi2*31*u));return fade(np.tanh(2.2*lowpass(saw(ff,u,26),1500+2600*np.sin(np.pi*x),1.8)),.02,.10)*.36
def horn_(d): u=tt(d);return fade(lowpass(saw(415,u,24)+saw(523,u,24),2600,1.)*.25,.005,.03)
def thud(k=1.): u=tt(.55);return fade(np.sin(sweep(42+130*k*np.exp(-u*26)))*np.exp(-u*9)*1.2+noise(u,600,.8)*np.exp(-u*30)+noise(u,2300,1)*np.exp(-u*70)*.5,.001)
def clank(): u=tt(.8);return fade(sum(np.sin(pi2*f*u)*np.exp(-u*k)*g for f,k,g in((523,9,.5),(1187,12,.4),(1960,16,.3),(3120,22,.2)))+noise(u,2600,1)*np.exp(-u*60)*.6,.001)*.6
def fall(d,a=1500,b=420): u=tt(d);x=u/d;return fade(np.sin(sweep(a*(b/a)**x))*(.3+.7*x),.01,.01)*.3
def groove(t0,t1,g=1.,st=.15,root=33,mel=True):
    t=t0;i=0;pat=[0,None,0,3,None,5,7,None]
    while t<t1-.05:
        n=pat[i%8]
        if n is not None: m.add(t,bass(root+n,.20,.9),.58*g,0,.02)
        if i%4==0: m.add(t,kick(),.58*g)
        if i%4==2: m.add(t,snap(),.45*g,.05,.08);m.add(t,stab((57,60,64),.10,2500),.24*g,-.2,.08)
        m.add(t,hat(.03),(.18 if i%2 else .09)*g,.25)
        if mel and i%2==0: m.add(t,pizz((69,72,71,67,69,74,72,64)[(i//2)%8],.3),.34*g,.2,.1)
        i+=1;t+=st
st=.15
groove(0,A.FLICK-.05,1.)
m.add(0,strain(A.DROPB),.8,-.35,.04)
m.add(A.HOP,whoosh(.32,400,1700),.6,.4,.05);m.add(A.LAND,squeak(.08,700,1100),.5,.4,.05)
t=A.DROPB+.42;m.add(t,clank(),.9,-.4,.2);m.add(t,thud(),.9,-.4,.08);m.add(t+.28,clank()*.4,.5,-.4,.2);m.add(A.DROPB+.12,voice(.30,150,1000),.8,-.3,.06)
def catch(h,k,side): m.add(h-.30,fall(.30),.6,side,.08);m.add(h,thud(k),1.2,side,.1)
catch(A.COW,1.,.35);m.add(A.COW+.05,moo(.75,175),.85,.35,.1);m.add(A.COW+.32,voice(.22,240,800,1,.5),.55,-.35,.08)
catch(A.CAR,1.2,-.3);m.add(A.CAR+.03,horn_(.13),.8,-.3,.1);m.add(A.CAR+.20,horn_(.20),.7,-.3,.1);m.add(A.CAR+.05,strain(.5,100),1.,-.3,.04)
for j in range(3): m.add(A.CAR+.62+.18*j,voice(.13,150-8*j,1000),.7,-.3,.05)
catch(A.ELE,1.3,.3);m.add(A.ELE+.10,trumpet(.62),.75,.3,.15);m.add(A.ELE+.02,moo(.22,300),.6,.35,.05);m.add(A.ELE+.03,horn_(.10),.6,-.5,.1);m.add(A.ELE+.55,thud(),.5,-.8,.2);m.add(A.ELE+.58,crackle(.3,16),.5,-.8,.2)
m.add(5.75,steam(.75,700,2100),.8,-.2,.06);m.add(5.78,strain(.68,120),.9,-.2,.04)
m.add(A.HOUSE-.45,fall(.45,1300,240),.8,-.1,.1);t=A.HOUSE;m.add(t,thud(1.4),1.9,0,.2);m.add(t,boom(150,32,.9,4),1.6,0,.2);m.add(t+.02,crackle(.7,45,600,3500),.9,0,.1);m.add(t+.15,strain(.85,80),1.1,-.2,.05)
for j in range(5): m.add(A.LAUGH+.02+.143*j,voice(.12,170-10*(j%2),1200),.9,-.25,.08)
# the ant has had enough
t=A.FLICK;m.add(t,whoosh(.35,400,2200),.8,.4,.05);m.add(t+.15,moo(.4,260),.5,.7,.15);m.add(t+.55,thud(),.8,.8,.2);m.add(t+.75,thud(1.3),1.1,.8,.2)
for j in range(4): m.add(A.LOOKUP+.10+.27*j,glass((76,76,76,76)[j],.10),.16,0,.2)   # it is very quiet
for h in(.14,.32): m.add(A.LOOKAT+h,squeak(.05,1300,1700),.32,0,.1)
m.add(A.LOOKAT+.40,bell(88,.5),.25,0,.2)
m.add(A.HAND,whoosh(.32,400,1700),.6,.1,.05);m.add(A.PLANT,thud(.6),.5,.1,.05);m.add(A.PLANT+.14,voice(.24,210,700,1,.6),.5,-.4,.08);m.add(A.PLANT+.26,squeak(.05,1300,1700),.3,.1,.1)
# the world turns over
d=A.REV-A.ROLL[0];u=tt(d);x=u/d;m.add(A.ROLL[0],fade(noise(u,200*(9.**x),1.2)*(.15+.85*x**1.5),.05,.03),.9,0,.15);m.add(A.ROLL[0],fade((saw(55*2**(x*1.0),u,26)+saw(55.4*2**(x*1.0),u,26))*.3*x**1.3,.05,.02),.8,0,.15)
k=A.REV-.62
while k<A.REV: m.add(k,mar(72+int((k-A.REV+.62)*36),.1),.42,0,.05);k+=.045
t=A.REV;m.add(t,boom(140,36,1.,4),1.6,0,.25);m.add(t,clank(),.35,0,.4)
def choir(d,ns): u=tt(d);x=u/d;return fade(sum(lowpass(saw(hz(n)*(1+.004*np.sin(pi2*5*u+n)),u,20)+saw(hz(n)*1.006,u,20),1300,1.2) for n in ns)/len(ns)*np.minimum(1,u/.05)*np.exp(-x*1.1),.03,.25)*.5
m.add(t,choir(1.5,(57,64,69,73,76,81)),1.3,0,.5)
for j,n in enumerate((81,85,88,93)): m.add(t+.06*j,bell(n,1.2),.30,(-.4,.4)[j%2],.4)
m.add(A.CLOSE+.10,squeak(.10,900,700),.45,.4,.1);m.add(A.CLOSE+.38,squeak(.10,700,1200),.45,.4,.1);m.add(A.CLOSE+.5,gulp(0),.8,.4,.1)
m.add(A.SLIP,slide(.75,1300,220),.7,.6,.25);m.add(A.SLIP-.03,voice(.28,260,900,1,.6),.7,.4,.1);m.add(A.SLIP+.62,bell(91,.4),.25,-.2,.2)
# basketball
d=A.SLAP-A.SPIN;u=tt(d);x=u/d;w=np.sin(pi2*4*x**2.3)
m.add(A.SPIN,fade(noise(u,500+1700*x+400*w,1.3)*(.1+.9*x)*(.65+.35*w),.05,.02),1.0,0,.12);m.add(A.SPIN+.45,yell(d-.47,300),.75,.2,.15)
k=A.SPIN;i=0
while k<A.SLAP-.05: g=(k-A.SPIN)/d;m.add(k,mar((69,72,76,81,84,81,76,72)[i%8]+int(g*4)*1,.15),.55,0,.08);i%2==0 and m.add(k,bass(33+(0,3,5,7)[int(g*4)],.12),.6);i%4==0 and m.add(k,kick(),.6);k+=.15-.075*g;i+=1
t=A.SLAP;m.add(t,clap(),1.6,0,.15);m.add(t,thud(1.2),1.4,0,.15);m.add(t+.06,squeak(.16,1500,500),.5,.3,.1)
for j in range(5): m.add(t+.18+.10*j,bell((88,91,86,90,85)[j],.3),.28,.3,.2)
d=A.BACK[1]-A.BACK[0]-.15;u=tt(d);x=u/d;m.add(A.BACK[0]+.05,fade(noise(u,2200*(.12**x),1.2)*np.sin(np.pi*x)**.8,.05,.05),1.,0,.12);m.add(A.BACK[0]+.55,strain(A.TEND-A.BACK[0]-.55),.7,-.3,.04)
groove(A.TEND-4*st,A.TEND-.01,.9,st);m.add(A.BACK[1]-.1,kick(),.7)
m.save(sys.argv[1])
