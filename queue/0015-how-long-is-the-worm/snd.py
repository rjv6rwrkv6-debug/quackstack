"""Sound for the film, locked to the clock in anim.py."""
import sys,numpy as np
import anim as A
from synth import *
m=Mix(A.TEND);R=np.random.default_rng(4)
def rub(d,a,b,g=1.): u=tt(d);x=u/d;f=a*(b/a)**x*(1+.03*np.sin(pi2*38*u));return fade(np.tanh(1.8*np.sin(sweep(f))+.6*np.sin(2*sweep(f)))*(.35+.65*x),.008,.03)*.34*g   # a stretched worm
def drone(d,f,g=1.): u=tt(d);x=u/d;return fade(lowpass(saw(f,u,20)+saw(f*1.011,u,20)+saw(f*1.498,u,16)*.6,200+520*x,1.4)*(.3+.7*x),.10,.06)*.33*g
def boing(f=150,d=.6): u=tt(d);return fade(np.sin(sweep(f*(1+.55*np.sin(pi2*17*u)*np.exp(-u*5))))*np.exp(-u*5.5),.002)*.7
def growl(d,f=62,g=1.): u=tt(d);x=u/d;y=saw(f*(1+.06*np.sin(pi2*5*u)),u,40)*(.55+.45*np.sin(pi2*27*u));return fade(np.tanh(2.2*lowpass(y,900+900*np.sin(np.pi*x),1.6)),.06,.08)*.45*g
def snore(d,up): u=tt(d);x=u/d;return fade(lowpass(saw(np.linspace(58,74,len(u)) if up else np.linspace(70,46,len(u)),u,40)*(.5+.5*np.sin(pi2*31*u)),700+500*x,2.)*np.sin(np.pi*x)**.8,.03,.05)*.6
def eep(d,f,g=1.): u=tt(d);x=u/d;return fade(np.sin(sweep(f*(1+.35*np.sin(np.pi*x**.6)+.05*np.sin(pi2*21*u)))+.8*np.sin(sweep(2*f*(1+.3*np.sin(np.pi*x)))))*np.sin(np.pi*x)**.5,.006,.04)*.34*g
def rumble(d,f=110,g=1.): u=tt(d);return fade(lowpass(R.standard_normal(len(u)),f,1.3),.06,.12)*2.*g
def horn(d=.34): u=tt(d);return fade(lowpass(sum(saw(f,u,24) for f in(311,370,466)),2400)*.33,.01,.06)*.8
def bonek(n,g=1.): u=tt(.16);f=hz(n);return fade((np.sin(pi2*f*u)+.5*np.sin(pi2*2.71*f*u)*np.exp(-u*30))*np.exp(-u*34)+.3*noise(u,2600,3)*np.exp(-u*130),.001)*.75*g
def drop(d=.4,g=1.): return whoosh(d,1500,260)*.9*g
# pulse under everything: plucked, a step lower in every room
def pulse(a,b,root,dt=.20,g=1.,pat=(0,None,7,3,None,7,10,None)):
    t=a;i=0
    while t<b-.04:
        n=pat[i%8]
        if n is not None: m.add(t,pizz(root+n,.3),.62*g,-.15,.08);m.add(t,bass(root+n-12,.16,.5),.34*g,0,.03)
        if i%4==2: m.add(t,snap(),.20*g,.2,.1)
        if i%4==0: m.add(t,kick(),.42*g)
        t+=dt;i+=1
def heave(t,k=0,g=1.):
    m.add(t-.16,quack(.0+k,.10,.2),.40*g,-.3,.1);m.add(t,rub(.26,240,720),.85*g,0,.1);m.add(t,quack(-.3+k,.22,.35),.75*g,-.3,.1);m.add(t+.02,boom(160,60,.3,10),.75*g,0,.05);m.add(t+.10,noise(tt(.2),1500,1.)*np.exp(-tt(.2)*22)*.5,.5*g,.15,.1);m.add(t+.22,boing(170,.4),.40*g,0,.1)
pulse(0,A.PEEK,50);heave(A.Y1);heave(A.Y2,.0,1.08)
m.add(.02,rub(.36,300,360),.35,0,.1)
m.add(A.PEEK+.05,squeak(.14,500,700),.45,-.2,.1);m.add(A.PEEK+.22,mar(74,.4),.5,-.2,.2);m.add(A.PEEK+.32,mar(69,.4),.45,-.2,.2)
m.add(A.FALL-.02,slide(.44,1100,240,.01,9),.45,0,.15);m.add(A.FALL,drop(.44),.75,0,.15)
# mole: a small waltz, until the light goes
for i,(n,c) in enumerate(((62,(66,69)),(57,(66,69)),(62,(66,69)))): 
    t=A.M0+.02+i*.21;m.add(t,mar(n+(12 if i==0 else 0),.4),.6,-.3,.25)
    m.add(t+.10,stab(c,.10,2400),.32,.2,.2)
m.add(A.M0+.12,slurp(.24,500,1500),.30,-.3,.1)
m.add(A.YM-.02,rub(.28,260,900),.9,.2,.1);m.add(A.YM,boing(200,.4),.5,.2,.15);m.add(A.YM+.04,slide(.30,500,1900,.01,14),.35,.3,.15);m.add(A.YM+.16,snap(),1.,.1,.25);m.add(A.YM+.17,boom(110,44,.4,8),.8,0,.2)
m.gate(A.YM+.30,A.YM+.40,.01)
for i in(.42,.60): m.add(A.YM+i,squeak(.05,900,1300),.55,-.2,.15);m.add(A.YM+i+.10,squeak(.05,1200,900),.40,-.2,.15)
def dive(t): m.add(t,drop(.36),.8,0,.15);m.add(t+.02,slide(.32,900,260,.01,9),.32,0,.15)
dive(A.W1)
# train
u=tt(A.HIT-A.TR+.12);m.add(A.TR-.12,fade(lowpass(R.standard_normal(len(u)),200+900*u/u[-1],1.)*(.5+.5*(np.sin(pi2*13*u)>0))*(u/u[-1])**1.2,.02,.02)*1.7,.8,-.5,.2);m.add(A.TR,horn(.28),.62,-.4,.35)
m.add(A.HIT,boom(190,45,.5,7),1.15,-.1,.15);m.add(A.HIT,clap(),.5,0,.2);m.add(A.HIT+.02,rub(A.SLING-A.HIT-.02,180,980),1.0,.2,.1);m.add(A.HIT+.04,steam(.40,2500,3000),.30,-.3,.2)
for i,f in enumerate((620,780,540)): m.add(A.HIT+.05+i*.06,eep(.34,f),.38,-.5+.3*i,.15)
m.add(A.SLING,snare(),.9,0,.1);m.add(A.SLING,boom(220,50,.4,8),1.,0,.1);m.add(A.SLING+.02,boing(130,.75),1.,.1,.2);m.add(A.SLING+.02,whoosh(.55,3000,500),.95,-.5,.2);m.add(A.SLING+.06,eep(.5,900),.42,-.6,.35);m.add(A.SLING+.16,horn(.24)[::1],.35,-.8,.5)
dive(A.W2)
# bones
m.add(A.D0-.05,drone(.55,hz(38)),.8,0,.3);m.add(A.D0+.08,bonek(60),.4,.3,.3)
m.add(A.YD,rub(.26,240,800),.85,.1,.1);m.add(A.YD,stab((50,56,62),.3),.7,0,.3)
for i,n in enumerate((62,65,69,74)): m.add(A.YD+.03+i*.05,bonek(n+7),.65,-.3+.2*i,.2)
for i in range(6): m.add(A.YD+.24+i*.075,bonek((86,81)[i%2]),.50,.35,.15)
m.add(A.CRASH,rub(.2,300,900),.7,.1,.1)
for i in range(13): m.add(A.CRASH+.14+.36*R.random()**.8,bonek(R.integers(62,88)),.55,R.uniform(-.6,.5),.2)
m.add(A.CRASH+.40,boom(140,50,.35,9),.9,0,.15);m.add(A.CRASH+.56,bonek(58),.7,.2,.3)
dive(A.W3)
# dragon
m.add(A.G0-.1,drone(A.WAKE-A.G0,hz(33)),.5,0,.3);m.add(A.G0-.06,snore(.34,True),.85,-.3,.2);m.add(A.G0+.27,snore(.24,False),.7,-.3,.2)
m.add(A.YG,rub(.26,260,880),.85,.3,.1);m.add(A.YG+.12,glass(88,.3),.6,.1,.2);m.add(A.YG+.12,snap(),.9,.1,.1)
m.gate(A.WAKE-.07,A.WAKE-.005,.01)
m.add(A.WAKE,stab((37,43,49,55),.45),1.05,0,.3);m.add(A.WAKE,boom(130,34,.6,5),1.1,0,.2);m.add(A.WAKE+.10,growl(.36,52),.95,-.3,.2)
m.add(A.INHA,slurp(.38,250,1700),.55,-.2,.1);m.add(A.INHA,noise(tt(.38),600*3**(tt(.38)/.38),1.2)*(tt(.38)/.38)**1.5,.8,-.2,.15)
m.add(A.FIRE,fire(.72),1.3,0,.2);m.add(A.FIRE,growl(.5,88),1.05,-.2,.25);m.add(A.FIRE,boom(120,32,.7,4.5),1.0,0,.2)
# the middle: warm hum, two small voices
h=A.OUT-A.CORE;m.add(A.CORE+.05,drone(h,hz(38)),.55,0,.4)
for i,n in enumerate((74,81,86)): m.add(A.CORE+.12+i*.07,bell(n,.9),.32,-.2+.2*i,.5)
m.add(A.CORE+.40,eep(.12,1050),.6,-.45,.2);m.add(A.CORE+.60,eep(.12,1240),.6,.45,.2)
def tug(t,up,g=1.):
    m.add(t,rub(.24,260,820) if up else rub(.26,520,170),.85*g,0,.15);m.add(t+.03,eep(.26,1050 if up else 880),.62*g,-.4,.2);m.add(t+.05,eep(.26,1260 if up else 1060),.62*g,.4,.2);m.add(t+.24,boing(180 if up else 120,.35),.4*g,0,.1)
tug(A.U1,True);m.gate(A.DN1-.06,A.DN1-.005,.01);tug(A.DN1,False,1.1);m.add(A.DN1,stab((38,44,50),.4),.95,0,.3);m.add(A.DN1,boom(140,38,.6,5),1.1,0,.2);tug(A.U2,True);tug(A.DN2,False)
# out: who is that?
m.add(A.OUT,whoosh(.62,400,3000),.9,0,.3);m.add(A.OUT,slide(.55,220,900,.01,9),.35,0,.3);m.add(A.OUT+.56,stab((62,66,69,74),.5),.85,0,.4);m.add(A.OUT+.56,boom(120,40,.6,5),.9,0,.2)
pulse(A.OUT+.60,A.TURN,50,.15,1.)
m.add(A.OUT+.62,quack(-.2,.16),.62,-.5,.3);m.add(A.OUT+.78,quack(-.5,.16),.62,.5,.3)
for t,p,k in((A.YA,-.5,-.2),(A.YB_,.5,-.5)): m.add(t,quack(k,.24,.35),.8,p,.2);tug(t,p<0,.75);m.add(t,boom(150,50,.35,8),.7,0,.1)
m.add(A.BOTH,quack(-.2,.5,.3),.70,-.5,.2);m.add(A.BOTH+.02,quack(-.5,.5,.3),.70,.5,.2);m.add(A.BOTH,rub(.62,200,1250),1.0,0,.15);m.add(A.BOTH+.05,eep(.55,1150),.5,0,.2);m.add(A.BOTH,rumble(.62),.6,0,.1)
m.add(A.TURN+.02,boing(150,.4),.7,0,.2);m.add(A.TURN+.02,whoosh(.75,500,2600),.85,0,.25);m.add(A.TURN+.05,slide(.72,260,1150,.01,9),.35,0,.2)
m.add(A.TEND-.36,glass(86,.6),.4,0,.3);m.add(A.TEND-.30,quack(-.1,.10),.45,-.3,.1);pulse(A.TEND-.20,A.TEND,50,.2,.8)
m.save(sys.argv[1] if len(sys.argv)>1 else 'a.wav')
