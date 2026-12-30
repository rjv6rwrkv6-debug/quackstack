"""Sound, locked to the clock in anim.py. Its roar climbs with every number, until it is plainly a shriek; two silences: behind the sound barrier, and when the tank is empty."""
import sys,numpy as np
import anim as A
from synth import *
m=Mix(A.TEND);R=np.random.default_rng(20);BT=A.TEND/144   # a sixteenth: twelve bars, so the beat has no seam
def scream(d,f): u=tt(d);x=u/d;return fade(np.tanh(2.2*lowpass(saw(f*(1+.35*np.sin(np.pi*x**.6)+.05*np.sin(pi2*15*u)),u,26),1300+1700*np.sin(np.pi*x),2.2))*np.sin(np.pi*np.clip(x,0,1)**.45)**.7,.008,.06)*.42
def bellow(d,f,sh=0.):   # sh 0: a roar, 1: a shriek
    u=tt(d);x=u/d;ff=f*(1+.45*np.sin(np.pi*x**.7))*(1+.05*np.sin(pi2*27*u));y=saw(ff,u,40);k=1+.9*sh
    return fade(np.tanh(2.*(svf(y,k*(430+420*np.sin(np.pi*x)),3.,sr,0)+.7*svf(y,k*(1050+300*np.sin(np.pi*x)),3.,sr,0)+(.45-.25*sh)*noise(u,700,.9)))*np.sin(np.pi*np.clip(x,0,1)**.6)**.6,.012,.06)*.62
def engine(d,a,b): u=tt(d);f=a*(b/a)**(u/d);return fade(lowpass(np.tanh(2*saw(f,u,24)),500+f*5,1.3)*(1+.3*np.sin(sweep(f/4))),.01,.02)*.5
def heart(t,g=1.): m.add(t,kick(.24),g,0,.05);m.add(t+.13,kick(.18),.65*g,0,.05)
def beat(a,b,root,g=1.):
    for i in range(int(np.ceil(a/BT-1e-6)),int(b/BT+1e-6)):
        t=i*BT;m.add(t,bass(root+(0,0,12,0,3,0,10,12)[i%8],BT*1.1),.62*g,0,.03)
        if i%2==0: m.add(t,kick(.2),.6*g,0,.02)
        if i%4==2: m.add(t,snare(.15),.55*g,0,.08)
        m.add(t,hat(.04),.30*g,.2,0)
def step(t,g=1.): m.add(t,boom(95,34,.26,14),g,0,.08)
# the chase: every number a gear higher
beat(0,A.CC,38);beat(A.CC,A.BOOM-.03,41)
hs=[0]+A.SCR
for i,h in enumerate(hs):
    m.add(h-(0 if i==0 else .08),bellow(.52,(88,96,112,132,160,196,236)[i],i/6),1.05,.1,.2)
    if i: m.add(h,boom(130+10*i,38,.45,7),.75,0,.1);m.add(h,stab((50+2*i,57+2*i,62+2*i),.2),.6,0,.2);m.add(h,whoosh(.40,500+150*i,2600+500*i),.75,0,.12)
    e=(A.SCR+[A.BOOM])[i];f=70*1.42**i;m.add(h,engine(e-h,f,f*1.36),.36,-.2,.05)
for h,f in((.02,760),(A.S2+.05,820),(A.S3+.05,900),(A.S5+.05,1000)): m.add(h,scream(.40,f),.75,-.35,.15)
for i in range(9): step(.25*i,.6)
d=A.BOOM-A.S6;u=tt(d);x=u/d;m.add(A.S6,fade(noise(u,500*12**x,1.2)*x**1.5,.02,.004),1.1,0,.1)
# the sound barrier: one bang, and then the world is behind him
m.gate(A.BOOM-.03,A.BOOM-.002,.004);m.add(A.BOOM,boom(210,24,1.1,3.6),2.0,0,.35);m.add(A.BOOM,clap(),1.2,0,.4);m.add(A.BOOM,stab((26,38,45),.6,5200),1.1,0,.35);m.add(A.BOOM,whoosh(.5,5200,300),1.1,0,.2)
d=A.TURN-A.BOOM-.35;u=tt(d);m.add(A.BOOM+.35,fade(noise(u,420+80*np.sin(pi2*.9*u),.8),.25,.2),.16,0,.1)
m.add(A.BACK,squeak(.10,700,1100),.55,-.1,.1);m.add(A.NOB+.03,mar(76),.6,-.1,.25);m.add(A.NOB+.13,mar(81),.6,.1,.25);m.add(A.NOB+.23,mar(88),.6,0,.3)
# somebody is out of breath over there
for i in range(3): u=tt(.17);m.add(A.CF+.22+i*.24,fade(noise(u,900-300*(i%2),1.6)*np.sin(np.pi*u/.17),.01,.03),.40+.15*i,.1,.2)
m.add(A.SEE,squeak(.09,1200,2000),.7,-.1,.1);heart(A.SEE+.06,.8);heart(A.TURN-.10,1.)
m.gate(A.TURN+.18,A.TURN+.24,.02);m.add(A.TURN+.26,glass(86),.5,0,.3);d=.16;u=tt(d);m.add(A.HIT-d,fade(noise(u,500*9**(u/d),1.4)*(u/d)**1.4,.01,.004),1.0,0,.1)
m.add(A.HIT,boom(190,26,1.,4),1.9,0,.3);m.add(A.HIT,clap(),1.,0,.3);m.add(A.HIT,stab((38,45,51,57),.5,5200),1.1,0,.3);m.add(A.HIT+.01,bellow(.72,330,1.),1.5,.1,.35);m.add(A.HIT+.06,scream(.5,980),.6,-.3,.25)
# once round
beat(A.WIDE,A.PUFF,45,.9)
for i in range(12): step(A.WIDE+i*.192*.5*2,.45)
for i in range(4): m.add(A.WIDE+.05+i*.42,bellow(.36,300+20*(i%2),1.),.62,.6*np.sin(i*1.9),.35)
d=A.PUFF-A.WIDE;m.add(A.WIDE,engine(d,560,640),.16,0,.1);m.add(A.WIDE,fire(d),.30,0,.1)
# empty tank
d=A.HOME-A.PUFF+.10;m.add(A.PUFF,engine(d,600,46),.65,0,.1)
for i in range(4): m.add(A.PUFF+.12+i*(.12+.03*i),chomp(i),.7,(-.2,.2)[i%2],.1)
m.add(A.HOME+.12,slide(.40,760,300,.02,8),.45,0,.2);m.add(A.PHEW,mar(76),.5,-.1,.25);m.add(A.PHEW+.14,mar(72),.5,.1,.25)
for i in range(6): step(A.HOME+.30+i*.25,.35+.20*i)   # it comes nearer
heart(A.SHADE+.12,.7);u=tt(.10);m.add(A.SHADE+.28,squeak(.10,900,1500),.6,-.2,.1)
d=.30;u=tt(d);m.add(A.S0-.06-d,fade(noise(u,300*9**(u/d),1.3)*(u/d)**1.5,.02,.01),.8,0,.1)
m.add(A.S0-.04,bellow(.42,84),1.25,.1,.2);m.add(A.S0,boom(150,34,.4,8),1.2,0,.15);m.add(A.S0,stab((38,44,50),.25),.8,0,.2);beat(A.S0+.02,A.TEND,38)
if __name__=='__main__': m.save(sys.argv[1] if len(sys.argv)>1 else 'a.wav')
