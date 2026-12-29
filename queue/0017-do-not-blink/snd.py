"""Sound, locked to the clock in anim.py. While we look: a clock, his held breath and a very slow, deep breathing that nobody explains. In the dark: his feet."""
import sys,numpy as np
import anim as A
from synth import *
m=Mix(A.TEND);R=np.random.default_rng(17)
def tick(p=2100,g=1.): u=tt(.06);return fade(np.sin(pi2*p*u)*np.exp(-u*110)+.5*noise(u,p*1.7,3)*np.exp(-u*140),.001)*g
def step(p=1.): u=tt(.09);return fade(np.sin(sweep(p*(120+190*np.exp(-u*60))))*np.exp(-u*42)+.5*noise(u,1100*p,1.2)*np.exp(-u*90),.001)
def snore(d,inh=1,g=1.):   # breath of something very big
    u=tt(d);x=u/d;f=(52+16*np.sin(np.pi*x)) if inh else (40-6*x);fl=(.5+.5*np.sign(np.sin(pi2*(27 if inh else 19)*u))*.9);y=noise(u,(190+170*np.sin(np.pi*x)) if inh else (300-140*x),1.3)*(.45+.75*lowpass(fl,220,.7))+.45*lowpass(saw(f,u,18),260,1.2)*fl
    return fade(np.tanh(1.6*y)*np.sin(np.pi*x)**.7,.03,.06)*.7*g
def shutter(d,big=0.): u=tt(d+.10);return fade(noise(u,700*np.exp(-u*9)+160,1.1)*np.exp(-((u-d*.8)/.05)**2)*1.1+np.sin(sweep(60+80*np.exp(-u*20)))*np.exp(-((u-d)/.07)**2)*(.5+big),.002)
def teeth(g=1.): u=tt(.20);return fade((np.sin(pi2*1240*u)*np.exp(-u*60)+np.sin(pi2*2110*u)*np.exp(-u*85)+.8*noise(u,2600,1.4)*np.exp(-u*70)+1.2*np.sin(sweep(70+190*np.exp(-u*40)))*np.exp(-u*18)),.001)*g
def yelp(d,f,g=1.): u=tt(d);x=u/d;return fade(np.tanh(2.*lowpass(saw(f*(1+.4*np.sin(np.pi*x**.6)+.05*np.sin(pi2*17*u)),u,30),1100+1700*np.sin(np.pi*x),2.2))*np.sin(np.pi*np.clip(x,0,1)**.4)**.7,.01,.06)*.40*g
def screech(d,f): u=tt(d);x=u/d;return fade(np.tanh(1.6*(np.sin(sweep(f*(1.1-.25*x)*(1+.03*np.sin(pi2*41*u))))+.6*noise(u,f*1.6,4)))*(1-x)**.7,.003,.02)*.40
def drone(d,root): u=tt(d);x=u/d;return fade(lowpass(sum(saw(hz(n)*k,u,16) for n in(root,root+1,root+6) for k in(.996,1.004))/6,260+520*x,1.)*(.35+.65*x),.15,.06)*.55
def drip(): u=tt(.12);return fade(np.sin(sweep(700+900*(u/.12)**2))*np.exp(-u*30),.002)*.6
def runs(a,b,n,p):
    for i in range(n): m.add(a+(b-a)*i/n,step(p*(1.12 if i%2 else 1)),.95+.1*i/n,(-.35 if i%2 else .35),.12)
O=[0]+A.OPEN;S=A.SHUT
# the looks: clock, tension one step higher each time, the breathing under it
for k in range(6):
    a=O[k];b=S[k] if k<5 else A.BITE+.5
    m.add(a+.02,drone(b-a,38+k*2),.55+.09*k,0,.25);n=int((b-a)/.24)
    for i in range(n): m.add(a+.10+i*.24,tick(2100 if i%2 else 1500),.20+.02*k,.4 if i%2 else -.4,.2)
    m.add(a,snore(b-a-.05,1,.55+.16*k),.75,0,.12)
m.add(.80,shutter(.12),.35,0,.1);m.add(.80,stab((50,56),.16),.28,0,.2)
# the dark: jaws, feet, and the brake
for k,(a,d,o) in enumerate(zip(S,A.DS,A.OPEN)):
    m.add(a,shutter(d,.3+.12*k),.9,0,.1);m.add(a+d*.9,teeth(.22+.12*k),.55,0,.15)
    if k!=2: runs(a+.09,o-.01,6,1+.05*k)
    m.add(o,screech(.13,1500+130*k),.55,.1,.12);m.add(o,stab((49+k,55+k,60+k),.20),.62,0,.25);m.add(o,shutter(.03),.4,0,.05)
# 1 tiptoe wobble, 2 in the air, 3 flat
for i in range(3): m.add(2.25+i*.24,squeak(.12,700+90*i,900+90*i),.22,.2,.1)
m.add(3.72,slide(.22,900,520,.03,14),.42,0,.12);m.add(4.05,slide(.36,520,1200,.03,17),.40,0,.12)
u=tt(.13);m.add(A.SHUT[2]+.10,fade(np.sin(sweep(1500*np.exp(-u*9)))*.3,.003,.01),.8,0,.1);m.add(A.THUD,boom(150,34,.55,6),1.35,0,.2);m.add(A.THUD,slurp(.12,1400,300),.7,0,.1);m.add(A.THUD+.02,clap(),.35,0,.2)
for i in range(4): m.add(A.OPEN[2]+.05+i*.16,pizz(60-i*3,.25),.36*(1-.15*i),.1,.1)
m.add(5.62,mar(74,.3),.3,0,.1);m.add(5.80,mar(70,.3),.3,0,.1)
# 4 the wrong side: he sees it
m.add(6.90,slide(.16,500,360,.01,9),.35,0,.1)
for i,n_ in enumerate((58,57,51)): m.add(7.00+i*.11,mar(n_,.4)+.5*pizz(n_-12,.4),.5,0,.12)
for t in(5.5,6.9,8.6): m.add(t,drip(),.5,.5,.35)
# 5 the drawing, and the teeth
m.add(A.OPEN[4]+.02,bell(84,.8),.5,0,.25);m.add(A.OPEN[4]+.12,bell(91,.8),.45,0,.25)
for i in range(6): m.add(8.25+i*.17,tick(900,1.),.34,.35,.05)
u=tt(A.YANK-A.BITE);x=u/u[-1];m.gate(A.BITE-.02,A.BITE+.02,.01)
m.add(A.BITE,snore(A.YANK-A.BITE+.1,0,1.5),1.25,0,.2);m.add(A.BITE,stab((36,42,47,53),.55),1.,0,.35);m.add(A.BITE+.05,fade(noise(u,240*6**x,1.3)*x**1.6,.02,.02),.55,0,.2)
for i in range(8): m.add(A.BITE+.05+i*.08,kick(.16),.28+.05*i,0,.05)
m.add(A.GRAB-.02,clap(),.8,0,.1);m.add(A.GRAB,yelp(.24,720),.75,0,.12);m.add(A.YANK,whoosh(.40,500,3400),1.1,0,.15);m.add(A.YANK,slide(.32,280,1500,.01,9),.55,0,.1);m.add(A.WHIP,whoosh(.24,2600,500),.9,0,.15)
# outside
m.gate(A.SNAP-.025,A.SNAP-.004,.004);m.add(A.SNAP,boom(170,30,.9,4),1.5,0,.25);m.add(A.SNAP,teeth(1.3),1.1,0,.25);m.add(A.SNAP,clap(),.6,0,.3)
c=.84
for i in range(2): t=A.SNAP+.12+i*c;m.add(t,snore(c/2,1,1.1),.95,0,.15);u=tt(c/2-.03);m.add(t+c/2,fade(np.sin(sweep(880*(1+.10*np.sin(np.pi*u/u[-1])+.012*np.sin(pi2*7*u))))*np.clip(np.sin(np.pi*u/u[-1]),0,1)**.7,.02,.04)*.35,.6,.2,.2)
for i,n_ in enumerate((79,76,72,79,76,72,74,71)): m.add(A.SNAP+.22+i*.17,bell(n_,.7),.32,-.2+.05*i,.3)
for i in range(3): u=tt(.17);m.add(A.SNAP+.32+i*.42,fade(noise(u,1500,1.)*np.sin(np.pi*u/.17),.01,.02),.30,-.3,.05)
m.gate(A.POP-.03,A.POP-.004,.006);u=tt(.05);m.add(A.POP,fade(np.sin(sweep(500+2600*u/.05))*np.exp(-u*40),.001)*1.0,1.1,.1,.2);m.gate(A.POP+.055,A.WAKE-.002,.004)
m.add(A.WAKE,stab((38,44,50,56),.42,5200),1.1,0,.3);m.add(A.WAKE+.10,tick(1500),.4,0,.2);m.add(A.WAKE+.28,tick(2100),.4,0,.2);m.add(A.WAKE+.05,snore(.38,0,1.2),.7,0,.1)
u=tt(.42);x=u/.42;m.add(A.LUNGE-.10,fade(np.tanh(2.4*(svf(saw(95*(1+.5*np.sin(np.pi*x)),u,40),600+900*np.sin(np.pi*x),2.5,sr,0)+noise(u,800+0*u,.8)*.6))*np.sin(np.pi*np.minimum(1,x*1.02))**.5,.01,.04),1.15,0,.2);m.add(A.LUNGE+.02,yelp(.24,900),.6,-.2,.1);m.add(A.LUNGE,whoosh(.30,400,2400),.7,0,.1)
m.gate(A.GULP+.055,A.GULP+.075,.008);m.add(A.GULP+.08,teeth(1.1),1.,0,.2);m.add(A.GULP+.08,boom(140,34,.4,8),1.1,0,.15);m.add(A.GULP+.22,gulp(2),.8,0,.1)
m.add(A.REOPEN,shutter(.03),.4,0,.05);m.add(A.REOPEN+.02,stab((49,55,60),.20),.5,0,.25)
if __name__=='__main__': m.save(sys.argv[1] if len(sys.argv)>1 else 'a.wav')
