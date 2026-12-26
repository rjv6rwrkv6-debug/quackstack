"""Sound for the film, locked to the clock in anim.py."""
import sys,numpy as np
import anim as A
from synth import *
m=Mix(A.TEND);R=np.random.default_rng(9)
def baa(d=.45,f=330,g=1.):
    u=tt(d);x=u/d;v=1+.05*np.sin(pi2*13*u);y=saw(f*(1.08-.18*x)*v,u,26);y=svf(y,900+500*np.sin(np.pi*x),4,sr,0)+.5*svf(y,2300+0*u,5,sr,0);return fade(np.tanh(2*y)*(.62+.38*np.sin(pi2*13*u))*np.sin(np.pi*np.clip(x,0,1)**.6)**.6,.015,.05)*.42*g
def buzz(d): u=tt(d);x=u/d;return fade(lowpass(saw(118*(1+.10*np.sin(pi2*3.1*u)+.12*x),u,40)+.5*saw(236*(1+.1*np.sin(pi2*3.1*u)),u,20),2600,1.2)*(.8+.2*np.sin(pi2*31*u)),.03,.05)*.30
def growl(d,f=62,g=1.): u=tt(d);x=u/d;y=saw(f*(1+.06*np.sin(pi2*5*u)),u,40)*(.55+.45*np.sin(pi2*27*u));return fade(np.tanh(2.2*lowpass(y,1000+1100*np.sin(np.pi*x),1.6)),.06,.08)*.45*g
def roar(d):
    u=tt(d);x=u/d;f=(150-70*x)*(1+.05*np.sin(pi2*23*u));y=saw(f,u,40)*(.6+.4*np.sin(pi2*37*u))+.8*noise(u,700-350*x,1.1);return fade(np.tanh(2.6*lowpass(y,2600-1500*x,1.6))*np.minimum(1,(1-x)*3)**.8,.03,.12)*.62
def scream(d,f): u=tt(d);x=u/d;return fade(np.tanh(2.4*lowpass(saw(f*(1+.35*np.sin(np.pi*x**.6)+.05*np.sin(pi2*17*u)),u,30),1000+1700*np.sin(np.pi*x),2.4))*np.sin(np.pi*np.clip(x,0,1)**.4)**.7,.01,.06)*.45
def drone(d,f,g=1.): u=tt(d);x=u/d;return fade(lowpass(saw(f,u,20)+saw(f*1.011,u,20)+saw(f*1.498,u,16)*.6,180+520*x,1.4)*(.25+.75*x),.15,.03)*.35*g
def tick(p=1700): u=tt(.05);return fade(np.sin(pi2*p*u)*np.exp(-u*95),.001)
def step(): u=tt(.05);return fade(np.sin(sweep(170*np.exp(-u*22)))*np.exp(-u*50)+.3*noise(u,600,1)*np.exp(-u*70),.001)
def sneak(t0,t1,root,g=1.,dt=.25):
    pat=[0,None,7,None,3,None,6,5];t=t0;i=0
    while t<t1-.05:
        n=pat[i%8]
        if n is not None: m.add(t,pizz(root+n,.34),.8*g,-.12,.07)
        if i%2==1: m.add(t,pizz(root+24+(3 if i%4==1 else 0),.18),.24*g,.25,.10)
        if i%4==2: m.add(t,snap(),.22*g,.2,.10)
        i+=1;t+=dt
# 1. the obvious one
sneak(0,A.CL1,41);m.add(0,growl(.55),.42,.15,.2);m.add(A.POINT-.10,whoosh(.18,500,2200),.4,0,.08);m.add(A.POINT,stab((50,56,62),.3),.7,0,.25);m.add(A.POINT+.04,quack(1.1,.12,.2),.55,-.4,.1);m.add(.80,baa(.34,430),.55,0,.12)
def shear(a,b,pan):
    m.add(a,buzz(b-a+.04),.85,pan,.08)
    for i in range(int((b-a)/.09)): u=tt(.03);m.add(a+.05+i*.09,fade(noise(u,2600+900*(i%2),4)*np.exp(-u*110),.001),.45,pan+(-.2,.2)[i%2],.1)
    m.add(a,slide(b-a,200,900,.02,9),.22,pan,.15)
shear(A.CL1,A.BALD,0);m.add(A.CL1+.15,baa(.62,520),.62,0,.15)
m.add(A.BALD,boom(170,48,.45,8),1.0,0,.15);m.add(A.BALD,clap(),.5,0,.2)
for i,n in enumerate((58,57,56,51)): m.add(A.BALD+.22+i*.17,mar(n,.5)+.5*pizz(n-12,.5),.62,0,.15)
for i in range(6): m.add(2.98+i*.15,baa(.11,300-10*i),.42,-.35,.08)     # number one laughs, in a wolf's voice
for i in range(6): m.add(3.0+i*.15,growl(.10,95),.42,-.25,.1)
sneak(3.05,A.KICK-.1,41,.6)
# 2. the lamp moves, the shadows move
m.add(A.KICK,boom(150,60,.3,10),.8,-.3,.1);m.add(A.KICK,snap(),.6,-.3,.1)
u=tt(1.0);m.add(A.KICK+.02,fade(noise(u,500+900*np.sin(np.pi*u),3)*(.6+.4*np.sin(pi2*18*u))*np.sin(np.pi*u)**.5,.02,.05),.38,0,.15);m.add(A.KICK+.05,slide(.95,620,210,.015,7),.40,0,.25)
m.add(A.ARR,stab((49,55,61),.45),.95,0,.3);m.add(A.ARR,boom(90,36,.6,6),.9,0,.15);m.add(A.ARR+.28,gulp(-.3),.6,-.2,.08)
for i in range(4): m.add(A.ARR+.14+i*.14,tick(1500+90*i),.25,.2,.05)
shear(A.CL2,A.WOLF,-.2);m.add(A.CL2+.1,drone(.70,hz(33)),.8,0,.2)
m.add(A.WOLF,boom(170,48,.5,8),1.05,0,.15)
for i,n in enumerate((60,64,67,72)): m.add(A.WOLF+.10+i*.085,mar(n,.6)+.3*bell(n,.6),.62,0,.2)
m.add(A.WOLF+.10,clap(),.45,0,.15);m.add(A.WOLF+.44,stab((60,64,67,72),.4),.55,0,.2)
for i in range(3): m.add(A.WOLF+.30+i*.33,quack(.7,.13,.3),.5,-.3,.1)
# 3. wait
m.add(A.LOOK-.05,whoosh(.42,500,1900),.38,0,.12);m.add(7.62,growl(.35,80),.5,.2,.1);sneak(A.LOOK+.42,8.95,41,1.05)
m.add(8.95,stab((48,54,60),.4),.8,0,.3);m.add(9.12,tick(900),.4,0,.1);m.add(A.MASK-.02,squeak(.12,500,1500),.5,-.2,.08);m.add(A.MASK,mar(84,.3),.5,-.2,.2);m.add(A.MASK+.02,slide(.7,900,300,.03,12),.35,-.3,.15);m.add(A.MASK+.30,baa(.36,410),.7,-.2,.12)
m.add(A.MASK+.6,drone(1.5,hz(29)),1.1,0,.25);m.add(A.JAW,growl(1.0,70),1.0,.2,.15)
for i in range(9): m.add(A.JAW+.35+i*.07,pizz(80+(i%2),.06),.22,-.3,.03)
m.gate(A.GROWL-.03,A.GROWL,.008)
m.add(A.GROWL,boom(70,28,.8,4),1.2,0,.2);m.add(A.GROWL,growl(.85,41),1.25,.6,.3);m.add(A.GROWL+.22,quack(1.2,.10,.5),.4,-.1,.08)
m.add(A.PAN,whoosh(.45,400,1700),.45,.2,.12)
for i,n in enumerate((79,76,79)): m.add(12.10+i*.17,mar(n,.4),.55,.2,.2)
m.add(12.5,tick(1200),.3,.2,.1)
u=tt(A.POP-A.SWELL);x=u/u[-1];m.add(A.SWELL,fade(np.tanh(2*np.sin(sweep(130*3.2**x*(1+.07*np.sin(pi2*(8+14*x)*u)))))*(.35+.65*x),.02,.01),.38,.2,.1);m.add(A.SWELL,drone(A.POP-A.SWELL,hz(35)),.9,0,.2)
# number three
m.add(A.POP,boom(190,30,.8,5),1.25,0,.2);m.add(A.POP,clap(),.8,0,.25);m.add(A.POP,whoosh(.35,2600,500),.5,0,.1)
m.add(A.POP+.36,roar(1.32),1.3,.15,.3);m.add(A.POP+.36,power(28,1.2),.55,0,.2)
m.add(A.HUG-.40,scream(.55,420),.55,-.35,.15);m.add(A.HUG,step(),.9,-.4,.1);m.add(A.HUG+.05,baa(.8,480),.5,-.45,.15)
m.gate(A.OUT+.03,A.ON-.02,.012)
def late(t,x,g,p=0.,rv=.1): m.add(t,x,g,p,rv)
late(A.OUT,snap(),1.);late(A.OUT,boom(160,40,.3,12),.7)
for i in range(11): late(A.OUT+.20+i*.045,step(),.55+.03*(i%3),-.4+.09*i)
late(A.OUT+.30,squeak(.16,700,1300),.40,.2);late(A.OUT+.58,slurp(.14,500,1900),.35,-.2)
for i in range(2): late(A.OUT+.76+i*.09,tick(2100+300*i),.35,.1)
late(A.ON,snap(),1.);sneak(A.ON,A.TEND,41,.9);late(A.ON+.35,(lambda u:fade(np.sin(sweep(1150+160*np.sin(pi2*3.4*u)))*np.sin(np.pi*u/.5)**.5,.03,.05))(tt(.5)),.13,.25,.2)
m.save(sys.argv[1] if len(sys.argv)>1 else 'a.wav')
