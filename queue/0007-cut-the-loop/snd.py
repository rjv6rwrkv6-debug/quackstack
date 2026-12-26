"""Sound for the film, locked to the clock in anim.py."""
import sys,numpy as np
import anim as A
from synth import *
m=Mix(A.TEND);RG=np.random.default_rng(8)
def saw_cut(d,f0,f1):   # a small motor biting into cardboard; pitch climbs through the lap
    u=tt(d);x=u/d;f=f0*(f1/f0)**x*(1+.03*np.sin(pi2*7*u)+.02*np.sin(pi2*23*u))
    mot=lowpass(np.tanh(1.6*saw(f,u,20)),900+1500*x,1.1);rasp=noise(u,2400+1200*x,1.1)*(.55+.45*np.sin(sweep(f*.5)));return fade(mot*.26+rasp*.34,.03,.02)
def groove(t0,t1,root,g=1.):
    t=t0;i=0;pat=[0,None,12,7,None,10,12,3]
    while t<t1-.05:
        n=pat[i%8]
        if n is not None: m.add(t,bass(root+n,.18,.9),.55*g,0,.02)
        if i%4==0: m.add(t,kick(),.6*g)
        if i%4==2: m.add(t,snare(),.36*g,.05,.08)
        m.add(t,hat(.03),(.22 if i%2 else .12)*g,.25)
        if i%2==0: m.add(t,mar(root+36+(0,3,7,10,12,10,7,3)[(i//2)%8],.22),.26*g,-.25,.12)
        i+=1;t+=.1425
def boing(d,a,b): u=tt(d);x=u/d;return fade(np.sin(sweep(a*(b/a)**x*(1+.25*np.exp(-u*5)*np.sin(pi2*12*u))))*np.exp(-u*2.8),.003,.05)*.55
def thud(t,g=1.): m.add(t,boom(140,46,.35,10),.9*g,0,.1);m.add(t,boing(.35,210,150),.45*g,.1,.1)
def laugh(t0,t1):
    t=t0;i=0
    while t<t1-.1: m.add(t,quack(-.12+.06*(i%4),.13),.62,0,.08);t+=np.pi/12.5;i+=1
C=[(0,A.C1,33,150,230),(A.S2,A.C2,35,140,300),(A.S3,A.C3,38,160,280),(A.S4,A.C4,40,170,380)]
for a,b,r,f0,f1 in C: groove(a,b-.02,r);m.add(a,saw_cut(b-a,f0,f1),.62,.05,.04)
m.add(A.TEND-.24,saw_cut(.24,140,150),.62,.05,.04)
# upside down on the twisted loop
for t in(4.1,4.65,5.2): m.add(t,quack(-.3+.1*(t>5),.13,.4),.6,.2,.1)
for t in(9.5,10.0,11.7,12.2): m.add(t,quack(-.25,.12,.35),.5,-.2,.1)
# one: two rings, as everybody thought
t=A.C1;m.add(t,snap(),1.,0,.2)
for j,n in enumerate((69,76)): m.add(t+.06+j*.13,glass(n,.9),.7,(-.4,.4)[j],.25)
m.add(t+.02,whoosh(.35,500,1500),.45,-.2,.05);thud(t+.45,.5);laugh(t+.52,A.IN2-.02);m.add(A.OUT1,whoosh(.32,1600,400),.5,-.4,.05)
# two: it stays one
thud(A.IN2+.30);m.add(A.S2-.06,boom(150,60,.2,14),.5)
t=A.C2;m.add(t,snap(),1.,0,.2);m.add(t+.06,quack(.2,.16,-.4),.7,0,.1);thud(t+.5,.5)
m.add(A.OPEN2+.02,slide(1.0,150,760,.03,7),.85,0,.2);m.add(A.OPEN2+.1,whoosh(.9,260,1300),.5,0,.1)
t=A.OPEN2+.95;m.add(t,boom(120,38,.7,5),1.1,0,.25);m.add(t,stab((57,63,69),.4),.7,0,.25);m.add(t,bell(81,1.4),.5,.2,.4)
m.add(A.OPEN2+1.46,quack(.3,.34,.15),1.0,0,.15);m.add(A.OUT2,whoosh(.32,400,1700),.5,.4,.05)
# three: the glued pair
thud(A.IN3+.30,1.1);m.add(A.S3-.05,boom(150,60,.2,14),.5)
t=A.C3;m.add(t,snap(),1.,0,.2);m.add(t+.02,squeak(.5,180,520),.6,0,.1);m.add(t+.05,stab((50,57,62),.3),.5,0,.1);m.add(t+.25,quack(-.3,.2,.4),.8,.1,.12)
u=tt(A.C4-A.S4);m.add(A.S4,fade(lowpass(saw(hz(33)*(2**(u/u[-1])),u,18),250+1500*(u/u[-1])**2,1.6)*(.1+.9*(u/u[-1])**1.5),.05,.01)*.5,.7,0,.1)
t=A.C4;m.add(t,snap(),1.3,0,.3);m.add(t,boom(160,30,1.1,3.4),1.6,0,.3);m.add(t+.01,crackle(.12,14,900,3200),.6,0,.1);m.add(t+.02,slide(.32,300,1700),.6,0,.15)
for j,q in enumerate((.12,.18,.24,.30)): m.add(t+q,boom(260-20*j,90,.12,24),.9,(-.4,.4,-.4,.4)[j],.05);m.add(t+q,mar(69+(0,4,7,12)[j],.5),.9,(-.4,.4,-.4,.4)[j],.2)
m.add(t+.32,stab((57,64,69,73),.5),.9,0,.3);m.add(t+.34,bell(81,1.8),.6,0,.45);thud(t+.42,.6)
m.add(t+1.62,quack(.45,.36,.35),1.0,0,.15)
m.add(A.OUT3,slide(.32,900,160,.02,10),.6,0,.1);thud(A.IN1+.30);m.add(A.IN1+.40,quack(-.2,.13,.4),.6,-.1,.1)
m.save(sys.argv[1])
