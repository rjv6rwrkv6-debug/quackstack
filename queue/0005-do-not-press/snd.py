"""Sound for the film, locked to the clock in anim.py."""
import sys,numpy as np
import anim as A
from synth import *
m=Mix(A.TEND);R=np.random.default_rng(8)
def yell(d,f): u=tt(d);x=u/d;return fade(np.tanh(2.5*lowpass(saw(f*(1+.45*np.sin(np.pi*x**.6)+.05*np.sin(pi2*17*u)),u,30),900+1700*np.sin(np.pi*x),2.5))*np.sin(np.pi*np.clip(x,0,1)**.4)**.7,.01,.06)*.5
def grunt(d=.16,f=95): u=tt(d);x=u/d;return fade(lowpass(saw(f*(1.15-.3*x),u,24),700+500*np.sin(np.pi*x),2)*np.sin(np.pi*x)**.6,.006,.03)*.7
def press(g=1.):
    u=tt(.16);c=fade(np.sin(sweep(260*np.exp(-u*26)+70))*np.exp(-u*24)+.5*noise(u,1900,1.5)*np.exp(-u*90),.001);return c*g
def boing(d,a,b): u=tt(d);x=u/d;return fade(np.sin(sweep(a*(b/a)**x*(1+.22*np.exp(-u*5)*np.sin(pi2*13*u))))*np.exp(-u*2.6)+.25*np.sin(2*sweep(a*(b/a)**x)),.003,.05)*.55
def groove(t0,t1,root,g=1.):
    t=t0;i=0;pat=[0,None,7,12,None,7,3,5]
    while t<t1-.06:
        n=pat[i%8]
        if n is not None: m.add(t,bass(root+n,.20,.8),.50*g,0,.02)
        if i%4==0: m.add(t,kick(),.50*g)
        if i%4==2: m.add(t,snare(),.34*g,.05,.08)
        m.add(t,hat(.035),(.20 if i%2 else .10)*g,.25)
        if i%2==1: m.add(t,mar(root+36+(0,3,7,10)[(i//2)%4],.2),.20*g,-.25,.10)
        i+=1;t+=.15
def laugh(t0,t1):
    t=t0+.05;i=0
    while t<t1-.12: m.add(t,quack(-.12+.06*(i%4),.13),.66,-.25,.08);t+=np.pi/12.5;i+=1
P=A.PRESS
for i,t in enumerate(P[:8]): m.add(t,press(),1.15,-.2,.08);m.add(t+.01,boom(150,50,.35,10),.7,0,.05)
for i,(a,b) in enumerate(zip(P[:4],P[1:5])): groove(a+.15,b-.40,(33,33,36,38)[i],.85);m.add(b-.42,whoosh(.36,500,1700),.28,-.2,.05)
m.add(0,slide(.25,900,420),.35,-.2,.05)
# 1 head, 2 tiny, 3 tall, 4 balloon
t=A.HEAD;m.add(t+.02,boing(.75,120,240),1.1,.3,.12);m.add(t+.06,yell(.55,170),.75,.3,.15);laugh(t+.60,A.TINY-.44)
t=A.TINY;m.add(t+.02,slide(.30,1400,3000,.03,20),.5,.3,.1);m.add(t+.02,squeak(.25,500,1700),.5,.3,.1)
for i in range(4): m.add(t+.42+i*.242,yell(.15,760+60*(i%2)),.42,.4,.08)
laugh(t+.66,A.TALL-.44)
t=A.TALL;m.add(t+.02,slide(.75,170,1150,.02,9),.9,.3,.15);m.add(t+.02,squeak(.55,160,520),.6,.3,.1);m.add(t+1.10,yell(.40,330),.55,.3,.35);laugh(t+1.22,A.BALL-.44)
t=A.BALL;u=tt(.5);m.add(t+.02,squeak(.5,130,330),1.0,.2,.1);m.add(t+.02,fade(noise(u,500+1400*u,1.2)*(u/.5),.02,.01),.35,.2,.05);m.add(t+.75,boing(.9,300,520),.35,.2,.3);laugh(t+1.0,A.MUL[0]-.42)
# copies
for i,t in enumerate(A.MUL):
    for j,n in enumerate((0,4,7,12)[:i+1]): m.add(t+.02+j*.035,glass(67+n+2*i,.5),.45,(-.4,.4,-.2,.2)[j],.2);m.add(t+.05+.02*j,yell(.30,190+37*j+15*i),.42,(-.5,.5,-.2,.3)[j],.12)
    m.add(t,stab((45+i*2,52+i*2,57+i*2),.25),.45,0,.1)
laugh(A.MUL[-1]+.2,A.LOOK+.02)
# they all look at you
m.add(A.LOOK,snap(),1.,0,.4);m.add(A.LOOK,boom(80,38,.7,5),.9,0,.3);m.add(A.LOOK+.42,grunt(.5,62),.8,0,.25)
u=tt(1.9);m.add(A.LOOK+.2,fade(lowpass(saw(hz(28),u,18)+saw(hz(28)*1.012,u,18),180+260*u,1.4)*(.3+.4*u),.2,.02)*.4,.8,0,.2)
for i,t in enumerate(A.STEP): m.add(t,boom(110,30,.6,6),1.2+.12*i,0,.25);m.add(t,noise(tt(.12),500,1)*np.exp(-tt(.12)*40),.8,0,.2)
m.add(10.55,gulp(-.1),.75,-.2,.08);m.add(10.95,quack(-.5,.10,.5),.6,-.2,.08)
# panic
for i,t in enumerate(A.MASH):
    m.add(t,press(),1.,-.2,.05);m.add(t,kick(),.8);m.add(t+.01,quack(-.25+.05*(i%3),.10,.3),.8,-.2,.06);m.add(t+.01,stab((50+i,57+i,62+i),.13),.7,0,.05);m.add(t+.02,boing(.15,200+60*(i%3),500),.4,.3,.05)
# the big one
t=A.GIANT;m.add(t,press(),1.1);m.add(t,boom(150,27,1.5,2.6),1.6,0,.35);m.add(t+.03,yell(.62,62),1.25,0,.3);m.add(t+.05,power(28,.8),.6,0,.2)
m.add(t+.72,grunt(.42,48),.95,.1,.25);m.add(t+1.52,grunt(.22,58),.8,.1,.2);m.add(t+1.75,gulp(-.1),.65,-.2,.08)
for i,q in enumerate((13.5,13.85,14.15)): m.add(q,boom(78,46,.22,15),.7+.1*i,0,.03);m.add(q+.13,boom(70,42,.2,17),.5+.1*i,0,.03)
t=A.BOOP;m.add(t,press(),1.3);m.add(t-.01,quack(-.7,.12,-.5),1.,-.2,.08);m.add(t+.01,squeak(.14,700,1500),.7,-.2,.1);m.add(t,boom(150,45,.4,9),1.)
t=A.SWAP;m.add(t,stab((57,64,69,73),.35),.9,0,.2);m.add(t,slide(.28,300,1100),.5,0,.15);m.add(t+.32,quack(.9,.12,.5),.5,.3,.1);m.add(A.TEND-.36,whoosh(.36,400,1500),.4,-.2,.05);m.add(A.TEND-.34,yell(.30,210),.5,-.2,.08)
m.save(sys.argv[1])
