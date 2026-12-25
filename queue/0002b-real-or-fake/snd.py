"""Sound for the film, locked to the clock in anim.py."""
import sys,numpy as np
import anim as A
from synth import *
m=Mix(A.TEND);R=np.random.default_rng(8)
def yell(d,f): u=tt(d);x=u/d;return fade(np.tanh(2.5*lowpass(saw(f*(1+.45*np.sin(np.pi*x**.6)+.05*np.sin(pi2*17*u)),u,30),900+1700*np.sin(np.pi*x),2.5))*np.sin(np.pi*np.clip(x,0,1)**.4)**.7,.01,.06)*.5
def grunt(d=.16,f=95): u=tt(d);x=u/d;return fade(lowpass(saw(f*(1.15-.3*x),u,24),700+500*np.sin(np.pi*x),2)*np.sin(np.pi*x)**.6,.006,.03)*.7
def shear(g=1.):
    u=tt(.2);x=highpass(R.standard_normal(len(u)),3200)*np.where(u<.06,(u/.06)**2,np.exp(-(u-.06)*60))*.5
    return fade(x+np.where(u>.055,sum(np.sin(pi2*f*u)*np.exp(-(u-.055)*k) for f,k in((2350,45),(3870,60),(6300,90)))*.35,0),.001)*g
def drone(d,f,g=1.): u=tt(d);x=u/d;return fade(lowpass(saw(f,u,20)+saw(f*1.011,u,20)+saw(f*1.498,u,16)*.6,180+520*x,1.4)*(.25+.75*x),.15,.03)*.35*g
def trem(d,n,a=.3): u=tt(d);return fade(lowpass(sum(saw(hz(k),u,20) for k in n)/len(n),1900,1.)*(.55+.45*np.sin(pi2*13*u))*(a+(1-a)*u/d),.05,.03)*.4
def step(g=1.): return boom(95,38,.42,9)*g
def sneak(t0,t1,root,g=1.):
    pat=[0,None,7,None,3,None,6,5];t=t0;i=0
    while t<t1-.05:
        n=pat[i%8]
        if n is not None: m.add(t,pizz(root+n,.34),.75*g,-.12,.07)
        if i%2==1: m.add(t,pizz(root+24+(3 if i%4==1 else 0),.18),.22*g,.25,.10)
        if i%4==2: m.add(t,snap(),.20*g,.2,.10)
        i+=1;t+=.25
def laugh(t0,t1,pan):
    t=t0+.06;i=0
    while t<t1-.1: m.add(t,quack(-.12+.06*(i%4),.13),.70,pan,.10);t+=np.pi/12.5;i+=1
def pan_(t,d=.40): m.add(t-.02,whoosh(d,500,2600),.42,0,.1)
# 1. he hums while the jaws come closer
m.add(0,drone(1.5,hz(31)),.9,.2,.2)
for t,n in((.06,55),(.30,58),(.54,55),(.78,60)): u=tt(.2);m.add(t,fade(np.sin(pi2*hz(n)*u)*np.sin(np.pi*u/.2)**.6,.01,.03)+.4*grunt(.2,hz(n-12)),.30,-.3,.1)
for i,t in enumerate(A.SNAP): m.add(t-.06,shear(),.80+.15*i,.35-.1*i,.35);m.add(t,boom(150,60,.25,12),.35+.15*i,.3,.1)
m.add(1.08,quack(.9,.10,.4),.25,-.3,.1);m.add(1.70,yell(.52,250),.95,-.2,.2);m.add(1.70,stab((50,56,62,65),.5),.9,0,.3)
for i in range(6): u=tt(.05);m.add(2.22+i*.055,fade(np.sin(sweep(170*np.exp(-u*22)))*np.exp(-u*50)+.3*noise(u,600,1)*np.exp(-u*70),.001),.6,-.4-.08*i,.05)
pan_(A.P1)
def ta(t): m.add(t,sum(mar(k,.6) for k in(67,72,76))/2,.8,0,.2);m.add(t,clap(),.45,0,.15);m.add(t,pizz(43,.5),.8,0,.05)
for t in A.SNAPB: m.add(t-.06,shear(),.55,-.35,.08)
ta(3.42);laugh(3.86,4.60,.05);pan_(A.P2)
# 2. the spider comes down
m.add(4.95,trem(2.36-.55,(62,63,68)),.62,.1,.3)
for a,b,f in((4.96,5.45,900),(5.62,6.05,760),(6.2,6.72,640)): m.add(a,slide(b-a,f*1.25,f,.02,9),.32,.1,.25)
for i in range(17): u=tt(.03);m.add(5.0+i*.10+R.uniform(0,.03),fade(noise(u,2600+900*(i%2),4)*np.exp(-u*110),.001),.50,(-.3,.3)[i%2],.15)
for i in range(13): m.add(5.75+i*.072,pizz(79+(i%2),.06),.17+.01*i,-.3,.03)          # teeth
m.add(A.TOUCH,mar(84,.3),.75,-.1,.2);m.add(A.TOUCH+.10,squeak(.20,900,1500),.45,-.2,.1);m.add(A.TOUCH+.26,slide(.28,700,160),.6,-.2,.1)
m.add(7.28,boom(170,48,.45,8),1.1,.1,.12);m.add(7.28,grunt(.2,80),.5,.1,.1)
pan_(A.P3);ta(8.12);laugh(7.98,8.84,.2)
m.add(A.CIN+.02,whoosh(.25,300,900),.3,-.6,.05);m.add(A.CIN+.26,pizz(38,.6),1.0,-.3,.1);m.add(A.CIN+.30,grunt(.34,70),.85,-.4,.1)
m.add(9.56,gulp(-.2),.75,.2,.08);pan_(A.P4)
# 3. he knows this trick
sneak(10.45,12.95,41,.85)
for t in(10.62,10.86,11.2,11.44,11.9,12.15,13.98,14.2): m.add(t,step(),.55 if t<13 else .75,.6,.25)
u=tt(.75);x=u/.75;m.add(11.98,fade(lowpass(saw(150*(1.1+.5*np.sin(np.pi*x**.7)-.35*x),u,26),500+1100*np.sin(np.pi*x),2)*np.sin(np.pi*x)**.7,.03,.08),.55,0,.12)   # yawn
for i in range(5): u=tt(.05);m.add(A.DIN+.05+i*.2,fade(np.sin(sweep(330*np.exp(-u*20)))*np.exp(-u*55),.001),.5,-.6+.06*i,.05)
m.add(A.DIN+.87,quack(-.1,.22),.85,-.4,.1)
m.add(A.SEE,stab((49,55,61),.35),.8,0,.3);m.add(A.SEE+.02,quack(1.0,.12,.5),.45,.1,.1)
m.add(13.5,drone(1.85,hz(29)),1.25,.2,.3)
def heart(t,g): m.add(t,boom(78,46,.22,15),g,0,.03);m.add(t+.17,boom(70,42,.22,17),g*.7,0,.03)
for i,t in enumerate((13.65,14.2,14.68,15.08)): heart(t,.75+.12*i)
m.add(14.48,quack(-.3,.09,.2),.5,-.4,.08);m.add(14.76,quack(-.3,.09,-.1),.5,-.4,.08);m.add(15.12,gulp(.5),.7,.1,.1)
# mum
m.add(A.P5,whoosh(.85,300,1500),.40,0,.2)
u=tt(.09)
for i in range(3): m.add(16.05+i*.36,fade(np.sin(sweep(240*np.exp(-u*14)))*np.exp(-u*34)+.4*noise(u,1200,1.4)*np.exp(-u*80),.001),.8,-.2,.12)   # pin on the wing
m.add(16.74,power(33,.62),.95,0,.25);m.add(16.74,boom(140,36,.8,5),1.1,0,.2);m.add(16.74,clap(),.4,0,.2)
m.add(A.YELL-.28,slurp(.26,400,1500),.30,0,.1)
for k,g in((1.15,1.),(1.75,.8)): m.add(A.YELL,quack(k,.54,.15),1.35*g,0,.35)
m.add(A.YELL,boom(130,40,.6,5),.8,0,.2)
m.gate(A.OFF+.02,A.TEND-.03,.012)
m2=[(A.OFF,boom(170,32,.5,8),1.0,.0),(A.OFF,snap(),.9,.0)]
for t,x,g,p in m2: m.add(t,x,g,p,.12)
for i in range(6): u=tt(.05);m.add(A.OFF+.30+i*.115,fade(np.sin(pi2*2900*u)*np.sin(np.pi*u/.05)**2*np.sin(pi2*55*u),.002),.10,.5,.2)
m.add(A.OFF+.56,mar(91,.15),.22,0,.2);m.add(A.TEND-.05,snap(),.8,.5,.1)
m.save(sys.argv[1] if len(sys.argv)>1 else 'a.wav')
