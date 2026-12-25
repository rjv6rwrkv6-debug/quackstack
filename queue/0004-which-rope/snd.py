"""Sound for the film, locked to the clock in anim.py."""
import sys,os,numpy as np
import anim as A
import synth as y
from synth import *
m=Mix(A.TEND);S=A.S;h1,h2,h3=(A.HIT[k] for k in('cactus','anvil','whale'));R=np.random.default_rng(8)
def snip(g=1.):   # two blades: a scrape and a click
    u=tt(.16);x=highpass(R.standard_normal(len(u)),3800)*np.where(u<.055,(u/.055)**2,np.exp(-(u-.055)*70))*.5
    return fade(x+np.where(u>.05,sum(np.sin(pi2*f*u)*np.exp(-(u-.05)*k) for f,k in((3150,60),(4870,75),(7300,95)))*.35,0),.001)*g
def snap_(): u=tt(.2);return fade(noise(u,1400,1.4)*np.exp(-u*45)+.8*np.sin(sweep(420*np.exp(-u*9)))*np.exp(-u*22),.001)
def clang(d=1.6): u=tt(d);return fade(sum(a*np.sin(pi2*f*u)*np.exp(-u*k) for f,a,k in((523,.5,3),(1187,.6,4),(1963,.5,5),(2741,.35,7),(4210,.25,10),(6120,.15,16))),.001)*.5
def crocyell(d,f): u=tt(d);x=u/d;return fade(np.tanh(2.5*lowpass(saw(f*(1+.45*np.sin(np.pi*x**.6)+.05*np.sin(pi2*17*u)),u,30),900+1700*np.sin(np.pi*x),2.5))*np.sin(np.pi*np.clip(x,0,1)**.4)**.7,.01,.06)*.5
def grunt(d=.16,f=95): u=tt(d);x=u/d;return fade(lowpass(saw(f*(1.15-.3*x),u,24),700+500*np.sin(np.pi*x),2)*np.sin(np.pi*x)**.6,.006,.03)*.7
def whalesong(d,a,b): u=tt(d);x=u/d;f=a*(b/a)**(x**1.3)*(1+.03*np.sin(pi2*5*u));return fade((np.sin(sweep(f))+.45*np.sin(2*sweep(f)+.4)+.25*np.sin(3*sweep(f)))*np.sin(np.pi*x)**.8,.03,.08)*.4
def fall(d,a=1500,b=420): u=tt(d);x=u/d;return fade(np.sin(sweep(a*(b/a)**x*(1+.008*np.sin(pi2*18*u))))*(.35+.65*x),.01,.01)*.4
def creak(d,f): u=tt(d);p=np.sin(pi2*f*(1+.3*np.sin(pi2*2.3*u))*u);return fade(noise(u,900,6)*(p>.86),.01,.03)
# --- music: a sneaking bass, stops dead for every cut
def sneak(t0,t1,root,dens=1.,g=1.):
    E=.25;pat=[0,None,7,None,3,None,6,5];i=0;t=t0
    while t<t1-.05:
        n=pat[i%8]
        if n is not None: m.add(t,pizz(root+n,.34),.80*g,-.12,.07)
        if i%2==1: m.add(t,pizz(root+24+(3 if i%4==1 else 0),.18),.24*g,.25,.10)
        if i%2==0: m.add(t,hat(.04),.14*g*dens,.3,.02)
        if i%4==2: m.add(t,snap(),.24*g,.2,.10)
        i+=1;t+=E
sneak(0,S['cactus']-.20,43);sneak(4.0,S['anvil']-.20,45,1,.95);sneak(7.35,8.40,46,1,.95)
# --- teases
for t in(.42,1.68,4.62,7.92): m.add(t-.07,snip(),.42,-.3 if t<1 or t>7 else .2,.10)
for t in(1.12,1.24,1.36,1.98,2.10,2.22,4.08,4.2,4.32,4.78,4.9,7.12,7.24,7.36,8.2,8.32): u=tt(.07);m.add(t,fade(np.sin(sweep(150*np.exp(-u*18)))*np.exp(-u*40)+.3*noise(u,500,1)*np.exp(-u*60),.001),.38,0,.04)
m.add(.05,grunt(.20,88),.42,-.2,.06);m.add(2.30,grunt(.14,104),.36,-.4,.06)
# --- cuts
for k,p in(('cactus',-.3),('anvil',.5),('whale',.2),('duck',-.6)):
    t=S[k];m.add(t-.055,snip(),1.05,p,.22);m.add(t+.005,snap_(),.60,p,.16)
    if k!='duck': m.add(t+.03,creak(.32,38),.35,p,.1)
m.add(S['cactus']+.07,fall(h1-S['cactus']-.07),.62,-.4,.12);m.add(S['anvil']+.07,fall(h2-S['anvil']-.07,1100,260),.66,.2,.12)
# cactus: a dull pot, then the yell
u=tt(.22);m.add(h1,fade(np.sin(sweep(620*np.exp(-u*5)+120))*np.exp(-u*24)+.5*noise(u,2100,2)*np.exp(-u*50),.001),.95,-.35,.10);m.add(h1,boom(150,60,.3,11),.55,-.3,.05)
m.add(h1+.16,crocyell(.62,235),.80,-.35,.16)
for i in range(6): u=tt(.03);m.add(h1+.01+i*.018,np.sin(pi2*(2600+500*i)*u)*np.exp(-u*150),.14,-.4,.1)
# anvil
m.add(h2,clang(),.95,.15,.30);m.add(h2,boom(170,40,.7,6),1.25,.1,.12);m.add(h2+.02,squeak(.22,520,160),.7,.1,.05)
m.add(h2+.60,slide(.20,140,760,.05,30),.75,.1,.10)
for i in range(4): m.add(h2+.80+i*.13,bell(88-2*(i%2),.4),.20,(-.3,.3)[i%2],.4)
m.add(h2+1.28,clang(.5),.30,.7,.2)
# the duck laughs
for h in(h1,h2):
    for i in range(3): m.add(h+.36+i*.266,quack(-.12+.10*i,.13),.72,-.12,.10)
# 50 / 50
for i,n in enumerate((67,70,76)): m.add(7.47+i*.07,mar(n),.55,-.2+.2*i,.2)
def heart(t,g): m.add(t,boom(78,46,.22,15),g,0,.03);m.add(t+.17,boom(70,42,.22,17),g*.7,0,.03)
for i,t in enumerate((8.45,9.0,9.42)): heart(t,1.0+.12*i)
m.add(8.50,quack(-.15,.15,.25),.80,-.15,.10);m.add(8.74,quack(-.22,.15,.30),.80,-.15,.10)      # "that one!"
m.add(9.10,grunt(.13,112),.55,.1,.08)
for i in range(4): m.add(9.24+i*.085,grunt(.075,126-5*i),.55,.1,.08)
# the long wait: only wind and a gulp, then the sky falls
u=tt(1.35);m.add(9.85,fade(noise(u,420+160*np.sin(pi2*.9*u),1.2)*np.sin(np.pi*u/1.35)**.8,.1,.1),.075,0,.2)
m.add(9.95,whoosh(.5,500,2600),.22,.6,.2);m.add(10.34,quack(.10,.09,.4),.40,-.12,.2);m.add(10.60,gulp(.6),.62,0,.10)
m.add(10.45,fall(.60,900,170),.70,.1,.35);u=tt(.60);m.add(10.45,fade(noise(u,240+300*u,1.)*(u/.6)**2,.02,.005),.60,0,.1)
m.add(h3,boom(150,29,1.3,3.0),1.7,0,.35);m.add(h3,kick(),.9,0,.1);u=tt(.7);m.add(h3,fade(lowpass(R.standard_normal(len(u)),1300*np.exp(-u*4)+120)*np.exp(-u*6),.001),1.1,0,.3);m.add(h3+.03,squeak(.35,430,95),.75,.1,.1)
m.add(h3+.42,whalesong(.85,330,205),.62,.25,.6)
# the arm that will not give up
m.add(12.08,squeak(.22,180,420),.40,-.2,.08)
for t in(12.66,12.90): m.add(t-.055,snip(),.62,-.35,.12)
for i in range(4): m.add(12.45+i*.23,pizz(43+(0,1,2,3)[i],.3),.75,-.1,.08)
heart(13.15,.9)
# it does not fall
for i in range(int((A.PAN-S['duck']-.1)*7.5)):   # wing beats
    u=tt(.09);t=S['duck']+.10+i/7.5;m.add(t,fade(noise(u,620,1.1)*np.sin(np.pi*u/.09)**1.5,.004,.01),.30 if t<14.3 else .20,-.3,.06)
m.add(13.52,mar(60,.4),.5,-.1,.2);m.add(13.66,mar(63,.4),.5,-.1,.2)
for t,n in((14.30,(67,71,74)),(14.55,(72,76,79))): m.add(t,sum(mar(k,.7) for k in n)/2,.85,0,.25);m.add(t,pizz(n[0]-24,.5),.8,0,.08)
m.add(14.78,quack(-.05,.17),.92,-.3,.12)
u=tt(.07);m.add(A.EGG0,fade(np.sin(sweep(380+5200*u))*np.sin(np.pi*u/.07),.002,.01),.75,-.3,.12)
m.add(A.EGG0+.03,fall(A.EGG1-A.EGG0-.03,1900,900),.45,-.35,.15)
m.add(A.EGG1,crackle(.10,16,2200,6000),.85,-.35,.08);u=tt(.2);m.add(A.EGG1,fade(np.sin(sweep(300*np.exp(-u*14)+90))*np.exp(-u*20)+.5*noise(u,700,1.5)*np.exp(-u*26),.001),.90,-.35,.06)
m.add(A.EGG1+.12,quack(-.2,.12),.75,-.3,.10);m.add(A.EGG1+.28,slide(.42,240,95),.55,-.3,.1)
m.add(A.UPT,slide(.32,300,1300),.45,-.2,.2);m.add(A.UPT+.02,whoosh(.4,400,2400),.30,-.2,.15);m.add(A.PAN-.02,whoosh(.50,2600,380),.55,0,.1)
m.save(sys.argv[1] if len(sys.argv)>1 else 'a.wav')
