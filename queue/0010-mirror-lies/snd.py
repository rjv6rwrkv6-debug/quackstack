"""Sound for the film, locked to the clock in anim.py. python3 snd.py a.wav"""
import sys,numpy as np
import anim as A
from synth import *
m=Mix(A.TEND);N=np.random.default_rng(4)
def squk(d=.10,f=1500,up=.5): u=tt(d);x=u/d;return fade(np.sin(sweep(f*(1+up*np.sin(np.pi*x)))+.6*np.sin(sweep(2*f*(1+up*np.sin(np.pi*x)))))*np.sin(np.pi*x)**.6,.004,.02)*.35
def meow(d=.75,f=520):
    u=tt(d);x=u/d;p=f*(1+.32*np.sin(np.pi*x**.7)-.25*x)*(1+.012*np.sin(pi2*7*u));y=saw(p,u,26);o=svf(y,700+1500*np.sin(np.pi*x**.8),4,sr,0)+.5*svf(y,2600-500*x,5,sr,0);return fade(np.tanh(1.8*o)*np.sin(np.pi*np.clip(x,0,1)**.6)**.7,.02,.08)*.42
def turn(a,b,n,k):   # the table: a rising rattle of clicks and a swoosh
    d=b-a;m.add(a-.04,boom(140,60,.25,12),.6,-.4,.08);m.add(a-.05,squk(.09,1300+150*k),.45,-.5,.1);m.add(a,whoosh(d,260+60*k,1500+250*k),.55,0,.15)
    c=int(9*n)
    for i in range(c):
        x=(i+1)/(c+1);t=a+d*(1-(1-x)**(1/2.2) if n>1 else np.arccos(1-2*x)/np.pi);u=tt(.03);m.add(t,fade(np.sin(pi2*(1500+40*i)*u)*np.exp(-u*150)+.4*noise(u,3800,3)*np.exp(-u*180),.001),.30,(-.3,.3)[i%2],.08)
    m.add(a,slide(d,300,620+90*k,.01,9),.18,0,.2)
def groove(a,b,root,g=1.):   # a small fairground waltz, plucked
    t=a;i=0;ch=((0,(12,15,19)),(-5,(11,14,19)),(0,(12,15,19)),(5,(12,17,20)))
    while t<b-.05:
        r,c=ch[(i//3)%4]
        if i%3==0: m.add(t,bass(root+r-12,.24,.6),.62*g,0,.05);m.add(t,pizz(root+r,.3),.42*g,-.15,.1)
        else:
            for j,n in enumerate(c): m.add(t+.004*j,pizz(root+n,.22),.26*g,(-.2,0,.2)[j],.12)
        if i%2==0: m.add(t,mar(root+24+(0,3,7,12,7,3,2,0)[(i//2)%8],.3),.26*g,.25,.2)
        t+=.20;i+=1
def pop(t,n): m.add(t-.10,whoosh(.16,400,1900),.4,0,.08);m.add(t,boom(180,52,.4,8),.95,0,.12);m.add(t,snap(),.5,0,.15);m.add(t+.02,stab((n,n+4,n+7),.22),.5,0,.25);m.add(t+.05,slide(.22,300,760,.04,18),.22,0,.1)
def ding(t,ns,g=.5):
    for j,n in enumerate(ns): m.add(t+.07*j,bell(n,1.1),g,(-.3,.3)[j%2],.35)
groove(0,A.DROP-.1,45);m.add(0,bell(81,1.2),.35,.2,.4)
for k,(a,b,n) in enumerate(A.SPINS): turn(a,b,n,k)
ding(A.SPINS[0][1],(76,81,85),.55);ding(A.SPINS[1][1],(81,76),.45);m.add(A.SPINS[0][1]+.05,squk(.16,1100,.8),.5,-.5,.15)
pop(A.S2,57)
for i,(_,e,_n) in enumerate(A.SPINS[2:]):   # nope
    for j,n in enumerate((58,52)): m.add(e+.02+j*.17,.6*lead(n+i*2-7,.30)+.6*mar(n+i*2,.30),.85,0,.15)
    m.add(e,clap(),.45,0,.2)
m.add(5.72,squk(.12,1000,-.3),.45,-.5,.1)
# the curtain
m.add(A.DROP,whoosh(.24,1500,300),.6,0,.1);m.add(A.DROP+.22,boom(110,44,.4,9),.9,0,.12);pop(A.S3,60);t0=A.S3+.45
for i in range(3): m.add(t0+i*.16,squk(.09,1500+120*i),.42,-.5,.15)
u=tt(A.LIFT-A.DROP-.3);x=u/u[-1];roll=highpass(R.standard_normal(len(u)),1500)*(.55+.45*np.sign(np.sin(pi2*27*u)))*(.15+.85*x**1.5);m.add(A.DROP+.3,fade(roll,.05,.01)*.20,1.,0,.12)
for i in range(7): m.add(A.DROP+.32+i*.2,pizz(45+(0,1,3,4,6,7,9)[i],.25),.6,0,.12)
for i,h in enumerate(A.PEEK): m.add(h,whoosh(.2,700,1600),.35,.1,.1);m.add(h+.04,meow(.16,640+60*i),.42,.1,.35)
m.gate(A.LIFT-.05,A.LIFT-.005,.01)
m.add(A.LIFT,whoosh(.2,400,3000),.7,0,.1);m.add(A.SCARE,boom(150,34,.9,4.5),1.25,0,.2);m.add(A.SCARE,stab((45,51,57,63),.7,4600),1.15,0,.3);m.add(A.SCARE+.05,meow(.85,430),1.05,.15,.3)
for i in range(6): m.add(A.SCARE+.12+i*.13,squk(.11,2000+120*(i%2),.35),.45,-.5,.12)
# round the back
def scurry(a,b,g=1.):
    t=a;i=0
    while t<b: u=tt(.04);m.add(t,fade(np.sin(sweep(420*np.exp(-u*24)))*np.exp(-u*60)+.3*noise(u,1500,1)*np.exp(-u*90),.001),.45*g,-.6+.8*(t-a)/(b-a),.05);t+=.065;i+=1
scurry(A.RUN,A.SW1);m.add(A.SW0,whoosh(.9,220,1300),.7,0,.2);u=tt(A.SW1-A.SW0);x=u/u[-1];m.add(A.SW0,fade(sum(np.sin(sweep(hz(n)*(1+.12*x))) for n in(57,60,64))*(.2+.8*x)*(.7+.3*np.sin(pi2*11*u)),.08,.03)*.11,1.,0,.3)
m.add(A.SW1-.03,boom(130,40,.6,6),1.0,0,.15);m.add(A.SW1-.03,power(45,.7),.42,0,.2)
for j,n in enumerate((69,68,67,66)): m.add(A.SW1+j*.16,.7*lead(n-12,.3)+.5*mar(n,.3),.62,0,.2)
m.add(A.S4-.42,squk(.14,1000,.9),.5,-.5,.15);groove(A.SW1+.8,A.BK0,45,.7)
pop(A.S4,57);pop(A.S5,60);scurry(A.BK0-.1,A.BK1-.1,.8);m.add(A.BK0,whoosh(.9,1300,260),.65,0,.2);ding(A.BK1-.05,(76,81,85),.5);groove(A.BK1-.0,A.TEND,45,.9)
m.save(sys.argv[1])
