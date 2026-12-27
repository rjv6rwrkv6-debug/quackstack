"""Sound for the film, locked to the clock in anim.py. python3 snd.py a.wav"""
import sys,numpy as np
import anim as A
from synth import *
m=Mix(A.TEND);N=np.random.default_rng(4)
def blip(d=.10,f=1500,up=.5): u=tt(d);x=u/d;p=sweep(f*(1+up*np.sin(np.pi*x)));return fade(np.sin(p)*np.sin(np.pi*x)**.6+.25*np.sin(2*p)*np.sin(np.pi*x),.004,.02)*.35
def bub(f=600,d=.09): u=tt(d);return fade(np.sin(sweep(f*(1+1.6*u/d)))*np.exp(-u*30),.002,.02)*.5
def bubbles(t,n,span,lo=400,hi=1500,g=.35):
    for i in range(n): m.add(t+span*N.random(),bub(N.uniform(lo,hi),N.uniform(.05,.12)),g*N.uniform(.5,1),N.uniform(-.7,.7),.25)
def growl(d,f,g0=1.): u=tt(d);x=u/d;y=saw(f*(1+.08*np.sin(pi2*3*u)),u,30)*(1+.8*np.sin(pi2*27*u));return fade(np.tanh(1.8*lowpass(y,300+900*np.sin(np.pi*x),2.5))*np.sin(np.pi*x)**.6,.02,.08)*.5*g0
def voice(d,f,v0,v1,vib=6): u=tt(d);x=u/d;y=saw(f*(1+.02*np.sin(pi2*vib*u)),u,30);return fade(svf(y,v0+(v1-v0)*x,4,sr,0)*np.sin(np.pi*x)**.5,.01,.05)*.45
def reveal(a,b,root,k):   # the zoom out: a falling whoosh, then a hit that gets deeper every time
    m.add(a-.02,whoosh(b-a+.15,1800-250*k,180,1.1),.85,0,.25);m.add(a,slide(b-a,760/(1.25**k),150/(1.22**k),.01,9),.30,0,.3)
    h=a+.5;m.add(h,boom(150-14*k,40-3*k,.9,4.2),1.2,0,.2)
    for j,n in enumerate((0,6,12,15)): m.add(h+.012*j,power(root+n-12,.9),.20,(-.4,.4,-.2,.2)[j],.35)
    m.add(h,stab((root,root+6,root+12),.5,4200),.7,0,.35);bubbles(a,9,.7)
def groove(a,b,root,st=.30,g=1.):   # a sneaky walking bass with plucks
    t=a;i=0;w=(0,3,6,7,6,3,1,-2)
    while t<b-.05:
        m.add(t,bass(root+w[i%8]-12,.22,.7),.62*g,0,.05);m.add(t,pizz(root+w[i%8],.3),.40*g,-.15,.12)
        m.add(t+st/2,snap() if i%2 else hat(),.28*g,.2,.1)
        if i%2: m.add(t+st/2,pizz(root+12+w[(i*3)%8],.2),.26*g,.3,.18)
        t+=st;i+=1
# the sea, under everything, with no seam
u=tt(A.TEND);amb=lowpass(np.random.default_rng(1).standard_normal(len(u)),320,.7);xf=int(.4*sr);w=np.linspace(0,1,xf);amb[:xf]=amb[:xf]*w+amb[-xf:][::-1]*(1-w)*.0;m.add(0,amb*np.minimum(1,np.minimum(u,A.TEND-u)/.2*.5+.5)*.10,1.,0,.2)
Z1,Z2,Z3,Z4=A.Z1,A.Z2,A.Z3,A.Z4
groove(0,Z1[0]-.05,45,.29);m.add(.18,blip(.16,700,.5),.55,-.3,.2);m.add(.55,blip(.12,900,.6),.45,-.3,.2);m.add(.95,squeak(.16,900,1500),.5,.35,.2)
for i in range(5): m.add(A.TURN+.18+i*.075,blip(.06,1500+90*(i%2),.25),.42,.35,.2)          # the worm giggles
m.add(Z1[0]-.05,glass(93,.9),.35,.2,.4)
reveal(*Z1,45,0);m.add(Z1[0]+.45,growl(1.1,62),.9,0,.3)
for i in range(8): m.add(Z1[1]+.25+i*.16,blip(.09,1150+130*(i%2),-.35),.36,-.2,.15)        # the fish panics
groove(Z1[1]+.1,A.LUNGE-.4,44,.24,.8);u=tt(A.LUNGE-Z1[1]-.1);x=u/u[-1];m.add(Z1[1]+.1,fade(np.sin(sweep(90+70*x))*(1+.6*np.sin(pi2*(8+12*x)*u))*x,.05,.03)*.30,1.,0,.2)
m.add(A.LUNGE-.30,whoosh(.4,300,2200),.8,0,.1);m.add(A.LUNGE,growl(.5,75,1.3),1.1,0,.25);m.add(A.LUNGE+.02,boom(160,50,.4,8),.9)
m.gate(A.LUNGE+.30,Z2[0]-.06,.02);m.add(A.LUNGE+.36,blip(.10,420,.3),.5,0,.4)
reveal(*Z2,43,1);m.add(Z2[0]+.45,growl(1.2,46),1.1,0,.3)
groove(Z2[1]+.05,A.CHOMP-.35,43,.26,.85)
for i in range(7): m.add(Z2[1]+.05+i*.18,growl(.13,170+22*(i%2)),.42,-.2,.15);m.add(Z2[1]+.12+i*.18,blip(.07,1500+140*(i%2),-.3),.22,.3,.15)
u=tt(A.CHOMP-Z2[1]-.2);x=u/u[-1];m.add(Z2[1]+.05,squeak(len(u)/sr,150,310),.35,0,.15)
m.add(A.CHOMP-.33,whoosh(.33,500,2500),.8,0,.1);m.add(A.CHOMP,chomp(2),1.2);m.add(A.CHOMP,boom(130,45,.5,7),1.1,0,.15);m.add(A.CHOMP+.09,slide(.28,500,1500,.03,20),.45,.4,.2)
for i in range(3): m.add(A.CHOMP+.24+.13*i,pizz(76-3*i,.2),.35*.8**i,.4,.2)                  # the button drops and bounces on its thread
reveal(*Z3,41,2)
for i in range(6): m.add(Z3[0]+.45+i*.125,voice(.12,150+18*(i%2),500,900),.95,0,.25)         # hu hu hu
groove(Z3[1]+.1,A.BITE,41,.25,.75)
for i in range(6): t=A.SALT[0]+.03+i/3.2/2;m.add(t,fade(highpass(R.standard_normal(int(.07*sr)),5200)*np.exp(-tt(.07)*45),.002)*.6,.65,.45,.1)
m.add(A.BITE-.1,voice(.62,120,420,1000,5),1.0,0,.3);m.add(A.BITE-.05,whoosh(.6,250,1500),.5,0,.2)
m.gate(A.BITE+.50,Z4[0]-.04,.015)
reveal(*Z4,38,3);m.add(Z4[0]+.15,voice(.45,260,900,500,11),.55,.4,.3)
for h in(Z4[1]+.12,Z4[1]+.34): m.add(h,blip(.05,1900,.2),.50,-.3,.2)
m.add(Z4[1]+.02,pizz(57,.3),.4);m.add(Z4[1]+.52,bub(500,.12),.6,-.2,.2)
d=A.GULP-A.SUCK;m.add(A.SUCK-.25,whoosh(.35,300,900),.6,-.3,.1);m.add(A.SUCK-.05,slurp(d+.05,300,2400),1.0,-.1,.15);m.add(A.SUCK,slide(d,240,1300,.03,16),.45,.2,.2);m.add(A.SUCK,squeak(d,700,1900),.4,.4,.2)
m.add(A.GULP-.02,gulp(2),1.35);m.add(A.GULP,boom(170,38,.7,5),1.25,0,.15);m.add(A.GULP+.02,stab((50,57,62,66),.5,3600),.65,0,.3)
u=tt(.34);x=u/.34;m.add(A.GULP+.45,fade(np.tanh(2.4*np.sin(sweep(118-34*x+9*np.sign(np.sin(pi2*31*u)))))*(.6+.4*np.sin(pi2*31*u))*np.sin(np.pi*x)**.5,.01,.05)*.55,1.,-.15,.2);bubbles(A.GULP+.48,8,.4)
m.add(A.WIN,slide(.55,1500,620,.02,12),.35,.35,.25)
for j,n in enumerate((69,72,76)): m.add(A.WIN+.5+.08*j,bell(n,.9),.38,.2,.35)
u=tt(A.TEND-A.LURK-.4);x=u/u[-1];m.add(A.LURK+.35,fade(np.sin(sweep(52+14*x))*x**1.2*(1+.3*np.sin(pi2*6*u)),.05,.12)*.45,1.,0,.2)
groove(A.WIN+.74,A.TEND-.02,45,.2925,.95)
m.save(sys.argv[1])
