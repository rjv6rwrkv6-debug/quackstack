"""Sound, locked to the clock in anim.py. Every thing that comes undone is one long zip, lower and longer each time; then silence."""
import sys,numpy as np
import anim as A
from synth import *
m=Mix(A.TEND);R=np.random.default_rng(24)
def scream(d,f,k=1.,w=9):   # the wolf: a long NOOO, k: size of the throat
    u=tt(d);x=u/d;ff=f*(1+.35*np.sin(np.pi*np.minimum(1,x*1.1)**.6)-.10*x)*(1+.045*np.sin(pi2*w*u));y=saw(ff,u,40);z=svf(y,k*(560+260*np.sin(np.pi*x)),3.2,sr,0)+.7*svf(y,k*(1050+200*np.sin(np.pi*x)),3.,sr,0)+.3*lowpass(y,k*480,1.);return fade(np.tanh(1.8*z+.25*noise(u,k*900,.8)),.02,.09)*.55
def zipp(d,a,b,f0,f1,g=1.):   # stitches popping one after the other: a..b clicks per second, tone f0..f1
    o=np.zeros(int((d+.1)*sr));t=0.;R2=np.random.default_rng(int(f0))
    while t<d:
        x=t/d;u=tt(.03);f=f0*(f1/f0)**x*(1+.06*R2.normal());c=(np.sin(pi2*f*u)*np.exp(-u*170)+.55*np.sin(pi2*f*2.7*u)*np.exp(-u*300))*(.7+.3*x);k=int(t*sr);o[k:k+len(c)]+=c;t+=1/(a*(b/a)**x)
    u=tt(d);n=noise(u,f0*2.2*(f1/f0)**(u/d),1.6)*(.35+.65*u/d);o[:len(n)]+=fade(n,.02,.03)*.35;return o*g
def pop(f=500): u=tt(.09);return fade(np.sin(sweep(f*(1+1.6*u/.09)))*np.exp(-u*34),.001)*.8
def thud(k=1.): u=tt(.5);return fade(np.sin(sweep(44+130*k*np.exp(-u*26)))*np.exp(-u*9)*1.2+noise(u,600,.8)*np.exp(-u*30),.001)
def click(f): u=tt(.05);return fade(np.sin(pi2*f*u)*np.exp(-u*110)+.6*np.sin(pi2*f*2.6*u)*np.exp(-u*190),.001)*.6
def giggle(t,f=880,n=4,g=.5,p=-.3):
    for i in range(n): u=tt(.075);m.add(t+.105*i,fade(lowpass(saw(f*(1+.35*np.sin(np.pi*u/.075))*(1-.05*i),u,16),2600,1.5),.006,.02)*.5,g,p,.08)
def meow(d,f0,f1): u=tt(d);x=u/d;f=(f0+(f1-f0)*np.sin(np.pi*x**.7))*(1+.02*np.sin(pi2*7*u));y=saw(f,u,26);return fade(svf(y,700+1500*np.sin(np.pi*x),2.6,sr,0)+.4*lowpass(y,1400,1.),.02,.06)*.5
def squeal(d): u=tt(d);x=u/d;return fade(np.tanh(1.6*saw(1150*(1+.25*np.sin(np.pi*x))*(1+.07*np.sin(pi2*24*u)),u,14)),.01,.06)*.40
st=.13
def groove(t0,t1,root,g=1.,dens=1):
    t=t0;i=0;pat=[0,None,12,0,None,3,5,6]
    while t<t1-.03:
        n=pat[i%8]
        if n is not None: m.add(t,bass(root+n,.16,.9),.52*g,0,.02)
        if i%4==0: m.add(t,kick(),.62*g)
        if i%4==2: m.add(t,snap(),.45*g,.05,.08)
        m.add(t,hat(.03),(.17 if i%2 else .09)*g,.25)
        if dens and i%2==0: m.add(t,pizz(root+36+(0,3,7,6,5,3,8,7)[(i//2)%8],.25),.34*g,.2,.1)
        i+=1;t+=st
E_=A.TEND
# the loop: his scream runs over the seam
m.add(A.TURN+.08-0,scream(E_-A.TURN-.08+1.02,196,.95),1.35,.25,.18);m.add(A.TURN+.10,clap(),.7,.2,.1);m.add(A.TURN+.10,boom(120,36,.7,4.),.9,0,.2)
for i in range(4):
    d=(A.V1-A.V0)/4;t=A.V0+i*d;m.add(t,zipp(d*.8,42,85,900*1.12**i,1300*1.12**i),.80,.10,.05);m.add(t,squeak(.07,600+90*i,900+90*i),.30,-.25,.05)
groove(.0,A.SHY-.06,33,.85)
m.add(A.SHY,pop(420),.9,.2,.05);m.add(A.SHY+.02,clap(),.45,.2,.1);m.add(A.SHY+.10,squeak(.16,1500,900),.55,.25,.12)      # boxers
giggle(1.86,900,4,.62)
m.add(A.TUG2,squeak(.10,700,1100),.5,-.25,.05);m.add(A.TUG2+.08,whoosh(.35,400,2200),.8,-.2,.1)
groove(A.H0-.26,A.S0-.05,35,.9)
m.add(A.H0,zipp(A.H1-A.H0,38,120,620,1100),.95,-.2,.08);m.add(A.PIG,squeal(.42),.95,-.3,.18);m.add(A.PIG,clap(),.6,-.2,.1)
for a,b,f in((A.TR0,A.TR0+.27,1000),(A.TR0+.16,A.TR1,1250)): m.add(a,zipp(b-a,70,140,f,f*1.8),.75,.3,.06);m.add(b,pop(700),.5,.3,.1)
m.add(A.TR0-.02,whoosh(.45,300,2600),1.0,.1,.12)
m.add(A.SEE,bell(83,.5),.35,.1,.2);m.add(A.SEE+.02,meow(.18,500,640),.5,.1,.15)
m.add(A.S0,zipp(A.S1-A.S0,50,150,520,1900),.95,.05,.12);m.add(A.S0,slide(A.S1-A.S0,900,210),.42,.1,.12);m.add(A.S1,boom(110,30,1.0,3.),1.3,0,.25)
# dark: a heartbeat, two blinks
for t in(5.72,5.88,6.08): m.add(t,boom(70,40,.25,13),.8 if t!=5.88 else .55)
m.add(5.86,glass(90,.1),.22,.3,.2);m.add(6.02,glass(94,.1),.22,-.3,.2);giggle(6.12,820,1,.35)
# the sky, the hill
m.add(A.YANK,boom(150,34,1.0,3.),1.4,0,.2);m.add(A.YANK,clap(),.8,0,.1);m.add(A.K0,zipp(A.K1-A.K0,60,210,300,1500),1.15,0,.12);m.add(A.K0,whoosh(A.K1-A.K0+.1,240,3200),1.0,0,.14);m.add(A.YANK+.10,scream(1.45,230,1.,11),1.0,.3,.16)
m.add(A.G0,zipp(A.G1-A.G0,60,230,240,1900),1.1,0,.1);m.add(A.G0+.35,squeal(.34),.55,-.4,.15);groove(A.YANK,A.G1-.05,38,.95)
m.gate(A.G1+.02,A.THUD-.30)      # nothing under their feet
m.add(A.G1+.18,glass(88,.12),.25,.0,.2);m.add(A.THUD-.29,slide(.24,1500,380,0),.55,0,.08)
m.add(A.THUD,thud(1.3),1.6,-.1,.2);m.add(A.THUD-.05,thud(1.),1.2,.2,.2);m.add(A.THUD+.04,squeak(.07,600,420),.4,-.2,.05)
# whose thread is this
m.add(A.TAIL-.12,slide(.13,500,760,0),.32,-.2,.05)
for i,n in enumerate((69,68)): m.add(A.TAIL+.02+.16*i,pizz(n,.4),.7,-.1,.15)
m.add(A.CAM_,bell(76,.5),.35,0,.2);u=tt(.44)
for i in range(3): m.add(A.CAM_+.14+.14*i,meow(.10,260,300-20*i),.75,.3,.08)
m.add(A.GRIN,pizz(57,.4),.8,-.1,.1);m.add(A.GRIN+.10,pizz(63,.4),.8,-.1,.1)
m.add(A.Z0-.14,squeak(.10,700,1200),.55,-.2,.05);m.add(A.Z0,zipp(A.Z1-A.Z0,70,190,600,2600),1.2,-.1,.06);m.add(A.Z0,meow(A.Z1-A.Z0,620,1500),.95,-.2,.1);m.add(A.Z0,clap(),.7,-.1,.1)
m.gate(A.Z1+.03,A.CLINK-.02)
m.add(A.CLINK,mar(88,.25),.8,-.2,.12);m.add(A.CLINK+.07,mar(91,.25),.8,-.1,.12);m.add(A.STARE+.18,glass(86,.1),.25,.2,.2);m.add(A.STARE+.30,glass(92,.1),.22,-.2,.2)
u=tt(.34);m.add(A.KNIT-.36,fade(noise(u,700*(1-.4*u/.34),1.)*np.sin(np.pi*u/.34),.03,.05),.55,.2,.08)     # he sighs
# he knits
t=A.KNIT;i=0
while t<A.DONE-.02: m.add(t,click((2300,2900)[i%2]*(1+.10*(t-A.KNIT))),.62,(.1,.35)[i%2],.05);i+=1;t+=1/15.
groove(A.KNIT,A.DONE-.05,40,1.)
for i in range(9): m.add(A.KNIT+.02+.13*i,stab((64+i,71+i),.12),.26,.15,.1)
m.add(A.POP-.06,pop(600),.9,-.1,.05);m.add(A.POP+.03,pop(820),.9,.0,.05);m.add(A.POP+.05,whoosh(.22,500,2400),.6,-.2,.05);m.add(A.POP+.24,thud(.5),.5,-.3,.05)
for q,n in((12.70,72),(12.84,76),(12.92,79),(13.0,84)): m.add(q,mar(n,.3),.6,0,.12)
m.add(12.40,whoosh(.6,300,3000),.8,0,.12);m.add(A.DONE,stab((60,64,67,72),.4),.8,0,.2);m.add(A.DONE,bell(84,.8),.35,.2,.25)
m.add(A.SPOT,bell(91,.5),.42,-.05,.25);m.add(A.SPOT+.08,bell(96,.5),.30,-.05,.25);giggle(A.SPOT+.16,840,2,.45);m.add(A.GRAB,squeak(.07,800,1200),.6,-.2,.05)
m.save(sys.argv[1])
