"""Sound for the film, locked to the clock in anim.py. The pig clinks with every step: that is the clue."""
import sys,numpy as np
import anim as A
from synth import *
m=Mix(A.TEND);R=np.random.default_rng(4);E_=A.TEND
def voice(f0,d,g=1.,s=1.,F=((500,120,1.),(1000,160,.5),(2500,260,.22)),att=.02,rel=.08,rough=0.,vib=.01):
    u=tt(d);f=(f0(u/d) if callable(f0) else f0*np.ones(len(u)))*(1+vib*np.sin(pi2*6*u));ph=sweep(f);o=np.zeros(len(u));fm=f.mean()
    for h in range(1,min(50,int(9000/fm))):
        w=sum(a*np.exp(-((h*fm-c*s)/(b*s*1.4))**2) for c,b,a in F)+.10/h+.3*(h==1);o+=w*np.sin(ph*h+h*.7)
    o*=1+rough*np.sin(pi2*33*u);return fade(np.tanh(o/np.abs(o).max()*1.5),att,rel)*.42*g
AH=((820,150,1.),(1300,180,.7),(2700,260,.3));OO=((420,110,1.),(900,150,.3),(2500,260,.1));EE=((320,90,1.),(2300,240,.55),(3000,260,.25))
def squeal(t,d,f,g=1.,pan=0.): m.add(t,voice(lambda x:f*(1+.35*np.sin(np.pi*x**.7)+.06*np.sin(pi2*9*x*d*2)),d,g,1.35,AH,rough=.35),1.,pan,.15)
def clink(t,g=1.,n=98): # coins in a china belly
    for k,(a,b) in enumerate(((0,1.),(.031,.6),(.058,.45))): m.add(t+a,glass(n+[0,5,-3][k],.16),.42*g*b,.1,.15)
def shing(t,d=.30,g=1.): u=tt(d);m.add(t,fade(sum(np.sin(pi2*f*u*(1+.02*u/d)) for f in(3120,4230,5510,6890))*.12*(u/d)**1.2+highpass(R.standard_normal(len(u)),5000)*.18*(u/d)**2,.02,.03),g,.2,.25)
def chop(t,g=1.,wet=1.): # steel through sponge into the board
    m.add(t,boom(150,42,.34,9),1.35*g,0,.1);m.add(t,snap(),.8*g,0,.1);u=tt(.20);m.add(t+.004,fade(lowpass(R.standard_normal(len(u)),900+2600*np.exp(-u*30))*np.exp(-u*19),.002,.05),.95*g*wet,0,.08);m.add(t,fade(sum(np.sin(pi2*f*tt(.4)) for f in(2210,3470,4890))*np.exp(-tt(.4)*14)*.14,.001,.1),.8*g,.1,.25)
def squish(t,g=1.,pan=0.): u=tt(.22);x=u/.22;m.add(t,fade(noise(u,420+900*np.sin(np.pi*x),2.2)*np.sin(np.pi*x)*(1+.5*np.sin(pi2*34*u)),.01,.04),.9*g,pan,.05)
def drone(d,f,g=1.): u=tt(d);x=u/d;return fade(lowpass(saw(f,u,20)+saw(f*1.011,u,20)+saw(f*1.498,u,16)*.6,200+620*x,1.4)*(.3+.7*x),.05,.03)*.33*g
def heart(t,g=1.): m.add(t,boom(75,44,.22,14),1.1*g,0,.03);m.add(t+.15,boom(62,40,.2,15),.8*g,0,.03)
# 1 the cow
m.add(0,drone(A.CH1,hz(34)),1.2,0,.2);heart(.02,1.);heart(.27,1.1);squeal(0,A.CH1-.05,620,1.05,-.3);shing(A.CH1-.34,.33,1.1);m.add(A.CH1-.18,whoosh(.18,700,3200),.8,0,.1);chop(A.CH1,1.25);clink(A.CH1+.26,.8)
m.gate(A.CH1+.22,A.SLIDE-.03,.03);squish(A.SLIDE,1.);shing(A.CH1+.24,.2,.4);m.add(A.SLIDE+.24,boom(130,70,.1,24),.6)
for i in range(3): m.add(A.TURN+i*.12,boom(150,80,.08,28),.6,.2,.05)
m.add(A.TURN+.02,voice(lambda x:150*(1+.22*np.sin(np.pi*x)),.36,1.1,.9,F=((300,90,1.),(800,150,.5),(2300,260,.15))),.95,.2,.15)   # moo?
for i in range(5): m.add(A.LICK+.02+i*.07,slurp(.06,700,1500),.7,.2,.05)
m.add(A.LICK+.16,voice(lambda x:190*(1+.25*np.sin(np.pi*x)),.28,1.1,.9,F=((280,80,1.),(900,150,.2))),.95,.2,.15)   # mmm
# 2 the house
m.add(A.S2,drone(A.CH2-A.S2,hz(36)),1.2,0,.2);heart(A.S2+.02,1.);heart(A.S2+.24,1.2);shing(A.CH2-.36,.34,1.);m.add(A.CH2-.2,whoosh(.2,600,3000),.9,0,.1)
for i in range(6): clink(A.S2+.05+i*.06,.32,100)
chop(A.CH2,1.4);squeal(A.CH2+.05,.36,700,.95,.3);clink(A.CH2+.28,.8);squish(A.FALL2,1.,-.2);m.add(A.FALL2+.33,boom(110,40,.3,10),1.2,0,.15);m.add(A.FALL2+.34,snare(),.3,0,.1)
# 3 run
P=(45,45,48,45,50,45,48,52)
for i in range(13):
    t=A.RUN+.02+i*.1425
    if t<A.STOP-.03: m.add(t,bass(P[i%8]-12,.15),.85);m.add(t,hat(),.5,.2);clink(t+.05,.55,96+(i%3)*2)
    if t<A.STOP-.03 and i%2==0: m.add(t,kick(),.6)
squeal(A.RUN,.30,760,.7,.2)
for i,h in enumerate(A.CHR): m.add(h-.13,whoosh(.13,800,3400),.7,-.2,.05);chop(h,1.0);squish(h+.06,.6,-.3);m.add(h,stab((45+i*2,57+i*2,60+i*2,64+i*2),.16),.5,0,.1)
m.gate(A.STOP-.02,A.STOP+.02,.01)
for i in range(3): m.add(A.STOP+.03+i*.12,fade(noise(tt(.09),1300+300*(i%2),1.3),.02,.04),.6,.1,.05)
clink(A.STOP+.04,.7);shing(A.CH3-.26,.25,.9);m.add(A.CH3-.32,voice(lambda x:330*(1+.5*x),.28,.9,1.1,OO),.8,0,.25);chop(A.CH3,.95)
m.add(A.CH3+.10,slide(A.SPL-A.CH3-.11,1300,240),.55,0,.15);m.add(A.SPL,boom(120,48,.25,11),1.1,-.3,.1);squish(A.SPL,1.2,-.3);clink(A.SPL+.2,.7)
# the ground
m.add(A.G1-.2,whoosh(.2,500,2600),.9,0,.1);chop(A.G1,1.5);squeal(A.G1+.04,.24,800,.9);clink(A.G1+.24,.7);m.add(A.G2-.2,whoosh(.2,500,2600),.9,0,.1);chop(A.G2,1.7)
m.add(A.G1,boom(70,28,.5,5),1.,0,.1)
# 4 whose cake this is
m.add(A.WIDE,stab((26,33,38,45,50),.9),1.1,0,.4);m.add(A.WIDE,boom(90,28,.9,3.5),1.2,0,.2);m.add(A.WIDE+.06,slide(1.1,90,260,.02,6),.35,0,.3)
m.add(A.WIDE+.50,voice(lambda x:112*(1+.30*np.sin(np.pi*x**.7)),.80,1.5,.72,F=((760,170,1.),(1200,190,.7),(2500,300,.3)),rough=.4,rel=.2),1.25,0,.3);squeal(A.WIDE+.52,.7,820,.5,.2)
for i,n in enumerate((50,53,57,62,65,69)): m.add(A.WIDE+.1+i*.13,stab((n,n+12),.16),.5,0,.3)
m.gate(A.S6-.05,A.S6-.005,.02)
# 5 is he?
m.add(A.S6,drone(A.UP-A.S6,hz(31)),.9,0,.3)
m.add(A.POKE-.26,voice(lambda x:120*(1-.1*np.sin(np.pi*x*.9)+.6*x**2.2),.40,1.5,.75,F=((520,130,1.),(1700,220,.55),(2500,260,.25))),1.2,0,.25)
for i in range(8): clink(A.S6+.03+i*.11,.26,101)
m.add(A.POKE,glass(91,.5),1.2,.1,.3);m.add(A.POKE,glass(103,.3),.7,.1,.3)   # not the sound of sponge
m.add(A.POKE+.06,voice(lambda x:520*(1+.3*x),.12,.8,1.3,EE),.7,0,.1);shing(A.UP-.04,.24,.9)
heart(A.SHUT-.02,1.2);heart(A.SHUT+.20,1.5);m.add(A.SHUT,voice(lambda x:480*(1+.05*np.sin(40*x)),.24,.5,1.3,OO),.5,0,.1)
m.gate(A.CLANG-.125,A.CLANG-.004,.02)
u=tt(1.5);cl=sum(a*np.sin(pi2*f*u+b)*np.exp(-u*k) for f,a,b,k in((523,.8,0,3.2),(1187,.7,1,4),(1873,.6,2,5),(2741,.5,3,6),(3889,.4,4,8),(5230,.3,5,11)))*(1+.3*np.sin(pi2*17*u)*np.exp(-u*3));m.add(A.CLANG,fade(cl,.001,.3),.62,0,.4);m.add(A.CLANG,boom(170,50,.3,10),1.5,0,.1);m.add(A.CLANG,snap(),1.2,0,.2)
m.add(A.CLANG+.10,crackle(.16,12,2600,6500),.8,0,.15);m.add(A.CLANG+.36,slide(.3,1500,600),.25,-.3,.2);m.gate(A.OPEN-.02,A.OPEN+.0,.01);m.add(A.OPEN,glass(88,.3),.4,0,.2)
# 6 not cake!
bt=.235
for i in range(4):
    t=A.JOY+i*bt;m.add(t,kick(),.8);m.add(t+bt/2,clap(),.5,0,.1);m.add(t,bass((48,48,53,55)[i],.2),.9);m.add(t+bt/2,bass((60,60,65,67)[i],.12),.6);clink(t+.02,1.1,96+2*(i%2))
    for k,n in enumerate(((84,88),(91,88),(89,93),(91,95))[i]): m.add(t+k*bt/2,mar(n,.3),.75,-.2+.4*k,.2)
m.add(A.JOY,voice(lambda x:430*(1+.25*np.sin(np.pi*x)),.20,1.2,1.35,OO),1.,0,.15);m.add(A.JOY+.235,voice(lambda x:600*(1.05-.2*x+.04*np.sin(40*x)),.42,1.3,1.35,F=((560,120,1.),(1900,220,.6),(2700,260,.3))),1.,0,.15);m.add(A.JOY+.72,voice(lambda x:560*(1+.3*np.sin(np.pi*x*3)),.26,1.,1.35,AH),.9,0,.15)
# 7 the coin
m.gate(A.COIN+.02,A.COIN+.05,.015);m.add(A.COIN+.03,chomp(-3),.5);m.add(A.COIN+.05,slide(.22,700,1700),.3,.1,.2)
for i,(d,g) in enumerate(((0,1.2),(.24,.8),(.40,.55),(.50,.4),(.57,.3))): m.add(A.CLND+d,glass(100,.7),g*.9,.3,.45);m.add(A.CLND+d,glass(107,.5),g*.6,.3,.45)
m.add(A.TURNP,fade(noise(tt(.18),1500,1.5),.03,.08),.5,0,.1);clink(A.TURNP+.06,.9);m.gate(A.TURNP+.24,A.SEEN-.01,.03)
for n in(76,83,88): m.add(A.SEEN,bell(n,.7),.6,0,.4)
m.add(A.SEEN+.01,snap(),.6,0,.2);m.add(A.SEEN+.07,voice(lambda x:118*(1+.14*np.sin(pi2*5.2*x*.36*2.6)),.36,1.5,.75,F=((560,140,1.),(1050,170,.5),(2500,260,.2)),rough=.3),1.1,0,.25)
# 8 the hammer
m.add(A.HUP,drone(A.HIT-A.HUP-.12,hz(29)),1.5,0,.3);m.add(A.HUP,stab((29,35,41),.5),1.,0,.35);m.add(A.HUP,whoosh(.3,300,1100),.9,.2,.1);heart(A.HUP+.08,1.3);heart(A.HUP+.36,1.5)
squeal(A.FACE+.14,A.HIT-A.FACE-.30,720,1.1);[clink(A.FACE+.1+i*.07,.4,100) for i in range(6)]
m.add(A.HIT-.15,whoosh(.15,500,2600),1.1,0,.05);m.gate(A.HIT-.045,A.HIT-.004,.01);m.add(A.HIT,boom(150,34,.22,10),1.7,0,.02);m.add(A.HIT,crackle(.10,16,2400,7000),1.1,0,.05);m.add(A.HIT,snap(),1.2)
m.save(sys.argv[1] if len(sys.argv)>1 else 'a.wav')
