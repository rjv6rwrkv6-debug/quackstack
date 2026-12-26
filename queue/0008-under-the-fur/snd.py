"""Sound, locked to the clock in anim.py."""
import sys,numpy as np
import anim as A
from synth import *
m=Mix(A.TEND);R=np.random.default_rng(8)
def voice(d,f,o1=900,g=1.):   # small round voice, vowel opens and shuts
    u=tt(d);x=u/d;ff=f*(1+.05*np.sin(pi2*7*u)+.25*np.sin(np.pi*x)-.12*x);return fade(lowpass(saw(ff,u,30),o1*(.6+1.5*np.sin(np.pi*x)),2.4)*np.sin(np.pi*x)**.5,.006,.03)*.6*g
def yell(d,f): u=tt(d);x=u/d;return fade(np.tanh(2.5*lowpass(saw(f*(1+.45*np.sin(np.pi*x**.6)+.05*np.sin(pi2*17*u)),u,30),900+1700*np.sin(np.pi*x),2.5))*np.sin(np.pi*np.clip(x,0,1)**.4)**.7,.01,.06)*.5
def boing(d,a,b): u=tt(d);x=u/d;return fade(np.sin(sweep(a*(b/a)**x*(1+.22*np.exp(-u*5)*np.sin(pi2*13*u))))*np.exp(-u*2.6)+.25*np.sin(2*sweep(a*(b/a)**x)),.003,.05)*.55
def snip():   # two blades and the rustle of hair
    u=tt(.20);a=(np.sin(pi2*3300*u)+.6*np.sin(pi2*5170*u))*np.exp(-u*55)*.35+noise(u,5200,1.5)*np.exp(-u*60)*.8;b=np.zeros(len(u));k=int(.055*sr);b[k:]=a[:-k]*1.3;return fade(a+b+noise(u,1500+800*u/.2,1.)*np.sin(np.pi*u/.2)*.25,.001)
def knock(): u=tt(.12);return fade(np.sin(sweep(300*np.exp(-u*30)+210))*np.exp(-u*42)+.4*noise(u,900,2)*np.exp(-u*90),.001)
def creak(d): u=tt(d);x=u/d;f=170+160*x+35*np.sin(pi2*5*u);return fade(np.sign(np.sin(sweep(f)))*0+lowpass(saw(f,u,40)*(.5+.5*np.sign(np.sin(sweep(28+20*x)))),2400,4)*.4,.02,.04)
def slam(): u=tt(.35);return fade(np.sin(sweep(48+120*np.exp(-u*30)))*np.exp(-u*12)*1.2+noise(u,700,.8)*np.exp(-u*35)*1.2+noise(u,2600,1)*np.exp(-u*80)*.7,.001)
# a waltzing barbershop groove until the door, then again after the coat is back
def groove(t0,t1,g=1.,st=.13,root=36):
    t=t0;i=0;pat=[0,None,7,None,4,None,7,9]
    while t<t1-.05:
        n=pat[i%8]
        if n is not None: m.add(t,bass(root+n,.20,.7),.55*g,0,.02)
        if i%4==0: m.add(t,kick(),.5*g)
        if i%4==2: m.add(t,snap(),.40*g,.05,.08);m.add(t,stab((60,64,67),.10,2500),.24*g,-.2,.08)
        m.add(t,hat(.03),(.18 if i%2 else .09)*g,.25)
        if i%2==1: m.add(t,mar((72,76,79,81)[(i//2)%4],.22),.24*g,.2,.1)
        i+=1;t+=st
groove(0,A.DOOR-.1)
for i,h in enumerate(A.SNIP): m.add(h-.02,snip(),.95,(.3,-.3)[i%2],.08);m.add(h,whoosh(.28,500,1600),.35,(.3,-.3)[i%2],.05)
t=A.CONE;m.add(t,boing(.3,300,700),.8,-.3,.1);m.add(t+.62,knock(),.9,-.4,.1);m.add(t+.72,knock(),.4,-.4,.1);m.add(t+.05,voice(.16,330),.45,.2,.05)
t=A.TREE;m.add(t,boing(.8,95,260),1.3,0,.15);m.add(t,boom(140,46,.5,7),1.,0,.1);m.add(t,noise(tt(.5),3200,.8)*np.exp(-tt(.5)*7),.5,0,.1);m.add(t+.05,yell(.38,360),.5,.3,.1)
t=A.DOOR-.06;m.add(t,glass(79,.7),.7,0,.3);m.add(t+.05,glass(84,.8),.7,0,.3);m.add(t,boom(120,50,.3,10),.7)
for h in A.KNOCK: m.add(h,knock(),1.3,0,.25)
t=A.OPEN;m.add(t,creak(.42),.75,0,.3);m.add(t+.40,voice(.18,120,600),.55,0,.25);m.add(t+.56,voice(.10,105,600),.35,0,.2)
u=tt(1.);m.add(t+.05,fade(lowpass(saw(hz(33),u,18)+saw(hz(33)*1.012,u,18),260+200*u,1.4)*(.3+.6*u),.1,.05)*.4,.8,0,.2)
t=A.RUN;m.add(t,yell(.36,175),1.35,0,.25);m.add(t,stab((45,46,51,57),.4),1.0,0,.2);m.add(t,boom(150,38,.6,6),1.1,0,.2)
t=A.SLAM;m.add(t,slam(),1.4,0,.3);m.add(t+.22,voice(.20,250,900),.6,.25,.08)
# whirlwind
d=A.REV-A.TOR;u=tt(d);x=u/d;m.add(A.TOR,fade(noise(u,300+1500*x+260*np.sin(sweep(2+7*x)),1.1)*(.25+.75*x)*(.75+.25*np.sin(sweep(4+14*x))),.05,.03),1.05,0,.12);m.add(A.TOR,fade(np.sin(sweep(150*(6.**x)*(1+.02*np.sin(sweep(9+12*x)))))*(.2+.8*x),.05,.02)*.35,.8,0,.15)
k=A.TOR+.05;i=0
while k<A.REV-.05: m.add(k,snip(),.45+.3*(k-A.TOR),(.6*np.sin(i*1.4)),.05);m.add(k,mar(60+i%24,.12),.38,0,.08);k+=max(.055,.12-.05*(k-A.TOR));i+=1
t=A.REV;m.add(t,boom(150,40,.6,6),1.2,0,.15);m.add(t,stab((60,64,67,72),.45),1.0,0,.25)
for j,n in enumerate((72,76,79,84)): m.add(t+.05+.05*j,bell(n,1.),.45,(-.4,.4)[j%2],.35)
m.add(t+.42,squeak(.07,900,1300),.5,0,.1);m.add(t+.62,squeak(.07,1000,1400),.5,0,.1);m.add(A.TURN,squeak(.18,700,1500),.6,0,.12)
# it gets up
d=A.ROAR-A.WAKE;u=tt(d);m.add(A.WAKE,fade(lowpass(saw(38+4*np.sin(pi2*.8*u),u,30),190+130*u,1.6)*(.5+.4*u)*(.7+.3*np.sin(pi2*13*u)),.12,.04)*.8,1.15,0,.2);m.add(A.WAKE,noise(tt(.7),420,.8)*np.sin(np.pi*tt(.7)/.7),.8,0,.15)
for j in range(3): m.add(A.WAKE+.55+.36*j,squeak(.12,1000+150*j,1700),.42,0,.1)
m.add(A.WAKE+.44,snap(),.8,0,.4);m.add(A.LOOK-.02,squeak(.30,500,320),.55,.3,.08);m.add(A.LOOK+.30,gulp(-.1),.7,.3,.08)
d=A.BACK-A.ROAR-.02;u=tt(d);x=u/d;ro=np.tanh(3*lowpass(saw(72*(1+.4*np.sin(np.pi*x**.5)+.05*np.sin(pi2*23*u)),u,40),700+1500*np.sin(np.pi*x**.7),2.2)+.9*noise(u,650,.8));m.add(A.ROAR,fade(ro,.02,.02)*.75,1.35,0,.2);m.add(A.ROAR+.12,yell(.8,390),.75,.3,.12);m.add(A.LEAP,whoosh(.45,300,2200),.9,0,.05)
t=A.BACK-.03;m.add(t,chomp(3),1.6,0,.1);m.add(t,boom(140,34,.6,6),1.4,0,.15);m.add(t+.30,gulp(1.6),1.2,0,.12)
# who is in there
t=A.OPEN2;m.add(t,creak(.36),.7,0,.3);m.add(t+.62,voice(.13,110,600),.6,-.1,.2);m.add(t+.80,voice(.13,100,600),.6,-.1,.2);m.add(t+1.0,voice(.30,300,800),.45,.15,.15)
for j,n in enumerate((67,66,65,64)): m.add(t+.30+.21*j,pizz(n-12,.4),.55,0,.15)
m.add(A.SHUT2,slam(),1.3,0,.25)
groove(A.NEXT-.01,A.TEND-.02,1.,(A.TEND-A.NEXT)/6);m.add(A.NEXT+.02,bell(84,.9),.7,.2,.3);m.add(A.NEXT+.14,bell(79,.9),.6,.2,.3)
m.save(sys.argv[1])
