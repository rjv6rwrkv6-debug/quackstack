"""Sound, locked to the clock in anim.py. Every one down the tower is a step lower; silences before the bite, the lightning, the sneeze and the fall."""
import sys,numpy as np
import anim as A
from synth import *
m=Mix(A.TEND);R=np.random.default_rng(22)
def scream(d,f): u=tt(d);x=u/d;return fade(np.tanh(2.2*lowpass(saw(f*(1+.35*np.sin(np.pi*x**.6)+.05*np.sin(pi2*15*u)),u,26),1300+1700*np.sin(np.pi*x),2.2))*np.sin(np.pi*np.clip(x,0,1)**.45)**.7,.008,.06)*.42
def yowl(d,f): u=tt(d);x=u/d;return fade(np.tanh(2*svf(saw(f*(1+.9*np.sin(np.pi*x**.7)+.03*np.sin(pi2*28*u)),u,36),900+2100*np.sin(np.pi*x),2.6,sr,0))*np.sin(np.pi*x**.5)**.7,.01,.06)*.65
def growl(d,f): u=tt(d);x=u/d;return fade(np.tanh(2*svf(saw(f*(1+.12*np.sin(np.pi*x)),u,50)*(1+.7*np.sin(pi2*27*u)),420+260*np.sin(np.pi*x),2.,sr,0))*np.sin(np.pi*x**.6)**.6,.02,.06)*.7
def groan(d,f): u=tt(d);x=u/d;return fade(np.tanh(1.8*svf(saw(f*(1+.25*np.sin(np.pi*x)+.03*np.sin(pi2*7*u)),u,40),260+260*np.sin(np.pi*x),3.,sr,0))*np.sin(np.pi*x**.6)**.7,.02,.08)*.75
def trumpet(d,f): u=tt(d);x=u/d;return fade(np.tanh(2.4*svf(saw(f*(1+.55*np.sin(np.pi*x**.6)+.04*np.sin(pi2*22*u)),u,34),1300+1400*np.sin(np.pi*x),1.8,sr,0)+.5*noise(u,2600,1.))*np.minimum(1,(1-x)*3),.006,.08)*.6
def creak(d,a,b): u=tt(d);x=u/d;f=a*(b/a)**x;ph=np.cumsum(f)/sr;return fade(svf(np.where((ph%1)<.04,1.,0.)-.04,1100+500*x,9.,sr,0)*3.5,.02,.03)
def buzz(d,f): u=tt(d);return fade(lowpass(saw(f*(1+.06*np.sin(pi2*5.3*u)),u,30),2600,1.)*(1+.3*np.sin(pi2*31*u)),.03,.05)*.28
def air(d,a,b): u=tt(d);x=u/d;return fade(noise(u,a+(b-a)*x,.9),.03,.03)*.8
def heart(t,g=1.): m.add(t,kick(.24),g,0,.05);m.add(t+.13,kick(.18),.65*g,0,.05)
def beat(a,b,root,dt,g=1.):
    n=int(round((b-a)/dt))
    for i in range(n):
        t=a+i*(b-a)/n;m.add(t,bass(root+(0,0,12,0,3,0,10,12)[i%8],dt*1.1),.56*g,0,.03)
        if i%2==0: m.add(t,kick(.2),.55*g,0,.02)
        if i%4==2: m.add(t,snare(.15),.45*g,0,.08)
        m.add(t,hat(.04),.26*g,.2,0)
D=.15
def step(t,i,big=0): m.add(t,stab((62-3*i,69-3*i,74-3*i),.25),.75,0,.2);m.add(t,boom(150-15*i,44-3*i,.35+.05*i,8-.8*i),1.+.15*i,0,.15)
def move(a,b): m.add(a,whoosh(b-a+.12,2600,380),1.,0,.1)
# falling (this is also the end of the film): wind and a scream
m.add(0,scream(.62,900),1.,-.15,.12);m.add(0,air(.9,1500,500)*np.linspace(1,0,len(tt(.9))),1.,0,.05);beat(0,A.GAPE,45,D);m.add(.72,scream(.34,1010),.6,-.15,.12);m.add(.30,growl(.7,110),.7,.1,.1)
# the cat bites
step(A.TOB+.16,0);m.add(A.GAPE,growl(A.SNAP-A.GAPE-.12,95),1.1,0,.1);heart(A.GAPE+.02,1.);heart(A.GAPE+.32,1.2)
m.gate(A.SNAP-.10,A.SNAP-.005,.01)
m.add(A.SNAP,chomp(0),1.9,0,.15);m.add(A.SNAP,clap(),1.,0,.2);m.add(A.SNAP,boom(180,40,.4,8),1.5,0,.2);m.add(A.SNAP-.02,slide(.34,500,1500,.02),.7,-.1,.1);m.add(A.CLAW-.02,squeak(.12,1300,700),.8,0,.1);m.add(A.CLAW+.02,yowl(.42,430),1.2,.05,.15);m.add(A.CLAW,crackle(.10,14,3000,8000),.8,0,.1)
# the bear and the storm
move(A.TOC,A.TOC+.36);step(A.TOC+.20,1);beat(A.TOC+.2,A.DARK,42,D);d=A.TOD-A.TOC;u=tt(d);m.add(A.TOC+.15,fade(highpass(R.standard_normal(len(u)),3000)*.10,.15,.2),.9,0,.1);m.add(A.TOC+.42,growl(.42,75),1.1,.1,.1)
u=tt(A.BANG-A.DARK);m.add(A.DARK,fade(np.sin(pi2*55*u)*.5+np.sin(pi2*58.3*u)*.4,.05,.02),.9,0,.2);m.gate(A.BANG-.09,A.BANG-.004,.01)
u=tt(1.0);m.add(A.BANG,boom(230,26,1.1,3.6),2.1,0,.4);m.add(A.BANG,fade(noise(u,2600*np.exp(-u*5)+160,.7)*np.exp(-u*4.5),.001,.1),2.0,0,.4);m.add(A.BANG,crackle(.3,40,1800,7000),1.2,0,.2);u=tt(A.XR);m.add(A.BANG,fade(np.tanh(3*saw(118*(1+.3*np.sign(np.sin(pi2*33*u))),u,40)),.002,.02),.75,0,.1);m.add(A.BANG+.02,yowl(.30,620),.8,0,.2)
for h in(.66,.84): m.add(A.BANG+h,mar(79),.55,.1,.15)
m.add(A.BANG+.42,steam(.4,500,260),.5,0,.15)
# the elephant and the bee
move(A.TOD,A.TOD+.38);step(A.TOD+.22,2);beat(A.TOD+.22,A.INH,40,D);m.add(A.BEE-.2,buzz(A.SN-A.BEE+.2,235)*np.minimum(1,.4+tt(A.SN-A.BEE+.2)[:len(buzz(A.SN-A.BEE+.2,235))]*1.2),1.,.3,.05)
d=A.SN-A.INH-.12
for k in range(3): m.add(A.INH+k*d/3,slurp(d/3*.92,300+160*k,700+380*k),1.1,0,.1);m.add(A.INH+k*d/3,trumpet(d/3*.8,190+45*k),.32,0,.1)
m.gate(A.SN-.11,A.SN-.004,.01)
m.add(A.SN,trumpet(.42,330),1.6,0,.25);u=tt(.45);m.add(A.SN,fade(noise(u,1900*np.exp(-u*4)+400,.8)*np.exp(-u*7),.001,.05),1.9,0,.2);m.add(A.SN,boom(200,40,.4,8),1.5,0,.2);m.add(A.SN+.05,slide(.34,420,900,.03),.6,.1,.1);m.add(A.SN+.08,yowl(.28,560),.6,-.1,.2)
m.add(A.LAND,boom(170,24,.9,4),2.1,0,.3);m.add(A.LAND,clap(),.9,0,.3);m.add(A.LAND+.03,groan(.45,120),1.,0,.2)
# the whale
move(A.TOE,A.TOE+.34);step(A.TOE+.18,3);beat(A.TOE+.2,A.TOF,37,D);m.add(A.TOE+.30,groan(.55,62),1.5,0,.35);m.add(A.TOE+.62,squeak(.18,420,560),.8,0,.1)
# and the bucket. Nothing under it
m.add(A.TOF,whoosh(.55,2000,240),1.,0,.1);m.add(A.TOF+.36,stab((49,52,55),.5,2200),.8,0,.3);m.add(A.TOF+.36,boom(120,34,.6,5),1.2,0,.2)
u=tt(A.UPR-A.TOF-.3);m.add(A.TOF+.4,fade(noise(u,420+160*np.sin(pi2*.7*u),1.6),.1,.1)*.45,.8,0,.2);m.add(A.TOF+.52,creak(.40,26,44),1.3,.3,.15);m.add(A.TOF+.92,creak(.24,40,24),1.1,.3,.15);m.add(A.TOF+.56,mar(88),.35,-.3,.3);m.add(A.TOF+.75,mar(84),.35,.2,.3)
# up the rope
d=A.MSE-A.UPR;u=tt(d);x=u/d;m.add(A.UPR,fade(np.sin(sweep(220*7**x*(1+.03*np.sin(pi2*26*u))))*.4+noise(u,500*8**x,1.5)*.7,.02,.004),1.1,0,.1)
for k in range(4): m.add(A.UPR+d*(k+1)/5,snap(),.8,0,.1);m.add(A.UPR+d*(k+1)/5,mar(60+5*k),.6,0,.1)
m.add(A.MSE,stab((38,45,50,57),.6,5200),1.3,0,.35);m.add(A.MSE,boom(210,28,.9,4),1.9,0,.3);m.add(A.MSE+.02,scream(.30,980),.7,-.1,.15)
m.add(A.LOOK,squeak(.10,700,1300),.7,0,.1);m.add(A.LOOK+.16,mar(71),.5,.1,.2);m.add(A.CAM_,squeak(.09,900,1500),.7,0,.1);m.add(A.CAM_+.17,mar(76),.5,0,.2)
m.add(A.WIDE,whoosh(.42,900,3000),.9,0,.1);u=tt(A.DROP-A.WIDE-.42);m.add(A.WIDE+.36,fade(noise(u,600+200*np.sin(pi2*.8*u),1.6),.1,.05)*.35,.8,0,.2);m.add(A.DROP-.38,squeak(.10,300,240),.7,0,.2);m.add(A.DROP-.20,mar(52),.5,0,.3)
m.gate(A.DROP-.08,A.DROP-.004,.01)
for i,(n,z) in enumerate(((36,groan(.55,70)),(43,trumpet(.45,260)),(48,growl(.45,140)),(55,yowl(.45,520)))): h=A.FT[i];m.add(h,pizz(n+12),1.5,(-.2,.2,-.1,.1)[i],.15);m.add(h,boom(150+20*i,50+6*i,.25,11),1.1,0,.1);m.add(h,z*np.linspace(1,.15,len(z)),1.1,(-.2,.2,-.1,.1)[i],.3);m.add(h,slide(.5,1000+220*i,220,.01),.45,0,.15)
m.add(A.ALONE+.25,mar(83),.5,0,.25);m.add(A.ALONE+.34,squeak(.12,500,760),.5,0,.2)
m.add(A.YANK,snap(),1.6,0,.1);m.add(A.YANK,slide(.17,1500,260,.0),1.,0,.1);m.add(A.YANK,boom(160,40,.3,9),1.4,0,.15)
d=A.TEND-A.CUT;m.add(A.CUT,air(d,900,1500)*np.linspace(.6,1,len(tt(d))),1.,0,.05);m.add(A.CUT+.04,scream(d-.06,1040),1.,-.15,.12);beat(A.CUT+.1,A.TEND,45,D);m.add(A.CUT+.30,growl(.4,105),.8,.1,.1)
if __name__=='__main__': m.save(sys.argv[1] if len(sys.argv)>1 else 'a.wav')
