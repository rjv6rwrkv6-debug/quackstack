"""Sound for the film, locked to the clock in anim.py. One small voice asks "hug?" three times: twice his, once somebody else's."""
import sys,numpy as np
import anim as A
from synth import *
m=Mix(A.TEND);R=np.random.default_rng(4);E_=A.TEND
def voice(f0,d,g=1.,s=1.,F=((500,120,1.),(1000,160,.5),(2500,260,.22)),att=.02,rel=.08,rough=0.,vib=.01):
    u=tt(d);f=(f0(u/d) if callable(f0) else f0*np.ones(len(u)))*(1+vib*np.sin(pi2*6*u));ph=sweep(f);o=np.zeros(len(u));fm=f.mean()
    for h in range(1,min(50,int(9000/fm))):
        w=sum(a*np.exp(-((h*fm-c*s)/(b*s*1.4))**2) for c,b,a in F)+.10/h+.3*(h==1);o+=w*np.sin(ph*h+h*.7)
    o*=1+rough*np.sin(pi2*33*u);return fade(np.tanh(o/np.abs(o).max()*1.5),att,rel)*.42*g
def hug(t,f=330.,g=1.,d=.34,s=1.25,pan=0.):   # h-u-g? the pitch goes up at the end, like every question
    m.add(t,fade(noise(tt(.06),1600,1.2),.01,.03)*.35*g,1.,pan,.1);m.add(t+.04,voice(lambda x:f*(1-.12*np.sin(np.pi*x*.9)+.55*x**2.2),d,1.1*g,s,F=((640,140,1.),(1150,170,.55),(2600,260,.25)),rel=.05),1.,pan,.15);m.add(t+.04+d-.02,boom(150,90,.06,40)*.5*g,1.,pan,.05)
def rub(d,a,b,g=1.): u=tt(d);x=u/d;f=a*(b/a)**x*(1+.05*np.sin(pi2*(21+14*x)*u));return fade(np.tanh(2.2*np.sin(sweep(f))+.9*np.sin(2*sweep(f)))*(.35+.65*x)*(.7+.3*np.sin(pi2*29*u)),.008,.02)*.32*g   # a finger on a balloon
def pop(t,g=1.,f=1.,pan=0.): u=tt(.30);m.add(t,fade(highpass(R.standard_normal(len(u)),900/f)*np.exp(-u*55)*1.3+noise(u,700/f,.8)*np.exp(-u*26)*.9,.0006,.05),g,pan,.22);m.add(t,boom(230/f,60/f**.5,.30*f,13/f),1.1*g,pan,.1)
def fart(t,d,a,b,g=1.,pan=0.,w=34):   # air leaving through a rubber neck
    u=tt(d);x=u/d;f=a*(b/a)**x*(1+.14*np.sin(pi2*7.3*u)+.07*np.sin(pi2*17*u));r=(np.sin(pi2*np.cumsum(w*(1+.4*np.sin(pi2*5*u)))/sr)>-.3)*1.;r=lowpass(r,260,.7);y=np.tanh(2.5*lowpass(saw(f,u,30)*r*1.6,1500+1800*(1-x),1.6))*.6+.35*noise(u,2600,.8);m.add(t,fade(y,.01,.06),.62*g,pan,.12)
def eek(d,f,g=1.): u=tt(d);x=u/d;q=f*(1+.35*np.sin(np.pi*x**.6)+.06*np.sin(pi2*19*u));return fade(np.sin(sweep(q))+.6*np.sin(2*sweep(q)),.006,.05)*.3*g
def drone(d,f,g=1.): u=tt(d);x=u/d;return fade(lowpass(saw(f,u,20)+saw(f*1.011,u,20)+saw(f*1.498,u,16)*.6,200+520*x,1.4)*(.3+.7*x),.10,.05)*.33*g
def growl(d,f=62,g=1.): u=tt(d);x=u/d;y=saw(f*(1+.06*np.sin(pi2*5*u)),u,40)*(.55+.45*np.sin(pi2*27*u));return fade(np.tanh(2.2*lowpass(y,900+1300*np.sin(np.pi*x),1.6)),.03,.08)*.45*g
def heart(t,g=1.): m.add(t,boom(75,44,.22,14),1.1*g,0,.03);m.add(t+.15,boom(62,40,.2,15),.8*g,0,.03)
def step(t,g=1.): m.add(t,boom(105,52,.16,18),.8*g,-.3,.05);m.add(t+.01,rub(.06,300,420),.3*g,-.3,.05)
# 1 the dog. The first question hangs over the loop: it is asked behind the torn picture
hug(E_-.40,330,1.15,.38);hug(.36,345,1.0,.30)
for i,t in enumerate((.10,.42,.66)): step(t)
m.add(0,drone(A.HUG1,hz(33)),.95,0,.2);heart(.02,.9);heart(.52,1.1)
for i in range(7): m.add(.02+i*.135,eek(.09,900+70*(i%3)+40*i),.42,.45,.12);m.add(.05+i*.135,rub(.07,620+60*i,820+60*i),.35,.45,.05)   # he trembles, and he squeaks
m.add(A.LUNGE-.02,whoosh(.24,500,1900),.8,0,.1);m.add(A.LUNGE+.02,eek(.22,1250),.6,.4,.15);m.add(A.HUG1,boom(140,60,.2,14),.9,0,.1)
m.add(A.HUG1+.04,rub(.40,380,1700),1.25,.2,.05);m.add(A.HUG1+.02,voice(lambda x:260*(1+.10*np.sin(np.pi*x)),.36,.6,1.2,F=((300,90,1.),(900,150,.2))),.6,-.2,.1)
m.gate(A.POP1-.05,A.POP1-.003,.005)
pop(A.POP1,1.5,1.25);m.gate(A.POP1+.34,A.POP1+.40,.02)
for i,n in enumerate((79,76,72)): m.add(A.POP1+.30+i*.10,pizz(n,.3),.45,-.1,.3)
m.add(A.LAND,rub(.10,700,300),.6,.1,.1);m.add(A.LAND,boom(130,70,.12,22),.7,.1,.1);m.add(A.LAND+.12,mar(88,.2),.4,.2,.2);m.add(A.LAND+.28,mar(84,.2),.4,.2,.2)
# 2 the elephant
m.add(A.PAN,whoosh(.28,500,1600),.6,.3,.1);step(A.PAN+.10);hug(A.BUB2,350,1.1,.32,pan=-.3)
for i in range(4): m.add(A.NO+i*.085,rub(.07,330+40*(i%2),300),.6,.4,.05)
m.add(A.NO+.02,voice(lambda x:150*(1+.1*np.sin(20*x)),.26,.8,.8),.7,.4,.1);m.add(A.LEAP-.03,whoosh(.10,900,2600),.7,0,.05);m.add(A.LEAP,boom(150,60,.22,13),1.,0,.1);m.add(A.LEAP+.05,rub(.28,240,900),1.1,.2,.05)
m.add(A.PSS,fade(highpass(R.standard_normal(int(.14*sr)),3500)*np.linspace(.3,1,int(.14*sr)),.01,.01),.6,.1,.05)
fart(A.FLY,A.SUN-A.FLY-.02,240,620,1.25,.1);u=tt(.9);m.add(A.FLY+.03,voice(lambda x:420*(1+.5*np.sin(np.pi*x)+.10*np.sin(50*x)),1.05,.8,.9,rough=.3),.55,.1,.2)
for i,t in enumerate(A.TP_): pop(t,1.05,.8+.08*i,.5-.33*i);m.add(t,mar(72+[0,4,7,12][i],.35),.55,.3-.2*i,.25)
m.add(A.SEE+.02,voice(lambda x:190*(1+.5*x),.34,1.,.9),.8,0,.25);m.gate(A.SUN-.045,A.SUN-.003,.005)
pop(A.SUN,1.7,2.2);m.add(A.SUN,boom(110,30,.8,4.5),1.3,0,.3);m.add(A.SUN+.06,slide(.5,420,60,.01,8),.35,0,.3)
# 3 the dark
m.gate(A.SUN+.50,A.SUN+.56,.06)
for i,(t,n) in enumerate(((5.18,91),(5.25,86),(5.31,93))): m.add(t-.03,mar(n,.15),.34,(-.6,.5,.1)[i],.4)
m.add(A.BIG,stab((26,33,38,44),.7),1.1,0,.45);m.add(A.BIG,boom(95,30,.6,5),1.1,0,.2);m.add(A.BIG+.02,drone(.44,hz(26)),1.,0,.4)
# alone
for i,(n,d) in enumerate(((76,.0),(74,.16),(71,.32),(67,.50))): m.add(A.NIGHT+.06+d,glass(n,1.),.55,0,.5)
m.add(A.NIGHT+.12,voice(lambda x:300*(1.05-.30*x),.44,.9,1.2,F=((420,110,1.),(900,150,.3),(2500,260,.1)),rel=.2),.75,0,.3)
m.add(A.SIT,boom(120,58,.18,16),.9,0,.1);m.add(A.SIT+.04,rub(.10,500,1500),.9,0,.05);m.gate(A.SIT+.17,A.HISS-.02,.015)
d=A.TAKE-A.HISS;u=tt(d);m.add(A.HISS,fade(highpass(R.standard_normal(len(u)),3800)*(.2+.8*u/d)+.3*np.sin(sweep(1400+1900*(u/d)**2)),.01,.005),.5,0,.05);m.add(A.HISS+.06,rub(.20,800,2300),.5,0,.05)
# 4 the planet lets go
m.add(A.TAKE,boom(130,30,.8,4.5),1.4,0,.2);fart(A.TAKE,A.CUT2-A.TAKE+.05,62,150,1.65,0,23);fart(A.TAKE+.04,A.CUT2-A.TAKE,125,420,.7,.2,31);m.add(A.TAKE+.04,voice(lambda x:420*(1+.35*np.sin(np.pi*x*.8)+.05*np.sin(70*x)),1.25,1.1,1.15,rough=.3,F=((820,150,1.),(1300,180,.7),(2700,260,.3))),.85,0,.25)
for i in range(9): m.add(A.TAKE+i*.166,kick(),.6);m.add(A.TAKE+.083+i*.166,hat(),.5,.2)
for i,(h,p,_,_) in enumerate(A.OTHER): pop(h,1.15,1.1,p[0]/14);m.add(h,mar(76+[0,3,7,12][i],.35),.55,p[0]/14,.25)
m.add(A.CUT2-.20,whoosh(.30,300,1700),.9,0,.1)
for i in range(6): t=A.CUT2+.02+i*.095;fart(t,.07,300-32*i,190-20*i,1.1-.10*i,(-1)**i*.4,40)
m.add(A.LIMP-.02,rub(.16,420,130),.9,0,.1);m.gate(A.LIMP+.17,A.LIMP+.22,.02)
m.add(A.LIMP+.26,mar(81,.3),.35,0,.6);m.add(A.LIMP+.34,voice(lambda x:290*(1.05-.25*x),.24,.7,1.2,F=((420,110,1.),(900,150,.3)),rel=.14),.55,0,.5)
# 5 what rises behind him
m.add(A.RISE-.08,drone(A.ROAR-A.RISE+.02,hz(24)),1.5,0,.35);m.add(A.RISE,drone(A.ROAR-A.RISE-.06,hz(31)),1.1,0,.35);heart(A.RISE+.04,1.1);heart(A.RISE+.38,1.3);heart(A.RISE+.64,1.4);m.add(A.TURNB,eek(.16,720),.4,-.2,.2);m.add(A.RISE+.1,growl(.68,42),.8,.2,.3)
m.gate(A.ROAR-.11,A.ROAR-.005,.015)
m.add(A.ROAR,stab((26,32,38,44,50),.6),1.35,0,.35);m.add(A.ROAR,boom(120,28,.7,5),1.5,0,.2);m.add(A.ROAR,growl(A.HUSH-A.ROAR,52),1.7,.1,.25);m.add(A.ROAR,voice(lambda x:150*(1.15-.35*x),A.HUSH-A.ROAR,1.2,.75,rough=.5,F=((760,160,1.),(1200,190,.7),(2500,300,.3))),1.1,0,.25);m.add(A.ROAR+.03,eek(.36,1150),.5,-.3,.2)
m.gate(A.HUSH+.05,A.SHY-.02,.02)
hug(A.SHY,520,1.35,.38,1.5,.15)   # so small a voice
for i,n in enumerate((84,88)): m.add(A.SHY+.40+i*.06,mar(n,.3),.35,.2,.4)
m.add(A.FACE,voice(lambda x:330*(1+.25*x),.14,.9,1.25),.8,0,.2);m.add(A.FACE+.16,voice(lambda x:430*(1+.22*np.sin(np.pi*x)+.05*np.sin(30*x)),.34,1.1,1.25,F=((780,150,1.),(1250,180,.7),(2700,260,.3))),1.,0,.2)
for i,n in enumerate((72,76,79,84,88,91)): m.add(A.FACE+.14+i*.055,bell(n,.7),.42,-.4+.16*i,.35)
m.add(A.HUGM-.05,whoosh(.28,500,2200),.8,0,.1)
for i in range(7): m.add(A.SQZ-.02+i*.016,snap(),.5,-.3+.1*i,.1)   # needles into needles
m.add(A.SQZ,boom(140,50,.35,9),1.2,0,.15)
for n in(60,67,72,76,79): m.add(A.SQZ+.02,bell(n,1.3),.34,0,.4);m.add(A.SQZ+.02,pizz(n,.5),.3,0,.3)
for i,n in enumerate((79,84,88,91,96)): m.add(A.SQZ+.14+i*.075,mar(n,.3),.38,-.4+.2*i,.35)
m.add(A.SQZ+.08,voice(lambda x:280*(1+.08*np.sin(np.pi*x)),.36,.8,1.2,F=((320,90,1.),(900,150,.2))),.55,-.2,.2);m.add(A.SQZ+.10,voice(lambda x:170*(1+.08*np.sin(np.pi*x)),.36,.8,1.,F=((320,90,1.),(900,150,.2))),.6,.2,.2)
m.add(A.POKE+.06,glass(96,.3),.5,.1,.2);m.add(A.POKE+.06,rub(.14,700,1300),1.,.1,.05);m.gate(A.LOOK+.02,A.LOOK+.09,.01)
m.add(A.LOOK+.12,rub(A.BANG-A.LOOK-.19,520,2300),1.0,0,.03);m.gate(A.BANG-.055,A.BANG-.003,.005)
pop(A.BANG,1.7,1.9);m.add(A.BANG,boom(120,36,.35,9),1.2,0,.1)
m.save(sys.argv[1] if len(sys.argv)>1 else 'a.wav')
