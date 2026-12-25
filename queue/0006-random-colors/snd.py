"""Sound locked to events.txt: rising notes on the doublings, rattle from the real motion energy, a quack at the reveal."""
import sys,os,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
from synth import *
L=[l.split() for l in open('events.txt')];hits=[float(l[1]) for l in L if l[0]=='hit'];E=np.array([float(l[3]) for l in L if l[0]=='f']);D=12.8;m=Mix(D);RG=np.random.default_rng(2)
ST0,ST1,QU,OPEN=3.35,7.65,9.05,11.60
for i,t in enumerate(hits):
    for j,n in enumerate((0,7,12)[:2+(i>1)]): m.add(t+.012*j,mar(57+n+(0,3,5,10)[i],.9),.95,(-.3,.3,0)[j],.25)
    m.add(t,boom(150+20*i,42,.5,7),1.0+.12*i,0,.1);m.add(t,kick(),.7);m.add(t+.02,glass(81+(0,3,5,10)[i],.6),.35,.2,.3)
# rattle: thousands of small clicks, as many as the motion deserves
e=np.sqrt(E/E[:int(OPEN*30)].max())
for f,v in enumerate(e):
    for _ in range(int(min(16,2+16*v)) if v>.03 else 0):
        u=tt(.022);m.add(f/30+RG.random()/30,np.sin(pi2*RG.uniform(1500,4600)*u)*np.exp(-u*RG.uniform(180,340)),RG.uniform(.02,.10)*(.4+min(1.2,v)),RG.uniform(-.8,.8),.04)
t=np.arange(int(D*sr))/sr;env=np.interp(t,(np.arange(len(e))+.5)/30,np.minimum(e,1.1));bed=lowpass(R.standard_normal(len(t)),500+2300*env,.8)*env**1.4;m.add(0,bed,.42,0,.05)
# the stirring: a swoosh on every turn, a chord that climbs
T=2*np.pi/8.6;k=0;x=ST0
while x<ST1-.2: m.add(x,whoosh(T*.9,300+110*k,900+260*k),.55,(-.5,.5)[k%2],.15);m.add(x,bass(33+(0,3,5,7,8,10)[k%6],.55,.7),.75,0,.05);m.add(x+T/2,bass(33+(0,3,5,7,8,10)[k%6]+12,.25,.7),.45,0,.05);x+=T;k+=1
u=tt(ST1-ST0+1.);p=u/u[-1];m.add(ST0,fade(sum(np.sin(sweep(hz(n)*(1+.0*u))) for n in(57,64,69,73))*p**2*(.75+.25*np.sin(pi2*6*u)),.1,.25)*.16,1.0,0,.35)
# reveal
for j,n in enumerate((57,64,69,73,76,81)): m.add(8.55+j*.06,bell(n+12,1.9),.50,(-.5,.5)[j%2],.45)
m.add(QU,quack(.35,.30,.1),1.35,0,.15);m.add(QU,stab((57,64,69),.3),.5,0,.2);m.add(QU+.62,quack(-.1,.16,.2),.85,.1,.12)
m.add(10.75,quack(-.25,.13,.35),.7,-.1,.12)
# the floor goes
m.add(OPEN,snap(),1.0,0,.2);m.add(OPEN,boom(120,30,.8,4),1.2,0,.2);m.add(OPEN,slide(.7,900,140,.02,12),.45,0,.15)
m.save(sys.argv[1])
