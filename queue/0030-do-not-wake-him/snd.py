"""Sound for the film, locked to the clock in anim.py. Everything loud leaves him asleep; the quietest sound in the film wakes him."""
import sys,numpy as np
import anim as A
from synth import *
m=Mix(A.TEND);R=np.random.default_rng(4)
def voice(f0,d,g=1.,s=1.,F=((500,120,1.),(1000,160,.5),(2500,260,.22)),att=.02,rel=.08,rough=0.,vib=.01):
    u=tt(d);f=(f0(u/d) if callable(f0) else f0*np.ones(len(u)))*(1+vib*np.sin(pi2*6*u));ph=sweep(f);o=np.zeros(len(u));fm=f.mean()
    for h in range(1,min(50,int(9000/fm))):
        w=sum(a*np.exp(-((h*fm-c*s)/(b*s*1.4))**2) for c,b,a in F)+.10/h+.3*(h==1);o+=w*np.sin(ph*h+h*.7)
    o*=1+rough*np.sin(pi2*33*u);return fade(np.tanh(o/np.abs(o).max()*1.5),att,rel)*.42*g
AH=((820,150,1.),(1300,180,.7),(2700,260,.3));OO=((420,110,1.),(900,150,.3),(2500,260,.1));EE=((320,90,1.),(2300,240,.55),(3000,260,.25))
def drone(d,f,g=1.): u=tt(d);x=u/d;return fade(lowpass(saw(f,u,20)+saw(f*1.011,u,20)+saw(f*1.498,u,16)*.6,200+620*x,1.4)*(.3+.7*x),.05,.03)*.33*g
def heart(t,g=1.): m.add(t,boom(75,44,.22,14),1.1*g,0,.03);m.add(t+.15,boom(62,40,.2,15),.8*g,0,.03)
def snore(t,g=1.):   # in through the nose, out as a small whistle
    u=tt(.42);x=u/.42;m.add(t,fade(noise(u,520+260*x,2.5)*np.sin(np.pi*x)*(1+.7*np.sin(pi2*29*u)),.05,.08),.55*g,-.35,.1);u=tt(.46);x=u/.46;m.add(t+.52,fade(np.sin(sweep(1150*(1-.28*x)*(1+.012*np.sin(pi2*7*u))))*np.sin(np.pi*x)**1.2+.3*noise(u,1500,2)*np.sin(np.pi*x),.05,.1),.16*g,-.35,.2)
def thud(t,g=1.): m.add(t,boom(115,36,.45,7),1.4*g,0,.15);m.add(t,snare(),.5*g,0,.2);u=tt(.3);m.add(t,fade(lowpass(R.standard_normal(len(u)),1100*np.exp(-u*9)+150)*np.exp(-u*11),.002,.05),.9*g,0,.15)
def china(t,g=1.,pan=0.):
    for k in range(5): m.add(t+k*.028*R.uniform(.5,1.4),glass(R.integers(90,108),.25),.42*g*R.uniform(.5,1),pan+R.uniform(-.3,.3),.25)
    m.add(t,crackle(.16,12,2600,8000),.7*g,pan,.2)
def rev(x): return x[::-1].copy()
def back(D):   # when the clock of the destruction passes D on its way back
    t=np.linspace(A.SUCK,A.YAWN-.101,4000);d=np.array([A.dmg(q) for q in t]);return float(t[np.argmin(np.abs(d-D))])
# 1 the foot
m.add(0,drone(A.STEP,hz(33)),1.3,0,.2);heart(.03,1.2);heart(.30,1.4);m.add(.10,squeak(.30,300,420),.35,.3,.2);m.add(0,slide(A.STEP-.02,900,520,.03,9),.10,.2,.2)
m.gate(A.STEP-.05,A.STEP-.004,.012)
m.add(A.STEP,boom(160,40,.3,9),1.5,0,.1);m.add(A.STEP,snap(),1.3,.1,.1);m.add(A.STEP,crackle(.12,9,1500,5200),1.,.1,.1)
for n in(82,83,89): m.add(A.STEP,lead(n,.30),.42,0,.3)
m.add(A.STEP+.05,voice(lambda x:520*(1+.5*np.minimum(1,x*3)),.30,.9,1.35,EE,rough=.3),.8,.2,.15)
# the kettle
u=tt(A.BOLT-A.FULL+.30);x=u/u[-1];m.add(A.FULL-.28,fade(voice(lambda q:150*(1+1.5*q**1.6+.04*np.sin(pi2*13*q)),len(u)/sr,1.,.8,F=((260,80,1.),(700,120,.25),(1900,200,.08)),rough=.45)[:len(u)],.03,.02),1.5,.15,.1)
u=tt(A.BOLT-A.FULL-.1);x=u/u[-1];f=900*(3.1)**x;m.add(A.FULL+.1,fade((np.sin(sweep(f*(1+.012*np.sin(pi2*28*u))))*.5+.3*np.sin(sweep(f*1.5))+highpass(R.standard_normal(len(u)),4500)*.3)*x**1.8,.02,.01),.62,0,.15)
m.add(A.FULL,drone(A.BOLT-A.FULL,hz(38)),1.1,0,.1)
for i,t in enumerate(np.linspace(A.FULL+.05,A.BOLT-.1,7)): m.add(t,boom(80+i*8,48,.13,20),.9,0,.03)
m.add(A.BOLT-.02,whoosh(.26,500,3800),1.3,.4,.1);m.gate(A.BOLT+.20,A.BOLT+.225,.01);
# 2 the hill
for i in range(6): m.add(A.EXT+i*.058,boom(140,70,.08,26),.9,-.5+i*.1,.05);m.add(A.EXT+i*.058,hat(),.4)
u=tt(A.SCR-A.RUNIN-.07);x=u/u[-1];m.add(A.RUNIN+.02,fade(noise(u,500*(4.5**x),1.5)*x**1.1,.03,.02),1.1,0,.1)
m.gate(A.SCR-.055,A.SCR-.004,.01)
d=A.PHEW-A.SCR
m.add(A.SCR,voice(lambda x:205*(1+.42*np.sin(np.pi*np.minimum(1,x*1.5))**.8-.30*x**2)*(1+.03*np.sin(pi2*7*x)),d+.05,1.9,.88,F=((820,170,1.),(1250,190,.8),(2700,320,.45)),att=.015,rel=.16,rough=.5),1.5,0,.45)
m.add(A.SCR,voice(lambda x:412*(1+.42*np.sin(np.pi*np.minimum(1,x*1.5))**.8-.30*x**2),d,1.2,1.1,AH,rough=.35,rel=.2),.7,.1,.5)
m.add(A.SCR,boom(110,30,.9,3.),1.4,0,.2);u=tt(d);m.add(A.SCR,fade(lowpass(R.standard_normal(len(u)),700)*np.exp(-u*1.5),.01,.2),.55,0,.2)
m.add(A.SCR+.24,voice(lambda x:900*(1+.5*x),.16,.7,1.5,OO),.6,.5,.3)
m.add(A.CRK,crackle(.35,34,900,5200),1.5,.4,.4);m.add(A.CRK,snap(),1.4,.4,.3);m.add(A.CRK,boom(130,34,.6,6),1.3,.3,.3)
m.add(A.PHEW+.02,voice(lambda x:330*(1-.35*x),.42,1.,.9,AH,rel=.2),.8,0,.25)
for i,n in enumerate((79,83,86)): m.add(A.PHEW+.04+i*.07,mar(n,.4),.55,.2,.3)
m.add(A.PHEW+.22,slide(A.BOOM-A.PHEW-.24,2100,420,.008,11)*np.linspace(.10,1,len(tt(A.BOOM-A.PHEW-.24)))**1.7,.85,.3,.3)
# 3 home again, on tiptoe
for i,n in enumerate((48,55,51,58,55,60)): m.add(A.BACK+.03+i*.095,pizz(n,.3),1.0,.3-.1*i,.15)
snore(A.BACK+.06,1.)
m.add(A.LOOK,voice(lambda x:420*(1+.5*x),.20,.9,1.1,OO),.7,.2,.15);m.add(A.LOOK,drone(A.BOOM-A.LOOK,hz(36)),1.2,0,.2)
m.gate(A.BOOM-.035,A.BOOM-.004,.01)
# 4 the moon comes down
m.add(A.BOOM,boom(140,24,1.3,2.6),1.9,0,.25);m.add(A.BOOM,boom(210,40,.3,10),1.4,0,.1);m.add(A.BOOM,snap(),1.5,0,.1);u=tt(1.0);m.add(A.BOOM,fade(lowpass(R.standard_normal(len(u)),3800*np.exp(-u*3.5)+160)*np.exp(-u*3.6),.002,.2),1.5,0,.2);m.add(A.BOOM+.02,crackle(.5,40,700,4200),1.3,0,.2)
m.add(A.BOOM+.05,whoosh(.5,400,2600),.9,.2,.2);m.add(A.BOOM+.14,voice(lambda x:640*(1+.25*np.sin(pi2*3.5*x)),.60,1.,1.25,AH,rough=.3,rel=.2),.75,.3,.25)
for d0,g,p in((A.DB,1.25,0),(A.DL,1.05,-.6),(A.DR,1.15,.6)): m.add(A.BOOM+d0,squeak(.34,210,120),.5,p,.2);thud(A.BOOM+d0+A.LAND,g)
for i in range(3): china(A.BOOM+A.DB+.05+.05*i+.72,1.3,-.3+.3*i)
# the last plate
t0=A.BOOM+A.DB+.20+.60;te=A.TINK-.02;q=t0;iv=.15
while q<te-.02: m.add(q,glass(93+(int(q*50)%2)*2,.13),.62*(1-.45*(q-t0)/(te-t0)),.35,.2);iv=max(.028,.15*((te-q)/(te-t0))**.75);q+=iv
m.gate(A.TINK-.01,A.TINK+.005,.005);m.add(A.TINK+.006,glass(86,.5),.8,.35,.35)
snore(A.TINK-.52-.06,.75)
m.add(A.TINK+.20,fade(noise(tt(.34),900,1.1)*np.sin(np.pi*tt(.34)/.34),.03,.1),.60,.2,.15);m.add(A.TINK+.20,voice(lambda x:250*(1-.25*x),.30,.6,.9,AH,rel=.15),.6,.2,.2)
# 5 pop
m.add(A.CLOSE+.02,squeak(A.POP-A.CLOSE-.04,520,1250),.50,0,.15);m.gate(A.POP-.03,A.POP-.003,.01)
u=tt(.07);m.add(A.POP,fade(np.sin(sweep(500+1500*np.exp(-u*60)))*np.exp(-u*55),.001,.02),1.1,0,.35)
m.gate(A.POP+.085,A.OPEN-.005,.02)
for i,n in enumerate((84,91)): m.add(A.OPEN+.012*i,glass(n,.5),.8,0,.35)
m.add(A.OPEN+.26,mar(96,.15),.6,0,.1);m.add(A.OPEN+.32,mar(93,.15),.5,0,.1);heart(A.OPEN+.16,.8)
# 6 oh no
for n in(50,56,62,69,75): m.add(A.MON,stab((n,),.5),.85,0,.3)
m.add(A.MON,boom(90,36,.4,7),1.1);m.add(A.MON+.10,voice(lambda x:600*(1+.06*np.sin(pi2*9*x)),.32,.7,1.3,EE,rough=.2),.55,.1,.15);heart(A.MON+.18,1.3)
for i in range(3): m.add(A.SAD+.02+i*.115,voice(lambda x:560*(1+.16*np.sin(np.pi*x))*(1+.05*i),.095,1.,1.5,F=((600,140,1.),(1700,240,.5),(3000,300,.3)),rel=.03),.85,0,.1)
# the deepest breath in the world
d=A.YAWN-.12-A.INH;u=tt(d);x=u/d;m.add(A.INH,fade(noise(u,300*(9.**x),1.1)*(.15+.85*x**1.1)+.5*lowpass(R.standard_normal(len(u)),260)*x,.05,.01),1.5,0,.15);m.add(A.INH,voice(lambda q:430*(1+1.0*q**1.3),d,.9,1.45,AH,att=.2,rel=.02)*np.linspace(.15,1,len(tt(d)))[:len(voice(lambda q:430+0*q,d))],.75,0,.25);m.add(A.SUCK,drone(d-(A.SUCK-A.INH),hz(40)),1.2,0,.2)
for i in range(3): t=back(A.DB+.05+.05*i+.72);m.add(t-.20,rev(crackle(.16,12,2600,8000)),.8,-.2,.1);m.add(back(A.DB+.05+.05*i),glass(95+i*2,.25),.8,-.2,.2)
for d0,g in((A.DB,1.1),(A.DL,.95),(A.DR,.95)): t=back(d0);m.add(t,boom(150,60,.18,16),1.3*g,0,.1);m.add(t,clap(),.6*g,0,.1);m.add(t-.22,whoosh(.22,400,1800),.7*g,0,.1)
t=back(.01);m.add(t,boom(170,46,.35,9),1.7,0,.1);m.add(t,snare(),.9,0,.1);m.add(t,snap(),1.)
m.gate(A.YAWN-.05,A.YAWN-.004,.015)
# 7 it was a yawn
m.add(A.YAWN,voice(lambda x:620*(1-.42*x**.8),.52,1.1,1.45,AH,att=.05,rel=.16),.9,-.1,.3)
for i in range(2): m.add(A.SHUT+.02+i*.13,slurp(.05,900,1900),.7,-.1,.05);m.add(A.SHUT+.06+i*.13,chomp(-4),.25,-.1,.05)
# 8 and now just one small step
snore(A.END-.02,.9)
m.add(A.END+.14,fade(noise(tt(.30),800,1.1)*np.sin(np.pi*tt(.30)/.30),.03,.1),.55,.2,.15);m.add(A.END+.14,voice(lambda x:240*(1-.25*x),.26,.6,.9,AH,rel=.15),.55,.2,.2)
for i in range(4): m.add(A.SLID-.36+.095*i*(1.+.05*i),mar(76+i*3,.12),.8-.1*i,-.5+.25*i,.15);m.add(A.SLID-.36+.095*i,snap(.05),.5,-.5+.25*i,.05)
m.add(A.SLID,glass(98,.7),.7,.3,.4);m.add(A.SLID+.04,glass(105,.6),.45,.3,.4);m.add(A.SLID+.05,drone(A.TEND-A.SLID-.05,hz(33)),.9,0,.2);heart(A.SLID+.16,.9);heart(A.SLID+.38,1.)
m.save(sys.argv[1] if len(sys.argv)>1 else 'a.wav')
