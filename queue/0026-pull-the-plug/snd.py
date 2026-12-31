"""Sound for the film, locked to the clock in anim.py. The roar of the first frame is the last note of the shark's song."""
import sys,numpy as np
import anim as A
from synth import *
m=Mix(A.TEND);R=np.random.default_rng(4)
def voice(n,d,g=1.,vib=.016,s=1.,F=((700,130,1.),(1120,160,.65),(2500,260,.28)),att=.04,rel=.10,rough=0.):   # somebody singing "la"
    u=tt(d);f0=hz(n)*(1+vib*np.sin(pi2*5.6*u)*np.minimum(1,u/.18))*(1-.10*np.exp(-u*30));ph=sweep(f0);o=np.zeros(len(u));f=hz(n)
    for h in range(1,min(60,int(9000/f))):
        w=sum(a*np.exp(-((h*f-c*s)/(b*s*1.3))**2) for c,b,a in F)+.10/h+.35*(h==1);o+=w*np.sin(ph*h+h*.7)
    o*=1+rough*np.sin(pi2*31*u);return fade(np.tanh(o/np.abs(o).max()*1.5),att,rel)*.42*g
def drone(d,f,g=1.): u=tt(d);x=u/d;return fade(lowpass(saw(f,u,20)+saw(f*1.011,u,20)+saw(f*1.498,u,16)*.6,200+520*x,1.4)*(.3+.7*x),.10,.06)*.33*g
def rumble(d,f=110,g=1.): u=tt(d);return fade(lowpass(R.standard_normal(len(u)),f,1.3),.06,.12)*2.*g
def rub(d,a,b,g=1.): u=tt(d);x=u/d;f=a*(b/a)**x*(1+.03*np.sin(pi2*38*u));return fade(np.tanh(1.8*np.sin(sweep(f))+.6*np.sin(2*sweep(f)))*(.35+.65*x),.008,.03)*.34*g
def heart(t,g=1.): m.add(t,boom(75,44,.22,14),1.1*g,0,.03);m.add(t+.15,boom(62,40,.2,15),.8*g,0,.03)
def pop(g=1.): u=tt(.22);return fade(np.sin(sweep(180+900*(u/.22)**.5))*np.exp(-u*13)+.4*noise(u,1200,1)*np.exp(-u*60),.001)*g
def bub(f=500,g=1.): u=tt(.09);return fade(np.sin(sweep(f*(1+1.3*u/.09)))*np.exp(-u*30),.002)*.5*g
def gurgle(t,d,g=1.):   # water going down a drain
    u=tt(d);x=u/d;y=noise(u,(500-250*x)*(1+.5*np.sin(pi2*(9+6*x)*u)),2.2)*(.5+.5*np.sin(pi2*(13+5*x)*u))+.5*noise(u,1700,.8);m.add(t,fade(y,.03,.10),.75*g,0,.12)
    for i in range(int(d*16)): m.add(t+d*R.random(),bub(R.uniform(220,900)),.5*g,R.uniform(-.6,.6),.12)
def drop(t,d,g=1.): m.add(t,slide(d,900,170,.02,11),.34*g,0,.15);gurgle(t,d,g);m.add(t,whoosh(d*1.1,1900,300),.55*g,0,.1)
def eek(d,f,g=1.): u=tt(d);x=u/d;return fade(np.sin(sweep(f*(1+.35*np.sin(np.pi*x**.6)+.06*np.sin(pi2*19*u))))+.6*np.sin(2*sweep(f*(1+.35*np.sin(np.pi*x**.6)))),.006,.05)*.3*g
def drips(a,b,g=.3):
    t=a
    while t<b: m.add(t,bub(R.uniform(900,1700)),g,R.uniform(-.5,.5),.5);t+=R.uniform(.10,.24)
def growl(d,f=62,g=1.): u=tt(d);x=u/d;y=saw(f*(1+.06*np.sin(pi2*5*u)),u,40)*(.55+.45*np.sin(pi2*27*u));return fade(np.tanh(2.2*lowpass(y,900+900*np.sin(np.pi*x),1.6)),.06,.08)*.45*g
def tune(a,b,ns,dt=.15,g=.6,ins=mar):   # the little bathroom waltz, a new key in every room
    t=a;i=0
    while t<b-.05:
        n=ns[i%len(ns)]
        if n is not None: m.add(t,ins(n,.4),g,-.2+.4*(i%2),.25)
        if i%3==0: m.add(t,bass(ns[0]-24,.16,.4),.35*g/.6,0,.05)
        t+=dt;i+=1
# 1 the mouth
m.add(0,voice(45,A.POP-.02,1.25,rough=.35,s=.80,att=.002,rel=.03),1.,0,.2);m.add(0,voice(57,A.POP-.02,.5,att=.002,rel=.03),.7,0,.2);m.add(0,drone(A.POP-.05,hz(33)),.9,0,.2);m.add(0,boom(120,34,.5,6),.9,0,.1);heart(.12,.9);heart(.47,1.)
m.add(.02,quack(-.2,.16,.4),.5,0,.1);m.add(.30,rub(.28,240,520),.55,0,.05);m.add(A.YANK,rub(.20,300,1100),.85,0,.05)
for i in range(6): m.add(A.YANK+.02+i*.03,glass(91+i,.12),.22,0,.05)
m.gate(A.POP-.05,A.POP-.004,.006)
m.add(A.POP,pop(),1.35,0,.25);m.add(A.POP,boom(170,40,.5,6),1.,0,.1);drop(A.POP+.05,.70,1.1)
m.add(1.05,quack(.1,.42,.5),.55,-.3,.2);m.add(A.THUD,boom(140,38,.5,7),1.2,.2,.1);m.add(A.THUD,noise(tt(.3),900,.8)*np.exp(-tt(.3)*14),.7,.2,.15);m.add(A.THUD+.02,squeak(.12,500,300),.4,.2,.1)
drips(1.62,1.80,.3);m.add(1.80,voice(64,.40,1.1,.05,1.15),1.0,.2,.2);m.add(1.80,eek(.36,980),.55,.2,.2);m.add(1.80,stab((62,68,74),.3),.6,0,.2)
tune(2.10,A.D1,(74,69,69,71,66,66),.13);m.add(2.32,quack(-.3,.10,.2),.35,-.4,.1)
# 2 the arms
drop(A.D1,.50,.9);m.add(3.05,drone(A.SW1-3.05,hz(31)),1.,0,.3);heart(3.14);heart(3.50,1.1);heart(3.82,1.2)
m.add(A.REACH,rub(.62,90,260),.8,0,.3);m.add(A.REACH+.05,growl(.80,48),.75,0,.25)
for i in range(6): m.add(A.REACH+.08+i*.075,bub(260+60*i),.7,(-1)**i*.6,.2)
m.add(3.55,squeak(.30,900,1200),.35,0,.1);m.gate(A.SW1-.10,A.SW1-.01,.01)
m.add(A.SW1,pop(),.9,0,.2);drop(A.SW1+.02,.38,1.1);m.add(4.42,boom(120,50,.25,12),.6,0,.1)
u=tt(.13)
for i in range(1): m.add(4.38,noise(tt(.16),3200,1.4)*(np.sin(pi2*17*tt(.16))>0)*.5,.7,.1,.1)
m.add(4.54,eek(.42,760),.8,.1,.2);m.add(4.54,voice(69,.40,.8,.06,1.25),.7,.1,.2);m.add(4.54,stab((63,69,75),.3),.6,0,.2)
tune(4.82,A.D2,(76,71,71,73,68,68),.13);m.add(4.92,quack(-.3,.10,.2),.35,-.4,.1)
# 3 the lamp
drop(A.D2,.46,.9);m.add(5.62,drone(A.JAW-5.62,hz(29)),.9,0,.35)
for i,n in enumerate((88,95,91,86)): m.add(A.LAMP+i*.13,bell(n,.8),.34,-.4+.2*i,.5)
m.gate(A.JAW-.08,A.JAW-.005,.01)
m.add(A.JAW,stab((37,43,49,55),.45),1.15,0,.3);m.add(A.JAW,boom(130,32,.6,5),1.2,0,.2);m.add(A.JAW,growl(.34,70),1.1,.1,.2);m.add(A.JAW+.02,quack(-.4,.28,.6),.6,-.3,.2);m.add(A.JAW,snap(),1.,0,.2)
m.add(A.SW2,pop(),.9,0,.2);drop(A.SW2+.02,.40,1.1);m.add(A.SW2+.36,boom(130,42,.4,8),1.,.2,.1);m.add(A.SW2+.36,noise(tt(.35),1100,.8)*np.exp(-tt(.35)*11),.9,.2,.2);m.add(A.SW2+.46,noise(tt(.12),4200,1.)*np.exp(-tt(.12)*20),.6,.2,.1)
m.add(7.22,voice(50,.36,1.0,.05,.85),.95,.2,.2);m.add(7.22,eek(.32,620),.4,.2,.2);m.add(7.22,stab((61,67,73),.3),.55,0,.2)
tune(7.46,A.D3,(72,67,67,69,64,64),.13);m.add(7.54,quack(-.3,.10,.2),.35,-.4,.1)
# 4 the eye
drop(A.D3,.54,.9);m.add(8.36,rumble(.38,70),.5,0,.3);heart(8.40,.9);m.gate(A.EYE-.16,A.EYE-.005,.02)
m.add(A.EYE,stab((26,33,38,44,50),.7),1.3,0,.4);m.add(A.EYE,boom(110,26,.9,4),1.4,0,.2);m.add(A.EYE,drone(.62,hz(26)),1.2,0,.4);m.add(A.EYE+.06,quack(-.5,.40,.7),.55,0,.25);m.add(9.10,bub(180),1.,0,.3);m.add(9.20,bub(240),1.,0,.3)
m.add(A.SW3,pop(1.2),1.,0,.2);drop(A.SW3+.02,.62,1.2)
m.add(10.10,voice(38,.62,1.2,.05,.70),1.1,0,.3);m.add(10.10,stab((58,64,70),.3),.6,0,.2);m.add(A.CUKE,slide(.40,1300,300,.01,9),.35,.4,.2);m.add(A.CUKE+.12,squeak(.08,700,500),.3,.4,.2)
tune(10.46,A.D4,(67,62,62,64,59,59),.13)
# the bottom
drop(A.D4,.48,.9);gurgle(A.DRY-.12,.30,1.2);m.add(A.DRY+.04,slurp(.22,900,260),.9,0,.2);m.add(A.DRY+.10,squeak(.07,900,1100),.6,0,.1);drips(A.DRY+.26,A.GLARE-.45,.35)
m.gate(A.GLARE-.40,A.GLARE-.315,.01)
for i,k in enumerate((0,.05,.10,.14)): m.add(A.GLARE-.30+k,boom(150-20*i,36,.5,7),1.0,(0,0,-.5,.5)[i],.2)
m.add(A.GLARE-.02,stab((32,38,44,50,56),.6),1.15,0,.35);m.add(A.GLARE+.06,growl(.95,44),1.0,0,.25);m.add(A.GLARE+.06,growl(.95,59),.6,.3,.25);m.add(A.GRIN-.38,mar(81,.3),.5,0,.3)
m.add(A.GRIN,squeak(.16,600,980),1.,0,.1);m.add(A.GRIN+.16,mar(86,.3),.5,0,.3)
m.add(A.PLUG-.16,whoosh(.16,500,1800),.6,-.2,.1);m.add(A.PLUG,pop(),1.1,-.2,.15);m.add(A.PLUG,boom(150,52,.3,10),.9,-.2,.1);m.add(A.TAP-.16,slide(.15,400,900),.4,.2,.1)
for i in range(4): m.add(A.TAP+i*.05,squeak(.06,900+130*i,1300+130*i),.6,.2,.1)
u=tt(A.TOP-A.RISE+.1);x=u/u[-1];m.add(A.RISE-.08,fade(noise(u,500*5**x,.8)*(.4+.6*x),.05,.08),.62,0,.15);m.add(A.RISE,slide(A.TOP-A.RISE,150,1250,.02,10),.50,0,.2);m.add(A.RISE,rumble(1.1,120),.7,0,.1);m.add(A.RISE+.25,quack(.0,.6,.8),.45,0,.2)
for i,n in enumerate((55,59,62,67,71,74,79,83)): m.add(A.RISE+.08+i*.125,pizz(n+7,.3),.6,(-1)**i*.3,.15);m.add(A.RISE+.08+i*.125,kick(),.45)
m.add(A.TOP,pop(),1.1,0,.2);m.add(A.TOP,noise(tt(.4),1500,.7)*np.exp(-tt(.4)*9),.55,0,.2);m.add(A.TOP,boom(150,50,.35,9),.8,0,.1);m.add(A.TOP+.10,quack(-.2,.13,.1),.5,0,.1)
# the song: la, la, la, and the long one is the first frame
for t,n,d in((A.SING-.06,52,.16),(A.SING+.13,56,.16),(A.SING+.32,59,.17)): m.add(t,voice(n,d,1.,s=.88),1.9,-.1,.35);m.add(t,voice(n+12,d,.4),1.3,.1,.35)
m.add(A.SING+.47,voice(45,A.TEND-A.SING-.47,1.25,rough=.25,s=.80,att=.03,rel=.002),1.6,0,.25);m.add(A.SING+.47,voice(57,A.TEND-A.SING-.47,.5,rel=.002),1.2,0,.25);m.add(A.SING+.40,squeak(.10,900,700),.4,0,.1)
m.save(sys.argv[1] if len(sys.argv)>1 else 'a.wav')
