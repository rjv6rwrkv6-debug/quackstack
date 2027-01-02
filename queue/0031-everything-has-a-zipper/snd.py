"""Sound for the film, locked to the clock in anim.py. Every surprise has its own zipper: the bigger the suit, the deeper it runs. A short silence stands before each opening."""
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
def thud(t,g=1.): m.add(t,boom(115,36,.45,7),1.4*g,0,.15);m.add(t,snare(),.5*g,0,.2);u=tt(.3);m.add(t,fade(lowpass(R.standard_normal(len(u)),1100*np.exp(-u*9)+150)*np.exp(-u*11),.002,.05),.9*g,0,.15)
def zipp(d,a,b,g=1.,n=34):
    """a zipper: teeth that click faster and higher, over a rough sliding noise"""
    u=tt(d);x=u/d;rate=n/d*(.55+.9*x);ph=np.cumsum(rate)/sr;t_=ph%1;cl=np.exp(-t_/rate*240);f=a*(b/a)**x;o=noise(u,f,2.2)*cl*1.3+.30*noise(u,f*1.9,1.2)*(.3+.7*x)+.28*np.sin(sweep(f*.5))*cl;return fade(o,.004,.012)*g
def roar(d,f0,g=1.):
    return voice(lambda x:f0*(1+.38*np.sin(np.pi*np.minimum(1,x*1.4))**.8-.30*x**2)*(1+.03*np.sin(pi2*7*x)),d,g,.80,F=((760,190,1.),(1180,210,.8),(2500,340,.45)),att=.012,rel=.12,rough=.6)
def cry(t,f0,f1,d,s_,g,pan=0.,F=AH,rough=.25): m.add(t,voice(lambda x:f0*(f1/f0)**x*(1+.05*np.sin(pi2*6*x)),d,1.,s_,F,rough=rough,rel=min(.15,d*.4)),g,pan,.25)
def hush(a,b): m.gate(a,b,.012)
# 1 the roar stops when the zipper opens
m.add(0,roar(A.Z1+.02,150,1.7),1.25,.1,.35);m.add(0,roar(A.Z1,76,1.4),1.1,0,.2);m.add(0,boom(110,32,.8,3.5),1.1,0,.1);m.add(0,fade(lowpass(R.standard_normal(len(tt(A.Z1))),520),.01,.05),.6,0,.1)
for i in range(3): heart(.08+i*.30,1.1)
m.add(A.Z1,zipp(.17,900,3600,1.9),1.6,.15,.12);m.add(A.Z1+.16,squeak(.17,900,260),.5,.3,.1)
hush(A.BUN-.17,A.BUN-.02)
m.add(A.BUN,boom(240,90,.14,18),1.1,.2,.05);u=tt(.08);m.add(A.BUN,fade(np.sin(sweep(420+1500*u/.08))*np.exp(-u*22),.001,.02),1.1,.2,.15)
cry(A.BUN+.05,760,980,.20,1.6,.75,.2,OO,.1)
m.add(A.BUN+.10,slide(.30,620,130,.02,9),.85,.4,.15);m.add(A.BUN+.40,lowpass(R.standard_normal(len(tt(.22))),600)*np.exp(-tt(.22)*16),1.2,.3,.1);m.add(A.BUN+.42,mar(74,.2),.7,.2,.1)
for i in range(3): m.add(A.BUN+.62+i*.17,pizz(67-i*4,.25),.8,.1,.15)
cry(A.BUN+.72,620,430,.24,1.5,.5,.2,OO,.15)
m.add(A.BUN+.98,quack(-.5,.14,.25),.55,-.3,.1)
# 2 the flower
for i in range(4): m.add(A.FLO+.05+i*.085,mar(72+i*2,.15),.6,-.1,.1)
m.add(A.FLO+.36,bell(91,.5),.35,-.2,.25);m.add(A.FLO+.40,drone(A.ZF-A.FLO-.42,hz(38)),.8,0,.15)
m.add(A.ZF,zipp(.13,1500,5200,1.6,20),1.5,-.1,.12);hush(A.ZF+.135,A.EYES+.05)
for i in range(2): m.add(A.EYES+.05+i*.10,mar(96-i*3,.12),.7,-.1,.1)
m.add(A.EYES+.12,quack(-.7,.12,.5),.55,.3,.1);d=A.BOOM-A.EYES-.26;m.add(A.EYES+.22,drone(d,hz(40)),1.3,0,.1);hush(A.BOOM-.04,A.BOOM-.004)
m.add(A.BOOM,boom(150,30,1.,3.2),1.7,0,.2);m.add(A.BOOM,boom(230,50,.3,10),1.2);m.add(A.BOOM,snap(),1.3);u=tt(.6);m.add(A.BOOM,fade(lowpass(R.standard_normal(len(u)),3200*np.exp(-u*5)+160)*np.exp(-u*5),.002,.1),1.2,0,.2)
cry(A.BOOM+.06,190,150,.42,.8,1.0,-.1,OO,.35)
m.add(A.BOOM+.08,slide(A.GRAB-A.BOOM-.10,380,2100,.02,12),.8,.1,.25);
for i in range(3): m.add(A.BOOM+.16+i*.17,quack(-.6,.15,.2),.75,.1+.1*i,.25)
# 3 the sun
m.add(A.GRAB,boom(170,70,.2,14),1.1);m.add(A.GRAB,mar(67,.3),.9,0,.1);m.add(A.GRAB+.02,glass(88,.4),.4,0,.2)
for i in range(3): m.add(A.GRAB+.10+i*.125,squeak(.09,500+i*60,620+i*60),.55,(-1)**i*.3,.1)
cry(A.ZS-.14,420,560,.15,1.1,.7,0,OO)
d=A.MOON-A.ZS;m.add(A.ZS,zipp(d,800,3400,1.8,38),1.5,0,.15);hush(A.MOON-.03,A.MOON+.0)
m.add(A.MOON,boom(90,40,.5,6),1.1,0,.2);m.add(A.MOON,slide(.34,1500,360,.01,8),.5,0,.3)
for i,n in enumerate((76,71,67,64)): m.add(A.MOON+.02+i*.07,bell(n,.9),.50,(-1)**i*.3,.5)
cry(A.MOON+.05,300,170,.32,.95,.55,0,AH,.1)
m.add(A.MOON+.44,glass(93,.4),.5,0,.3);cry(A.MOON+.44,420,700,.22,1.1,.8,0,AH,.2);m.add(A.SNAP-.20,squeak(.18,700,1500),.5,0,.1)
m.add(A.SNAP,snap(),1.5,0,.1);m.add(A.SNAP,glass(98,.4),.7,.2,.3);m.add(A.SNAP+.02,slide(A.GR2-A.SNAP-.03,1500,420,.01,9),.8,0,.25);m.add(A.SNAP+.10,quack(-.6,.16,-.1),.8,0,.25)
# 4 the sky
m.add(A.GR2,boom(150,60,.25,12),1.2);m.add(A.GR2,mar(62,.3),.9,0,.1)
for i in range(2): m.add(A.GR2+.12+i*.11,squeak(.08,380,450),.5,.2,.1)
d=A.HOLE-A.ZK;m.add(A.ZK,zipp(d,330,2600,2.,62),1.7,0,.25);m.add(A.ZK,zipp(d,120,700,1.6,62),1.3,0,.1);m.add(A.ZK,drone(d,hz(31)),1.4,0,.2);hush(A.HOLE+.012,A.HOLE+.16)
u=tt(.34);m.add(A.HOLE+.10,fade(noise(u,240,1.5)*np.sin(np.pi*u/.34),.05,.05),.55,0,.3)
for n in(38,44,50,57): m.add(A.EYE,stab((n,),.7),1.0,0,.4)
m.add(A.EYE,boom(80,28,.8,4),1.6,0,.2);m.add(A.EYE,drone(A.GIA-A.EYE,hz(29)),1.2,0,.2)
for i,t in enumerate((.17,.31,.44)): m.add(A.EYE+t,slurp(.07,500+200*i,1100+300*i),.9,(-1)**i*.4,.1)
m.add(A.GIA,whoosh(.16,400,1800),.8);m.add(A.GIA+.05,pizz(55,.3),1.0,0,.1);m.add(A.GIA+.17,pizz(54,.3),1.0,0,.1);hush(A.AAH-.05,A.AAH-.004)
cry(A.AAH,780,1150,A.SHUTS-A.AAH-.02,1.25,1.35,0,AH,.18);cry(A.AAH+.02,392,560,A.SHUTS-A.AAH-.05,.95,.6,0,AH,.4);m.add(A.AAH,clap(),.8,0,.2)
m.add(A.SHUTS,whoosh(.14,2400,500),1.2);m.add(A.SHUTS+.09,zipp(.17,1100,5200,1.9,26),1.7,0,.2);m.add(A.SHUTS+.25,boom(180,60,.2,14),1.1)
m.add(A.SHUTS+.26,slide(A.LAND-A.SHUTS-.28,1300,300,.01,9),.7,0,.2)
m.add(A.LAND,boom(130,44,.3,9),1.4,0,.1);m.add(A.LAND+.01,squeak(.12,700,300),.7,0,.1);m.add(A.LAND+.03,quack(-.3,.12,-.2),.6,0,.1)
# 5 they all look at his back
hush(A.LAND+.27,A.LAND+.33)
for i in range(3): m.add(A.LAND+.36+i*.13,glass(100-(i%2)*2,.25),.62-.12*i,-.1,.35)
m.add(A.LAND+.44,stab((45,51),.35),.7,0,.25);heart(A.PAW-.10,.9)
m.add(A.PAW,drone(A.ZD-A.PAW,hz(36)),.9,0,.2)
for i in range(3): m.add(A.PAW+.20+i*.14,quack(-.9,.085,.1),.62,.2,.1)
heart(A.PAW+.22,1.);heart(A.PAW+.50,1.2);hush(A.ZD-.06,A.ZD-.025)
m.add(A.ZD-.02,zipp(.14,1300,4600,1.8,22),1.7,.1,.12);hush(A.ZD+.13,A.DARK+.01)
m.add(A.DARK+.02,mar(50,.3),.8,0,.2);m.add(A.DARK+.03,voice(lambda x:58*(1+.2*x),A.ROAR-A.DARK-.10,1.,.75,F=((300,120,1.),(700,150,.5)),rough=.8,att=.1,rel=.02),1.2,0,.2)
cry(A.DARK+.10,900,1300,.12,1.6,.5,-.5,OO);hush(A.ROAR-.055,A.ROAR-.004)
# 6 the real one
d=A.HM-A.ROAR
m.add(A.ROAR,boom(140,24,1.2,2.6),1.9,0,.25);m.add(A.ROAR,boom(220,44,.3,10),1.4);m.add(A.ROAR,snap(),1.5);u=tt(.8);m.add(A.ROAR,fade(lowpass(R.standard_normal(len(u)),3800*np.exp(-u*4)+160)*np.exp(-u*3.6),.002,.2),1.4,0,.2)
m.add(A.ROAR+.02,roar(d-.03,165,1.9),1.6,.1,.4);m.add(A.ROAR+.02,roar(d-.03,82,1.6),1.4,0,.25);cry(A.ROAR+.16,900,1250,.50,1.55,.55,-.5)
m.add(A.ROAR+.55,lowpass(R.standard_normal(len(tt(.18))),900)*np.exp(-tt(.18)*20),1.,-.3,.1)
# 7 everybody zips up
m.add(A.HM+.04,zipp(.20,900,4200,1.9,28),1.8,0,.15);m.add(A.HM+.24,boom(200,80,.16,16),1.);m.add(A.HM+.25,bell(88,.4),.6,0,.3)
m.add(A.HF+.0,whoosh(.16,400,2600),1.1,-.1,.1);m.add(A.HF+.13,zipp(.11,1500,5600,1.8,16),1.7,-.1,.12);m.add(A.HF+.24,mar(91,.25),.9,-.1,.2)
m.add(A.HB,roar(A.INN-A.HB,140,1.3),.55,.5,.3);m.add(A.HB+.03,slide(.28,500,1500,.01,9),.7,-.3,.15);cry(A.HB+.04,1000,1300,.24,1.6,.6,-.3)
m.add(A.INN,zipp(.11,1700,6000,1.7,16),1.6,-.2,.1);m.add(A.INN+.10,boom(210,90,.14,18),1.1,-.2);m.add(A.INN+.11,quack(-.3,.14,.2),.9,-.2,.1)
m.add(A.EARS,slurp(.07,700,2200),1.2,-.2,.1);m.add(A.EARS+.07,mar(86,.2),.9,-.2,.1)
d=A.TEND-A.BACK;m.add(A.BACK,roar(d,142,1.5)*np.linspace(.35,1,len(tt(d))),1.15,.1,.3);m.add(A.BACK,roar(d,72,1.3)*np.linspace(.3,1,len(tt(d))),1.0,0,.2);heart(A.BACK+.10,1.);heart(A.BACK+.40,1.2);m.add(A.TEND-.24,glass(95,.2),.5,0,.1)
m.save(sys.argv[1] if len(sys.argv)>1 else 'a.wav')
