"""Sound for the film, locked to the clock in anim.py: four sneezes, a deck of cards, and a pause."""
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
def drone(d,f,g=1.): u=tt(d);x=u/d;return fade(lowpass(saw(f,u,20)+saw(f*1.011,u,20)+saw(f*1.498,u,16)*.6,200+620*x,1.4)*(.3+.7*x),.05,.03)*.33*g
def heart(t,g=1.): m.add(t,boom(75,44,.22,14),1.1*g,0,.03);m.add(t+.15,boom(62,40,.2,15),.8*g,0,.03)
OH=((520,120,1.),(900,160,.55),(2400,260,.15))
def flick(k=1.): # one card
    u=tt(.05);return fade(highpass(noise(u,2600*k,1.2),900)*np.exp(-u*95)+.5*np.sin(pi2*640*k*u)*np.exp(-u*120),.001,.01)
def riffle(t,d,n,g=1.,pan=0.,sp=.5): # many cards
    for i in range(n): m.add(t+d*R.random()**.9,flick(R.uniform(.7,1.7)),g*R.uniform(.25,.8),np.clip(pan+R.uniform(-sp,sp),-1,1),.08)
def ah(t,d,f,g=1.,up=.5): # the breath in
    u=tt(d);x=u/d;m.add(t,voice(lambda x:f*(1+up*x+.05*np.sin(pi2*7*x*d*x)),d,1.,1.05,AH,att=.05,rel=.05,rough=.15)*(.35+.65*x),g,0,.15);m.add(t,fade(noise(u,700+2400*x,1.1)*(.2+.8*x),.03,.03)*.55*g,1.,0,.1)
def choo(t,d,f,g=1.,low=1.,pan=0.): # out it comes
    u=tt(d);e=np.exp(-u*3.2/d);m.add(t,fade(np.tanh(highpass(R.standard_normal(len(u)),500)*e*1.1)*.7+noise(u,900+3200*e,.9)*e*.8,.002,.08),.95*g,pan,.15);m.add(t,voice(lambda x:f*(1.5-.8*x**.5),d*.7,1.2,.95,OH,att=.004,rel=.1,rough=.5),1.25*g,0,.2);m.add(t,boom(150*low,40*low,.3+d*.5,6/(.5+d)),1.2*g,0,.1);m.add(t,snap(),.8*g,0,.1)
def eek(t,d,f,g=1.,pan=.3): m.add(t,voice(lambda x:f*(1+.25*np.sin(np.pi*x**.7)+.05*np.sin(pi2*9*x*d)),d,g,1.25,AH,rough=.2),.8,pan,.15)
# 1 the tickle, the smallest sneeze
m.add(0,drone(A.PFF,hz(38)),.8,0,.2);ah(.06,A.PFF-.12,250,.95,.7);eek(0,.5,520,.9);heart(.02,.9);heart(.42,1.1);riffle(0,.8,14,.5,.5,.3)
m.gate(A.PFF-.05,A.PFF-.004,.012);m.add(A.PFF,voice(lambda x:620*(1.3-.6*x),.09,1.,1.5,EE),.9,0,.15);m.add(A.PFF,fade(noise(tt(.10),3200,1.2)*np.exp(-tt(.10)*30),.002,.03),.9,0,.1)
m.add(A.CARD1-.10,flick(.8),1.,.4,.15);m.add(A.CARD1,slide(.30,900,420),.3,.4,.15);m.add(A.CARD1+.36,flick(.6),1.4,.5,.2);m.add(A.CARD1+.38,voice(lambda x:300*(1.2-.45*x),.22,.9,1.1,AH,att=.03),.7,.3,.15)
# 2 the house
ah(A.AH1,A.CH1-A.AH1-.05,220,1.15,.9);eek(A.AH1+.10,.36,560,.8);heart(A.AH1+.02,1.);heart(A.AH1+.27,1.2);riffle(A.AH1+.1,.4,16,.6,.5,.3)
m.gate(A.CH1-.05,A.CH1-.004,.012);choo(A.CH1,.62,300,1.25);riffle(A.CH1+.02,.55,70,.9,.5,.5)
m.gate(A.SEEQ+.15,A.CUC-.04,.05);m.add(A.SEEQ+.22,mar(88,.3),.35,.3,.3);m.add(A.SEEQ+.30,mar(84,.3),.3,.3,.3)
m.add(A.CUC,pizz(72,.3),.9,.3,.1);m.add(A.CUC+.13,pizz(67,.3),.9,.4,.1);m.add(A.CUC+.17,voice(lambda x:640*(1+.4*x),.14,1.,1.35,EE),.8,.4,.2)
# 3 the knot
ah(A.AH2,A.TIE-A.AH2+.12,240,1.1,.9);eek(A.AH2+.05,.26,600,.8);heart(A.AH2+.02,1.1)
for i in range(5): m.add(A.TIE-.02+i*.06,squeak(.055,500+130*i,760+150*i),.9,.2,.05);m.add(A.TIE+i*.06,whoosh(.07,900,2600),.5,.2,.05)
m.gate(A.TIED-.03,A.TIED-.004,.01);m.add(A.TIED,pizz(48,.4),1.3,0,.1);m.add(A.TIED,clap(),.5,0,.1);[m.add(A.TIED+.03+i*.05,mar(n,.3),.6,.3,.2) for i,n in enumerate((76,79,84))]
d=A.EARS-A.SWELL-.04;u=tt(d);x=u/d;m.add(A.SWELL,fade(np.tanh(2*np.sin(sweep(180*(6.5**x)*(1+.05*np.sin(pi2*(8+16*x)*u)))))*(.25+.75*x)*.30,.03,.02),1.,0,.12);m.add(A.SWELL,drone(d,hz(33)),1.1,0,.2)
for i in range(6): heart(A.SWELL+.02+[0,.24,.45,.63,.79,.93][i],.8+.1*i)
eek(A.EARS-.36,.30,700,.8);riffle(A.SWELL+.4,.66,26,.6);m.gate(A.EARS-.05,A.EARS-.004,.012)
choo(A.EARS,.50,420,1.2,1.2);[m.add(A.EARS+.01,steam(.62,2100*k,1300*k),.8,p,.15) for k,p in((1,-.7),(1.12,.7))];riffle(A.EARS+.06,.6,60,.9,0,.9);m.add(A.POP,pizz(60,.3),1.1,0,.1);m.add(A.POP+.01,squeak(.14,900,400),.9,0,.1);m.add(A.POP+.02,slide(.3,300,620,.1,14),.4,0,.15)
# 4 the big one
u=tt(A.HUSH-A.INH);x=u/u[-1];ah(A.INH,A.HUSH-A.INH-.01,150,1.5,1.3);m.add(A.INH,fade(noise(u,300+2600*x**1.5,.8)*(.15+.85*x),.05,.02),1.0,0,.15);m.add(A.INH,drone(len(u)/sr,hz(28)),1.5,0,.25);riffle(A.INH+.25,.82,60,.7,0,.9);eek(A.INH+.3,.6,640,.8)
for i in range(5): heart(A.INH+.02+i*.22,.8+.12*i)
m.gate(A.HUSH-.01,A.CH3-.004,.015)
m.add(A.HUSH+.24,voice(lambda x:700*(1-.25*x),.12,.5,1.5,OO),.55,0,.3)
choo(A.CH3,1.25,190,1.6,.8);m.add(A.CH3,boom(95,26,1.3,2.6),1.5,0,.25);u=tt(1.2);m.add(A.CH3,fade(np.tanh(noise(u,500+2500*np.exp(-u*2),.7)*1.6)*np.exp(-u*2.0),.003,.2),1.,0,.3)
riffle(A.CH3+.18,1.15,230,1.,0,1.);[m.add(A.CH3+.2+i*.12,whoosh(.22,600+200*i,2600),.8,(-1)**i*.6,.15) for i in range(8)];m.add(A.CH3+.17,clap(),.9,0,.3)
m.gate(A.LOOKK+.10,A.BLESS-.01,.12);m.add(A.LOOKK+.26,flick(.9),.5,.3,.35)
# 5 manners
m.add(A.BLESS+.02,voice(lambda x:190*(1.05-.10*x),.26,1.2,.95,((560,110,1.),(1750,200,.5),(2500,260,.2)),att=.01),1.2,.3,.06);m.add(A.BLESS+.30,voice(lambda x:170*(1.0-.25*x),.28,1.2,.95,((340,90,1.),(1000,160,.35),(2300,260,.1)),att=.03),1.2,.3,.06);m.add(A.BLESS+.25,fade(highpass(R.standard_normal(int(.07*sr)),5000)*.25,.01,.03),.8,.3,.05)
m.add(A.THX+.14,voice(lambda x:150*(1+.12*np.sin(np.pi*x)),.20,.8,.8,OO),.8,-.3,.06)
m.add(A.ONE,flick(.55),2.2,.3,.25);m.add(A.ONE+.01,mar(67,.3),.6,.3,.25)
# it all comes down again
m.add(A.RAIN-.05,whoosh(.5,300,1500),.9,0,.2);riffle(A.RAIN+.02,A.SUNB-A.RAIN-.12,260,1.05,0,1.)
SC=(48,52,55,57,60,64,67,69,72,76,79,84)
for i,n in enumerate(SC): t=A.RAIN+.10+i*.108;m.add(t,mar(n+12,.4),.75,(-1)**i*.3,.25);m.add(t,bass(SC[i//4*1]-12,.10),.55);m.add(t,hat(),.6)
for i in range(5): m.add(A.RAIN+.10+i*.27,kick(),.7)
m.add(A.SUNB,stab((60,64,67,72,76),.45),.9,0,.3);m.add(A.SUNB,bell(84,.9),.6,0,.3);m.add(A.SUNB,clap(),.5,0,.1);m.add(A.SUNB+.02,voice(lambda x:420*(1+.3*np.sin(np.pi*x)),.24,1.2,1.3,AH),.8,.2,.15);m.add(A.SUNB+.03,voice(lambda x:210*(1+.3*np.sin(np.pi*x)),.26,1.2,1.,AH),.8,-.2,.15)
m.gate(A.FEA+.18,A.FEA+.20,.12)
# the feather
for i,(n,dt) in enumerate(((91,.22),(88,.42),(86,.60),(83,.78),(79,.94))): m.add(A.FEA+dt,glass(n,.6),.42,(-1)**i*.5,.45)
m.gate(A.LAND-.07,A.LAND-.005,.02);m.add(A.LAND,pizz(86,.25),.8,.1,.15);m.add(A.LAND+.07,voice(lambda x:330*(1+.5*x),.11,.8,1.2,OO),.7,.3,.1)
m.add(A.SCR,stab((38,44,50),.28),.9,0,.2);eek(A.SCR,.30,540,1.)
m.save(sys.argv[1] if len(sys.argv)>1 else 'a.wav')
