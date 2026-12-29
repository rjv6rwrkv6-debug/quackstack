"""Sound, locked to the clock in anim.py. While we look: a clock, his held breath and a very slow, deep breathing that nobody explains. In the dark: his feet."""
import sys,numpy as np
import anim as A
from synth import *
m=Mix(A.TEND);R=np.random.default_rng(17)
def tick(p=2100,g=1.): u=tt(.06);return fade(np.sin(pi2*p*u)*np.exp(-u*110)+.5*noise(u,p*1.7,3)*np.exp(-u*140),.001)*g
def step(p=1.): u=tt(.09);return fade(np.sin(sweep(p*(120+190*np.exp(-u*60))))*np.exp(-u*42)+.5*noise(u,1100*p,1.2)*np.exp(-u*90),.001)
def snore(d,inh=1,g=1.):   # breath of something very big
    u=tt(d);x=u/d;f=(52+16*np.sin(np.pi*x)) if inh else (40-6*x);fl=(.5+.5*np.sign(np.sin(pi2*(27 if inh else 19)*u))*.9);y=noise(u,(190+170*np.sin(np.pi*x)) if inh else (300-140*x),1.3)*(.45+.75*lowpass(fl,220,.7))+.45*lowpass(saw(f,u,18),260,1.2)*fl
    return fade(np.tanh(1.6*y)*np.sin(np.pi*x)**.7,.03,.06)*.7*g
def shutter(d,big=0.): u=tt(d+.10);return fade(noise(u,700*np.exp(-u*9)+160,1.1)*np.exp(-((u-d*.8)/.05)**2)*1.1+np.sin(sweep(60+80*np.exp(-u*20)))*np.exp(-((u-d)/.07)**2)*(.5+big),.002)
def teeth(g=1.): u=tt(.20);return fade((np.sin(pi2*1240*u)*np.exp(-u*60)+np.sin(pi2*2110*u)*np.exp(-u*85)+.8*noise(u,2600,1.4)*np.exp(-u*70)+1.2*np.sin(sweep(70+190*np.exp(-u*40)))*np.exp(-u*18)),.001)*g
def yelp(d,f,g=1.): u=tt(d);x=u/d;return fade(np.tanh(2.*lowpass(saw(f*(1+.4*np.sin(np.pi*x**.6)+.05*np.sin(pi2*17*u)),u,30),1100+1700*np.sin(np.pi*x),2.2))*np.sin(np.pi*np.clip(x,0,1)**.4)**.7,.01,.06)*.40*g
def screech(d,f): u=tt(d);x=u/d;return fade(np.tanh(1.6*(np.sin(sweep(f*(1.1-.25*x)*(1+.03*np.sin(pi2*41*u))))+.6*noise(u,f*1.6,4)))*(1-x)**.7,.003,.02)*.40
def drone(d,root): u=tt(d);x=u/d;return fade(lowpass(sum(saw(hz(n)*k,u,16) for n in(root,root+1,root+6) for k in(.996,1.004))/6,260+520*x,1.)*(.35+.65*x),.15,.06)*.55
def drip(): u=tt(.12);return fade(np.sin(sweep(700+900*(u/.12)**2))*np.exp(-u*30),.002)*.6
def runs(a,b,n,p):
    for i in range(n): m.add(a+(b-a)*i/n,step(p*(1.12 if i%2 else 1)),.95+.1*i/n,(-.35 if i%2 else .35),.12)
O=[0]+A.OPEN;S=A.SHUT
# the looks: a heart that gets faster, an alarm far away, the breathing under it
for k in range(6):
    a=O[k];b=S[k] if k<5 else A.BITE
    m.add(a+.02,drone(b-a,38+k*2),.70+.09*k,0,.25);n=int((b-a)/(.40-.035*k))
    if k!=4:
        for i in range(n): h=a+.08+i*(.40-.035*k);m.add(h,kick(.22),.62+.05*k,0,.05);m.add(h+.11,kick(.16),.38+.04*k,0,.05)
    m.add(a,snore(b-a-.03,1,.6+.14*k),.70,0,.12);u=tt(b-a);m.add(a,fade(lowpass(saw(np.where((u*2.2)%1<.5,415,330)*1.,u,12),900,1.)*.16,.02,.04),.55 if k<4 else 0,.3,.5)
m.add(.53,shutter(.12),.45,0,.1);m.add(.53,stab((50,56),.16),.40,0,.2)
# the dark: jaws, feet, and the brake
for k,(a,d,o) in enumerate(zip(S,A.DS,A.OPEN)):
    m.add(a,shutter(d,.4+.12*k),1.,0,.1);m.add(a+d*.9,teeth(.25+.12*k),.6,0,.15)
    if k in(0,1,2): runs(a+.07,o-.01,6 if k!=2 else 8,1+.06*k)
    if k<2: m.add(o,screech(.16,1500+220*k),.75,.1,.15);m.add(o,stab((49+2*k,55+2*k,60+2*k),.30,4600),.85,0,.25)
m.add(2.62,yelp(.34,430,1.2),.8,0,.2)
# nobody: the hat turns, the lamp hums, he is above
a=A.OPEN[2];m.gate(a-.01,a+.012,.006)
for i in range(7): m.add(a+.05+i*(.055+.012*i),tick(700-30*i),.35,-.3,.15)
for i in range(4): u=tt(.05);m.add(a+.03+i*.055,fade(noise(u,3800,2.)*(R.random()+.4),.002,.01),.35,0,.1)
m.add(a+.30,slide(.50,1700,2100,.02,6),.16,0,.4);m.add(a+.44,step(.8),.5,-.4,.3);m.add(a+.60,step(.8),.6,.4,.3)
a=A.OPEN[3];m.gate(A.SHUT[3]+.09,a-.006,.005)
def scream(d): u=tt(d);x=u/d;f=620*(1+.55*np.minimum(1,x*7)-.15*x)*(1+.07*np.sin(pi2*47*u));return fade(np.tanh(2.6*(svf(saw(f,u,24),1700+900*np.sin(np.pi*x),2.2,sr,0)+.8*noise(u,2300,.9)))*(1-x)**.6,.002,.05)*.62
m.add(a-.01,scream(.80),1.25,0,.25);m.add(a-.01,stab((38,44,49,50,56,61),.75,6500),1.45,0,.35);m.add(a-.01,boom(170,30,.8,4.5),1.35,0,.2);m.add(a-.01,clap(),.8,0,.3)
# the drawing, and the teeth
o=A.OPEN[4];m.add(o+.02,bell(84,.8),.6,0,.25);m.add(o+.12,bell(91,.8),.5,0,.25)
for i in range(5): m.add(o+.38+i*.17,tick(900,1.),.40,.35,.05)
u=tt(A.YANK-A.BITE);x=u/u[-1];m.gate(A.BITE-.02,A.BITE+.02,.01)
m.add(A.BITE,snore(A.YANK-A.BITE+.1,0,1.5),1.25,0,.2);m.add(A.BITE,stab((36,42,47,53),.55),1.15,0,.35);m.add(A.BITE+.05,fade(noise(u,240*6**x,1.3)*x**1.6,.02,.02),.65,0,.2)
for i in range(9): m.add(A.BITE+.05+i*.075,kick(.16),.32+.05*i,0,.05)
m.add(A.GRAB-.02,clap(),.8,0,.1);m.add(A.GRAB,yelp(.24,720),.75,0,.12);m.add(A.YANK,whoosh(.40,500,3400),1.1,0,.15);m.add(A.YANK,slide(.32,280,1500,.01,9),.55,0,.1);m.add(A.WHIP,whoosh(.24,2600,500),.9,0,.15)
# outside: the only quiet second
m.gate(A.SNAP-.025,A.SNAP-.004,.004);m.add(A.SNAP,boom(170,30,.9,4),1.5,0,.25);m.add(A.SNAP,teeth(1.3),1.1,0,.25);m.add(A.SNAP,clap(),.6,0,.3)
c=.62
for i in range(2): t=A.SNAP+.10+i*c;m.add(t,snore(c/2,1,1.1),.80,0,.15);u=tt(c/2-.03);m.add(t+c/2,fade(np.sin(sweep(880*(1+.10*np.sin(np.pi*u/u[-1])+.012*np.sin(pi2*7*u))))*np.clip(np.sin(np.pi*u/u[-1]),0,1)**.7,.02,.04)*.35,.55,.2,.2)
for i,n_ in enumerate((79,76,72,79,76,72,74)): m.add(A.SNAP+.18+i*.16,bell(n_,.7),.34,-.2+.05*i,.3)
m.gate(A.POP-.03,A.POP-.004,.006);u=tt(.05);m.add(A.POP,fade(np.sin(sweep(500+2600*u/.05))*np.exp(-u*40),.001),1.1,.1,.2);m.gate(A.POP+.055,A.WAKE-.002,.004)
m.add(A.WAKE,stab((38,44,50,56),.30,5200),1.1,0,.3);m.gate(A.ROAR-.06,A.ROAR-.012,.01)
def roar(d,f): u=tt(d);x=u/d;ff=f*(1+.5*np.sin(np.pi*np.minimum(1,x*1.05)**.5)-.25*x)*(1+.06*np.sin(pi2*33*u)+.03*lowpass(R.standard_normal(len(u)),60,.7)*4);y=saw(ff,u,44);z=svf(y,480+520*np.sin(np.pi*np.clip(x,0,1)**.7),3.,sr,0)+.8*svf(y,1200+600*np.sin(np.pi*x),3.,sr,0)+.5*lowpass(y,420+0*u,1.);return fade(np.tanh(2.2*(z+noise(u,750+600*np.sin(np.pi*x),.8)*(.8+.5*np.sin(pi2*33*u))*.6)),.02,.05)*.72
m.add(A.ROAR-.01,roar(A.GULP-A.ROAR+.04,78),1.55,0,.22);m.add(A.ROAR,boom(130,28,.9,3.6),1.2,0,.2);m.add(A.ROAR+.08,yelp(.30,900),.6,-.3,.1);m.add(A.ROAR+.44,yelp(.30,1000),.6,-.3,.1);m.add(A.LUNGE,whoosh(.26,400,2600),.9,0,.1)
m.gate(A.GULP+.055,A.GULP+.075,.008);m.add(A.GULP+.08,teeth(1.2),1.1,0,.2);m.add(A.GULP+.08,boom(140,34,.4,8),1.2,0,.15);m.add(A.GULP+.16,gulp(2)[:int(.2*sr)],.8,0,.1)
m.add(A.REOPEN,shutter(.03),.4,0,.05);m.add(A.REOPEN+.02,stab((49,55,60),.25,4600),.7,0,.25)
if __name__=='__main__': m.save(sys.argv[1] if len(sys.argv)>1 else 'a.wav')   # mux with -af volume=-2dB
