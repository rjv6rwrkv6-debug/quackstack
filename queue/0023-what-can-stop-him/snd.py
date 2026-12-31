"""Sound, locked to the clock in anim.py. Every wall is a step higher; the music stops dead twice: next to the cradle and in front of the door."""
import sys,numpy as np
import anim as A
from synth import *
m=Mix(A.TEND);R=np.random.default_rng(23)
def bellow(d,f): u=tt(d);x=u/d;return fade(np.tanh(2.4*svf(saw(f*(1+.45*np.sin(np.pi*x**.6)+.04*np.sin(pi2*19*u)),u,44),620+700*np.sin(np.pi*x),2.,sr,0))*np.sin(np.pi*x**.5)**.6,.008,.06)*.7
def roar(d,f): u=tt(d);x=u/d;return fade(np.tanh(2.6*svf(saw(f*(1+.25*np.sin(np.pi*x)),u,60)*(1+.8*np.sin(pi2*31*u))+.5*noise(u,700,1.),520+500*np.sin(np.pi*x),1.8,sr,0))*np.sin(np.pi*np.clip(x,0,1)**.5)**.5,.02,.08)*.8
def scream(d,f): u=tt(d);x=u/d;return fade(np.tanh(2.2*lowpass(saw(f*(1+.35*np.sin(np.pi*x**.6)+.05*np.sin(pi2*15*u)),u,26),1300+1700*np.sin(np.pi*x),2.2))*np.sin(np.pi*np.clip(x,0,1)**.45)**.7,.008,.06)*.42
def hum(d,f,b=0): u=tt(d);x=u/d;return fade(np.tanh(1.8*svf(saw(f*(1+b*x+.03*np.sin(pi2*6*u)),u,30),500+200*np.sin(np.pi*x),3.,sr,0))*np.sin(np.pi*x**.6)**.6,.02,.05)*.6
def crash(d=.7,k=6.,f=1400): u=tt(d);return fade(noise(u,f*np.exp(-u*5)+260,.7)*np.exp(-u*k),.001,.08)*1.3
def rubble(t,n,d,g=.5):
    for i in range(n): a=d*R.random()**1.3;m.add(t+.12+a,boom(R.uniform(200,420),R.uniform(80,150),.10,34)*R.uniform(.3,1),g*(1-.6*a/d),R.uniform(-.6,.6),.08)
def creak(d,a,b): u=tt(d);x=u/d;f=a*(b/a)**x;ph=np.cumsum(f)/sr;return fade(svf(np.where((ph%1)<.04,1.,0.)-.04,1100+500*x,9.,sr,0)*3.5,.02,.03)
def tick(): u=tt(.07);return fade(np.sin(pi2*2100*u)*np.exp(-u*90)+.4*np.sin(pi2*3300*u)*np.exp(-u*120),.001)*.6
def knock(): u=tt(.16);return fade((np.sin(pi2*310*u)+.6*np.sin(pi2*520*u))*np.exp(-u*42)+.5*noise(u,1200,1.5)*np.exp(-u*110),.001)
def drive(a,b,root,dt=.125,g=1.):   # gallop: bass and drums in triplets of hooves
    n=int(round((b-a)/dt))
    for i in range(n):
        t=a+i*(b-a)/n;m.add(t,bass(root+(0,0,12,0,0,10,0,7)[i%8],dt*1.15),.62*g,0,.03)
        if i%2==0: m.add(t,kick(.2),.62*g,0,.02)
        if i%4==2: m.add(t,snare(.15),.52*g,0,.08)
        m.add(t,hat(.04),.26*g,.2,0);m.add(t+.02*(i%2),boom(110,55,.09,40),.55*g,(-.25,.25)[i%2],.03)
H=A.HIT
def wall(i,big=1.):
    t=H[i];m.gate(t-.035,t-.002,.006) if big>1 else None
    m.add(t,boom(190,34,.55,6.5),1.7*big,0,.2);m.add(t,crash(.7,6,1500 if i not in(1,5) else 2600),1.35*big,0,.22);m.add(t,clap(),.8*big,0,.15);m.add(t,stab((50+i,57+i,62+i),.28),.8,0,.2);rubble(t,14 if i<5 else 5,.8)
    if i==1: m.add(t,bell(52,1.),1.1,.1,.3);m.add(t,bell(59,.8),.8,.1,.3)
    if i==2: m.add(t,crackle(.5,34,3000,7000),.8,0,.15)
    if i==5: m.add(t,crackle(.35,34,2500,8000),1.3,0,.15)
# 1 to 3
wall(0,1.25);m.add(.02,bellow(.75,150),1.2,-.05,.15);drive(.125,H[1],40)
m.add(.86,slide(.5,500,1900,.05,17),.8,.1,.15);m.add(.88,scream(.32,900),.5,.2,.2)
wall(1);drive(H[1]+.02,H[2],42);m.add(H[1]+.08,squeak(.22,500,1100),.8,.2,.15);m.add(H[1]+.35,bellow(.4,170),.7,0,.1)
wall(2)
# the cradle: brakes, silence, breathing, three steps on tiptoe
u=tt(.42);m.add(H[2]+.10,fade(np.sin(sweep(1500*np.exp(-u*1.6)*(1+.04*np.sin(pi2*70*u))))*.5+noise(u,2600,2.)*.6,.02,.05)*.6,.9,0,.1)
m.gate(A.FREEZE-.02,A.FREEZE+.12,.02)
for i,t in enumerate((3.02,3.90)): u=tt(.62);x=u/.62;m.add(t,fade(noise(u,300+500*np.sin(np.pi*x),3.)*np.sin(np.pi*x),.05,.1)*.5,.9,.3,.2);m.add(t+.3,slide(.26,700,1050,.0),.12,.3,.2)
for i in range(6): t=A.TIP+.08+i*.185;m.add(t,pizz((64,67,63,66,62,65)[i],.3),1.15,(-.2,.2)[i%2],.25);m.add(t,squeak(.05,900,1100),.25,(-.2,.2)[i%2],.1)
u=tt(H[3]-A.GO-.04);x=u/u[-1];m.add(A.GO,(noise(u,300*8**x,1.2)*x**2*.9+np.sin(sweep(90*3**x))*x*.5)*.9,1.,0,.05)
# 4: the beast
wall(3,1.35);m.add(H[3]+.08,scream(.25,1500),.4,.4,.3);drive(H[3]+.125,A.LEAP,38,.125,1.);m.add(A.ROAR-.03,roar(A.LEAP-A.ROAR+.02,82),1.7,.2,.25)
m.add(A.LEAP,slide(.24,350,2100,.0),1.1,.2,.15);m.add(A.LEAP+.03,scream(.5,1250),1.1,.2,.3);drive(A.LEAP,H[4],40,.12);m.add(A.LEAP+.05,bellow(.45,165),.8,-.1,.1)
# 5 to 12, faster and higher
for i in range(4,12): wall(i,1.35 if i==11 else .92)
u=tt(H[11]-H[4]);x=u/u[-1];m.add(H[4],fade(saw(110*2.2**x,u,20)*.22+noise(u,500*5**x,1.5)*.4,.02,.01),.9,0,.05)
# the brakes, and nothing
u=tt(A.STOP-H[11]-.12);x=u/u[-1];m.add(H[11]+.10,fade(np.tanh(2*np.sin(sweep((1750-700*x)*(1+.05*np.sin(pi2*63*u)))))*.35+noise(u,3000-1500*x,1.6)*.7,.03,.03),1.15,0,.12);m.add(H[11]+.1,scream(.5,820),.7,-.1,.15)
m.gate(A.STOP-.01,A.STOP+.18,.012);m.add(A.STOP+.21,mar(48),.5,.3,.25)
for t in A.KN: m.add(t,knock(),1.5,.1,.2)
# he holds it
n=8;d=(A.CLICK-A.FRONT)/n
for i in range(n): t=A.FRONT+i*d;m.add(t,pizz((52,59,53,60,54,61,55,62)[i],.25),1.3,(-.2,.2)[i%2],.15);m.add(t,boom(150,70,.10,30),.7,0,.05);m.add(t+.02,squeak(.09,500+50*i,760+60*i),.55,0,.1)
m.add(A.FRONT+.1,hum(.45,190,.3),.9,0,.1);m.add(A.FRONT+.66,hum(.45,220,.5),.9,0,.1)
m.add(A.CLICK,tick(),1.3,.1,.1);m.add(A.CLICK+.05,snap(),1.,.1,.1);m.add(A.OPEN+.02,creak(.42,24,52),1.4,.2,.15)
for i in range(7): t=A.OPEN+.22+i*.135;m.add(t,mar((72,69)[i%2],.25),.40,.15,.15);m.add(t,snap(),.22,.15,.05)
m.add(A.OPEN+.30,hum(A.ZIP-A.OPEN-.34,170,1.1),1.,-.1,.1)
m.add(A.ZIP-.02,whoosh(.30,500,3600),1.8,0,.1);m.gate(A.SLAM-.03,A.SLAM-.003,.006);m.add(A.SLAM,boom(210,40,.45,8),1.7,0,.25);m.add(A.SLAM,clap(),1.1,0,.2);m.add(A.SLAM+.03,tick(),1.,.1,.1)
# relief, the holder, the ring
m.add(A.IN,hum(.62,250,-.38),1.25,0,.35);m.add(A.IN+.05,bell(76,.9),.45,-.2,.4);m.add(A.IN+.17,bell(83,.9),.40,.2,.4)
m.add(A.SEE+.03,squeak(.12,700,1200),.7,0,.2);m.add(A.SEE+.20,tick(),.7,.4,.3);m.add(A.SEE+.30,tick(),.5,.4,.3)
m.add(A.TOSS,snap(),1.,.3,.1);m.add(A.TOSS,slide(.26,500,1500,.0),.8,.2,.15);m.add(A.RING,mar(55),1.2,0,.2);m.add(A.RING,knock(),.9,0,.1);m.add(A.RING+.09,mar(55),.5,0,.2)
# and he goes to look for paper
d=A.TEND-A.RAGE-.06;u=tt(d);x=u/d;m.add(A.RAGE,fade(noise(u,300*9**x,1.4)*x**1.4*1.0+np.tanh(2*saw(70*2.4**x,u,40))*x**1.2*.5,.02,.01),1.3,0,.1);m.add(A.RAGE+.04,steam(.62,700,1900),1.1,0,.1)
for i in range(5): m.add(A.CHG+.02+i*.075,boom(130,55,.10,34),1.,(-.2,.2)[i%2],.05)
m.gate(A.TEND-.045,A.TEND-.001,.01)
if __name__=='__main__': m.save(sys.argv[1] if len(sys.argv)>1 else 'a.wav')
