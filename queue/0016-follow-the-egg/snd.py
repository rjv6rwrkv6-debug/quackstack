"""Sound for the film, locked to the clock in anim.py."""
import sys,numpy as np
import anim as A
from synth import *
svf_=svf;svf=lambda x,f,q,sr,mode:svf_(x,np.asarray(f,float)*np.ones(len(x)),float(q),sr,mode)
m=Mix(A.TEND);R=np.random.default_rng(9)
def tick(p=1700): u=tt(.05);return fade(np.sin(pi2*p*u)*np.exp(-u*95),.001)
def cupset(g=1.,p=1.): u=tt(.16);return fade((np.sin(sweep((230+260*np.exp(-u*70))*p))*np.exp(-u*32)+.45*noise(u,1500*p,1.4)*np.exp(-u*80)+.25*np.sin(pi2*860*p*u)*np.exp(-u*60)),.001)*.8*g
def scrape(d,f=900): u=tt(d);x=u/d;return fade(noise(u,f*(1+.7*np.sin(np.pi*x)),1.6)*np.sin(np.pi*x)**.8,.01,.02)
def chitter(n=5,f=900,g=1.):   # the raccoon's voice
    o=np.zeros(int((n*.075+.12)*sr))
    for i in range(n): u=tt(.07);x=u/.07;y=np.tanh(2*svf(saw(f*(1+.35*np.sin(np.pi*x)+.05*i)*np.ones(len(u)),u,20),1900,3,sr,0))*np.sin(np.pi*x)**.6;k=int(i*.075*sr);o[k:k+len(y)]+=y
    return o*.42*g
def cluck(f=230,d=.14,up=.7): u=tt(d);x=u/d;y=saw(f*(1+up*x**2+.03*np.sin(pi2*38*u)),u,40);return fade(np.tanh(2*(svf(y,700+500*x,3.5,sr,0)+.5*svf(y,1700,4,sr,0)))*np.sin(np.pi*x)**.5,.004,.03)*.55
def yelp(d,f,g=1.): u=tt(d);x=u/d;return fade(np.tanh(2.*lowpass(saw(f*(1+.4*np.sin(np.pi*x**.6)+.05*np.sin(pi2*17*u)),u,30),1100+1700*np.sin(np.pi*x),2.2))*np.sin(np.pi*np.clip(x,0,1)**.4)**.7,.01,.06)*.40*g
muf=lambda x:lowpass(x,520,.8)*1.5
def sneaky(t0,t1,root,dt,g=1.,big=0):   # the tune of the game: tiptoe bass, plucks off the beat
    pat=(0,None,7,None,3,None,6,5,0,None,7,None,10,None,8,7);i=0;t=t0
    while t<t1-.04:
        n=pat[i%16]
        if n is not None: m.add(t,pizz(root+n,.32),.62*g,-.14,.08);m.add(t,bass(root+n-12,.18,.6),.42*g,0,.03)
        if i%4==2: m.add(t,snap(),.26*g,.2,.10)
        if i%8==0: m.add(t,kick(),.40*g)
        if big and i%4==0: m.add(t,bass(root-24,.30,.8),.65*g,0,.05)
        i+=1;t+=dt
def roll(a,b,g=.5):
    t=a
    while t<b: x=(t-a)/(b-a);m.add(t,snare(.09),g*(.25+.75*x),R.uniform(-.1,.1),.08);t+=.048
def nope(t,g=1.):
    for i,n in enumerate((58,57,51)): m.add(t+i*.13,mar(n,.5)+.5*pizz(n-12,.5),.62*g,0,.15)
# 0. the big cup goes away, the egg is there
m.add(0,whoosh(.42,700,2600),.75,0,.2);m.add(0,boom(70,34,.4,8),.5,0,.2);m.add(.36,glass(88,.5),.35,0,.2)
m.add(A.COV-.02,cupset(1.1),1.,0,.08);sneaky(.95,A.ASK1,45,.135)
for sw in(A.S1,A.S2):
    for a,b,p,q in sw: x=((p+q)/2-1)*.6;m.add(a,scrape(b-a,900 if sw is A.S1 else 1300),.55,x,.05);m.add(b-.01,cupset(.7,1.1),.62,x,.05);m.add(a,whoosh(b-a,500,1500),.22,-x,.05)
roll(A.ASK1+.05,A.SHOW1-.04,.42);[m.add(A.ASK1+.02+i*.09,tick(1300+200*i),.3,-.5+.5*i,.1) for i in range(3)]
m.gate(A.SHOW1-.03,A.SHOW1-.004,.006)
m.add(A.SHOW1,whoosh(.16,600,2200),.45,.4,.1)
for i,n in enumerate((72,76,79,84)): m.add(A.SHOW1+.06+i*.07,bell(n,.9),.55,.2,.25);m.add(A.SHOW1+.06+i*.07,mar(n-12,.4),.45,.2,.1)
m.add(A.SHOW1+.42,chitter(3,620),.5,0,.1);m.add(A.CL1,cupset(1.1),1.,.4,.08)
sneaky(4.62,A.ASK2,47,.117,1.05)
m.add(A.STEAL+.04,slide(.30,620,1300,.03,16),.26,.4,.15);m.add(A.STEAL+.10,squeak(.10,900,1400),.20,.4,.1)     # quiet, but it is there
roll(A.ASK2+.05,A.SHOW2-.04,.45);[m.add(A.ASK2+.02+i*.09,tick(1300+200*i),.3,-.5+.5*i,.1) for i in range(3)]
m.gate(A.SHOW2-.03,A.SHOW2-.004,.006)
m.add(A.SHOW2,whoosh(.16,600,2200),.45,-.4,.1);m.add(A.SHOW2+.08,stab((50,56,62),.22),.5,-.3,.2);nope(A.SHOW2+.14);m.add(A.BACK2,cupset(1.),.9,-.4,.08)
m.add(A.BOTH,whoosh(.18,600,2600),.55,.2,.1);nope(A.BOTH+.08,1.05);m.add(A.BOTH+.30,squeak(.16,700,1000),.35,0,.15)
m.add(A.TAILUP,slide(.30,260,1100,.02,14),.60,.4,.15);m.add(A.TAILUP+.24,bell(88,.7),.5,.5,.25);m.add(A.TAILUP+.16,stab((60,64,67,72),.30),.6,0,.2);m.add(A.DOWN2,cupset(1.1),.95,.1,.08)
for i in range(3): m.add(A.TAILUP+.18+i*.40,chitter(5,880+60*i),1.0,-.1,.12);m.add(A.TAILUP+.18+i*.4,bass(45+[0,3,5][i],.2),.6)
# 1. the wallpaper moves
u=tt(A.BAM-A.SHADE);x=u/u[-1];m.gate(A.NOTICE-.02,A.NOTICE+.01,.01)
m.add(A.SHADE,fade(lowpass(R.standard_normal(len(u)),90+240*x**2,1.4)*(.3+.7*x),.05,.02)*2.2,.75,0,.15);m.add(A.NOTICE,stab((37,43,48),.4),.65,0,.3);m.add(A.NOTICE+.04,yelp(.30,760),.65,0,.15);m.add(A.FALL-.12,slide(.26,1500,260,.01,9),.55,0,.15);m.add(A.FALL-.05,yelp(.18,980),.5,0,.15)
m.gate(A.BAM-.02,A.BAM-.003,.004)
m.add(A.BAM,boom(180,27,1.1,3.4),1.5,0,.25);m.add(A.BAM,clap(),.8,0,.3);m.add(A.BAM,cupset(1.4,.32),1.2,0,.2);m.add(A.BAM,power(28,.8),.45,0,.25)
m.add(A.ZOUT,whoosh(.80,2200,260),.75,0,.2);m.add(A.ZOUT+.05,slide(.72,900,170,.01,7),.35,0,.2)
for i,t in enumerate((11.55,11.85,12.2)): m.add(t,muf(yelp(.20,820+60*i)),.7,.1,.1);m.add(t+.12,muf(cupset(1.,.6)),.6,.1,.1)
m.add(A.FACE,stab((41,47,53),.5),.75,0,.3)
for i in range(3): m.add(A.FACE+.08+i*.17,cluck(200+18*i,.13,.6),.95,0,.15)
m.add(A.FACE+.60,cluck(180,.24,1.2),1.0,0,.18);m.add(A.PULLT,slurp(.14,500,2200),.8,.2,.1);m.add(A.PULLT+.12,cupset(.8,.7),.6,.1,.1)
# 2. her turn: the same tune, an octave lower and heavier
sneaky(13.05,A.ASK3,40,.1175,1.15,1)
for a,b,p,q in A.S3:
    x=((p+q)/2-1)*.6;m.add(a,scrape(b-a,360),1.0,x,.1);m.add(b-.01,cupset(1.1,.42),1.0,x,.12);m.add(b-.01,boom(110,42,.3,11),.6,x,.1)
    c=A.cups((a+b)/2,A.S3)[1]
    if c.index(p)==1 or c.index(q)==1: m.add((a+b)/2-.05,muf(yelp(.20,R.uniform(760,980))),.75,x,.1)   # he can be heard in the right cup
roll(A.ASK3+.05,A.DIVE+.04,.50);[m.add(A.ASK3+.02+i*.10,tick(700+120*i),.4,-.5+.5*i,.1) for i in range(3)];m.add(A.ASK3+.35,cluck(190,.22,1.1),.8,0,.18)
m.gate(A.DIVE+.05,A.DIVE+.09,.01)
u=tt(A.TEND-A.LIFT);x=u/u[-1];m.add(A.LIFT,fade(noise(u,300*7**x,1.2)*(.2+.8*x),.03,.02),.62,0,.15);m.add(A.LIFT,slide(A.TEND-A.LIFT,180,900,.01,8),.42,0,.15)
for i in range(6): m.add(A.LIFT+i*.135,pizz(52+i*2,.3),.55,0,.1)
if __name__=='__main__': m.save(sys.argv[1] if len(sys.argv)>1 else 'a.wav')
