"""Sound for the film, locked to the clock in anim.py."""
import sys,numpy as np
import anim as A
from synth import *
m=Mix(A.TEND);R=np.random.default_rng(9)
def drone(d,f,g=1.): u=tt(d);x=u/d;return fade(lowpass(saw(f,u,20)+saw(f*1.011,u,20)+saw(f*1.498,u,16)*.6,180+620*x,1.4)*(.25+.75*x),.12,.03)*.35*g
def tick(p=1700): u=tt(.05);return fade(np.sin(pi2*p*u)*np.exp(-u*95),.001)
def splash(d=.5,g=1.): u=tt(d);return fade((noise(u,1500*np.exp(-u*3)+500,.8)*np.exp(-u*8)+.5*highpass(R.standard_normal(len(u)),4500)*np.exp(-u*13)+.8*np.sin(sweep(190*np.exp(-u*14)+60))*np.exp(-u*11)),.002,.05)*.62*g
def blub(k=0.): u=tt(.10);return fade(np.sin(sweep((330+900*(u/.10)**1.6)*2**k))*np.exp(-u*22),.003)*.5
def growl(d,f=62,g=1.): u=tt(d);x=u/d;y=saw(f*(1+.06*np.sin(pi2*5*u)),u,40)*(.55+.45*np.sin(pi2*27*u));return fade(np.tanh(2.2*lowpass(y,900+900*np.sin(np.pi*x),1.6)),.06,.08)*.45*g
def yelp(d,f,g=1.): u=tt(d);x=u/d;return fade(np.tanh(2.*lowpass(saw(f*(1+.4*np.sin(np.pi*x**.6)+.05*np.sin(pi2*17*u)),u,30),1100+1700*np.sin(np.pi*x),2.2))*np.sin(np.pi*np.clip(x,0,1)**.4)**.7,.01,.06)*.40*g
def squawk(f=620,d=.16,up=.3): u=tt(d);x=u/d;return fade(np.tanh(2*svf(saw(f*(1+up*x-.25*x*x)*(1+.04*np.sin(pi2*55*u)),u,24),1600+600*np.sin(np.pi*x),3,sr,0))*np.sin(np.pi*x)**.5,.004,.03)*.5
def ah(d,f0,f1): u=tt(d);x=u/d;f=f0*(f1/f0)**x*(1+.012*np.sin(pi2*7*u));y=saw(f,u,40);return fade((svf(y,620+260*x,4,sr,0)+.6*svf(y,1150+300*x,5,sr,0)+.35*noise(u,900+1500*x,1.)*x)*(.25+.75*x),.03,.03)*.55
def vib(d,f): u=tt(d);return fade(np.sin(sweep(f*(1+.012*np.sin(pi2*6*u))))*np.exp(-u*1.2),.01,.05)*.35
def muffle(a,b): 
    u=tt(b-a);m.add(a,fade(lowpass(R.standard_normal(len(u)),260,.8)*(1+.3*np.sin(pi2*1.3*u)),.08,.15)*.55,.55,0,.1)
    for i in range(int((b-a)*7)): m.add(a+(b-a)*R.random(),blub(R.uniform(-.7,.6)),.20,R.uniform(-.6,.6),.15)
def tense(t0,t1,root,g=1.,dt=.22,pat=(0,None,3,None,6,None,3,7)):
    i=0;t=t0
    while t<t1-.05:
        n=pat[i%8];r=root+(i//8)*1
        if n is not None: m.add(t,pizz(r+n,.32),.85*g,-.12,.08);m.add(t,bass(r+n-12,.18,.6),.30*g,0,.03)
        if i%4==2: m.add(t,snap(),.18*g,.2,.10)
        i+=1;t+=dt
# 1. the fin
tense(0,A.DUNK1,41);m.add(0,drone(1.3,hz(29)),.75,0,.2);m.add(.62,squawk(560,.12,-.2),.5,-.4,.1);m.add(.85,gulp(-1),.55,-.4,.1)
def dive(a,b):
    m.add(a,whoosh(.36,400,1800),.45,-.1,.1);m.add(a+.02,slide(.36,500,1200,.01,10),.22,-.1,.1);m.add(b-.14,splash(.6),1.0,0,.15)
dive(A.DUNK1,A.REV1);muffle(A.REV1-.05,A.UP1+.05)
def nope(t):
    for i,n in enumerate((58,57,56,51)): m.add(t+i*.15,mar(n,.5)+.5*pizz(n-12,.5),.66,0,.15)
m.add(A.REV1+.10,stab((50,56,62),.25),.55,0,.2);nope(A.REV1+.38);m.add(A.REV1+.66,squeak(.16,900,1250),.55,.3,.15)
m.add(A.SPIN,whoosh(.28,700,2400),.55,.2,.1);m.add(A.SPIN+.24,clap(.12),.35,.2,.1);m.add(A.SPIN+.42,squeak(.22,520,210),.55,.2,.1);m.add(A.SPIN+.60,boom(190,90,.18,16),.6,.2,.1)
m.add(A.UP1+.06,splash(.5),.85,0,.15);m.add(A.UP1+.02,whoosh(.3,1500,500),.35,0,.1)
for i,n in enumerate((67,64)): m.add(3.55+i*.15,mar(n,.4),.5,-.2,.15)
# 2. the arms
for i in range(4): m.add(A.TENT+.1*i,splash(.4),.62,.1+.15*i,.15);m.add(A.TENT+.1*i,slide(.30,180+50*i,640+120*i,.02,14),.45,.1+.15*i,.15);m.add(A.TENT+.1*i,stab((44+i,50+i,56+i),.24),.62,0,.25)
m.add(A.TENT+.05,squawk(760,.2,.4),.7,-.4,.1);m.add(A.TENT,boom(100,40,.5,6),.9,0,.1);m.add(A.TENT,drone(1.25,hz(32)),.9,0,.2);tense(A.TENT+.45,A.DUNK2,45,.95,.12)
dive(A.DUNK2,A.REV2);muffle(A.REV2-.05,A.UP2+.05)
m.add(A.REV2+.08,yelp(.40,520),.75,.2,.2);m.add(A.REV2+.62,yelp(.24,610),.5,.2,.2);m.add(A.REV2+.98,yelp(.30,560),.5,.2,.2);nope(A.REV2+.44)
m.add(A.UP2+.06,splash(.5),.85,0,.15);m.add(A.UP2+.30,splash(.4),.5,.4,.15)
# all safe
CH=((60,64,67),(65,69,72),(67,71,74),(60,64,67))
t=A.SAFE;i=0
while t<A.RUM-.05:
    c=CH[(i//2)%4]
    if i%2==0: m.add(t,bass(c[0]-24,.18),.8,0,.03);m.add(t,kick(),.55)
    else: m.add(t,stab(c,.13),.5,.1,.1);m.add(t,snap(),.4,.2,.1)
    m.add(t,mar(c[i%3]+12,.35)+.4*glass(c[i%3]+24,.35),.62,-.1,.15);m.add(t+.1,mar(c[(i+1)%3]+12,.25),.4,.15,.15);t+=.20;i+=1
for i in range(3): m.add(A.SAFE+.05+i*.4,squawk(700+60*i,.13,.4),.42,-.35,.1);m.add(A.SAFE+.25+i*.4,yelp(.14,760),.22,.1,.1)
# oh
m.gate(A.RUM-.02,A.RUM,.01)
u=tt(A.EYE-A.RUM);x=u/u[-1];m.add(A.RUM,fade(lowpass(R.standard_normal(len(u)),110+90*x,1.5)*(.5+.5*np.sin(pi2*11*u)**2),.05,.05)*2.4,.55,0,.1);m.add(A.RUM,growl(1.5,34),.65,0,.2)
for i in range(3): m.add(A.RUM+.22+i*.21,tick(1300+150*i),.35,-.3+.3*i,.1)
m.add(A.DIVE,drone(A.EYE-A.DIVE,hz(26)),1.2,0,.3);muffle(A.DIVE+.2,A.BLAST)
for i in range(4): m.add(A.DIVE+.12+i*.2,vib(.35,hz(68-i)),.35,0,.4)
m.gate(A.EYE-.05,A.EYE,.01)
m.add(A.EYE,boom(130,28,1.,3.6),1.35,0,.25);m.add(A.EYE,stab((37,43,49,55),.7),1.05,0,.35);m.add(A.EYE,power(25,1.),.45,0,.25)
m.add(A.EYE+.14,squeak(.12,300,420),.30,.2,.15);m.add(A.EYE+.34,blub(-1.),.8,0,.15);m.add(A.EYE+.42,blub(-.7),.7,0,.15);m.add(A.EYE+.55,squeak(.14,330,520),.30,-.2,.15)
m.add(A.PULL,whoosh(.55,1600,220),.75,0,.2);m.add(A.PULL+.40,boom(80,26,.8,4),1.1,0,.2);m.add(A.PULL+.15,growl(.95,38),.9,0,.3)
m.add(A.GRIN,crackle(.35,26,900,3200),.65,0,.2);m.add(A.GRIN+.02,stab((40,46,52),.4),.75,0,.3)
for i in range(3): m.add(A.GRIN+.1+i*.14,squawk(980+70*i,.07,.3),.22,0,.1)
m.add(A.INH,ah(.42,105,150),.95,0,.3);m.add(A.INH+.48,ah(.42,120,235),1.25,0,.3);m.add(A.INH,slurp(.90,250,1700),.36,0,.1)
m.gate(A.BLAST-.05,A.BLAST-.004,.006)
m.add(A.BLAST,boom(210,28,1.,3.6),1.45,0,.25);m.add(A.BLAST,clap(),.9,0,.3);m.add(A.BLAST,whoosh(1.2,2600,500,.8),1.0,0,.2);m.add(A.BLAST,growl(.30,120),.9,0,.3);u=tt(1.1);m.add(A.BLAST,fade(noise(u,1300,.7)*np.exp(-u*2.6),.003,.1),.9,0,.2)
m.add(A.BLAST+.12,yelp(.95,470),.62,-.3,.25);m.add(A.BLAST+.2,yelp(.8,640),.40,.35,.25);m.add(A.BLAST+.10,slide(1.0,250,1500,.01,8),.32,0,.25)
m.add(A.BLAST+1.12,glass(84,.5),.4,0,.3);m.add(A.BLAST+1.25,slide(.92,1500,240,.012,9),.42,0,.2);m.add(A.BLAST+1.35,yelp(.75,520),.45,-.2,.25)
m.add(A.LO,splash(.6),.9,.55,.15);m.add(A.LT,splash(.6),.9,.3,.15);m.add(A.LAND,boom(170,55,.35,9),1.1,-.2,.1);m.add(A.LAND+.02,squawk(420,.12,-.3),.5,-.3,.1)
m.add(A.FINUP,splash(.4),.6,.3,.15);m.add(A.FINUP,slide(.40,160,560,.02,12),.4,.3,.15);m.add(A.ON,stab((41,47,53),.3),.6,0,.25);m.add(A.ON,drone(A.TEND-A.ON,hz(29)),.6,0,.2)
tense(A.TEND-.44,A.TEND,41,.8)
m.save(sys.argv[1] if len(sys.argv)>1 else 'a.wav')
