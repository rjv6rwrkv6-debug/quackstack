"""Sound, locked to the clock in anim.py. The tongue is a rising zip that gets a tone higher at every thing it hits; two silences: on the moon, and just before he pulls."""
import sys,numpy as np
import anim as A
from synth import *
m=Mix(A.TEND);R=np.random.default_rng(21)
def scream(d,f): u=tt(d);x=u/d;return fade(np.tanh(2.2*lowpass(saw(f*(1+.35*np.sin(np.pi*x**.6)+.05*np.sin(pi2*15*u)),u,26),1300+1700*np.sin(np.pi*x),2.2))*np.sin(np.pi*np.clip(x,0,1)**.45)**.7,.008,.06)*.42
def buzz(d,f,a=1.): u=tt(d);x=u/d;return fade(lowpass(saw(f*(1+.06*np.sin(pi2*5.3*u)+.03*np.sin(pi2*13*u)),u,30),2600,1.)*(1+.3*np.sin(pi2*31*u)),.03,.05)*.30*a
def zipp(d,a,b): u=tt(d);x=u/d;f=a*(b/a)**x;return fade(np.sin(sweep(f*(1+.10*np.sin(pi2*24*u))))*.35+noise(u,f*2.2,2.2)*.55,.01,.03)
def splat(k=0): u=tt(.30);return fade(np.sin(sweep(300*2**(-.2*k)*np.exp(-u*20)+60))*np.exp(-u*15)*1.1+noise(u,900+500*np.exp(-u*20),1.1)*np.exp(-u*22)*1.2+.4*np.sin(sweep(500+500*u/.3))*np.exp(-u*18),.001)
def oink(d=.42): u=tt(d);x=u/d;f=520*(1+.8*np.sin(np.pi*x**.7));return fade(np.tanh(2*svf(saw(f,u,30)*(1+.6*np.sin(pi2*38*u)),1500+900*np.sin(np.pi*x),3.,sr,0))*np.sin(np.pi*x**.6),.01,.05)*.55
def yelp(d=.34): u=tt(d);x=u/d;f=380*(1+1.1*np.exp(-((x-.25)/.2)**2));return fade(np.tanh(2*svf(saw(f,u,30),900+1500*np.exp(-((x-.3)/.25)**2),2.5,sr,0))*np.sin(np.pi*x**.5),.01,.05)*.6
def blip(d=.40): u=tt(d);return fade(np.sin(sweep(900+500*np.sin(pi2*11*u)))*(1-u/d),.01,.05)*.4
def groan(d,f): u=tt(d);x=u/d;return fade(np.tanh(1.8*svf(saw(f*(1+.25*np.sin(np.pi*x)+.03*np.sin(pi2*7*u)),u,40),260+260*np.sin(np.pi*x),3.,sr,0))*np.sin(np.pi*x**.6)**.7,.02,.08)*.75
def rubber(d,a,b): u=tt(d);x=u/d;f=a*(b/a)**x;return fade(np.tanh(1.6*np.sin(sweep(f*(1+.03*np.sin(pi2*30*u)))))*(.4+.6*x)*.4+noise(u,f*5,4)*.2*x,.02,.02)
def heart(t,g=1.): m.add(t,kick(.24),g,0,.05);m.add(t+.13,kick(.18),.65*g,0,.05)
def beat(a,b,root,dt,g=1.):
    n=int(round((b-a)/dt))
    for i in range(n):
        t=a+i*(b-a)/n;m.add(t,bass(root+(0,0,12,0,3,0,10,12)[i%8],dt*1.1),.58*g,0,.03)
        if i%2==0: m.add(t,kick(.2),.58*g,0,.02)
        if i%4==2: m.add(t,snare(.15),.5*g,0,.08)
        m.add(t,hat(.04),.28*g,.2,0)
# he misses
m.add(0,splat(-1),.9,-.1,.1);m.add(0,scream(.42,860),1.0,.25,.12);m.add(.10,whoosh(.28,700,3600),.8,.2,.1);m.add(0,stab((50,57,62),.22),.7,0,.2)
m.add(0,buzz(A.CA,230),.8,.2,.05);m.add(.30,rubber(A.CA-.30,140,520),1.0,0,.1);m.add(A.CA-.05,boom(150,40,.35,9),1.1,0,.15)
# the chase
D=(A.CC-A.CA)/40.;beat(0,A.CA,38,.1533,.9);beat(A.CA,A.H1,38,D);beat(A.H1,A.H2,41,D);beat(A.H2,A.H3,43,D);beat(A.H3,A.SHD,46,D)
a=A.CA
for i,h in enumerate((A.H1,A.H2,A.H3)):
    m.add(a,zipp(h-a-.02,260*1.35**i,900*1.35**i),.55,-.1,.08);m.add(a,buzz(h-a,240*1.12**i),.75,.25,.05);m.add(h-.66,whoosh(.42,2600,500),.8,(-.5,.5,-.5)[i],.12)
    m.add(h-.24,squeak(.09,900,1500),.6,(-.4,.4,-.4)[i],.1);m.add(h,splat(i),1.6,(-.2,.2,-.2)[i],.15);m.add(h,boom(150,38,.4,8),1.2,0,.12);m.add(h,stab((50+2*i,57+2*i,62+2*i),.22),.7,0,.2)
    m.add(h+.06,(oink(),yelp(),blip())[i],1.0,(-.3,.3,-.3)[i],.15);a=h
m.add(A.H1+.55,scream(.32,900),.5,.2,.15);m.add(A.H2+.75,scream(.34,980),.5,-.2,.15);m.add(A.H2+1.05,oink(.3),.45,-.3,.15);m.add(A.H3+.40,yelp(.3),.45,.3,.15)
# something behind us
heart(A.SHD+.02,1.);heart(A.SHD+.36,1.1);u=tt(A.CC-A.SHD);m.add(A.SHD,fade(np.sin(pi2*55*u)*.5+np.sin(pi2*58.3*u)*.4,.1,.03),.7,0,.2)
d=A.HM-A.CC;m.add(A.CC,zipp(d,420,2400),.55,0,.1);m.add(A.CC,buzz(d-.05,330),.7,0,.05);beat(A.CC,A.HM-.10,50,.095,.9);u=tt(d);m.add(A.CC,fade(noise(u,300*14**(u/d),1.2)*(u/d)**1.6,.02,.004),1.,0,.1);m.add(A.CC+.45,scream(.40,1050),.9,.1,.2)
m.add(A.HM,splat(3),2.0,0,.3);m.add(A.HM,boom(200,24,1.0,4),1.9,0,.3);m.add(A.HM,clap(),1.,0,.3)
m.gate(A.HM+.26,A.OPEN-.01,.03)
m.add(A.OPEN,squeak(.10,300,900),.9,-.2,.2);m.add(A.OPEN+.03,mar(52),.8,.1,.3);m.add(A.OPEN+.20,groan(.26,92),.9,0,.35)
# is it a big one?
for h in(A.CD+.30,A.CD+.55): m.add(h,rubber(.16,180,300),1.0,.1,.1);m.add(h+.02,mar(64),.4,0,.2)
m.add(A.YANK-.34,rubber(.30,120,420),1.1,0,.1);m.add(A.YANK-.30,groan(.26,170),.7,0,.1)
m.add(A.YANK,boom(180,34,.6,6),1.7,0,.2);m.add(A.YANK,slide(.30,900,240,.03,22),.8,0,.2);m.add(A.YANK,stab((38,45,50),.4,5200),.9,0,.3)
# it comes down
d=A.IMP-A.YANK-.12;u=tt(d);x=u/d;m.add(A.YANK+.10,fade(np.sin(sweep(1500*(.22)**x))*(.15+.6*x)*.45,.05,.02),.9,0,.15);m.add(A.YANK+.10,fade(noise(u,220*8**x,1.)*x**1.4,.05,.01),1.3,0,.1);m.add(A.YANK+.10,fade(np.sin(sweep(38+22*x))*x,.1,.01),.8,0,.1)
m.add(A.SEE+.02,squeak(.12,700,1900),.9,-.1,.1);heart(A.SEE+.12,1.1);heart(A.SEE+.42,1.2);heart(A.SEE+.68,1.3)
for h,z,p in((.45,scream(.4,1000),.3),(.62,oink(.36),-.3),(.72,yelp(.3),.3),(.85,scream(.45,820),-.1),(.60,groan(.60,130),0)): m.add(A.SEE+h-.2,z,.7,p,.2)
m.gate(A.IMP-.09,A.IMP-.004,.01)
m.add(A.IMP,boom(210,22,1.3,3.2),2.2,0,.35);m.add(A.IMP,clap(),1.3,0,.4);m.add(A.IMP,crackle(.6,40,900,4000),.7,0,.2);m.add(A.IMP,stab((26,33,38),.6,5200),1.1,0,.3);u=tt(.7);m.add(A.IMP+.02,fade(noise(u,500*np.exp(-u*3)+120,.8)*np.exp(-u*4),.01,.1),1.1,0,.2)
for h,z,p in((A.PL,yelp(.22),-.6),(A.UF,blip(.25),.6),(A.BA,oink(.24),.4)): m.add(h,boom(130,46,.25,14),1.1,p,.1);m.add(h,chomp(0),.8,p,.1);m.add(h+.03,z,.6,p,.15)
for i in range(4): m.add(A.IMP+.30+i*.11,glass(88+(i%2)*3),.22,.2,.3)
# and there it is again
m.add(A.FLYB,buzz(A.TEND-A.FLYB,210)*np.linspace(.5,1.2,len(tt(A.TEND-A.FLYB))),.9,.1,.05);m.add(A.EYE,mar(76),.6,-.1,.2);m.add(A.EYE+.09,mar(83),.6,-.1,.2);m.add(A.SH-.22,rubber(.20,150,330),.8,0,.1);m.add(A.SH,zipp(.12,500,2600),1.1,0,.1)
if __name__=='__main__': m.save(sys.argv[1] if len(sys.argv)>1 else 'a.wav')
