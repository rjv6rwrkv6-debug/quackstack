"""Sound, locked to the clock in anim.py: wind that drops in pitch with the depth, a scream, two silences (in the dark, and in the mouth), and the same way back up in one breath."""
import sys,numpy as np
import anim as A
from synth import *
m=Mix(A.TEND);R=np.random.default_rng(19)
def howl(d,f,g=1.):   # the dog: a scream that breaks into a yelp
    u=tt(d);x=u/d;ff=f*(1+.42*np.sin(np.pi*x**.55)+.045*np.sin(pi2*13*u)+.10*np.sin(pi2*4.3*u)*x);y=saw(ff,u,30);return fade(np.tanh(2.1*(svf(y,900+500*np.sin(np.pi*x),2.6,sr,0)+.8*svf(y,1900+500*np.sin(np.pi*x),3.,sr,0)+.25*lowpass(y,700)))*np.sin(np.pi*np.clip(x,0,1)**.4)**.6,.008,.07)*.52*g
def wind(d,a,b,g=1.): u=tt(d);x=u/d;f=a*(b/a)**x;return fade(noise(u,f,1.1)*(1+.25*np.sin(pi2*7.3*u))+.45*noise(u,f*2.7,2.2),.03,.03)*g
def roar(d,f=62,g=1.): u=tt(d);x=u/d;y=saw(f*(1+.4*np.sin(np.pi*x**.7))*(1+.07*np.sin(pi2*24*u)+.05*np.sin(pi2*37*u)),u,46);return fade(np.tanh(2.3*(svf(y,360+420*np.sin(np.pi*x),2.4,sr,0)+.7*svf(y,900+300*np.sin(np.pi*x),3.,sr,0)+.45*noise(u,600,.8)))*np.sin(np.pi*np.clip(x,0,1)**.6)**.6,.02,.08)*.62*g
def hiss(d): u=tt(d);x=u/d;return fade(np.tanh(2.*(noise(u,4200-1500*x,1.)*(1+.6*np.sin(pi2*43*u))+.7*saw(720*(1-.35*x)*(1+.05*np.sin(pi2*61*u)),u,20)))*(1-x)**.5,.002,.05)*.50
def grind(d,f=2600): u=tt(d);return fade(noise(u,f*(1+.15*np.sin(pi2*11*u)),6.)*(.5+.5*np.abs(np.sin(pi2*17*u))),.02,.03)*.35
def clack(f=1500): u=tt(.16);return fade(sum(np.sin(pi2*f*k*u)*np.exp(-u*e) for k,e in((1,60),(1.58,75),(2.4,95)))*.6+noise(u,2600,1.)*np.exp(-u*90),.0005,.02)
def heart(t,g=1.): m.add(t,kick(.24),g,0,.05);m.add(t+.13,kick(.18),.65*g,0,.05)
def boing(d,f): u=tt(d);return fade(np.tanh(1.6*np.sin(sweep(f*(1+.30*np.exp(-u*5)*np.cos(pi2*8.5*u)))))*np.exp(-u*3.2)+.3*np.sin(sweep(3.01*f*(1+.3*np.exp(-u*5)*np.cos(pi2*8.5*u))))*np.exp(-u*7),.002,.05)*.6
def beat(a,b,st,root,g=1.):
    n=int(round((b-a)/st))
    for i in range(n):
        t=a+i*st;m.add(t,bass(root+(0,0,12,0,1,0,10,12)[i%8],st*1.1),.60*g,0,.03)
        if i%2==0: m.add(t,kick(.2),.62*g,0,.02)
        if i%4==2: m.add(t,snare(.15),.5*g,0,.08)
        m.add(t,hat(.04),.26*g,.2,0)
# falling
beat(0,A.OUT-.05,.0835,38);m.add(0,wind(A.OUT,1500,620),.55,0,.1);m.add(0,howl(.78,640),.95,-.05,.18);m.add(0,grind(.8),.5,.3,.1)
for h,p,f in((A.CL1,-.5,1500),(A.CL2,.5,1250)):
    m.add(h-.30,whoosh(.32,500,2800),.65,p,.1);m.add(h,clack(f),1.25,p*.6,.2);m.add(h+.035,clack(f*.8),.6,p*.6,.2);m.add(h,boom(140,38,.45,7),.95,0,.1);m.add(h,stab((50,56,62) if p<0 else (51,57,63),.22),.55,0,.2)
m.add(1.04,howl(.30,820),.75,0,.15);m.add(1.50,howl(.46,860),.75,0,.15);m.add(1.75,grind(.3),.5,.3,.1)
# the light goes out. Something lands
m.add(A.OUT-.04,crackle(.10,8,1500,5000),.7,0,.1);u=tt(.5);m.add(A.OUT-.02,fade(np.sin(sweep(420*np.exp(-u*7)+40))*np.exp(-u*5),.002,.05),.6,0,.2);m.gate(A.OUT+.12,A.ON-.012,.05)
heart(A.OUT+.10,.8);heart(A.OUT+.36,.95);m.add(A.ON-.19,boom(90,44,.22,14),.55,0,.1)
for i in range(4): m.add(A.OUT+.20+i*.045,snap(.05),.22,(-.4,.4)[i%2],.1)
m.gate(A.ON-.03,A.ON-.004,.005);m.add(A.ON,stab((38,44,50,51,57),.9,5600),1.35,0,.3);m.add(A.ON,boom(170,30,.9,4.2),1.5,0,.25);m.add(A.ON,hiss(.72),1.15,0,.2);m.add(A.ON+.04,howl(.60,760),.85,-.1,.2)
m.add(A.ON,wind(A.GONE-A.ON,480,380),.30,0,.1)
for i in range(3): heart(A.ON+.42+i*.27,.6)
# it looks down
m.add(A.DOWNLOOK+.02,pizz(50),.6,.1,.2);m.add(A.DOWNLOOK+.27,squeak(.10,900,1500),.8,.1,.15);m.add(A.DOWNLOOK+.27,mar(75),.4,0,.2);m.add(A.DOWNLOOK+.45,gulp(0),.75,0,.1)
for i in range(6): m.add(A.GONE-.12+i*.045,snap(.05),.5,(-.4,.4)[i%2],.1)
m.add(A.GONE-.12,squeak(.28,900,2600),.75,0,.2);m.add(A.GONE-.10,whoosh(.34,500,4200),.8,0,.15)
# down to the bottom
beat(A.GONE+.07,A.STOP-.02,.0835,33);d=A.STOP-A.GONE;u=tt(d);x=u/d;m.add(A.GONE,wind(d,700,300),.6,0,.1);m.add(A.GONE+.10,howl(.55,700),.85,0,.18);m.add(A.WIDE+.05,howl(1.30,560),.62,0,.35)
m.add(A.GONE,fade(lowpass(sum(saw(110*2**(-x*1.6+k/12.),u,20) for k in(0,6))/2,500+2200*x**2,1.4)*(.3+.7*x),.05,.004),.55,0,.2);m.add(5.02,roar(A.STOP-5.06,58),1.15,0,.3);m.add(5.02,boom(80,28,1.,3),.8,0,.2)
# one tooth short
m.gate(A.STOP-.035,A.STOP-.003,.005);m.add(A.STOP,boing(.85,98),1.3,0,.25);m.add(A.STOP,boom(150,34,.6,6),1.2,0,.2);m.add(A.STOP,stab((26,38,45),.35,3000),.8,0,.3);m.add(A.STOP+.03,clack(900),.4,.2,.2)
m.gate(A.STOP+.46,A.UP0-.004,.08)
heart(A.STOP+.50,.75);m.add(A.STOP+.58,squeak(.035,1300,1100),.35,0,.1);m.add(A.STOP+.62,glass(88,.5),.22,.4,.4);heart(A.STOP+.74,.95)
# and up
m.add(A.UP0,boing(.35,190),.8,0,.15);m.add(A.SNAP+.05,clack(700),1.6,0,.25);m.add(A.SNAP+.05,boom(180,30,.7,5),1.5,0,.2);m.add(A.SNAP+.05,stab((29,41,48,53),.4,5200),1.,0,.25);m.add(A.SNAP+.16,roar(.55,84),.85,0,.2);m.add(A.SNAP+.40,clack(780),1.4,0,.2);m.add(A.SNAP+.40,boom(170,34,.4,8),1.2,0,.1)
d=A.CUT+.16-A.UP0;u=tt(d);x=u/d;m.add(A.UP0,wind(d,350,3600),.75,0,.1);m.add(A.UP0,fade(lowpass(sum(saw(82*2**(3*x+k/12.),u,24) for k in(0,7))/2,600+6000*x**2,1.4)*(.35+.65*x),.02,.004),.85,0,.2);m.add(A.UP0+.02,howl(1.1,520),.7,0,.2)
beat(A.SNAP+.12,A.CUT+.02,.0626,41,.9);m.add(A.SPIT+.02,clap(),.9,0,.1);m.add(A.SPIT+.02,squeak(.16,2100,900),.9,0,.1);m.add(A.SPIT+.02,boom(150,48,.3,10),.8,0,.1);m.add(A.CLAP,clack(1500),1.1,-.3,.2);m.add(A.CLAP+.02,clack(1250),1.1,.3,.2)
# out of the mug, into the paw
m.gate(A.CUT+.17,A.CUT+.20,.008);u=tt(.12);m.add(A.CUT+.20,fade(np.sin(sweep(300+900*(u/.12)))*np.exp(-u*14),.001,.02),1.2,.1,.2);m.add(A.CUT+.21,bell(74),.6,.1,.3);u=tt(.20);m.add(A.CUT+.22,fade(np.sin(sweep(500+1500*(u/.2)**1.5))*.4,.01,.02),.5,.1,.2)
m.add(A.CATCH,clap(),1.35,0,.2);m.add(A.CATCH,boom(170,55,.35,9),1.1,0,.1);m.add(A.CATCH,stab((50,54,57,62),.35,4200),.7,0,.3)
for i,n in enumerate((81,86,83,88,85)): m.add(A.CATCH+.14+i*.10,glass(n,.5),.24,.3*(-1)**i,.3)
for i,n in enumerate((62,66,69,74,69,66)): m.add(A.PULL+.05+i*.155,mar(n),.55,-.1,.25)
for i in range(3): m.add(A.PULL+.05+i*.31,bass(38+(0,7,0)[i],.2),.5,0,.05)
for i in range(4): u=tt(.10);m.add(A.PULL+.36+i*.14,fade(np.tanh(2*svf(saw(300-14*i+70*np.sin(np.pi*u/.1),u,24),850+0*u,2.5,sr,0))*np.sin(np.pi*u/.1),.005,.02),.38,0,.15)
# his own string
m.gate(A.TING-.05,A.TING-.003,.03);m.add(A.TING,boing(.5,392),.75,0,.35);m.add(A.TING,bell(91,.9),.45,0,.4);heart(A.TING+.24,.75);heart(A.TING+.52,1.);m.add(A.TING+.46,gulp(0),.7,0,.1)
m.add(A.DROP-.01,clack(1100),.9,0,.2);d=A.TEND-A.DROP;u=tt(d);x=u/d;m.add(A.DROP,fade(noise(u,300+1200*x,1.1)*x**.7,.02,.01),.60,0,.1);m.add(A.DROP+.05,howl(d+.02,600),1.,0,.2);m.add(A.DROP,boom(130,40,.6,6),1.,0,.2)
beat(A.TEND-.0835*8,A.TEND,.0835,38)
if __name__=='__main__': m.save(sys.argv[1] if len(sys.argv)>1 else 'a.wav')   # mux with -af volume=-2dB
