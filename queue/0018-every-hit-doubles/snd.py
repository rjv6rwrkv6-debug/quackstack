"""Sound, locked to the clock in anim.py. A frying pan that gets lower with every hit; two silences: under the ball, and nose to nose."""
import sys,numpy as np
import anim as A
from synth import *
m=Mix(A.TEND);R=np.random.default_rng(18)
def bong(f,d=1.,dirt=1.):   # sheet metal: partials that do not fit, and a hard knock
    u=tt(d);y=sum(g*np.sin(pi2*f*p*u*(1+.004*np.exp(-u*20))+i)*np.exp(-u*k/d**.5) for i,(p,g,k) in enumerate(((1,1.,5),(1.51,.55,6),(2.37,.62,8),(3.13,.40,11),(4.42,.34,14),(5.97,.24,20),(8.1,.16,30))))
    return fade(np.tanh(1.5*y)*.62+dirt*.6*noise(u,min(6000,f*9),1.)*np.exp(-u*95)+.9*np.sin(sweep(55+f*.35*np.exp(-u*40)))*np.exp(-u*13),.0008,.05)
def scream(d,f,g=1.): u=tt(d);x=u/d;return fade(np.tanh(2.2*lowpass(saw(f*(1+.35*np.sin(np.pi*x**.6)+.05*np.sin(pi2*15*u)),u,26),1300+1700*np.sin(np.pi*x),2.2))*np.sin(np.pi*np.clip(x,0,1)**.45)**.7,.008,.06)*.42*g
def bellow(d,f=92): u=tt(d);x=u/d;ff=f*(1+.45*np.sin(np.pi*x**.7))*(1+.05*np.sin(pi2*27*u));y=saw(ff,u,40);return fade(np.tanh(2.*(svf(y,430+420*np.sin(np.pi*x),3.,sr,0)+.7*svf(y,1050+300*np.sin(np.pi*x),3.,sr,0)+.35*noise(u,700,.9)))*np.sin(np.pi*np.clip(x,0,1)**.6)**.6,.012,.06)*.62
def squeal(d,a,b): u=tt(d);x=u/d;return fade(np.sin(sweep(a*(b/a)**x*(1+.02*np.sin(pi2*30*u))))*(1-x)**.8,.003,.02)*.25
def heart(t,g=1.): m.add(t,kick(.24),g,0,.05);m.add(t+.13,kick(.18),.65*g,0,.05)
def beat(a,b,st,root):   # drums and a driving bass under the rally
    n=int(round((b-a)/st))
    for i in range(n):
        t=a+i*st;m.add(t,bass(root+(0,0,12,0,3,0,10,12)[i%8],st*1.1),.62,0,.03)
        if i%2==0: m.add(t,kick(.2),.62,0,.02)
        if i%4==2: m.add(t,snare(.15),.55,0,.08)
        m.add(t,hat(.04),.30,.2,0)
beat(0,A.CH2+.10,.0825,38);BG=(420,340,262,196)
m.add(0,scream(.50,760,1.),.95,-.3,.15);m.add(0,whoosh(.55,2600,500),.55,.1,.1);m.add(0,bong(470,.8,0),.50,.2,.25)
for i,(h,f) in enumerate(zip((A.H1,A.H2,A.H3,A.H4),BG)):
    g=.95+.1*i;m.add(h,bong(f,.9+.15*i),g,(-.2,.2)[i%2],.22);m.add(h,boom(120+12*i,38,.5,7),.55+.18*i,0,.1);m.add(h+.03,whoosh(.42,900+200*i,2600-400*i),.60+.1*i,0,.12);m.add(h,stab((50+i,57+i,62+i),.2),.45,0,.2)
m.add(A.H2-.06,bellow(.34,120),.75,.2,.15);m.add(A.H3-.05,scream(.36,880),.75,-.2,.15);m.add(A.H3+.05,squeal(.28,1900,1200),.6,-.3,.1);m.add(A.H4-.08,bellow(.48,100),1.,.2,.2)
# he smiles, he looks up, it falls
a=A.CH2+.14;m.gate(a-.02,a+.015,.01);d=A.LAND-a-.05;u=tt(d);x=u/d
m.add(a+.05,slide(d-.05,2300,260,.004,9),.55,0,.2);m.add(a,fade(noise(u,300+1500*x**2,1.)*x**2,.01,.01),1.0,0,.1);m.add(a+.10,gulp(0),.8,-.1,.1)
for i in range(2): heart(a+.05+i*.26,.55)
m.gate(A.LAND-.045,A.LAND-.004,.004);m.add(A.LAND,boom(170,27,1.1,3.6),1.7,0,.25);m.add(A.LAND,stab((26,33,38),.5,2600),1.,0,.3);m.add(A.LAND,clap(),.8,0,.3);m.add(A.LAND+.02,crackle(.25,14,300,1400),.6,0,.2)
m.gate(A.LAND+.30,A.PEEK-.005,.05)
for i in range(6): m.add(A.PEEK+.01+i*.055,squeak(.05,900+80*i,1300+90*i),.75,(-.3,.3)[i%2],.1)
d=A.H5-A.LIFT;m.add(A.LIFT,stab((45,52,57),.25),.9,0,.2);u=tt(d);m.add(A.LIFT,fade(lowpass(saw(90+130*(u/d)**2,u,24),700+2600*u/d,1.5)*(.4+.6*u/d)*(1+.3*np.sin(pi2*24*u)),.01,.01),.75,0,.1);m.add(A.LIFT+.04,scream(d,540,1.),.85,-.1,.1)
m.add(A.H5,bong(150,1.3),1.35,0,.28);m.add(A.H5,boom(150,32,.6,6),1.,0,.1);m.add(A.H5,whoosh(.36,500,3600),.9,0,.15)
# 21 hits: a machine gun of pans, under one long riser
M_=A.MONT
for i,h in enumerate(M_):
    v=i/20;m.add(h,bong(330*(1.030**i),.30+.12*(1-v)),(.95-.34*v) if i<20 else 0,(-.25,.25)[i%2],.12);m.add(h,kick(.16),.75-.2*v,0,.04)
    if i%4==2: m.add(h,snare(.12),.5,0,.1)
d=A.H26-A.N0;u=tt(d);x=u/d;m.add(A.N0,fade(lowpass(sum(saw(110*2**(2*x+k/12.),u,20) for k in(0,7))/2,500+5000*x**2,1.4)*x**1.2,.05,.004),.80,0,.2)
m.gate(A.H26-.03,A.H26-.003,.004);m.add(A.H26,bong(92,1.6),1.7,0,.4);m.add(A.H26,boom(190,24,1.2,3.4),1.6,0,.3);m.add(A.H26,whoosh(.45,400,4200),.8,0,.2)
# quiet. Then the sky comes down
m.gate(A.DOWN+.03,A.DOWN+.10,.03)
for i in range(3): heart(A.DOWN+.16+i*.32,.80+.05*i)
for i in range(2): u=tt(.12);m.add(A.DOWN+.12+i*.22,fade(noise(u,1700-500*(i%2),1.5)*np.sin(np.pi*u/.12),.01,.02),.28,-.1,.1)
d=A.STOP-A.UPV+.05;u=tt(d);x=u/d;m.add(A.UPV-.05,fade(noise(u,90+130*x,.9)*(1+.5*np.sin(pi2*11*u))*1.2+.6*lowpass(saw(hz(26+0*u)*(1+.12*x),u,20),200+500*x,1.)*(.3+x),.10,.03),1.15,0,.25)
m.add(A.UPV-.02,stab((38,45,50,53,57),1.0,2600),.85,0,.45);m.add(A.MEET,stab((38,44,50,56),.40,3000),.80,0,.4)
m.gate(A.STOP-.012,A.STOP+.03,.01);m.add(A.STOP+.09,snap(),.5,0,.2)
for s_,p,o in((A.WAVE,-.2,76),(A.WAVE2,.2,83)):
    for i in range(3): m.add(s_+.02+i*.105,squeak(.07,900 if o==76 else 1350,1250 if o==76 else 1850),.62,p,.15)
    m.add(s_,mar(o),.55,p,.25)
heart(A.LOOK+.02,.8);m.add(A.LOOK+.04,pizz(43),.7,0,.2)
d=A.H27-A.RAISE;u=tt(d);x=u/d;m.add(A.RAISE,bellow(.30,80),.7,-.2,.1);m.add(A.RAISE,fade(noise(u,400*9**x,1.4)*x**1.4,.01,.004),.9,0,.1)
m.gate(A.H27-.05,A.H27-.004,.006)
# hit 27
m.add(A.H27,bong(68,2.0),2.0,0,.5);m.add(A.H27,bong(136,1.6),1.1,.1,.5);m.add(A.H27,boom(210,22,1.6,2.6),2.0,0,.4);m.add(A.H27,stab((26,38,45,50),1.0,5200),1.2,0,.4);m.add(A.H27+.02,scream(.9,1150),.32,0,.6);m.add(A.H27+.02,bellow(.9,170),.22,.1,.6)
u=tt(.75);x=u/.75;m.add(A.H27+.10,slide(.75,1700,480,.02,7),.30,0,.5)
for i,n in enumerate((74,81,86)): m.add(11.02+i*.12,glass(n),.28,-.2+.2*i,.5)
# whose ball it is
m.add(A.FADE-.12,whoosh(.42,300,2600),.9,0,.2);m.add(A.FADE,stab((38,50,57,62,65),.6,4600),1.15,0,.35);m.add(A.FADE,boom(130,34,.6,6),1.,0,.2);m.add(A.FADE+.10,bellow(.5,96),.7,.2,.25)
beat(A.FADE+.26,A.TEND,.0825,38);d=.62;u=tt(d);m.add(A.TEND-d,fade(noise(u,300*8**(u/d),1.3)*(u/d)**1.6,.02,.01),.8,0,.1);m.add(A.TEND-.50,scream(.48,620,1.),.7,-.3,.15)
if __name__=='__main__': m.save(sys.argv[1] if len(sys.argv)>1 else 'a.wav')   # mux with -af volume=-2dB
