"""Sound, locked to the clock in anim.py. Each egg: a knock, scratching, a held breath, the bang, a roar, and a small voice that says mama. Every one is lower than the last."""
import sys,numpy as np
import anim as A
from synth import *
m=Mix(A.TEND);R=np.random.default_rng(25)
def crash(d=.6,k=7.,f=1800): u=tt(d);return fade(noise(u,f*np.exp(-u*5)+300,.7)*np.exp(-u*k),.001,.08)*1.3
def roar(d,f,k=1.):
    u=tt(d);x=u/d;y=saw(f*(1+.35*np.sin(np.pi*x**.6)+.03*np.sin(pi2*17*u)),u,50)*(1+.7*np.sin(pi2*(24+f*.06)*u))+.5*noise(u,900*k,1.);return fade(np.tanh(2.5*(svf(y,k*(560+520*np.sin(np.pi*x)),1.9,sr,0)+.5*svf(y,k*1500+0*x,2.2,sr,0)))*np.sin(np.pi*np.clip(x,0,1)**.45)**.5,.015,.08)*.75
def syl(d,f0,f1,k):   # m, then a: closed lips, then open
    u=tt(d);x=u/d;f=(f0+(f1-f0)*x)*(1+.015*np.sin(pi2*7*u));y=saw(f,u,40);op=1/(1+np.exp(-(x-.30)*40));z=svf(y,k*(260+640*op),3.,sr,0)+op*.7*svf(y,k*(700+650*op),3.2,sr,0)+.25*lowpass(y,k*420,1.);return fade(np.tanh(1.7*z)*(.45+.55*op)*np.minimum(1,(1-x)*4),.02,.05)*.6
def mama(t,f,k,g=1.,p=0): m.add(t,syl(.25,f,f*1.12,k),g,p,.15);m.add(t+.26,syl(.36,f*1.02,f*1.5,k),g*1.1,p,.18)
def bok(t,f=430,g=.7,d=.09): u=tt(d);x=u/d;y=saw(f*(1+.5*np.sin(np.pi*x)),u,30);m.add(t,fade(np.tanh(2*svf(y,900+700*np.sin(np.pi*x),2.4,sr,0))*np.exp(-u*9),.004,.03)*.6,g,0,.12)
def gawk(t,d=.5,f=620,g=.8,p=0): u=tt(d);x=u/d;y=saw(f*(1+.75*np.sin(np.pi*x**.55))*(1+.05*np.sin(pi2*27*u)),u,24);m.add(t,fade(np.tanh(2.3*(svf(y,1300+900*np.sin(np.pi*x),2.2,sr,0)))*np.sin(np.pi*np.clip(x,0,1)**.4)**.6,.006,.06)*.5,g,p,.18)
def knock(f=240): u=tt(.18);return fade((np.sin(sweep(f*(1+.6*np.exp(-u*60))))+.5*np.sin(pi2*f*2.3*u))*np.exp(-u*32)+.4*noise(u,1500,1.5)*np.exp(-u*100),.001)
def scratch(t0,t1,f,g=.4):
    t=t0
    while t<t1: u=tt(.05);m.add(t,fade(noise(u,f*R.uniform(.8,1.3),4)*np.sin(np.pi*u/.05),.004,.01),g,R.uniform(-.4,.4),.05);t+=R.uniform(.06,.11)
def groove(a,b,root,g=1.,dt=.135):
    i=0;t=a;p=[0,None,7,0,12,None,10,7]
    while t<b-.03:
        n=p[i%8]
        if n is not None: m.add(t,bass(root+n,.17,.9),.55*g,0,.02)
        if i%4==0: m.add(t,kick(),.6*g)
        if i%4==2: m.add(t,clap(),.32*g,.05,.08)
        m.add(t,hat(.03),(.2 if i%2 else .1)*g,.25)
        if i%2: m.add(t,pizz(root+24+(12,15,19,15,17,14,12,7)[(i//2)%8],.25),.36*g,-.2,.12)
        i+=1;t+=dt
B=A.B
for n in range(3):
    lo=2**(-n*.42);b=B[n];cr=max(0,A.CR[n]);k=(1.,.86,.72)[n]
    if n: 
        m.add(A.CR[n]-.40,knock(230*lo),1.3,0,.25);m.add(A.CR[n]-.02,knock(210*lo),1.6,0,.25);m.add(A.CR[n]-.02,crackle(.22,22,1500*lo+900,5200),1.1,0,.15)
        m.add(A.CR[n]-.36,whoosh(.62,2600,260),1.1,0,.1);u=tt(.55);m.add(A.CR[n]-.30,fade(np.sin(sweep((420*lo)*np.exp(-u*2.6)))*np.sin(np.pi*u/.55),.02,.05)*.6,.8,0,.1)
    scratch(cr+.12,b-.30,2600*lo);d=b-.10-cr;u=tt(d);x=u/d;m.add(cr,fade((saw(55*lo*(1+.25*x*x),u,16)*(.6+.4*np.sin(pi2*11*u))*.5+noise(u,260+1500*x**3,1.2)*.25)*(.4+.6*x),.02,.02),.8,0,.08)
    for i in range(int(d/.21)): m.add(cr+i*.21,boom(95,46,.16,20),.75,0,.03)
    m.gate(b-.13,b-.003,.008)
    m.add(b,boom(200*lo,32,.8,5.),1.8,0,.22);m.add(b,crash(.7,6,2200*lo),1.4,0,.22);m.add(b,clap(),1.,0,.15);m.add(b,crackle(.55,46,1800,6500),1.1,0,.15);m.add(b,stab((50-3*n,56-3*n,62-3*n),.5),.9,0,.25)
    m.add(b+.05,roar(A.LOOK[n]-b-.10,(190,125,78)[n],k),1.75,0,.25)
    for i in range(10): m.add(b+.45+.05*i+R.uniform(0,.04),boom(R.uniform(260,460),150,.07,45),.3,R.uniform(-.6,.6),.08)
    m.gate(A.LOOK[n]+.02,A.LOOK[n]+.12,.02);m.add(A.LOOK[n]+.08,slide(.16,500*lo,900*lo,.0),.45,0,.2)
    mama(A.MA[n],(430,290,165)[n],(1.35,1.05,.80)[n],1.45);m.add(A.MA[n]+.62,bell(88-5*n,.8),.35,.2,.35);m.add(A.MA[n]+.05,bell(81-5*n,.8),.28,-.2,.35)
    if n<2: groove(A.MA[n]+.05,A.CR[n+1]-.42,38-2*n+0,.8)
gawk(.0,.42,700,.75);gawk(.86,.55,820,.75,.1);bok(2.13,420);bok(2.3,520)
gawk(3.0,.35,1300,.22,.1);gawk(4.35,.4,1500,.20,.1)
# the shadow: nothing but a low note and slow steps of air
m.gate(A.SHADE-.02,A.SHADE+.10,.02);d=A.PLOP-.12-A.SHADE;u=tt(d);x=u/d;m.add(A.SHADE+.04,fade((np.sin(sweep(52-10*x))*.9+saw(41+0*x,u,12)*.35)*(.3+.7*x),.1,.02),1.1,0,.1)
m.add(A.SHADE+.02,whoosh(.55,1400,180),1.2,0,.2)
for i,t in enumerate((9.32,9.58,9.76)): u=tt(.10);m.add(t,fade(np.sin(sweep(700+260*np.sin(np.pi*u/.1)))*np.exp(-u*8),.01,.02)*.4,.55,(-.2,.2,0)[i],.2)
mama(9.36,175,.8,.5);m.gate(A.PLOP-.12,A.PLOP-.003,.01)
m.add(A.PLOP,boom(150,30,.9,4.5),2.,0,.25);u=tt(.5);m.add(A.PLOP,fade(noise(u,700*np.exp(-u*4)+180,.7)*np.exp(-u*6),.002,.1),1.6,0,.2);m.add(A.PLOP+.03,squeak(.24,900,260),1.5,0,.1);m.add(A.PLOP+.05,whoosh(.7,2400,300),.9,0,.1)
for i,(t,f) in enumerate(((10.36,400),(10.50,400),(10.64,430),(10.78,560))): bok(A.PLOP-10+t,f,.95,.09 if i<3 else .20)
m.add(10.30,bell(69,1.),.35,-.2,.35);m.add(10.45,bell(76,1.),.35,.2,.35)
c=A.CR[3];m.add(c-.40,knock(230),1.4,0,.25);m.add(c-.02,knock(210),1.6,0,.25);m.add(c-.02,crackle(.22,22,1500,5200),1.2,0,.15);scratch(c+.1,A.TEND,2600,.4);u=tt(A.TEND-c);x=u/u[-1];m.add(c,fade((saw(48*(1+.15*x),u,16)*(.6+.4*np.sin(pi2*11*u))*.5)*(.3+.7*x),.02,.01),.8,0,.08)
gawk(c+.22,.42,560,.85)
if __name__=='__main__': m.save(sys.argv[1] if len(sys.argv)>1 else 'a.wav')
