"""Sound, locked to the clock in anim.py. The same roar every time, one size higher."""
import sys,numpy as np
import anim as A
from synth import *
m=Mix(A.TEND);R=np.random.default_rng(8)
def roar(d,f,k=1.,rough=1.):   # f: pitch, k: size of the throat (formants)
    u=tt(d);x=u/d;ff=f*(1+.30*np.sin(np.pi*np.minimum(1,x*1.05)**.55)-.22*x)*(1+.05*rough*np.sin(pi2*31*u)+.03*lowpass(R.standard_normal(len(u)),60,.7)*4);y=saw(ff,u,44);z=svf(y,k*(520+520*np.sin(np.pi*x**.7)),3.,sr,0)+.8*svf(y,k*(1250+500*np.sin(np.pi*x)),3.,sr,0)+.35*lowpass(y,k*500,1.)
    g=noise(u,k*(700+500*np.sin(np.pi*x)),.8)*(.8+.5*np.sin(pi2*31*u))*.5*rough;return fade(np.tanh(1.9*(z+g)),.025,.10)*.62
def voice(d,f,o1=900,up=.25): u=tt(d);x=u/d;ff=f*(1+.05*np.sin(pi2*7*u)+up*np.sin(np.pi*x)-.12*x);return fade(lowpass(saw(ff,u,30),o1*(.6+1.5*np.sin(np.pi*x)),2.4)*np.sin(np.pi*x)**.5,.006,.03)*.6
def inhale(d,a,b): u=tt(d);x=u/d;return fade(noise(u,a*(b/a)**x,1.6)*x**1.2,.02,.02)*.9
def shrink(d,a,b): # stairs going down in size, up in pitch
    o=np.zeros(int(d*sr)+int(.2*sr));n=5
    for i in range(n): f=a*(b/a)**(i/(n-1));u=tt(.075);y=fade(np.sin(sweep(f*(1+.9*u/.075)))+.35*np.sign(np.sin(sweep(f*(1+.9*u/.075)))),.003,.02)*.42;k=int(i*d/n*sr);o[k:k+len(y)]+=y
    return o
def thud(k=1.): u=tt(.55);return fade(np.sin(sweep(42+130*k*np.exp(-u*26)))*np.exp(-u*9)*1.2+noise(u,600,.8)*np.exp(-u*30)+noise(u,2300,1)*np.exp(-u*70)*.5,.001)
def horn_(d): u=tt(d);return fade(lowpass(saw(349,u,24)+saw(440,u,24)+saw(351,u,24),2600,1.)*.24,.005,.03)
def crow(d):
    u=tt(d);x=u/d;f=np.interp(x,[0,.10,.14,.26,.30,.42,.48,.75,1],[520,700,640,820,700,980,1080,1010,560]);e=np.interp(x,[0,.03,.10,.13,.16,.26,.29,.32,.42,.5,.85,1],[0,1,.9,.15,1,.9,.15,1,.9,1,.8,0]);y=saw(f*(1+.02*np.sin(pi2*28*u)),u,26);return fade(np.tanh(1.8*(svf(y,1500.*np.ones(len(u)),2.5,sr,0)+.5*lowpass(y,2600,1.)))*e,.005,.03)*.42
def ribbit(): 
    o=[]
    for f in(150,205): u=tt(.12);o+=[fade(lowpass(saw(f*(1+.3*u/.12),u,30),1100,2.)*(.5+.5*np.sign(np.sin(pi2*52*u))),.005,.02)*.55,np.zeros(int(.03*sr))]
    return np.concatenate(o)
def rotor(d): u=tt(d);return fade(noise(u,240,1.)*np.maximum(0,np.sin(pi2*14*u))**2+.25*noise(u,900,1.)*np.maximum(0,np.sin(pi2*14*u))**3,.25,.25)*.8
def fall(d,a,b): u=tt(d);x=u/d;return fade(np.sin(sweep(a*(b/a)**x))*(.3+.7*x),.01,.01)*.3
def splat(): u=tt(.22);return fade(noise(u,900*np.exp(-u*9)+300,1.4)*np.exp(-u*18)*1.3+np.sin(sweep(260*np.exp(-u*14)+70))*np.exp(-u*16)*.8,.001)
st=.14
def groove(t0,t1,root,g=1.,hi=0):   # one tone higher for every size he loses
    t=t0;i=0;pat=[0,None,0,None,3,None,5,6]
    while t<t1-.04:
        n=pat[i%8]
        if n is not None: m.add(t,bass(root+n,.18,.9),.56*g,0,.02)
        if i%4==0: m.add(t,kick(),.58*g)
        if i%4==2: m.add(t,snap(),.45*g,.05,.08)
        m.add(t,hat(.03),(.17 if i%2 else .09)*g,.25)
        if i%2==0: m.add(t,pizz(root+36+hi+(0,3,7,6,5,3,7,10)[(i//2)%8],.28),.32*g,.2,.1)
        i+=1;t+=st
# the roars: deep, then higher and higher
PIT=[(62,.80),(104,1.05),(180,1.45),(330,2.1)]
for i,(a,b) in enumerate(A.ROAR[:4]):
    f,k=PIT[i];m.add(a-.02 if i else A.TEND+a-.02,roar(b-a+.12,f,k,1. if i<3 else .7),(1.75,1.5,1.25,1.05)[i],-.15,.16)
    if i==0: m.add(A.TEND+a,boom(95,34,.9,3.4),1.1,0,.2);m.add(a+.45,boom(80,32,.7,4),.7,0,.2);m.add(.0,crackle(.8,34,1800,6000),.55,.2,.15)
    if i in(1,2): m.add(a-.34,inhale(.30,300*k,1500*k),.8,-.15,.05)
m.add(A.TEND-.12-.36,inhale(.33,240,1100),1.,-.15,.08)
for i,q in enumerate(A.POP[:4]):
    s_=2**(i*.45);m.add(q,shrink(.30,300*s_,1050*s_),.75,-.15,.10);m.add(q,clap(),.55,-.1,.12);m.add(q+.02,thud(.8),.6,-.1,.05);z=A.ZOOM[i];m.add(z[0]-.06,whoosh(z[1]-z[0]+.16,350,2600),1.15,0,.14)
    m.add(z[1]-.05,mar(60+4*i,.3),.5,-.1,.15);m.add(z[1]+.06,squeak(.09,700*s_,1000*s_),.38,-.2,.08)
groove(1.44,A.ROAR[1][0]-.1,33,.9);groove(3.26,3.36,35,.8);groove(3.86,A.ROAR[2][0]-.1,35,.8);groove(5.34,6.10,38,.8);groove(8.26,9.10,40,.62,2)
m.add(0,rotor(1.0),.7,.4,.1)
for q,d in((A.HONK[0],.13),(A.HONK[1],.20)): m.add(q,horn_(d),1.15,.35,.12)
m.add(A.ROAR[1][0]+.02,steam(.45,500,1300),.4,.5,.1);m.add(A.ROAR[1][0]+.05,crackle(.4,14,900,3000),.5,.5,.1)
m.add(A.CROW[0],crow(.52),1.25,.35,.18)
m.add(A.ROAR[2][0]+.20,whoosh(.4,900,4200),.7,.4,.1);m.add(A.ROAR[2][0]+.30,voice(.30,620,1900,.6),.45,.5,.1)
for j in range(3): m.add(4.96+.13*j,mar((79,76,72)[j],.12),.0,.3)
m.add(5.62,voice(.22,210,700,-.2),.45,.55,.15)      # the bald giant grumbles
m.add(A.COVER,clap(),.75,-.15,.05);m.add(A.COVER+.04,squeak(.07,1100,800),.35,-.15,.05)
m.add(5.74,ribbit(),.85,.45,.08)
m.add(A.LICK-.05,slide(.09,300,1300),.7,.3,.05);m.add(A.LICK+.03,splat(),1.25,-.05,.08);m.add(A.UNLICK,slide(.10,1200,350),.55,.3,.05);m.add(A.UNLICK+.08,gulp(-1),.6,.4,.05)
d=6.98-6.42;m.add(6.42,steam(d,500,2300),.95,-.15,.08);u=tt(d);m.add(6.42,fade(saw(150*(2.4**(u/d)),u,24)*(.5+.5*np.sin(pi2*22*u)),.03,.02)*.34,.8,-.15,.05)
for j in range(6): m.add(6.42+.09*j,mar(64+2*j,.09),.38,0,.05)
m.add(7.12,ribbit()[:int(.13*sr)],.6,.45,.05)
# the ladybird. it goes very quiet
for q in(8.62,9.42): m.add(q,bell(88,.35),.16,.4,.25)
m.add(8.90,inhale(.24,1200,3200),.5,-.15,.05)
m.add(A.ROAR[4][0],squeak(.13,1500,2300),1.0,-.1,.12)
m.add(9.50,glass(84,.12),.22,0,.2);m.add(9.60,glass(84,.12),.22,0,.2)
m.add(A.POP[4],shrink(.26,1300,3800),.55,-.1,.12);m.add(A.POP[4],clap(),.35,0,.1)
m.add(A.FLY[0],slide(.55,500,2600),.6,-.1,.2);m.add(A.ZOOM[4][0]-.02,whoosh(.72,300,2400),1.2,.1,.18);m.add(A.LAND-.40,fall(.40,1500,260),.85,0,.12)
t=A.LAND;m.add(t,thud(1.4),1.8,0,.2);m.add(t,boom(150,32,.9,4),1.5,0,.2);m.add(t+.04,crackle(.6,36,900,4200),.8,0,.12)
for j in range(5): m.add(t+.14+.13*j,bell((88,91,86,90,85)[j],.3),.26,-.1,.2)
m.add(t+.88,squeak(.07,700,1000),.45,-.1,.1);m.add(t+1.18,squeak(.07,800,1200),.45,-.1,.1)
q=A.BACK100
for j in range(6): m.add(q+.05*j,mar(60+4*j,.12),.5,0,.08)
m.add(q+.32,bell(84,.9),.40,0,.3);m.add(q+.32,bell(91,.9),.28,.2,.3)
for j in range(4): m.add(q+.06+.165*j,voice(.14,118-7*(j%2),900),1.0,-.15,.08)
m.add(A.TEND-1.75,rotor(1.75),.75,.35,.1)
groove(A.TEND-7*st-.12,A.TEND-.46,29,.9)
for j in range(5): m.add(11.72+.14*j,pizz((57,None,60,63,62)[j] or 57,.25),.75,-.1,.15);m.add(11.72+.14*j,bass((33,33,36,39,38)[j],.12),.4)
m.save(sys.argv[1])
