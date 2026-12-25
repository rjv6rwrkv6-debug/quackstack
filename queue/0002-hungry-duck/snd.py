import numpy as np
from numba import njit
from scipy.io import wavfile
from scipy.signal import butter,sosfilt,fftconvolve
import anim as A
sr=48000;N=int(A.TEND*sr);dry=np.zeros((N,2));wet=np.zeros((N,2));R=np.random.default_rng(5);E=A.E8;TB=A.TB;pi2=2*np.pi
def add(t,x,g=1.,pan=0.,rv=0.):   # tails wrap round, so the loop has no seam
    i=int(round(t*sr));k=(i+np.arange(len(x)))%N;l=np.cos((pan+1)*np.pi/4)*1.414;r=np.sin((pan+1)*np.pi/4)*1.414
    for b,q in((dry,1),(wet,rv)):
        if q: np.add.at(b[:,0],k,x*g*l*q);np.add.at(b[:,1],k,x*g*r*q)
tt=lambda d:np.arange(int(d*sr))/sr
def fade(x,a=.003,b=.02): n=len(x);i=np.arange(n)/sr;return x*np.minimum(1,i/a)*np.minimum(1,(n/sr-i)/b)
hz=lambda m:440*2**((m-69)/12)
def sweep(f): return np.cumsum(f)/sr*pi2
@njit(cache=True)
def svf(x,fc,q,sr):
    lo=0.;bp=0.;o=np.empty_like(x)
    for i in range(len(x)):
        f=2*np.sin(np.pi*min(fc[i],sr/7)/sr)
        for _ in range(2): lo+=.5*f*bp*1.0;hi=x[i]-lo-bp/q;bp+=.5*f*hi
        o[i]=bp
    return o
def noise(d,f,q=2.): n=len(d);return svf(R.standard_normal(n),np.asarray(f,float)*np.ones(n),q,sr)
def pizz(m,d=.5): u=tt(d);f=hz(m);return fade(sum(np.sin(pi2*f*h*u)*np.exp(-u*(5+2.6*h))/h**1.25 for h in range(1,9)))*.5
def mar(m,d=.55): u=tt(d);f=hz(m);return fade(np.sin(pi2*f*u)*np.exp(-u*7)+.30*np.sin(pi2*3.93*f*u)*np.exp(-u*20)+.10*np.sin(pi2*9.2*f*u)*np.exp(-u*45),.002)*.55
def bell(m,d=1.6): u=tt(d);f=hz(m);return fade(np.sin(pi2*f*u+1.3*np.exp(-u*5)*np.sin(pi2*3.5*f*u))*np.exp(-u*3.2),.002)*.4
def boom(f0=120,f1=42,d=.6,k=6.): u=tt(d);x=np.sin(sweep(f1+(f0-f1)*np.exp(-u*22)))*np.exp(-u*k);return fade(x+.25*noise(u,900,.8)*np.exp(-u*60),.002)
def quack(k,d=.20):   # k: size step, each one deeper and longer
    d=d*(1+.17*k);u=tt(d);x=u/d;f0=390*2**(-.40*k)*(1.12-.34*x+.10*np.sin(np.pi*x));ph=sweep(f0);s=2**(-.17*k);F1=s*(760+900*np.sin(np.pi*np.minimum(1,x*1.15))**.8);F2=s*(2300+500*np.sin(np.pi*x));o=np.zeros(len(u))
    for h in range(1,46):
        f=h*f0;g=np.exp(-((f-F1)/(s*330))**2)+.62*np.exp(-((f-F2)/(s*420))**2)+.10*np.exp(-f/(s*900));o+=g*np.sin(ph*h+h*.37)*(f<11000)
    env=np.minimum(1,u/.010)*np.minimum(1,(d-u)/(.35*d))**1.3*(1+.28*np.sin(pi2*(46+4*k)*u));o*=env;o+=.05*noise(u,F1,3)*env;return o/np.abs(o).max()*.8
def gulp(k): # glug: two dips
    d=.30+.03*k;u=tt(d);x=u/d;s=2**(-.20*k);f=s*(430*np.exp(-x*3.2)+95+170*np.exp(-((x-.52)/.13)**2));y=np.sin(sweep(f))+.35*np.sin(2*sweep(f));env=np.exp(-((x-.16)/.13)**2)+.9*np.exp(-((x-.58)/.16)**2);return fade(y*env*.75+.10*noise(u,f*3,4)*env)
def slurp(d,a,b): u=tt(d);x=u/d;y=noise(u,a*(b/a)**x,5)*(x**1.3)*(1+.35*np.sin(pi2*27*u));return fade(y*.9,.01,.015)
def slide(d,a,b): u=tt(d);x=u/d;return fade(np.sin(sweep(a*(b/a)**(x**.8)*(1+.012*np.sin(pi2*24*u))))*(.4+.6*x),.01,.03)*.5
def chomp(k): u=tt(.16);return fade(np.sin(sweep(190*2**(-.15*k)*np.exp(-u*24)+55))*np.exp(-u*26)*1.1+noise(u,1700,1.2)*np.exp(-u*75)*.8,.001)
def grow(d,k):
    u=tt(d);x=u/d;f=110*2**(k*.13)*2**(2.1*(1-(1-x)**2.2));y=np.sin(sweep(f))+.45*np.sin(2.005*sweep(f))+.2*np.sin(3.01*sweep(f));env=np.sin(np.pi*x**.55)**1.1;w=noise(u,300+2600*np.sin(np.pi*x**.7),1.1)*env;return fade(y*env*.34+w*.34,.01,.05)
def ticks(t0,d,k):
    n=int(d*26)
    for i in range(n): x=i/n;u=tt(.03);add(t0+d*x,np.sin(pi2*(900+1500*x+90*k)*u)*np.exp(-u*170),.05*(1-.5*x),.0)
ROOT=[60,62,64,65,67,69,72];CH=(0,4,7,12)
for k,(b,e) in enumerate(zip(A.B,TB)):
    r=ROOT[k];sp=k>=5;d=e[5]-e[4];rv=.55 if sp else .10
    # score, locked to the action
    if not sp:
        add(e[0],pizz(r-24,.7),1.0,-.1,.05)
        for q in(1,2):
            for c in CH[:3]: add(e[0]+q*E,pizz(r+c,.30),.40,.15,.08)
        n=6 if k<4 else 15
        for i in range(n): add(e[4]+(2*E if k<4 else 5*E)*i/n,mar(r+CH[i%4]+12*(i//4)-(12 if k==4 else 0)),(.26+.02*i*(6/n))*2.0,-.3+.6*i/n,.12)
        add(e[4],pizz(r-17,.5),.75,0,.05)
    else:
        for i,c in enumerate((0,7,12,16) if k==5 else (12,7,4,0)): add(e[0]+i*E*(1 if k==5 else 1.5),bell(r+c+(12 if k==5 else 0)),.62,(-.5,.4,-.2,.5)[i],.9)
        if k==5:
            for i in range(9): add(e[4]+3*E*i/9,bell(r+(0,4,7,12)[i%4]+12*(i//4),1.),.42,-.4+.1*i,.8)
    # the duck
    add(e[0]+(.03 if k else .02),quack(k),(1.05,1.05,1.05,1.1,1.15,1.2,1.25)[k],-.12,rv*.6)
    if k in(3,4): add(e[0]+.03+.21*(1+.17*k)+.02,quack(k,.13),.85,-.12,rv*.5)
    s_=2**(-.10*k);a=e[2]-e[1];add(e[1]-.02,slide(a+.02,300*s_,820*s_),.48,-.1,.05);add(e[1]+.04,slurp(e[3]-e[1]-.05,420*s_,3300*s_),.19,.12,.06)
    add(e[3]-.02,chomp(k),.72,.05,rv*.5)
    if b[0] in('moon','mount','house','tower','globe'):
        for i in range(9): u=tt(.05);add(e[3]-.02+.018*i+R.random()*.012,fade(noise(u,R.uniform(900,3600),2.2)*np.exp(-u*85),.001),.26*(1-i/12),R.uniform(-.4,.4),rv*.4)
    add(e[3]+.05,gulp(k),.44,0,rv*.5)
    if k<6:
        add(e[4]+.10*d,grow(d*.92,k),.50,0,.18 if not sp else .5);ticks(e[4]+.12*d,d*.75,k);add(e[4]+.12*d,boom(150,46,.5,7),.40+.05*k,0,.1);add(e[4]+.64*d,boom(110-6*k,38,.55,7),.55+.07*k,0,.22)
u6=TB[6];add(u6[0]+.36,slide(.30,180,760),.40,-.1,.5);u=tt(.8);add(u6[0]+.42,fade(noise(u,500+1500*np.sin(np.pi*u/.8),1.3)*np.sin(np.pi*u/.8)**1.5),.22,.2,.5);add(u6[3],boom(130,34,1.2,3.2),.9,0,.7)
TA=A.TA   # alone: two glances, a turn, a stare
for dt,m in((.14,84),(.66,79),(1.10,72)): add(TA+dt,mar(m,.3),.75,-.3 if m==84 else .3,.8)
add(TA+1.27,bell(60,1.2),.7,0,.9);add(TA+1.27,pizz(36,.9),1.0,0,.6)
c=A.T_CAM;add(c-.01,slide(.24,120,430),.5,0,.4);add(c+.02,quack(5.2,.22),1.15,0,.5);u=tt(A.T_BLK-c-.02);x=u/u[-1];add(c+.02,fade(noise(u,300*12**x,1.6)*x**2.2),.42,0,.25);add(A.T_BLK-.03,chomp(5),1.25,0,.2);add(A.T_BLK-.03,boom(150,32,.45,8),1.0,0,.12)
z=A.T_Z;d=A.TEND-z;u=tt(d);x=u/d;add(z,fade(noise(u,2600*(.16)**x,1.2)*np.sin(np.pi*x**.45)**1.4),.20,0,.12);add(z+.05,slide(.5,240,980),.20,0,.15)
for i,m in enumerate((67,71,74,79)): add(z+d*(.42+.14*i),mar(m),.62,-.2+.13*i,.2)
# birds in the garden, thin air later, hum in space
def bird(f): u=tt(.09);return fade(np.sin(sweep(f*(1+.22*np.sin(pi2*11*u+R.random()*6))))*np.sin(np.pi*u/.09)**1.2,.004,.01)
for t0 in(.12,.95,1.6,2.35,2.6,3.3,A.TEND-.72,A.TEND-.36):
    f=R.uniform(3000,4300);p=R.uniform(-.8,.8)
    for i in range(R.integers(2,5)): add(t0+i*.105,bird(f*R.uniform(.94,1.08)),.085*(1 if t0<2 or t0>9 else .6),p,.35)
a,b_=TB[4][4]+3*E,A.T_CAM+.1;u=tt(b_-a);env=np.minimum(1,u/.8)*np.minimum(1,(b_-a-u)/.35);pad=sum(np.sin(pi2*f*u+i)*(.8+.2*np.sin(pi2*(.23+.07*i)*u)) for i,f in enumerate((55,82.4,110.3,164.6,220.7)))*env;add(a,pad,.045,0,.5)
ir=R.standard_normal((int(1.7*sr),2))*np.exp(-np.arange(int(1.7*sr))/sr*3.6)[:,None];ir=sosfilt(butter(2,[180,5200],'band',fs=sr,output='sos'),ir,axis=0);ir/=np.sqrt((ir**2).sum(0))
W=np.stack([fftconvolve(np.concatenate([wet[:,c],wet[:,c]]),ir[:,c])[N:2*N] for c in(0,1)],1)
x=dry+.55*W;x=sosfilt(butter(2,28,'high',fs=sr,output='sos'),np.concatenate([x,x]),axis=0)[N:];x=sosfilt(butter(2,12500,'low',fs=sr,output='sos'),np.concatenate([x,x]),axis=0)[N:]
bl=int(.02*sr);p=np.sqrt(np.convolve(np.concatenate([x[:,0]**2+x[:,1]**2]*2),np.ones(bl)/bl,'same')[N//2:N//2+N]);p=np.roll(p,N//2);g=np.minimum(1,(.46/np.maximum(p,1e-6))**.35);x=x*g[:,None]
x=np.tanh(x*.95);x*=.86/np.abs(x).max();wavfile.write('a.wav',sr,(x*32767).astype(np.int16))
seg_=lambda a,b:20*np.log10(np.sqrt((x[int(a*sr):int(b*sr)]**2).mean())+1e-9)
print('level per second',[round(seg_(i,i+1),1) for i in range(15)],'seam',np.abs(x[0]-x[-1]).max().round(4))
