import numpy as np
from scipy.io import wavfile
from scipy.signal import butter,sosfilt
sr=48000;L=[l.split() for l in open('events.txt')]
hits=[(float(a[1]),int(a[2])) for a in L if a[0]=='hit'];fr=[a for a in L if a[0]=='f'];N=len(fr)*1600
x=np.zeros(N);rng=np.random.default_rng(3)
def add(t,s):
    i=int(t*sr);k=(i+np.arange(len(s)))%N;np.add.at(x,k,s)   # tails wrap, so the loop is seamless
notes=[0,3,5,7,10,12,15,17,19,22,24]
for k,(t,n) in enumerate(hits[:-1]):
    f=220*2**(notes[k]/12);u=np.arange(int(1.1*sr))/sr
    s=sum(a*np.sin(2*np.pi*f*h*u)*np.exp(-u*d) for h,a,d in((1,.5,4),(2,.22,6),(3.01,.12,10),(5.4,.06,18)))
    s+=.5*np.sin(2*np.pi*(55*u+3*(1-np.exp(-u*30))))*np.exp(-u*9)
    add(t,s*np.minimum(1,u*400)*(.42+.02*k))
for i,a in enumerate(fr):                      # clicks follow the real collisions
    for _ in range(int(min(7,np.sqrt(float(a[4]))*.35))):
        u=np.arange(1100)/sr;f=rng.uniform(1800,4200);add((i+rng.random())/30,np.sin(2*np.pi*f*u)*np.exp(-u*260)*rng.uniform(.02,.055))
tb=hits[-1][0];r0=hits[-3][0];u=np.arange(int((tb-r0)*sr))/sr;p=u/u[-1]
add(r0,.13*p**2*np.sin(2*np.pi*np.cumsum(90+500*p**2)/sr)+.10*p**3*rng.standard_normal(len(u)))
u=np.arange(int(2.4*sr))/sr
add(tb,.95*np.sin(2*np.pi*(38*u+9*(1-np.exp(-u*9))))*np.exp(-u*2.6)+sosfilt(butter(2,2600,'low',fs=sr,output='sos'),rng.standard_normal(len(u)))*np.exp(-u*3.5)*.75)
for k in range(14):
    u=np.arange(int(.5*sr))/sr;add(tb+.35+k*.075,.10*np.sin(2*np.pi*1760*2**(-notes[k%11]/12)*u)*np.exp(-u*9))
x=np.tanh(x*1.1);x*=.89/abs(x).max();wavfile.write('a.wav',sr,(np.stack([x,x],1)*32767).astype(np.int16))
