"""Sound for the film, locked to the clock in anim.py. python3 snd.py out.wav"""
import sys,os;sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
from synth import *
from synth import R as RG
import anim as an
m=Mix(an.TEND);A=m.add
def vox(d,f0,f1,F=((700,1),(1200,.6),(2600,.3)),vib=.02,fv=7,rough=0.,a=.02,r=.10,sh=1.):   # a voice: harmonics through moving vowels
    u=tt(d);x=u/d;f=f0*(f1/f0)**(x**sh)*(1+vib*np.sin(pi2*fv*u));ph=sweep(f);o=np.zeros(len(u))
    for h in range(1,40):
        q=h*f;g=sum(w*np.exp(-((q-c)/(c*.22+90))**2) for c,w in F)+.05/h;o+=g*np.sin(ph*h+h*.4)*(q<11000)
    if rough: o*=1+rough*np.sin(pi2*(38+20*x)*u)+rough*.5*lowpass(RG.standard_normal(len(u)),90)*3
    return fade(np.tanh(1.6*o/np.abs(o).max()),a,r)*.7
def growl(d,f=62): u=tt(d);return fade(lowpass(vox(d,f*1.25,f,((300,1),(700,.8),(1500,.4)),.03,5,.8)+.35*noise(u,420,.8),1900),.03,.12)
def meow(d,k=1.,rough=.5): return vox(d,330*k,250*k,((850*k**.4,1),(1500*k**.4,.8),(2900,.35)),.05,6,rough,.03,.14)
def bark(k=1.): u=tt(.17);return fade(vox(.17,300*k,170*k,((620,1),(1100,.7)),0,7,.7,.004,.06)+.3*noise(u,900,1)*np.exp(-u*30),.003)
def ribbit(k=1.,d=.20): return vox(d,210*k,330*k,((560,1),(1500,.8),(2500,.4)),.0,7,.9,.008,.05)
def scream(d,k=1.): return vox(d,620*k,760*k,((1050,1),(1700,.9),(3100,.5)),.07,13,.35,.01,.07)
def scrib(d,n,c=2600):   # wax on paper
    u=tt(d);e=np.abs(np.sin(np.pi*n*u/d))**.7;return fade(noise(u,c*(.7+.5*e),1.2)*e+.35*noise(u,700,1.)*e,.004,.02)*.8
def paperf(d): u=tt(d);return fade(highpass(RG.standard_normal(len(u)),1800)*np.exp(-u*9)*(.6+.4*np.sin(pi2*31*u)),.002,.03)*.6
def step(): u=tt(.07);return fade(np.sin(sweep(150*np.exp(-u*20)+60))*np.exp(-u*45)+.25*noise(u,1800,1)*np.exp(-u*70),.001)
def sting(ms,d=.9): return sum(power(x,d) for x in ms)/len(ms)**.6
def heart_(g): return boom(70,40,.25,14)*g
# --- 1: the cat
A(0,growl(.36,70)*.9,.75,0,.15);A(.02,meow(.40,.62,.8),.55,-.1,.2);A(.0,scream(.36),.34,.1,.1);A(an.SNAP,chomp(3),1.1,0,.1);A(an.SNAP,boom(130,45,.4),.7);A(an.SNAP+.02,slide(.2,500,1300),.25,.2)
# the run: one bass riff for both chases
def chase(a,b,root):
    st=60/176/2;n=int((b-a)/st)
    for i in range(n):
        t=a+i*st;A(t,bass(root+(0,0,12,0,3,0,10,7)[i%8]),.55);A(t,hat(),.16,.3)
        if i%2==0: A(t,kick(),.6)
        else: A(t,snare(),.32)
        if i%4==2: A(t,stab((root+24,root+27,root+31)),.20,-.2,.1)
        A(t+st*.5,step(),.34,.1)
chase(an.SNAP+.12,an.SK1,33);A(.78,scream(.25,1.05),.20,.2);A(1.02,meow(.30,.66,.9),.30,-.4,.1)
A(an.SK1,squeak(.16,900,500),.5)
# --- 2: the dog
for (a,b,*_),n,c in zip(an.DRAWS,(7,7,6),(2600,2200,3000)):
    A(a,scrib(b-a,n,c),.50);
    for i in range(6): A(a+(b-a)*i/6,pizz(57+2*i,.2),.30,.1)
    A(b,bell(81,.5),.25,0,.2);A(b,paperf(.2),.5)
A(an.POP1,boom(110,50,.3),.5);A(an.POP1+.02,bark(.8),.60,.3,.1);A(an.POP1+.22,bark(.72),.60,.3,.1);A(2.24,ribbit(1.5),.25,-.1)
for t in(2.62,2.86): A(t,pizz(45,.3),.35)
A(2.76,mar(76),.18,-.4);A(2.98,mar(79),.18,.4);A(3.08,ribbit(.8,.16),.16)
A(an.TURN,growl(.56,58),.85,-.3,.2);A(an.TURN,vox(.5,150,110,((520,1),(1000,.8)),.04,9,.9),.5,.35,.15);A(an.TURN,sting((38,44,50),.7),.55,0,.3);A(an.TURN,boom(140,38,.6),.9);A(an.TURN+.05,scream(.46,1.05),.34)
chase(an.GO2,an.SK2,35);A(4.1,bark(.7),.35,-.3);A(4.3,meow(.25,.7,.9),.28,-.4);A(an.SK2,squeak(.14,1000,520),.5)
# --- 3: the knight
A(an.POP2,boom(110,50,.3),.45)
for i,x in enumerate((60,64,67,72)): A(an.POP2+.02+i*.075,lead(x,.16 if i<3 else .34),.42,.1,.2);A(an.POP2+.02+i*.075,lead(x-12,.16 if i<3 else .34),.25,-.1,.2)
A(an.SHING,glass(98,.8),.45,.2,.3);A(an.SHING-.04,whoosh(.14,1500,6000),.3);A(an.SEE,growl(.34,66),.6,-.4,.15);A(an.SEE+.02,boom(100,45,.35),.55)
A(an.SEE+.16,pizz(88,.15),.35,.3);A(an.SEE+.22,pizz(89,.15),.35,.3)
A(an.FLEE+.04,slide(.34,500,2300),.45,.5);[A(an.FLEE+.06+i*.045,step(),.45,.2+.1*i) for i in range(7)];A(an.FLEE+.05,vox(.30,560,900,((900,1),(1600,.7)),.1,16),.26,.5)
for i,(f,g) in enumerate(((93,.5),(88,.32),(95,.2))): A(an.CLANG+i*.085,glass(f,.5),g,.1,.2)
A(an.LOOK+.18,ribbit(.75,.17),.34);A(an.LOOK+.0,growl(.34,60),.20,-.5)
# --- 4: the door
for i in range(4): A(an.TRY+i*.065,snap(),.5,.1);A(an.TRY+i*.065,boom(200,120,.08,30),.4)
A(an.TRY+.30,pizz(52,.3),.4);A(an.TRY+.40,pizz(46,.3),.4);A(7.1,growl(.5,64),.25,-.5,.1);A(7.9,growl(.45,60),.34,-.5,.1)
A(an.KNOB,scrib(.14,4,3200),.5);A(an.CLICK,snap(),.8);A(an.CLICK+.02,glass(91,.3),.35);A(an.OPEN,squeak(.20,300,620),.45,.2,.2)
m.gate(an.DARK+.02,an.EYE-.01,.03)
A(an.DARK+.14,heart_(.9),.5);A(an.DARK+.26,heart_(.6),.5);A(an.DARK+.24,whoosh(.2,900,400),.10,-.5);A(an.DARK+.46,heart_(1.),.6);A(an.DARK+.56,heart_(.7),.6)
A(an.EYE,boom(160,34,.9,4),1.1,0,.2);A(an.EYE,sting((31,37,43,49),.9),.75,0,.35);A(an.EYE+.06,scream(.62,1.12),.36);A(an.EYE+.02,vox(.7,92,70,((420,1),(900,.6)),.03,5,.8),.5,.1,.3)
A(an.EYE+.16,slide(.18,1500,700),.25,.2);A(an.PAW,whoosh(.24,250,2600),.9);A(an.PAW+.14,boom(120,40,.4),.8)
A(an.COVER,paperf(.34),1.0);A(an.COVER+.04,whoosh(.34,1800,400),.55,.1,.1)
# --- 5: the fridge
m.gate(an.BAM-.05,an.BAM-.004,.01)
A(an.BAM,boom(150,70,.3,12),1.0,0,.1);A(an.BAM,clap(),.5);A(an.BAM+.01,glass(84,.4),.2)
for i,x in enumerate((72,76,79,84)): A(10.80+i*.11,bell(x,1.0),.26,-.2+.1*i,.35)
A(an.WIDE,whoosh(.25,500,1500),.25)
for i,ms in enumerate(((60,64,67),(65,69,72))):
    for x in ms: A(an.WIDE+.10+i*.36,bell(x+12,.9),.20,0,.4);A(an.WIDE+.10+i*.36,pizz(x-12,.5),.22)
A(an.WIDE+.30,vox(.55,420,330,((500,1),(950,.8),(2500,.2)),.03,6,.25,.08,.2),.42,.3,.25)   # aww
u=tt(.6);A(an.WIDE+.25,fade(noise(u,160,1.)*(.5+.5*np.sin(pi2*24*u)),.1,.15),.35,.3)
A(an.IDEA,meow(.24,2.0,.0),.5,-.4,.2);A(an.IDEA,slide(.14,600,1200),.25,-.3)
A(an.DR4,scrib(.58,9,2600),.55)
for i in range(8): A(an.DR4+i*.072,pizz(64+2*i,.2),.34,-.2)
A(an.DE4,bell(84,.4),.22,0,.2);A(an.DIVE+.02,whoosh(.56,300,3800),.75);A(an.DIVE+.10,growl(.48,54)*np.linspace(.1,1,int(.48*sr)),.7,0,.2);A(an.DIVE+.05,sum(saw(hz(x)*(1+tt(.53)*.9),tt(.53),12) for x in(38,45))*np.linspace(0,1,int(.53*sr))**2,.16)
m.save(sys.argv[1])
