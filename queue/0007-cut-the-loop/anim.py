"""Cut the loop. The duck saws paper loops down the middle; every shape is the true result of that cut (paper topology, drawn from formulas)."""
import os,sys,math,subprocess,numpy as np,cv2,ctypes as ct
H0=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[os.path.join(H0,'../../tools/toon'),os.path.join(H0,'../0004-which-rope')]
import props
from meshes import M,ID,lathe,sphere,join,box,move,flat
def sawblade():
    n=18;P=[]
    for i in range(n):
        a=i/n*2*math.pi;b=(i+.72)/n*2*math.pi;P+=[(.36*math.cos(a),.36*math.sin(a)),(.285*math.cos(b),.285*math.sin(b))]
    m=len(P);V=[(-.016,y,z) for z,y in P]+[(.016,y,z) for z,y in P]+[(-.016,0,0),(.016,0,0)];F=[];C=[]
    for i in range(m):
        j=(i+1)%m;F+=[[i,j,m+j,m+i],[2*m,j,i],[2*m+1,m+i,m+j]];C+=[(170,182,204)]+[((226,234,246) if (i//2)%2 else (196,208,226))]*2
    v,t=flat(V,F,C);return v,t
M['blade']=sawblade()
def guard():
    n=22;P=[(.40*math.cos(a),.40*math.sin(a)) for a in np.linspace(.12,math.pi-.12,n)];V=[(-.085,y,z) for z,y in P]+[(.085,y,z) for z,y in P];F=[list(range(n)),list(range(2*n-1,n-1,-1))]+[[i,n+i,n+i+1,i+1] for i in range(n-1)]+[[0,n-1,2*n-1,n]]
    a=flat(V,F,(240,62,58));b=box((0,.415,0),(.46,.05,.34),(60,54,74));return join(a,b)
M['guard']=guard();M['hub']=move(lathe([(.001,-.11),(.09,-.11),(.09,.11),(.001,.11)],20,(255,206,54)),rz=math.pi/2)
NR=14
for i in range(NR): M['rb%d'%i]=box((0,0,0),(.1,.1,.1),(255,255,255))
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<256
from PIL import Image,ImageDraw,ImageFont
import scene as s
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,norm
FPS=30;H_=HERO|CAST|NOFOG;pi=math.pi
c01=lambda x:min(1.,max(0.,x));seg=lambda t,a,b:c01((t-a)/(b-a));io=lambda x:x*x*(3-2*x);eo=lambda x:1-(1-x)**3
def keys(t,*k):
    if t<=k[0][0]: return k[0][1]
    for (a,x),(b,y) in zip(k,k[1:]):
        if t<=b: return x+(y-x)*io((t-a)/(b-a))
    return k[-1][1]
el=lambda a,w=20,d=6.5:0. if a<=0 else 1-math.exp(-a*d)*math.cos(a*w)
PINK,CYAN,YEL,VIO=(255,84,140),(40,196,240),(255,200,40),(150,104,250)
# --- the clock ---
C1=1.45;OUT1=2.45;IN2=2.62;S2=3.30;C2=5.75;OPEN2=5.95;OUT2=8.05
IN3=8.25;S3=9.0;C3=10.45;S4=11.25;C4=12.75;OUT3=14.7;IN1=14.82;TEND=15.7;NF=471;PH=-.24
R0,WD,TH=1.32,.92,.05;LEN=2*pi*R0
# --- ribbon: rows of points, width directions; lo..hi is the part of the width that is drawn ---
rbi=0
def ribbon(P,Wd,lo,hi,col,G,closed=False,al=None):
    """P (n,3) centre line, Wd (n,3) unit width directions, lo/hi numbers or (n,), col (n,3) or one colour."""
    global rbi
    P=np.asarray(P,float);n=len(P);Tn=np.roll(P,-1,0)-np.roll(P,1,0) if closed else np.gradient(P,axis=0)
    if closed is not False and closed!=1: pass
    Wd=norm(Wd);N=norm(np.cross(Tn,Wd));lo=np.broadcast_to(np.asarray(lo,float),(n,))[:,None];hi=np.broadcast_to(np.asarray(hi,float),(n,))[:,None];h=TH/2
    a,b=P+Wd*lo,P+Wd*hi;c=np.array(col,float);c=np.broadcast_to(c,(n,3))
    rows=[(a+N*h,N,N-Wd),(b+N*h,N,N+Wd),(b+N*h,Wd,N+Wd),(b-N*h,Wd,Wd-N),(b-N*h,-N,Wd-N),(a-N*h,-N,-Wd-N),(a-N*h,-Wd,-Wd-N),(a+N*h,-Wd,N-Wd)]
    V=np.stack([np.concatenate([p,q,norm(o),c*(1. if i in(0,1,4,5) else .86)],1) for i,(p,q,o) in enumerate(rows)],1).reshape(-1,12)
    m=n if closed else n-1;i=np.arange(m);j=(i+1)%n;t=[]
    for q in(0,2,4,6): A,B,C,D=i*8+q,i*8+q+1,j*8+q+1,j*8+q;t+=[np.stack([A,B,C],1),np.stack([A,C,D],1)]
    t=np.concatenate(t)
    if not closed: e=(n-1)*8;t=np.concatenate([t,[[0,5,1],[1,5,4],[e,e+1,e+5],[e+1,e+4,e+5]]])
    v0,v1,v2=V[t[:,0],:3],V[t[:,1],:3],V[t[:,2],:3];g=np.cross(v1-v0,v2-v0);f=np.einsum('ij,ij->i',g,V[t[:,0],3:6]);k=f<0;t[k]=t[k][:,::-1]
    nm='rb%d'%rbi;rbi+=1;V=np.ascontiguousarray(V,np.float32);t=np.ascontiguousarray(t,np.int32);s.L.set_mesh(ID[nm],len(V),V.ctypes.data_as(ct.c_void_p),len(t),t.ctypes.data_as(ct.c_void_p))
    return I(nm,G,shade=(.70,.62,.84),line=3.6,flags=H_,rim=0,spec=0)
def rows(P,Wd,u):  # point, tangent, width at fractional row u
    n=len(P);i=int(max(0,min(n-2,math.floor(u))));f=u-i;p=P[i]*(1-f)+P[i+1]*f;return p,norm(P[i+1]-P[i]),norm(Wd[i]*(1-f)+Wd[i+1]*f)
# ring points: angle measured from the bottom, going towards +x
circ=lambda a,r=R0:np.stack([r*np.sin(a),-r*np.cos(a),0*a],-1)
Z=np.array([0,0,1.])
N1=121;AN=np.linspace(0,2*pi,N1)
def gapof(d,k=.16): return k*(1-np.exp(-np.maximum(d,0)*1.1))      # how far the cut has opened, d radians behind the saw
def cutgap(u,A,a0,done,k):   # like gapof, but the paper is still whole where the saw went in, until the cut closes
    e=np.maximum(A-a0,0);return gapof(u-A,k)*(1-(1-done)*np.exp(-e*3.2))
def ring1(t,G):   # plain loop
    A=AN[:-1];P=circ(A);a0=-1.0;u=ang1(t);W=np.tile(Z,(len(A),1));A2=a0+((A-a0)%(2*pi));g=cutgap(u,A2,a0,seg(t,C1,C1+.12),.16)
    e=max(0,t-C1);sep=.0;oL=G;oR=G
    if t>C1:
        k=el(e,11,5);oL=T(-.42*k,2.2*k,.2*k)@G@R(rotx(.34*k)@roty(-.10*k));oR=T(.34*k,-.55*k,-.2*k)@G@R(rotx(.10*k)@roty(.25*k))
    return [ribbon(P,W,g/2,g/2+WD/2,PINK,oL,1),ribbon(P,W,-g/2-WD/2,-g/2,CYAN,oR,1)]
def ang1(t): return -1.0+2*pi*(t-PH)/(C1-PH)*1.0
# --- one half twist ---
def mob(a): # width direction at ring angle a: along the axis at the bottom start, turning half round in one lap
    er=norm(circ(a));q=a/2;return np.cos(q)[:,None]*Z+np.sin(q)[:,None]*er
def ang2(t): u=seg(t,S2,C2);return 2*pi*(u*.75+.25*u*u*(3-2*u))
N2=360
def shape2(a,s_):  # the single long strip after the cut; a: 0 still wound twice, 1 one big loop
    v=np.linspace(0,2*pi,N2,endpoint=False);th=2*v;W=mob(th);P0=circ(th)+W*s_
    # big circle, in phase with the inner fold: isotopy without the strip passing through itself
    q=v+pi/2;big=2*R0*np.stack([-np.cos(q),-np.sin(q),0*q],-1)
    B=np.stack([np.sin(th),-np.cos(th),0*th],-1)
    P=P0*(1-a)+big*a;d=np.linalg.norm(np.roll(P,-1,0)-P,axis=1).sum();P=P*(2*LEN/d)**.9
    Tn=norm(np.roll(P,-1,0)-np.roll(P,1,0));Wp=norm(W-Tn*np.einsum('ij,ij->i',W,Tn)[:,None])
    for i in range(int(260*a)): j=(1,3,2,5)[i%4];Wp=.5*Wp+.25*(np.roll(Wp,j,0)+np.roll(Wp,-j,0));Wp=norm(Wp-Tn*np.einsum('ij,ij->i',Wp,Tn)[:,None])   # share the twist out evenly, as paper does
    return P,Wp,v
def ring2(t,G):
    if t<C2:
        P=circ(AN);W=mob(AN);u=ang2(t) if t>S2 else -.01;g=cutgap(u,AN,0,0,.17)
        return [ribbon(P,W,g/2,g/2+WD/2,PINK,G),ribbon(P,W,-g/2-WD/2,-g/2,CYAN,G)]
    g0=cutgap(2*pi,(np.linspace(0,2*pi,N2,endpoint=False)*2)%(2*pi),0,0,.17);r=seg(t,C2,C2+.2);g=(g0*(1-r)+.17*r)[:,None]
    a=op2(t);P,W,v=shape2(a,WD/4+g/2);c=np.where((v<pi)[:,None],np.array(PINK,float),np.array(CYAN,float))
    return [ribbon(P,W,-WD/4,WD/4,c,G,1)]
def op2(t): e=t-OPEN2;return c01(io(seg(t,OPEN2,OPEN2+1.15))) if e>0 else 0
# --- two loops, glued ---
def hermite(p0,t0,p1,t1,L_,sag=np.zeros(3),n=90):
    u=np.linspace(0,1,n)[:,None];h=lambda m:(2*u**3-3*u*u+1)*p0+(u**3-2*u*u+u)*m*t0+(3*u*u-2*u**3)*p1+(u**3-u*u)*m*t1
    f=lambda m:np.linalg.norm(np.diff(h(m)+(16*u*u*(1-u)**2)*sag*m,axis=0),axis=1).sum()
    a,b=.05,60.
    for _ in range(34):
        m=(a+b)/2
        if f(m)<L_: a=m
        else: b=m
    return h(a)+(16*u*u*(1-u)**2)*sag*a
def even(P,n):
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))];x=np.linspace(0,d[-1],n);return np.stack([np.interp(x,d,P[:,i]) for i in range(3)],1)
def arc(th,n=90):  # strip of length LEN bent through th, both ends at the bottom, middle at the top; ends spread along x
    x=np.linspace(-.5,.5,n)*LEN
    if th<1e-3: P=np.stack([x,0*x,0*x],1)
    else: r=LEN/th;P=np.stack([r*np.sin(x/r),r*np.cos(x/r)-r*math.cos(th/2),0*x],1)
    P=P[::-1] if 0 else P;return P
def lerp(a,b,u): return np.asarray(a,float)*(1-u)+np.asarray(b,float)*u
YC=.95   # height of the glued patch
def pose3(t):   # places of the two halves of the upper loop (patch point), how far open, how far turned flat
    k=el(t-C3,9,4.5) if t>C3 else 0;q=io(seg(t,C4,C4+.40));q1=eo(seg(t,C4,C4+.32))
    off=.085*seg(t,S3,C3)
    a=np.array([-1.02*k,YC+1.0*k,WD/4+off/2+.15*k]);b=np.array([1.02*k,YC-.85*k,-WD/4-off/2-.15*k])
    hs=LEN/2
    a=lerp(a,[0,YC+hs*SQ,0],q);b=lerp(b,[0,YC-hs*SQ,0],q);return a,b,2*pi*(1-min(1,q1)),pi/2*min(1,q1),q,k
SQ=1.
def eight(t):
    """Returns the four half strips as (points, widths, lo, hi, colour) and the two centre lines the saw follows."""
    out=[];ua=ang3(t) if t>S3 else -.01
    if t<=C3:
        A=AN;P=circ(A);P[:,1]+=R0+YC;W=np.tile(Z,(N1,1));g=cutgap(ua,A,0,0,.10)
        out+=[(P,W,g/2,g/2+WD/2,PINK),(P,W,-g/2-WD/2,-g/2,CYAN)];B=np.stack([0*A,-R0*(1-np.cos(A))+YC-TH,R0*np.sin(A)],1);X=np.tile([1.,0,0],(N1,1));k=slice(5,-5);out+=[(B[k],X[k],0,WD/2,VIO),(B[k],X[k],-WD/2,0,YEL)];return out,(P,W),(B,X)
    a,b,th,tl,q,k=pose3(t);M3=rotx(tl);A=arc(th);cuts=[]
    # rings: the saw opens them only when the second cut is complete
    for p,c in((a,PINK),(b,CYAN)): P=(A@M3.T)+p;W=np.tile(M3@Z,(len(A),1));out.append((P,W,-WD/4,WD/4,c))
    e0,e1=(A@M3.T)[0],(A@M3.T)[-1];tz=M3@Z     # ends: left (e0) and right (e1)
    hw=WD/4
    if t<=C4:
        sg=np.array([0,-.30,0]);mix=io(seg(t,C3,C3+.22));H=even(hermite(a+tz*hw,tz,b-tz*hw,tz,LEN-WD/2,sg),N1);x=AN;B0=np.stack([0*x,-R0*(1-np.cos(x))+YC-TH,R0*np.sin(x)],1);H=B0*(1-mix)+H*mix if mix<1 else H
        W=np.tile([1.,0,0],(N1,1));Tn=norm(np.gradient(H,axis=0));W=norm(W-Tn*(Tn@np.array([1.,0,0]))[:,None]*.999);ub=seg(t,S4,C4)*1.08*(N1-1) if t>S4 else -1;i=np.arange(N1);g=gapof((ub-i)*2*pi/N1,.10);sl=slice(3,-3) if mix<1 else slice(0,None)
        out+=[(H[sl],W[sl],g[sl]/2,g[sl]/2+WD/2,VIO),(H[sl],W[sl],-g[sl]/2-WD/2,-g[sl]/2,YEL)];return out,None,(H,W)
    # after the last cut: each ring is a strip, joined corner to corner by the two halves of the other loop
    tA0=norm((A[1]-A[0])@M3.T);tA1=norm((A[-1]-A[-2])@M3.T);sg=np.array([0,-.30,0])*(1-min(1,q))
    for e,ta,c,sd in((e0,tA0,YEL,1),(e1,tA1,VIO,-1)):
        ins=ta*sd*hw;H=even(hermite(a+e+ins+tz*hw,tz,b+e+ins-tz*hw,tz,LEN-WD/2,sg),90);p0=a+e+ins+tz*hw;p1=b+e+ins-tz*hw;st=io(seg(np.linalg.norm(p1-p0)/(LEN-WD/2),.25,.80));H=H*(1-st)+(p0+(p1-p0)*np.linspace(0,1,90)[:,None])*st;Tn=norm(np.gradient(H,axis=0));w=np.tile(ta,(90,1));W=norm(w-Tn*np.einsum('ij,ij->i',w,Tn)[:,None]);out.append((H,W,-hw,hw,c))
    return out,None,None
def ang3(t): u=seg(t,S3,C3);return 2*pi*u
# --- groups: how a whole loop hangs, drops in and flies off ---
YAW,PIT=-.62,.10
def drop(t,t0,h=5.2): a=t-t0;u=c01(a/.30);y=h*(1-u*u);b=a-.30;return y+(.30*math.exp(-b*8)*abs(math.sin(b*15)) if b>0 else 0)
CY=1.86
def g1(t):
    if t>IN1-.01: t2=t;return T(0,CY+drop(t,IN1),0)@R(roty(YAW))
    o=seg(t,OUT1,OUT1+.30);return T(-6.2*o*o,CY+1.2*o,0)@R(rotz(1.6*o)@roty(YAW))
def g2(t):
    o=seg(t,OUT2,OUT2+.30);a=op2(t);y=CY+drop(t,IN2);yw=keys(t,(S2,-.50),(C2,-.42),(OPEN2+1.1,-.28));wob=.10*math.sin((t-OPEN2)*5)*seg(t,OPEN2+.8,OPEN2+1.1)
    return T(6.5*o*o,y+1.25*io(a),-.4*a)@R(rotz(-1.4*o)@roty(yw+wob)@rotx(.10*a))
def g3(t):
    o=seg(t,OUT3,OUT3+.28);y=keys(t,(C3,1.95),(C3+.5,2.6),(C4,2.6),(C4+.25,3.05-YC*.62));k=(1-.38*io(seg(t,C4,C4+.13)))*(1+.10*math.exp(-(t-C4-.3)*6)*math.sin((t-C4-.3)*19) if t>C4+.3 else 1);yw=keys(t,(S3,-.62),(C3+.5,-1.0),(C4,-.95),(C4+.22,0));w=.07*math.sin((t-C4)*7)*math.exp(-(t-C4)*1.6) if t>C4 else 0
    return T(0,y+drop(t,IN3,6.5)-9*o*o,0)@R(rotz(w)@roty(yw))@Sc(k)
# --- duck on the saw ---
DS=.84
def frm(p,tn,up): up=norm(up-tn*(up@tn));x=np.cross(up,tn);m=np.eye(4);m[:3,0]=x;m[:3,1]=up;m[:3,2]=tn;m[:3,3]=p;return m
def ride(t):   # matrix on the paper, or None
    if t<=C1 or t>=TEND-.001-(0-0): pass
    return None
def on1(a): p=circ(np.array([a]))[0];q=circ(np.array([a+.01]))[0];return frm(p,norm(q-p),-p)
def on2(a):
    A=np.array([a]);p=circ(A)[0];tn=norm(circ(A+.01)[0]-p);w=mob(A)[0];n=np.cross(w,tn);return frm(p,tn,n)
def on3(a): m=on1(a);m[1,3]+=R0+YC;return m
def on4(t):
    _,_,(H,W)=eight(t);u=seg(t,S4,C4)*(N1-1);p,tn,w=rows(H,W,u);n=np.cross(tn,-w);return frm(p,tn,n if n[1]>-2 else -n)
def mixm(A,B,u):
    m=np.eye(4);m[:3,3]=A[:3,3]*(1-u)+B[:3,3]*u;Q=B[:3,:3]@A[:3,:3].T;an=math.acos(max(-1,min(1,(np.trace(Q)-1)/2)));
    if an<1e-4: m[:3,:3]=B[:3,:3];return m
    if an>pi-.02: ax=norm(np.linalg.eigh((Q+Q.T)/2)[1][:,2])
    else: ax=np.array([Q[2,1]-Q[1,2],Q[0,2]-Q[2,0],Q[1,0]-Q[0,1]])/(2*math.sin(an))
    th=an*u;K=np.array([[0,-ax[2],ax[1]],[ax[2],0,-ax[0]],[-ax[1],ax[0],0]]);m[:3,:3]=(np.eye(3)+math.sin(th)*K+(1-math.cos(th))*K@K)@A[:3,:3];return m
def hop(t,a,b,A,B,h): u=seg(t,a,b);m=mixm(A,B,io(u)*.4+u*.6);m[1,3]+=4*h*u*(1-u);return m
GRD=lambda x,z,yw,y=0:T(x,y+.10,z)@R(roty(yw))
def place(t):
    """Where the saw is (contact point, world), and 1 when it is cutting."""
    if t<C1: return g1(t)@on1(ang1(t)),1
    P1=GRD(.0,2.0,.9);P2=GRD(.0,3.6,.9);P3=GRD(0,6.6,.9)
    if t<C1+.45: return hop(t,C1,C1+.45,g1(C1)@on1(ang1(C1)),P1,.5),0
    if t<IN2+.30: return P1,0
    if t<S2: return hop(t,IN2+.30,S2-.06,P1,g2(S2)@on2(0),.45),0
    if t<C2: return g2(t)@on2(ang2(t)),1
    if t<C2+.5: return hop(t,C2+.06,C2+.5,g2(C2)@on2(2*pi),P2,.25),0
    if t<IN3+.32: return P2,0
    if t<S3: return hop(t,IN3+.32,S3-.05,P2,g3(S3)@on3(0),.45),0
    if t<C3: return g3(t)@on3(ang3(t)),1
    if t<S4: return hop(t,C3+.10,S4,g3(C3)@on3(2*pi),g3(S4)@on4(S4),.75),0
    if t<C4: return g3(t)@on4(t),1
    if t<C4+.42: return hop(t,C4,C4+.42,g3(C4)@on4(C4),P3,.9),0
    if t<IN1+.30: return P3,0
    q=TEND-.24
    if t<q: return hop(t,IN1+.22,q,P3,g1(q)@on1(ang1(q-TEND)),.35),0
    return g1(t)@on1(ang1(t-TEND)),1
def duckpose(t,cut,m,cam):
    p=dict(s.P0);p['x']=0;d=m[:3,:3].T@(cam-m[:3,3]);yc=math.atan2(d[0],d[2]);y=max(-1.25,min(1.25,yc*.75)) if abs(yc)<2.4 else math.copysign(1.25,yc)
    p['yaw']=y if cut else yc
    if cut: p.update(lean=.14+.03*math.sin(t*60),open=.35+.25*math.sin(t*23),wing=.65+.18*math.sin(t*38),hp=-.10,hr=.05*math.sin(t*31),sq=1+.025*math.sin(t*75))
    def land(h,a=.22): return a*math.exp(-(t-h)*11)*math.cos((t-h)*24) if t>=h else 0
    if C1<t<IN2+.1:
        x=t-C1-.45;p['wing']=.9+.4*math.sin(t*36) if x<0 else .4+.2*math.sin(t*25);p['open']=.7 if x<0 else .55*abs(math.sin(x*12.5));p['blink']=0 if x<0 else .8;p['sq']=1.06 if x<0 else 1-land(C1+.45)+.04*math.sin(x*25)
    elif IN2<=t<S2: p.update(hp=-.35 if t<IN2+.3 else 0,ps=1.1,sq=1.05 if t>IN2+.3 else 1)
    elif C2<t<OUT2+.2:
        x=t-C2-.5;p['wing']=1.1+.4*math.sin(t*40) if x<0 else .15;p['sq']=1.06 if x<0 else 1-land(C2+.5)
        if x>0:
            k=seg(t,OPEN2+.15,OPEN2+.45);p['yaw']=yc+keys(t,(C2+.5,0),(C2+.75,2.7),(OPEN2+1.25,2.7),(OPEN2+1.5,0));p['hp']=keys(t,(C2+.5,0),(C2+.75,-.6),(OPEN2+1.25,-.6),(OPEN2+1.5,0));p['ps']=keys(t,(OPEN2+1.3,1),(OPEN2+1.45,.42));p['open']=keys(t,(OPEN2+1.45,.05),(OPEN2+1.6,.75),(OUT2-.05,.7),(OUT2+.1,.1))
    elif OUT2<=t<S3: p.update(hp=-.35 if t<IN3+.32 else 0,sq=1.04)
    elif C3<t<S4: p.update(wing=1.1+.4*math.sin(t*40),sq=1.07,open=.8,ps=.6)
    elif t>=C4 and t<IN1+.35:
        x=t-C4-.42;p['wing']=1.1+.4*math.sin(t*40) if x<0 else .1;p['sq']=1.06 if x<0 else 1-land(C4+.42)
        if x>0: p['ps']=keys(t,(C4+.6,1),(C4+.75,.40),(OUT3-.5,.40),(OUT3-.3,1));p['blink']=1 if 0<t-(C4+1.25)<.09 or 0<t-(C4+1.42)<.09 else 0;p['open']=keys(t,(C4+1.62,.0),(C4+1.72,.8),(C4+1.95,.7),(C4+2.05,0));p['hr']=keys(t,(C4+.7,0),(C4+.95,.22),(C4+1.5,.22),(C4+1.65,0))
    elif t>IN1+.2 and not cut: p.update(sq=1.05,open=.4,wing=1.)
    return p
def rider(t,cam):
    m,cut=place(t);m=m@Sc(DS);o=[];bl=m@T(0,.13,0)
    for q in s.duck(duckpose(t,cut,m,cam)):
        b=np.eye(4);b[:3]=q['m'].reshape(3,4);q['m']=(m@T(0,.53,0)@b)[:3].ravel();o.append(q)
    sp=t*(26 if cut else 9);o+=[I('blade',bl@R(rotx(sp)),shade=(.62,.66,.84),line=1.7,flags=H_,rim=0,spec=.5),I('guard',bl,shade=(.72,.5,.66),line=3.8,flags=H_,rim=.2),I('hub',bl,shade=(.78,.62,.6),line=2.8,flags=H_,rim=0)]
    return o,m,cut
RN=np.random.default_rng(3).random((900,8))
CUTS=[(0,C1,(PINK,CYAN)),(S2,C2,(PINK,CYAN)),(S3,C3,(PINK,CYAN)),(S4,C4,(YEL,VIO)),(TEND-.24,TEND,(PINK,CYAN))]
_pl={}
def chips(t):  # paper chips thrown back by the saw
    o=[]
    for f in range(int(t*FPS)-16,int(t*FPS)+1):
        tf=f/FPS;tt=tf if tf>=0 else tf+TEND
        cs=[c for a,b,c in CUTS if a<=tt<b]
        if not cs: continue
        if f not in _pl: _pl[f]=place(tt)[0]
        m=_pl[f];a=t-tf
        if a<0: continue
        for j in range(4):
            r=RN[(f*4+j)%900];v=m[:3,:3]@np.array([(r[0]-.5)*2.6,1.6+2.6*r[1],-3.4-2.6*r[2]]);p=m[:3,3]+v*a+np.array([0,-6*a*a,0]);k=.055*(.6+.9*r[3])*(1-c01(a/.52))**.5
            if k>.004 and p[1]>.02: c=np.array((cs[0][j%2] if r[4]<.75 else (255,244,190)))/255.;o.append(I('crumb',T(*p)@R(roty(r[5]*6+a*9)@rotx(r[6]*6+a*13))@Sc(k,k*.35,k),c,(.75,.7,.85),1.6,NOFOG|HERO|NOSHADOW,rim=0,emis=.3))
    return o
def poof(t,h,x,y,z,r0,n=18,life=.40,sz=.2):
    o=[];a=(t-h)/life
    if 0<=a<1:
        for i in range(n): r=RN[(int(h*37)+i)%900];an=i/n*6.283+r[0]*.5;rr=r0*(.35+.75*eo(a));k=sz*(.6+.8*r[2])*(1-a)**.6;o.append(I('puff',T(x+rr*math.cos(an),max(.05,y+rr*math.sin(an)),z+(r[1]-.5)*.8)@R(roty(r[4]*6))@Sc(max(k,.004)),(1,1,1),(.86,.84,.94),2.2,NOFOG|NOSHADOW|HERO,rim=0,emis=.2))
    return o
def loops(t):
    global rbi;rbi=0;o=[]
    if t<OUT1+.3: o+=ring1(t,g1(t))
    if t>=IN1: o+=ring1(t-TEND,g1(t))
    if IN2<=t<OUT2+.3: o+=ring2(t,g2(t))
    if IN3<=t<OUT3+.28:
        G=g3(t)
        for P,W,lo,hi,c in eight(t)[0]: o.append(ribbon(P,W,lo,hi,c,G))
    return o
_w={}
def world():
    if 0 not in _w: _w[0]=[q for q in s.world(5.2,np.array([0,1.6,12.]),6.371e6/(.3*5.2),0,s.GH/2/math.tan(.265)) if not(q['m'][11]>-15 and abs(q['m'][3])<9)]
    return _w[0]
HIT=[(IN2+.3,14,12),(C1,20,9),(C2,20,9),(OPEN2+.95,16,8),(IN3+.3,16,12),(C3,22,9),(C4,44,6),(C4+.42,14,12),(IN1+.3,12,12),(C1+.45,9,14),(C2+.5,9,14)]
def cam(t):
    D=keys(t,(0,9.4),(C1,9.5),(C1+.35,14.2),(OUT1,13.8),(IN2+.4,10.6),(S2+.3,10.6),(4.75,13.2),(C2,13.2),(C2+.45,15.),(OPEN2+1.0,18.6),(OUT2,18.4),(IN3+.45,15.),(S3+.3,13.4),(C3,13.2),(C3+.5,16.6),(S4+.3,16.2),(C4-.10,15.9),(C4+.10,21.6),(C4+.40,20.6),(OUT3,19.8),(OUT3+.45,10.6),(TEND,9.4))
    y=keys(t,(0,1.92),(C1,1.92),(C1+.35,2.75),(OUT1,2.7),(IN2+.4,1.95),(C2-.9,1.95),(C2,1.72),(OPEN2+1.,2.95),(OUT2,2.9),(IN3+.2,2.6),(IN3+.6,2.95),(C3,3.0),(C3+.5,3.75),(C4-.05,3.65),(C4+.14,2.9),(C4+.4,2.75),(OUT3,2.7),(OUT3+.45,2.0),(TEND,1.92))
    sh=np.zeros(2)
    for h,am,q in HIT:
        a=t-h
        if 0<a<1: sh+=am*math.exp(-a*q)*np.array([math.sin(a*83),math.cos(a*71)])
    if any(a<=t<b for a,b,_ in CUTS): sh+=1.6*np.array([math.sin(t*131),math.cos(t*117)])
    return y,D,keys(t,(0,.20),(OUT2,.12),(IN3+.4,.14),(C4,.16),(C4+.28,.05),(OUT3,.05),(TEND,.20)),sh
def frame(t):
    y,D,pt,sh=cam(t);tg=[0,y+.25,0];f=s.cam_frame(tg,D,pt,0,.53,5.2,t=0,ext=7. if t<C4 else 9.,shake=sh,cy=.53,light=(-.34,.72,.76));f.cloudT=1;m,_=place(t);f.blob[:]=[0,0,1.2,.25]
    ce=np.array(f.cam[:]);r,_,_=rider(t,ce);ins=world()+loops(t)+r+chips(t)+poof(t,C1,0,1.9,.6,1.4)+poof(t,OPEN2+.1,0,2,.4,1.7,20)+poof(t,C3,0,2.0,.7,1.4)+poof(t,C4,0,2.6,.8,2.4,30,.45,.34)
    im,_=s.render(f,ins);return im
_c={}
def text(tx,sz,co):
    if (tx,sz) not in _c:
        im=Image.new('RGBA',(1300,340),(0,0,0,0));ImageDraw.Draw(im).text((650,170),tx,font=ImageFont.truetype(props.F,sz),anchor='mm',fill=co,stroke_width=sz//7,stroke_fill=(52,28,40,255));_c[tx,sz]=np.asarray(im).astype(np.float32)
    return _c[tx,sz]
Wt=(255,255,255);Yl=(255,214,64)
TXT=[(-1,C1,'HOW MANY RINGS?',92,Wt),(C1+.06,OUT1+.05,'2',250,Yl),(IN2+.2,C2,'NOW WITH A TWIST',88,Wt),(OPEN2+.75,OUT2+.05,'1',250,Yl),(IN3+.25,C3,'GUESS THE SHAPE',92,Wt),(C4+.30,OUT3+.05,'SQUARE.',160,Yl),(IN1+.15,99,'HOW MANY RINGS?',92,Wt)]
def final(t):
    im=frame(t);H,W=im.shape[:2]
    for h in(C1,C2,C3,C4):
        if -.001<=t-h<.07: im=cv2.addWeighted(im,.60,np.full_like(im,255),.40,0)
    z=1.;ln=0.
    for h,k in((C1,.05),(C2,.05),(C3,.05),(C4,.08),(OPEN2+.95,.03)):
        a=t-h
        if 0<=a<.5: z=max(z,1+k*math.exp(-a*11));ln=max(ln,(k*13)*(1-a/(.55 if h==C4 else .30)))
    if z>1.002: im=cv2.warpAffine(im,np.float32([[z,0,W*.5*(1-z)],[0,z,H*.5*(1-z)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    if ln>0:
        g=np.random.default_rng(int(t*15));ov=np.zeros((H,W),np.uint8);c=np.array([W*.5,H*.5]);R1=W*(.45+.35*(1-ln))
        for i in range(46):
            an=(i+g.random()*.8)/46*2*pi;d=np.array([math.cos(an),math.sin(an)*1.5]);n=np.array([-d[1],d[0]]);wd=W*g.uniform(.006,.018);r1=R1*g.uniform(.92,1.3);cv2.fillConvexPoly(ov,np.int32([(c+d*r1)*16,(c+d*W*2+n*wd)*16,(c+d*W*2-n*wd)*16]),255,cv2.LINE_AA,4)
        A=(ov[...,None]/255.)*min(1,ln*1.3)*.85;im=(im*(1-A)+255*A).astype(np.uint8)
    if 'v' not in _c or _c['v'].shape[0]!=H: Y,X=np.mgrid[0:H,0:W];_c['v']=(1-.07*np.clip(np.hypot((X/W-.5)*1.1,Y/H-.5)/.72,0,1)**2.6)[...,None].astype(np.float32)
    im=(im*_c['v']).astype(np.uint8)
    sm=cv2.resize(im,(W//4,H//4),interpolation=cv2.INTER_AREA);b=cv2.GaussianBlur(cv2.subtract(sm,(222,222,222,0)),(0,0),W/108);im=cv2.add(im,cv2.resize(cv2.convertScaleAbs(b,alpha=.6),(W,H)))
    for a,b,tx,sz,co in TXT:
        if a<=t<b:
            y=seg(t,a,a+.2);k=(1 if a<0 else .4+.6*eo(y)+(.25 if sz>150 else .06)*math.sin(pi*y))*W/1080;al=1-seg(t,b-.08,b)
            M_=np.float32([[k,0,W*.5-650*k],[0,k,H*.125-170*k]]);q=cv2.warpAffine(text(tx,sz,co),M_,(W,H),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR);h=int(H*.32);A=q[:h,:,3:]/255*al;im=im.copy();im[:h]=(im[:h]*(1-A)+q[:h,:,:3]*A).astype(np.uint8)
    return im
if __name__=='__main__':
    m=sys.argv[1]
    if m=='sheet':
        s.start(540,960);ts=[float(x) for x in sys.argv[3:]];n=len(ts);co=min(8,n);ro=(n+co-1)//co;w,h=(243,432);S_=Image.new('RGB',(w*co,h*ro))
        for i,t in enumerate(ts): S_.paste(Image.fromarray(final(t)).resize((w,h),Image.LANCZOS),(w*(i%co),h*(i//co)))
        S_.save(sys.argv[2])
    elif m=='still': s.start(1080,1920);Image.fromarray(final(float(sys.argv[3]))).save(sys.argv[2])
    else:
        a,b,o=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4];s.start(1080,1920);e=subprocess.Popen(f'ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s 1080x1920 -r {FPS} -i - -c:v libx264 -preset medium -crf 21 -pix_fmt yuv420p -threads 1 {o}'.split(),stdin=subprocess.PIPE)
        for i in range(a,b): e.stdin.write(final(i/FPS).tobytes())
        e.stdin.close();assert e.wait()==0
