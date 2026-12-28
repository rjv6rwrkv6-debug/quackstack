"""Models for this film: the penguin, the turtle with the cardboard fin, the octopus who cannot swim, and what they stand on."""
import os,sys,glob,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
from meshes import M,ID,ell,cap,smin,mc,join,move,box,lathe,sphere,norm
from PIL import Image,ImageDraw
from scipy.ndimage import distance_transform_edt,map_coordinates,gaussian_filter
FONT=(glob.glob('/usr/share/fonts/**/ArchivoBlack-Regular.ttf',recursive=True)+['/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'])[0]
for k in list(M):
    if k not in('ball','puff'): del M[k]
W_=np.array([255,255,255.]);A_=lambda *a:np.array(a,float)
M['bar']=lathe([(.001,0),(1,0),(1,1),(.001,1)],20,W_);M['knob']=sphere((0,0,0),1,W_,28,18)
def torus(R,r,ys,C,step): return mc(lambda p:np.sqrt((np.sqrt(p[:,0]**2+p[:,2]**2)-R)**2+(p[:,1]/ys)**2)-r,(-R-r*1.3,-r*ys*1.3,-R-r*1.3),(R+r*1.3,r*ys*1.3,R+r*1.3),step,C)
# --- penguin, feet at 0, 1.35 high
NAVY=A_(52,62,112);CREAM=A_(255,250,236)
def pen(p):
    d=smin(ell(p,(0,.50,0),(.375,.455,.335)),ell(p,(0,1.00,.015),(.300,.285,.280)),.10)
    d=smin(d,cap(p,(0,.16,-.24),(0,.08,-.42),.09,.03),.06)
    for a,b in(((0,1.24,0),(.03,1.42,-.08)),((-.03,1.24,0),(-.07,1.37,-.09))): d=smin(d,cap(p,a,b,.040,.012),.04)
    return d
def penc(V,N):
    x,y,z=V.T;b=np.hypot(x/.285,(y-.44)/.40);f=np.minimum(np.hypot((x-.105)/.150,(y-1.03)/.165),np.hypot((x+.105)/.150,(y-1.03)/.165));f=np.minimum(f,np.hypot(x/.17,(y-.90)/.12))
    t=np.where(z>.03,np.clip((1-np.minimum(b,f))/.07,0,1),0)[:,None];return NAVY*(1-t)+CREAM*t
M['pen']=mc(pen,(-.45,.0,-.50),(.45,1.48,.42),.0115,penc)
def flip(p): return np.maximum(smin(cap(p,(0,0,0),(0,-.22,.0),.085,.095),cap(p,(0,-.22,0),(0,-.46,.02),.095,.035),.04),np.abs(p[:,2])-.045)
M['flip']=mc(flip,(-.13,-.53,-.08),(.13,.12,.08),.0085,NAVY)
M['pfoot']=mc(lambda p:np.maximum(smin(smin(cap(p,(0,.03,-.02),(0,.03,.15),.05,.045),cap(p,(0,.03,0),(-.085,.03,.13),.045,.04),.02),cap(p,(0,.03,0),(.085,.03,.13),.045,.04),.02),-p[:,1]),(-.16,-.02,-.09),(.16,.11,.23),.0085,(255,156,44))
M['beaku']=mc(lambda p:np.maximum(ell(p,(0,0,.06),(.105,.070,.165)),-p[:,1]-.004),(-.13,-.03,-.13),(.13,.09,.25),.0065,(255,158,40))
M['beakl']=mc(lambda p:np.maximum(ell(p,(0,0,.05),(.088,.055,.135)),p[:,1]),(-.13,-.09,-.13),(.13,.03,.22),.0065,(238,124,34))
def scarfc(V,N): a=np.arctan2(V[:,0],V[:,2]);return np.where((np.sin(a*9)>.35)[:,None],A_(255,226,120),A_(236,58,70))
M['scarf']=torus(.275,.075,1.05,scarfc,.0095)
M['tail']=mc(lambda p:np.maximum(cap(p,(0,0,0),(.02,-.33,.03),.072,.088),np.abs(p[:,2]-.02)-.040),(-.13,-.46,-.09),(.15,.10,.13),.0085,lambda V,N:np.where((np.sin(V[:,1]*40)>.35)[:,None],A_(255,226,120),A_(236,58,70)))
# --- turtle: origin at the middle of the body, about 1.1 high with the head
SHL=A_(120,84,60);SHD=A_(84,58,50);TG=A_(126,204,96);TGL=A_(200,240,150)
def shellc(V,N): return np.where((np.sin(V[:,0]*17)*np.sin(V[:,1]*17+1)>.25)[:,None],SHL*1.25,SHD+18)
M['tshell']=mc(lambda p:ell(p,(0,0,-.08),(.42,.46,.27)),(-.5,-.55,-.42),(.5,.55,.25),.0135,shellc)
def tb(V,N): return np.where(((np.abs(np.sin(V[:,1]*11))<.16)|(np.abs(V[:,0])<.014))[:,None]&(V[:,2:3]>.05),A_(222,186,110),A_(255,232,160))
M['tbelly']=mc(lambda p:ell(p,(0,-.01,.07),(.335,.385,.17)),(-.4,-.45,-.14),(.4,.42,.28),.0115,tb)
def thead(p): return smin(smin(ell(p,(0,.60,.06),(.265,.245,.25)),ell(p,(0,.52,.20),(.20,.13,.16)),.07),cap(p,(0,.25,0),(0,.5,.03),.13,.13),.05)
M['thead']=mc(thead,(-.32,.12,-.24),(.32,.90,.42),.0105,lambda V,N:np.where((((V[:,1]<.54)&(V[:,2]>.12))|((np.sin(V[:,0]*21+1)*np.sin(V[:,1]*23)>.72)&(V[:,1]>.7)))[:,None],TGL,TG))
M['tflip']=mc(lambda p:np.maximum(smin(cap(p,(0,0,0),(0,-.20,0),.07,.10),cap(p,(0,-.20,0),(.05,-.40,.02),.10,.045),.04),np.abs(p[:,2])-.045),(-.14,-.48,-.08),(.18,.1,.08),.0085,lambda V,N:np.where((np.sin(V[:,0]*40)*np.sin(V[:,1]*34)>.6)[:,None],TGL,TG))
# --- the fin: grey in front, plain cardboard behind
def pic(pts,h,th,col,n=420,sc=100.,r=1.2,step=.016,pad=.12):
    im=Image.new('L',(n,n),0);ImageDraw.Draw(im).polygon([(n/2+x*sc,n-40-y*sc) for x,y in pts],fill=255);a=gaussian_filter(np.asarray(im).astype(float),r)>127;d=(distance_transform_edt(~a)-distance_transform_edt(a))/sc
    def f(p): return np.maximum(map_coordinates(d,[n-40-p[:,1]*sc,n/2+p[:,0]*sc],order=1,mode='nearest'),np.abs(p[:,2])-th)
    q=np.array(pts);lo=q.min(0)-pad;hi=q.max(0)+pad;return mc(f,(lo[0],lo[1],-th*2.2),(hi[0],hi[1],th*2.2),step,col)
u=np.linspace(0,1,30);B=lambda P:[tuple((1-v)**3*A_(*P[0])+3*(1-v)**2*v*A_(*P[1])+3*(1-v)*v*v*A_(*P[2])+v**3*A_(*P[3])) for v in u]
FIN=B([(1.02,0),(.85,.95),(.25,1.95),(-.55,2.22)])+B([(-.55,2.22),(-.18,1.55),(-.42,.65),(-.72,0)])[1:]
def finc(V,N):
    fr=N[:,2:3]>.5;g=np.where((V[:,1:2]>.0)&(np.sin(V[:,1:2]*3.3+V[:,0:1]*2)>.80),A_(104,124,158),A_(84,102,138));k=np.where(np.sin(V[:,0:1]*46)>.75,A_(190,138,86),A_(214,164,108));return np.where(fr,g,k)
M['fin']=pic(FIN,2.2,.030,finc,n=520,sc=170.)
# --- octopus: origin at the middle of the head
CO=A_(255,104,92);CL=A_(255,186,160)
M['ohead']=mc(lambda p:smin(ell(p,(0,.10,0),(.42,.43,.38)),ell(p,(0,-.24,.0),(.32,.17,.29)),.10),(-.48,-.48,-.44),(.48,.60,.44),.0125,lambda V,N:np.where((np.minimum.reduce([np.hypot(V[:,0]-a,V[:,1]-b)/c for a,b,c in((.20,.40,.07),(-.12,.44,.05),(-.28,.28,.05),(.06,.32,.035))])<1)[:,None]&(V[:,2:3]>0),A_(226,66,74),CO))
def ringc(V,N): a=np.arctan2(V[:,0],V[:,2]);return np.where((np.sin(a*4+.6)>0)[:,None],A_(255,255,255),A_(60,190,232))
M['ring']=torus(.40,.115,1.,ringc,.0135)
M['band']=mc(lambda p:np.sqrt((np.sqrt(p[:,0]**2+p[:,2]**2)-.085)**2+(np.maximum(np.abs(p[:,1])-.075,0))**2)-.062,(-.17,-.16,-.17),(.17,.16,.17),.0085,lambda V,N:np.where((np.abs(V[:,1:2])<.030),A_(255,255,255),A_(255,214,50)))
def tubemesh(P,r,col,seg=16):
    P=np.asarray(P,float);n=len(P);r=np.broadcast_to(np.asarray(r,float),(n,));t=norm(np.gradient(P,axis=0));u=np.zeros_like(P);v0=np.array([0,0,1.])
    for i in range(n): v0=v0-t[i]*(v0@t[i]);v0=v0/(np.linalg.norm(v0)+1e-9);u[i]=v0
    w=np.cross(t,u);a=np.linspace(0,2*np.pi,seg,endpoint=False);N=np.cos(a)[None,:,None]*u[:,None]+np.sin(a)[None,:,None]*w[:,None];V=P[:,None]+N*r[:,None,None]
    K=np.tile(np.array(col,float),(n*seg,1));V=V.reshape(-1,3);N=N.reshape(-1,3);i=np.arange(n-1)[:,None]*seg;j=np.arange(seg)[None];k=(j+1)%seg
    a0=(i+j).ravel();a1=(i+k).ravel();T=np.concatenate([np.stack([a0,a1,a1+seg],1),np.stack([a0,a1+seg,a0+seg],1)])
    b=len(V);V=np.concatenate([V,P[:1],P[-1:]]);N=np.concatenate([N,-t[:1],t[-1:]]);K=np.concatenate([K,K[:2]]);jj=np.arange(seg);kk=(jj+1)%seg
    T=np.concatenate([T,np.stack([np.full(seg,b),kk,jj],1),np.stack([np.full(seg,b+1),(n-1)*seg+jj,(n-1)*seg+kk],1)]);return np.concatenate([V,N,N,K],1).astype(np.float32),T.astype(np.int32)
NT=12
for i in range(NT): M['tube%d'%i]=tubemesh([[0,0,0],[0,1,0]],1,W_)
# --- the ice, which is a head
ICE=A_(176,222,244);ICD=A_(132,190,228);SNOW=A_(255,255,255)
g=np.random.default_rng(6);FD=norm(g.standard_normal((46,3)))
def facet(m,k=.62):     # flat patches of light, so that it reads as ice
    v,t=m;v=v.copy();n=v[:,3:6];i=np.argmax(n@FD.T,1);v[:,3:6]=norm(n*(1-k)+FD[i]*k);c=1-.10*((i*7)%5)/4;s=(n[:,1]>.62)&(v[:,1]>.10);v[:,9:12]*=np.where(s,1,c)[:,None];return v,t
def bump_(p,a,f): return a*(np.sin(p[:,0]*f+1.3*np.sin(p[:,1]*f*.7))*np.sin(p[:,1]*f*.9+1+p[:,2]*f*.6))
def head(p):
    d=ell(p,(0,-6.25,-2.55),(6.1,6.1,3.25));d=smin(d,ell(p,(-3.4,-3.6,-2.6),(1.7,2.2,1.5)),.6);d=smin(d,ell(p,(3.7,-3.2,-2.7),(1.6,2.3,1.5)),.6)
    d=smin(d,ell(p,(0,-9.3,-1.9),(4.9,2.9,3.0)),.8);return d+bump_(p,.11,2.1)
ym=lambda x:-8.35+.055*x*x-.10*np.sin(x*2.1)
def icec(V,N): c=np.where((np.sin(V[:,1]*1.7+V[:,0]*.5+.8*np.sin(V[:,0]*.9))>.55)[:,None],ICD,ICE);d=np.clip(-V[:,1:2]/13,0,1);return c*(1-.28*d)+A_(70,120,196)*.28*d
def icem(V,N): c=icec(V,N);return np.where((np.abs(V[:,1]-ym(V[:,0]))<.055)[:,None],A_(84,132,184),c)
LO,HI=(-6.8,-12.9,-6.2),(6.8,.4,1.6)
M['gup']=facet(mc(lambda p:np.maximum(head(p),(ym(p[:,0])-p[:,1])*.9),LO,HI,.085,icec))
M['gjaw']=facet(mc(lambda p:np.maximum(head(p),(p[:,1]-ym(p[:,0]))*.9),LO,HI,.085,icec))
M['gthroat']=mc(lambda p:np.maximum(head(p)+.42,np.abs(p[:,1]+8.9)-2.6),(-6,-12,-5.6),(6,-6,1.2),.14,(92,22,66))
def floe(p):
    dp=np.clip(-p[:,1],0,3);r=np.sqrt((p[:,0]/1.02)**2+((p[:,2]+1.45*dp+.10)/.62)**2);w=1+.55*dp**1.1+.045*np.sin(np.arctan2(p[:,2]+.10,p[:,0])*5)*np.clip(1-3*dp,0,1);return smin(np.maximum((r-w)*.62,p[:,1]-.30),9+0*r,.02)+bump_(p,.022,5)
def floec(V,N): t=np.clip((N[:,1:2]-.55)/.1,0,1)*(V[:,1:2]>.12);u=np.clip((V[:,1:2]-.10-.05*np.sin(V[:,0:1]*7))/.02,0,1);t=np.maximum(t,u);return icec(V,N)*(1-t)+SNOW*t
M['floe']=facet(mc(lambda p:np.maximum(floe(p),-(p[:,1]+1.5)),(-2.6,-1.6,-3.9),(2.6,.45,1.2),.034,floec),.35)
def hemi(C):  # half a sphere, pole up: an eyelid
    th=np.linspace(np.pi/2+.10,np.pi,20);v,t=lathe([(max(np.sin(x),1e-4),-np.cos(x)) for x in th],48,C);n=norm(v[:,:3]);v=v.copy();v[:,3:6]=n;v[:,6:9]=n;return v,t
M['lid']=facet(hemi(ICE),.35)
def cone(a,b,r,C,n=9):
    a=np.array(a,float);b=np.array(b,float);d=norm(b-a);L=np.linalg.norm(b-a);v,t=lathe([(r,0),(r*.66,L*.45),(r*.06,L)],n,C);u=norm(np.cross(d,[.3,.2,.9]));w=np.cross(u,d);R=np.stack([u,d,w],1);v=v.copy();v[:,:3]=v[:,:3]@R.T+a
    for k in(3,6): v[:,k:k+3]=v[:,k:k+3]@R.T
    return v,t
def zf(x,y):  # front of the head at x,y
    z=np.linspace(1.6,-4,400);d=head(np.stack([np.full(400,x),np.full(400,y),z],1));i=np.argmax(d<0);return z[i]
g=np.random.default_rng(3);TC=(246,252,255)
M['gtu']=join(*[cone((x,ym(x)+.35,zf(x,ym(x))-.50),(x*.985,ym(x)-L,zf(x,ym(x))-.42),.34,TC) for x,L in zip(np.linspace(-4.3,4.3,15),g.uniform(.75,1.7,15))])
M['gtl']=join(*[cone((x,ym(x)-.35,zf(x,ym(x))-.58),(x*.985,ym(x)+L,zf(x,ym(x))-.52),.30,TC) for x,L in zip(np.linspace(-3.95,3.95,14),g.uniform(.6,1.25,14))])
M['gtong']=mc(lambda p:ell(p,(0,-10.1,-1.6),(2.5,.75,2.2)),(-2.8,-11,-4),(2.8,-9.1,.8),.09,(240,110,140))
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<256
if __name__=='__main__':
    for k,(v,t) in M.items(): print(k,len(v),len(t),end=' | ')
