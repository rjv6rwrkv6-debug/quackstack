"""Models for this film: the little fish, the worm, the anglerfish, the sock monster, the octopus. All built from formulas.
Everything faces +z. tube() makes a smooth arm along any curve and is rebuilt for every frame."""
import os,sys,glob,math,numpy as np,ctypes as ct
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
from meshes import M,ID,ell,cap,smin,mc,join,move,box,lathe,sphere,norm,flat,rotx,roty,rotz,MOUTH
FONT=(glob.glob('/usr/share/fonts/**/ArchivoBlack-Regular.ttf',recursive=True)+['/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'])[0]
for k in list(M):
    if k!='ball': del M[k]
W_=np.array([255,255,255.]);A=lambda *c:np.array(c,float)
st=lambda a,b,x:(lambda u:u*u*(3-2*u))(np.clip((x-a)/(b-a),0,1))[:,None]
mixc=lambda a,b,t:a*(1-t)+b*t
M['tooth']=lathe([(.001,0),(.30,0),(.27,.25),(.19,.55),(.09,.85),(.015,1.)],14,A(255,250,232))
def torus(R,r,C,n=.02): return mc(lambda p:np.sqrt((np.sqrt(p[:,0]**2+p[:,1]**2)-R)**2+p[:,2]**2)-r,(-R-r-.05,-R-r-.05,-r-.05),(R+r+.05,R+r+.05,r+.05),n,C)
M['ring']=torus(1,.17,W_,.035)
M['disc']=sphere((0,0,0),1,MOUTH*.62,40,24)
M['tong']=sphere((0,0,0),1,(255,120,140),30,20)
M['lid']=mc(lambda p:np.maximum(ell(p,(0,0,0),(1.06,1.06,1.06)),-p[:,1]),(-1.2,-.1,-1.2),(1.2,1.2,1.2),.07,W_)
# --- the little fish (length about 1)
FO=A(255,170,34);FC=A(255,236,170);FP=A(255,74,128)
def fish(p): return smin(ell(p,(0,0,0),(.385,.40,.45)),ell(p,(0,-.10,.20),(.27,.25,.27)),.12)
def fishc(V,N):
    c=mixc(FO,FC,st(.05,.13,-V[:,1]-.10*V[:,2]-.06)); s=np.zeros(len(V))
    for x,y,z,r in((.33,.18,-.12,.055),(.35,.04,-.22,.040),(.27,.28,-.02,.040),(-.33,.18,-.12,.055),(-.35,.04,-.22,.040),(-.27,.28,-.02,.04)): s=np.maximum(s,np.clip((r-np.linalg.norm(V-A(x,y,z),axis=1))/.012+.5,0,1))
    return mixc(c,A(255,126,30),s[:,None])
M['fish']=mc(fish,(-.5,-.5,-.55),(.5,.5,.6),.0135,fishc)
def fan(p,th=.026):   # a fin in the yz plane, root at the origin, spreading to -z
    d=smin(cap(p,(0,0,0),(0,.20,-.27),.055,.085),cap(p,(0,0,0),(0,-.20,-.27),.055,.085),.05);d=smin(d,cap(p,(0,0,0),(0,0,-.20),.06,.09),.05);return np.maximum(d,np.abs(p[:,0])-th)
M['tail']=mc(lambda p:fan(p)-.010,(-.08,-.36,-.42),(.08,.36,.12),.011,lambda V,N:mixc(FP,A(255,140,170),st(.18,.24,np.linalg.norm(V,axis=1))),2.5)
M['dors']=mc(lambda p:np.maximum(smin(smin(cap(p,(0,0,.12),(0,.17,.02),.07,.055),cap(p,(0,0,0),(0,.21,-.12),.07,.055),.03),cap(p,(0,0,-.1),(0,.13,-.24),.07,.05),.03),np.abs(p[:,0])-.024)-.010,(-.08,-.12,-.36),(.08,.32,.26),.011,FP,2.5)
M['pfin']=mc(lambda p:np.maximum(smin(smin(cap(p,(0,0,0),(0,.05,-.20),.05,.045),cap(p,(0,0,0),(0,-.03,-.22),.05,.045),.02),cap(p,(0,0,0),(0,-.11,-.18),.05,.045),.02),np.abs(p[:,0])-.020)-.010,(-.08,-.2,-.31),(.08,.14,.10),.010,FP,2.5)
# --- shells: two half bowls that make a mouth. hinge at the origin, front at +z
def shell(r,c,sg,th,step,col,mth,lip=None):
    r=np.array(r,float);c=np.array(c,float)
    f=lambda p:np.maximum(np.maximum(ell(p,c,r),-ell(p,c,r*th)),-sg*p[:,1])
    def k(V,N):
        inn=ell(V,c,r)<-(1-th)*r.min()*.55;b=col(V,N) if callable(col) else np.tile(np.array(col,float),(len(V),1));rim=(np.abs(V[:,1])<step*.6)
        b=b.copy();b[inn]=mth;return b
    return mc(f,c-r-.1,c+r+.1,step,k)
AN=A(58,74,150);AB=A(120,140,214)
def angc(V,N):
    s=np.zeros(len(V));g=np.random.default_rng(3)
    for i in range(26): q=norm(g.standard_normal(3))*A(1,.86,1)+A(0,0,.55);s=np.maximum(s,np.clip((g.uniform(.05,.12)-np.linalg.norm(V-q,axis=1))/.02+.5,0,1))
    return mixc(mixc(AN,AB,st(.25,.75,-V[:,1])),A(84,104,196),s[:,None])
M['aup']=shell((1,.80,1),(0,0,.75),1,.80,.036,angc,MOUTH*.8)
M['alo']=shell((1.05,.66,1.10),(0,0,.78),-1,.80,.036,angc,MOUTH*.8)
M['abod']=mc(lambda p:smin(ell(p,(0,.02,-.15),(.86,.72,.85)),cap(p,(0,0,-.8),(0,.1,-1.5),.40,.16),.2),(-1,-.9,-1.8),(1,.9,.8),.04,lambda V,N:np.where(V[:,2:3]>.12,MOUTH*.30,angc(V,N)))
M['afin']=mc(lambda p:np.maximum(smin(smin(cap(p,(0,0,0),(.62,.34,-.05),.16,.10),cap(p,(0,0,0),(.75,.02,-.05),.16,.10),.05),cap(p,(0,0,0),(.60,-.30,-.05),.16,.10),.05),np.abs(p[:,2]+.02)-.05)-.02,(-.25,-.5,-.2),(.95,.55,.16),.028,A(92,112,206))
M['brow']=mc(lambda p:cap(p,(-1,0,0),(1,0,0),.22,.30),(-1.4,-.4,-.4),(1.5,.4,.4),.06,W_)
# --- the sock monster: felt, yarn, buttons
GR=A(66,190,96);GD=A(44,150,84)
def felt(V,N):
    a=np.arctan2(V[:,0],V[:,2]-1.0);s=np.zeros(len(V))
    for x,y,z,r in((.75,.45,1.2,.16),(-.55,.62,.8,.13),(-.86,.25,1.35,.11),(.35,.74,.7,.12),(.62,-.45,1.5,.14),(-.75,-.38,1.3,.12),(-.2,-.62,1.5,.10),(.9,-.2,.9,.12)): s=np.maximum(s,np.clip((r-np.linalg.norm(V-A(x,y,z),axis=1))/.02+.5,0,1))
    return mixc(np.tile(GR,(len(V),1)),A(250,206,70),s[:,None])
M['pup']=shell((1,.80,1.1),(0,0,1.),1,.86,.034,felt,A(214,52,74))
M['plo']=shell((1,.62,1.1),(0,0,1.),-1,.84,.034,felt,A(214,52,74))
M['ptoo']=mc(lambda p:np.maximum(np.maximum(np.abs(p[:,0])*2.0+p[:,1]-1.,-p[:,1])*.45,np.abs(p[:,2])-.10)-.05,(-.7,-.15,-.25),(.7,1.2,.25),.045,A(255,253,244),2)
def button():
    d=lathe([(.001,-.10),(1.,-.10),(1.,.08),(.95,.19),(.80,.19),(.70,.10),(.001,.10)],40,W_)
    h=join(*[sphere((x*.26,.10,z*.26),(.13,.03,.13),(40,24,60),14,8) for x in(-1,1) for z in(-1,1)]);t=[move(box((0,.15,0),(.10,.07,.76),(255,240,120)),ry=a) for a in(math.pi/4,-math.pi/4)];return d,join(h,*t)
M['but'],M['buth']=button()
M['cuff']=lathe([(.001,-.2),(.62,-.2),(.70,-.12),(.62,-.04),(.70,.04),(.62,.12),(.70,.20),(.60,.28),(.001,.28)],30,A(255,206,70))
M['pball']=sphere((0,0,0),1,GR,30,20)
M['dash']=box((0,0,0),(1,.30,.30),(30,92,60))
# --- the octopus
OC=A(206,92,226);OD=A(160,60,196);OL=A(255,176,236)
def octo(p):
    d=smin(ell(p,(0,.28,0),(1.,1.02,.80)),ell(p,(0,-.45,.05),(.86,.55,.72)),.25);return smin(d,ell(p,(0,-.80,0),(.95,.30,.80)),.2)
def octc(V,N):
    s=np.zeros(len(V))
    for x,y,r in((-.55,1.0,.13),(.35,1.12,.16),(.72,.86,.09),(-.10,1.20,.07),(-.80,.70,.08),(.60,1.08,.05)): s=np.maximum(s,np.where(V[:,2]>-.2,np.clip((r-np.hypot(V[:,0]-x,V[:,1]-y))/.02+.5,0,1),0))
    return mixc(np.tile(OC,(len(V),1)),OD,s[:,None])
M['octo']=mc(octo,(-1.2,-1.3,-1.),(1.2,1.5,1.),.034,octc)
M['shak']=join(lathe([(.001,0),(.42,0),(.46,.08),(.36,1.0),(.001,1.0)],24,A(236,248,255)),lathe([(.40,.98),(.44,1.02),(.42,1.25),(.26,1.42),(.001,1.46)],24,A(255,92,88)))
M['cone']=lathe([(1,0),(.001,1.)],20,W_)
NT=40
def tubemesh(P,r,col,seg=16,col2=None):
    """P: n points, r: n radii. Colour col, or col2 on the under side."""
    P=np.asarray(P,float);n=len(P);r=np.broadcast_to(np.asarray(r,float),(n,));t=norm(np.gradient(P,axis=0));u=np.zeros_like(P);v0=np.array([0,0,1.])
    for i in range(n):
        v0=v0-t[i]*(v0@t[i]);v0=v0/(np.linalg.norm(v0)+1e-9);u[i]=v0
    w=np.cross(t,u);a=np.linspace(0,2*np.pi,seg,endpoint=False);N=np.cos(a)[None,:,None]*u[:,None]+np.sin(a)[None,:,None]*w[:,None];V=P[:,None]+N*r[:,None,None]
    K=np.tile(np.array(col,float),(n*seg,1))
    V=V.reshape(-1,3);N=N.reshape(-1,3);i=np.arange(n-1)[:,None]*seg;j=np.arange(seg)[None];k=(j+1)%seg
    a0=(i+j).ravel();a1=(i+k).ravel();T=np.concatenate([np.stack([a0,a1,a1+seg],1),np.stack([a0,a1+seg,a0+seg],1)])
    b=len(V);V=np.concatenate([V,P[:1],P[-1:]]);N=np.concatenate([N,-t[:1],t[-1:]]);K=np.concatenate([K,K[:2]]);jj=np.arange(seg);kk=(jj+1)%seg
    T=np.concatenate([T,np.stack([np.full(seg,b),kk,jj],1),np.stack([np.full(seg,b+1),(n-1)*seg+jj,(n-1)*seg+kk],1)])
    return np.concatenate([V,N,N,K],1).astype(np.float32),T.astype(np.int32)
for i in range(NT): M['tube%d'%i]=tubemesh([[0,0,0],[0,1,0]],1,W_)
def spline(K,n):
    K=[np.asarray(k,float) for k in K];m=len(K)-1;o=[]
    for x in np.linspace(0,m,n):
        i=min(m-1,int(x));w=x-i;a=K[i-1] if i else 2*K[0]-K[1];b=K[i];c=K[i+1];d=K[i+2] if i+2<=m else 2*K[m]-K[m-1]
        o.append(.5*((2*b)+(c-a)*w+(2*a-5*b+4*c-d)*w*w+(3*b-a-3*c+d)*w**3))
    return np.array(o)
def lip(rx,rz,cz,r,col): x=np.linspace(-pi_,pi_,73);return tubemesh(np.stack([rx*np.sin(x),0*x,cz+rz*np.cos(x)],1),r,col,12)
pi_=math.pi
M['lau']=lip(.90,.90,.75,.105,AN);M['lal']=lip(.945,.99,.78,.112,AN);M['lpu']=lip(.93,1.02,1.,.085,GR);M['lpl']=lip(.92,1.01,1.,.092,GR)
ID.clear();ID.update({k:i for i,k in enumerate(M)})
