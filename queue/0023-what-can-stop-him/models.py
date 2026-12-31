"""Models for this film: a red rhino in a hurry, a flamingo, an octopus burglar, a big green beast and its baby, a tortoise. All built from formulas, feet at y=0, facing +z."""
import os,sys,glob,math,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
from meshes import M,ID,ell,cap,smin,mc,join,move,box,lathe,sphere,norm,rotx,roty,rotz
FONT=(glob.glob('/usr/share/fonts/**/ArchivoBlack-Regular.ttf',recursive=True)+['/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'])[0]
W_=np.array([255,255,255.]);A=lambda *c:np.array(c,float);pi=math.pi
st=lambda a,b,x:(lambda u:u*u*(3-2*u))(np.clip((x-a)/(b-a),0,1))
mixc=lambda a,b,t:a*(1-np.reshape(t,(-1,1)))+b*np.reshape(t,(-1,1))
def surf(f,V,z0):   # the z at which a line along z leaves the body
    V=np.asarray(V,float);lo=np.zeros(len(V));hi=np.full(len(V),float(z0))
    for _ in range(26): m=(lo+hi)/2;q=f(np.c_[V,m])<0;lo=np.where(q,m,lo);hi=np.where(q,hi,m)
    return lo
def decal(f,cy,curve,col,z0,off=.008,nr=36,na=140,ink=(52,14,40),edge=.86):
    a=np.linspace(0,2*pi,na,endpoint=False);C=np.array([curve(x) for x in a]);V=[];K=[]
    for r in np.linspace(0,1,nr):
        for i in range(na): x,y=C[i]*r;V.append((x,cy+y));K.append(ink if r>edge else col(x,y))
    V=np.array(V);P=np.c_[V,surf(f,V,z0)+off];T=[]
    for i in range(nr-1):
        for j in range(na): a0=i*na+j;a1=i*na+(j+1)%na;T+=[[a0,a0+na,a1+na],[a0,a1+na,a1]]
    N=np.tile(A(0,0,1),(len(P),1));return np.concatenate([P,N,N,np.array(K,float)],1).astype(np.float32),np.array(T,np.int32)
DK=(110,18,44);TG=(255,120,138);TT=(255,252,240)
def teeth(w,h,n):   # clenched teeth, a rounded box
    c=lambda a:(w*np.sign(math.cos(a))*abs(math.cos(a))**.6,h*np.sign(math.sin(a))*abs(math.sin(a))**.7)
    def k(x,y): g=abs(((x/w*n+.5)%1)-.5);return (70,24,52) if g<.055 or abs(y+.012*math.sin(x/w*9))<h*.10 else TT
    return c,k
def hole(w,h,tongue=.35):
    return (lambda a:(w*math.cos(a)*(1-.10*math.sin(a)),h*math.sin(a))),(lambda x,y:TG if (x/w/.75)**2+((y+h)/h/(.35+tongue))**2<1 else DK)
def smile(w,h): return (lambda a:(w*math.cos(a),h*math.sin(a)*.55-h*.9*(1-math.cos(a)**2)+h*.4)),(lambda x,y:(60,18,44))
def tubemesh(P,r,col,seg=16):
    P=np.asarray(P,float);n=len(P);r=np.broadcast_to(np.asarray(r,float),(n,));t=norm(np.gradient(P,axis=0));u=np.zeros_like(P);v0=np.array([.03,.4,.9])
    for i in range(n): v0=v0-t[i]*(v0@t[i]);v0=v0/(np.linalg.norm(v0)+1e-9);u[i]=v0
    w=np.cross(t,u);a=np.linspace(0,2*np.pi,seg,endpoint=False);N=np.cos(a)[None,:,None]*u[:,None]+np.sin(a)[None,:,None]*w[:,None];V=(P[:,None]+N*r[:,None,None]).reshape(-1,3);N=N.reshape(-1,3);col=np.array(col,float);K=np.repeat(col,seg,0) if col.ndim==2 else np.tile(col,(n*seg,1))
    i=np.arange(n-1)[:,None]*seg;j=np.arange(seg)[None];k=(j+1)%seg;a0=(i+j).ravel();a1=(i+k).ravel();T=np.concatenate([np.stack([a0,a1,a1+seg],1),np.stack([a0,a1+seg,a0+seg],1)])
    b=len(V);V=np.concatenate([V,P[:1],P[-1:]]);N=np.concatenate([N,-t[:1],t[-1:]]);K=np.concatenate([K,K[:1],K[-1:]]);jj=np.arange(seg);kk=(jj+1)%seg
    T=np.concatenate([T,np.stack([np.full(seg,b),kk,jj],1),np.stack([np.full(seg,b+1),(n-1)*seg+jj,(n-1)*seg+kk],1)]);return np.concatenate([V,N,N,K],1).astype(np.float32),T.astype(np.int32)
def cone(a,b,r,C=(255,253,240),n=12):
    a=A(*a);b=A(*b);d=norm(b-a);L=np.linalg.norm(b-a);v,t=lathe([(r,0),(r*.88,L*.3),(r*.58,L*.65),(r*.05,L)],n,C);u=norm(np.cross(d,[.3,.2,.9]));w=np.cross(u,d);R=np.stack([u,d,w],1);v=v.copy();v[:,:3]=v[:,:3]@R.T+a
    for k in(3,6): v[:,k:k+3]=v[:,k:k+3]@R.T
    return v,t
for k in list(M):
    if k not in('ball','puff'): del M[k]
M['blob']=sphere((0,0,0),1,W_,40,26)
M['lid']=mc(lambda p:np.maximum(np.linalg.norm(p,axis=1)-1.06,-p[:,1]),(-1.2,-.1,-1.2),(1.2,1.2,1.2),.07,W_)
M['box']=box((0,0,0),(1,1,1),W_)
# ---- the rhino. Painted almost white, so his colour (red: he cannot hold it any more, blue: relief) is set per frame
RP=A(255,255,255);RL=A(255,255,255);RD=A(214,196,206)
def rbody(p):
    d=smin(ell(p,(0,1.32,-.72),(.86,.80,1.02)),ell(p,(0,1.50,.22),(.80,.80,.72)),.35);return smin(d,ell(p,(0,1.62,.80),(.58,.60,.55)),.25)
def rbcol(V,N):
    C=np.tile(RP,(len(V),1));z=V[:,2]   # the folds of his armour
    for c,k in((-.12,.22),(-1.02,.18)): C=mixc(C,A(190,160,176),st(.045,.02,np.abs(z-c-k*np.sin((V[:,1]-1.2)*1.6)))*(V[:,1]>.75))
    return mixc(C,A(255,232,226),st(-.55,-.8,N[:,1]))
M['rbody']=mc(rbody,(-1.,.35,-1.95),(1.,2.5,1.55),.042,rbcol)
def rhead(p):
    d=smin(ell(p,(0,.10,-.05),(.62,.60,.62)),ell(p,(0,-.20,.62),(.50,.42,.56)),.22);d=smin(d,ell(p,(0,-.36,.98),(.43,.30,.28)),.14)
    for g in(-1,1): d=smin(d,-ell(p,(g*.24,-.12,1.14),(.09,.08,.14)),-.0) if 0 else np.maximum(d,-ell(p,(g*.27,-.10,1.12),(.085,.075,.16)))
    return d
M['rhead']=mc(rhead,(-.8,-.85,-.8),(.8,.85,1.45),.030,lambda V,N:mixc(mixc(np.tile(RP,(len(V),1)),A(255,226,222),st(-.30,-.42,V[:,1])),A(96,40,60),sum(st(1.12,.98,np.linalg.norm((V-A(q*.27,-.10,1.12))/A(.085,.075,.16),axis=1)) for q in(-1,1))))
def horn(L,r,bend,n=26,c0=(255,206,120),c1=(255,250,226)):
    u=np.linspace(0,1,n);P=np.c_[u*0,L*u,-bend*u*u];K=mixc(np.tile(A(*c0),(n,1)),A(*c1),st(0,.55,u));K=np.where((np.sin(u*30)>.86)[:,None]*(u<.6)[:,None],K*.86,K);return tubemesh(P,r*(1-u**1.25)+.012,K,20)
M['horn']=horn(1.10,.25,.34);M['horn2']=horn(.46,.17,.12)
M['rear']=mc(lambda p:np.maximum(ell(p,(0,.24,0),(.17,.30,.10)),-ell(p,(0,.25,.10),(.11,.21,.08))),(-.25,-.1,-.15),(.25,.6,.15),.018,lambda V,N:mixc(np.tile(RP,(len(V),1)),A(255,170,180),st(1.15,1.,np.linalg.norm((V-A(0,.25,.10))/A(.11,.21,.08),axis=1))))
M['rfoot']=join(mc(lambda p:np.maximum(ell(p,(0,.16,0),(.31,.26,.32)),-p[:,1]),(-.4,-.05,-.4),(.4,.5,.4),.026,RP),*[sphere((x,.10,.27-abs(x)*.42),(.105,.10,.09),(255,236,200),14,10) for x in(-.19,0,.19)])
RY=-.47
M['rteeth']=decal(rhead,RY,*teeth(.37,.135,4),1.6,.01,edge=.84);M['rscr']=decal(rhead,RY,*hole(.33,.19,.3),1.6,.01);M['ro']=decal(rhead,RY,*hole(.10,.09),1.6,.01);M['rsm']=decal(rhead,RY+.03,*smile(.32,.11),1.6,.01,nr=20)
def wavy():
    c,k=teeth(.36,.075,5);return (lambda a:(c(a)[0],c(a)[1]+.035*math.sin(c(a)[0]*24))),(lambda x,y:(70,24,52) if abs(((x/.36*5+.5)%1)-.5)<.06 else TT)
M['rwav']=decal(rhead,RY,*wavy(),1.6,.01,edge=.78)
# the cardboard tube of an empty toilet roll, axis y, and a full roll
M['roll']=lathe([(.265,-.36),(.30,-.36),(.30,.36),(.265,.36),(.265,-.36)],36,lambda p:(196,142,92) if p[0]>.28 else (150,100,62))
M['full']=lathe([(.24,-.36),(.60,-.36),(.62,-.32),(.62,.32),(.60,.36),(.24,.36),(.24,-.36)],40,(255,255,255))
# ---- the flamingo
FP=A(255,96,160);FL_=A(255,150,196)
M['fbody']=mc(lambda p:smin(ell(p,(0,0,0),(.42,.40,.62)),cap(p,(0,.05,-.45),(0,.22,-.92),.26,.05),.15),(-.55,-.5,-1.1),(.55,.5,.75),.03,lambda V,N:mixc(np.tile(FP,(len(V),1)),A(255,60,130),(np.sin(V[:,2]*16+V[:,1]*5)>.55)*(np.abs(V[:,0])>.25)*(V[:,2]<.25)*(V[:,1]>-.2)))
def fhead(p): return smin(ell(p,(0,0,0),(.24,.23,.27)),smin(cap(p,(0,-.04,.20),(0,-.10,.44),.13,.10),cap(p,(0,-.10,.44),(0,-.32,.52),.10,.035),.05),.05)
M['fhead']=mc(fhead,(-.35,-.45,-.35),(.35,.35,.75),.018,lambda V,N:mixc(mixc(np.tile(FP,(len(V),1)),A(255,240,236),st(.24,.27,V[:,2])),A(40,24,46),st(.44,.46,V[:,2]-V[:,1]*.25)))
M['ffoot']=mc(lambda p:np.minimum.reduce([cap(p,(0,.05,0),(x,.04,.26),.05,.045) for x in(-.15,0,.15)]),(-.3,-.05,-.12),(.3,.2,.4),.018,FP)
# ---- the octopus with the mask
OC=A(150,84,232);OL=A(206,160,255)
def ohead(p): return smin(ell(p,(0,.62,-.12),(.74,.78,.70)),ell(p,(0,0,0),(.58,.44,.54)),.25)
def ocol(V,N):
    C=np.tile(OC,(len(V),1));g=np.random.default_rng(4)
    for _ in range(13): a=g.uniform(0,2*pi);y=g.uniform(.55,1.25);C=mixc(C,OL,st(.12,.09,np.linalg.norm(V-A(math.cos(a)*.68*math.cos((y-.6)*1.2),y,-.12+math.sin(a)*.66*math.cos((y-.6)*1.2)),axis=1)))
    return mixc(C,A(34,22,44),(np.abs(V[:,1]-.13+.05*np.abs(V[:,0]))<.17)*1.)
M['ohead']=mc(ohead,(-.95,-.6,-1.),(.95,1.55,.8),.034,ocol)
M['oo']=decal(ohead,-.24,*hole(.10,.09),1.2,.012);M['osm']=decal(ohead,-.22,*smile(.22,.09),1.2,.012,nr=20)
M['bar']=(lambda v:(v[0],v[1]))(join(box((0,0,0),(1,1,1),(255,208,64))));v,t=M['bar'];v=v.copy();q=v[:,1]>0;v[q,0]*=.74;v[q,2]*=.84;M['bar']=(v,t)
# ---- the beast, about 5.2 high, mouth open or shut. The baby is the same model, small and asleep
GR=A(112,214,60);GL=A(214,250,130);GD=A(52,146,60)
def bsd(o):
    def f(p):
        d=smin(ell(p,(0,1.75,0),(1.55,1.60,1.25)),ell(p,(0,3.55,.10),(1.42,1.35,1.18)),.6)
        for g in(-1,1): d=smin(d,ell(p,(g*.62,4.62,.45),(.50,.50,.46)),.18)
        if o: d=-smin(-d,ell(p,(0,3.15,1.35),(1.02,.92,1.05)),.08)
        return d
    return f
def bcol(o):
    def c(V,N):
        C=mixc(np.tile(GR,(len(V),1)),GL,st(1.02,.92,np.hypot(V[:,0]/1.05,(V[:,1]-1.55)/1.15))*(V[:,2]>0));C=mixc(C,GD,(V[:,2]<.25)*(np.sin(V[:,1]*7+np.abs(V[:,0])*2.2)>.55)*(V[:,1]>.8))
        if o: g=ell(V,(0,3.15,1.35),(1.02,.92,1.05));C=mixc(C,mixc(np.tile(A(214,34,84),(len(V),1)),A(58,4,40),st(1.0,.45,V[:,2])),st(.05,.02,g))
        return C
    return c
for o in(0,1): M['beast%d'%o]=mc(bsd(o),(-1.8,.05,-1.5),(1.8,5.4,1.6),.06,bcol(o))
bz=lambda x,y,o=1:float(surf(bsd(o),[(x,y)],2.5)[0])
q=[]
for g in(-1,1):
    for x,l,r in((.70,.62,.15),(.42,.40,.12),(.14,.34,.11)): y=3.15+.92*math.sqrt(1-(x/1.02)**2);q.append(cone((g*x,y+.08,bz(g*x,y+.12)-.13),(g*x,y-l,bz(g*x,y+.12)-.02),r))
    for x,l,r in((.62,.50,.14),(.24,.34,.11)): y=3.15-.92*math.sqrt(1-(x/1.02)**2);q.append(cone((g*x,y-.08,bz(g*x,y-.12)-.13),(g*x,y+l,bz(g*x,y-.12)-.05),r))
M['bfang']=join(*q);M['btong']=mc(lambda p:ell(p,(0,0,0),(.55,.20,.75)),(-.7,-.3,-.9),(.7,.3,.9),.045,A(255,120,150))
M['bo']=decal(bsd(0),3.10,*hole(.34,.30),2.4,.02);M['bzz']=decal(bsd(0),3.05,*smile(.46,.16),2.4,.02,nr=20)
M['bhorn']=horn(.95,.24,-.25,c0=(255,170,60));M['bfoot']=mc(lambda p:np.maximum(np.minimum.reduce([smin(ell(p,(0,.22,0),(.55,.34,.55)),ell(p,(x,.18,.45),(.19,.20,.24)),.08) for x in(-.32,0,.32)]),-p[:,1]),(-.75,-.06,-.75),(.75,.7,.85),.05,GR)
M['bclaw']=join(sphere((0,0,0),(.42,.40,.36),GR,20,14),*[cone((x,.24,.10),(x*1.5,.72,.28),.12,(255,246,214),10) for x in(-.24,0,.24)])
# ---- the tortoise with a shower cap
def shell(p): return np.maximum(ell(p,(0,.16,0),(.42,.40,.52)),-(p[:,1]-.14))
def shc(V,N):
    a=np.arctan2(V[:,0],V[:,2]*.8);r=np.hypot(V[:,0]/.42,V[:,2]/.52);C=np.tile(A(190,110,50),(len(V),1));return mixc(C,A(116,58,34),np.clip((np.abs(r-.48)<.045)*1.+(np.abs(((a/(2*pi)*6)%1)-.5)<.035)*(r>.48)+(V[:,1]<.20),0,1))
M['shell']=mc(shell,(-.55,.05,-.65),(.55,.65,.65),.02,shc)
M['tskin']=sphere((0,.14,0),(.36,.10,.46),(180,214,110),24,12)
M['thead']=mc(lambda p:smin(ell(p,(0,0,0),(.17,.17,.18)),ell(p,(0,-.05,.12),(.13,.10,.12)),.05),(-.25,-.25,-.25),(.25,.25,.3),.014,A(180,214,110))
M['tcap']=join(sphere((0,.10,-.02),(.21,.15,.21),(110,220,255),24,14),*[sphere((math.cos(a)*.20,.03,-.02+math.sin(a)*.20),(.045,.04,.045),(255,255,255),10,8) for a in np.linspace(0,2*pi,16,endpoint=False)])
NT=90
for i in range(NT): M['tube%d'%i]=tubemesh([[0,0,0],[0,.5,0],[0,1,0]],1,W_)
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<250
if __name__=='__main__':
    for k,(v,t) in M.items():
        if k[:4]!='tube': print(k,len(v),len(t),end=' | ')
