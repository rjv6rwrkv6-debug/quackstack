"""Models for this film: the frog who thinks he can draw (2 high, feet on y=0, faces +z), and the two real cats outside the paper (kitten and mother share the meshes)."""
import os,sys,glob,math,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
from meshes import M,ID,ell,cap,smin,mc,join,move,lathe,sphere,norm,rotx,roty,rotz
W_=np.array([255,255,255.]);A=lambda *c:np.array(c,float);pi=math.pi
st=lambda a,b,x:(lambda u:u*u*(3-2*u))(np.clip((x-a)/(b-a),0,1))
mixc=lambda a,b,t:a*(1-np.reshape(t,(-1,1)))+b*np.reshape(t,(-1,1))
def surf(f,V,z0):
    V=np.asarray(V,float);lo=np.zeros(len(V));hi=np.full(len(V),float(z0))
    for _ in range(26): m=(lo+hi)/2;q=f(np.c_[V,m])<0;lo=np.where(q,m,lo);hi=np.where(q,hi,m)
    return lo
def decal(f,cy,curve,col,z0,off=.008,nr=30,na=120,ink=(40,20,40),edge=.86):
    a=np.linspace(0,2*pi,na,endpoint=False);C=np.array([curve(x) for x in a]);V=[];K=[]
    for r in np.linspace(0,1,nr):
        for i in range(na): x,y=C[i]*r;V.append((x,cy+y));K.append(ink if r>edge else col(x,y))
    V=np.array(V);P=np.c_[V,surf(f,V,z0)+off];T=[]
    for i in range(nr-1):
        for j in range(na): a0=i*na+j;a1=i*na+(j+1)%na;T+=[[a0,a0+na,a1+na],[a0,a1+na,a1]]
    N=np.tile(A(0,0,1),(len(P),1));return np.concatenate([P,N,N,np.array(K,float)],1).astype(np.float32),np.array(T,np.int32)
def tubemesh(P,r,col,seg=16):
    P=np.asarray(P,float);n=len(P);r=np.broadcast_to(np.asarray(r,float),(n,));t=norm(np.gradient(P,axis=0));u=np.zeros_like(P);v0=np.array([.03,.4,.9])
    for i in range(n): v0=v0-t[i]*(v0@t[i]);v0=v0/(np.linalg.norm(v0)+1e-9);u[i]=v0
    w=np.cross(t,u);a=np.linspace(0,2*np.pi,seg,endpoint=False);N=np.cos(a)[None,:,None]*u[:,None]+np.sin(a)[None,:,None]*w[:,None];V=(P[:,None]+N*r[:,None,None]).reshape(-1,3);N=N.reshape(-1,3);col=np.array(col,float);K=np.repeat(col,seg,0) if col.ndim==2 else np.tile(col,(n*seg,1))
    i=np.arange(n-1)[:,None]*seg;j=np.arange(seg)[None];k=(j+1)%seg;a0=(i+j).ravel();a1=(i+k).ravel();T=np.concatenate([np.stack([a0,a1,a1+seg],1),np.stack([a0,a1+seg,a0+seg],1)])
    b=len(V);V=np.concatenate([V,P[:1],P[-1:]]);N=np.concatenate([N,-t[:1],t[-1:]]);K=np.concatenate([K,K[:1],K[-1:]]);jj=np.arange(seg);kk=(jj+1)%seg
    T=np.concatenate([T,np.stack([np.full(seg,b),kk,jj],1),np.stack([np.full(seg,b+1),(n-1)*seg+jj,(n-1)*seg+kk],1)]);return np.concatenate([V,N,N,K],1).astype(np.float32),T.astype(np.int32)
def mline(f,cy,w,fy,rr=.024,z0=1.2,c=(40,20,40)):
    x=np.linspace(-w,w,40);y=cy+np.array([fy(a/w) for a in x]);P=np.c_[x,y,surf(f,np.c_[x,y],z0)+.006];return tubemesh(P,rr*np.clip(1.15-np.abs(np.linspace(-1,1,40))**6*.6,.3,1.2),c,10)
for k in list(M):
    if k!='ball': del M[k]
M['blob']=sphere((0,0,0),1,W_,40,26)
M['lid']=mc(lambda p:np.maximum(np.linalg.norm(p,axis=1)-1.06,-p[:,1]),(-1.2,-.1,-1.2),(1.2,1.2,1.2),.07,W_)
# ---------------- frog ----------------
FG=A(84,204,74);FL=A(206,244,140);FD=A(40,150,70)
def fbody(p): return smin(ell(p,(0,.60,0),(.46,.46,.40)),ell(p,(0,.92,0),(.34,.3,.30)),.12)
M['fbody']=mc(fbody,(-.6,.05,-.6),(.6,1.3,.6),.022,lambda V,N:mixc(np.tile(FG,(len(V),1)),FL,st(.40,.35,np.hypot(V[:,0]*1.0,(V[:,1]-.62)*.95))*(V[:,2]>0)))
def fhead(p): d=smin(ell(p,(0,1.28,.02),(.68,.43,.50)),ell(p,(0,1.14,.06),(.62,.30,.48)),.10);return np.minimum(d,9) if 0 else smin(d,np.minimum(ell(p,(.34,1.66,.10),(.27,.27,.25)),ell(p,(-.34,1.66,.10),(.27,.27,.25))),.07)
def fhc(V,N):
    C=mixc(np.tile(FG,(len(V),1)),FL,st(1.06,.96,V[:,1]-.10*np.abs(V[:,0]))*(V[:,2]>-.1));g=np.sin(V[:,0]*13+1)*np.sin(V[:,1]*11)*np.sin(V[:,2]*12+2);return mixc(C,FD,st(.50,.58,g)*(V[:,2]<.15)*(V[:,1]>1.1))
M['fhead']=mc(fhead,(-.9,.7,-.7),(.9,2.05,.75),.021,fhc)
def oval(w,h,tc=(255,96,120)): return (lambda a:(w*math.cos(a),h*math.sin(a))),(lambda x,y:tc if (x/(w*.62))**2+((y+h*.75)/(h*.62))**2<1 else (110,14,40))
def grin(w,h): return (lambda a:(w*math.cos(a),(h*math.sin(a) if math.sin(a)<0 else h*.10*math.sin(a))+h*.45*math.cos(a)**2)),(lambda x,y:(255,110,130) if y<-h*.5 else (110,14,40))
def wob(w,h): return (lambda a:(w*np.sign(math.cos(a))*abs(math.cos(a))**.5,h*np.sign(math.sin(a))*abs(math.sin(a))**.6+.018*math.sin(math.cos(a)*9))),(lambda x,y:(60,24,52) if abs(((x/w*4+.5)%1)-.5)<.06 or abs(y)<h*.10 else (255,253,242))
for k,c,cy,e in(('f_scr',oval(.40,.27),1.20,.90),('f_joy',grin(.44,.28),1.24,.90),('f_oh',oval(.13,.13),1.16,.84),('f_teeth',wob(.38,.095),1.17,.84)): M[k]=decal(fhead,cy,*c,1.,.012,ink=(20,70,40),edge=e)
M['f_line']=mline(fhead,1.18,.46,lambda u:-.05*(1-u*u)+.03,.02,1.,(20,70,40));M['f_sad']=mline(fhead,1.14,.34,lambda u:.06-.11*u*u+.018*math.sin(u*9),.022,1.,(20,70,40))
M['beret']=join(mc(lambda p:ell(p,(0,.10,0),(.47,.15,.43)),(-.6,-.1,-.6),(.6,.4,.6),.03,A(236,38,60)),sphere((0,.27,0),(.05,.08,.05),A(200,20,44),12,8),lathe([(.30,-.06),(.34,-.02),(.34,.03),(.28,.06)],28,A(176,18,44)))
def toes(r,l,w,c):
    d=[cap]
    return lambda p:smin(smin(cap(p,(0,.05,-.05),(-w,.05,l),r,r*1.15),cap(p,(0,.05,-.05),(w,.05,l),r,r*1.15),.04),cap(p,(0,.05,-.05),(0,.05,l*1.12),r,r*1.15),.04)
M['ffoot']=mc(toes(.055,.26,.15,0),(-.32,-.05,-.2),(.32,.2,.45),.016,FG*.94)
M['fhand']=mc(lambda p:smin(ell(p,(0,0,0),(.10,.10,.09)),np.minimum(np.minimum(cap(p,(0,0,0),(-.13,.13,.02),.035,.05),cap(p,(0,0,0),(0,.18,.02),.035,.05)),cap(p,(0,0,0),(.13,.13,.02),.035,.05)),.03),(-.25,-.15,-.15),(.25,.3,.2),.014,FG)
M['ffist']=mc(lambda p:ell(p,(0,0,0),(.13,.12,.12)),(-.2,-.2,-.2),(.2,.2,.2),.016,FG)
M['crayon']=join(lathe([(.001,-.5),(.085,-.5),(.085,.28),(.075,.30),(.001,.30)],20,lambda p:W_*.99),lathe([(.072,.30),(.030,.52),(.001,.54)],20,W_*.93));M['wrap']=lathe([(.086,-.36),(.094,-.36),(.094,.16),(.086,.16)],20,W_)
# ---------------- the cats. Head centre at the origin, radius about 1 ----------------
CR=A(238,62,52);CRD=A(150,18,40);CRC=A(255,236,216)
def ch(p): return smin(ell(p,(0,0,0),(1.10,.88,.86)),np.minimum(ell(p,(.55,-.30,.18),(.55,.44,.55)),ell(p,(-.55,-.30,.18),(.55,.44,.55))),.14)
def cear(p,s,fl): return cap(p,(s*.62,.55,-.02),(s*(.86+.10*fl),1.28-.18*fl,.0),.30,.05)*1.
def chead(p): return smin(smin(ch(p),np.maximum(cear(p,-1,0),np.abs(p[:,2]+.02)-.17),.07),np.maximum(cear(p,1,1),np.abs(p[:,2]+.02)-.17),.07)
def chc(V,N):
    C=np.tile(CR,(len(V),1));x,y,z=V.T;C=mixc(C,CRC,st(1.04,.94,np.hypot(x/.52,(y+.42)/.36))*(z>.2))
    for q in(-.30,0,.30): C=mixc(C,CRD,st(.085,.06,np.abs(x-q*(1+.35*(y-.5)))*(1+.0*y))*st(.34,.42,y)*st(1.0,.9,y)*(z>-.3))
    for s in(-1,1): d=np.hypot((x-s*(.74+.04*(s>0)))/.16,(y-(.86-.05*(s>0)))/.26);C=mixc(C,A(255,150,170),st(1.,.85,d)*(z>.05)*(N[:,2]>.5))
    return C
M['chead']=mc(chead,(-1.35,-.95,-1.),(1.35,1.5,1.),.036,chc)
M['cnose']=mc(lambda p:smin(cap(p,(-.09,.03,0),(.09,.03,0),.05,.05),cap(p,(0,.03,0),(0,-.05,0),.055,.04),.03),(-.2,-.15,-.12),(.2,.15,.12),.016,A(255,110,140))
for k,c,cy,e in(('c_joy',grin(.34,.30),-.42,.90),('c_oh',oval(.12,.13),-.48,.84),('c_big',oval(.44,.36),-.40,.92)): M[k]=decal(ch,cy,*c,1.4,.015,ink=(110,14,34),edge=e)
M['c_w']=mline(ch,-.44,.26,lambda u:-.085*abs(math.sin(u*pi))+.02,.026,1.4,(110,14,34));M['c_awe']=mline(ch,-.46,.13,lambda u:-.03*(1-u*u),.026,1.4,(110,14,34))
M['tooth']=mc(lambda p:cap(p,(0,.05,0),(0,-.10,0),.055,.012),(-.1,-.15,-.1),(.1,.15,.1),.01,A(255,255,246))
M['cbody']=mc(lambda p:smin(ell(p,(0,.85,0),(.80,.90,.66)),ell(p,(0,1.5,0),(.52,.6,.46)),.2),(-1,-.1,-.9),(1,2.3,.9),.045,lambda V,N:mixc(np.tile(CR,(len(V),1)),CRC,st(1.,.9,np.hypot(V[:,0]/.50,(V[:,1]-.9)/.75))*(V[:,2]>0)))
M['cpaw']=mc(lambda p:smin(ell(p,(0,0,0),(.27,.25,.24)),np.minimum(np.minimum(ell(p,(-.17,.17,.05),(.11,.13,.13)),ell(p,(0,.22,.05),(.11,.13,.13))),ell(p,(.17,.17,.05),(.11,.13,.13))),.05),(-.4,-.35,-.35),(.4,.45,.35),.022,CRC)
M['pad']=join(sphere((0,-.03,.20),(.13,.10,.07),A(255,140,165),16,10),*[sphere((x,y,.165),(.062,.07,.045),A(255,140,165),12,8) for x,y in((-.17,.19),(0,.24),(.17,.19))])
NT=60
for i in range(NT): M['tube%d'%i]=tubemesh([[0,0,0],[0,.5,0],[0,1,0]],1,W_)
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<250
if __name__=='__main__': print({k:len(v) for k,(v,t) in M.items() if k[:4]!='tube'})
