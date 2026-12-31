"""Models for this film: a shark who sings in the shower, an octopus with curlers, an anglerfish in his bathtub, a leviathan with a face mask; chain, plug, drain and tap.
Everybody faces +z. The head of the shark hinges at its origin."""
import os,sys,glob,math,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
from meshes import M,ID,ell,cap,smin,mc,join,move,box,lathe,sphere,norm,rotx,roty,rotz,fix
FONT=(glob.glob('/usr/share/fonts/**/ArchivoBlack-Regular.ttf',recursive=True)+['/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'])[0]
W_=np.array([255,255,255.]);A=lambda *c:np.array(c,float);pi=math.pi
st=lambda a,b,x:(lambda u:u*u*(3-2*u))(np.clip((x-a)/(b-a),0,1))
mixc=lambda a,b,t:a*(1-np.reshape(t,(-1,1)))+b*np.reshape(t,(-1,1))
def surf(f,V,z0):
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
def mouthed(body,c,r,k=.06):
    f1=lambda p:-smin(-body(p),ell(p,c,r),k)
    return f1
def paint(f0,c,r,skin):
    def col(V,N):
        C=skin(V,N);g=ell(V,c,r);return mixc(C,mixc(np.tile(A(214,34,84),(len(V),1)),A(58,4,40),st(c[2]-.05,c[2]-r[2]*.55,V[:,2])),st(.045,.015,g))
    return col
def fangs(body,c,r,ups,downs,w):
    q=[];bz=lambda x,y:float(surf(body,[(x,y)],3.)[0])
    for lst,sg in((ups,1),(downs,-1)):
        for x,l in lst:
            for g in((-1,1) if x else (1,)): y=c[1]+sg*r[1]*math.sqrt(max(0,1-(x/r[0])**2));z=bz(g*x,y+sg*.05);q.append(cone((g*x,y+sg*.05,z-.10),(g*x*.97,y-sg*l,z+.02),w*(.6+l)))
    return join(*q)
for k in list(M):
    if k not in('duck','billu','billl','tongue','throat','ball','wing','foot','leg','puff'): del M[k]
M['blob']=sphere((0,0,0),1,W_,40,26);M['box']=box((0,0,0),(1,1,1),W_)
M['lid']=mc(lambda p:np.maximum(np.linalg.norm(p,axis=1)-1.06,-p[:,1]),(-1.2,-.1,-1.2),(1.2,1.2,1.2),.07,W_)
def rbox(p,c,h,r): q=np.abs(p-A(*c))-A(*h)+r;return np.linalg.norm(np.maximum(q,0),axis=1)+np.minimum(q.max(1),0)-r
def torus(R_,r,sx=1.): return mc(lambda p:np.sqrt((np.hypot(p[:,0]/sx,p[:,1])-R_)**2+p[:,2]**2)-r,(-R_*max(1,sx)-r*2,-R_-r*2,-r*2),(R_*max(1,sx)+r*2,R_+r*2,r*2),r*.55,W_)
M['ring']=torus(.10,.030,.72);M['big']=torus(1.,.13)
# ---------------- shark
SB=A(64,132,196);SD=A(44,98,160);SW=A(240,248,255);GU=A(255,112,136);MO=A(150,20,54)
def shead(p):
    q=p.copy();q[:,0]=np.abs(q[:,0]);d=smin(ell(q,(0,.12,-.02),(.68,.60,.70)),ell(q,(0,.10,.92),(.50,.40,.98)),.25);d=smin(d,ell(q,(.36,.42,.55),(.22,.18,.26)),.10)
    d=np.maximum(d,-(np.linalg.norm((q-A(.17,.36,1.62))/A(.05,.05,.08),axis=1)-1)*.05);return np.maximum(d,-(p[:,1]+.0))
def scol(V,N):
    x,y,z=V.T;C=np.tile(SB,(len(V),1));C=mixc(C,SD,((np.sin(x*9+z*4)*np.sin(z*7-x*3)>.55)&(y>.35))*1.);C=mixc(C,SW,st(.19,.15,y+.03*np.sin(z*7)));pal=(N[:,1]<-.8)&(z>-.3);r=np.hypot(x/.50,(z-.92)/.98);C[pal]=MO;C[pal&(r>.78)]=GU;return C
M['shead']=mc(shead,(-.95,-.05,-.9),(.95,1.0,2.1),.030,scol)
def sjaw(p): return np.maximum(smin(ell(p,(0,.0,.80),(.42,.26,.86)),ell(p,(0,0,.0),(.62,.46,.60)),.2),p[:,1]+.0)
def jcol(V,N): x,y,z=V.T;C=np.tile(SW,(len(V),1));m=N[:,1]>.8;r=np.hypot(x/.42,(z-.80)/.86);C[m]=MO;C[m&(r>.76)]=GU;return C
M['sjaw']=mc(sjaw,(-.8,-.6,-.75),(.8,.05,1.85),.028,jcol)
def arc(w,zc,l,n,a0=1.35): return [(w*math.sin(a),zc+l*math.cos(a)) for a in np.linspace(-a0,a0,n)]
M['steu']=join(*[cone((x,.03,z),(x*.99,-.24-.05*(i%2),z+.01),.092,n=9) for i,(x,z) in enumerate(arc(.415,.92,.86,13))],*[cone((x,.03,z),(x,-.13,z),.06,n=8) for x,z in arc(.30,.88,.70,9)])
M['stel']=join(*[cone((x,-.03,z),(x*.99,.21+.04*(i%2),z),.082,n=9) for i,(x,z) in enumerate(arc(.345,.80,.76,11))])
M['stng']=mc(lambda p:np.maximum(ell(p,(0,.0,.62),(.23,.10,.62)),-(np.hypot(p[:,0],(p[:,1]-.12))-.045)),(-.3,-.15,-.05),(.3,.2,1.3),.022,(255,140,160))
def sbody(p):
    q=p.copy();q[:,0]=np.abs(q[:,0]);d=smin(ell(p,(0,1.45,-.02),(.74,1.15,.66)),ell(p,(0,.55,-.05),(.44,.62,.40)),.35);return smin(d,cap(q,(.10,.18,-.02),(.52,.10,.20),.20,.10),.16)
M['sbody']=mc(sbody,(-.95,-.05,-.9),(.95,2.8,.85),.032,lambda V,N:mixc(np.tile(SB,(len(V),1)),SW,st(.50,.44,np.abs(V[:,0])*1.0+.03*np.sin(V[:,1]*9))*st(.0,.06,V[:,2])*st(.28,.36,V[:,1])))
M['dors']=mc(lambda p:np.maximum(ell(p,(0,.0,0),(.12,.9,.62)),np.maximum(-p[:,1]-.05,-(np.hypot(p[:,1]-.62,p[:,2]+.70)-.52))),(-.2,-.1,-.8),(.2,1.0,.8),.026,SD)
def fin(p): return smin(ell(p,(0,-.30,0),(.20,.42,.13)),ell(p,(.06,-.72,.0),(.13,.32,.09)),.12)
M['sfin']=mc(fin,(-.35,-1.15,-.25),(.35,.2,.25),.022,lambda V,N:mixc(np.tile(SB,(len(V),1)),SD,st(-.75,-.85,V[:,1])))
def capm():
    def f(p): r=np.linalg.norm(p/A(1,.92,1),axis=1);return np.maximum(r-1-.025*np.sin(np.arctan2(p[:,0],p[:,2])*16),-p[:,1])
    g=np.random.default_rng(3);D=norm(np.array([(math.cos(i*2.4)*math.sqrt(1-(i/26)**2),i/26,math.sin(i*2.4)*math.sqrt(1-(i/26)**2)) for i in range(26)]))
    def c(V,N): n=norm(V);d=(n@D.T).max(1);return mixc(np.tile(A(255,96,170),(len(V),1)),A(255,250,255),st(.984,.988,d))
    a=np.linspace(0,2*pi,120);fr=tubemesh([(1.08*math.cos(x),.03+.05*math.sin(x*18),1.08*math.sin(x)) for x in a],.13,(255,190,222),10);return join(mc(f,(-1.1,-.05,-1.1),(1.1,1.05,1.1),.045,c),fr)
M['cap']=capm()
M['brush']=join(tubemesh([(0,-.75,0),(.02,-.3,0),(0,.25,0)],[.055,.05,.06],(232,160,84),12),mc(lambda p:ell(p,(0,.48,0),(.20,.30,.10)),(-.25,.1,-.15),(.25,.85,.15),.022,(232,160,84)),*[cone((x*.9,y,.05),(x,y,.27),.045,(255,250,235),7) for x in(-.12,-.04,.04,.12) for y in(.30,.40,.50,.60) if abs(x)<.1 or y<.6])
# ---------------- octopus
OC=A(255,104,60);OD=A(224,60,64);OL=A(255,196,150)
def octo(p): return smin(ell(p,(0,2.35,-.05),(1.22,1.30,1.05)),ell(p,(0,1.05,0),(.92,.72,.80)),.35)
def ocol(V,N):
    C=np.tile(OC,(len(V),1));g=np.random.default_rng(5)
    for i in range(16): a=g.uniform(-1.6,1.6);y=g.uniform(2.6,3.6);c=A(1.1*math.sin(a),y,.9*math.cos(a));C=mixc(C,OD,st(.02,-.02,np.linalg.norm(V-c,axis=1)-g.uniform(.10,.24)))
    return C
M['octo']=mc(octo,(-1.4,.2,-1.3),(1.4,3.8,1.2),.045,ocol)
M['curl']=join(move(lathe([(.001,-.30),(.15,-.30),(.15,.30),(.001,.30)],18,(120,220,255)),rz=pi/2),*[move(lathe([(.15,-.02),(.18,0),(.15,.02)],18,(60,150,230)),(x,0,0),rz=pi/2) for x in(-.24,-.08,.08,.24)])
M['tbr']=join(tubemesh([(-.55,0,0),(0,.02,0),(.5,0,0)],.05,(70,190,255),10),box((.52,.09,0),(.26,.14,.10),(255,255,255)),box((.52,.17,0),(.26,.05,.10),(90,220,190)))
M['mirr']=join(move(lathe([(.001,-.03),(.33,-.03),(.36,0),(.33,.03),(.30,.03),(.285,.03),(.001,.03)],30,lambda p:(190,235,255) if p[0]<.29 else (255,210,80)),rx=pi/2),tubemesh([(0,-.33,0),(0,-.62,0),(0,-.85,0)],[.05,.05,.07],(255,210,80),10))
M['dryer']=join(move(lathe([(.001,-.30),(.19,-.26),(.23,0),(.20,.24),(.15,.55),(.19,.62),(.001,.62)],22,lambda p:(255,86,150) if p[1]<.4 else (70,56,90)),rz=-pi/2),tubemesh([(-.02,-.15,0),(-.08,-.45,0),(-.10,-.62,0)],.09,(70,56,90),12))
M['comb']=join(box((0,.10,0),(.80,.14,.06),(255,220,70)),*[box((x,-.06,0),(.045,.24,.05),(255,220,70)) for x in np.linspace(-.37,.37,9)])
# ---------------- anglerfish and his tub
AG=A(38,150,140);AD=A(20,104,112);AL=A(170,236,190)
def angl(p): return smin(ell(p,(0,1.35,0),(1.22,1.05,1.0)),ell(p,(0,.80,.45),(1.12,.58,.80)),.22)-.02*np.sin(p[:,0]*8)*np.sin(p[:,1]*9)
def acol(V,N): C=np.tile(AG,(len(V),1));C=mixc(C,AD,((np.sin(V[:,0]*7+1)*np.sin(V[:,1]*8)*np.sin(V[:,2]*6+1)>.3))*1.);return mixc(C,AL,st(.62,.54,V[:,1])*(V[:,2]>0))
AM=((0,1.02,1.02),(.92,.36,.62))
M['angl']=mc(mouthed(angl,*AM),(-1.4,.1,-1.15),(1.4,2.6,1.45),.040,paint(angl,*AM,acol))
M['atee']=fangs(angl,*AM,[(.18,.22),(.44,.26),(.70,.18)],[(.0,.34),(.30,.44),(.60,.38),(.80,.22)],.20)
M['shade']=lathe([(.10,.33),(.31,-.12),(.34,-.12),(.13,.34),(.10,.34)],28,lambda p:(255,120,70) if p[0]>.12 else (255,220,140))
def tub():
    f=lambda p:np.maximum(rbox(p,(0,.62,0),(1.75,.62,1.05),.52),-rbox(p,(0,.85,0),(1.60,.70,.90),.45));f2=lambda p:np.maximum(f(p),p[:,1]-1.06)
    rim=lambda p:np.abs(rbox(p,(0,1.06,0),(1.70,.52,1.0),.50));m=mc(f2,(-1.85,-.05,-1.15),(1.85,1.15,1.15),.045,(250,252,255));a=np.linspace(0,2*pi,90);se=lambda x,q:np.sign(x)*abs(x)**q
    return join(m,tubemesh([(1.69*se(math.cos(x),.55),1.08,1.0*se(math.sin(x),.55)) for x in a],.085,(255,255,255),10),*[join(sphere((x,.02,z),(.17,.20,.17),(255,200,70),14,10)) for x in(-1.25,1.25) for z in(.62,-.62)])
M['tub']=tub()
def paper():
    from PIL import Image,ImageDraw,ImageFont
    W,H=150,110;im=Image.new('RGB',(W,H),(250,246,232));d=ImageDraw.Draw(im);k=(60,50,70);d.text((W/2,14),'BUBBLE',font=ImageFont.truetype(FONT,20),anchor='mm',fill=k);d.rectangle((8,29,W-8,31),fill=k);d.rectangle((10,38,66,84),fill=(255,208,64));d.ellipse((26,46,50,70),fill=(255,250,240));d.ellipse((36,54,43,62),fill=k);d.polygon([(50,56),(62,60),(50,64)],fill=(255,130,40))
    for y in range(38,102,8): d.rectangle((74,y,W-10-(y*7%23),y+3),fill=(120,112,124))
    for y in range(89,104,7): d.rectangle((10,y,64-(y*5%17),y+3),fill=(120,112,124))
    im=np.asarray(im).astype(float);V=[];K=[];T=[]
    fz=lambda x:-.16*abs(x)**1.0
    for j in range(H):
        for i in range(W):
            b=len(V);x0,x1=(i/W-.5)*1.9,((i+1)/W-.5)*1.9;y0,y1=(.5-j/H)*1.35,(.5-(j+1)/H)*1.35;V+=[(x0,y1,fz(x0)),(x1,y1,fz(x1)),(x1,y0,fz(x1)),(x0,y0,fz(x0))];K+=[im[j,i]]*4;T+=[[b,b+1,b+2],[b,b+2,b+3]]
    V=np.array(V);N=np.tile(A(0,0,1),(len(V),1));fr=np.concatenate([V,N,N,np.array(K)],1).astype(np.float32),np.array(T,np.int32);return join(fr,box((-.475,0,-.10),(.95,1.38,.03),(236,230,214)),box((.475,0,-.10),(.95,1.38,.03),(236,230,214)))
M['paper']=paper()
# ---------------- the leviathan: only a face, 8 wide
LV=A(112,72,190);LD=A(80,46,150);LM=A(142,232,120);LM2=A(116,208,98)
def levi(p):
    q=p.copy();q[:,0]=np.abs(q[:,0]);d=smin(ell(q,(0,.4,-.4),(4.0,3.5,2.5)),ell(q,(0,-1.5,.1),(3.7,2.0,2.5)),.8);d=smin(d,ell(q,(1.75,1.45,1.35),(1.35,1.25,.9)),.4);return smin(d,ell(q,(.42,-.15,2.2),(.62,.42,.5)),.35)
def lcol(V,N):
    x,y,z=V.T;C=np.tile(LV,(len(V),1));C=mixc(C,LD,(np.sin(x*2.3+y)*np.sin(y*2.6-x)>.5)*1.);e=np.hypot((np.abs(x)-1.75)/1.36,(y-1.45)/1.26);m=np.hypot(x/2.0,(y+1.75)/.80);f=np.hypot(x/3.35,(y+.35)/2.95)+.018*np.sin(np.arctan2(y,x)*13);k=st(1.02,.99,f)*st(.98,1.01,e)*st(.98,1.01,m)*(z>0);G=mixc(np.tile(LM,(len(V),1)),LM2,(np.sin(x*3+np.sin(y*4))>.6)*1.);C=C*(1-k[:,None])+G*k[:,None];n=np.hypot((np.abs(x)-.38)/.16,(y+.12)/.12);C[(n<1)&(z>2)]=A(50,24,84);return C
M['levi']=mc(levi,(-4.6,-4.0,-3.2),(4.6,4.4,3.2),.105,lcol)
def turban():
    L=[mc(lambda p:np.maximum(ell(p,(0,0,0),(3.3,2.3,2.3)),-p[:,1]-.6)+.05*np.sin((p[:,0]*.6+p[:,1])*5),(-3.6,-.9,-2.6),(3.6,2.5,2.6),.11,lambda V,N:mixc(np.tile(A(255,252,250),(len(V),1)),A(255,214,226),(np.sin((V[:,0]*.6+V[:,1])*5)>.75)*1.))]
    u=np.linspace(-1,1,40);L.append(tubemesh([(3.35*x,-.55+.55*(1-x*x)*1.0,2.0*math.sqrt(max(0,1-.72*x*x))) for x in u],.48,(255,244,246),18));L.append(sphere((.5,2.2,.3),(1.2,.8,.9),(255,244,246),30,20));return join(*L)
M['turb']=turban()
def cuke():
    def c(p): r=p[0];return (70,160,70) if r>.93 else (206,244,150) if r>.80 else (232,252,190)
    d=move(lathe([(.001,-.12),(.96,-.12),(1.,.0),(.96,.10),(.84,.13),(.70,.14),(.5,.14),(.3,.14),(.001,.14)],44,c),rx=pi/2);return join(d,*[sphere((.42*math.cos(a),.42*math.sin(a),.14),(.13,.07,.03),(190,226,120),10,6) for a in np.arange(6)*pi/3])
M['cuke']=cuke()
for nm,f,cy,(cv,cl),z,o,ed in(('lgrin',levi,-1.75,(lambda w,h:((lambda a:(w*np.sign(math.cos(a))*abs(math.cos(a))**.6,h*np.sign(math.sin(a))*abs(math.sin(a))**.7+.16*math.sin(math.cos(a)*9))),(lambda x,y:(70,24,52) if abs(((x/w*5+.5)%1)-.5)<.05 or abs(y-.16*math.sin(x/w*9))<.03 else (255,252,240))))(1.55,.42),5.,.03,.88),('lsmil',levi,-1.75,((lambda a:(1.3*math.cos(a),.26*math.sin(a)*.55-.7*(1-math.cos(a)**2)+.35)),(lambda x,y:(60,18,44))),5.,.03,.5)): M[nm]=decal(f,cy,cv,cl,z,o,edge=ed)
# ---------------- bathroom things
M['plug']=join(lathe([(.001,0),(.36,0),(.42,.20),(.46,.20),(.46,.28),(.001,.28)],30,(240,60,70)),sphere((0,.32,0),(.10,.09,.10),(210,216,230),14,10))
M['tap']=join(tubemesh([(0,0,-.5),(0,.02,.0),(0,.0,.35),(0,-.10,.62),(0,-.42,.70)],[.20,.20,.20,.19,.21],(214,224,240),20),lathe([(.10,.15),(.10,.42),(.001,.42)],16,(190,200,222)),move(lathe([(.34,-.05),(.34,.05),(.001,.05)],26,(214,224,240)),(0,0,-.35),rx=pi/2))
M['knob']=join(*[tubemesh([(0,0,0),(.24*math.cos(a),0,.24*math.sin(a)),(.40*math.cos(a),0,.40*math.sin(a))],[.08,.08,.10],(255,70,70),12) for a in(pi/4,3*pi/4,5*pi/4,7*pi/4)],sphere((0,.04,0),(.17,.11,.17),(255,250,250),18,12))
NT=70
for i in range(NT): M['tube%d'%i]=tubemesh([[0,0,0],[0,.5,0],[0,1,0]],1,W_)
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<250
if __name__=='__main__':
    for k,(v,t) in M.items():
        if k[:4]!='tube': print(k,len(v),len(t),end=' | ')
