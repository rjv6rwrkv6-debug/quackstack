"""Models for this film: the hotel corridor, the tall bellhop, his sign (blank behind, a drawing in front) and the beast that sleeps in the corridor."""
import os,sys,glob,math,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
from meshes import M,ID,ell,cap,smin,mc,join,move,box,lathe,sphere,norm,flat,rotx,roty,rotz
from PIL import Image,ImageDraw,ImageFont
FONT=(glob.glob('/usr/share/fonts/**/ArchivoBlack-Regular.ttf',recursive=True)+['/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'])[0]
for k in list(M):
    if k not in('ball','puff'): del M[k]
W_=np.array([255,255,255.]);A=lambda *c:np.array(c,float);pi=math.pi
st=lambda a,b,x:(lambda u:u*u*(3-2*u))(np.clip((x-a)/(b-a),0,1))[:,None]
mixc=lambda a,b,t:a*(1-t)+b*t
M['blob']=sphere((0,0,0),1,W_,44,30)
M['lid']=mc(lambda p:np.maximum(np.linalg.norm(p,axis=1)-1.06,-p[:,1]),(-1.2,-.1,-1.2),(1.2,1.2,1.2),.05,W_)
M['tooth']=lathe([(.001,0),(.30,0),(.29,.25),(.225,.55),(.13,.83),(.05,.97),(.004,1.)],20,A(255,248,224))
# ---------------- the corridor: 2.7 wide, 3.3 high, from z=1 to z=-10.6 where the lift is open and lit
HW,HT,ZE=1.35,3.3,-10.6
LAMPZ=(-1.7,-4.3,-6.9,-9.3)
def light(P):   # painted light: dim and blue near us, warm far away, a pool round every lamp
    z=P[:,2];f=np.clip(-z/10.6,0,1);k=.70+.36*f**1.3;C=np.stack([k*(.86+.22*f),k*(.93+.10*f),k*(1.06-.10*f)],1)
    for lz in LAMPZ:
        for s_ in(-1,1): d=np.linalg.norm((P-A(s_*HW,2.15,lz))*A(.9,1,1),axis=1);C+=(.42*np.exp(-(d/.75)**2))[:,None]*A(1.1,.85,.45)
    return C
def grid(O,U,V,nu,nv,pat):   # one color per cell (crisp), light per corner (smooth)
    O,U,V=A(*O),A(*U),A(*V);i,j=np.meshgrid(np.arange(nu),np.arange(nv),indexing='ij');i=i.ravel();j=j.ravel();c=pat((i+.5)/nu,(j+.5)/nv);P=np.concatenate([O+U*((i+a)/nu)[:,None]+V*((j+b)/nv)[:,None] for a,b in((0,0),(1,0),(1,1),(0,1))]);n=norm(np.cross(U,V));m=len(i);q=np.arange(m)
    N=np.tile(n,(4*m,1));K=np.clip(np.tile(c,(4,1))*light(P),0,255);T=np.concatenate([np.stack([q,q+m,q+2*m],1),np.stack([q,q+2*m,q+3*m],1)]);return np.concatenate([P,N,N,K],1).astype(np.float32),T.astype(np.int32)
Z0=1.0;LZ=Z0-ZE
def wall(u,v):
    z=u*LZ;y=v*HT;s_=(np.floor(z/.145)%2)[:,None];C=mixc(A(74,190,186),A(98,208,200),s_);C=np.where((y>.92)[:,None],C,mixc(A(246,226,196),A(236,212,180),((np.abs((z/.58)%1-.5)>.40)|(y<.24)|(y>.80))[:,None]));C=np.where(((y>.90)&(y<1.0))[:,None],A(196,92,70),C);C=np.where((y<.13)[:,None],A(150,70,62),C);return np.where((y>3.08)[:,None],A(246,226,196),C)
def carpet(u,v):   # u along x, v along z
    x=(u-.5)*2*HW;z=v*LZ;a=np.abs(x);C=np.tile(A(190,112,72),(len(x),1));C=np.where(((np.floor(z/.22)+np.floor((x+9)/.19)*.5)%1>.5)[:,None],C,A(176,100,66));r=a<.98;C=np.where(r[:,None],A(224,70,84),C);C=np.where((r&(a>.84)&(a<.92))[:,None],A(255,204,92),C);return C
def room():
    P=[grid((-HW,0,Z0),(0,0,-LZ),(0,HT,0),240,66,wall),grid((HW,HT,Z0),(0,0,-LZ),(0,-HT,0),240,66,lambda u,v:wall(u,1-v)),grid((-HW,HT,Z0),(0,0,-LZ),(2*HW,0,0),60,16,lambda u,v:np.tile(A(236,220,200),(len(u),1)))]
    P.append(grid((-HW,0,ZE),(2*HW,0,0),(0,HT,0),54,66,lambda u,v:np.where((v*HT<.92)[:,None],A(240,220,190),A(84,198,190))));return join(*P)
M['room']=room()
def dia(z,k,col,y):
    P=np.array([(-.36*k,y,z),(0,y,z+.40*k),(.36*k,y,z),(0,y,z-.40*k)]);n=np.tile(A(0,1.,0),(4,1));return np.concatenate([P,n,n,np.clip(col*light(P),0,255)],1).astype(np.float32),np.array([[0,1,2],[0,2,3]],np.int32)
M['floor']=join(grid((-HW,0,Z0),(2*HW,0,0),(0,0,-LZ),108,210,carpet),*[dia(Z0-.45-i*.95,k,c,y) for i in range(12) for k,c,y in((1,A(255,150,96),.004),(.5,A(255,226,150),.008))])
def lift():
    P=[box((0,1.25,ZE+.03),(2.05,2.6,.05),(196,92,70)),box((0,1.22,ZE+.06),(1.8,2.44,.05),(255,240,176)),box((0,.02,ZE+.10),(1.8,.05,.1),(255,214,110)),box((0,2.78,ZE+.06),(.85,.24,.06),(90,44,60)),box((0,2.78,ZE+.10),(.16,.12,.03),(255,210,80))]
    for s_ in(-1,1): P+=[box((s_*.94,1.22,ZE+.10),(.16,2.44,.05),(232,176,84)),box((s_*.60,1.22,ZE+.095),(.02,2.40,.01),(250,214,140))]
    return join(*P)
M['lift']=lift()
def glyphs(txt,h): 
    im=Image.new('L',(260,120),0);ImageDraw.Draw(im).text((130,60),txt,font=ImageFont.truetype(FONT,96),anchor='mm',fill=255);a=np.asarray(im)[::4,::4]>120;k=h/30;o=[];H,W=a.shape
    for y in range(H):
        x=0
        while x<W:
            if a[y,x]:
                b=x
                while b<W and a[y,b]: b+=1
                o.append(box((((x+b)/2-W/2)*k,(H/2-y-.5)*k,0),((b-x)*k,k*1.02,.012),(70,30,50)));x=b
            else: x+=1
    return join(*o)
def door(num,z,s_):   # faces +z, then turned to the wall
    P=[box((0,1.12,0),(1.12,2.26,.06),(250,232,204)),box((0,1.08,.03),(.94,2.12,.06),(238,104,80)),box((0,1.55,.062),(.62,.72,.03),(250,130,98)),box((0,.60,.062),(.62,.74,.03),(250,130,98)),sphere((.36,1.02,.11),.055,(255,206,84),16,12),box((0,2.0,.07),(.40,.20,.03),(255,214,104)),move(glyphs(num,.13),(0,2.0,.09))]
    v,t=move(join(*P),(s_*HW,0,z),ry=-s_*pi/2);v=v.copy();v[:,9:12]=np.clip(v[:,9:12]*light(v[:,:3].astype(float)),0,255);return v,t
M['doors']=join(*[door('%d'%(301+i*2+(s_>0)),z,s_) for i,z in enumerate((-3.0,-5.6,-8.2)) for s_ in(-1,1)])
def sconce(z,s_): return join(box((s_*(HW-.03),2.02,z),(.06,.30,.12),(214,156,70)),move(lathe([(.075,0),(.15,.24),(.143,.24),(.07,.0)],18,(255,238,170)),(s_*(HW-.17),2.04,z)),sphere((s_*(HW-.17),2.2,z),(.09,.07,.09),(255,252,226),14,10))
M['lamps']=join(*[sconce(z,s_) for z in LAMPZ for s_ in(-1,1)])
# ---------------- the bellhop: 2.45 high, feet at 0, facing +z. Hip at .80
IN=A(92,74,176);ID_=A(68,52,146);RD=A(232,52,66);GO=A(255,204,74);LI=A(206,186,246)
def bod(p): return smin(smin(ell(p,(0,1.10,0),(.40,.42,.34)),ell(p,(0,1.95,0),(.40,.46,.35)),.42),ell(p,(0,1.52,.0),(.335,.5,.29)),.12)
def bodc(V,N):
    y=V[:,1];x=V[:,0];z=V[:,2];C=np.tile(IN,(len(V),1));C=mixc(C,ID_,st(.35,.42,np.sin(y*19+np.sin(x*15)*.7)*(z<-.02)));j=(y<1.40)&(y>.80);C[j]=RD;C[(y<=.80)]=ID_;C[(np.abs(y-1.40)<.028)|(np.abs(y-.815)<.028)]=GO
    f=j&(z>0)&(np.abs(x)<.018);C[f]=A(150,24,48)
    for by in(.95,1.10,1.25):
        for s_ in(-1,1): C[(z>0)&(np.hypot(x-s_*.115,y-by)<.036)]=GO
    return C
M['bod']=mc(bod,(-.48,.62,-.42),(.48,2.48,.42),.0125,bodc)
def onbod(x,y):   # z of the front of the body
    lo=np.zeros(len(x));hi=np.full(len(x),.6)
    for _ in range(30): m=(lo+hi)/2;i=bod(np.stack([x,y,m],1))<0;lo=np.where(i,m,lo);hi=np.where(i,hi,m)
    return lo
def patch(yc,hw,hh,col,step=.0052,lift=.014,shape=None):   # a painted mouth that lies on the body
    nx=int(2*hw/step)+1;ny=int(2*hh/step)+1;X,Y=np.meshgrid(np.linspace(-hw,hw,nx),np.linspace(-hh,hh,ny),indexing='ij');X=X.ravel();Y=Y.ravel();z=onbod(X,Y+yc)+lift;P=np.stack([X,Y+yc,z],1);N=np.tile(A(0,0,1.),(len(P),1));i,j=np.meshgrid(np.arange(nx-1),np.arange(ny-1),indexing='ij');a=(i*ny+j).ravel();T=np.concatenate([np.stack([a,a+ny,a+ny+1],1),np.stack([a,a+ny+1,a+1],1)]);k=shape(X/hw,Y/hh)<1;T=T[k[T].all(1)];return np.concatenate([P,N,N,col(X/hw,Y/hh)],1).astype(np.float32),T.astype(np.int32)
INKC=A(48,20,56)
def grinc(u,v):   # two rows of big teeth
    e=np.abs(u)**2.6+np.abs(v+.18*(u*u-.4))**2.6;q=np.abs(((u*4.0+.5)%1)-.5);C=np.tile(A(255,250,228),(len(u),1));C[(q<.075)|(np.abs(v+.18*(u*u-.4)-.02)<.085)]=A(120,70,120);C[e>.74]=INKC;return C
M['mgrin']=patch(1.66,.285,.125,grinc,shape=lambda u,v:np.abs(u)**2.6+np.abs(v+.18*(u*u-.4))**2.6)
def fangc(u,v):   # the same mouth as he looks from far away: shut fangs
    w=v+.30*(u*u-.4);e=np.abs(u)**2.6+np.abs(w)**2.6;z=np.abs(((u*3.5)%1)-.5)*2;C=np.tile(A(255,252,236),(len(u),1));C[np.abs(w-(z-.5)*1.05)<.12]=A(70,10,44);C[e>.78]=INKC;return C
M['mfang']=patch(1.64,.335,.20,fangc,step=.0028,shape=lambda u,v:np.abs(u)**2.6+np.abs(v+.30*(u*u-.4))**2.6)
def openc(u,v):
    e=np.abs(u)**2.2+np.abs(v)**2.2;C=np.tile(A(120,18,52),(len(u),1));C[(v+.75)/.62+(u/.75)**2*.5<1]=A(255,112,132);C[(v>.48)&(np.abs(u)<.8)]=A(255,250,228);C[e>.80]=INKC;return C
M['mopen']=patch(1.62,.175,.185,openc,shape=lambda u,v:np.abs(u)**2.2+np.abs(v)**2.2)
M['msmile']=patch(1.66,.20,.10,lambda u,v:np.tile(INKC,(len(u),1)),shape=lambda u,v:np.where((np.abs(v-(-.55+1.15*u*u))<.22)&(np.abs(u)<.97),0,2))
M['mwave']=patch(1.66,.22,.10,lambda u,v:np.tile(INKC,(len(u),1)),shape=lambda u,v:np.where((np.abs(v-.45*np.sin(u*9))<.24)&(np.abs(u)<.97),0,2))
M['hat']=join(lathe([(.001,-.02),(.215,-.02),(.225,.0),(.225,.07),(.215,.075)],40,GO),lathe([(.212,.07),(.222,.24),(.205,.262),(.001,.275)],40,RD),sphere((0,.285,0),.035,GO,14,10))
def hand(kind):
    def f(p):
        d=ell(p,(0,.02,0),(.105,.115,.070))
        if kind=='open': L=[((-.07,.07,0),(-.125,.235,.03)),((-.02,.10,0),(-.035,.275,.03)),((.04,.10,0),(.060,.265,.03)),((.08,.02,0),(.185,.115,.03))]
        elif kind=='point': L=[((-.045,.08,0),(-.05,.34,.0))]
        else: L=[]
        for a,b in L: d=smin(d,cap(p,a,b,.042,.036),.022)
        if kind in('fist','point'):
            for i,x in enumerate((-.055,.0,.055)):
                if kind=='point' and i==0: continue
                d=smin(d,cap(p,(x,.09,.02),(x,.03,.085),.040,.038),.012)
            d=smin(d,cap(p,(.08,.0,.0),(.045,.03,.10),.040,.036),.015)
        return d
    return f
for k in('open','point','fist'): M['h'+k]=mc(hand(k),(-.20,-.13,-.12),(.26,.40,.17),.0095,LI)
M['cuff']=lathe([(.001,-.045),(.095,-.045),(.108,-.03),(.108,.03),(.095,.045),(.001,.045)],24,GO)
M['shoe']=mc(lambda p:np.maximum(smin(ell(p,(0,.06,.10),(.125,.115,.215)),ell(p,(0,.10,-.02),(.10,.13,.12)),.05),-p[:,1]),(-.17,-.03,-.18),(.17,.27,.36),.0115,lambda V,N:np.where(V[:,1:2]<.035,A(255,240,214),A(60,34,70)))
# ---------------- the sign. Board 1.10 x .84, drawing on +z, plain cardboard on -z
BW,BH=1.10,.84
def drawing():
    W,H=1320,1008;im=Image.new('RGB',(W,H),(255,252,240));d=ImageDraw.Draw(im);g=np.random.default_rng(3);ink=(52,28,64);red=(240,84,50)
    def blobp(cx,cy,rx,ry,j=.012,n=90): a=np.linspace(0,2*pi,n,endpoint=False);r=1+j*np.sin(a*5+1)+j*np.sin(a*9);return [(cx+rx*q*math.cos(t),cy+ry*q*math.sin(t)) for q,t in zip(r,a)]
    def fat(p,w,c,close=True):
        q=list(p)+([p[0],p[1]] if close else []);d.line(q,fill=c,width=w,joint='curve')
        for x,y in(q[0],q[-1]): d.ellipse((x-w/2,y-w/2,x+w/2,y+w/2),fill=c)
    cx,cy=800,520;b=blobp(cx,cy,470,440);d.polygon(b,fill=red)
    fat(b,24,ink)
    for s_ in(-1,1): fat([(cx+s_*190+110*math.cos(t),cy-255+62*math.sin(t)) for t in np.linspace(.25,pi-.25,20)],24,ink,False)   # eyes shut
    m=blobp(cx,cy+150,350,225,.0);d.polygon(m,fill=(92,14,44));t_=blobp(cx,cy+305,215,95,0);d.polygon([(x,min(y,cy+150+225*math.sqrt(max(0,1-((x-cx)/350)**2))-8)) for x,y in t_],fill=(255,122,140))
    im0=im.copy()
    for i in range(6):
        x=cx-262+i*105;y0=cy+150-225*math.sqrt(max(0,1-((x-cx)/350)**2));y1=cy+150+225*math.sqrt(max(0,1-((x-cx)/350)**2))
        for y,s_ in((y0,1),(y1,-1)): q=[(x-46,y-s_*30),(x+46,y-s_*30),(x,y+s_*92)];d.polygon(q,fill=(255,255,255));fat(q,11,ink)
    mk=Image.new('L',(W,H),0);ImageDraw.Draw(mk).polygon(m,fill=255);im.paste(im0,(0,0),Image.eval(mk,lambda v:255-v));d=ImageDraw.Draw(im);fat(m,24,ink);ex,ey=cx,cy+172   # a small eye on the tongue: that is us
    d.ellipse((ex-66,ey-44,ex+66,ey+44),fill=(255,255,255),outline=ink,width=10);d.ellipse((ex-26,ey-30,ex+34,ey+30),fill=ink);d.ellipse((ex-12,ey-20,ex+6,ey-2),fill=(255,255,255))
    f=ImageFont.truetype(FONT,190);d.text((40,30),'YOU',font=f,fill=(30,96,220),stroke_width=4,stroke_fill=ink)
    p=[(180,270),(190,440),(300,600),(470,668),(690,690)];from scipy.interpolate import CubicSpline;c=CubicSpline(np.linspace(0,1,5),np.array(p,float));L=[tuple(c(t)) for t in np.linspace(0,1,40)];fat(L,54,(255,252,240),False);fat(L,34,(30,96,220),False)
    d.polygon([(725,696),(610,610),(628,690),(596,772)],fill=(30,96,220),outline=(255,252,240));
    for i,(x,y,s_) in enumerate(((1120,40,120),(1215,120,80))): d.text((x,y),'Z',font=ImageFont.truetype(FONT,s_),fill=ink)
    return np.asarray(im)
def picture():
    im=drawing();nx,ny=440,336;x=np.linspace(0,1,nx);y=np.linspace(0,1,ny);X,Y=np.meshgrid(x,y,indexing='ij');im2=np.asarray(Image.fromarray(im).resize((nx,ny),Image.LANCZOS)).astype(float);C=im2[::-1].transpose(1,0,2).reshape(-1,3);P=np.stack([(X.ravel()-.5)*(BW-.03),(Y.ravel()-.5)*(BH-.03),np.full(nx*ny,.021)],1);N=np.tile(A(0,0,1.),(nx*ny,1));i,j=np.meshgrid(np.arange(nx-1),np.arange(ny-1),indexing='ij');a=(i*ny+j).ravel();T=np.concatenate([np.stack([a,a+ny,a+ny+1],1),np.stack([a,a+ny+1,a+1],1)]);return np.concatenate([P,N,N,C],1).astype(np.float32),T.astype(np.int32)
M['pic']=picture()
M['board']=join(box((0,0,0),(BW,BH,.036),(222,166,106)),box((0,-.10,-.036),(.085,.98,.04),(176,112,64)),box((0,-.72,-.036),(.075,.72,.05),(176,112,64)),*[box((x,y,-.02),(.05,.05,.012),(150,94,54)) for x in(-.47,.47) for y in(-.34,.34)])
# ---------------- the beast: fills the corridor. Face at z about 1.5, hinge of the jaw at z=-.35
RO=A(246,92,46);RK=A(206,52,44);YB=A(255,196,120);GUM=A(214,64,96)
def spots(V,L,C,S):
    s=np.zeros(len(V))
    for x,y,z,r in L: s=np.maximum(s,np.clip((r-np.linalg.norm(V-A(x,y,z),axis=1))/.02+.5,0,1))
    return mixc(C,S,s[:,None])
def shell(f,th,cut,lo,hi,step,col,mth):   # f: solid; hollow inside, cut by a plane at y=0
    def k(V,N): b=np.array(col(V,N),float);b[f(V)<-th*.55]=mth;return b
    return mc(lambda p:np.maximum(np.maximum(f(p),-(f(p)+th)),cut*p[:,1]),lo,hi,step,k)
def upf(p):
    d=smin(ell(p,(0,.0,.15),(1.24,.86,1.42)),ell(p,(0,.38,1.12),(.62,.34,.52)),.30)
    for s_ in(-1,1): d=smin(d,ell(p,(s_*.52,.78,.55),(.40,.40,.38)),.12);d=smin(d,ell(p,(s_*.25,.62,1.45),(.17,.12,.15)),.08)
    return d
SPT=[(.0,1.0,.15,.17),(.9,.45,.95,.16),(-.9,.45,.95,.16),(1.1,.40,.35,.19),(-1.1,.4,.35,.19),(.0,.86,.85,.10),(.18,.93,.60,.07),(-.2,.92,.65,.08),(.75,.30,1.25,.08),(-.75,.3,1.25,.08)]
M['bup']=shell(upf,.13,-1,(-1.4,-.05,-1.4),(1.4,1.35,1.85),.030,lambda V,N:spots(V,SPT,np.tile(RO,(len(V),1)),RK),A(150,26,64))
lof=lambda p:ell(p,(0,.0,.15),(1.27,.70,1.46))
M['blo']=shell(lof,.13,1,(-1.4,-.8,-1.4),(1.4,.05,1.75),.030,lambda V,N:mixc(YB,RO,st(-.20,-.12,V[:,1])),A(150,26,64))
def tubemesh(P,r,col,seg=18):
    P=np.asarray(P,float);n=len(P);r=np.broadcast_to(np.asarray(r,float),(n,));t=norm(np.gradient(P,axis=0));u=np.zeros_like(P);v0=np.array([.03,.02,1.])
    for i in range(n): v0=v0-t[i]*(v0@t[i]);v0=v0/(np.linalg.norm(v0)+1e-9);u[i]=v0
    w=np.cross(t,u);a=np.linspace(0,2*np.pi,seg,endpoint=False);N=np.cos(a)[None,:,None]*u[:,None]+np.sin(a)[None,:,None]*w[:,None];V=(P[:,None]+N*r[:,None,None]).reshape(-1,3);N=N.reshape(-1,3);K=np.tile(np.array(col,float),(n*seg,1))
    i=np.arange(n-1)[:,None]*seg;j=np.arange(seg)[None];k=(j+1)%seg;a0=(i+j).ravel();a1=(i+k).ravel();T=np.concatenate([np.stack([a0,a1,a1+seg],1),np.stack([a0,a1+seg,a0+seg],1)])
    b=len(V);V=np.concatenate([V,P[:1],P[-1:]]);N=np.concatenate([N,-t[:1],t[-1:]]);K=np.concatenate([K,K[:2]]);jj=np.arange(seg);kk=(jj+1)%seg
    T=np.concatenate([T,np.stack([np.full(seg,b),kk,jj],1),np.stack([np.full(seg,b+1),(n-1)*seg+jj,(n-1)*seg+kk],1)]);return np.concatenate([V,N,N,K],1).astype(np.float32),T.astype(np.int32)
def lip(rx,rz,cz,r,col): x=np.linspace(-pi*.72,pi*.72,90);return tubemesh(np.stack([rx*np.sin(x),0*x,cz+rz*np.cos(x)],1),r,col,14)
def frontz(f,x): 
    lo,hi=.2,2.2
    for _ in range(30):
        m=(lo+hi)/2
        if f(A(x,.02 if f is upf else -.02,m)[None])[0]<0: lo=m
        else: hi=m
    return lo
def lipu():
    a=np.linspace(-1.19,1.19,80);P=np.array([(x,0,frontz(upf,x)-.06) for x in a]);return tubemesh(P,.075,RO,14)
M['lipu']=lipu();M['lipl']=lip(1.21,1.40,.15,.080,RO)
UT=[(x,frontz(upf,x)-.09) for x in(-.98,-.70,-.40,-.12,.16,.44,.74,1.0)];LT=[(x,frontz(lof,x)-.09) for x in(-.86,-.55,-.26,.03,.31,.60,.88)]
M['btong']=mc(lambda p:np.maximum(ell(p,(0,0,0),(.62,.20,.95)),-9+0*p[:,0])+.035*np.exp(-(p[:,0]/.05)**2)*(p[:,1]>0),(-.75,-.3,-1.1),(.75,.3,1.1),.032,A(255,120,140))
M['bbody']=mc(lambda p:smin(ell(p,(0,1.25,-1.9),(1.36,1.75,1.7)),ell(p,(0,.55,-.7),(1.33,.75,1.0)),.3),(-1.45,-.3,-3.7),(1.45,3.2,.5),.05,lambda V,N:spots(V,[(.5,2.6,-1.2,.25),(-.6,2.45,-1.1,.22),(0,2.9,-1.6,.25)],np.tile(RO*.94,(len(V),1)),RK))
def paw(p):
    d=ell(p,(0,.17,0),(.34,.25,.40))
    for x in(-.20,0,.20): d=smin(d,ell(p,(x,.12,.30),(.13,.13,.19)),.05)
    return np.maximum(d,-p[:,1])
M['paw']=mc(paw,(-.45,-.03,-.45),(.45,.5,.55),.022,RO);M['claw']=lathe([(.001,0),(.055,0),(.045,.07),(.02,.15),(.002,.18)],12,A(255,244,214))
NT=8
for i in range(NT): M['tube%d'%i]=tubemesh([[0,0,0],[0,.5,0],[0,1,0]],1,W_)
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<256
if __name__=='__main__':
    for k,(v,t) in M.items(): print(k,len(v),len(t),end=' | ')
    Image.fromarray(drawing()).save(sys.argv[1])
