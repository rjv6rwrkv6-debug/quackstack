"""Crayon drawings as cut-out puppets. Every part is a sprite painted once from formulas (strokes, scribbled fills, paper grain); puppet() puts the parts on the picture with a white paper edge and a shadow.
Units: the frog is 2 high, y goes up, the ground is y=0."""
import math,numpy as np,cv2
U=260;pi=math.pi;PAPER=np.array([255,251,240],np.float32);A=lambda *c:np.array(c,np.float32)
RED=A(236,38,44);BLU=A(36,104,232);PUR=A(140,58,206);BRO=A(214,120,40);GRE=A(58,178,62);BLK=A(44,34,52);YEL=A(255,200,24);PNK=A(255,110,150);SKY=A(70,170,246)
_g=np.random.default_rng(3);_n=_g.standard_normal((1536,1536)).astype(np.float32);_n=cv2.GaussianBlur(_n,(0,0),1.5)*3+cv2.GaussianBlur(_n,(0,0),5)*6;_r=np.argsort(np.argsort(_n.ravel())).reshape(_n.shape).astype(np.float32);GR=_r/_r.max()
def grain(h,w,o=(0,0)): return np.take(np.take(GR,(np.arange(h)+o[0])%1536,0),(np.arange(w)+o[1])%1536,1)
def blob(cx,cy,rx,ry,seed=0,wob=.05,n=70,a0=0,a1=2*pi):
    g=np.random.default_rng(seed);a=np.linspace(a0,a1,n,endpoint=a1-a0<6.2);p=g.uniform(0,6.28,4);r=1+wob*(np.sin(2*a+p[0])+.7*np.sin(3*a+p[1])+.5*np.sin(5*a+p[2]));return np.c_[cx+rx*r*np.cos(a),cy+ry*r*np.sin(a)]
def smooth(P,n=12,closed=False):
    P=np.asarray(P,float);Q=np.r_[P[-1:],P,P[:2]] if closed else np.r_[2*P[:1]-P[1:2],P,2*P[-1:]-P[-2:-1]];o=[]
    for i in range(1,len(Q)-2):
        u=np.linspace(0,1,n,endpoint=False)[:,None];a,b,c,d=Q[i-1:i+3];o.append(.5*(2*b+(c-a)*u+(2*a-5*b+4*c-d)*u*u+(3*b-a-3*c+d)*u**3))
    if not closed: o.append(P[-1:])
    return np.concatenate(o)
class Sp:
    def __init__(s,x0,y0,x1,y1,u=U,seed=0,opaque=False):
        s.u=u;s.x0=x0;s.y1=y1;s.w=int((x1-x0)*u);s.h=int((y1-y0)*u);s.c=np.tile(PAPER,(s.h,s.w,1));s.a=np.zeros((s.h,s.w),np.float32)+(1 if opaque else 0);s.g=np.random.default_rng(seed);s.k=0
    def sub(s,P,m):   # only the part of the sheet this shape touches (views, so changes land on the sheet)
        P=np.asarray(P,float);x0=max(0,int((P[:,0].min()-m-s.x0)*s.u));x1=min(s.w,int((P[:,0].max()+m-s.x0)*s.u)+2);y0=max(0,int((s.y1-P[:,1].max()-m)*s.u));y1=min(s.h,int((s.y1-P[:,1].min()+m)*s.u)+2)
        q=object.__new__(Sp);q.u=s.u;q.x0=s.x0+x0/s.u;q.y1=s.y1-y0/s.u;q.w=x1-x0;q.h=y1-y0;q.c=s.c[y0:y1,x0:x1];q.a=s.a[y0:y1,x0:x1];q.g=s.g;q.k=s.k=s.k+97;q._s=1;return q
    def px(s,P): P=np.asarray(P,float);return np.int32(np.round(np.c_[(P[:,0]-s.x0)*s.u,(s.y1-P[:,1])*s.u]*16))
    def dep(s,L,c,th=.12):   # wax on paper
        s.k+=97;g=grain(s.h,s.w,(s.k,s.k*3));a=np.clip((L-g+th)/.22,0,1)*np.clip(L*5-.3,0,1);col=np.asarray(c,np.float32)*(.86+.22*grain(s.h,s.w,(s.k*5,s.k))[...,None]);s.c[:]=s.c*(1-a[...,None]*.96)+np.clip(col,0,255)*a[...,None]*.96;s.a[:]=np.maximum(s.a,a)
    def line(s,P,c=BLK,w=.10,jit=.014,closed=False,n=2):
        if s.w*s.h>3e6 and not hasattr(s,'_s'): s.sub(P,w+.1).line(P,c,w,jit,closed,n);return s
        P=np.asarray(P,float);P=np.r_[P,P[:1]] if closed else P;L=np.zeros((s.h,s.w),np.float32);d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1)+1e-6)];q=np.linspace(0,d[-1],max(9,int(d[-1]/.07)));P=np.stack([np.interp(q,d,P[:,i]) for i in(0,1)],1)
        for k in range(n):
            m=len(P);j=s.g.standard_normal((m,2));j[-1]=j[0];ker=np.ones(5)/5;j=np.stack([np.convolve(np.r_[j[:,i],j[:4,i]],ker,'valid') for i in(0,1)],1)*jit*2.2
            M=np.zeros((s.h,s.w),np.uint8);cv2.polylines(M,[s.px(P+j)],False,255,max(1,int(w*s.u*(1 if k==0 else .62))),cv2.LINE_AA,4);L=np.maximum(L,M.astype(np.float32)/255)
        s.dep(cv2.GaussianBlur(L,(0,0),s.u*.006),c);return s
    def fill(s,P,c,ang=.6,sp=.125,tint=.60,over=.05,out=None,ow=.10,dens=.86):
        if s.w*s.h>3e6 and not hasattr(s,'_s'): s.sub(P,ow+.25).fill(P,c,ang,sp,tint,over,out,ow,dens);return s
        P=np.asarray(P,float);M=np.zeros((s.h,s.w),np.uint8);cv2.fillPoly(M,[s.px(P)],255,cv2.LINE_AA,4);m=(M.astype(np.float32)/255);c=np.asarray(c,np.float32)
        s.c[:]=s.c*(1-m[...,None])+(PAPER*(1-tint)+c*tint)*m[...,None];s.a[:]=np.maximum(s.a,m)
        ce=P.mean(0);R=np.abs(P-ce).max()*1.5+.1;d=np.array([math.cos(ang),math.sin(ang)]);e=np.array([-d[1],d[0]]);q=np.arange(-R,R,sp);Z=[]
        for i,v in enumerate(q): a=ce+e*v+d*R;b=ce+e*(v+sp*.5)-d*R;Z+=[a,b] if i%2 else [b,a]
        # clip the zigzag to the shape: short strokes look hand made
        H=np.zeros((s.h,s.w),np.uint8);Z=np.array(Z)+s.g.standard_normal((len(Z),2))*sp*.35;cv2.polylines(H,[s.px(Z)],False,255,max(1,int(sp*.84*s.u)),cv2.LINE_AA,4)
        k=max(1,int(over*s.u));G=cv2.GaussianBlur(cv2.dilate(M,np.ones((k,k),np.uint8)).astype(np.float32)/255,(0,0),s.u*.02);ed=np.clip((G-.35-.3*grain(s.h,s.w,(7,99)))*4,0,1)
        s.dep(H.astype(np.float32)/255*ed*dens,c)
        if out is not None: s.line(P,out,ow,closed=True)
        return s
    def done(s,edge=.075):
        k=max(1,int(edge*2*s.u))|1;b=cv2.dilate((s.a>.25).astype(np.uint8)*255,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)));s.b=cv2.GaussianBlur(b,(0,0),1.5);a=np.clip(s.a,0,1);s.im=np.dstack([np.clip(s.c*a[...,None],0,255),a*255]).astype(np.uint8);del s.c,s.a;return s
# ---------------- matrices: 3x3 in units ----------------
def Tm(x=0,y=0): return np.array([[1,0,x],[0,1,y],[0,0,1.]])
def Rm(a,c=(0,0)): k,q=math.cos(a),math.sin(a);return Tm(*c)@np.array([[k,-q,0],[q,k,0],[0,0,1.]])@Tm(-c[0],-c[1])
def Sm(x,y=None,c=(0,0)): return Tm(*c)@np.diag([x,x if y is None else y,1.])@Tm(-c[0],-c[1])
class Cam:   # x,y centre, w width in units, roll
    def __init__(s,x,y,w,roll=0,W=1080,H=1920,sh=(0,0)): s.x,s.y,s.w,s.roll,s.W,s.H=x,y,w,roll,W,H;p=W/w;s.p=p;s.m=np.array([[1,0,W/2+sh[0]*W/1080],[0,1,H/2+sh[1]*W/1080],[0,0,1.]])@np.array([[p,0,0],[0,-p,0],[0,0,1.]])@Rm(roll)@Tm(-x,-y)
    def pt(s,q): return (s.m@np.r_[q,1.])[:2]
def _warp(sp,M,cam):
    K=cam.m@M@np.array([[1/sp.u,0,sp.x0],[0,-1/sp.u,sp.y1],[0,0,1.]]);c=(K@np.array([[0,sp.w,sp.w,0],[0,0,sp.h,sp.h],[1,1,1,1.]]))[:2];x0=int(max(0,math.floor(c[0].min())));x1=int(min(cam.W,math.ceil(c[0].max())+1));y0=int(max(0,math.floor(c[1].min())));y1=int(min(cam.H,math.ceil(c[1].max())+1))
    if x1<=x0 or y1<=y0: return None
    K=K.copy();K[0,2]-=x0;K[1,2]-=y0;s=math.sqrt(abs(np.linalg.det(K[:2,:2])));im,b=sp.im,sp.b
    if s<.5:   # small: use the half or quarter picture
        k=2 if s>.25 else 4
        if not hasattr(sp,'mip'): sp.mip={}
        if k not in sp.mip: sp.mip[k]=(cv2.resize(im,(sp.w//k,sp.h//k),interpolation=cv2.INTER_AREA),cv2.resize(b,(sp.w//k,sp.h//k),interpolation=cv2.INTER_AREA))
        im,b=sp.mip[k];K=K@np.diag([k,k,1.])
    f=dict(flags=cv2.INTER_LINEAR);return (slice(y0,y1),slice(x0,x1)),cv2.warpAffine(im,K[:2],(x1-x0,y1-y0),**f),cv2.warpAffine(b,K[:2],(x1-x0,y1-y0),**f)
def zig(box,n,jit=.0):
    x0,y0,x1,y1=box;P=[]
    for i in range(n+1): y=y0+(y1-y0)*i/n;P.append((x0 if i%2 else x1,y))
    return np.array(P)
def along(P,u):
    d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))];L=u*d[-1];i=int(np.searchsorted(d,L));i=min(max(i,1),len(P)-1);f=(L-d[i-1])/(d[i]-d[i-1]+1e-9);q=P[i-1]+(P[i]-P[i-1])*f;return np.r_[P[:i],[q]]
def puppet(img,parts,cam,edge=1.,lift=.10,reveal=None,M=None,sh=.34,dim=1.):
    """parts: (sprite or ('poly',pts,color), matrix). img float32, changed in place."""
    M=np.eye(3) if M is None else M;B=np.zeros((cam.H,cam.W),np.uint8);O=[]
    for sp,m in parts:
        if isinstance(sp,tuple): O.append(('p',np.array([cam.pt((M@m@np.r_[q,1.])[:2]) for q in sp[1]]),sp[2]));continue
        w=_warp(sp,M@m,cam)
        if w is None: continue
        B[w[0]]=np.maximum(B[w[0]],w[2]);O.append(w)
    rv=None
    if reveal is not None:
        P,u,th=reveal;rv=np.zeros((cam.H,cam.W),np.uint8);Q=along(P,u);cv2.polylines(rv,[np.int32([cam.pt(q)*16 for q in Q])],False,255,max(1,int(th*cam.p)),cv2.LINE_AA,4);rv=rv.astype(np.float32)/255;edge=0
    if edge>0:
        f=.25;s=cv2.resize(B,None,fx=f,fy=f,interpolation=cv2.INTER_AREA).astype(np.float32)/255;d=lift*cam.p*f;s=cv2.warpAffine(s,np.float32([[1,0,d*.8],[0,1,d]]),(s.shape[1],s.shape[0]));s=cv2.GaussianBlur(s,(0,0),max(.6,d*.45));s=cv2.resize(s,(cam.W,cam.H))[...,None]*sh*edge;img*=1-s*np.array([.9,1.,.75],np.float32)
        b=(B.astype(np.float32)*(edge/255))[...,None];img*=1-b;img+=PAPER*b*dim
    for o in O:
        if isinstance(o[0],str):
            q=img.copy() if rv is not None else img;cv2.fillPoly(q,[np.int32(np.round(o[1]*16))],tuple(float(x) for x in o[2]),cv2.LINE_AA,4)
            if rv is not None: img+=(q-img)*rv[...,None]
            continue
        r,im,_=o;im=im.astype(np.float32);a=im[...,3:]/255
        if rv is not None: k=rv[r][...,None];a=a*k;im=im*k
        q=img[r];q*=1-a;q+=im[...,:3]*dim
    return img
# ---------------- letters a child would write ----------------
LET=dict(C=[blob(.36,.5,.34,.48,1,.03,30,.9,5.5)],A=[[(.02,0),(.34,1),(.70,-.04)],[(.10,.36),(.62,.32)]],T=[[(.0,.95),(.74,1.02)],[(.38,.98),(.34,-.02)]],D=[[(.06,0),(.08,1.)],[(.02,1.),(.5,.9),(.68,.5),(.5,.1),(.0,.0)]],O=[blob(.38,.48,.36,.46,2,.04,36)],G=[blob(.38,.5,.36,.48,3,.03,30,.8,5.9),[(.44,.44),(.76,.44),(.74,.02)]],
 K=[[(.06,0),(.06,1)],[(.62,1.02),(.08,.46),(.66,-.04)]],N=[[(.04,-.02),(.08,1.),(.60,.02),(.64,1.04)]],I=[[(.10,0),(.12,1)]],H=[[(.05,0),(.06,1)],[(.62,-.02),(.60,1)],[(.05,.5),(.62,.46)]],R=[[(.06,-.02),(.07,1.)],[(.04,1.),(.5,.96),(.56,.66),(.08,.48)],[(.2,.5),(.66,-.04)]],F=[[(.08,-.02),(.06,1.)],[(.04,1.),(.64,1.02)],[(.06,.54),(.48,.56)]])
def label(txt,c,h=1.05,arrow=None,seed=0,w=.15):
    g=np.random.default_rng(seed);x=0;S=[]
    for i,ch in enumerate(txt):
        k=h*(1+g.uniform(-.08,.12));dy=g.uniform(-.09,.09);r=g.uniform(-.10,.10)
        for st in LET[ch]: q=np.asarray(st,float);q=smooth(q,8) if ch in 'DR' and len(q)>3 else q;q=np.concatenate([np.linspace(a,b,8,endpoint=False) for a,b in zip(q,q[1:])]+[q[-1:]]);q=q@np.array([[math.cos(r),math.sin(r)],[-math.sin(r),math.cos(r)]]);S.append(q*k+(x,dy))
        x+=(.42 if ch=='I' else .95)*k
    P=np.concatenate(S+([np.asarray(arrow)] if arrow is not None else []));lo=P.min(0)-.25;hi=P.max(0)+.25;s=Sp(lo[0],lo[1],hi[0],hi[1],seed=seed)
    for q in S: s.line(q,c,w,jit=.012,n=3,closed=False)
    if arrow is not None:
        q=smooth(arrow,14);s.line(q,c,w*.62);d=q[-1]-q[-4];d/=np.linalg.norm(d);e=np.array([-d[1],d[0]])
        for k in(-1,1): s.line(np.linspace(q[-1],q[-1]-d*.34+e*k*.26,8),c,w*.62)
    s.done();s.wd=x;return s
# ---------------- teeth along a line ----------------
def saw(x0,x1,n,l,y=0,dr=-1,seed=0):
    g=np.random.default_rng(seed);x=np.linspace(x0,x1,n+1);o=[]
    for i in range(n): k=l*g.uniform(.6,1.35);o.append(np.array([(x[i],y),((x[i]+x[i+1])/2+g.uniform(-.06,.06),y+dr*k),(x[i+1],y)]))
    return o
def eyeb(s,x,y,r,c=BLK,seed=0,spiral=False):
    s.fill(blob(x,y,r,r*1.05,seed,.05,40),A(255,255,255),tint=0,dens=0,out=c,ow=.085)
def pup(r,seed=0): s=Sp(-r*1.6,-r*1.6,r*1.6,r*1.6,seed=seed);s.fill(blob(0,0,r,r,seed,.08,30),BLK,sp=.06,tint=.9);return s.done(.0)
S={}
def make():
    DR=A(150,10,28)
    # ---- CAT: local origin under the head; hinge of the jaw at (-1.5,2.75)
    s=Sp(-2.3,2.2,2.7,6.4,seed=1);s.fill([(-1.5,4.3),(-1.55,6.0),(-.45,4.9)],RED,1.2,out=DR);s.fill([(.55,4.8),(1.95,5.75),(1.75,4.2)],RED,-.3,out=DR);H_=np.r_[blob(.1,3.9,2.0,1.35,4,.035,50,-.08,pi+.12),[(-1.85,3.1),(-1.5,2.78)],np.c_[np.linspace(-1.3,2.05,12),2.9+.10*np.sin(np.linspace(0,9,12))]]
    for q in saw(-1.15,2.05,9,.62,2.98,-1,2): s.fill(q,A(255,255,250),tint=0,dens=0,out=BLK,ow=.055)
    s.fill(H_,RED,.5,out=DR,ow=.12)
    for x in(-.25,.05,.35): s.line([(x,5.15),(x-.03+.1*x,4.75)],DR,.11)
    eyeb(s,-.55,4.15,.62,seed=3);eyeb(s,.98,4.28,.38,seed=5)
    s.fill([(.95,3.52),(1.45,3.56),(1.2,3.28)],PNK,tint=.9,out=DR,ow=.07)
    for k in(-1,0,1): s.line([(1.75,3.4+.1*k),(2.6,3.45+.34*k)],BLK,.055);s.line([(-1.5,3.4+.1*k),(-2.2,3.5+.3*k)],BLK,.055)
    S['cathead']=s.done()
    s=Sp(-1.9,1.5,2.3,3.5,seed=6)
    for q in saw(-1.0,1.85,8,.50,2.62,1,9): s.fill(q,A(255,255,250),tint=0,dens=0,out=BLK,ow=.055)
    s.fill(np.r_[[(-1.6,2.85)],np.c_[np.linspace(-1.3,2.0,10),2.66+.06*np.sin(np.linspace(0,8,10))],blob(.25,2.62,1.72,.72,8,.03,24,0,-pi)],RED,.3,out=DR,ow=.12);S['catjaw']=s.done()
    s=Sp(-3.3,.9,1.0,3.9,seed=7);s.fill(blob(-1.2,2.35,1.75,1.05,11,.05),RED,.9,out=DR,ow=.12)
    for x in(-2.3,-1.85,-1.4): s.line([(x,3.15),(x+.06,2.55)],DR,.12)
    S['catbody']=s.done()
    s=Sp(-2.2,-.2,.3,2.3,seed=8);s.line(smooth([(0,0),(-.7,.1),(-.55,.9),(-1.2,.7),(-1.0,1.5),(-1.8,1.3),(-1.7,2.0)],10),RED,.24,n=3);S['cattail']=s.done()
    for i in range(3):
        s=Sp(-.6,-1.75,.8,.25,seed=20+i);s.line([(0,.1),(.05*(i-1),-.7),(-.05,-1.45)],RED,.17,n=3);s.line([(-.08,-1.47),(.5,-1.5-.04*i)],RED,.17,n=3);S['catleg%d'%i]=s.done()
    s=Sp(-.9,-.6,1.6,.6,seed=31);s.fill(smooth([(-.7,.05),(.2,.34),(1.1,.28),(1.35,-.05),(1.0,-.34),(.1,-.3)],8,True),PNK,.2,tint=.9,out=DR,ow=.07);S['tongue']=s.done()
    # ---- DOG: faces right; hinge of the jaw at (-.3,2.75)
    DB=A(14,40,130);s=Sp(-1.7,1.9,3.2,5.1,seed=41)
    for i,x in enumerate(np.linspace(.35,2.55,7)): s.fill([(x-.16,2.95),(x-.14,2.42),(x+.14,2.44),(x+.16,2.95)],A(255,255,250),tint=0,dens=0,out=BLK,ow=.055)
    s.fill(np.r_[smooth([(-1.1,2.8),(-1.3,3.6),(-.7,4.5),(.35,4.6),(.9,4.0),(1.9,3.75),(2.9,3.6),(2.95,3.0)],8),[(2.6,2.86),(.2,2.9),(-.3,2.75)]],BLU,.7,out=DB,ow=.12)
    s.fill(smooth([(-.55,4.45),(-1.15,4.35),(-1.5,3.3),(-1.25,2.5),(-.85,3.0),(-.65,3.8)],8,True),DB,1.2,tint=.8,out=DB)
    s.fill(blob(2.85,3.62,.26,.22,3,.06),BLK,tint=.95);eyeb(s,-.05,4.25,.36,seed=43);eyeb(s,.72,4.45,.58,seed=44);S['doghead']=s.done()
    s=Sp(-1.0,1.5,3.0,3.3,seed=45)
    for i,x in enumerate(np.linspace(.3,2.25,6)): s.fill([(x-.15,2.5),(x-.13,2.98),(x+.13,2.96),(x+.15,2.5)],A(255,255,250),tint=0,dens=0,out=BLK,ow=.055)
    s.fill(smooth([(-.6,2.75),(.3,2.60),(2.5,2.62),(2.6,2.2),(1.2,1.95),(-.3,2.05)],8,True),BLU,.2,out=DB,ow=.12);S['dogjaw']=s.done()
    s=Sp(-5.4,.8,.3,3.9,seed=46);s.fill(smooth([(-5.0,2.3),(-4.6,3.1),(-3.2,2.9),(-1.6,3.3),(-.3,3.4),(-.05,2.6),(-.5,1.9),(-2.4,1.7),(-4.5,1.6)],10,True),BLU,.25,out=DB,ow=.12)
    for x,y in((-3.6,2.3),(-2.2,2.6),(-1.2,2.2)): s.fill(blob(x,y,.28,.22,int(-x*9),.1),DB,1.,tint=.8)
    S['dogbody']=s.done()
    for i in range(3):
        s=Sp(-.6,-1.95,.8,.25,seed=50+i);s.line([(0,.1),(.10*(1-i),-.8),(0,-1.62)],BLU,.17,n=3);s.line([(-.05,-1.62),(.45,-1.6-.05*i)],BLU,.17,n=3);S['dogleg%d'%i]=s.done()
    s=Sp(-1.5,-.3,.3,1.6,seed=54);s.line(smooth([(0,0),(-.6,.3),(-.8,.9),(-1.2,1.3)],8),BLU,.2,n=3);S['dogtail']=s.done()
    # ---- KNIGHT: faces left, origin between the feet
    DP=A(70,20,120);GY=A(150,160,190);s=Sp(-1.3,2.4,1.5,5.6,seed=60);s.fill([(-.75,2.95),(-.8,4.25),(0.05,4.6),(.85,4.3),(.8,2.9)],GY,1.0,out=BLK,ow=.11);s.line(smooth([(.0,4.55),(.35,5.2),(1.2,5.2),(1.15,4.6)],8),PUR,.22,n=3);s.fill([(-.72,3.45),(-.7,4.0),(.55,3.95),(.5,3.4)],A(255,255,250),tint=0,dens=0,out=BLK,ow=.08)
    for x in(-.4,-.05,.3): s.line([(x,3.3),(x+.02,3.02)],BLK,.07)
    S['kthead']=s.done()
    s=Sp(-1.3,1.0,1.3,3.1,seed=61);s.fill(smooth([(-.95,2.85),(1.0,2.8),(.5,1.25),(-.45,1.3)],6,True),PUR,.8,out=DP,ow=.12);s.line([(-.35,2.3),(.35,2.3)],YEL,.13);s.line([(0,2.6),(0,1.9)],YEL,.13);S['ktbody']=s.done()
    for i in range(2):
        s=Sp(-.7,-1.6,.5,.25,seed=62+i);s.line([(0,.1),(.06*(1-2*i),-.6),(0,-1.3)],BLK,.15,n=3);s.line([(.05,-1.3),(-.45,-1.34)],BLK,.15,n=3);S['ktleg%d'%i]=s.done()
    s=Sp(-.3,-.3,2.2,.4,seed=65);s.line([(0,0),(.9,.05),(1.6,0)],BLK,.15,n=3);s.fill(blob(1.0,.06,.44,.20,5,.08),PUR,tint=.8,out=DP,ow=.07);s.fill(blob(1.72,0,.2,.2,5,.1),A(255,214,180),tint=.9,out=BLK,ow=.07);S['ktarm']=s.done()
    s=Sp(-.6,-.5,.6,3.2,seed=66);s.fill([(-.2,.3),(-.24,2.5),(.02,3.05),(.24,2.5),(.2,.3)],A(190,210,235),1.3,out=BLK,ow=.08);s.line([(-.5,.28),(.5,.3)],BRO,.17,n=3);s.line([(0,.2),(0,-.35)],BRO,.17,n=3);S['sword']=s.done()
    # ---- DOOR: origin at the foot of the hinge side (right), 2.3 wide, 4 high
    DD=A(120,56,14);s=Sp(-2.6,-.15,.25,4.4,seed=70);s.fill([(-2.35,.05),(-2.42,4.1),(-.02,4.2),(.02,0)],BRO,1.35,out=DD,ow=.14)
    for y0,y1 in((.45,1.9),(2.3,3.7)): s.line([(-1.95,y0),(-1.97,y1),(-.5,y1+.05),(-.46,y0-.03),(-1.95,y0)],DD,.09)
    S['door']=s.done()
    s=Sp(-2.75,-.15,.4,4.6,seed=71);s.line([(-2.45,0),(-2.52,4.25),(.06,4.35),(.10,0)],DD,.18,n=3);S['frame']=s.done()
    s=Sp(-.35,-.35,.35,.35,seed=72);s.fill(blob(0,0,.2,.2,3,.08),YEL,tint=.9,out=DD,ow=.08);S['knob']=s.done()
    # ---- the frog as he really looks
    DG=A(16,96,30);s=Sp(-1.5,-.25,1.6,2.9,seed=80)
    for x,x2 in((-.3,-.62),(.3,.45)): s.line([(x,.6),(x2,.05),(x2-.38,0)],GRE,.14,n=3)
    s.line([(-.35,1.05),(-.85,1.35),(-1.15,1.8)],GRE,.14,n=3);s.line([(-1.15,1.8),(-1.35,2.0)],GRE,.1);s.line([(-1.15,1.8),(-1.05,2.1)],GRE,.1)
    s.fill(blob(-.02,.78,.50,.46,6,.07),GRE,.9,out=DG,ow=.09);s.fill(blob(.03,1.42,.82,.48,7,.07),GRE,.4,out=DG,ow=.09);s.fill(blob(-.42,1.98,.30,.30,8,.07),GRE,.2,out=DG,ow=.08);s.fill(blob(.45,1.92,.22,.22,9,.07),GRE,.2,out=DG,ow=.08)
    for x,y,r,q in((-.42,1.99,.19,.08),(.45,1.93,.13,.05)): s.fill(blob(x,y,r,r,3,.05),A(255,255,255),tint=0,dens=0,out=BLK,ow=.05);s.fill(blob(x+.05,y-.03,q,q,3,.05),BLK,tint=1,sp=.05)
    s.fill(smooth([(-.5,1.35),(0,1.28),(.55,1.42),(.4,1.10),(-.05,1.0),(-.38,1.12)],6,True),BLK,tint=.8,sp=.07,out=BLK,ow=.05);s.line([(.35,1.05),(.9,1.15),(1.15,1.5)],GRE,.14,n=3)
    s.fill(smooth([(-.15,2.2),(-.1,2.5),(.35,2.62),(.75,2.4),(.7,2.15),(.25,2.22)],6,True),RED,.3,tint=.8,out=A(150,10,28),ow=.07);S['frog']=s.done()
    s=Sp(-.3,-.3,.3,1.4,seed=81);s.fill([(-.13,.0),(-.13,.95),(0,1.25),(.13,.95),(.13,.0)],RED,1.3,tint=.9,out=A(150,10,28),ow=.06);S['crayon2']=s.done()
    for k,r in(('p1',.20),('p2',.13),('p3',.11),('p4',.19)): S[k]=pup(r,5)
    # ---- words
    S['CAT']=label('CAT',BLK,1.15,[(1.2,-.15),(1.3,-.55),(1.75,-.85)],1,.17);S['DOG']=label('DOG',BLK,1.15,[(1.3,-.15),(1.35,-.5),(1.1,-.9)],2,.17);S['KNIGHT']=label('KNIGHT',BLK,.95,None,3,.15);S['DOOR']=label('DOOR',BLK,.92,None,4,.16);S['FROG']=label('FROG',BLK,1.15,[(2.0,-.15),(1.95,-.5),(1.6,-.85)],5,.17)
    s=Sp(-.9,-.9,.9,.9,seed=90);a=np.linspace(0,2*pi,40);s.fill(np.c_[.045*16*np.sin(a)**3,.045*(13*np.cos(a)-5*np.cos(2*a)-2*np.cos(3*a)-np.cos(4*a))],PNK,.6,tint=.8,out=RED,ow=.08);S['heart']=s.done()
# ---------------- the sheet of paper they all live on ----------------
BX0,BX1,BY0,BY1=-9.,44.,-5.,15.;BU=170
def backdrop():
    s=Sp(BX0,BY0,BX1,BY1,BU,5,True);g=np.random.default_rng(8);s.c*=(.985+.03*grain(s.h,s.w,(50,20))[...,None]);SK=5.9
    def scr(x0,x1,ylo,yhi,c,sp,wd,dens=.9,ragged=.35,ph=0):   # up and down scribble
        x=np.arange(x0,x1,sp);P=[]
        for i,v in enumerate(x): P.append((v,(ylo(v) if i%2 else yhi(v))+g.normal()*ragged*(1 if i%2==ph else .15)))
        M=np.zeros((s.h,s.w),np.uint8);cv2.polylines(M,[s.px(P)],False,255,int(wd*BU),cv2.LINE_AA,4);s.dep(M.astype(np.float32)/255*dens,c)
    scr(BX0,BX1,lambda v:SK+.25*math.sin(v*.7),lambda v:BY1+.5,A(120,200,252),.13,.20,.86);scr(BX0,BX1,lambda v:SK+.7+.3*math.sin(v*1.1),lambda v:BY1+.5,SKY,.19,.13,.84)
    for hx,hw,c in((7.5,2.2,A(255,150,60)),(27.,2.4,A(250,110,160))):   # houses
        s.fill([(hx-hw/2,0),(hx-hw/2-.05,2.7),(hx+hw/2+.05,2.75),(hx+hw/2,0)],c,.9,tint=.35,out=BLK,ow=.09);s.fill([(hx-hw/2-.35,2.7),(hx+.1,4.6),(hx+hw/2+.4,2.75)],A(190,60,50),.2,tint=.4,out=BLK,ow=.09);s.fill([(hx-.9,1.3),(hx-.88,2.1),(hx-.15,2.1),(hx-.17,1.3)],YEL,tint=.5,out=BLK,ow=.07);s.line([(hx-.52,1.3),(hx-.52,2.1)],BLK,.05);s.line([(hx-.9,1.7),(hx-.15,1.7)],BLK,.05);s.line([(hx+.25,0),(hx+.25,1.2),(hx+.8,1.2),(hx+.8,0)],BLK,.08)
    for tx,th in((3.9,3.6),(12.6,4.3),(20.5,3.7),(32.5,4.2),(-5,4.)): s.fill([(tx-.22,0),(tx-.15,th*.55),(tx+.17,th*.55),(tx+.24,0)],A(150,86,40),1.4,tint=.5,out=A(96,50,20),ow=.07);s.fill(blob(tx,th*.78,1.1,1.05,int(th*10),.07),A(86,196,70),.5,sp=.16,tint=.4,out=A(20,120,40),ow=.09)
    for fx,c in((1.9,PNK),(5.3,YEL),(10.3,PUR),(15.2,RED),(17.6,YEL),(23.6,PNK),(29.6,YEL),(-2.6,YEL),(35,PUR)):
        s.line([(fx,0),(fx+.04,.9)],A(30,140,50),.08)
        for k in range(6): a=k*pi/3;s.fill(blob(fx+.05+.24*math.cos(a),1.05+.24*math.sin(a),.15,.15,k,.08,20),c,tint=.7,out=None)
        s.fill(blob(fx+.05,1.05,.13,.13,1,.05,20),A(255,140,30),tint=.9)
    for cx,cy in((-1.6,9.6),(8.,9.0),(13.5,9.9),(22.6,8.7),(28.2,9.8),(34,9)): s.fill(np.concatenate([blob(cx-.9,cy,.7,.5,1,.03,16,pi*.4,pi*1.5),blob(cx+.9,cy,.75,.5,2,.03,16,-pi*.5,pi*.5),blob(cx,cy+.45,.8,.55,3,.03,16,.1,pi-.1)]),A(255,255,255),tint=0,dens=0,out=BLU,ow=.09)
    def sun(x,y):
        for k in range(14): a=k*2*pi/14+.1;s.line([(x+1.35*math.cos(a),y+1.35*math.sin(a)),(x+(1.95+.2*(k%2))*math.cos(a),y+(1.95+.2*(k%2))*math.sin(a))],A(255,150,10),.14,n=3)
        s.fill(blob(x,y,1.15,1.15,5,.03),YEL,.4,sp=.16,tint=.8,out=A(255,140,10),ow=.11);s.line([(x-.4,y+.35),(x-.38,y+.05)],BLK,.1);s.line([(x+.35,y+.38),(x+.37,y+.08)],BLK,.1);s.line(smooth([(x-.55,y-.25),(x,y-.6),(x+.55,y-.2)],8),BLK,.09)
    sun(3.4,8.0);sun(18.6,8.6)
    scr(BX0,BX1,lambda v:BY0-.5,lambda v:-.12,A(140,220,90),.16,.22,.9,.10,0);scr(BX0,BX1,lambda v:BY0-.5,lambda v:.05,A(66,184,62),.17,.13,.9,.20,0)
    x=np.linspace(BX0,BX1,300);s.line(np.c_[x,.03*np.sin(x*2.1)],A(24,130,44),.10)
    return np.clip(s.c,0,255).astype(np.uint8)
if __name__=='__main__':
    import time;t=time.time();make();print(time.time()-t);b=backdrop();print(time.time()-t,b.shape);cv2.imwrite(__import__('sys').argv[1]+'/bg.jpg',cv2.resize(b,None,fx=.2,fy=.2,interpolation=cv2.INTER_AREA)[...,::-1])
