import numpy as np
from skimage.measure import marching_cubes
rng=np.random.default_rng(5)
def norm(a): return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-9)
def smin(a,b,k): h=np.clip(.5+.5*(b-a)/k,0,1); return b*(1-h)+a*h-k*h*(1-h)
def ell(p,c,r):
    q=(p-np.array(c))/np.array(r); k0=np.linalg.norm(q,axis=-1); k1=np.linalg.norm(q/np.array(r),axis=-1); return k0*(k0-1)/np.maximum(k1,1e-9)
def cap(p,a,b,ra,rb=None):
    rb=ra if rb is None else rb; a=np.array(a,float); b=np.array(b,float); pa=p-a; ba=b-a; h=np.clip((pa@ba)/(ba@ba),0,1); return np.linalg.norm(pa-h[...,None]*ba,axis=-1)-(ra+(rb-ra)*h)
def fix(V,N,O,C,T):
    # outward winding by signed volume
    a,b,c=V[T[:,0]],V[T[:,1]],V[T[:,2]]; vol=np.einsum('ij,ij->i',a,np.cross(b,c)).sum()
    g=np.cross(b-a,c-a); s=np.einsum('ij,ij->i',g,N[T].mean(1)).sum()
    if s<0: T=T[:,::-1]
    return np.concatenate([V,N,O,C],1).astype(np.float32),T.astype(np.int32)
def mc(f,lo,hi,step,color,ne=.5):
    lo=np.array(lo,float);hi=np.array(hi,float);n=np.ceil((hi-lo)/step).astype(int)+1
    ax=[lo[i]+np.arange(n[i])*step for i in range(3)];G=np.stack(np.meshgrid(*ax,indexing='ij'),-1)
    v=f(G.reshape(-1,3)).reshape(G.shape[:3]).astype(np.float32); V,T,_,_=marching_cubes(v,0,spacing=(step,)*3); V=V+lo
    e=step*ne; N=np.stack([f(V+np.eye(3)[i]*e)-f(V-np.eye(3)[i]*e) for i in range(3)],-1); N=norm(N)
    C=color(V,N) if callable(color) else np.tile(np.array(color,float),(len(V),1)); return fix(V,N,N,C,T)
def flat(V,F,C):  # hard edged polygons: F list of index lists
    P=[];N=[];K=[];T=[];V=np.array(V,float)
    for i,f in enumerate(F):
        p=V[f]; n=norm(np.cross(p[1]-p[0],p[2]-p[0])); b=len(P); P+=list(p); N+=[n]*len(f); K+=[C[i] if isinstance(C,list) else C]*len(f)
        T+=[[b,b+j,b+j+1] for j in range(1,len(f)-1)]
    P=np.array(P);N=np.array(N);K=np.array(K,float);T=np.array(T); O=smooth_o(P,N); return np.concatenate([P,N,O,K],1).astype(np.float32),T.astype(np.int32)
def smooth_o(P,N):
    key=np.round(P,5); u,inv=np.unique(key,axis=0,return_inverse=True); inv=inv.ravel(); acc=np.zeros((len(u),3))
    # weight each distinct normal once
    q=np.round(N,3); pair=np.concatenate([inv[:,None].astype(float),q],1); _,ix=np.unique(pair,axis=0,return_index=True); np.add.at(acc,inv[ix],N[ix]); return norm(acc)[inv]
def box(c,s,C):
    c=np.array(c,float);h=np.array(s,float)/2; V=[c+h*np.array([x,y,z]) for x in(-1,1) for y in(-1,1) for z in(-1,1)]
    F=[[0,1,3,2],[4,6,7,5],[0,4,5,1],[2,3,7,6],[0,2,6,4],[1,5,7,3]]; return flat(V,F,C)
def gable(c,w,h,d,C,Cg=None): # roof prism, ridge along z
    x,y,z=c; V=[[x-w/2,y,z-d/2],[x+w/2,y,z-d/2],[x,y+h,z-d/2],[x-w/2,y,z+d/2],[x+w/2,y,z+d/2],[x,y+h,z+d/2]]
    Cg=Cg or C; return flat(V,[[0,2,1],[3,4,5],[0,3,5,2],[1,2,5,4],[0,1,4,3]],[Cg,Cg,C,C,C])
def lathe(prof,seg,C,smooth=True):  # prof: list of (r,y), optional per-ring colors
    prof=np.array(prof,float);n=len(prof);a=np.linspace(0,2*np.pi,seg,endpoint=False);V=np.array([[r*np.cos(t),y,r*np.sin(t)] for r,y in prof for t in a])
    d=np.gradient(prof,axis=0); N=np.array([[d[i][1]*np.cos(t),-d[i][0],d[i][1]*np.sin(t)] for i in range(n) for t in a]);N=norm(N)
    K=np.array([np.array(C(prof[i]) if callable(C) else C,float) for i in range(n) for t in a]);T=[]
    for i in range(n-1):
        for j in range(seg): a0=i*seg+j;a1=i*seg+(j+1)%seg;b0=a0+seg;b1=a1+seg; T+=[[a0,b0,b1],[a0,b1,a1]]
    return fix(V,N,N,K,np.array(T))
def sphere(c,r,C,nu=28,nv=18):
    th=np.linspace(0,np.pi,nv);v,t=lathe([(max(np.sin(x),1e-4),-np.cos(x)) for x in th],nu,C); n=v[:,:3].copy(); r=np.array(r if np.ndim(r) else [r]*3,float); v[:,:3]=n*r+np.array(c); nn=norm(n/r); v[:,3:6]=nn; v[:,6:9]=nn; return v,t
def join(*ms):
    V=[];T=[];b=0
    for v,t in ms: V.append(v);T.append(t+b);b+=len(v)
    return np.concatenate(V),np.concatenate(T)
def move(m,off=(0,0,0),s=1.,ry=0.,rx=0.,rz=0.):
    v,t=m;v=v.copy();R=roty(ry)@rotx(rx)@rotz(rz)
    s=np.array(s if np.ndim(s) else [s]*3,float); v[:,:3]=(v[:,:3]*s)@R.T+np.array(off)
    for k in(3,6): v[:,k:k+3]=norm((v[:,k:k+3]/s)@R.T)
    return v,t
def rotx(a): c,s=np.cos(a),np.sin(a); return np.array([[1,0,0],[0,c,-s],[0,s,c]])
def roty(a): c,s=np.cos(a),np.sin(a); return np.array([[c,0,s],[0,1,0],[-s,0,c]])
def rotz(a): c,s=np.cos(a),np.sin(a); return np.array([[c,-s,0],[s,c,0],[0,0,1]])
M={}
# ---------- duck ----------
YEL=np.array([255,214,64.]);YE2=np.array([255,232,130.]);ORG=np.array([255,146,38.]);ORD=np.array([252,134,36.])
def duck_sdf(p):
    b=ell(p,(0,.315,-.03),(.292,.268,.335)); h=ell(p,(0,.735,.075),(.262,.250,.255)); d=smin(b,h,.17)
    ch=ell(p,(0,.44,.13),(.19,.16,.18)); d=smin(d,ch,.12)
    t=cap(p,(0,.40,-.27),(0,.565,-.43),.105,.028); d=smin(d,t,.10)
    for a,bz,r in(((0,.965,.05),(.0,1.075,-.035),.036),((.03,.965,.04),(.085,1.045,-.02),.030),((-.03,.965,.04),(-.075,1.035,-.03),.028)): d=smin(d,cap(p,a,bz,r,.012),.045)
    return d
def duck_col(V,N):
    r=np.sqrt((V[:,0]/.215)**2+((V[:,1]-.285)/.235)**2); t=np.where(V[:,2]>.02,np.clip((1-r)/.07,0,1),0)[:,None]; return YEL*(1-t)+YE2*t
M['duck']=mc(duck_sdf,(-.40,.0,-.52),(.40,1.13,.42),.0105,duck_col)
MOUTH=np.array([150,28,48.]);TON=np.array([255,124,138.])
def lip(inside,d,C):
    t=(np.clip((-.0085-d)/.0045+.5,0,1)*np.clip(inside/.004+.5,0,1))[:,None]; return C*(1-t)+MOUTH*1.15*t
def bill_u(p):
    q=p.copy(); q[:,1]=q[:,1]-.10*np.clip(q[:,2]-.10,0,1)**1.0*0.8
    w=ell(q,(0,.012,.105),(.128,.050,.150)); top=ell(q,(0,.040,.035),(.085,.055,.085)); d=smin(w,top,.05); return np.maximum(d,-(q[:,1]+.004))
def bill_l(p):
    w=ell(p,(0,-.008,.088),(.108,.040,.122)); return np.maximum(w,p[:,1]-.0)
M['billu']=mc(bill_u,(-.17,-.03,-.07),(.17,.13,.30),.0040,lambda V,N:lip(.0015-(V[:,1]-.10*np.clip(V[:,2]-.10,0,1)*.8),ell(V,(0,.012,.105),(.128,.050,.150)),ORG))
M['billl']=mc(bill_l,(-.17,-.09,-.06),(.17,.03,.26),.0040,lambda V,N:lip(V[:,1]+.0035,ell(V,(0,-.008,.088),(.108,.040,.122)),ORD))
M['tongue']=mc(lambda p:ell(p,(0,.004,.085),(.066,.026,.092)),(-.1,-.05,-.03),(.1,.06,.2),.0065,TON)
M['throat']=sphere((0,0,0),1,MOUTH*.75)
M['ball']=sphere((0,0,0),1,(255,255,255.),80,54)
def wing(p):
    d=cap(p,(0,0,0),(0,-.055,-.15),.082,.074)
    d=smin(d,cap(p,(0,.0,-.12),(0,.005,-.300),.050,.024),.022); d=smin(d,cap(p,(0,-.05,-.12),(0,-.085,-.290),.050,.025),.022); d=smin(d,cap(p,(0,-.10,-.09),(0,-.165,-.235),.046,.024),.022)
    return np.maximum(d,np.abs(p[:,0])-.040)+0
M['wing']=mc(lambda p:wing(p*np.array([1,1,1]))-.008,(-.09,-.32,-.36),(.09,.13,.12),.0075,YEL*np.array([1,.965,.86]),2.6)
def foot(p):
    d=cap(p,(0,.018,0),(0,.018,.155),.026,.030)
    for s in(-1,1): d=smin(d,cap(p,(0,.018,0),(s*.085,.018,.125),.024,.028),.03)
    web=np.maximum(np.maximum(np.abs(p[:,1]-.013)-.012,p[:,2]-.135-.0*np.abs(p[:,0])),np.abs(p[:,0])*1.25-p[:,2]*.95-.012); return smin(d,web,.02)
M['foot']=mc(foot,(-.15,-.03,-.06),(.15,.07,.21),.0065,ORG)
M['leg']=lathe([(.026,0),(.026,.16)],12,ORD)
# ---------- food and things (unit: metres unless noted) ----------
def donut():
    R,r=.0425,.0215
    base=mc(lambda p:np.sqrt((np.sqrt(p[:,0]**2+p[:,2]**2)-R)**2+p[:,1]**2)-r,(-.07,-.03,-.07),(.07,.03,.07),.0021,(236,176,104.))
    def ic(p):
        a=np.arctan2(p[:,2],p[:,0]); edge=-.002+.0035*np.sin(a*7+.6)+.002*np.sin(a*4)
        d=np.sqrt((np.sqrt(p[:,0]**2+p[:,2]**2)-R)**2+p[:,1]**2)-r-.0021; return np.maximum(d,(edge-p[:,1])*.8)
    ice=mc(ic,(-.07,-.03,-.07),(.07,.03,.07),.0017,(255,112,160.)); sp=[]
    g=np.random.default_rng(3);cols=[(255,255,255),(94,206,255),(255,226,84),(140,232,120),(190,130,255)]
    for i in range(34):
        a=g.random()*6.283;q=g.uniform(.45,2.7);rr=R+np.cos(q)*(r+.0030);y=np.sin(q)*(r+.0030); m=sphere((0,0,0),(.0019,.0019,.0056),cols[i%5],8,6); m=move(m,ry=g.random()*6.28); sp.append(move(m,(rr*np.cos(a),y,rr*np.sin(a))))
    return base,ice,join(*sp)
M['donut'],M['icing'],M['sprk']=donut()
def blob_union(cs,k,col,step,pad=.1):
    cs=np.array(cs,float); lo=(cs[:,:3]-cs[:,3:]).min(0)-pad;hi=(cs[:,:3]+cs[:,3:]).max(0)+pad
    def f(p):
        d=None
        for x,y,z,r in cs: e=np.linalg.norm(p-np.array([x,y,z]),axis=1)-r; d=e if d is None else smin(d,e,k)
        return d
    return mc(f,lo,hi,step,col)
g=np.random.default_rng(11)
def crown(seed,n,R,r0,r1,y0,flat_=.75):
    g=np.random.default_rng(seed);cs=[(0,y0,0,R*.78)]
    for i in range(n): a=i*2.399+g.random()*.5;h=g.uniform(-.55,.85);rr=np.sqrt(max(0,1-h*h))*R*.72; cs.append((rr*np.cos(a),y0+h*R*flat_,rr*np.sin(a),g.uniform(r0,r1)))
    return cs
leafc=lambda A,B:(lambda V,N:np.where((np.sin(V[:,0:1]*9)+np.sin(V[:,1:2]*8+1)+np.sin(V[:,2:3]*10+2))>.9,np.array(B,float),np.array(A,float)))
M['crown']=blob_union(crown(2,16,1.0,.36,.52,0),.10,leafc((94,186,78),(122,206,92)),.055)
M['trunk']=mc(lambda p:smin(cap(p,(0,-.1,0),(.05,1.3,0),.20,.12),smin(cap(p,(.03,.8,0),(.55,1.5,.1),.09,.05),cap(p,(.03,.9,0),(-.5,1.55,-.1),.08,.05),.06),.08),(-.7,-.05,-.4),(.8,1.7,.4),.035,(158,102,66.))
M['apple']=join(sphere((0,0,0),(1,.92,1),(240,60,54),18,12),sphere((0,.98,0),(.09,.28,.09),(110,72,44),8,6))
M['bush']=blob_union(crown(4,9,1.0,.40,.6,.35,.35),.12,leafc((88,176,82),(118,200,92)),.08)
M['tuft']=None
def tuft(seed):
    g=np.random.default_rng(seed);P=[];T=[];N=[];K=[]
    for i in range(9):
        a=g.random()*6.283;l=g.uniform(.6,1.15);w=.07*g.uniform(.8,1.2);b=np.array([g.uniform(-.25,.25),0,g.uniform(-.25,.25)]);d=np.array([np.cos(a),0,np.sin(a)]);s=np.array([-d[2],0,d[0]]);bend=g.uniform(.15,.6)
        base=len(P); c=np.array([100,184,70.]) if i%3 else np.array([150,214,90.])
        for k,t in enumerate((0,.4,.75,1.)):
            pt=b+d*bend*t*t*l+np.array([0,l*t,0]);ww=w*(1-t)**.7+.002; P+=[pt-s*ww,pt+s*ww,pt+d*ww*.6]; N+=[norm(-s*.5+np.array([0,.9,0])),norm(s*.5+np.array([0,.9,0])),norm(d*.4+np.array([0,.9,0]))];K+=[c*(.80+.25*t)]*3
        for k in range(3):
            for q in range(3): a0=base+k*3+q;a1=base+k*3+(q+1)%3;T+=[[a0,a1,a1+3],[a0,a1+3,a0+3]]
    P=np.array(P);N=np.array(N);T=np.array(T);c=P.mean(0); return np.concatenate([P,N,norm(P-P[ (np.arange(len(P))//3)*3 ].reshape(-1,3)*.5-P*.5+1e-6),np.array(K)],1).astype(np.float32),T.astype(np.int32)
M['tuft']=tuft(1);M['tuft2']=tuft(8)
def daisy():
    ps=[move(sphere((0,0,0),(.13,.03,.30),(255,255,255),10,6),(np.sin(i*6.283/9)*.32,1.0,np.cos(i*6.283/9)*.32),ry=i*6.283/9) for i in range(9)]
    return join(*ps,sphere((0,1.02,0),(.17,.09,.17),(255,204,40),12,8),lathe([(.03,0),(.03,1.)],6,(96,176,72)))
M['daisy']=daisy()
def blanket():
    n=12;s=1/n;V=[];T=[];P=[];N=[];K=[]
    f=lambda x,z:.012+.008*np.sin(x*17+1)*np.sin(z*13)
    for i in range(n):
        for j in range(n):
            c=(247,240,234) if (i+j)%2 else (232,62,62)
            b=len(P)
            for dx,dz in((0,0),(1,0),(1,1),(0,1)):x=(i+dx)*s-.5;z=(j+dz)*s-.5;P.append([x,f(x,z),z]);N.append([0,1,0]);K.append(c)
            T+=[[b,b+2,b+1],[b,b+3,b+2]]
    return np.concatenate([np.array(P),np.array(N),np.array(N),np.array(K)],1).astype(np.float32),np.array(T,np.int32)
M['blanket']=blanket()
def basket():
    a=lathe([(.001,0),(.36,0),(.44,.42),(.47,.46),(.44,.50),(.38,.47),(.001,.47)],24,lambda p:(206,146,84) if p[1]<.44 else (176,112,60))
    h=mc(lambda p:np.maximum(np.sqrt((np.sqrt(p[:,0]**2+(p[:,1]-.42)**2)-.42)**2+p[:,2]**2)-.035,.40-p[:,1]),(-.5,.38,-.08),(.5,.95,.08),.02,(176,112,60.));return join(a,h)
M['basket']=basket()
def fence():
    P=[]
    for i in range(6):x=(i-2.5)*.42;P+=[box((x,.5,0),(.24,1.0,.05),(246,241,232)),gable((x,1.0,0),.24,.16,.05,(246,241,232))]
    return join(*P,box((0,.34,-.05),(2.5,.13,.05),(240,232,220)),box((0,.76,-.05),(2.5,.13,.05),(240,232,220)))
M['fence']=fence()
def house(wall,roof,door=(76,140,190)):
    P=[box((0,2.4,0),(7,4.8,8),wall),gable((0,4.6,0),8.6,3.6,9.2,roof,wall)]
    P+=[box((2.0,7.0,-1.8),(1.1,3.2,1.1),(196,108,90)),box((2.0,8.7,-1.8),(1.5,.4,1.5),(230,220,210))]
    P+=[box((-1.4,1.35,4.02),(1.5,2.7,.12),door),box((-1.4,2.9,4.06),(2.0,.25,.35),(255,255,255)),box((-1.4,.12,4.6),(2.2,.25,1.3),(214,206,196))]
    for x,y,z,ry in((1.7,2.3,4.02,0),(3.52,2.4,1.8,1),(3.52,2.4,-1.8,1),(-3.52,2.4,1.8,1),(-3.52,2.4,-1.8,1),(0,6.0,4.62,0)):
        s=1.3 if (x==0) else 1.7
        w=[box((0,0,0),(s+.36,s+.36,.12),(255,255,255)),box((0,0,.05),(s,s,.12),(122,206,240)),box((0,0,.10),(.12,s,.10),(255,255,255)),box((0,0,.10),(s,.12,.10),(255,255,255))]
        w=join(*w); P.append(move(w,(x,y,z),ry=(np.pi/2 if x>0 else -np.pi/2) if ry else 0))
    return join(*P)
M['house0']=house((255,240,210),(232,84,70));M['house1']=house((236,246,250),(74,120,190),(230,150,60));M['house2']=house((255,224,196),(110,160,96),(180,80,70));M['house3']=house((250,236,240),(150,96,150),(90,150,130))
def tower(w,h,d,wall,glass,nx,ny,cap_=None,seed=0):
    g=np.random.default_rng(seed);P=[box((0,h/2,0),(w,h,d),wall)];V=[];K=[];N=[];T=[]
    for f in range(4):
        W=w if f%2==0 else d;D=(d if f%2==0 else w)/2+h*.0016;n=max(2,int(round(nx*W/w)))
        for i in range(n):
            for j in range(ny):
                x0=(-.5+(i+.18)/n)*W;x1=(-.5+(i+.82)/n)*W;y0=(j+.7)/(ny+.9)*h;y1=(j+1.32)/(ny+.9)*h;b=len(V);c=np.array(glass,float)*g.choice([1,.9,1.08,1.0]);c=np.clip(c,0,255)
                for x,y in((x0,y0),(x1,y0),(x1,y1),(x0,y1)):
                    p=roty(f*np.pi/2)@np.array([x,y,D]);V.append(p);N.append(roty(f*np.pi/2)@np.array([0,0,1.]));K.append(c)
                T+=[[b,b+1,b+2],[b,b+2,b+3]]
    q=np.concatenate([np.array(V),np.array(N),np.array(N)*0+np.array(N)*-1,np.array(K)],1).astype(np.float32),np.array(T,np.int32);P.append(q)
    if cap_: P+=cap_
    return join(*P)
M['big']=tower(62,250,62,(236,242,250),(92,168,224),7,26,[box((0,262,0),(46,26,46),(222,230,242)),box((0,286,0),(30,24,30),(236,242,250)),lathe([(9,298),(5,322),(1.2,358),(.05,360)],10,(240,96,86)),box((0,250,0),(66,5,66),(250,252,255))],1)
for i,(w,h,d,c,gl) in enumerate([(40,120,40,(250,226,196),(112,176,214)),(50,80,46,(214,226,236),(98,160,206)),(34,165,38,(232,196,176),(120,186,216)),(56,60,50,(244,240,226),(104,170,206)),(38,205,38,(198,214,232),(84,150,206)),(44,140,34,(238,214,222),(120,176,222))]): M['bld%d'%i]=tower(w,h,d,c,gl,4,max(4,int(h/13)),[box((w*.12,h+4,0),(w*.4,8,d*.4),tuple(np.array(c)*.92))],i)
def mountain(seed,snow=.55,n=34):
    g=np.random.default_rng(seed);x=np.linspace(-1,1,n);X,Z=np.meshgrid(x,x,indexing='ij');a=np.arctan2(Z,X);r=np.sqrt(X**2+Z**2)
    ph=g.random(6)*6.28;rid=.16*np.abs(np.sin(a*2.5+ph[0]+r*1.5))+.10*np.abs(np.sin(a*5.5+ph[1]-r*2))+.05*np.sin(a*9+ph[2]+r*6)
    H=np.clip(1-r*(1.02+rid*1.1),0,1)**1.12; H+=.016*g.standard_normal(H.shape)*(H>.03)*(H<.96); H=np.where(r>.98,0,H)
    P=np.stack([X,H,Z],-1);P[...,0]+=.010*g.standard_normal(H.shape);P[...,2]+=.010*g.standard_normal(H.shape);T=[];V=[];K=[];N=[]
    for i in range(n-1):
        for j in range(n-1):
            for t in(((i,j),(i,j+1),(i+1,j)),((i+1,j),(i,j+1),(i+1,j+1))):
                p=np.array([P[q] for q in t]);
                if p[:,1].max()<=.004: continue
                nn=norm(np.cross(p[1]-p[0],p[2]-p[0])); 
                if nn[1]<0:nn=-nn;p=p[::-1]
                y=p[:,1].mean();ang=np.arctan2(p[:,2].mean(),p[:,0].mean());sl=snow+.10*np.sin(ang*6+ph[3])+.05*np.sin(ang*13+ph[4])
                c=(250,252,255) if y>sl else ((158,152,186) if nn[1]<.60 else (176,170,200)) if y>.24+.05*np.sin(ang*7) else (104,176,122);b=len(V);V+=list(p);N+=[nn]*3;K+=[c]*3;T.append([b,b+1,b+2])
    V=np.array(V);N=np.array(N);O=smooth_o(V,N); c=np.array(K,float);v=np.concatenate([V,N,O,c],1).astype(np.float32);return v,np.array(T,np.int32)
M['mt0']=mountain(3);M['mt1']=mountain(9,.62);M['mt2']=mountain(21,.5)
def cloud(seed,n):
    g=np.random.default_rng(seed);cs=[]
    for i in range(n): x=g.uniform(-1,1);r=(1-abs(x)**1.8)*.40+.16;cs.append((x,r*g.uniform(.25,.75),g.uniform(-.28,.28),r*g.uniform(.75,1.0)))
    f=blob_union(cs,.08,(255,255,255.),.045); v,t=f; v=v.copy();v[:,1]=np.maximum(v[:,1],-.02+.03*np.sin(v[:,0]*7)); return v,t
for i in range(4): M['cl%d'%i]=cloud(30+i,9+i*2)
def moon():
    g=np.random.default_rng(4);v,t=sphere((0,0,0),1,(238,234,222),180,120);d=v[:,:3].copy();n=norm(d);h=np.zeros(len(d));k=np.zeros(len(d))
    cs=[(norm(g.standard_normal(3)),g.uniform(.10,.34)) for _ in range(26)]
    for c,r in cs:
        a=np.arccos(np.clip(n@c,-1,1))/r;h+=np.where(a<1,-.045*r/.3*(1-a**2),0)+.018*r/.3*np.exp(-((a-1.05)/.16)**2);k=np.maximum(k,np.clip((1-a)/.10,0,1))
    v[:,:3]=n*(1+h)[:,None];K=np.array([238,234,222.])*(1-k[:,None])+np.array([206,200,196.])*k[:,None]
    a=v[t[:,0],:3];b=v[t[:,1],:3];c=v[t[:,2],:3];fn=np.cross(b-a,c-a);N=np.zeros((len(v),3))
    for q in range(3): np.add.at(N,t[:,q],fn)
    # merge seam normals
    key=np.round(n,5);u,inv=np.unique(key,axis=0,return_inverse=True);inv=inv.ravel();A=np.zeros((len(u),3));np.add.at(A,inv,N);N=norm(A[inv]);N*=np.sign(np.einsum('ij,ij->i',N,n))[:,None]
    v[:,3:6]=N;v[:,6:9]=n;v[:,9:12]=K;return v,t
M['moon']=moon()
def globe():
    v,t=sphere((0,0,0),1,(255,255,255),160,100);n=v[:,:3]
    def vn(p,s):
        r=np.random.default_rng(s).random((24,24,24));q=p%24;i=np.floor(q).astype(int);f=q-i;f=f*f*(3-2*f);o=0
        for a in(0,1):
            for b in(0,1):
                for c in(0,1): o=o+r[(i[:,0]+a)%24,(i[:,1]+b)%24,(i[:,2]+c)%24]*(f[:,0] if a else 1-f[:,0])*(f[:,1] if b else 1-f[:,1])*(f[:,2] if c else 1-f[:,2])
        return o
    def fb(p,s): return sum(vn(p*2**k+k*3.3,s+k)*.5**k for k in range(5))/1.94
    l=fb(n*1.6+5,3);w=fb(n*np.array([2.4,4.2,2.4])+9,20);b=fb(n*4+2,40);st=lambda a,b_,x:(lambda u:u*u*(3-2*u))(np.clip((x-a)/(b_-a),0,1))[:,None]
    c=np.array([34,104,190.])*(1-st(.43,.51,l))+np.array([62,150,220.])*st(.43,.51,l);g=np.array([92,170,92.])*(1-st(.45,.55,b))+np.array([150,196,104.])*st(.45,.55,b);g=g*(1-st(.58,.64,b))+np.array([226,200,134.])*st(.58,.64,b);c=c*(1-st(.52,.535,l))+g*st(.52,.535,l)
    c=c*(1-st(.55,.60,w)*.95)+255*st(.55,.60,w)*.95;v[:,9:12]=c;return v,t
M['globe']=globe()
M['puff']=blob_union([(0,0,0,.6),(.45,.05,.1,.42),(-.42,.0,-.1,.44),(.1,.38,0,.42),(-.1,-.1,.4,.4)],.12,(255,250,240.),.07)
M['crumb']=flat([[-1,-.8,-.9],[1,-.9,-.7],[.8,-.7,1],[-.9,-.9,.8],[-.7,.9,-.8],[.9,.8,-.9],[.7,1,.8],[-.8,.8,.9]],[[0,1,2,3],[4,7,6,5],[0,4,5,1],[1,5,6,2],[2,6,7,3],[3,7,4,0]],(255,255,255))
ID={k:i for i,k in enumerate(M)}
if __name__=='__main__':
    for k,(v,t) in M.items(): print(k,len(v),len(t),end=' | ')
