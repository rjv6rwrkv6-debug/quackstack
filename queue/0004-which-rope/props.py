"""Models for this film: crocodile, scissors, cactus, anvil, whale, egg, gantry, digits. Adds them to the toon mesh table."""
import os,sys,glob,ctypes as ct,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
import meshes as q
from meshes import M,ID,ell,cap,smin,mc,join,move,box,lathe,sphere,norm,MOUTH
from scipy.ndimage import distance_transform_edt as edt,map_coordinates
from PIL import Image,ImageDraw,ImageFont
GR=np.array([70,184,128.]);GD=np.array([44,146,106.]);CR=np.array([244,236,176.]);WH=(255,252,240)
def bcol(V,N):
    r=np.sqrt((V[:,0]/.215)**2+((V[:,1]-.38)/.30)**2);t=np.where(V[:,2]>.0,np.clip((1-r)/.05,0,1),0)[:,None];return GR*(1-t)+CR*t
def body(p):
    d=ell(p,(0,.38,0),(.285,.31,.255));d=smin(d,ell(p,(0,.68,.02),(.18,.20,.17)),.14)
    for s in(-1,1): d=smin(d,cap(p,(s*.15,.22,0),(s*.17,.06,.02),.10,.085),.05);d=smin(d,ell(p,(s*.18,.045,.10),(.095,.055,.16)),.03)
    return d
M['cbody']=mc(body,(-.36,-.03,-.34),(.36,.95,.34),.012,bcol)
def cone(a,b,r,C,n=8):
    a=np.array(a,float);b=np.array(b,float);d=norm(b-a);L=np.linalg.norm(b-a);v,t=lathe([(r,0),(r*.62,L*.45),(r*.08,L)],n,C);u=norm(np.cross(d,[.3,.2,.9]));w=np.cross(u,d);R=np.stack([u,d,w],1);v=v.copy();v[:,:3]=v[:,:3]@R.T+a
    for k in(3,6): v[:,k:k+3]=v[:,k:k+3]@R.T
    return v,t
TP=[(0,.27,-.12,.17),(0,.17,-.34,.135),(0,.12,-.54,.10),(0,.17,-.73,.066),(0,.30,-.86,.030)]
def tail(p):
    d=None
    for a,b in zip(TP,TP[1:]): e=cap(p,a[:3],b[:3],a[3],b[3]);d=e if d is None else smin(d,e,.04)
    return d
M['ctail']=join(mc(tail,(-.2,-.05,-.95),(.2,.48,.06),.013,GR),*[cone((0,a[1]+a[3]*.85,a[2]),(0,a[1]+a[3]*1.55+.02,a[2]-.05),.055*(a[3]/.13)**.5,GD) for a in((0,.225,-.24,.15),(0,.15,-.40,.125),(0,.12,-.55,.10),(0,.165,-.71,.07))])
UP=lambda p:smin(smin(smin(ell(p,(0,.09,.0),(.215,.185,.20)),ell(p,(0,.045,.31),(.150,.095,.30)),.10),ell(p,(0,.105,.545),(.085,.050,.06)),.05),np.minimum(ell(p,(.115,.245,.045),(.095,.10,.085)),ell(p,(-.115,.245,.045),(.095,.10,.085))),.04)
def ucol(V,N):
    m=np.clip((.004-V[:,1])/.004,0,1)[:,None]*(N[:,1:2]<-.6);C=GR*(1-m)+MOUTH*m
    for s in(-1,1): h=(np.linalg.norm((V-np.array([s*.042,.150,.575]))/np.array([.018,.03,.018]),axis=1)<1)[:,None];C=np.where(h,np.array([24,70,60.]),C)
    return C
TZ=[(.135,.10),(.148,.20),(.150,.31),(.138,.41),(.112,.50),(.062,.575)]
tee=lambda y0,y1,off:join(*[cone((s*x*.93,y0,z+off),(s*x*.97,y1*(1.25 if i in(1,4) else 1),z+off),.026,WH,7) for i,(x,z) in enumerate(TZ) for s in(-1,1)])
M['chead']=mc(lambda p:np.maximum(UP(p),-p[:,1]),(-.26,-.03,-.24),(.26,.40,.66),.0095,ucol);M['cteeu']=tee(.012,-.062,0)
JW=lambda p:smin(ell(p,(0,.0,.0),(.200,.13,.185)),ell(p,(0,-.0,.29),(.140,.075,.29)),.08)
M['cjaw']=mc(lambda p:np.maximum(JW(p),p[:,1]),(-.26,-.18,-.24),(.26,.03,.64),.0095,lambda V,N:np.where((N[:,1:2]>.6)&(V[:,1:2]>-.006),MOUTH,CR*.35+GR*.65));M['cteel']=tee(-.012,.050,-.045)
M['ctong']=mc(lambda p:ell(p,(0,.0,.27),(.085,.03,.21)),(-.12,-.05,.03),(.12,.05,.5),.01,(255,124,138.))
# scissors: pivot at 0, blades along +x
def blade(p):
    z=np.abs(p[:,2])-.012;w=np.maximum(np.maximum(-p[:,1]-.004,p[:,1]-.075*(1-np.clip(p[:,0],-.1,1)/.47)**.6 if 0 else p[:,1]-.078+.14*np.clip(p[:,0],0,1)),np.maximum(p[:,0]-.46,-p[:,0]-.10));return np.maximum(w,z)
def ring(p,cx,cy,R,r): return np.sqrt((np.sqrt(((p[:,0]-cx)*.85)**2+(p[:,1]-cy)**2)-R)**2+(p[:,2]*1.0)**2)-r
M['blade']=mc(blade,(-.14,-.04,-.03),(.50,.12,.03),.0062,(214,226,240.));M['grip']=mc(lambda p:smin(ring(p,-.29,-.075,.082,.026),cap(p,(-.05,.02,0),(-.19,-.035,0),.030),.02),(-.46,-.22,-.05),(.0,.1,.05),.0085,(240,72,72.))
M['screw']=sphere((0,0,0),(.026,.026,.03),(255,214,90),12,8)
# cactus
CG=(92,176,84);cc=lambda V,N:np.where((np.sin(np.arctan2(V[:,2],V[:,0]-(np.abs(V[:,0])>.15)*np.sign(V[:,0])*.22)*7)>.55)[:,None],np.array([66,146,74.]),np.array(CG,float))
cs=lambda p:smin(cap(p,(0,.2,0),(0,.58,0),.125),smin(smin(cap(p,(0,.33,0),(.22,.33,0),.055),cap(p,(.22,.33,0),(.22,.50,0),.058),.03),smin(cap(p,(0,.40,0),(-.21,.40,0),.05),cap(p,(-.21,.40,0),(-.21,.55,0),.053),.03),.02),.03)
g=np.random.default_rng(4);sp=[]
for i in range(46):
    a=g.uniform(-.3,3.45);y=g.uniform(.27,.64);d=np.array([np.cos(a),.1,np.sin(a)]);c=np.array([0,y,0])+d*.115;sp.append(cone(c,c+d*.075,.008,(255,250,225),4))
M['cactus']=mc(cs,(-.30,.05,-.16),(.32,.74,.16),.012,cc);M['cspin']=join(*sp,sphere((0,.72,.02),(.075,.05,.075),(255,96,150),12,8),sphere((0,.75,.03),(.03,.03,.03),(255,220,80),8,6))
M['pot']=join(lathe([(.001,0),(.15,0),(.20,.20),(.235,.20),(.235,.275),(.19,.275),(.001,.262)],28,lambda p:(222,110,70) if p[0]>.01 and p[1]<.272 else (120,78,60)))
# anvil, origin at the bottom centre
def anv(p):
    b=lambda c,s,r:(lambda e:np.linalg.norm(np.maximum(e,0),axis=1)+np.minimum(e.max(1),0)-r)(np.abs(p-np.array(c))-np.array(s)+r)
    d=smin(b((0,.06,0),(.26,.06,.15),.02),b((0,.20,0),(.12,.14,.09),.02),.07);d=smin(d,b((.02,.40,0),(.27,.10,.135),.02),.06);h=cap(p,(-.20,.42,0),(-.47,.465,0),.085,.018);return smin(d,h,.04)
M['anvil']=mc(anv,(-.52,-.02,-.18),(.32,.54,.18),.0115,(104,112,138.))
# whale: nose at -x, origin at the bottom
def wh(p):
    d=ell(p,(0,.80,0),(1.25,.80,.80));d=smin(d,cap(p,(.8,.85,0),(1.65,1.35,0),.38,.13),.35)
    for s in(-1,1): d=smin(d,ell((p-np.array([1.85,1.62,s*.30]))@q.roty(0).T,(0,0,0),(.24,.07,.34)),.12)
    return d
def wcol(V,N):
    b=np.clip((.66+.10*np.clip(V[:,0],-1.3,1.6)-V[:,1])/.02,0,1)[:,None]*(V[:,0:1]<1.25);gr=(np.sin((V[:,1:2]-.05*V[:,0:1])*62)>.72);C=np.array([72,132,214.])*(1-b)+np.where(gr,np.array([198,214,236.]),np.array([246,250,255.]))*b
    return C
M['whale']=mc(wh,(-1.35,-.05,-.9),(2.2,1.85,.9),.030,wcol);M['wfin']=mc(lambda p:ell(p,(0,-.22,0),(.16,.36,.07)),(-.2,-.62,-.1),(.2,.18,.1),.02,(60,116,196.))
M['egg']=mc(lambda p:ell(p*np.array([1+0,1,1]),(0,0,0),(.075,.098,.075)),(-.1,-.12,-.1),(.1,.12,.1),.008,(255,250,236.));M['yolk']=sphere((0,0,0),1,(255,190,40),20,12)
w=(206,146,90);w2=(178,118,70)
M['frame']=join(box((-1.62,2.2,-.10),(.13,4.4,.13),w),box((1.62,2.2,-.10),(.13,4.4,.13),w),box((0,4.40,0),(3.56,.17,.24),w2),box((0,1.42,-.17),(3.2,.10,.09),w2),box((-1.62,.05,-.1),(.30,.10,.5),w2),box((1.62,.05,-.1),(.30,.10,.5),w2))
v,t=lathe([(.001,-.035),(.095,-.035),(.075,0),(.095,.035),(.001,.035)],22,(120,130,150));M['wheel']=move((v,t),rz=np.pi/2)
M['tag']=move(lathe([(.001,-.02),(.115,-.02),(.115,.02),(.001,.021)],26,(255,250,236)),rx=np.pi/2)
F=(glob.glob('/usr/share/fonts/**/ArchivoBlack-Regular.ttf',recursive=True)+['/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'])[0]
def digit(s):
    im=Image.new('L',(200,200));ImageDraw.Draw(im).text((100,100),s,font=ImageFont.truetype(F,150),anchor='mm',fill=255);a=np.asarray(im)>127;sd=(edt(~a)-edt(a)).astype(np.float32)*.0011
    return mc(lambda p:np.maximum(map_coordinates(sd,[100-p[:,1]/.0011,100+p[:,0]/.0011],order=1,mode='nearest'),np.abs(p[:,2])-.012),(-.09,-.09,-.02),(.09,.09,.02),.0042,(70,44,52.))
for i in range(4): M['dig%d'%(i+1)]=digit(str(i+1))
M['ringr']=mc(lambda p:np.sqrt((np.sqrt(p[:,0]**2+p[:,2]**2)-1)**2+p[:,1]**2*1.0)-.115,(-1.2,-.2,-1.2),(1.2,.2,1.2),.045,lambda V,N:np.where((np.sin(np.arctan2(V[:,2],V[:,0])*11+V[:,1]*9)>.45)[:,None],np.array([190,126,66.]),np.array([246,206,140.])))
M['limb']=sphere((0,0,0),1,GR,16,10)
DYN=['rope0','rope1','rope2','rope3','stub0','stub1','stub2','stub3','rope4','armL','armR','loop']
for d in DYN: M[d]=sphere((0,0,0),.01,GR,4,3)
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<256
def tube(L,name,P,r,kind='rope',s0=0.):
    """Rebuild a tube mesh along the points P (world coordinates)."""
    P=np.asarray(P,float);n=len(P);m=9;T=norm(np.gradient(P,axis=0));up=np.array([0,0,1.])+0*T;A=norm(np.cross(T,up)+1e-6);B=np.cross(T,A);a=np.arange(m)/m*2*np.pi;N=A[:,None]*np.cos(a)[None,:,None]+B[:,None]*np.sin(a)[None,:,None]
    rr=np.broadcast_to(np.asarray(r,float),(n,));V=P[:,None]+N*rr[:,None,None]
    if kind=='rope': s=s0+np.r_[0,np.cumsum(np.linalg.norm(np.diff(P,axis=0),axis=1))];f=(s[:,None]*8.5+a[None]/(2*np.pi))%1;C=np.where((f<.24)[...,None],np.array([190,126,66.]),np.array([246,206,140.]))
    else: C=np.broadcast_to(GR,(n,m,3))
    i=np.arange(n-1)[:,None]*m;j=np.arange(m)[None];j2=(j+1)%m;t=np.concatenate([np.stack([i+j,i+j+m,i+j2+m],-1).reshape(-1,3),np.stack([i+j,i+j2+m,i+j2],-1).reshape(-1,3)]+[[[0,k,k+1] for k in range(1,m-1)],[[(n-1)*m,(n-1)*m+k+1,(n-1)*m+k] for k in range(1,m-1)]])
    p0,p1,p2=V.reshape(-1,3)[t[0]];w=np.cross(p1-p0,p2-p0)@N.reshape(-1,3)[t[0,0]]
    if w<0: t=t[:,::-1]
    v=np.ascontiguousarray(np.concatenate([V,N,N,C],-1).reshape(-1,12).astype(np.float32));t=np.ascontiguousarray(t.astype(np.int32));L.set_mesh(ID[name],len(v),v.ctypes.data_as(ct.c_void_p),len(t),t.ctypes.data_as(ct.c_void_p))
