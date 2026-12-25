"""Props for the start pictures (own models)."""
import os,sys
HERE=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[HERE,HERE+'/../../tools/toon',HERE+"/../0002-hungry-duck"]
import numpy as np, math
import meshes as m
from meshes import mc,cap,ell,smin,sphere,join,move,lathe,box,M,ID,norm
def curve(p,pts,rs,k):
    d=None
    for a,b,ra,rb in zip(pts,pts[1:],rs,rs[1:]):
        e=cap(p,a,b,ra,rb); d=e if d is None else smin(d,e,k)
    return d
CH=[(0,.98,0),(.02,.80,0),(.06,.58,0),(.15,.36,0),(.30,.17,0),(.50,.07,0)];CR=[.20,.235,.215,.165,.105,.022]
M['chili']=mc(lambda p:curve(p,CH,CR,.05),(-.32,-.05,-.32),(.62,1.25,.32),.016,(240,44,40.))
M['cstem']=mc(lambda p:smin(ell(p,(0,1.13,0),(.20,.075,.20)),curve(p,[(0,1.12,0),(-.02,1.28,0),(-.12,1.42,0)],[.06,.045,.055],.03),.05),(-.3,.95,-.3),(.3,1.55,.3),.014,(92,176,72.))
def rbox(p,h,r): q=np.abs(p)-(h-r); return np.linalg.norm(np.maximum(q,0),axis=1)+np.minimum(q.max(1),0)-r
def icec(V,N):
    c=np.tile(np.array([150,216,250.]),(len(V),1)); e=(np.abs(V-np.array([0,.5,0]))>.40).sum(1)>=2; c[e]=(226,247,255)
    s=((V[:,0]+V[:,1]*.9)%1.0); g=(np.abs(N).max(1)>.95)&(((s>.18)&(s<.27))|((s>.33)&(s<.37))); c[g]=(236,250,255); return c
M['ice']=mc(lambda p:rbox(p-np.array([0,.5,0]),np.array([.5,.5,.5]),.09),(-.56,-.06,-.56),(.56,1.06,.56),.018,icec)
M['ball0']=mc(lambda p:smin(ell(p,(0,.62,0),(.46,.52,.46)),cap(p,(0,.10,0),(0,.02,0),.055,.03),.10),(-.55,-.05,-.55),(.55,1.2,.55),.018,(255,84,130.))
M['bknot']=mc(lambda p:np.maximum(cap(p,(0,.02,0),(0,-.09,0),.030,.085),-(p[:,1]+.085)),(-.12,-.12,-.12),(.12,.07,.12),.008,(235,60,108.))
M['string']=mc(lambda p:curve(p,[(0,-.08,0),(.05,-.30,0),(-.04,-.52,0),(.05,-.76,0),(.0,-1.0,0)],[.012]*5,.02),(-.1,-1.05,-.05),(.12,-.02,.05),.007,(255,255,255.))
def disco():
    v,t=sphere((0,0,0),1,(200,210,230),48,32); P=[];T=[];N=[];K=[];g=np.random.default_rng(3);nv=15
    col=[(236,242,255),(196,206,232),(255,170,214),(150,226,255),(255,232,140),(190,170,255),(224,232,250),(210,220,244)]
    for i in range(nv):
        a0=math.pi*(i+.06)/nv;a1=math.pi*(i+.94)/nv;n=max(4,int(round(2*nv*math.sin(math.pi*(i+.5)/nv))))
        for j in range(n):
            b0=2*math.pi*(j+.06)/n;b1=2*math.pi*(j+.94)/n;b=len(P);q=[(math.sin(a)*math.cos(c),math.cos(a),math.sin(a)*math.sin(c)) for a,c in((a0,b0),(a0,b1),(a1,b1),(a1,b0))]
            nn=norm(np.mean(q,0));c=col[g.integers(len(col))] if g.random()<.75 else (255,255,255)
            for x in q: P.append(np.array(x)*1.012);N.append(nn);K.append(c)
            T+=[[b,b+1,b+2],[b,b+2,b+3]]
    P=np.array(P);N=np.array(N);T=np.array(T);a,b,c=P[T[:,0]],P[T[:,1]],P[T[:,2]];s=np.einsum('ij,ij->i',np.cross(b-a,c-a),N[T[:,0]])
    if s.mean()<0:T=T[:,::-1]
    tiles=np.concatenate([P,N,N,np.array(K,float)],1).astype(np.float32),T.astype(np.int32)
    core=sphere((0,0,0),1.0,(96,100,136),48,32);capc=lathe([(.001,1.10),(.12,1.10),(.14,1.0),(.14,.96)],16,(150,154,186));ring=lathe([(.03,1.1),(.045,1.13),(.03,1.17),(.012,1.13),(.03,1.1)],12,(170,174,206))
    return core,tiles,join(capc,ring)
M['dcore'],M['dtile'],M['dcap']=disco()
def cactus(p):
    d=cap(p,(0,.42,0),(0,1.12,0),.235,.215); d=smin(d,cap(p,(.15,.70,0),(.42,.74,0),.105,.105),.05); d=smin(d,cap(p,(.42,.74,0),(.44,1.02,0),.105,.10),.05); d=smin(d,cap(p,(-.15,.55,0),(-.38,.60,0),.095,.095),.05); return smin(d,cap(p,(-.38,.60,0),(-.40,.82,0),.095,.09),.05)
M['cact']=mc(cactus,(-.62,.1,-.32),(.68,1.42,.32),.017,(96,190,98.))
def spikes():
    g=np.random.default_rng(5);V,T=M['cact'];o=[];pts=[]
    for i in g.permutation(len(V)):
        p=V[i,:3]
        if p[1]<.40 or V[i,5]<-.35 or any(np.linalg.norm(p-q)<.135 for q in pts): continue
        pts.append(p);n=V[i,3:6];u=norm(np.cross(n,[.3,1,.2]));w=np.cross(n,u);b=.017;L=.085
        P=[p+u*b,p-u*.5*b+w*.87*b,p-u*.5*b-w*.87*b,p+n*L];o.append((np.concatenate([np.array(P),np.tile(n,(4,1)),np.tile(n,(4,1)),np.tile([255,250,226.],(4,1))],1).astype(np.float32),np.array([[0,1,3],[1,2,3],[2,0,3]],np.int32)))
        if len(o)>=70:break
    return join(*o)
M['cspk']=spikes()
M['pot']=lathe([(.001,0),(.25,0),(.33,.36),(.39,.36),(.39,.47),(.34,.47),(.33,.43),(.001,.43)],32,lambda p:(214,112,70) if p[1]<.44 else (130,86,60))
for i,k in enumerate(M): ID[k]=i
