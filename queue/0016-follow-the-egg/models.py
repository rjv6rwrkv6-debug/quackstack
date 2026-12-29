"""Models for this film: the raccoon who runs the cup game, the bird behind him, and one table, one cup and one egg that are used at two sizes."""
import os,sys,glob,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
from meshes import M,ID,ell,cap,smin,mc,join,move,box,lathe,sphere,norm,flat
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import distance_transform_edt,map_coordinates
from scipy.spatial import cKDTree
FONT=(glob.glob('/usr/share/fonts/**/ArchivoBlack-Regular.ttf',recursive=True)+['/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'])[0]
for k in list(M):
    if k not in('ball','puff'): del M[k]
W_=np.array([255,255,255.]);A=lambda *a:np.array(a,float)
st=lambda a,b,x:(lambda u:u*u*(3-2*u))(np.clip((x-a)/(b-a),0,1))[:,None]
M['knob']=sphere((0,0,0),1,W_,28,18)
# --- the cup, upside down: .40 high, .19 wide at the mouth, open below
RED=A(238,52,62);CRM=A(255,240,208)
def cup():
    o=[(.176,.0),(.190,.006),(.194,.020),(.188,.034),(.179,.040)];z=np.linspace(.046,.372,34);o+=[(.178-.046*(y/.38),y) for y in z]+[(.126,.388),(.112,.398),(.06,.402),(.0008,.403)]
    i=[(.0008,.372),(.10,.370),(.116,.355),(.158,.05),(.166,.0),(.176,.0)]
    c=lambda p:CRM if (p[1]<.042 or .145<p[1]<.235) else RED
    return join(lathe(o,56,c),move(lathe(i,56,(120,24,44))))
M['cup']=cup()
# --- the table: top at y=0, .62 high, digits on the front
def glyph(ch,h,th,col,step=.0045,n=300):
    im=Image.new('L',(n,n),0);ImageDraw.Draw(im).text((n/2,n/2),ch,font=ImageFont.truetype(FONT,220),anchor='mm',fill=255);a=np.asarray(im)>127;d=distance_transform_edt(~a)-distance_transform_edt(a);k=h/160.
    f=lambda p:np.maximum(map_coordinates(d,[n/2-p[:,1]/k,n/2+p[:,0]/k],order=1,mode='nearest')*k,np.abs(p[:,2])-th);w=h*.75;return mc(f,(-w,-w,-th*2.4),(w,w,th*2.4),step,col)
SX=.52
def table():
    P=[];B=[(255,196,84),(250,184,70),(255,204,98),(247,180,66),(255,198,88)];zz=np.linspace(-.47,.47,6)
    for i in range(5): P.append(box((0,-.035,(zz[i]+zz[i+1])/2),(1.70,.07,.94/5-.006),B[i]))
    P+=[box((0,-.036,0),(1.69,.066,.93),(196,120,40)),box((0,-.345,0),(1.58,.55,.84),(112,74,190))]
    for i in range(3): P+=[box(((i-1)*SX,-.335,.425),(.33,.37,.022),(255,244,220)),move(glyph('123'[i],.20,.010,(70,40,130)),((i-1)*SX,-.335,.442))]
    return join(*P)
M['table']=table()
# --- the egg, and the speckles it shares with somebody
TEAL=A(44,196,196);TLT=A(84,222,214);OR=A(255,150,52)
def speck(V,pts,r,e=.16): d,i=cKDTree(pts).query(V);rr=r*(.62+.75*((i*37)%11)/10);return np.clip((rr-d)/(r*e)+.5,0,1)[:,None]
g=np.random.default_rng(4);q=norm(g.standard_normal((400,3)));keep=[]
for v in q:
    if all(np.linalg.norm(v-w)>.50 for w in keep): keep.append(v)
def egg():
    v,t=sphere((0,0,0),1,W_,90,60);v=v.copy();n=v[:,:3].copy();s=speck(n,np.array(keep),.15);y=n[:,1];w=1-.13*y;v[:,0]*=.082*w;v[:,2]*=.082*w;v[:,1]=y*.108+.108;v[:,9:12]=TLT*(1-s)+OR*s;return v,t
M['egg']=egg()
# --- raccoon, feet at 0, 1.35 high
GR=A(150,146,176);GD=A(96,88,124);DK=A(58,48,82);WH=A(250,246,250)
M['rbody']=mc(lambda p:smin(ell(p,(0,.46,0),(.335,.42,.29)),ell(p,(0,.80,0),(.21,.16,.19)),.10),(-.4,.02,-.35),(.4,1.0,.35),.0115,lambda V,N:(lambda t:GR*(1-t)+A(224,220,234)*t)(np.where(V[:,2]>.03,np.clip((1-np.hypot(V[:,0]/.22,(V[:,1]-.46)/.31))/.07,0,1),0)[:,None]))
def rhead(p):
    d=ell(p,(0,.02,0),(.345,.265,.275));q=p.copy();q[:,0]=np.abs(q[:,0])
    d=smin(d,cap(q,(.25,-.05,.02),(.43,-.10,-.02),.12,.018),.06);d=smin(d,cap(q,(.24,-.12,.04),(.38,-.20,.0),.09,.014),.04)
    d=smin(d,np.maximum(cap(q,(.21,.20,-.02),(.285,.345,-.03),.105,.062),np.abs(q[:,2]+.02)-.075),.03);return smin(d,ell(p,(0,-.075,.235),(.135,.092,.135)),.05)
def rheadc(V,N):
    x=np.abs(V[:,0]);y=V[:,1];z=V[:,2];C=np.tile(GR,(len(V),1));f=(z>.02)|((y>.2)&(z>-.02)&(N[:,2]>.2))
    def put(C,t,c): t=np.where(f,t,0)[:,None];return C*(1-t)+c*t
    sf=lambda d:np.clip(.5-d/.012,0,1)
    C=put(C,sf(np.hypot((x-.17)/1.75,(y-.125+.18*(x-.17))/1.0)-.115),WH);C=put(C,sf(np.minimum(np.hypot(x/1.5,(y+.09))-.135,np.hypot((x-.27)/1.4,(y+.14)/.8)-.10)),WH)
    C=put(C,sf(np.minimum(np.hypot((x-.150)/1.15,(y-.035))-.118,np.hypot((x-.275)/1.35,(y+.035)/.72)-.090)),DK);C=put(C,sf(np.hypot(x/.45,(y-.14)/1.6)-.075),GD)
    return put(C,sf(np.hypot(x-.262,y-.285)-.050),A(255,170,176))
M['rhead']=mc(rhead,(-.5,-.30,-.32),(.5,.46,.42),.0092,rheadc)
M['nose']=mc(lambda p:smin(ell(p,(0,.01,0),(.050,.030,.034)),ell(p,(0,-.012,.0),(.028,.028,.028)),.015),(-.07,-.06,-.05),(.07,.06,.05),.005,(48,36,62))
def bow(p): q=p.copy();q[:,0]=np.abs(q[:,0]);return smin(np.maximum(cap(q,(.03,0,0),(.125,0,0),.018,.080),np.abs(q[:,2])-.032),ell(p,(0,0,.012),(.036,.036,.036)),.006)
M['bow']=mc(bow,(-.23,-.11,-.06),(.23,.11,.07),.0065,W_)
HP=A(96,52,168);HY=A(255,206,64)
pi_=np.pi/2-1e-4
M['hat']=lathe([(.001,-.012),(.20,-.012),(.285,.0),(.300,.018),(.285,.030),(.205,.026),(.196,.032),(.196,.075),(.196,.080)]+[(.196*np.cos(a)**.62+.0005,.080+.170*np.sin(a)) for a in np.linspace(.05,pi_,22)],48,lambda p:HY if .03<p[1]<.078 and p[0]<.2 else HP)
def grip(L,r,n):   # a hand that holds a cup from above: palm on the lid, fingers down the side
    def f(p):
        d=ell(p,(0,.045,0),(.118,.062,.112))
        for i in range(n): a=(i-(n-1)/2)*(.62 if n==3 else .52);s,c=np.sin(a),np.cos(a);d=smin(d,cap(p,(s*.085,.040,c*.085),(s*.158,-L,c*.158),r,r*.86),.022)
        return smin(d,cap(p,(0,.05,-.07),(0,-.05,-.155),r,r*.9),.03)
    return f
M['paw']=mc(grip(.075,.040,3),(-.24,-.16,-.24),(.24,.14,.24),.0085,DK)
M['wing']=mc(grip(.155,.046,4),(-.26,-.25,-.26),(.26,.14,.26),.0085,lambda V,N:TEAL*(1-st(-.05,-.09,V[:,1]))+A(20,140,160)*st(-.05,-.09,V[:,1]))
# --- the bird, the same size as the raccoon here
def bbody(p): return smin(ell(p,(0,.52,0),(.43,.50,.37)),ell(p,(0,1.02,.01),(.315,.30,.285)),.16)
def pack(n,r,seed,lo,hi):
    g=np.random.default_rng(seed);o=[]
    while len(o)<n:
        c=g.uniform(lo,hi,(4000,3));c=c[np.abs(bbody(c))<.006]
        for v in c:
            if len(o)<n and all(np.linalg.norm(v-w)>r for w in o[-900:]): o.append(v)
        r*=.985
    return np.array(o)
BS=pack(330,.105,3,(-.5,0,-.45),(.5,1.4,.45));BS=BS[~((np.hypot(BS[:,0]/1.35,BS[:,1]-1.04)<.21)&(BS[:,2]>0))]
M['bbody']=mc(bbody,(-.5,-.02,-.45),(.5,1.40,.45),.0068,lambda V,N:(lambda s:TEAL*(1-s)+OR*s)(speck(V,BS,.026,.42)))
M['bbu']=mc(lambda p:np.maximum(smin(ell(p,(0,.0,.03),(.125,.085,.10)),cap(p,(0,.01,.06),(0,-.045,.21),.055,.012),.05),-(p[:,1]+.030-.0*p[:,2])-.6*np.clip(p[:,2]-.08,0,1)),(-.16,-.14,-.10),(.16,.12,.26),.0075,(255,166,50))
M['bbl']=mc(lambda p:np.maximum(ell(p,(0,-.02,.03),(.105,.062,.115)),p[:,1]+.02),(-.14,-.10,-.10),(.14,.02,.17),.007,(236,122,34))
def plume(p): return np.maximum(smin(cap(p,(0,-.03,0),(.0,.16,-.02),.018,.030),ell(p,(0,.21,-.03),(.062,.078,.045)),.03),-9+0*p[:,0])
M['plume']=mc(plume,(-.09,-.06,-.1),(.09,.31,.05),.0065,lambda V,N:TEAL*(1-st(.12,.15,V[:,1]))+A(255,92,120)*st(.12,.15,V[:,1]))
def tubemesh(P,r,col,seg=18):   # col: one color, or one per ring
    P=np.asarray(P,float);n=len(P);r=np.broadcast_to(np.asarray(r,float),(n,));t=norm(np.gradient(P,axis=0));u=np.zeros_like(P);v0=np.array([.02,.03,1.])
    for i in range(n): v0=v0-t[i]*(v0@t[i]);v0=v0/(np.linalg.norm(v0)+1e-9);u[i]=v0
    w=np.cross(t,u);a=np.linspace(0,2*np.pi,seg,endpoint=False);N=np.cos(a)[None,:,None]*u[:,None]+np.sin(a)[None,:,None]*w[:,None];V=P[:,None]+N*r[:,None,None]
    dr=np.gradient(r)/np.maximum(np.linalg.norm(np.gradient(P,axis=0),axis=1),1e-6);N=norm(N-t[:,None]*np.clip(dr,-3,3)[:,None,None]);col=np.broadcast_to(np.asarray(col,float),(n,3));K=np.repeat(col,seg,0)
    V=V.reshape(-1,3);N=N.reshape(-1,3);i=np.arange(n-1)[:,None]*seg;j=np.arange(seg)[None];k=(j+1)%seg;a0=(i+j).ravel();a1=(i+k).ravel();T=np.concatenate([np.stack([a0,a1,a1+seg],1),np.stack([a0,a1+seg,a0+seg],1)])
    b=len(V);V=np.concatenate([V,P[:1],P[-1:]]);N=np.concatenate([N,-t[:1],t[-1:]]);K=np.concatenate([K,col[:1],col[-1:]]);jj=np.arange(seg);kk=(jj+1)%seg
    T=np.concatenate([T,np.stack([np.full(seg,b),kk,jj],1),np.stack([np.full(seg,b+1),(n-1)*seg+jj,(n-1)*seg+kk],1)]);return np.concatenate([V,N,N,K],1).astype(np.float32),T.astype(np.int32)
NT=10
for i in range(NT): M['tube%d'%i]=tubemesh([[0,0,0],[0,.5,0],[0,1,0]],1,W_)
def tent():    # the inside of a big top: stripes that meet at a point
    n=30;V=[];F=[];C=[];top=A(0,34,-40);g0=A(150,34,92);g1=A(255,214,150)
    for i in range(n):
        a0,a1=[(j/n-.5)*2.6 for j in(i,i+1)];c=(g0,g1)[i%2]
        for k in range(30):
            q=[]
            for a,u in((a0,k/30),(a1,k/30),(a1,(k+1)/30),(a0,(k+1)/30)): e=A(np.sin(a)*46,-34,-40);q.append(e*(1-u)+(top+A(np.sin(a)*1.0,0,0))*u)
            b=len(V);V+=q;F.append([b,b+1,b+2,b+3]);C.append(tuple(c*(1.18-.017*k)))
    return flat(V,F,C)
M['tent']=tent()
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<256
if __name__=='__main__':
    for k,(v,t) in M.items(): print(k,len(v),len(t),end=' | ')
