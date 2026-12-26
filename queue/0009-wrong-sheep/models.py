"""Models for this film: the line-up room, the sheep, the wolf, the deputy, and number three."""
import os,sys,glob,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
from meshes import M,ID,ell,cap,smin,mc,join,move,box,lathe,sphere,norm,flat,blob_union,MOUTH
from PIL import Image,ImageDraw,ImageFont
from scipy.ndimage import distance_transform_edt,map_coordinates
FONT=(glob.glob('/usr/share/fonts/**/ArchivoBlack-Regular.ttf',recursive=True)+['/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'])[0]
for k in list(M):
    if k not in('ball','puff'): del M[k]
W_=np.array([255,255,255.])
M['bar']=lathe([(.001,0),(1,0),(1,1),(.001,1)],14,W_);M['knob']=sphere((0,0,0),1,W_,28,18)
def belly(A,B,y,rx,ry,z0=.02):
    A=np.array(A,float);B=np.array(B,float)
    def f(V,N): r=np.sqrt((V[:,0]/rx)**2+((V[:,1]-y)/ry)**2);t=np.where(V[:,2]>z0,np.clip((1-r)/.07,0,1),0)[:,None];return A*(1-t)+B*t
    return f
# --- sheep. Feet at 0, about 1.6 high
SKIN=(255,198,184);FACE=np.array([255,206,180.])
def curls(c,r,n,rb,k=.045,seed=1,cut=None):
    g=np.random.default_rng(seed);cs=[(*c,min(r)*.80)]
    for i in range(n):
        y=1-2*(i+.5)/n;a=i*2.39996;q=np.sqrt(1-y*y);d=np.array([q*np.cos(a),y,q*np.sin(a)])
        if cut and cut(d): continue
        cs.append((*(np.array(c)+d*np.array(r)*.86),rb*g.uniform(.88,1.14)))
    return cs
M['wool']=blob_union(curls((0,.62,0),(.43,.42,.35),46,.125),.030,(255,252,244),.0165,.06)
M['wcap']=blob_union(curls((0,1.42,.0),(.25,.15,.22),20,.085,seed=4)+[(0,1.40,0,.17)],.028,(255,252,244),.0125,.05)
M['bald']=mc(lambda p:smin(ell(p,(0,.52,0),(.25,.31,.215)),cap(p,(0,.75,0),(0,1.,.03),.12,.12),.10),(-.35,.1,-.3),(.35,1.2,.3),.013,belly(SKIN,(255,226,212),.48,.16,.20))
def shead(p):
    d=ell(p,(0,1.20,.05),(.245,.255,.225));d=smin(d,ell(p,(0,1.09,.22),(.155,.115,.13)),.07)
    for s in(-1,1): d=smin(d,cap(p,(s*.20,1.27,0),(s*.44,1.19,-.01),.062,.040),.03)
    return d
def sheadc(V,N):
    r=np.sqrt((V[:,0]/.135)**2+((V[:,1]-1.085)/.095)**2);t=np.where(V[:,2]>.2,np.clip((1-r)/.08,0,1),0)[:,None];C=FACE*(1-t)+np.array([255,232,214.])*t
    n=(np.minimum(np.hypot(V[:,0]-.045,(V[:,1]-1.125)),np.hypot(V[:,0]+.045,(V[:,1]-1.125)))<.016)&(V[:,2]>.2);return np.where(n[:,None],np.array([150,80,84.]),C)
M['shead']=mc(shead,(-.55,.9,-.25),(.55,1.55,.42),.0095,sheadc)
M['hoof']=mc(lambda p:np.maximum(ell(p,(0,.04,.03),(.095,.085,.13)),-p[:,1]),(-.13,-.03,-.14),(.13,.15,.2),.009,(96,70,86))
M['claws']=mc(lambda p:np.minimum(np.maximum(smin(ell(p,(0,.05,.02),(.12,.095,.14)),smin(cap(p,(-.06,.04,.08),(-.085,.035,.19),.045,.04),cap(p,(.06,.04,.08),(.085,.035,.19),.045,.04),.01),.03),-p[:,1]),9),(-.17,-.03,-.17),(.17,.2,.32),.0095,lambda V,N:np.where(V[:,2:3]>.175,np.array([255,250,235.]),np.array([244,112,62.])))
# --- wolf
GR=np.array([112,124,158.]);GD=np.array([78,86,122.]);GL=np.array([226,230,244.])
def cone(a,b,r,C,n=8):
    a=np.array(a,float);b=np.array(b,float);d=norm(b-a);L=np.linalg.norm(b-a);v,t=lathe([(r,0),(r*.62,L*.45),(r*.08,L)],n,C);u=norm(np.cross(d,[.3,.2,.9]));w=np.cross(u,d);R=np.stack([u,d,w],1);v=v.copy();v[:,:3]=v[:,:3]@R.T+a
    for k in(3,6): v[:,k:k+3]=v[:,k:k+3]@R.T
    return v,t
def wb(p):
    d=smin(ell(p,(0,.66,0),(.27,.34,.22)),cap(p,(0,.9,.0),(0,1.12,.03),.17,.15),.10)
    for s in(-1,1): d=smin(d,cap(p,(s*.13,.40,0),(s*.15,.06,.0),.10,.065),.05);d=smin(d,cap(p,(s*.15,.05,0),(s*.16,.045,.14),.062,.055),.03)
    return np.maximum(d,-p[:,1])
M['wbody']=mc(wb,(-.4,-.04,-.3),(.4,1.32,.3),.0125,belly(GR,GL,.66,.165,.30))
def tail(p): return smin(smin(cap(p,(0,.42,-.16),(0,.36,-.42),.05,.12),cap(p,(0,.36,-.42),(0,.58,-.66),.13,.085),.05),cap(p,(0,.58,-.66),(0,.76,-.72),.085,.012),.04)
M['wtail']=mc(tail,(-.2,.15,-.9),(.2,.85,-.05),.012,lambda V,N:np.where(V[:,1:2]>.60,GL,GR))
def wup(p):
    d=ell(p,(0,.13,-.02),(.235,.215,.225));d=smin(d,cap(p,(0,.085,.12),(0,.055,.50),.135,.085),.06)
    for s in(-1,1): d=smin(d,cap(p,(s*.125,.26,-.03),(s*.185,.56,-.07),.085,.012),.03);d=smin(d,cap(p,(s*.19,.06,-.03),(s*.33,-.03,-.07),.07,.012),.03)
    return np.maximum(d,-(p[:,1]+.02+.25*np.clip(-p[:,2],0,1)))
def wupc(V,N):
    C=np.where((V[:,1:2]<.075)&(V[:,2:3]>.02),GL,GR);C=np.where((V[:,1:2]>.33)&(N[:,2:3]>.55),np.array([240,150,170.]),C);C=np.where((N[:,1:2]<-.9)&(V[:,2:3]>.0),MOUTH,C);return C
M['whead']=mc(wup,(-.42,-.12,-.3),(.42,.64,.64),.0100,wupc)
M['wnose']=sphere((0,.135,.555),(.062,.050,.050),(46,36,58),20,14)
M['wjaw']=mc(lambda p:np.maximum(smin(cap(p,(0,-.03,-.02),(0,-.035,.42),.125,.068),ell(p,(0,-.06,0),(.17,.10,.14)),.05),p[:,1]+.02),(-.25,-.22,-.2),(.25,.05,.55),.0095,lambda V,N:np.where((N[:,1:2]>.9),MOUTH,GL*.96))
tt=(255,252,238)
M['wteeu']=join(*[cone((s*x,-.005,z),(s*x*.98,-L,z+.01),.030,tt) for s in(-1,1) for x,z,L in((.045,.545,.075),(.082,.47,.125),(.095,.38,.075),(.108,.29,.075),(.118,.20,.07))])
M['wteel']=join(*[cone((s*x,-.03,z),(s*x*.98,-.03+L,z),.026,tt) for s in(-1,1) for x,z,L in((.038,.45,.075),(.062,.37,.10),(.078,.28,.07),(.09,.19,.065))])
# --- the deputy: a dog's head worn like a helmet
BR=np.array([190,122,70.]);BL=np.array([250,226,190.])
def dh(p):
    d=ell(p,(0,1.23,.02),(.31,.31,.285));d=smin(d,ell(p,(0,1.10,.30),(.175,.125,.20)),.07);return np.maximum(d,.965-p[:,1])
def dhc(V,N):
    C=np.tile(BR,(len(V),1));m=(V[:,2]>.17)&(V[:,1]<1.17+.0*V[:,0])&(np.abs(V[:,0])<.18);C=np.where(m[:,None],BL,C);b=np.hypot(V[:,0]-.125,V[:,1]-1.31)<.105;return np.where((b&(V[:,2]>0))[:,None],BL,C)
M['dhead']=mc(dh,(-.4,.92,-.36),(.4,1.62,.58),.0105,dhc);M['dnose']=sphere((0,1.165,.49),(.068,.052,.048),(60,40,56),20,14)
M['dear']=mc(lambda p:smin(cap(p,(0,0,0),(.12,-.10,0),.055,.07),cap(p,(.12,-.10,0),(.15,-.34,.02),.07,.085),.04),(-.1,-.48,-.12),(.28,.1,.14),.011,(136,80,52.))
def cap_():
    N_=(52,72,150);a=lathe([(.001,.0),(.27,0),(.275,.08),(.36,.17),(.35,.215),(.18,.25),(.001,.255)],32,N_);b=mc(lambda p:np.maximum(ell(p,(0,.0,.20),(.25,.035,.22)),-(p[:,2]-.12)),(-.3,-.06,.08),(.3,.06,.46),.011,(34,42,92))
    return join(a,b,move(sphere((0,0,0),(.062,.070,.02),(255,212,70),16,10),(0,.13,.315),rx=-.35))
M['hat']=cap_()
M['suit']=mc(lambda p:smin(ell(p,(0,.55,0),(.29,.34,.25)),cap(p,(0,.78,0),(0,1.,.02),.17,.16),.10),(-.38,.12,-.34),(.38,1.22,.34),.013,belly(BR,BL,.52,.18,.23))
def star():
    a=np.arange(10)*np.pi/5+np.pi/2;r=np.where(np.arange(10)%2,.045,.10);V=[[0,0,.03]]+[[q*np.cos(x),q*np.sin(x),0] for x,q in zip(a,r)];return flat(V,[[0,1+i,1+(i+1)%10] for i in range(10)],(255,212,70))
M['star']=star()
# --- number three. Local height about 2.3
OR=np.array([242,108,60.]);OD=np.array([196,62,56.]);OL=np.array([255,226,150.])
def strip(V): return (np.sin(V[:,2]*13+V[:,1]*5)>.55)&(V[:,1]>.0)
def rb_(p):
    d=smin(ell(p,(0,.98,.02),(.43,.50,.46)),cap(p,(0,1.25,.12),(0,1.72,.20),.31,.25),.14);d=smin(d,cap(p,(0,.80,-.30),(0,.52,-.95),.30,.15),.12);d=smin(d,cap(p,(0,.52,-.95),(0,.66,-1.6),.15,.02),.08)
    for s in(-1,1):
        d=smin(d,ell(p,(s*.33,.62,.02),(.20,.34,.28)),.06);d=smin(d,cap(p,(s*.36,.40,-.06),(s*.37,.10,.0),.13,.11),.05);d=smin(d,ell(p,(s*.38,.07,.12),(.17,.10,.24)),.04)
    return np.maximum(d,-p[:,1])
def rbc(V,N):
    r=np.sqrt((V[:,0]/.27)**2+((V[:,1]-1.05)/.55)**2);C=np.where((strip(V)&(V[:,2]<.1))[:,None],OD,OR);t=((r<1)&(V[:,2]>.2))[:,None];return np.where(t,np.where((np.sin(V[:,1:2]*36)>.9),OL*.86,OL),C)
M['rbody']=join(mc(rb_,(-.65,-.04,-1.75),(.65,2.05,.62),.024,rbc),*[cone((s*(.38+x),.07,.32),(s*(.38+x),.03,.46),.05,tt) for s in(-1,1) for x in(-.09,0,.09)],*[cone((0,y,z),(0,y+.17,z-.10),.09,OD,6) for y,z in((1.80,-.05),(1.52,-.22),(1.32,-.40),(1.05,-.58),(.80,-.80),(.66,-1.05))])
def ru(p):
    d=smin(ell(p,(0,.20,-.02),(.31,.27,.32)),cap(p,(0,.15,.15),(0,.13,.74),.235,.20),.08)
    for s in(-1,1): d=smin(d,ell(p,(s*.17,.40,.12),(.12,.10,.15)),.05);d=smin(d,ell(p,(s*.09,.30,.84),(.055,.05,.06)),.04)
    return np.maximum(d,-(p[:,1]+.02))
M['rhead']=mc(ru,(-.42,-.08,-.40),(.42,.58,1.0),.0155,lambda V,N:np.where((N[:,1:2]<-.9),MOUTH,np.where((np.sin(V[:,2]*13+1)>.6)[:,None]&(V[:,1:2]>.30),OD,OR)))
M['rjaw']=mc(lambda p:np.maximum(smin(cap(p,(0,-.02,.0),(0,-.02,.68),.21,.165),ell(p,(0,-.06,-.02),(.27,.17,.24)),.05),p[:,1]+.02),(-.36,-.30,-.32),(.36,.05,.92),.0145,lambda V,N:np.where((N[:,1:2]>.9),MOUTH,OL))
M['rteeu']=join(*[cone((s*x,0,z),(s*x*.98,-L,z+.02),.052,tt) for s in(-1,1) for x,z,L in((.06,.91,.15),(.15,.84,.21),(.19,.72,.14),(.205,.60,.18),(.215,.48,.13),(.22,.36,.15),(.225,.25,.11))])
M['rteel']=join(*[cone((s*x,-.03,z),(s*x*.98,-.03+L,z),.045,tt) for s in(-1,1) for x,z,L in((.05,.80,.13),(.12,.72,.17),(.15,.60,.12),(.165,.48,.14),(.175,.36,.11))])
M['tong']=mc(lambda p:ell(p,(0,0,.33),(.12,.045,.33)),(-.16,-.08,-.05),(.16,.08,.72),.014,(255,116,130))
# --- room
WZ=-1.7;P=[box((0,4,WZ-.1),(16,12,.2),(222,240,226))]
for i in range(17): y=.4+i*.42;P.append(box((0,y,WZ),(16,.020 if i%2 else .042,.012),(150,196,190)))
P+=[box((0,.14,WZ+.05),(16,.34,.12),(96,150,160))];M['wall']=join(*P)
P=[]
for j in range(14):
    for i in range(-10,10): P.append(box((i*.7+.35,-.05,WZ+.35+j*.7),(.685,.1,.685),(98,116,164) if (i+j)%2 else (84,100,148)))
P.append(box((0,-.10,3),(16,.1,11),(56,66,108)));M['floor']=join(*P)
PH=.85
M['plat']=join(box((0,PH/2-.05,0),(3.5,PH-.10,1.0),(255,190,64)),box((0,PH-.05,0),(3.64,.10,1.14),(255,226,130)))
def glyph(ch,h=.40,th=.035):
    n=200;im=Image.new('L',(n,n),0);ImageDraw.Draw(im).text((n/2,n/2),ch,font=ImageFont.truetype(FONT,170),anchor='mm',fill=255);a=np.asarray(im)>127;d=(distance_transform_edt(~a)-distance_transform_edt(a))*h/125.
    def f(p): u=p[:,0]*125/h+n/2;v=n/2-p[:,1]*125/h;return np.maximum(map_coordinates(d,[v,u],order=1,mode='nearest'),np.abs(p[:,2])-th)
    return mc(f,(-h*.6,-h*.7,-th*2),(h*.6,h*.7,th*2),h/42,(64,48,92))
for c in '123': M['n'+c]=glyph(c)
M['card']=box((0,0,0),(.52,.54,.05),(255,255,250))
# floor lamp on a rail, seen from behind. Origin = axle
M['lamp']=join(move(lathe([(.001,-.24),(.13,-.23),(.19,-.12),(.21,.10),(.27,.24),(.24,.24),(.20,.12),(.001,.10)],30,(232,72,84)),(0,0,0),rx=-np.pi/2-.55),*[move(sphere((0,0,0),(.03,.03,.03),(255,220,120),10,8),(s*.215,0,0)) for s in(-1,1)])
M['lbase']=join(box((0,-.34,0),(.46,.10,.34),(74,62,104)),*[box((s*.235,-.15,0),(.04,.36,.08),(74,62,104)) for s in(-1,1)],*[move(lathe([(.001,-.03),(.075,-.03),(.075,.03),(.001,.03)],16,(40,34,60)),(s*.15,-.40,.17),rx=np.pi/2) for s in(-1,1)])
M['rail']=join(box((0,.02,-.12),(9,.04,.05),(180,190,214)),box((0,.02,.12),(9,.04,.05),(180,190,214)))
M['clip']=join(box((0,0,0),(.17,.30,.11),(70,200,214)),box((0,.18,0),(.20,.07,.09),(232,238,250)),*[cone((x,.21,0),(x,.30,0),.022,(232,238,250),6) for x in(-.08,-.04,0,.04,.08)])
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<256
