"""Models for this film: the ant, the rhinoceros beetle, and everything they lift. All built from formulas, facing +z."""
import os,sys,glob,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
from meshes import M,ID,ell,cap,smin,mc,join,move,box,lathe,sphere,norm,flat,MOUTH
FONT=(glob.glob('/usr/share/fonts/**/ArchivoBlack-Regular.ttf',recursive=True)+['/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'])[0]
for k in list(M):
    if k not in('ball','puff','crown','trunk','house0','house1','cl0','cl1','cl2','bld1','bld3','mt0','crumb'): del M[k]
W_=np.array([255,255,255.]);A=lambda *c:np.array(c,float)
def rb(p,c,s,r): e=np.abs(p-A(*c))-A(*s)+r;return np.linalg.norm(np.maximum(e,0),axis=1)+np.minimum(e.max(1),0)-r
M['seg']=mc(lambda p:cap(p,(0,0,0),(0,1,0),.16,.16),(-.2,-.2,-.2),(.2,1.2,.2),.035,W_)
M['blob']=sphere((0,0,0),1,W_,40,26)
M['lid']=mc(lambda p:np.maximum(np.linalg.norm(p,axis=1)-1.06,-p[:,1]),(-1.2,-.1,-1.2),(1.2,1.2,1.2),.07,W_)
# --- ant: 1.15 high, cherry red
RE=A(236,62,74);RL=A(255,140,120);RD=A(196,38,62)
def antb(p):
    d=smin(ell(p,(0,.44,.0),(.135,.17,.125)),cap(p,(0,.55,0),(0,.66,.02),.075,.075),.05)
    return d
M['antb']=mc(antb,(-.2,.2,-.2),(.2,.8,.2),.0085,RE)
M['abd']=mc(lambda p:ell(p,(0,0,-.24),(.215,.20,.27)),(-.26,-.24,-.55),(.26,.24,.06),.0105,lambda V,N:np.where(np.sin((V[:,2:3]+.24)*30)>.55,RD,RE))
def anth(p):
    d=ell(p,(0,.16,.02),(.315,.265,.265));return smin(d,ell(p,(0,.06,.12),(.20,.145,.19)),.07)
def anthc(V,N):
    r=np.sqrt((V[:,0]/.17)**2+((V[:,1]-.035)/.095)**2);t=np.where(V[:,2]>.1,np.clip((1-r)/.10,0,1),0)[:,None];return RE*(1-t)+RL*t
M['anth']=mc(anth,(-.38,-.14,-.3),(.38,.48,.38),.0095,anthc)
# --- beetle: 1.8 high, purple, gold horn and belt
PU=A(126,76,214);PD=A(88,46,168);PLV=A(222,206,255);GO=A(255,196,52)
def btb(p):
    d=ell(p,(0,.80,0),(.60,.62,.47));d=smin(d,ell(p,(0,1.08,.03),(.66,.36,.42)),.12);d=smin(d,ell(p,(0,1.44,.12),(.40,.32,.34)),.10);return d
def btc(V,N):
    r=np.sqrt((V[:,0]/.40)**2+((V[:,1]-.78)/.47)**2);t=np.where(V[:,2]>.05,np.clip((1-r)/.05,0,1),0)[:,None];b=np.where(np.sin(V[:,1:2]*30+1.1)>.90,PLV*.80,PLV);C=PU*(1-t)+b*t
    return np.where((V[:,2:3]<-.10),PD,C)
M['btb']=mc(btb,(-.75,.1,-.55),(.75,1.85,.55),.0185,btc)
M['belt']=join(mc(lambda p:np.maximum(ell(p,(0,.80,0),(.635,.655,.505)),np.abs(p[:,1]-.44)-.075),(-.7,.3,-.56),(.7,.6,.56),.019,(74,44,70)),move(sphere((0,0,0),(.17,.13,.06),GO,28,16),(0,.44,.44)))
def horn(p):
    d=cap(p,(0,0,0),(0,.20,.24),.135,.10);d=smin(d,cap(p,(0,.20,.24),(0,.52,.30),.10,.075),.05)
    for s in(-1,1): d=smin(d,cap(p,(0,.50,.30),(s*.17,.72,.26),.07,.022),.04)
    return d
M['horn']=mc(horn,(-.26,-.15,-.16),(.26,.80,.46),.0115,lambda V,N:GO*(.80+.20*np.clip(V[:,1:2]/.5,0,1)))
M['foot']=mc(lambda p:np.maximum(ell(p,(0,.02,.07),(.17,.13,.24)),-p[:,1]),(-.2,-.03,-.2),(.2,.18,.34),.014,W_)
M['fist']=mc(lambda p:smin(ell(p,(0,.0,0),(.19,.17,.17)),cap(p,(-.10,-.02,.12),(.10,-.02,.12),.07,.07),.04),(-.25,-.22,-.22),(.25,.22,.24),.0125,W_)
# teeth: a clenched grin, unit half width 1
def teeth():
    P=[]
    for i in range(6):
        for j in(0,1): P.append(mc(lambda p:rb(p,(0,0,0),(.155,.22,.10),.06),(-.2,-.27,-.15),(.2,.27,.15),.035,(255,252,240)) if 0 else move(box((0,0,0),(.30,.42,.16),(255,252,240)),((i-2.5)*.325,.225*(1 if j else -1),-.10*((i-2.5)/2.5)**2)))
    return join(*P)
M['teeth']=teeth()
# --- the things
def barbell():
    P=[move(lathe([(.001,-1.45),(.045,-1.45),(.045,1.45),(.001,1.45)],14,(210,218,232)),rz=np.pi/2)]
    for s in(-1,1):
        for x,r,c in((.86,.46,(44,128,232)),(1.03,.46,(44,128,232)),(1.18,.34,(255,206,64)),(1.30,.24,(240,244,250))): P.append(move(lathe([(.001,-.07),(r*.93,-.07),(r,-.045),(r,.045),(r*.93,.07),(r*.50,.07),(r*.46,.045),(.001,.045)],34,c),(s*x,0,0),rz=-s*np.pi/2))
    return join(*P)
M['barbell']=barbell()
def eyes(P,r,o=(0,0),k=.55): # baked eyes: white, pupil, light
    q=[]
    for c in P: c=A(*c);q+=[sphere(c,(r,r*1.12,r*.6),(255,255,255),20,14),sphere(c+A(o[0]*r,o[1]*r,r*.40),(r*k,r*k*1.15,r*.30),(38,26,48),16,10),sphere(c+A(o[0]*r-.18*r,o[1]*r+.25*r,r*.66),(r*.18,r*.2,r*.08),(255,255,255),10,8)]
    return join(*q)
def cow():
    def f(p):
        d=ell(p,(-.05,.62,0),(.66,.36,.34));d=smin(d,cap(p,(.45,.75,.05),(.66,.95,.14),.20,.18),.08);d=smin(d,ell(p,(.70,1.0,.18),(.235,.23,.21)),.05)
        for x in(-.46,.34):
            for z in(-.17,.17): d=smin(d,cap(p,(x,.45,z),(x*1.05,.07,z),.095,.080),.04)
        for s in(-1,1): d=smin(d,cap(p,(.70+s*.17,1.10,.12),(.70+s*.38,1.13,.10),.055,.045),.02)
        return np.maximum(d,-p[:,1])
    def c(V,N):
        n=np.sin(V[:,0]*6.1+1.2)*np.sin(V[:,1]*5.3+.4)+.8*np.sin(V[:,2]*6+V[:,0]*3.1);C=np.where((n>.52)[:,None]&(V[:,1:2]>.32),A(58,50,72),A(255,252,246));return np.where(V[:,1:2]<.10,A(74,60,70),C)
    P=[mc(f,(-.85,-.03,-.45),(1.2,1.35,.5),.0185,c),mc(lambda p:ell(p,(.72,.90,.36),(.185,.12,.12)),(.5,.75,.2),(.95,1.05,.5),.0125,(255,168,172)),mc(lambda p:ell(p,(-.12,.30,.02),(.15,.11,.12)),(-.3,.16,-.15),(.08,.45,.18),.0145,(255,168,172))]
    P+=[sphere((.72+s*.07,.93,.475),(.022,.03,.012),(150,70,90),10,8) for s in(-1,1)]+[move(lathe([(.045,0),(.036,.08),(.008,.17)],12,(236,214,170)),(.70+s*.13,1.20,.13),rz=-s*.35) for s in(-1,1)]
    P+=[mc(lambda p:cap(p,(-.68,.78,0),(-.84,.42,.05),.03,.022),(-.95,.3,-.08),(-.6,.9,.12),.012,(255,252,246)),sphere((-.85,.38,.05),(.055,.09,.05),(58,50,72),12,10),eyes(((.61,1.06,.355),(.80,1.06,.355)),.072)];return join(*P)
M['cow']=cow()
def elephant():
    G_=A(138,166,206);GP=A(255,170,184)
    def f(p):
        d=ell(p,(-.15,1.02,0),(.88,.66,.58));d=smin(d,ell(p,(.72,1.35,.20),(.44,.45,.40)),.12)
        for a,b,ra,rb_ in(((.86,1.25,.50),(1.02,.92,.74),.17,.13),((1.02,.92,.74),(1.24,.88,.80),.13,.11),((1.24,.88,.80),(1.42,1.14,.78),.11,.085),((1.42,1.14,.78),(1.40,1.40,.76),.085,.08)): d=smin(d,cap(p,a,b,ra,rb_),.03)
        for x in(-.62,.32):
            for z in(-.27,.27): d=smin(d,cap(p,(x,.7,z),(x,.10,z),.205,.215),.05)
        return np.maximum(d,-p[:,1])
    def c(V,N): return np.where(((V[:,1]<.13)&(V[:,2]>.0)&(np.abs(np.sin((V[:,0]+.02)*22))>.62))[:,None],A(240,236,230),G_)
    P=[mc(f,(-1.15,-.03,-.68),(1.62,1.95,1.0),.0265,c)]
    for s in(-1,1): 
        P+=[move(mc(lambda p:np.maximum(ell(p,(0,0,0),(.42,.47,.10)),0*p[:,0]-9),(-.5,-.55,-.16),(.5,.55,.16),.024,G_*.92),(.72+s*.58,1.40,.12),ry=s*-.35,rz=s*-.15),move(sphere((0,0,0),(.29,.34,.05),GP,24,14),(.72+s*.60,1.38,.205),ry=s*-.35,rz=s*-.15)]
        P+=[mc(lambda p,s=s:cap(p,(.80+s*.17,1.10,.52),(.90+s*.22,.90,.80),.06,.022),(.4,.8,.4),(1.3,1.25,.9),.013,(255,250,232))]
    P+=[eyes(((.57,1.46,.56),(.90,1.46,.56)),.085),mc(lambda p:cap(p,(-1.0,1.15,0),(-1.16,.75,.05),.045,.03),(-1.3,.6,-.1),(-.9,1.3,.16),.018,G_)];return join(*P)
M['ele']=elephant()
def car():
    C=A(40,190,176);D=A(255,248,232);G=A(120,206,244)
    b=mc(lambda p:smin(rb(p,(0,.50,0),(1.25,.27,.52),.16),rb(p,(-.12,.90,0),(.78,.36,.45),.20),.06),(-1.35,.15,-.62),(1.35,1.35,.62),.026,lambda V,N:np.where(V[:,1:2]>1.17,D,C))
    P=[b,box((-.50,.92,.44),(.52,.36,.06),G),box((.13,.92,.44),(.56,.36,.06),G),box((0,.38,.53),(2.1,.07,.04),D),sphere((1.22,.55,.30),(.07,.11,.11),(255,240,150),14,10),sphere((-1.22,.55,.30),(.06,.09,.09),(240,70,70),14,10),box((.02,.66,.53),(.16,.04,.04),D)]
    for x in(-.72,.74):
        for z in(-.42,.46): P+=[move(lathe([(.001,-.10),(.24,-.10),(.29,-.06),(.29,.06),(.24,.10),(.001,.10)],28,(52,44,64)),(x,.28,z),rx=np.pi/2),move(lathe([(.001,0),(.14,0),(.12,.03),(.001,.035)],20,(236,240,248)),(x,.28,z+.10),rx=np.pi/2)]
    return join(*P)
M['car']=car()
M['cactus']=mc(lambda p:np.minimum(smin(cap(p,(0,0,0),(0,1.7,0),.24,.22),smin(cap(p,(0,.75,0),(.55,.80,0),.15,.15),cap(p,(.55,.80,0),(.58,1.30,0),.15,.13),.06),.05),smin(cap(p,(0,.55,0),(-.48,.60,0),.13,.13),cap(p,(-.48,.60,0),(-.50,.98,0),.13,.12),.06)),(-.7,-.1,-.3),(.8,2.,.3),.03,lambda V,N:np.where(np.sin(np.arctan2(V[:,2:3],V[:,0:1])*9)>.6,A(58,160,104),A(84,192,122)))
def mesa(seed):
    g=np.random.default_rng(seed);n=30;a=np.linspace(0,2*np.pi,n,endpoint=False);w=1+.10*np.sin(a*3+g.random()*6)+.07*np.sin(a*7+g.random()*6);pr=[(1.05,0),(.80,.28),(.74,.30),(.70,.80),(.72,.84),(.68,1.0),(.001,1.02)];C=[(226,140,92),(222,128,84),(240,166,108),(214,112,80),(250,196,136),(240,160,104),(250,190,130)]
    V=[[r*w[j]*np.cos(a[j]),y,r*w[j]*np.sin(a[j])] for r,y in pr for j in range(n)];F=[];K=[]
    for i in range(len(pr)-1):
        for j in range(n): F.append([i*n+j,(i+1)*n+j,(i+1)*n+(j+1)%n,i*n+(j+1)%n]);K.append(C[i])
    return flat(V,F,K)
M['mesa0']=mesa(2);M['mesa1']=mesa(5)
def crack():
    g=np.random.default_rng(4);V=[];F=[];n=9
    for i in range(n):
        an=i/n*6.283+g.uniform(-.2,.2);r=0;w=.12;p=A(0,0);L=[]
        for j in range(5):
            d=A(np.cos(an),np.sin(an));q=A(-d[1],d[0]);L.append((p-q*w,p+q*w));p=p+d*g.uniform(.18,.30);an+=g.uniform(-.55,.55);w*=.62
        L.append((p,p))
        for (a,b),(c,e) in zip(L,L[1:]): k=len(V);V+=[[a[0],0,a[1]],[b[0],0,b[1]],[e[0],0,e[1]],[c[0],0,c[1]]];F.append([k,k+1,k+2,k+3])
    v,t=flat(V,F,(120,66,60));v=v.copy();v[:,3:6]=(0,1,0);v[:,6:9]=(0,1,0);return v,np.concatenate([t,t[:,::-1]])
M['crack']=crack()
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<256
