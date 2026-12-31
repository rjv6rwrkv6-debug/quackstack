"""The house: one long painted back wall and one long painted floor (P pixels per unit), and twelve walls made of blocks that can fly."""
import math,numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
import models as md
from models import M,ID,join,box
pi=math.pi;P=130;HT=14.;X0=-8.;X1=74.;ZB=-2.6;ZE=8.
#        x    thick  block z,y   hole half width, top   colours, mortar
WALLS=[( 0.0,.42,.52,.34,((226,84,62),(204,64,52),(238,112,82)),(250,222,196)),      # brick
       ( 9.0,.55,1.04,.70,((150,170,196),(128,150,182),(172,190,212)),(74,88,122)),   # steel
       (17.0,.60,.52,.26,((255,206,60),(246,184,40),(255,224,104)),(176,104,20)),     # gold bars
       (27.0,.60,.60,.60,((255,110,120),(90,190,255),(255,214,84),(130,220,130),(190,140,255)),(255,250,240)), # toy blocks
       (38.0,1.0,.84,.56,((122,108,168),(104,90,150),(140,126,186)),(58,44,92)),      # castle
       (40.6,.45,.70,.50,((150,232,255),(196,246,255),(120,214,250)),(240,254,255)),  # ice
       (43.2,.40,.42,.42,((255,150,200),(255,190,220),(255,120,180)),(255,240,250)),  # sweets
       (45.8,.40,.30,.70,((210,150,84),(190,126,64),(226,170,104)),(110,66,34)),      # planks
       (48.4,.50,.60,.42,((255,226,90),(255,206,60),(255,238,140)),(226,160,30)),     # cheese
       (51.0,.55,.70,.70,((64,56,92),(84,74,120),(48,42,74)),(140,110,220)),          # obsidian
       (53.6,.45,.52,.34,((255,150,60),(255,122,44),(255,176,92)),(120,50,20)),       # orange brick
       (56.2,.90,.80,.60,((206,214,230),(186,196,216),(224,230,242)),(110,124,156))]  # concrete
DOORX=63.0
ROOMS=[(X0,0,'wc'),(0,9,'yoga'),(9,17,'vault'),(17,27,'night'),(27,38,'castle'),(38,40.6,(60,190,255)),(40.6,43.2,(120,84,230)),(43.2,45.8,(40,206,170)),(45.8,48.4,(40,120,240)),(48.4,51,(150,70,220)),(51,53.6,(30,190,200)),(53.6,56.2,(70,80,220)),(56.2,DOORX,'hall'),(DOORX,X1,'wc')]
def cells(k,z0,z1,y1=HT):
    x,th,bz,by,_,_=WALLS[k];r=0;o=[];y=0.;g=np.random.default_rng(k+40)
    while y<y1-1e-6:
        h=min(by,y1-y);z=z0-(bz/2 if r%2 else 0)
        while z<z1-1e-6: a,b=max(z,z0),min(z+bz,z1);o.append((a,b,y,y+h)) if b-a>.02 else None;z+=bz
        y+=h;r+=1
    return o
def inhole(c): z=(c[0]+c[1])/2;y=(c[2]+c[3])/2;return abs(z)<1.42 and y<3.05 and (abs(z)/1.55)**2.6+(max(0,y-1.2)/1.95)**2.4<1
def brick(k,c,g,th=None):
    x,t,bz,by,cs,mo=WALLS[k];t=th or t;zc,yc=(c[0]+c[1])/2,(c[2]+c[3])/2;dz,dy=c[1]-c[0],c[3]-c[2];col=np.array(cs[g.integers(len(cs))],float)*g.uniform(.95,1.05)
    return join(box((0,yc,zc),(t*.86,dy,dz),mo),box((0,yc,zc),(t,max(.02,dy-.05),max(.02,dz-.05)),tuple(np.clip(col,0,255)))),(zc,yc,dz,dy,np.clip(col,0,255)/255)
CH=[]
for k in range(len(WALLS)):
    g=np.random.default_rng(k+7);a,p,ch=[],[],[]
    for c in cells(k,ZB,1.6):
        m,i=brick(k,c,g);(p if inhole(c) else a).append(m)
        if inhole(c): ch.append(i)
    M['wall%d'%k]=join(*a);M['plug%d'%k]=join(*p);CH.append(ch)
    if k in(0,10,11): M['ext%d'%k]=join(*[brick(k,c,g)[0] for c in cells(k,1.6,7.5)])
    if k==0 or k==11: M['exb%d'%k]=join(*[brick(k,c,g)[0] for c in cells(k,-7.,ZB)])
def tiles(z0,z1,hole=None,cs=((214,246,240),(196,236,230),(230,252,248)),mo=(150,210,206),s=.62):
    g=np.random.default_rng(3);o=[]
    for i in range(int(math.ceil((z1-z0)/s))):
        for j in range(int(HT/s)):
            a,b,c,d=z0+i*s,min(z1,z0+(i+1)*s),j*s,(j+1)*s
            if hole and a<hole-.01 and b>-hole+.01 and c<hole*0+3.0:
                for a2,b2 in((a,min(b,-hole)),(max(a,hole),b)):
                    if b2-a2>.03: o.append(box((0,(c+min(d,3.))/2 if d<=3.1 else (c+d)/2,(a2+b2)/2),(.4,d-c,b2-a2),cs[0]))
                if d>3.0: o.append(box((0,(3.+d)/2,(max(a,-hole)+min(b,hole))/2),(.4,d-3.,min(b,hole)-max(a,-hole)),cs[0]))
                continue
            o+=[box((0,(c+d)/2,(a+b)/2),(.36,d-c,b-a),mo),box((0,(c+d)/2,(a+b)/2),(.4,d-c-.05,b-a-.05),cs[g.integers(3)])]
    return join(*o)
M['doorw']=tiles(ZB,1.6,1.06,((255,226,120),(255,216,98),(255,234,150)),(232,170,50));M['twall']=tiles(-7,7)
def picture(im,w,h):   # a flat picture facing -x: one colour per point. Reads left to right when seen from -x
    im=np.asarray(im.convert('RGB'));H,W=im.shape[:2];y,z=np.meshgrid(np.linspace(h/2,-h/2,H),np.linspace(-w/2,w/2,W),indexing='ij');V=np.stack([0*y,y,z],-1).reshape(-1,3);N=np.tile([-1.,0,0],(len(V),1));i=(np.arange(H-1)[:,None]*W+np.arange(W-1)[None]).ravel();T=np.concatenate([np.stack([i,i+1,i+W+1],1),np.stack([i,i+W+1,i+W],1)])
    a,b,c=V[T[0,0]],V[T[0,1]],V[T[0,2]]
    if np.cross(b-a,c-a)[0]>0: T=T[:,::-1]
    return np.concatenate([V,N,N,im.reshape(-1,3).astype(float)],1).astype(np.float32),T.astype(np.int32)
def sign():
    im=Image.new('RGB',(330,230),(250,250,255));d=ImageDraw.Draw(im);d.rounded_rectangle((4,4,325,225),30,fill=(34,60,150),outline=(26,20,60),width=12);d.text((165,112),'WC',font=ImageFont.truetype(md.FONT,150),anchor='mm',fill=(255,255,255));return im
M['sign']=picture(sign(),1.15,.80)
M['leaf']=join(box((0,1.46,1.03),(.14,2.92,2.06),(176,100,52)),*[box((-.05,y,1.03),(.12,h,1.50),(204,126,70)) for y,h in((.72,.95),)],box((-.05,2.12,1.03),(.10,1.15,1.62),(204,126,70)),*[box((-.02,1.46,z),(.16,2.92,.10),(140,74,40)) for z in(.05,2.01)])
M['frame']=join(box((-.05,1.5,-1.13),(.56,3.0,.16),(255,250,240)),box((-.05,1.5,1.13),(.56,3.0,.16),(255,250,240)),box((-.05,3.06,0),(.56,.18,2.42),(255,250,240)))
def grid(nx,nz):
    V=[];T=[]
    for i in range(nx):
        for j in range(nz): b=len(V);V+=[(i,0,j),(i+1,0,j),(i+1,0,j+1),(i,0,j+1)];T+=[[b,b+2,b+1],[b,b+3,b+2]]
    V=np.array(V,float);N=np.tile([0,1.,0],(len(V),1));return np.concatenate([V,N,N,np.full((len(V),3),255.)],1).astype(np.float32),np.array(T,np.int32)
M['plane']=grid(70,16)
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<=255,len(ID)
# ---------------- flying blocks: position and turn of every block, every 1/60 s ----------------
def simulate(k,power=1.,n=100,out=1.,toward=0.):
    g=np.random.default_rng(k+90);x,th=WALLS[k][:2];C=CH[k];m=len(C);p=np.array([[x,c[1],c[0]] for c in C]);sz=np.array([[th,c[3],c[2]] for c in C]);r=sz.min(1)*.55+.02
    v=np.c_[g.uniform(4,15,m)*power,g.uniform(.5,8.5,m)*power+(p[:,1]-1.0)*2.2,(p[:,2])*g.uniform(1.8,4.6,m)*out+g.normal(size=m)*1.6*out];v[:,2]+=np.sign(p[:,2]+1e-3)*1.6*out
    if k==0: w0=(np.abs(p[:,2])<1.0)&(p[:,1]>.7);v[w0,2]+=np.where(p[w0,2]>=0,7.,-7.);v[w0,1]+=3.
    ax=g.normal(size=(m,3));ax/=np.linalg.norm(ax,axis=1,keepdims=True);w=g.uniform(4,15,m);an=np.zeros(m);O=[];dt=1/120.
    for s in range(n*2):
        if s%2==0: O.append(np.c_[p,an].copy())
        v[:,1]-=24*dt;p=p+v*dt;an=an+w*dt;h=p[:,1]<r
        p[h,1]=r[h];v[h,1]=np.where(v[h,1]<-1.5,-v[h,1]*.38,0);v[h,0]*=.90;v[h,2]*=.90;w[h]*=.86
        b=p[:,2]<ZB+.25;p[b,2]=ZB+.25;v[b,2]=abs(v[b,2])*.3
    return np.array(O),ax,sz,[c[4] for c in C]
# ---------------- paint ----------------
def paint():
    W=int((X1-X0)*P);H=int(HT*P);im=np.zeros((H,W,3),np.uint8);fl=np.zeros((int((ZE-ZB)*P),W,3),np.uint8);S=16
    q=lambda x,y:(int((x-X0)*P*S),int((HT-y)*P*S))
    def rect(x,y,w,h,c,r=0,ink=0):
        a=q(x,y+h);b=q(x+w,y)
        if ink: cv2.rectangle(im,(a[0]//S-ink,a[1]//S-ink),(b[0]//S+ink,b[1]//S+ink),(50,24,60),-1)
        cv2.rectangle(im,(a[0]//S,a[1]//S),(b[0]//S,b[1]//S),c,-1)
    def circ(x,y,r,c,ink=0):
        if ink: cv2.circle(im,q(x,y),int(r*P*S)+ink*S,(50,24,60),-1,cv2.LINE_AA,4)
        cv2.circle(im,q(x,y),int(r*P*S),c,-1,cv2.LINE_AA,4)
    def poly(pts,c,ink=0):
        a=np.int32([q(*p) for p in pts])
        if ink: cv2.polylines(im,[a],True,(50,24,60),ink*2,cv2.LINE_AA,4)
        cv2.fillPoly(im,[a],c,cv2.LINE_AA,4)
    def floor(x0,x1,f):
        z,x=np.mgrid[0:fl.shape[0],int((x0-X0)*P):int((x1-X0)*P)];fl[:,int((x0-X0)*P):int((x1-X0)*P)]=np.clip(f(x/P+X0,z/P+ZB),0,255).astype(np.uint8)
    chk=lambda a,b,s:(lambda x,z:np.where(((np.floor(x/s)+np.floor(z/s))%2==0)[...,None],np.array(a),np.array(b)))
    g=np.random.default_rng(1)
    for a,b,n in ROOMS[1:]+ROOMS[:1]:
        if n=='wc':
            rect(a,0,b-a,HT,(150,214,222))
            for i in range(int((b-a)/.62)+1):
                for j in range(23): rect(a+i*.62+.02,j*.62+.02,.58,.58,[(214,246,250),(198,238,244),(228,252,255)][(i*7+j*3)%3])
            floor(a,b,chk((90,130,200),(236,246,255),.8))
        elif n=='yoga':
            rect(a,0,b-a,HT,(40,196,186))
            for i in range(12): rect(a+i*.8,0,.4,HT,(64,212,198))
            rect(a,0,b-a,.9,(20,130,140));rect(a,.9,b-a,.10,(255,244,210))
            for cx in(2.3,6.6):
                rect(a+cx-1.,2.7,2.,2.9,(255,250,235),ink=6);rect(a+cx-.86,2.84,1.72,2.62,(255,190,90));circ(a+cx,3.75,.55,(255,240,150));rect(a+cx-.86,2.84,1.72,.75,(255,120,110));rect(a+cx-.04,2.84,.08,2.62,(255,250,235))
            for cx,h in((4.5,1.7),(8.4,2.),(.75,2.1)):
                for k in range(7): an=pi*(.12+.127*k);poly([(a+cx,.7),(a+cx+math.cos(an)*h*.62-.2*math.sin(an),.7+math.sin(an)*h*.62+.2*math.cos(an)*0),(a+cx+math.cos(an)*h,.7+math.sin(an)*h),(a+cx+math.cos(an)*h*.6+.2*math.sin(an),.7+math.sin(an)*h*.5)],(30,120,84) if k%2 else (24,146,92),4)
                poly([(a+cx-.32,.8),(a+cx+.32,.8),(a+cx+.22,.05),(a+cx-.22,.05)],(255,140,70),5)
            for i in range(5): circ(a+1+i*1.8,7.6+.3*(i%2),.42,[(255,110,150),(255,220,90),(150,110,240)][i%3],5);rect(a+1+i*1.8-.02,8,.04,6,(20,130,140))
            floor(a,b,lambda x,z:np.where((np.abs(((x/1.5+.5*(np.floor(z/.5)%2))%1)-.5)>.485)[...,None]|((z/.5)%1<.05)[...,None],np.array((206,138,70)),np.array((246,188,112))+8*(np.floor(z/.5)%3-1)[...,None]))
        elif n=='vault':
            rect(a,0,b-a,HT,(36,52,104))
            for i in range(9):
                for j in range(12):
                    rect(a+i*1.0+.04,j*1.2+.04,.92,1.12,(48,70,132) if (i+j)%2 else (42,62,120));circ(a+i+.5,j*1.2+.6,.13,(98,124,190),3);rect(a+i+.36,j*1.2+.24,.28,.12,(98,124,190))
            for y in(1.9,3.5,5.1):
                rect(a+.6,y-.16,b-a-1.2,.16,(120,80,50),ink=4)
                x=a+.8
                while x<b-1.2:
                    n_=g.integers(1,4)
                    for r in range(n_):
                        for c in range(n_-r): xx=x+c*.52+r*.26;poly([(xx,y+r*.26),(xx+.50,y+r*.26),(xx+.42,y+r*.26+.25),(xx+.08,y+r*.26+.25)],(255,206,60) if (c+r)%2 else (255,224,110),3)
                    x+=n_*.52+.3
            floor(a,b,chk((52,66,116),(66,84,142),1.))
        elif n=='night':
            yy=np.linspace(0,1,H)[:,None,None];i0,i1=int((a-X0)*P),int((b-X0)*P);im[:,i0:i1]=(np.array((38,28,104))*(1-yy)+np.array((78,60,168))*yy).astype(np.uint8)
            for k in range(60): x,y,r=g.uniform(a+.3,b-.3),g.uniform(1.2,11),g.uniform(.05,.13);an=[pi/2+i*pi/5 for i in range(10)];poly([(x+math.cos(t)*r*(1 if i%2==0 else .45),y+math.sin(t)*r*(1 if i%2==0 else .45)) for i,t in enumerate(an)],(255,232,130))
            circ(a+6.6,6.0,1.05,(255,240,170));circ(a+7.05,6.25,.90,(60,46,140))
            for i in range(14): circ(a+i*.8,.55+.18*(i%2),.62,(108,88,204))
            rect(a,0,b-a,.62,(108,88,204))
            for cx,cs in((1.2,((255,110,120),(90,190,255),(255,214,84))),(8.6,((130,220,130),(255,150,200),(90,190,255)))):
                for j,c in enumerate(cs): rect(a+cx+.08*j,.05+j*.62,.6,.6,tuple(int(v*.8) for v in c),ink=4)
            floor(a,b,lambda x,z:np.where((np.hypot((x-a-4.4)/3.2,(z+.0)/1.9)<1)[...,None],np.where((np.hypot((x-a-4.4)/3.2,z/1.9)%.34<.17)[...,None],np.array((226,120,190)),np.array((250,176,216))),np.array((92,74,178))+6*(np.floor(x/.6)%2)[...,None]))
        elif n=='castle':
            rect(a,0,b-a,HT,(28,30,70));r=0;y=0
            while y<HT:
                x=a-(.7 if r%2 else 0)
                while x<b: c=np.array((52,58,120))+g.integers(-8,9);x0=max(x+.04,a);rect(x0,y+.04,min(x+1.32,b)-x0,.72,tuple(int(v) for v in c));x+=1.4
                y+=.8;r+=1
            for cx in(1.4,9.6): rect(a+cx-.10,3.0,.2,1.,(120,70,40),ink=4);[circ(a+cx,4.2+.18*i,.42-.09*i,c) for i,c in enumerate(((255,110,30),(255,170,50),(255,226,110),(255,250,210)))]
            for cx in(3.6,7.6): poly([(a+cx-.6,9),(a+cx+.6,9),(a+cx+.6,5.4),(a+cx,4.8),(a+cx-.6,5.4)],(186,40,90),6);circ(a+cx,6.8,.32,(255,214,84))
            for i in range(9): x=a+.8+g.random()*(b-a-1.6);poly([(x-.35,.02),(x+.35,.02),(x+.2,.26),(x-.2,.26)],(230,226,214),4)
            floor(a,b,lambda x,z:np.where(((x/1.1+.5*(np.floor(z/.8)%2))%1<.05)[...,None]|((z/.8)%1<.06)[...,None],np.array((30,32,74)),np.array((74,80,150))))
        elif n=='hall':
            rect(a,0,b-a,HT,(255,206,84))
            for i in range(10): rect(a+i*.8,0,.4,HT,(255,216,110))
            rect(a,0,b-a,1.3,(255,250,236));rect(a,1.3,b-a,.12,(236,150,50))
            for cx in(1.7,4.6): rect(a+cx-.75,2.6,1.5,1.9,(255,250,236),ink=6);rect(a+cx-.6,2.75,1.2,1.6,(120,200,240));circ(a+cx,3.45,.38,(255,120,140));rect(a+cx-.5,2.75,1.,.35,(90,180,110))
            floor(a,b,chk((240,120,90),(255,240,220),.9))
        else:
            c=np.array(n);rect(a,0,b-a,HT,n)
            for i in range(5): rect(a+i*.55,0,.27,HT,tuple(int(v) for v in np.clip(c*1.14+8,0,255)))
            floor(a,b,lambda x,z:np.broadcast_to(c*.62+30,x.shape+(3,)))
    return cv2.GaussianBlur(im,(0,0),1.1),cv2.GaussianBlur(fl,(0,0),1.1)
if __name__=='__main__':
    a,b=paint();cv2.imwrite('/tmp/w.png',cv2.resize(a,None,fx=.2,fy=.2,interpolation=cv2.INTER_AREA)[:,:,::-1]);cv2.imwrite('/tmp/f.png',cv2.resize(b,None,fx=.2,fy=.2,interpolation=cv2.INTER_AREA)[:,:,::-1]);print(len(ID),[len(c) for c in CH],{k:len(M[k][0]) for k in M if k[:3] in('wal','ext','plu')})
