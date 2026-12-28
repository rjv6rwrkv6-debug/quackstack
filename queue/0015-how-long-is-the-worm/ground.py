"""The painted cut through the ground (one tall picture, 360 px per unit) and the whole planet in section."""
import math,numpy as np,cv2
PX=360;X0=-2.6;X1=2.6;YT=4.2;YB=-25.2
W=int((X1-X0)*PX);H=int((YT-YB)*PX);INK=(52,30,44)
A3=lambda c:np.array(c,np.float32)
MOLE,TRAIN,DINO,DRAG=-5.6,-10.5,-15.8,-21.4
def wx(y):   # where the worm runs
    y=np.asarray(y,float);k=np.clip(-y/1.2,0,1);a=.16*np.sin(y*1.45+.3)*k
    for c,w,x in((MOLE,1.35,.62),(TRAIN,1.2,-.05),(DINO,1.6,.30),(DRAG,1.9,.62)): g=np.exp(-((y-c)/w)**4);a=a*(1-g)+x*g
    return a
def noise(h,w,cell,seed):
    r=np.random.default_rng(seed).random((h//cell+3,w//cell+3)).astype(np.float32);return cv2.resize(r,((w//cell+3)*cell,(h//cell+3)*cell),interpolation=cv2.INTER_CUBIC)[:h,:w]
P=lambda x,y:(int(round((x-X0)*PX*16)),int(round((YT-y)*PX*16)))
def poly(im,pts,c,ink=0,ic=INK):
    c=tuple(float(v) for v in c)
    q=np.array([P(*p) for p in pts],np.int32)
    cv2.fillPoly(im,[q],c,cv2.LINE_AA,4)
    if ink: cv2.polylines(im,[q],True,ic,ink,cv2.LINE_AA,4)
def blob(cx,cy,rx,ry,rg,n=30,rough=.10,p=2.):
    a=np.linspace(0,2*np.pi,n*3,endpoint=False);k=1+rough*sum(np.sin(a*f+rg.random()*6.28)/f**.7 for f in(2,3,5));c=np.cos(a);s=np.sin(a);r=(np.abs(c)**p+np.abs(s)**p)**(-1/p)*k;return np.stack([cx+rx*c*r,cy+ry*s*r],1)
def lines(im,pts,c,w): cv2.polylines(im,[np.array([P(*p) for p in pts],np.int32)],False,c,w,cv2.LINE_AA,4)
def stone(im,x,y,r,c,rg):
    b=blob(x,y,r*rg.uniform(1.,1.45),r*rg.uniform(.7,.95),rg,14,.05,2.4);c=A3(c);poly(im,b,tuple(c*.80),7);q=(b-[x,y])*.80+[x-r*.10,y+r*.10];poly(im,q,tuple(c));q=(b-[x,y])*[.34,.20]+[x-r*.38,y+r*.38];poly(im,q,tuple(np.minimum(255,c*1.18)))
def cave(im,pts,c0,c1,rg,ink=11):   # a hole in the dirt: back wall with a shadow from the rim
    m=np.zeros((H,W),np.uint8);q=np.array([P(*p) for p in pts],np.int32);x,y,w,h=cv2.boundingRect(q//16);x=max(0,x-8);y=max(0,y-8);w=min(W-x,w+16);h=min(H-y,h+16);cv2.fillPoly(m,[q],255,cv2.LINE_AA,4);k=m[y:y+h,x:x+w].astype(np.float32)/255
    v=np.linspace(0,1,h,dtype=np.float32)[:,None,None];col=A3(c0)*(1-v)+A3(c1)*v;n=noise(h,w,90,int(rg.integers(999)));col=col*(1-.07*(n>.58)[...,None]);sh=np.roll(np.roll(k,38,0),22,1);sh=cv2.GaussianBlur(sh,(0,0),9);col=col*(.60+.40*sh[...,None])
    im[y:y+h,x:x+w]=(im[y:y+h,x:x+w]*(1-k[...,None])+col*k[...,None]).astype(np.uint8);cv2.polylines(im,[q],True,INK,ink,cv2.LINE_AA,4)
def build():
    rg=np.random.default_rng(4);im=np.zeros((H,W,3),np.uint8);yy=YT-np.arange(H)/PX;xx=X0+np.arange(W)/PX
    # sky, sun-side hills
    v=np.clip(yy/YT,0,1)[:,None,None];im[:]=(A3((196,238,250))*(1-v)+A3((74,176,238))*v).astype(np.uint8)
    for x,y,s in((-1.9,2.55,.55),(1.35,3.0,.62),(.1,3.75,.5)):
        for dx,dy,r in((-.7,0,.30),(-.3,.16,.40),(.2,.22,.46),(.62,.05,.34),(0,-.05,.42)): cv2.circle(im,P(x+dx*s,y+dy*s-.03),int(r*s*PX*16),(214,232,248),-1,cv2.LINE_AA,4)
        for dx,dy,r in((-.7,0,.30),(-.3,.16,.40),(.2,.22,.46),(.62,.05,.34),(0,-.02,.42)): cv2.circle(im,P(x+dx*s-.02,y+dy*s+.02),int(r*s*PX*16*.93),(255,255,255),-1,cv2.LINE_AA,4)
    for b,a,f,ph,c in((.95,.24,1.5,.4,(132,206,176)),(.55,.20,2.1,2.2,(108,194,122))):
        x=np.linspace(X0,X1,200);poly(im,[(u,b+a*math.sin(u*f+ph)) for u in x]+[(X1,-.5),(X0,-.5)],c)
        for i in range(9):
            u=rg.uniform(X0,X1);h=b+a*math.sin(u*f+ph);r=rg.uniform(.07,.14)*(1.6-b)
            for dx,dy in((-.8,.4),(.8,.4),(0,1.1)): cv2.circle(im,P(u+dx*r,h+dy*r+r*.3),int(r*PX*16),tuple(int(q*.86) for q in c),-1,cv2.LINE_AA,4)
    # strata: top, colour, second colour, stone colour, stones
    ST=[(0,(150,96,70),(134,84,64),(196,170,160),24),(-3.55,(206,132,84),(192,118,76),(240,196,150),20),(-8.0,(112,124,158),(100,110,146),(160,174,204),26),(-13.0,(228,182,112),(214,166,100),(250,222,164),18),(-18.6,(88,58,88),(76,48,78),(128,92,124),26)]
    nz=noise(H,W,150,8)*.65+noise(H,W,58,9)*.35;wob=lambda x,k:.16*np.sin(x*2.1+k*2)+.07*np.sin(x*5.3+k)
    for k,(yt,c,d,sc,ns) in enumerate(ST):
        e=(yt+(wob(xx,k) if k else 0*xx))[None,:];m=yy[:,None]<e;yb=ST[k+1][0] if k<4 else YB
        col=np.where((nz>.60)[...,None],A3(d)*.90,np.where((nz>.42)[...,None],A3(d),A3(c)));band=(np.abs(((yy[:,None]-e)*1.15+.10*np.sin(xx*2+k))%1-.5)<.035)&(nz>.35);col=np.where(band[...,None],A3(d)*.84,col);im[m]=col[m].astype(np.uint8)
        if k: lines(im,[(x,yt+wob(x,k)) for x in np.linspace(X0,X1,160)],INK,10)
        for i in range(ns): 
            x=rg.uniform(X0,X1);y=rg.uniform(yb+.3,yt-.45)
            if abs(x-wx(y))>.42: stone(im,x,y,rg.uniform(.05,.17),sc,rg)
    # roots, a lost key and coin near the top
    for x,s in((-1.75,1),(1.55,-1),(-.95,-1)):
        a=[(x+s*.10*math.sin(u*5),-.05-u*1.0) for u in np.linspace(0,1,16)];lines(im,a,INK,20);lines(im,a,(206,160,116),10)
        for u,l in((.35,.3),(.6,.26)): j=int(u*15);b=[(a[j][0]-s*l*v,a[j][1]-l*.8*v**1.4) for v in np.linspace(0,1,8)];lines(im,b,INK,15);lines(im,b,(206,160,116),7)
    # lava veins in the deep rock
    for s in range(7):
        x=rg.uniform(X0,X1);y=rg.uniform(-24.6,-18.9);p=[(x,y)]
        for i in range(12): x+=rg.uniform(-.05,.22)*(1 if s%2 else -1);y-=rg.uniform(.02,.14);p.append((x,y))
        lines(im,p,(110,30,40),26);lines(im,p,(255,112,40),14);lines(im,p,(255,214,96),6)
    # the bore of the worm
    y=np.linspace(.0,YB,900);x=wx(y);j=.012*np.sin(y*31)+.008*np.sin(y*73);L=np.stack([x-.150+j,y],1);R_=np.stack([x+.150+j,y],1);b=np.concatenate([L,R_[::-1]])
    lines(im,L,INK,9);lines(im,R_,INK,9);poly(im,b,(66,38,48));poly(im,np.concatenate([np.stack([x-.05+j,y],1),R_[::-1]]),(92,54,58))
    # rooms
    cave(im,blob(.0,MOLE-.02,1.18,1.12,rg,30,.035,3.2),(150,92,76),(196,124,86),rg)
    for x0,y0,w,h,c in((-.42,MOLE+.62,.20,.16,(120,190,220)),(-.86,MOLE+.48,.13,.17,(250,206,110))): poly(im,[(x0-w,y0-h),(x0+w,y0-h),(x0+w,y0+h),(x0-w,y0+h)],(120,70,48),8);w-=.045;h-=.045;poly(im,[(x0-w,y0-h),(x0+w,y0-h),(x0+w,y0+h),(x0-w,y0+h)],c,5)
    b=blob(-.42,MOLE+.59,.09,.07,rg,8,.04);poly(im,b,(108,84,104));b=blob(-.86,MOLE+.48,.045,.07,rg,8,.04);poly(im,b,(238,90,80))
    b=blob(-.12,MOLE-.93,.95,.10,rg,20,.02);poly(im,b,(224,84,84),7);b=blob(-.12,MOLE-.92,.78,.065,rg,20,.02);poly(im,b,(250,196,120))
    yt,yb=TRAIN+1.02,TRAIN-.88;poly(im,[(X0-1,yb-.18),(X1+1,yb-.18),(X1+1,yt+.16),(X0-1,yt+.16)],(150,160,190),10)
    for i in range(24):
        x=X0+i*.23
        for y0 in(yt,yb-.18): poly(im,[(x,y0),(x+.21,y0),(x+.21,y0+.16),(x,y0+.16)],(176,186,212) if i%2 else (160,170,200),4)
    cave(im,[(X0-1,yb),(X1+1,yb),(X1+1,yt),(X0-1,yt)],(58,60,96),(92,92,132),rg,9)
    for i in range(-3,4): poly(im,[(i*.95-.05,yb),(i*.95+.05,yb),(i*.95+.05,yt),(i*.95-.05,yt)],(76,78,116));cv2.ellipse(im,P(i*.95+.47,yt-.16),(int(.10*PX*16),int(.035*PX*16)),0,0,360,(255,240,190),-1,cv2.LINE_AA,4)
    poly(im,[(X0-1,yb),(X1+1,yb),(X1+1,yb+.05),(X0-1,yb+.05)],(196,202,220),6)
    for i in range(30): poly(im,[(X0+i*.18,yb-.05),(X0+i*.18+.09,yb-.05),(X0+i*.18+.09,yb),(X0+i*.18,yb)],(120,78,64),4)
    cave(im,blob(-.02,DINO+.0,1.30,1.32,rg,30,.045,3.),(96,66,104),(150,98,112),rg)
    b=blob(0,DINO-1.22,1.04,.17,rg,24,.03);poly(im,b,(204,156,98),7)
    cave(im,blob(-.02,DRAG+.0,1.32,1.62,rg,30,.045,3.),(66,26,58),(176,50,52),rg)
    b=blob(0,DRAG-1.42,1.05,.24,rg,24,.03,2.6);poly(im,b,(200,60,40),8);b=blob(0,DRAG-1.43,.96,.17,rg,24,.03,2.6);poly(im,b,(255,140,44));b=blob(-.1,DRAG-1.42,.7,.085,rg,24,.06,2.4);poly(im,b,(255,216,96))
    # grass on top
    x=np.linspace(X0,X1,420);e=-.20-.07*np.abs(np.sin(x*9.))-.05*np.sin(x*4.1);t=.035*np.sin(x*3.)
    hole=np.abs(x)<.17
    for a,b in((x<=-.155,1),(x>=.155,1)): q=x[a];poly(im,np.concatenate([np.stack([q,0*q+.02],1),np.stack([q,e[a]],1)[::-1]]),(98,186,76),9);poly(im,np.concatenate([np.stack([q,0*q+.035],1),np.stack([q,0*q-.055],1)[::-1]]),(150,220,96))
    return im
def lut(d,tab):
    a=np.array([k for k,_ in tab],np.float32);c=np.array([v for _,v in tab],np.float32);return np.stack([np.interp(d,a,c[:,i]) for i in range(3)],-1).astype(np.float32)
ST_=np.random.default_rng(3).random((170,4))
def planet(X,Y,Rp,rot,k=1.,sky=0.,t=0.,glow=0.):
    """X,Y: world position of every pixel relative to the centre of the planet. k: scale of the layers"""
    r=np.hypot(X,Y).astype(np.float32);an=np.arctan2(Y,X)+rot;d=Rp-r;w=.035*np.sin(an*7)+.022*np.sin(an*17+1)+.02*np.sin(an*4+2);D=d+w*k*(d>.1)
    aa=np.float32(max(abs(X[0,1]-X[0,0]),abs(Y[0,1]-Y[0,0]),1e-5))*1.2;out=np.empty(r.shape+(3,),np.float32);out[:]=(26,24,66)
    B=[(0,(98,186,76)),(.13,(150,96,70)),(.40*k,(206,132,84)),(.70*k,(112,124,158)),(.98*k,(214,166,100)),(1.24*k,(150,44,60)),(1.50*k,(236,92,44))]
    for i,(b,c) in enumerate(B):
        q=np.clip((D-b if i else d)/aa+.5,0,1)[...,None];l=np.clip(1-np.abs((D-b if i else d))/(aa*2.6),0,1)[...,None] if i<6 else 0;v=A3(c)*(1-.10*((np.sin(an*(9+i*3)+D*9/k+i)*np.sin(an*(5+i)-D*13/k))>.35))[...,None];out=out*(1-q)+v*q
        if i<6: out=out*(1-l)+A3(INK)*l
    g=np.clip((D-.0)/aa+.5,0,1)*np.clip((.055-D)/aa+.5,0,1);out=out*(1-g[...,None])+A3((150,220,96))*g[...,None]
    c=Rp-1.62*k   # the core, light from inside
    if c>0:
        rr=r+.02*np.sin(an*9+t*2)
        for q,col in((c,(255,140,44)),(c*.86,(255,184,66)),(c*.68,(255,220,110)),(c*.46,(255,244,186))): m=np.clip((q-rr)/aa+.5,0,1)[...,None];out=out*(1-m)+A3(col)*m
    return out
if __name__=='__main__':
    im=build();cv2.imwrite('ground.png',np.concatenate([cv2.resize(im[i*H//5:(i+1)*H//5],None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA) for i in range(5)],1)[:,:,::-1])
