"""The painted cut through the sea bed: one tall picture (PX per unit) with a bathroom at every depth."""
import math,numpy as np,cv2
PX=220;X0=-5.6;X1=5.6;YT=5.0;YB=-51.
W=int((X1-X0)*PX);H=int((YT-YB)*PX);INK=(44,26,62)
SHF,OCF,ANF,LEV,BOT=-5.7,-14.9,-24.0,-33.2,-45.0
A3=lambda c:np.array(c,np.float32)
P=lambda x,y:(int(round((x-X0)*PX*16)),int(round((YT-y)*PX*16)))
def noise(h,w,cell,seed):
    r=np.random.default_rng(seed).random((h//cell+3,w//cell+3)).astype(np.float32);return cv2.resize(r,((w//cell+3)*cell,(h//cell+3)*cell),interpolation=cv2.INTER_CUBIC)[:h,:w]
def poly(im,pts,c,ink=0,ic=INK):
    q=np.array([P(*p) for p in pts],np.int32);cv2.fillPoly(im,[q],tuple(float(v) for v in c),cv2.LINE_AA,4)
    if ink: cv2.polylines(im,[q],True,ic,ink,cv2.LINE_AA,4)
def rect(im,x,y,w,h,c,ink=0): poly(im,[(x-w/2,y-h/2),(x+w/2,y-h/2),(x+w/2,y+h/2),(x-w/2,y+h/2)],c,ink)
def lines(im,pts,c,w): cv2.polylines(im,[np.array([P(*p) for p in pts],np.int32)],False,c,w,cv2.LINE_AA,4)
def disc(im,x,y,r,c,ink=0):
    if ink: cv2.circle(im,P(x,y),int((r*PX+ink*.5)*16),INK,-1,cv2.LINE_AA,4)
    cv2.circle(im,P(x,y),int((r*PX-(ink*.5 if ink else 0))*16),tuple(c),-1,cv2.LINE_AA,4)
def blob(cx,cy,rx,ry,rg,n=30,rough=.10,p=2.):
    a=np.linspace(0,2*np.pi,n*3,endpoint=False);k=1+rough*sum(np.sin(a*f+rg.random()*6.28)/f**.7 for f in(2,3,5));c=np.cos(a);s=np.sin(a);r=(np.abs(c)**p+np.abs(s)**p)**(-1/p)*k;return np.stack([cx+rx*c*r,cy+ry*s*r],1)
def room(im,pts,c0,c1,grout,ts,floor,fc,ink=12):
    m=np.zeros((H,W),np.uint8);q=np.array([P(*p) for p in pts],np.int32);x,y,w,h=cv2.boundingRect(q//16);x=max(0,x-8);y=max(0,y-8);w=min(W-x,w+16);h=min(H-y,h+16);cv2.fillPoly(m,[q],255,cv2.LINE_AA,4);k=m[y:y+h,x:x+w].astype(np.float32)/255
    X=X0+(x+np.arange(w))/PX;Y=YT-(y+np.arange(h))/PX;i=np.floor(X/ts).astype(int);j=np.floor(Y/ts).astype(int);ch=((i[None]+j[:,None])%2)[...,None];rn=np.random.default_rng(3).random((997,));v=rn[(i[None]*31+j[:,None]*57)%997][...,None]
    col=np.where(ch,A3(c0),A3(c1))*(.94+.10*v);u=np.abs(X/ts-np.round(X/ts))[None]*ts;u2=np.abs(Y/ts-np.round(Y/ts))[:,None]*ts;g=np.minimum(u,u2)<.022;col=np.where(g[...,None],A3(grout),col);hl=(np.minimum((X/ts)%1,1)[None]<.18)&(((Y/ts)%1)[:,None]>.70);col=np.where((hl&~g)[...,None],np.minimum(255,col*1.10+10),col)
    fm=(Y[:,None]<floor)*np.ones((1,w))>0;fy=np.clip((floor-Y)/1.0,0,1)[:,None,None];col=np.where(fm[...,None],A3(fc)*(1-.25*fy),col);e=(np.abs(Y[:,None]-floor)<.03)*np.ones((1,w))>0;col[e]=INK
    sh=np.roll(np.roll(k,int(.22*PX),0),int(.12*PX),1);sh=cv2.GaussianBlur(sh,(0,0),8);col=col*(.58+.42*sh[...,None])
    col=np.minimum(col,255);im[y:y+h,x:x+w]=(im[y:y+h,x:x+w]*(1-k[...,None])+col*k[...,None]).astype(np.uint8);cv2.polylines(im,[q],True,INK,ink,cv2.LINE_AA,4)
def coral(im,x,y,s,c,rg):
    def br(x,y,a,l,w):
        x2=x+math.cos(a)*l;y2=y+math.sin(a)*l;L.append((x,y,x2,y2,w))
        if w>.03*s:
            for d in(-.5,.45): br(x2,y2,a+d*rg.uniform(.7,1.2),l*.75,w*.70)
    L=[];br(x,y,math.pi/2+rg.uniform(-.2,.2),.42*s,.10*s)
    for ex,cc in((.035,INK),(0,c)):
        for a,b,e,f,w in L: cv2.line(im,P(a,b),P(e,f),cc,int((w+ex*2)*PX),cv2.LINE_AA,4)
def build():
    rg=np.random.default_rng(4);im=np.zeros((H,W,3),np.uint8);yy=YT-np.arange(H)/PX;xx=X0+np.arange(W)/PX
    v=np.clip(yy/YT,0,1)[:,None,None];im[:]=(A3((190,240,255))*(1-v)+A3((40,150,245))*v).astype(np.uint8)
    for x,y,k in((-1.75,1.55,.55),(1.6,2.35,.62),(-1.3,3.4,.6),(3.8,1.4,.8),(-4.2,2.4,.9)):
        for o,c in((-.05,(196,224,250)),(.02,(255,255,255))):
            for dx,dy,r in((-.75,0,.30),(-.3,.16,.42),(.22,.22,.48),(.68,.05,.34),(0,-.05,.42)): cv2.circle(im,P(x+dx*k,y+dy*k+o),int(r*k*PX*16),c,-1,cv2.LINE_AA,4)
    # rock, a new colour for every depth
    ST=[(.0,(74,176,190),(58,156,178),(150,226,216)),(-7.9,(84,126,214),(70,108,196),(150,186,244)),(-17.4,(104,88,184),(88,72,166),(170,152,232)),(-26.3,(84,58,140),(70,46,122),(134,104,196)),(-41.,(58,64,126),(48,52,110),(110,124,190))]
    n1=noise(H,W,150,8)*.65+noise(H,W,58,9)*.35;wob=lambda x,k:.20*np.sin(x*1.6+k*2)+.09*np.sin(x*4.3+k)
    for k,(y0,c,d,sc) in enumerate(ST):
        e=(y0+(wob(xx,k) if k else 0*xx))[None,:];m=yy[:,None]<e;col=np.where((n1>.60)[...,None],A3(d)*.90,np.where((n1>.44)[...,None],A3(d),A3(c)));im[m]=col[m].astype(np.uint8);yb=ST[k+1][0] if k<4 else YB
        if k: lines(im,[(x,y0+wob(x,k)) for x in np.linspace(X0,X1,200)],INK,10)
        for i in range(46):
            x=rg.uniform(X0,X1);y=rg.uniform(yb+.4,y0-.5);r=rg.uniform(.08,.24);b=blob(x,y,r*rg.uniform(1,1.4),r*.8,rg,12,.05,2.4);poly(im,b,A3(d)*.85,7);poly(im,(b-[x,y])*.80+[x-r*.10,y+r*.10],A3(sc)*.92);poly(im,(b-[x,y])*[.3,.2]+[x-r*.35,y+r*.35],np.minimum(255,A3(sc)*1.12))
    del n1
    C=[(255,96,130),(255,170,60),(255,120,200),(120,230,160)]
    for y in(-2.0,-3.6,-7.4,-8.6,-10.8,-15.9,-17.,-18.6,-20.,-25.4,-26.8,-40.):
        for s in(-1,1): coral(im,s*rg.uniform(2.35,3.0),y+rg.uniform(-.3,.3),rg.uniform(.8,1.3),C[int(rg.integers(4))],rg)
    # shark: a pink shower
    room(im,blob(0,-4.0,2.12,2.18,rg,30,.03,4.),(255,206,220),(255,232,238),(240,150,180),.42,SHF+.18,(120,206,220))
    lines(im,[(1.55,-5.3),(1.55,-2.6),(1.35,-2.32),(1.0,-2.32)],INK,34);lines(im,[(1.55,-5.3),(1.55,-2.6),(1.35,-2.32),(1.0,-2.32)],(226,234,246),20);poly(im,[(.72,-2.58),(1.28,-2.58),(1.10,-2.32),(.90,-2.32)],(226,234,246),9)
    for i in range(6): lines(im,[(.76+i*.10,-2.68),(.72+i*.115,-2.95)],(120,206,250),9)
    rect(im,-1.45,-3.75,.86,.09,(255,196,90),7)
    for x,h,c in((-1.72,.42,(110,220,150)),(-1.47,.30,(255,220,90)),(-1.22,.38,(140,150,255))): rect(im,x,-3.70+h/2,.18,h,c,7);rect(im,x,-3.70+h+.04,.10,.08,(255,255,255),6)
    # octopus: a hair salon
    room(im,blob(0,-12.3,2.72,2.95,rg,30,.03,4.),(255,236,160),(255,246,206),(236,196,110),.52,OCF+.25,(236,110,130))
    for x,y in [(-2.1,-10.6+.0),(2.1,-10.6)]+[(-2.1,-11.4),(2.1,-11.4),(-2.1,-12.2),(2.1,-12.2)]: disc(im,x,y,.19,(255,252,220),8);disc(im,x-.04,y+.05,.08,(255,255,255))
    poly(im,blob(0,-11.6,1.72,1.72,rg,30,.0,2.6),(255,160,90),11);poly(im,blob(0,-11.6,1.52,1.52,rg,30,.0,2.6),(178,232,248),8);poly(im,[(-1.0,-12.6),(-.6,-12.8),(.7,-10.5),(.3,-10.3)],(214,246,254));poly(im,[(-.4,-12.9),(-.25,-12.95),(1.0,-10.8),(.88,-10.7)],(214,246,254))
    # anglerfish: a green bathroom
    room(im,blob(0,-21.5,2.82,2.95,rg,30,.03,4.),(150,226,190),(190,242,214),(104,190,160),.50,ANF+.30,(250,214,150))
    rect(im,-1.75,-20.7,1.05,1.25,(150,90,60),10);rect(im,-1.75,-20.7,.80,1.0,(120,214,250),7);disc(im,-1.80,-20.85,.24,(255,214,64),7);disc(im,-1.66,-20.60,.17,(255,214,64),7);poly(im,[(-1.52,-20.66),(-1.38,-20.60),(-1.52,-20.54)],(255,140,40));disc(im,-1.62,-20.57,.03,INK)
    rect(im,1.9,-20.55,.95,.10,(255,196,90),7)
    for x,h,c in((1.62,.40,(255,120,130)),(1.90,.55,(120,150,255)),(2.16,.32,(255,220,90))): rect(im,x,-20.50+h/2,.20,h,c,7)
    poly(im,blob(0,ANF-.05,2.0,.17,rg,24,.02,2.4),(250,96,120),9);poly(im,blob(0,ANF-.05,1.7,.10,rg,24,.02,2.4),(255,214,220))
    # leviathan: a spa
    room(im,blob(0,LEV+.1,5.15,6.3,rg,30,.02,4.),(120,104,206),(142,126,226),(92,78,176),.90,LEV-4.6,(214,150,96),14)
    for x,y in((-4.35,-28.9),(4.35,-28.9),(-4.45,-31.),(4.45,-31.)): rect(im,x,y,.8,.12,(255,196,90),8);rect(im,x,y+.42,.34,.70,(255,246,226),8);poly(im,[(x-.11,y+.85),(x,y+1.28),(x+.11,y+.85),(x,y+.76)],(255,170,50),7);poly(im,[(x-.05,y+.86),(x,y+1.06),(x+.05,y+.86)],(255,244,160))
    # the bottom: white tiles, a floor with a hole
    room(im,[(X0-1,BOT-9),(X1+1,BOT-9),(X1+1,BOT+3.6)]+[(x,BOT+3.6+.18*math.sin(x*2.3)) for x in np.linspace(X1,X0,50)]+[(X0-1,BOT+3.6)],(206,228,244),(232,244,252),(150,180,214),.62,BOT+.15,(120,150,200),12)
    for i in range(-8,9): lines(im,[(i*.62,BOT+.12),(i*1.15,BOT-4)],(92,118,172),7)
    for y in(-.35,-.95,-1.8,-3.): lines(im,[(X0,BOT+y),(X1,BOT+y)],(92,118,172),7)
    return im
if __name__=='__main__':
    im=build();print(im.shape);cv2.imwrite('/tmp/claude-0/-home-claude-quackstack/26a16e08-c8e3-56c3-9b83-f9a4fd162624/scratchpad/wall.png',np.concatenate([cv2.resize(im[i*H//5:(i+1)*H//5],None,fx=.16,fy=.16,interpolation=cv2.INTER_AREA) for i in range(5)],1)[:,:,::-1])
