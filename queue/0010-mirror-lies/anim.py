"""The mirror lies. Real geometry, no trick in the picture: the mirror shows a flipped copy of the very same block (models.py explains the shape)."""
import os,sys,math,subprocess,numpy as np,cv2
import models as md
from PIL import Image,ImageDraw,ImageFont
import scene as s
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,norm
FPS=30;pi=math.pi
c01=lambda x:min(1.,max(0.,x)); seg=lambda t,a,b:c01((t-a)/(b-a)); io=lambda x:x*x*(3-2*x); eo=lambda x:1-(1-x)**3; mix=lambda a,b,u:a+(b-a)*u
def keys(t,*k):
    if t<=k[0][0]: return k[0][1]
    for (a,x),(b,y) in zip(k,k[1:]):
        if t<=b: return x+(y-x)*io((t-a)/(b-a))
    return k[-1][1]
# --- the clock ---
SPINS=[(1.10,1.90,1),(2.75,3.38,1),(4.75,5.40,1),(6.15,7.25,3)]      # start, end, half turns
S2,S3=3.95,7.60                                                       # block changes: arrow, mouse
DROP,LIFT=7.45,9.15                                                   # curtain
PEEK=(8.40,8.78)                                                      # something moves behind it
SCARE=9.28;RUN=10.45;SW0,SW1=10.55,11.45                              # the camera walks round
S4,S5=12.95,13.80;BK0,BK1=14.35,15.25;TEND=16.0;NF=480
G=T(0,1,0);Fm=np.diag([1,1,-1,1.]);Fm[2,3]=-2*md.MZ
SH1=(.72,.66,.88);f0=NOFOG
M4=lambda q:np.vstack([q['m'].reshape(3,4),[0,0,0,1]])
def spin_e(u): e=u*u*(3-2*u);return e+.055*math.sin(pi*u)*0+.0
def ang(t):
    a=0
    for h,e,n in SPINS:
        if t>h:
            u=seg(t,h,e);a+=n*pi*(1-(1-u)**2.2 if n>1 else io(u))
            w=t-e
            if 0<w<.5: a+=.07*math.exp(-w*9)*math.sin(w*34)
    if t>SW1: a+=1.0*io(seg(t,SW1+.1,S4))+.5*io(seg(t,S4+.1,S5))-1.5*io(seg(t,S5+.1,BK1-.1))
    return a
def shape(t):
    k='round' if t<S2 or t>=S5 else 'arrow' if t<S3 or t>=S4 else 'mouse';p=[h for h in(S2,S3,S4,S5) if t>=h];n=[h for h in(S2,S3,S4,S5) if t<h]
    y=1.;w=1.
    if n and n[0]-t<.13: u=1-(n[0]-t)/.13;y=max(.03,1-u*u);w=1+.10*u
    if p and t-p[-1]<.7: a=t-p[-1];y=max(.03,1-math.exp(-a*10)*math.cos(a*23));w=1+.10*math.exp(-a*12)
    for h,e,n_ in SPINS:
        if h-.14<t<h: y*=1-.10*math.sin(pi*seg(t,h-.14,h))
        if 0<t-e<.4: a=t-e;y*=1-.09*math.exp(-a*11)*math.cos(a*30)
    return k,y,w
def side(t): return io(seg(t,SW0+.1,SW1-.1))*(1-io(seg(t,BK0+.1,BK1-.05)))    # how far the camera has left the front
def limb(m0,a,b,r,col,sh=SH1,r2=None,f=HERO|f0|CAST):
    a=(m0@np.r_[a,1])[:3];b=(m0@np.r_[b,1])[:3];r=r*np.linalg.norm(m0[:3,0]);d=b-a;L=np.linalg.norm(d)+1e-6;d/=L;x=norm(np.cross(d,[.1,.2,1.]));z=np.cross(x,d);m=np.eye(4);m[:3,0]=x*r;m[:3,1]=d*L;m[:3,2]=z*r;m[:3,3]=a
    return [I('bar',m,col=col,shade=sh,line=3.,flags=f,rim=0),I('knob',T(*b)@Sc(r2 or r*1.3),col=(1,.62,.68) if r2 else col,shade=sh,line=3. if r2 else 0,flags=f,rim=0)]
MP=dict(x=-1.36,z=-1.33,y=0,yaw=.5,sq=1,tilt=0,lean=0,hy=0,hp=0,hr=0,ear=0,gx=0,gy=0,ps=1,es=1,open=0,brow=0,A=(.30,.22,.10),B=(-.30,.22,.10),blink=0,wag=0,step=0)
def mouse(p):
    f=HERO|f0|CAST;b=T(p['x'],p['y'],p['z'])@R(roty(p['yaw']))@Sc(.92);r=b@R(rotx(p['lean'])@rotz(p['tilt']))@Sc(1/math.sqrt(p['sq']),p['sq'],1/math.sqrt(p['sq']));o=[I('mbody',r,shade=SH1,line=3.6,flags=f,rim=.2)]
    h=r@T(0,.44,.02)@R(roty(p['hy'])@rotx(p['hp'])@rotz(p['hr']));o.append(I('mhead',h,shade=SH1,line=3.8,flags=f,rim=.2))
    for q in(-1,1):
        o.append(I('mear',h@T(q*.185,.285,-.03)@R(rotz(-q*(.42-p['ear']))@roty(q*.12))@Sc(1,1+.25*max(0,p['ear']),1),shade=SH1,line=3.6,flags=f,rim=0))
        eh=.10 if p['blink'] else 1;e=h@T(q*.098,.205,.170)@R(roty(q*.30)@rotx(-.12))@Sc(p['es']);o.append(I('ball',e@Sc(.070,.084*eh,.040),shade=(.86,.86,.97),line=3,flags=f,rim=0))
        if eh==1: g=e@T(p['gx'],p['gy'],.024);k=p['ps'];o+=[I('ball',g@Sc(.045*k,.056*k,.022),col=(.12,.09,.16),shade=(1,1,1),line=0,flags=f|NOINK|FLAT),I('ball',g@T(-.013*k,.022*k,.019)@Sc(.016*k,.018*k,.006),shade=(1,1,1),line=0,flags=f|NOINK|FLAT)]
        o+=limb(r,(q*.17,.34,.05),p['A'] if q>0 else p['B'],.038,(.68,.71,.86),r2=.050)
    o.append(I('mnose',h,shade=(.85,.6,.7),line=2.4,flags=f,spec=.5,rim=0))
    if p['open']>.05: o.append(I('mmouth',h@T(0,.045,.225)@Sc(.06+.02*p['open'],.075*p['open'],.045),shade=(1,1,1),line=2.6,flags=f,rim=0))
    o.append(I('mtooth',h@T(0,.012-.0*p['open'],.018),shade=(.9,.9,1),line=2.2,flags=f,rim=0))
    P=[np.array([.10*math.sin(p['wag']+i*.8)*i/5+0,.07+.05*i*i/6,-.18-.10*i]) for i in range(6)]
    for a,c in zip(P,P[1:]): o+=limb(r,a,c,.022,(1,.62,.68))
    return o
PATH=[np.array(v,float) for v in((-1.36,-1.33),(-1.62,.2),(-1.05,1.60),(.72,1.62))]
def along(u):
    u=c01(u)*3;i=min(2,int(u));w=u-i;P=PATH;a=P[max(0,i-1)];b=P[i];c=P[i+1];d=P[min(3,i+2)]
    q=.5*((2*b)+(c-a)*w+(2*a-5*b+4*c-d)*w*w+(3*b-a-3*c+d)*w**3);v=.5*((c-a)+2*(2*a-5*b+4*c-d)*w+3*(3*b-a-3*c+d)*w*w);return q,math.atan2(v[0],v[1])
def p_mouse(t):
    p=dict(MP);p['wag']=t*5;p['sq']=1+.018*math.sin(t*2*pi/.8);p['blink']=any(0<t-h<.09 for h in(.55,3.75,5.8,8.35,15.6));toM=2.6   # yaw towards the mirror
    if t<SW0 or t>BK1-.05:
        p['yaw']=.95;p['hy']=.1
        look=[(.35,.95),(2.0,2.5),(5.5,5.95),(7.3,7.5)]
        for a,b in look: u=io(seg(t,a,a+.12))*(1-io(seg(t,b,b+.12)));p['yaw']=mix(p['yaw'],2.0,u);p['ps']=mix(p['ps'],.7,u);p['es']=mix(p['es'],1.15,u)
        for h,e,n in SPINS:       # he shoves the table
            u=io(seg(t,h-.22,h-.05))*(1-io(seg(t,h+.10,h+.3)));k=io(seg(t,h-.05,h+.03))*(1-io(seg(t,h+.10,h+.3)))
            p['lean']+=-.30*u*(1-k)+.45*k;p['A']=(.20,.36+.02*u,mix(.10,.12,u)+.26*k);p['B']=(-.20,.36+.02*u,mix(.10,.12,u)+.26*k);
            if u: p['yaw']=mix(p['yaw'],.95,u)
            if 0<t-e<.5: p['y']=.22*math.sin(pi*seg(t,e,e+.28))
        if S3+.2<t<LIFT: w=io(seg(t,S3+.3,S3+.45));p['A']=(.36,mix(.22,.72,w)+.05*math.sin(t*22)*w,.12);p['yaw']=1.05;p['open']=.5*w;p['ear']=.1*math.sin(t*11)*w;p['hr']=.12*math.sin(t*11)*w
        if LIFT-.15<t<SCARE: p['yaw']=mix(1.05,1.75,io(seg(t,LIFT-.15,LIFT+.05)));p['A']=(.34,.5,.12);p['open']=.3
        if t>=SCARE and t<SW0+1:
            a=t-SCARE;p['yaw']=.62;p['hy']=0;p.update(es=1.42,ps=.38,ear=.55,open=1.25,A=(.36,.66+.03*math.sin(t*70),.10),B=(-.36,.66-.03*math.sin(t*70),.10));p['y']=max(0,2.6*a-7.2*a*a);p['tilt']=.03*math.sin(t*80);p['sq']=1+.20*math.exp(-a*7)*math.cos(a*22)
    r=0
    if t>=RUN and t<BK1: r=io(seg(t,RUN,SW1-.05)) if t<BK0 else 1-io(seg(t,BK0-.15,BK1-.1))
    if t>=RUN and t<BK1+.02:
        q,y=along(r);p['x'],p['z']=q
        if 0.01<r<.99:
            p['yaw']=y+(pi if t>BK0-.2 else 0);p['y']=.10*abs(math.sin(t*24));p['lean']=.30;p['tilt']=.10*math.sin(t*24);p['A']=(.30,.40+.12*math.sin(t*24),.12);p['B']=(-.30,.40-.12*math.sin(t*24),.12)
            if t<BK0: p.update(es=1.35,ps=.5,open=1,ear=.4)
            else: p.update(es=1,ps=1,open=0,ear=-.1)
        elif t<BK0:
            a=t-SW1;p.update(yaw=pi-.55,y=0,lean=0,tilt=0,es=1.22,ps=.75,open=.0,ear=.05,gx=0);u=io(seg(a,.2,.4));p['yaw']=mix(pi-.4,1.05,io(seg(t,S4-.55,S4-.35))*(1-io(seg(t,S4-.05,S4+.1))))   # block, then us, then block
            if S4-.6<t<S4: k=io(seg(t,S4-.5,S4-.35))*(1-io(seg(t,S4-.05,S4+.05)));p['A']=(mix(.3,.40,k),mix(.22,.50,k),.12);p['B']=(-p['A'][0],p['A'][1],.12);p['hr']=.22*k
            else: p['hr']=.25*math.sin(a*3.0)
            for h in(S4,S5):
                if 0<t-h<.35: p['y']=.26*math.sin(pi*seg(t,h,h+.35));p['ear']=.4
    return p
RN=np.random.default_rng(7).random((9,60,8))
def puffs(t):
    o=[]
    for k,h in enumerate((S2,S3,S4,S5)):
        a=(t-h+.03)/.42
        if 0<=a<1:
            for i in range(22): r=RN[k,i];an=(i+r[0])/22*2*pi;rr=.9+.75*eo(a);z=.20*(.6+.8*r[2])*(1-a)**.6;o.append(I('puff',T(rr*math.cos(an),.2+.35*r[1]+.25*a,rr*math.sin(an))@Sc(max(z,.004)),(1,.98,1),(.80,.78,.96),2.6,HERO|f0|CAST,rim=0,emis=.1))
    return o
def flip(o,tint=(.84,.93,1.)):
    m=[]
    for q in o: c=q.copy();c['m']=(Fm@M4(q))[:3].ravel();c['col']=np.array(tint)*q['col'];c['flags']=int(q['flags'])&~HERO;m.append(c)
    return m
def curtain(t):   # 0 up, 1 down
    if t<DROP or t>LIFT+.6: return 0
    a=seg(t,DROP,DROP+.22);d=a*a;w=t-DROP-.22
    if w>0: d=1-.05*math.exp(-w*9)*abs(math.sin(w*20))
    for h in PEEK: d-=.075*math.sin(pi*seg(t,h,h+.24))
    return d*(1-eo(seg(t,LIFT,LIFT+.16)))
def cast(t):
    k,y,w=shape(t);sd=side(t);B=T(0,.14,0)@R(roty(ang(t)));H=HERO|f0|CAST
    ls=tuple(mix(1,x,sd) for x in(.70,.64,.88))
    o=[I('lid_'+k,B@Sc(w,y,w),shade=ls,line=0 if k=='arrow' else 4.4,flags=H|NOSHADOW,rim=0),I('wal_'+k,B@Sc(w,y,w),shade=(.74,.68,.88),line=4.4,flags=H|NOSHADOW,rim=0),I('table',R(roty(ang(t))),shade=SH1,line=4,flags=H,rim=0)]
    for i in range(16): a=i/16*2*pi;o.append(I('bulb',R(roty(ang(t)))@T(1.445*math.cos(a),.05,1.445*math.sin(a))@Sc(.034),col=(1,.5,.62) if i%2 else (1,1,1),shade=SH1,line=1.6,flags=H,rim=0))
    o+=mouse(p_mouse(t))+puffs(t);fl=[I('floor',T(),shade=(.60,.52,.80),line=0,flags=f0|NOINK,rim=0)]
    o+=flip(o)+fl+flip(fl,(.80,.92,1.06))
    o+=[I('wall',T(),shade=SH1,line=0,flags=f0|NOINK|NOSHADOW,rim=0),I('frame',T(),shade=(.86,.66,.72),line=4,flags=f0|NOSHADOW,rim=0)]
    n=0
    for i in range(27):   # bulbs round the frame, chasing
        g=md.g;X=md.MW_+g/2;Y=md.MT+g/2
        x,yy=(-X,.25+i*(Y-.25)/9) if i<9 else (-X+(i-9)*2*X/9,Y) if i<18 else (X,Y-(i-18)*(Y-.25)/9)
        on=(i-int(t*9+1e-6))%3==0;o.append(I('bulb',T(x,yy,-md.MZ+.17)@Sc(.068 if on else .058),col=(1,.98,.78) if on else (1,.62,.30),shade=(1,1,1),line=2.4,flags=f0|NOSHADOW,rim=0))
    d=curtain(t)
    if d>.01: L=(md.MT+.02)*d;o+=[I('curt',T(0,md.MT,-md.MZ+.035)@Sc(1,L,1),shade=SH1,line=0,flags=f0|NOINK|NOSHADOW,rim=0),I('hem',T(0,md.MT-L+.07,-md.MZ+.07),shade=SH1,line=3,flags=f0|NOSHADOW,rim=0)]
    for q in o: q['m']=(G@M4(q))[:3].ravel()
    return o
FOV=.2
HITS=[(e,9,12) for _,e,_ in SPINS]+[(S2,20,9),(S3,20,9),(DROP+.22,14,11),(SCARE,34,6),(S4,20,9),(S5,20,9)]
def cam(t):
    v=side(t);yw=1.12*v;pt=mix(pi/4,.44,v)
    H=keys(t,(0,6.42),(1.2,6.30),(2.2,6.42),(S2,6.35),(S2+.2,6.5),(6.1,6.35),(7.2,6.05),(S3,6.40),(LIFT,6.2),(SCARE+.1,5.45),(RUN,5.25),(SW1,5.7),(S4,5.3),(BK0,5.2),(BK1,6.42),(TEND,6.42))
    uc=keys(t,(0,1.60),(LIFT,1.60),(SCARE+.1,2.05),(RUN,2.12),(SW1,1.6),(BK0,1.6),(BK1,1.60));tx=keys(t,(LIFT,0),(SCARE+.1,-.20),(RUN,-.22),(SW1,0))
    tg=np.array([tx,uc/md.C,0])*(1-v)+np.array([-.05,.78,.12])*v;sh=np.zeros(2)
    for h,am,q in HITS:
        a=t-h
        if 0<a<1.2: sh+=am*math.exp(-a*q)*np.array([math.sin(a*83),math.cos(a*71)])
    return tg,H,pt,yw,sh
def proj(f,P):
    q=np.array(P,float)-np.array(f.cam[:]);z=q@np.array(f.f[:]);return f.cx+f.focal*(q@np.array(f.r[:]))/z,f.cy-f.focal*(q@np.array(f.u[:]))/z
def frame(t):
    tg,H,pt,yw,sh=cam(t);f=s.cam_frame(tg+np.array([0,1,0]),H/2/math.tan(FOV/2),pt,yw,FOV,46,ext=5.6,shake=sh,light=(-.40,.86,.30));f.cloudT=1
    im,he=s.render(f,cast(t));h,w=im.shape[:2]
    # light on the glass: two slanted streaks inside the mirror, behind everything that stands in front of it
    d=curtain(t);z=-md.MZ+.0;yb=1.10;yt=1+md.MT*(1-d)-.02
    if yt-yb>.3:
        ov=np.zeros((h,w),np.uint8);mk=np.zeros((h,w),np.uint8);X=md.MW_;cv2.fillConvexPoly(mk,np.int32([proj(f,(a,b,z)) for a,b in((-X,yb),(X,yb),(X,yt),(-X,yt))]),255,cv2.LINE_AA)
        sx=-1.1+.10*math.sin(t*2*pi/TEND)+2.2*yw
        for a,b in((0,.42),(.56,.68)): cv2.fillConvexPoly(ov,np.int32([proj(f,(sx+x_,y_,z)) for x_,y_ in((a-.2,yb),(b-.2,yb),(b+2.0,1+md.MT),(a+2.0,1+md.MT))]),255,cv2.LINE_AA)
        A=(ov/255.*mk/255.*(1-he/255.)*.11)[...,None];im=(im*(1-A)+255*A).astype(np.uint8)
    return im
_c={}
def text(tx,sz,co):
    if (tx,sz,co) not in _c:
        im=Image.new('RGBA',(1300,520),(0,0,0,0));ImageDraw.Draw(im).multiline_text((650,260),tx,font=ImageFont.truetype(md.FONT,sz),anchor='mm',align='center',spacing=4,fill=co,stroke_width=sz//7,stroke_fill=(40,26,84,255));_c[tx,sz,co]=np.asarray(im).astype(np.float32)
    return _c[tx,sz,co]
Wt=(255,255,255);Yl=(255,220,70);Rd=(255,92,88);Q_='CIRCLE OR SQUARE?'
TXT=[(-9,1.75,Q_,84,Wt,.075,0),(1.90,S2-.1,'SAME BLOCK.',124,Yl,.075,0),(S2+.12,4.72,'TURN IT LEFT',118,Wt,.075,0),(5.38,6.12,'NOPE.',170,Yl,.078,-3),(7.05,DROP,'NOPE!!',190,Yl,.078,3),(S3+.12,LIFT-.02,'GUESS THE MIRROR',86,Wt,.075,0),(SCARE,RUN,'CAT!',230,Rd,.085,-4),(SW1-.05,S5-.12,'NEITHER.',165,Yl,.115,0),(BK1-.12,TEND+9,Q_,84,Wt,.075,0)]
def final(t):
    im=frame(t);H,W=im.shape[:2];z=1.
    if -.001<=t-SCARE<.06: im=cv2.addWeighted(im,.6,np.full_like(im,255),.4,0)
    for h,am in [(e,.022) for _,e,_ in SPINS]+[(S2,.04),(S3,.04),(SCARE,.06),(S4,.04),(S5,.04)]:
        a=t-h
        if 0<=a<.5: z=max(z,1+am*math.exp(-a*11))
    if z>1.002: im=cv2.warpAffine(im,np.float32([[z,0,W*.5*(1-z)],[0,z,H*.5*(1-z)]]),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
    if 'v' not in _c or _c['v'].shape[0]!=H: Y,X=np.mgrid[0:H,0:W];_c['v']=(1-.12*np.clip(np.hypot((X/W-.5)*1.1,Y/H-.5)/.72,0,1)**2.6)[...,None].astype(np.float32)
    im=(im*_c['v']).astype(np.uint8);sm=cv2.resize(im,(W//4,H//4),interpolation=cv2.INTER_AREA);b=cv2.GaussianBlur(cv2.subtract(sm,(232,232,232,0)),(0,0),W/108);im=cv2.add(im,cv2.resize(cv2.convertScaleAbs(b,alpha=.4),(W,H)))
    for a,b,tx,sz,co,yy,rot in TXT:
        if a<=t<b:
            y=1 if a<0 else seg(t,a,a+.2);k=(.4+.6*eo(y)+.22*math.sin(pi*y))*W/1080;al=1 if b>TEND else 1-seg(t,b-.08,b);m=cv2.getRotationMatrix2D((650,260),-rot,k);m[:,2]+=np.array([W*.5-650,H*yy-260]);q=cv2.warpAffine(text(tx,sz,co),m,(W,H),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR);h=int(H*.30);A=q[:h,:,3:]/255*al;im=im.copy();im[:h]=(im[:h]*(1-A)+q[:h,:,:3]*A).astype(np.uint8)
    return im
def sheet(out,ts,co=8,w=270):
    n=len(ts);co=min(co,n);h=w*16//9;S_=Image.new('RGB',(w*co,h*((n+co-1)//co)))
    for i,t in enumerate(ts): S_.paste(Image.fromarray(final(t)).resize((w,h),Image.LANCZOS),(w*(i%co),h*(i//co)))
    S_.save(out)
if __name__=='__main__':
    m=sys.argv[1]
    if m=='sheet': s.start(540,960);sheet(sys.argv[2],[float(x) for x in sys.argv[3:]])
    elif m=='still': s.start(1080,1920);Image.fromarray(final(float(sys.argv[3]))).save(sys.argv[2])
    else:
        a,b,o=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4];k=540 if m=='prev' else 1080;s.start(k,k*16//9);e=subprocess.Popen(f'ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s {k}x{k*16//9} -r {FPS} -i - -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -threads 1 {o}'.split(),stdin=subprocess.PIPE)
        for i in range(a,b): e.stdin.write(final(i/FPS).tobytes())
        e.stdin.close();assert e.wait()==0
