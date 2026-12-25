import os,sys,math,subprocess,numpy as np,cv2
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
from PIL import Image,ImageDraw,ImageFont
import scene as s
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,FLAT,NOFOG,NOSHADOW,HERO,GLOBE,norm
FPS=30
c01=lambda x:min(1.,max(0.,x)); seg=lambda t,a,b:c01((t-a)/(b-a)); io=lambda x:x*x*(3-2*x); eo=lambda x:1-(1-x)**3; ei=lambda x:x**3
back=lambda x:1+2.70158*(x-1)**3+1.70158*(x-1)**2
def keys(t,k):
    if t<=k[0][0]: return k[0][1]
    for (a,x),(b,y) in zip(k,k[1:]):
        if t<=b: return x+(y-x)*io((t-a)/(b-a))
    return k[-1][1]
# beat: name, S before, S after, look, antic, suck, gulp, grow
E8=450/63/30   # one eighth note; the whole film is 63 of them = 450 frames
B=[('donut',1,10,.22,.28,3*E8-.50,E8,2*E8),('tree',10,50,.27,.23,3*E8-.50,E8,2*E8),('house',50,1000,.27,.23,3*E8-.50,E8,2*E8),('tower',1000,1e4,.21,.22,3*E8-.43,E8,2*E8),('mount',1e4,1e7,.27,.23,3*E8-.50,E8,5*E8),('moon',1e7,4e7,.66,.30,5*E8-.96,E8,3*E8),('globe',4e7,4e7,.86,.32,6*E8-1.18,2*E8-.02,.02)]
t=0;TB=[]
for b in B:
    e=[t]
    for d in b[3:]: e.append(e[-1]+d)
    TB.append(e);t=e[-1]
TA=t; T_CAM=TA+6*E8; T_LUNGE=T_CAM+E8; T_BLK=T_LUNGE+E8; T_Z=T_BLK+.5*E8; NF=450; TEND=15.0; assert abs(T_Z+4.5*E8-TEND)<1e-6
REST={'donut':(.41,.20,.30),'tree':(.43,0,.16),'house':(.44,0,.20),'tower':(.41,0,.24),'mount':(.44,0,.14),'moon':(.53,.88,.14),'globe':(0,0,0)}
STG=[dict(p=.10,y=.62,D=5.0,w=-.05),dict(p=.13,y=.62,D=5.05,w=.06),dict(p=.17,y=.60,D=5.1,w=-.08),dict(p=.19,y=.62,D=5.2,w=.05),dict(p=.16,y=.64,D=5.2,w=-.06),dict(p=.10,y=.40,D=6.3,w=.04),dict(p=.05,y=.42,D=5.4,w=0)]
def growth(t):
    lg=math.log10(B[0][1])
    for b,e in zip(B,TB):
        if t>e[4]:
            x=seg(t,e[4]+.10*(e[5]-e[4]),e[5]-.02); a,c=math.log10(b[1]),math.log10(b[2]); lg=a+(c-a)*(eo(x) if b[0]!='mount' else io(x)**.9)
    return 10**lg
def pose(t):
    p=dict(s.P0);k=max(i for i,e in enumerate(TB) if t>=e[0]-1e-9) if t<TA else None
    lo=lambda n:{'donut':(.10,.014,-.020),'tree':(-.10,.014,.012),'house':(.04,.014,-.012),'tower':(-.16,.014,.020),'mount':(-.06,.014,.008),'moon':(-.22,.014,.022),'globe':(.34,.006,-.026)}[n]
    p['x']=-.24
    if k is not None:
        b=B[k];e=TB[k];n=b[0];h,gx,gy=lo(n);d5=e[5]-e[4];st=0. if k else -.12
        o0=.22 if k==0 else .10
        p['open']=keys(t,[(e[0],o0 if k==0 else 0),(e[0]+.6*(e[1]-e[0]),o0),(e[1],o0+.04),(e[1]+.62*(e[2]-e[1]),1.08),(e[2],1.0),(e[2]+.72*(e[3]-e[2]),1.0),(e[3]+.02,0),(e[5],0)])
        p['lean']=keys(t,[(e[0],0),(e[1],.03),(e[1]+.7*(e[2]-e[1]),-.24),(e[2],-.20),(e[2]+.45*(e[3]-e[2]),.24),(e[3],.18),(e[3]+.5*(e[4]-e[3]),-.05),(e[4],0)])
        p['hp']=keys(t,[(e[0],h if k==0 else 0),(e[0]+.5*(e[1]-e[0]),h),(e[1],h),(e[2],-.26+h*.5),(e[3]-.04,.10+h*.4),(e[3]+.4*(e[4]-e[3]),-.20),(e[4],0)])
        g=keys(t,[(e[0],1 if k==0 else 0),(e[0]+.10,1),(e[3],1),(e[4],0)]);p['gx']=gx*g;p['gy']=gy*g
        p['ps']=keys(t,[(e[0],1.12 if k==0 else 1),(e[0]+.18,1.18),(e[2],1.22),(e[3],1),(e[4],1),(e[4]+.3*d5,1.16),(e[5],1.12 if 0 else 1)])
        x=seg(t,e[3]-.02,e[4]);p['ba']=.085*math.sin(math.pi*x)**.8 if 0<x<1 else 0;p['by']=.62-.36*io(x)
        p['belly']=keys(t,[(e[3],0),(e[4]-.04,.075),(e[4]+.12*d5,.085),(e[4]+.45*d5,-.012),(e[5],0)])
        p['blink']=keys(t,[(e[3]-.03,0),(e[3]+.05,1),(e[4]-.03,1),(e[4]+.06,0)])
        p['sq']=keys(t,[(e[0],1),(e[1],1),(e[2]-.03,1.08),(e[3],.94),(e[4]-.02,.98),(e[4]+.15*d5,.80),(e[4]+.36*d5,1.24),(e[4]+.62*d5,.93),(e[4]+.82*d5,1.03),(e[5],1)])
        p['hop']=keys(t,[(e[4]+.18*d5,0),(e[4]+.40*d5,.13),(e[4]+.64*d5,0)]) if n!='globe' else 0
        fl=seg(t,e[4]+.15*d5,e[5]);p['wing']=keys(t,[(e[1],0),(e[2],.55),(e[3],.35),(e[4],.05)])+(1.0*math.exp(-3.2*fl)*(.75+.25*math.cos(fl*18)) if 0<fl<1 else 0)
        if n=='globe':
            f=t-e[0]; j=seg(t,e[0]+.40,e[1]+.20);p['hop']=.62*eo(j);p['sq']*=keys(t,[(e[0]+.26,1),(e[0]+.38,.84),(e[0]+.52,1.14),(e[1]+.1,1)]);p['wing']+=.9*io(seg(t,e[0]+.38,e[0]+.55))*(1-seg(t,e[3],e[4]))+.35*math.sin(f*40)*seg(t,e[0]+.4,e[0]+.5)*(1-seg(t,e[2],e[3]))
            p['x']=-.24+.02*io(seg(t,e[0]+.3,e[1]));p['yaw']=.80-.12*j
            p['hp']=keys(t,[(e[0],0),(e[0]+.22,.36),(e[1],.42),(e[2],.05),(e[3],.12),(e[3]+.15,-.2),(e[4],0)]);p['gy']=-.026*g
        if k==0 and t<.01: pass
    if t>=TA-.0: # alone in space
        a=t-TA;bob=.62+.03*math.sin(a*3.0+1.57)-.03; p['hop']=bob;p['x']=-.22+.20*io(seg(t,TA+.05,TA+1.2));p['yaw']=.68
        p['yaw']=keys(t,[(TA,.68),(TA+.12,.68),(TA+.30,-.62),(TA+.62,-.62),(TA+.82,.70),(TA+1.05,.70),(TA+1.28,.0)])
        p['gx']=keys(t,[(TA,0),(TA+.10,-.016),(TA+.60,-.016),(TA+.72,.016),(TA+1.04,.016),(TA+1.16,0)]);p['ps']=keys(t,[(TA+1.0,1),(TA+1.24,.66),(T_CAM-.02,.66),(T_CAM+.12,1.30)])
        p['blink']=keys(t,[(TA+.40,0),(TA+.45,1),(TA+.51,0),(TA+1.26,0),(TA+1.30,1),(TA+1.36,0)]);p['wing']=.18+.14*math.sin(a*7);p['wx']=.1*math.sin(a*5)
        p['sq']=keys(t,[(TA+1.24,1),(TA+1.32,1.07),(TA+1.40,1),(T_CAM,1),(T_CAM+.14,.92),(T_LUNGE,1.06)])
        p['open']=keys(t,[(T_CAM,0),(T_CAM+.20,1.10),(T_LUNGE,1.05),(T_BLK,1.15)]);p['hp']=keys(t,[(T_CAM,0),(T_CAM+.18,-.10),(T_LUNGE,-.04),(T_BLK,.02)]);p['lean']=keys(t,[(T_CAM,0),(T_CAM+.16,-.14),(T_BLK,.10)])
        p['wing']+=keys(t,[(T_CAM,0),(T_CAM+.16,.9),(T_BLK,1.2)])
    if t>=T_Z: return pose(0)
    return p
def mouth(p):
    sq=p['sq'];sx=1/math.sqrt(sq);A=T(p['x'],p['hop'],p['z'])@R(roty(p['yaw']))@T(0,.12,0)@R(rotx(p['lean'])@rotz(p['tilt']))@T(0,-.12,0)@Sc(sx,sq,sx)@T(0,s.NY,s.NZ)@R(roty(p['hy'])@rotx(p['hp'])@rotz(p['hr']))@T(0,-s.NY,-s.NZ)
    return (A@np.array([0,.70,.40,1]))[:3],(A@np.array([0,.70,.30,1]))[:3]
rg=np.random.default_rng(2)
APP=[(rg.uniform(-1,1),rg.uniform(-.5,.7),rg.uniform(-1,1)) for _ in range(40)];APP=[np.array(a)/np.linalg.norm(a) for a in APP if a[2]>-.4][:15]
PAL={'donut':[(255,112,160),(236,176,104),(255,255,255),(94,206,255)],'tree':[(94,186,78),(122,206,92),(240,60,54),(158,102,66)],'house':[(232,84,70),(255,240,210),(196,108,90),(122,206,240)],'tower':[(236,242,250),(92,168,224),(240,96,86)],'mount':[(158,152,186),(250,252,255),(104,176,122)],'moon':[(238,234,222),(206,200,196)],'globe':[(62,150,220),(150,196,104),(255,255,255)]}
def parts(n):
    if n=='donut': return [(k,np.eye(4),(1,1,1),sh,ln,sp) for k,sh,ln,sp in(('donut',(.80,.64,.62),3.6,0),('icing',(.88,.66,.80),2.2,.6),('sprk',(.8,.75,.85),0,0))],7.8/3.0*1.0,(0,0,0)
    if n=='tree': 
        o=[('trunk',np.eye(4),(1,1,1),s.SH,3.4,0),('crown',T(0,2.15,0)@Sc(1.12),(1,1,1),(.62,.74,.72),3.8,0)]+[('apple',T(0,2.15,0)@T(*(a*1.10))@Sc(.15),(1,1,1),(.80,.62,.70),2.6,.8) for a in APP]; return o,.305,(0,1.6,0)
    if n=='house': return [('house0',np.eye(4),(1,1,1),s.SH,3.2,0)],.066,(0,4.5,0)
    if n=='tower': return [('big',np.eye(4),(1,1,1),s.SH,3.2,0)],.00335,(0,170,0)
    if n=='mount': return [('mt0',Sc(.46,.96,.46),(1,1,1),(.72,.74,.94),3.6,0)],1.,(0,.36,0)
    if n=='moon': return [('moon',np.eye(4),(1,1,1),(.62,.62,.84),3.8,0)],.40,(0,0,0)
def item(n,t):
    k=[b[0] for b in B].index(n);e=TB[k];
    if t>e[3]: return []
    S=growth(t);p=pose(t);mo,_=mouth(p);wob=seg(t,e[1],e[2]);u=seg(t,e[2]-.01,e[3]-.03)
    if n=='globe':
        if t<e[0]+.40: return []
        Rg=s.np.float64(6.371e6/(.3*4e7)); j=seg(t,e[0]+.40,e[1]+.16); c0=np.array([0,-Rg,0]); rest=np.array([.37,.98,.34]); c=c0+(rest-c0)*io(j)+np.array([.24*math.sin(math.pi*io(j)),0,.12*math.sin(math.pi*io(j))]); st=1
        c=c+(mo-c)*ei(u)**.8; sc=Rg*(1-.32*io(j))*((1-u)**.8*.97+.03)
        d=norm(mo-rest);stx=1+.8*math.sin(math.pi*u);A=np.eye(4);A[:3,:3]=(np.eye(3)+(stx-1)*np.outer(d,d))/math.sqrt(stx)
        return [I('ball',T(*c)@A@Sc(sc),line=4.0 if j>0 else 0,flags=HERO|NOFOG|GLOBE|CAST|(NOINK if j<=0.02 else 0),shade=(.5,.5,.8))]
    ps,sc,pv=parts(n);q=e and B[k][1]/S;pop=1.
    if q>1.0001 and n!='moon':
        if q>5: return []
        pop=io(c01((5-q)/2.2))
    if n=='moon':
        x=eo(seg(t,e[0]-.42,e[0]+.34)); 
        if x<=0: return []
        r=np.array(REST[n]);base=np.array([2.0,2.3,-3.0])+(r-np.array([2.0,2.3,-3.0]))*x;q=1;base=base+np.array([0,.018*math.sin(t*4),0])
    else: base=np.array(REST[n],float)*q
    size=sc*q*pop
    if n=='donut': size=1/.3
    if n=='donut': ro=roty(-.25)@rotx(1.02)@roty(.4)
    elif n=='house': ro=roty(-.62)
    elif n=='tower': ro=roty(-.55)
    elif n=='mount': ro=roty(.6)
    elif n=='moon': ro=roty(.5+t*.35)@rotx(.3)
    else: ro=roty(.3)
    pvv=np.array(pv,float)*size; c0=base+pvv
    j=wob*(1-u);lean=.10*wob+.05*math.sin(t*62)*j; c=c0+np.array([-.02*wob,.012*abs(math.sin(t*50))*j,0])
    uu=u**1.7;c=c+(mo-c)*uu+np.array([0,.09*math.sin(math.pi*u),0]);k_=(1-u)**.72*.96+.04 if u<1 else 0
    d=norm(mo-c0);st=1+(1.5 if n=='tower' else .8)*math.sin(math.pi*min(1,u*1.05));A=np.eye(4);A[:3,:3]=(np.eye(3)+(st-1)*np.outer(d,d))/math.sqrt(st)
    rz=lean+u*(1.35 if n in('tower','tree') else .6);Mx=T(*c)@A@R(rotz(rz)@ro)@Sc(size*k_)@T(*(-np.array(pv,float)))
    return [I(me,Mx@m,col,sh,ln*(.5+.5*min(1,1/q)) if q>1 else ln,HERO|CAST|NOFOG|(NOINK if ln==0 else 0),spec=sp,rim=.35 if n!='mount' else 0) for me,m,col,sh,ln,sp in ps]
RN=np.random.default_rng(7).random((40,64,6))
def fx(t):
    o=[];S=growth(t)
    for k,(b,e) in enumerate(zip(B,TB)):
        n=b[0]
        a=t-(e[3]-.03)   # crumbs
        if 0<a<.75:
            mo,_=mouth(pose(e[3]-.03))
            for i in range(18):
                r=RN[k,i];v=np.array([.25+1.1*r[0]*(1 if r[1]>.25 else -.7),.5+1.9*r[2],-.3+1.5*r[3]]);g=0 if n in('moon','globe') else -5.2
                q=mo+v*a*(1 if g else .9)+np.array([0,.5*g*a*a,0]);z=(.014+.024*r[4])*(1-(a/.75)**3)
                if g and q[1]<.015: q[1]=.015
                o.append(I('crumb',T(*q)@R(roty(r[5]*6+a*9)@rotx(r[0]*6+a*11))@Sc(z),np.array(PAL[n][i%len(PAL[n])])/255,line=1.8,flags=HERO|NOFOG|NOSHADOW,rim=0))
        if n!='globe' and k<5:   # dust ring
            a=(t-(e[4]+.16*(e[5]-e[4])))/.55
            if 0<a<1:
                for i in range(15):
                    r=RN[k+8,i];an=i/15*6.283+r[0]*.4;rr=.24+.86*eo(a)*(.8+.4*r[1]);z=.13*(.6+.7*r[2])*math.sin(math.pi*min(1,a*1.02))**.7*(1-a*.35)
                    o.append(I('puff',T(-.24+rr*math.cos(an),.03+.13*a*r[3]+z*.4,rr*math.sin(an))@R(roty(r[4]*6))@Sc(z),(1,1,1),(.86,.84,.94),2.2,NOFOG|NOSHADOW|HERO,rim=0,emis=.2))
        if e[1]+.05<t<e[3]-.02:   # suction streaks
            mo,_=mouth(pose(t))
            for i in range(20):
                r=RN[k+16,i];ph=(t*3.6+r[0])%1.; an=r[1]*6.283;rad=.25+.55*r[2];src=np.array([.75+.35*r[3],mo[1]+rad*math.sin(an),mo[2]+.25+rad*math.cos(an)*.8]);q=src+(mo-src)*ph**1.4;d=norm(mo-src);
                f=norm(np.cross(d,[0,0,1.]));g=np.cross(d,f);m=np.eye(4);m[:3,:3]=np.stack([d,f,g],1);l=.085*math.sin(math.pi*min(1,ph*1.42))*(.6+.8*r[4])
                if ph>.69: continue
                o.append(I('ball',T(*q)@m@Sc(l,.0045,.0045),(1,1,1),(1,1,1),0,HERO|NOFOG|FLAT|NOINK))
    return o
def camera(t):
    S=growth(t);k=len(STG)-1;f=1
    for i,e in enumerate(TB):
        if t<e[5]: k=i;f=io(seg(t,e[4]+.1*(e[5]-e[4]),e[5]));break
    a=STG[min(k,6)];b=STG[min(k+1,6)];c={q:a[q]+(b[q]-a[q])*f for q in a};D=c['D'];sh=(0,0)
    for i,e in enumerate(TB[:6]):
        d=e[5]-e[4];D*=keys(t,[(e[4]+.12*d,1),(e[4]+.36*d,.83 if i!=4 else .90),(e[5]+.05,1)])
        D*=keys(t,[(e[1],1),(e[2],.965),(e[3],.95),(e[4],1)])
        for t0,am in((e[3],9),(e[4]+.64*d,13)):
            q=t-t0
            if 0<q<.35: sh=(sh[0]+am*math.exp(-q*13)*math.sin(q*95),sh[1]+am*math.exp(-q*13)*math.cos(q*80))
    tgt=[0,c['y'],0];yaw=c['w']+.02*math.sin(t*1.1);pitch=c['p']
    if k==6 and t<TA or t>=TA:
        e=TB[6];x=io(seg(t,e[0]+.3,e[2]));tgt=[.02*x,.42+.66*x,0];D=5.4-.5*x;pitch=.05
    sp=seg(math.log10(S),4.75,6.3);return dict(tgt=tgt,D=D,pitch=pitch,yaw=yaw,fov=.53,shake=sh),sp,S
def cam0(): c,_,_=camera(0);return c
def frame(t):
    if t>=T_Z:   # pull back out of the pupil into the first frame
        c=cam0();p=pose(0);f=s.cam_frame(S=1,t=0,blob=(p['x'],p['z'],.34,.8),**c);x=seg(t,T_Z,TEND);Z=math.exp(math.log(170.)*(1-(1-(1-x)**2.0)**1.0)) 
        q=-1;A=T(p['x'],p['hop'],p['z'])@R(roty(p['yaw']));hd=A@T(0,s.NY,s.NZ)@R(rotx(p['hp']))@T(0,-s.NY,-s.NZ);P=(hd@T(q*.122,.812,.236)@R(roty(q*.40)@rotx(-.16))@T(p['gx']-q*.012,p['gy']-.002,.054)@np.array([0,0,0,1.]))[:3]
        v=P-np.array(f.cam[:]);z=v@np.array(f.f[:]);sx=f.cx+f.focal*(v@np.array(f.r[:]))/z;sy=f.cy-f.focal*(v@np.array(f.u[:]))/z
        w=io(c01((Z-1)/12.));Px=sx+(f.cx-sx)*w;Py=sy+(f.cy-sy)*w;cx0,cy0=f.cx,f.cy;f.cx=Px+Z*(cx0-sx);f.cy=Py+Z*(cy0-sy);f.focal*=Z
        ins=s.world(1,np.array(f.cam[:]),f.R,0,f.focal/Z)+s.duck(p)+item('donut',0);im,he=s.render(f,ins);return im,he,dict(S=1,cnt='1',ca=seg(t,TEND-.42,TEND-.18),pop=1,grow=0,sp=0,blk=1-seg(t,T_Z,T_Z+.06))
    c,sp,S=camera(t);p=pose(t);e6=TB[6]
    if t>=T_CAM:
        mo,ba=mouth(p);x=ei(seg(t,T_CAM+.17,T_BLK));w=io(seg(t,T_CAM+.05,T_CAM+.22));tg=np.array(c['tgt'])*(1-w)+ba*w;c['tgt']=list(tg);c['D']=c['D']*(1-x)+.155*x;c['pitch']=c['pitch']*(1-x);c['yaw']*=1-w
    f=s.cam_frame(S=S,t=t,space=sp,blob=(p['x'],p['z'],.34,.8*(1-c01(p['hop']*4))) if t<e6[0]+.40 else (0,0,1,0),**c)
    f.cloudT=1-io(seg(t,e6[0]+.08,e6[0]+.40))
    if t>=e6[0]+.40: f.R=1e-4
    ins=(s.world(S,np.array(f.cam[:]),f.R,t,f.focal) if sp<1 else [])+s.duck(p)
    for b in B: ins+=item(b[0],t)
    ins+=fx(t);im,he=s.render(f,ins);g=0;pop=1
    for i,e in enumerate(TB[:6]):
        d=e[5]-e[4];x=seg(t,e[4]+.1*d,e[5]);g=max(g,math.sin(math.pi*x**.6)**1.5 if 0<x<1 else 0);y=seg(t,e[4]+.2*d,e[5]+.12);pop=max(pop,1+.34*math.sin(math.pi*y)*(1-y)) if 0<y<1 else pop
    cnt=f'{int(round(S)):,}'
    if t>e6[4]-.12: cnt='MAX';y=seg(t,e6[4]-.12,e6[4]+.25);pop=1+.5*math.sin(math.pi*y)*(1-y)
    return im,he,dict(S=S,cnt=cnt,ca=1-seg(t,T_CAM,T_CAM+.15),pop=pop,grow=g,sp=sp,blk=io(seg(t,T_BLK-.09,T_BLK)))
F1='/usr/share/fonts/truetype/google-fonts/ArchivoBlack-Regular.ttf'
import glob
F1=(glob.glob('/usr/share/fonts/**/ArchivoBlack-Regular.ttf',recursive=True)+['/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'])[0]
_c={}
def text(cnt):
    if cnt not in _c:
        if len(_c)>40:_c.clear()
        im=Image.new('RGBA',(1200,360),(0,0,0,0));d=ImageDraw.Draw(im);f=ImageFont.truetype(F1,132);g=ImageFont.truetype(F1,50);tx=cnt if cnt=='MAX' else '×'+cnt;ink=(52,28,40,255)
        d.text((600,74),'SIZE',font=g,anchor='mm',fill=(255,255,255),stroke_width=9,stroke_fill=ink);d.text((600,196),tx,font=f,anchor='mm',fill=(255,255,255) if cnt!='MAX' else (255,214,64),stroke_width=17,stroke_fill=ink);_c[cnt]=np.asarray(im).astype(np.float32)
    return _c[cnt]
YY,XX=None,None
def post(im,he,m,t):
    global YY,XX
    H,W=im.shape[:2]
    if YY is None or YY.shape!=(H,W): YY,XX=np.mgrid[0:H,0:W].astype(np.float32)
    g=m['grow']
    if g>.06: # zoom blur on the world, not on the duck
        w0=1-cv2.dilate(he,np.ones((5,5),np.uint8)).astype(np.float32)/255;src=im.astype(np.float32)*w0[...,None];acc=src.copy();wa=w0.copy();cx,cy=W*.36,H*.50
        for i in range(1,8):
            k=1+.027*g*i*(1.6 if 0<m['sp']<1 else 1);M_=np.float32([[k,0,cx*(1-k)],[0,k,cy*(1-k)]]);acc+=cv2.warpAffine(src,M_,(W,H),borderMode=cv2.BORDER_REPLICATE);wa+=cv2.warpAffine(w0,M_,(W,H),borderMode=cv2.BORDER_REPLICATE)
        bl=np.where(wa[...,None]>.4,acc/np.maximum(wa,.4)[...,None],im);a=cv2.GaussianBlur(he,(0,0),.8*W/1080).astype(np.float32)[...,None]/255;im=(bl*(1-a)+im*a).astype(np.uint8)
        # speed lines
        lay=np.zeros((H,W),np.uint8);r=np.random.default_rng(int(t*FPS)//2);
        for i in range(46):
            an=r.random()*6.283;w=r.uniform(.004,.013);r0=r.uniform(.60,.80)*H*.62/ max(.55,abs(math.sin(an))**.5);r1=H*1.2;pts=np.array([[cx+math.cos(an)*r0,cy+math.sin(an)*r0],[cx+math.cos(an-w)*r1,cy+math.sin(an-w)*r1],[cx+math.cos(an+w)*r1,cy+math.sin(an+w)*r1]]);cv2.fillPoly(lay,[(pts*16).astype(np.int32)],255,cv2.LINE_AA,4)
        a=lay.astype(np.float32)[...,None]/255*.50*min(1,g*1.3)*(1-cv2.dilate(he,np.ones((9,9),np.uint8)).astype(np.float32)[...,None]/255);im=(im*(1-a)+255*a).astype(np.uint8)
    sm=cv2.resize(im,(W//4,H//4),interpolation=cv2.INTER_AREA);b=cv2.GaussianBlur(cv2.subtract(sm,(216,216,216,0)),(0,0),W/108);im=cv2.add(im,cv2.resize(cv2.convertScaleAbs(b,alpha=.75),(W,H)))
    v=1-.16*np.clip((((XX/W-.5)/.78)**2+((YY/H-.5)/.74)**2)-.35,0,1)[...,None]; im=(im*v).astype(np.uint8)
    if m['blk']>0: im=(im*(1-m['blk'])+np.array([30.6,22.9,33.1])*m['blk']).astype(np.uint8)
    if m['ca']>0:
        tx=text(m['cnt']);k=m['pop']*W/1080;M_=np.float32([[k,0,W/2-600*k],[0,k,H*.128-150*k]]);q=cv2.warpAffine(tx,M_,(W,H),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR);a=q[...,3:]/255*m['ca'];h=int(H*.32);im[:h]=(im[:h]*(1-a[:h])+q[:h,:,:3]*a[:h]).astype(np.uint8)
    return im
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='sheet':
        s.start(540,960);ts=[float(x) for x in sys.argv[3:]];n=len(ts);co=min(8,n);ro=(n+co-1)//co;w,h=270,480;S_=Image.new('RGB',(w*co,h*ro))
        for i,t in enumerate(ts): im,he,m=frame(t);S_.paste(Image.fromarray(post(im,he,m,t)).resize((w,h),Image.LANCZOS),(w*(i%co),h*(i//co)))
        S_.save(sys.argv[2]);print('beats',[[round(x,2) for x in e] for e in TB],'TA',round(TA,2),'cam',round(T_CAM,2),round(T_BLK,2),'z',round(T_Z,2),'end',TEND,NF)
    else:
        a,b,o=int(sys.argv[2]),int(sys.argv[3]),sys.argv[4];s.start(1080,1920);e=subprocess.Popen(f'ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s 1080x1920 -r {FPS} -i - -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -threads 1 tmp_{o}'.split(),stdin=subprocess.PIPE)
        for i in range(a,b): t=i/FPS;im,he,m=frame(t);e.stdin.write(post(im,he,m,t).tobytes())
        e.stdin.close();assert e.wait()==0;import os;os.rename('tmp_'+o,o)
