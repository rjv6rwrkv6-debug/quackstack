import os,sys,tempfile,hashlib,subprocess
import numpy as np, ctypes as ct, math
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
def _lib():
    src=os.path.join(HERE,'rast.c'); so=os.path.join(tempfile.gettempdir(),'toon_%s.so'%hashlib.md5(open(src,'rb').read()).hexdigest()[:10])
    if not os.path.exists(so): subprocess.check_call(['gcc','-O3','-march=native','-ffast-math','-shared','-fPIC','-o',so+'.tmp',src,'-lm']); os.rename(so+'.tmp',so)
    return ct.CDLL(so)
from meshes import M,ID,rotx,roty,rotz,norm
L=_lib()
class Inst(ct.Structure): _fields_=[('mesh',ct.c_int),('flags',ct.c_int),('m',ct.c_float*12),('col',ct.c_float*3),('shade',ct.c_float*3),('line',ct.c_float),('emis',ct.c_float),('spec',ct.c_float),('rim',ct.c_float),('d',ct.c_float*8)]
class Frame(ct.Structure): _fields_=[('cam',ct.c_float*3),('r',ct.c_float*3),('u',ct.c_float*3),('f',ct.c_float*3),('focal',ct.c_float),('cx',ct.c_float),('cy',ct.c_float),('L',ct.c_float*3),('S',ct.c_double),('space',ct.c_float),('R',ct.c_float),('cloudT',ct.c_float),('fogc',ct.c_float*3),('ext',ct.c_float),('blob',ct.c_float*4),('t',ct.c_float),('dark',ct.c_float),('lp',ct.c_float*4),('ax',ct.c_float*3),('spot',ct.c_float*3),('sand',ct.c_float),('spin',ct.c_float)]
CAST,NOINK,FLAT,NOFOG,DEFORM,NOSHADOW,HERO=1,2,4,8,16,32,64;GLOBE=128;SPOT=256;SHONLY=512
IT=np.dtype([('mesh','i4'),('flags','i4'),('m','f4',12),('col','f4',3),('shade','f4',3),('line','f4'),('emis','f4'),('spec','f4'),('rim','f4'),('d','f4',8)]); assert IT.itemsize==ct.sizeof(Inst)
def start(w,h):
    global GW,GH; GW,GH=w,h; L.init(w,h)
    for k,(v,t) in M.items(): v=np.ascontiguousarray(v,np.float32);t=np.ascontiguousarray(t,np.int32); L.set_mesh(ID[k],len(v),v.ctypes.data_as(ct.c_void_p),len(t),t.ctypes.data_as(ct.c_void_p))
def T(x=0,y=0,z=0): m=np.eye(4);m[:3,3]=(x,y,z);return m
def R(m3): m=np.eye(4);m[:3,:3]=m3;return m
def Sc(x,y=None,z=None): return np.diag([x,x if y is None else y,x if z is None else z,1.])
SH=(.66,.64,.86)
def I(mesh,m,col=(1,1,1),shade=SH,line=3.0,flags=CAST,emis=0,spec=0,rim=.5,d=None):
    a=np.zeros((),IT);a['mesh']=ID[mesh];a['flags']=flags;a['m']=np.asarray(m)[:3].ravel();a['col']=col;a['shade']=shade;a['line']=line;a['emis']=emis;a['spec']=spec;a['rim']=rim
    if d is not None:a['d'][:len(d)]=d
    return a
NY,NZ=.545,.02
YS=(.96,.70,.52)
P0=dict(x=-.24,z=0,hop=0,yaw=.80,lean=0,tilt=0,sq=1,hp=0,hy=0,hr=0,by=.5,ba=0,belly=0,open=0,wing=0,blink=0,gx=0,gy=0,ps=1,feet=1,cheek=0,wx=0,sad=0)
def duck(p):
    o=[];H=CAST|HERO|NOFOG;s=p['sq'];sx=1/math.sqrt(s)
    base=T(p['x'],p['hop'],p['z'])@R(roty(p['yaw'])); root=base@T(0,.12,0)@R(rotx(p['lean'])@rotz(p['tilt']))@T(0,-.12,0)@Sc(sx,s,sx)
    dd=[p['hp'],p['hy'],p['hr'],p['by'],p['ba'],p['belly']]
    o.append(I('duck',root,shade=YS,line=4.6,flags=H|DEFORM,rim=.55,d=dd))
    hd=root@T(0,NY,NZ)@R(roty(p['hy'])@rotx(p['hp'])@rotz(p['hr']))@T(0,-NY,-NZ)
    op=p['open'];bs=1+.95*op;hin=hd@T(0,.700-.02*op,.262-.02*op)
    up=hin@R(rotx(-.95*op-.02))@Sc(bs*(1+.1*op),bs*(1+.15*op),bs*(1-.05*op));lo=hin@R(rotx(.80*op+.0))@Sc(bs*(1+.12*op),bs,bs)
    OS=(.93,.72,.64)
    o.append(I('billu',up,shade=OS,line=4.0,flags=H,spec=.55,rim=.35));o.append(I('billl',lo,shade=OS,line=4.0,flags=H,rim=.2))
    if op>.04:
        o.append(I('throat',hin@T(0,.0,.040)@Sc(.112*bs*min(1,op*1.6),.125*bs*op,.078),shade=(.7,.6,.7),line=3.4,flags=H,rim=0)); o.append(I('tongue',lo@T(0,.010,.004),shade=(.86,.70,.80),line=2.0,flags=H,rim=0,spec=.35))
    eh=max(.07,1-p['blink'])*(1+.0*op)
    for q in(-1,1):
        e=hd@T(q*.122,.812,.236)@R(roty(q*.40)@rotx(-.16)); sc=1+.16*p['cheek']*0
        o.append(I('ball',e@Sc(.080,.102*eh,.046),shade=(.86,.86,.97),line=3.2,flags=H,rim=0))
        g=e@T(p['gx']-q*.012,p['gy']*eh-.002,.030);ps=p['ps']
        if eh>.25:
            o.append(I('ball',g@Sc(.053*ps,.071*eh*ps,.024),col=(.12,.09,.13),shade=(1,1,1),line=0,flags=H|NOINK|FLAT)); 
            o.append(I('ball',g@T(-.0145*ps,.027*eh*ps,.0205)@Sc(.0185*ps,.0215*eh*ps,.008),flags=H|NOINK|FLAT)); o.append(I('ball',g@T(.018*ps,-.030*eh*ps,.019)@Sc(.0095*ps,.0095*eh*ps,.006),flags=H|NOINK|FLAT))
        o.append(I('ball',hd@T(q*.200,.706,.238)@R(roty(q*.72)@rotx(.05))@Sc(.046,.028,.012),col=(1,.56,.44),shade=(.95,.8,.8),flags=HERO|NOINK|NOFOG|NOSHADOW,rim=0))
        w=root@T(q*.262,.425,.015)@R(rotz(q*(.10+p['wing']))@roty(-q*.10)@rotx(.25+p['wx']));o.append(I('wing',w,shade=YS,line=4.0,flags=H,rim=.45))
        if p['feet']:
            ft=base@T(q*.118,0,.03)@R(roty(q*.28)); o.append(I('foot',ft,shade=OS,line=3.4,flags=H,rim=.2));o.append(I('leg',base@T(q*.118,.02,.03),shade=OS,line=3.0,flags=H,rim=0))
    return o
# ------------- the world, in metres around the duck -------------
rg=np.random.default_rng(12);W=[]
def add(parts,x,z,s,ry=0,y=0,size=None,kind=0): W.append((parts,x,y,z,s,ry,size if size else s,kind))
def tree(x,z,s,c=(1,1,1)): add([('trunk',(0,0,0),1,(1,1,1)),('crown',(0,2.15,0),1.12,c)],x,z,s,rg.random()*6.28,size=3.2*s)
for i in range(620):
    a=rg.random()*6.283;r=.86+3.6*rg.random()**1.5;add([(('tuft','tuft2')[i%2],(0,0,0),1,(1,1,1))],r*np.cos(a),r*np.sin(a),rg.uniform(.05,.10)*(1+.25*r),rg.random()*6.28,kind=1)
for i in range(70):
    a=rg.random()*6.283;r=.9+3*rg.random();add([('daisy',(0,0,0),1,[(1,1,1),(1,.86,.95),(1,.98,.72)][i%3])],r*np.cos(a),r*np.sin(a),rg.uniform(.075,.12),rg.random()*6.28,kind=1)
add([('blanket',(0,0,0),(1,.12,1),(1,1,1))],.10,.0,1.22,.20,size=.2);add([('basket',(0,0,0),1,(1,1,1))],-.50,-.62,.50,.5,size=.45)
for i in range(-5,6): add([('fence',(0,0,0),1,(1,1,1))],i*2.5+.7,-13.5-.25*abs(i),1.,0,size=1.3)
for x,z,s in((-4.6,-16.5,1.35),(3.4,-18,1.25),(-10,-21,1.7),(.2,-27,1.5),(9,-24,1.8),(-16,-30,1.8),(5.5,-33,1.9)): tree(x,z,s,[(1,1,1),(.92,1.03,.9),(1.06,1.02,.8)][int(abs(x*3))%3])
for i in range(16): x=rg.uniform(-14,14);add([('bush',(0,0,0),1,(1,1,1))],x,-rg.uniform(14.4,19),rg.uniform(.5,.95),rg.random()*6,size=1)
def ring(n,r0,r1,back=.72,p=.6):
    for i in range(n):
        r=r0*(r1/r0)**(rg.random()**p); a=(-np.pi/2+rg.normal()*.62) if rg.random()<back else rg.random()*6.283; yield r*np.cos(a),r*np.sin(a)
occ=[]
def free(x,z,d):
    for a,b,e in occ:
        if (a-x)**2+(b-z)**2<(d+e)**2:return False
    occ.append((x,z,d));return True
for x,z in ring(260,24,330):
    gx=round((x)/64+.31-.5)*64-(.31-.5)*64; side=1 if x>gx else -1; x=gx+side*rg.uniform(15,22)
    if free(x,z,8.5) and np.hypot(x,z)>22: add([('house%d'%rg.integers(4),(0,0,0),1,(1,1,1))],x,z,rg.uniform(.85,1.15),-side*np.pi/2*0+rg.choice([0,0,np.pi/2*-side]),size=11,kind=5)
for x,z in ring(420,16,420):
    if free(x,z,3.4): tree(x,z,rg.uniform(1.5,2.8),[(1,1,1),(.88,1.0,.92),(1.1,1.04,.82)][rg.integers(3)])
occ=[]
for x,z in ring(620,560,5200,.70,.75):
    if free(x,z,34): b=rg.integers(6);s=rg.uniform(.75,1.35)*(1.25 if np.hypot(x,z)<2200 else .8);add([('bld%d'%b,(0,0,0),1,(1,1,1))],x,z,s,rg.choice([0,.2,-.25]),size=170*s,kind=2)
occ=[]
for x,z in ring(70,9500,52000,.80,.7):
    if free(x,z,2300): h=rg.uniform(1700,4300);add([('mt%d'%rg.integers(3),(0,0,0),(1.35*h,h,1.35*h),(1,1,1))],x,z,1,rg.random()*6.28,size=h,kind=3)
for i in range(26):
    r=15000*(80000/15000)**rg.random();a=(-np.pi/2+rg.normal()*.8) if rg.random()<.8 else rg.random()*6.283;s=rg.uniform(1000,2000)*(1+r/50000);add([('cl%d'%rg.integers(4),(0,0,0),(s*1.25,s*.95,s),(1,1,1))],r*np.cos(a),r*np.sin(a),1,rg.uniform(-.4,.4),y=rg.uniform(1100,2400)+r*.055,size=s*1.4,kind=4)
WX=np.array([w[1] for w in W]);WY=np.array([w[2] for w in W]);WZ=np.array([w[3] for w in W]);WS=np.array([w[6] for w in W]);WK=np.array([w[7] for w in W])
def world(S,cam,R_u,t,focal):
    h=.3*S;x,y,z=WX/h,WY/h,WZ/h;sz=WS/h;d=np.sqrt((x-cam[0])**2+(y-cam[1])**2+(z-cam[2])**2);px=sz/d*focal
    front=z>.35; lim=np.where(WK==1,.9,np.where(WK==4,.8,.33)); g=np.where(front,1-np.clip((sz-lim)/(lim*.5),0,1),1.)
    g=g*np.where(WK==2,1-np.clip((sz-3.4)/1.6,0,1),1)*np.where(WK==5,1-np.clip((sz-6)/3,0,1),1); near=np.hypot(x,z)<.30+sz*.45; ok=(px>2.2)&(g>.02)&~((sz>.10)&near&(WK!=1)&(WS>.6))&(d<6e5)&~((WK==1)&(z>2.0)&(sz>.12)); o=[]
    for i in np.nonzero(ok)[0]:
        parts,_,_,_,s,ry,_,k=W[i]; yy=y[i]-(x[i]**2+z[i]**2)/(2*R_u) if k!=4 else y[i]-(x[i]**2+z[i]**2)/(2*R_u)
        A=T(x[i],yy,z[i])@R(roty(ry))@Sc(s/h*g[i]); ln=min(3.0,px[i]*.035);ln=0 if ln<.45 else ln
        for me,off,sc,c in parts:
            B=A@T(*off)@Sc(*(sc if np.ndim(sc) else (sc,)*3)); fl=(CAST if sz[i]<9 and k not in(1,) else 0)|(NOINK if ln==0 else 0)
            if me[:2]=='cl': o.append(I(me,B,c,(.84,.91,1.0),0,(NOSHADOW|NOINK),rim=0,emis=.42))
            elif me in('tuft','tuft2','daisy'): o.append(I(me,B,c,(.66,.80,.72),0,fl|NOINK,rim=.0))
            elif me in('crown','bush'): o.append(I(me,B,c,(.62,.74,.72),ln*(.55 if k==1 else 1),fl|(0),rim=.25))
            elif me=='blanket': o.append(I(me,B,c,(.74,.68,.84),0,NOINK,rim=0))
            elif me[:2]=='mt': o.append(I(me,B,c,(.72,.74,.94),0,fl|NOINK,rim=0))
            else: o.append(I(me,B,c,SH,ln,fl,rim=.15))
    return o
def cam_frame(tgt,D,pitch,yaw,fov,S,t=0,space=0,cx=.5,cy=.5,roll=0,ext=3.2,blob=None,light=(-.42,.80,.52),shake=(0,0)):
    f=Frame();e=np.array(tgt)+D*np.array([np.sin(yaw)*np.cos(pitch),np.sin(pitch),np.cos(yaw)*np.cos(pitch)]);fw=norm(np.array(tgt)-e);r=norm(np.cross(fw,[0,1,0]));u=np.cross(r,fw)
    if roll: r,u=r*np.cos(roll)+u*np.sin(roll),-r*np.sin(roll)+u*np.cos(roll)
    f.cam[:]=e;f.r[:]=r;f.u[:]=u;f.f[:]=fw;f.focal=GH/2/math.tan(fov/2);f.cx=GW*cx+shake[0]*GW/1080;f.cy=GH*cy+shake[1]*GW/1080;f.L[:]=norm(np.array(light,float));f.S=S;f.space=space;f.R=6.371e6/(.3*S);f.ext=ext;f.t=t;f.blob[:]=blob or (0,0,.3,0);f.dark=space;f.cloudT=1
    return f
def render(f,insts):
    a=np.array(insts,IT);out=np.empty((GH,GW,3),np.uint8);he=np.empty((GH,GW),np.uint8);L.render(ct.byref(f),a.ctypes.data_as(ct.c_void_p),len(a),out.ctypes.data_as(ct.c_void_p),he.ctypes.data_as(ct.c_void_p));return out,he
