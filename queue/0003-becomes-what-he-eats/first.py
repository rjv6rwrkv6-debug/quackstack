import os,sys
HERE=os.path.dirname(os.path.abspath(__file__));sys.path[:0]=[HERE,HERE+'/../../tools/toon',HERE+"/../0002-hungry-duck"]
import numpy as np,math,obj
import scene as s,anim as a,cv2
from scene import T,R,Sc,I,roty,rotx,rotz,CAST,NOINK,NOFOG,HERO
from PIL import Image
H=HERO|CAST|NOFOG
def prop(k,x,z,sc,ry=0,rz=0,y=0,rx=0):
    B=T(x,y,z)@R(roty(ry)@rotz(rz)@rotx(rx))@Sc(sc); g=lambda me,sh=s.SH,ln=4.2,sp=0,rim=.35,fl=H:I(me,B,(1,1,1),sh,ln,fl,rim=rim,spec=sp)
    if k=='chili': return [g('chili',(.80,.50,.62),4.4,.9),g('cstem',(.62,.74,.66),3.8,.2)]
    if k=='ice': return [g('ice',(.72,.80,.96),4.4,.8,.5)]
    if k=='balloon': return [g('ball0',(.80,.56,.76),4.4,1.0),g('bknot',(.8,.56,.76),3.2),g('string',(.8,.8,.9),1.4,0,0)]
    if k=='disco': return [g('dcore',(.6,.6,.8),4.6),g('dtile',(.70,.70,.92),0,.9,.6,H|NOINK),g('dcap',(.7,.7,.85),3.4)]
    if k=='cactus': return [g('pot',(.74,.60,.68),4.2,.2),g('cact',(.60,.76,.70),4.4,.3),g('cspk',(.85,.82,.8),1.2,0,0)]
S=50
def shot(name,props,pose,D=4.6,pitch=.10,yaw=-.05,ty=.62,tx=0,fov=.53,w=960,h=1664,cy=.56,light=(-.42,.80,.52)):
    p=dict(s.P0);p.update(pose);f=s.cam_frame((tx,ty,0),D,pitch,yaw,fov,S,blob=(p['x'],0,.34,.8),cy=cy,light=light);ins=s.world(S,np.array(f.cam[:]),f.R,0,f.focal)+s.duck(p)
    for q in props: ins+=prop(*q[0],**q[1])
    im,he=s.render(f,ins);im=a.post(im,he,dict(grow=0,sp=0,blk=0,ca=0,cnt='',pop=1),0);return Image.fromarray(im)
