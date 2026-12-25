"""The picture hidden in the balls: our duck, close up. Writes colors.bin from where every ball comes to rest."""
import os,sys,math,numpy as np
sys.path.insert(0,os.path.join(os.path.dirname(os.path.abspath(__file__)),'../../tools/toon'))
import scene as s
from scene import T,Sc
from PIL import Image,ImageFilter
s.start(1080,1920);p=dict(s.P0);p.update(x=0,yaw=.10,open=.30,hp=.04,hr=.07,wing=.7,gx=.0,ps=1.12)
f=s.cam_frame([.0,.735,0],2.28,.02,0,.53,5.2,ext=3.,light=(-.35,.70,.75));f.cloudT=1
im,he=s.render(f,s.duck(p));he=he[...,None]/255.
Y,X=np.mgrid[0:1920,0:1080];a=np.arctan2(Y-1000,X-540);ray=(np.sin(a*9+.4)>0)[...,None];bg=np.where(ray,np.array([40,150,246.]),np.array([24,106,214.]))
im=np.clip(im*he+bg*(1-he),0,255).astype(np.uint8);Image.fromarray(im).save('pic.png')
A=np.asarray(Image.fromarray(im).filter(ImageFilter.GaussianBlur(3.2)));r=np.fromfile('rest.bin',np.float32).reshape(2,-1)
c=A[np.clip(r[1],0,1919).astype(int),np.clip(r[0],0,1079).astype(int)];c.astype(np.uint8).tofile('colors.bin')
