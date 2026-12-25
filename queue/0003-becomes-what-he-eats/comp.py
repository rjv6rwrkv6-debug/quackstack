import sys,math,subprocess,glob,os,numpy as np,cv2
from PIL import Image,ImageDraw,ImageFont
W,H,FPS=1080,1920,30;NA=390;NL=len(glob.glob('last/*.png'));N=NA+NL
c01=lambda x:min(1.,max(0.,x));seg=lambda t,a,b:c01((t-a)/(b-a));io=lambda x:x*x*(3-2*x);eo=lambda x:1-(1-x)**3
back=lambda x:1+2.70158*(x-1)**3+1.70158*(x-1)**2
F1=(glob.glob('/usr/share/fonts/**/ArchivoBlack-Regular.ttf',recursive=True)+glob.glob('/usr/share/fonts/**/Poppins-Bold.ttf',recursive=True))[0]
def label(lines,size,fill=(255,255,255)):
    im=Image.new('RGBA',(1400,560),(0,0,0,0));d=ImageDraw.Draw(im);f=ImageFont.truetype(F1,size);y=280-(len(lines)-1)*size*.54
    for i,l in enumerate(lines): d.text((700,y+i*size*1.08),l,font=f,anchor='mm',fill=fill if not isinstance(fill,list) else fill[i],stroke_width=int(size*.13),stroke_fill=(52,28,40,255))
    a=np.asarray(im).astype(np.float32);a[...,:3]*=a[...,3:]/255;return a
T1=label(['HE BECOMES','WHAT HE EATS'],98,[(255,255,255),(255,214,64)]);T2=label(["YOU'RE NEXT"],112,(255,92,80))
def put(im,lab,cy,k,al=1.,rot=0):
    if k<=.02 or al<=0: return im
    c,s_=math.cos(rot)*k,math.sin(rot)*k;M=np.float32([[c,-s_,W/2-700*c+280*s_],[s_,c,cy-700*s_-280*c]]);y0,y1=max(0,int(cy-330*k-40)),min(H,int(cy+330*k+40));M[1,2]-=y0
    q=cv2.warpAffine(lab,M,(W,y1-y0),flags=cv2.INTER_AREA if k<1 else cv2.INTER_LINEAR)*al;im[y0:y1]=np.clip(im[y0:y1]*(1-q[...,3:]/255)+q[...,:3],0,255).astype(np.uint8);return im
CUT=[0,3,6,9]
def cam(t):   # zoom, centre (of the picture), shake in px
    z=1.;cx=cy=.5;sx=sy=0.
    for c in CUT:
        if c<=t<c+.35: z*=1+.09*(1-eo((t-c)/.35))
    def bump(t0,a,k=9.): 
        nonlocal z
        if t>=t0: z*=1+a*math.exp(-(t-t0)*k)
    def shake(t0,a,k=7.):
        nonlocal sx,sy
        q=t-t0
        if q>=0: e=a*math.exp(-q*k);sx+=e*math.sin(q*88);sy+=e*math.cos(q*71)
    if t<3:
        bump(.24,.035);u=io(seg(t,.95,1.93))*(1-seg(t,1.95,2.03));z*=1+.27*u;cx+=(.36-.5)*u;cy+=(.41-.5)*u;tr=seg(t,1.25,1.95)*(t<2.0);sx+=5*tr*math.sin(t*120);sy+=4*tr*math.cos(t*97);shake(2.0,26,6);bump(2.0,.05,6)
        if t>2.0: sx+=3.5*math.sin(t*83);sy+=3*math.cos(t*61)
    elif t<6: bump(3.5,.035);bump(3.72,.05,7);shake(3.72,13);u=io(seg(t,4.3,5.9));z*=1+.24*u;cx+=(.42-.5)*u;cy+=(.42-.5)*u;q=seg(t,4.1,4.4);sx+=2.2*q*math.sin(t*105);sy+=1.4*q*math.cos(t*92)
    elif t<9: bump(6.5,.045);bump(7.25,.06,7);shake(7.25,9)
    elif t<13:
        bump(9.35,.035);u=io(seg(t,9.4,9.97))*(t<10);z*=1+.10*u;cy-=.05*u;shake(10.0,14)
        if t>=10: z*=1.02+.045*math.exp(-((t-10)%.5)*8)
    return z,cx,cy,sx,sy
def frame(n):
    t=n/FPS
    if n<NA:
        im=cv2.cvtColor(cv2.imread('hi/%05d.jpg'%n),cv2.COLOR_BGR2RGB);h,w=im.shape[:2];z,cx,cy,sx,sy=cam(t);k=H/h*z*1.006;X=cx*w;Y=cy*h
        ox=W*.5+sx+(cx-.5)*W*.0;oy=H*.5+sy;ox=min(k*X,max(W-k*(w-X),ox));oy=min(k*Y,max(H-k*(h-Y),oy))
        im=cv2.warpAffine(im,np.float32([[k,0,ox-k*X],[0,k,oy-k*Y]]),(W,H),flags=cv2.INTER_AREA if k<.8 else cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        fl=max(0,1-(t-10.0)/.12)*.42 if t>=10 else 0
        if fl: im=(im*(1-fl)+np.array([255,244,255])*fl).astype(np.uint8)
        if t<1.95: im=put(im,T1,H*.150,(1+.10*math.exp(-t*12)*math.cos(t*30))*(1-back(seg(t,1.72,1.92)) if t>1.72 else 1))
        return im
    im=cv2.cvtColor(cv2.imread('last/%03d.png'%(n-NA)),cv2.COLOR_BGR2RGB);q=t-13.0-1.08
    if 0<=q and t<13+2.12: im=put(im,T2,H*.150,back(seg(q,-.03,.16))*(1+.05*math.sin(q*9)*0),1,-.03+.012*math.sin(q*60)*math.exp(-q*4))
    return im
if __name__=='__main__':
    if sys.argv[1]=='sheet':
        ts=[float(x) for x in sys.argv[3:]];co=8;w,h=270,480;ro=(len(ts)+co-1)//co;S=np.zeros((h*ro,w*co,3),np.uint8)
        for i,t in enumerate(ts): S[h*(i//co):h*(i//co)+h,w*(i%co):w*(i%co)+w]=cv2.resize(frame(int(round(t*FPS))),(w,h),interpolation=cv2.INTER_AREA)
        Image.fromarray(S).save(sys.argv[2])
    elif sys.argv[1]=='one': Image.fromarray(frame(int(float(sys.argv[3])*FPS))).save(sys.argv[2])
    else:
        e=subprocess.Popen(f'ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s {W}x{H} -r {FPS} -i - -i a.wav -map 0:v -map 1:a -af volume=-2.4dB -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p -c:a aac -b:a 192k -ar 48000 -movflags +faststart -t {N/FPS} tmp_out.mp4'.split(),stdin=subprocess.PIPE)
        for n in range(N): e.stdin.write(frame(n).tobytes())
        e.stdin.close();assert e.wait()==0;os.rename('tmp_out.mp4',sys.argv[2]);print(N,'frames',N/FPS)
