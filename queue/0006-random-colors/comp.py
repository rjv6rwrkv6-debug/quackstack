"""Counter and title over the simulation. python3 comp.py out.mp4 (after: gcc sim.c, ./sim, pic.py)."""
import sys,subprocess,glob,numpy as np
from PIL import Image,ImageDraw,ImageFont
W,H,FPS=1080,1920,30
F=(glob.glob('/usr/share/fonts/**/ArchivoBlack-Regular.ttf',recursive=True)+['/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'])[0]
L=[l.split() for l in open('events.txt')];n=[int(l[2]) for l in L if l[0]=='f'];hits=[(float(l[1]),int(l[2])) for l in L if l[0]=='hit'];C={}
QU,OPEN,TEND=9.05,11.60,12.8
def lab(tx,sz,co):
    if (tx,sz) not in C:
        im=Image.new('RGBA',(W,300),(0,0,0,0));ImageDraw.Draw(im).text((W/2,150),tx,font=ImageFont.truetype(F,sz),anchor='mm',fill=co,stroke_width=max(8,sz//8),stroke_fill=(18,16,38,255));A=np.asarray(im).astype(np.float32);C[tx,sz]=(A[...,:3],A[...,3:]/255)
    return C[tx,sz]
def put(fr,tx,sz,co,y,al=1.):
    c,a=lab(tx,int(sz),co);a=a*al;y=int(y-150);fr[y:y+300]=(fr[y:y+300]*(1-a)+c*a).astype(np.uint8)
def over(fr,f):
    t=f/FPS;Wt=(255,255,255);Y=(255,206,60)
    if t<3.5 or t>TEND-.6:
        if t<3.5: m=n[f];p=[h for h,_ in hits if h<=t];k=np.exp(-(t-p[-1])*9) if p else 0
        else: m=512;k=0
        put(fr,'RANDOM COLORS?',70,Y,170);put(fr,f'{m:,}',int((132+44*k)//4*4),Wt,300)
    elif t<QU-.35: put(fr,'RANDOM COLORS?',70,Y,170,min(1,(QU-.35-t)*5))
    if QU<=t<OPEN: a=t-QU;put(fr,'QUACK.',int((150*(1+.5*np.exp(-a*12)))//4*4),Wt,220,min(1,a*12))
    return fr
if __name__=='__main__':
    fs=sys.argv[2:];p=subprocess.Popen([sys.argv[1] if fs else './sim','colors.bin']+fs,stdout=subprocess.PIPE);rd=lambda:np.frombuffer(p.stdout.read(W*H*3),np.uint8).reshape(H,W,3).copy()
    if fs:
        T=[over(rd(),int(f)) for f in fs];c=min(9,len(T));S=Image.new('RGB',(216*c,384*((len(T)+c-1)//c)))
        for i,a in enumerate(T): S.paste(Image.fromarray(a).resize((216,384),1),(216*(i%c),384*(i//c)))
        S.save('s.png')
    else:
        e=subprocess.Popen(f'ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s {W}x{H} -r {FPS} -i - -c:v libx264 -preset medium -crf 18 -pix_fmt yuv420p {sys.argv[1]}'.split(),stdin=subprocess.PIPE)
        for f in range(len(n)): e.stdin.write(over(rd(),f).tobytes())
        e.stdin.close();sys.exit(e.wait())
