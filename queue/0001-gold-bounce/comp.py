import sys,subprocess,numpy as np
from PIL import Image,ImageDraw,ImageFont
W,H=1080,1920
F='/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'
f1=ImageFont.truetype(F,62);f2=ImageFont.truetype(F,170)
def ov(n,hot):
    im=Image.new('RGBA',(W,340),(0,0,0,0));d=ImageDraw.Draw(im)
    a,b='GOLD BOUNCE',' = ×2';w=d.textlength(a+b,f1);x=(W-w)/2
    d.text((x,0),a,font=f1,fill=(255,205,60));d.text((x+d.textlength(a,f1),0),b,font=f1,fill=(255,255,255))
    d.text((W/2,200),f'{n:,}',font=f2,anchor='mm',fill=(255,95,75) if hot else (255,255,255))
    A=np.asarray(im).astype(np.float32);return A[...,:3]*A[...,3:]/255,1-A[...,3:]/255
Y0=210;cache={}
def put(fr,n,hot):
    k=(n,hot)
    if k not in cache:cache[k]=ov(n,hot)
    c,a=cache[k];fr[Y0:Y0+340]=(fr[Y0:Y0+340]*a+c).astype(np.uint8);return fr
def meta():return [tuple(map(int,l.split()[1:4])) for l in open('events.txt') if l[0]=='f']
if __name__=='__main__':
    stills=sys.argv[1:]
    p=subprocess.Popen(['./sim']+stills,stdout=subprocess.PIPE)
    raw=lambda:p.stdout.read(W*H*3)
    m=meta()  # from the prior dry run; simulation is deterministic
    if stills:
        L=sorted({int(s) if int(s)>=0 else len(m)-1 for s in stills});T=[]
        for f in L:
            fr=np.frombuffer(raw(),np.uint8).reshape(H,W,3).copy();put(fr,m[f][1],m[f][1]>=1024 and not m[f][2]);T.append(Image.fromarray(fr).resize((405,720)))
        p.wait();c=(len(T)+1)//2;s=Image.new('RGB',(405*c,1440))
        for i,t in enumerate(T):s.paste(t,(405*(i%c),720*(i//c)))
        s.save('sheet.png')
    else:
        e=subprocess.Popen(f'ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgb24 -s {W}x{H} -r 30 -i - -c:v libx264 -crf 17 -preset veryfast -pix_fmt yuv420p tmp.mp4'.split(),stdin=subprocess.PIPE)
        for f,n,b in m:
            fr=np.frombuffer(raw(),np.uint8).reshape(H,W,3).copy();e.stdin.write(put(fr,n,n>=1024 and not b).tobytes())
        e.stdin.close();sys.exit(e.wait())
