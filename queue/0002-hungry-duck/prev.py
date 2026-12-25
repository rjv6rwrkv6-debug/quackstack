import sys,numpy as np,cv2
from multiprocessing import Process
def run(a,b,n):
    import scene as s,anim as A
    s.start(540,960)
    for i in range(a,b,2) if n==0 else range(a+1,b,2):
        t=i/30;im,he,m=A.frame(t);cv2.imwrite(f'pv/{i:04d}.jpg',cv2.cvtColor(A.post(im,he,m,t),cv2.COLOR_RGB2BGR),[1,90])
if __name__=='__main__':
    import os,anim;os.makedirs('pv',exist_ok=True);N=anim.NF;P=[Process(target=run,args=(0,N,k)) for k in(0,1)];[p.start() for p in P];[p.join() for p in P];print(N,[p.exitcode for p in P])
