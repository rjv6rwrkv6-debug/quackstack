"""Last shot, drawn with the channel's own renderer: nothing left to eat, so it looks at you."""
from first import *
import subprocess
from anim import keys,io,eo,ei,seg,c01,mouth
FPS=30;DUR=2.75;S=50
for i,w in enumerate(s.W):
    if w[0][0][0] in('blanket','basket'): s.WS[i]=0   # no picnic in this film
T_TURN,T_STARE,T_OPEN,T_BLK=.42,.72,1.65,2.18
def pose(t):
    p=dict(s.P0);p.update(x=-.24+.24*io(seg(t,T_TURN,T_STARE)),yaw=.80*(1-io(seg(t,T_TURN,T_STARE))))
    p['open']=keys(t,[(0,.10),(.12,0),(T_OPEN,0),(T_OPEN+.20,1.10),(T_BLK-.12,1.05),(T_BLK,1.2)])
    p['hp']=keys(t,[(0,.14),(.10,.16),(.26,.10),(T_TURN,.06),(T_STARE,.08),(T_OPEN-.05,.12),(T_OPEN+.18,-.10),(T_BLK,.02)])
    p['gx']=keys(t,[(0,.014),(.14,.014),(.22,-.014),(.36,-.014),(T_TURN,.0),(T_STARE,0)]);p['gy']=keys(t,[(0,-.012),(.14,-.012),(.24,0)])
    p['blink']=keys(t,[(T_STARE+.16,0),(T_STARE+.21,1),(T_STARE+.25,1),(T_STARE+.31,0)])
    p['ps']=keys(t,[(0,1.1),(T_TURN,1.0),(T_STARE,.72),(1.38,.70),(1.53,1.34)])
    p['wing']=keys(t,[(0,.1),(T_TURN,.05),(T_OPEN,.05),(T_OPEN+.18,.95),(T_BLK,1.2)])
    p['lean']=keys(t,[(T_OPEN-.10,0),(T_OPEN+.02,.05),(T_OPEN+.18,-.14),(T_BLK,.10)])
    p['sq']=keys(t,[(T_TURN,1),(T_TURN+.12,1.06),(T_STARE,.96),(T_STARE+.10,1.02),(T_STARE+.2,1),(T_OPEN-.10,1),(T_OPEN+.02,.90),(T_OPEN+.22,1.07),(T_BLK,1.08)])
    return p
def frame(t):
    p=pose(t);w0=io(seg(t,T_TURN,T_STARE+.1));K=dict(D=4.95+(3.55-4.95)*w0-.35*seg(t,T_STARE,T_OPEN),tx=.085*(1-w0),ty=.62+.08*w0,pitch=.10-.02*w0,yaw=-.05*(1-w0),cy=.555);sh=(0,0)
    if t>=T_OPEN:
        mo,ba=mouth(p);x=ei(seg(t,T_OPEN+.14,T_BLK));w=io(seg(t,T_OPEN+.02,T_OPEN+.20));K['tx']=K['tx']*(1-w)+ba[0]*w;K['ty']=K['ty']*(1-w)+ba[1]*w;K['tz']=ba[2]*w;K['D']=K['D']*(1-x)+.155*x;K['pitch']*=1-x;K['cy']=.555+(.5-.555)*w
        q=t-T_OPEN;sh=(9*math.exp(-q*6)*math.sin(q*95),9*math.exp(-q*6)*math.cos(q*80))
    f=s.cam_frame((K['tx'],K['ty'],K.get('tz',0)),K['D'],K['pitch'],K['yaw'],.53,S,blob=(p['x'],0,.34,.8),cy=K['cy'],shake=sh);ins=s.world(S,np.array(f.cam[:]),f.R,0,f.focal)+s.duck(p);im,he=s.render(f,ins)
    return a.post(im,he,dict(grow=0,sp=0,blk=io(seg(t,T_BLK-.09,T_BLK)),ca=0,cnt='',pop=1),t)
if __name__=='__main__':
    if sys.argv[1]=='sheet':
        s.start(270,480);ts=[i/16*DUR for i in range(16)];W=np.concatenate([np.concatenate([frame(t) for t in ts[r:r+8]],1) for r in(0,8)],0);Image.fromarray(W).save(sys.argv[2])
    else:
        import os;D=sys.argv[2];os.makedirs(D,exist_ok=True);s.start(1080,1920)
        for i in range(int(DUR*FPS)): cv2.imwrite(f'{D}/{i:03d}.png',cv2.cvtColor(frame(i/FPS),cv2.COLOR_RGB2BGR),[cv2.IMWRITE_PNG_COMPRESSION,1])
