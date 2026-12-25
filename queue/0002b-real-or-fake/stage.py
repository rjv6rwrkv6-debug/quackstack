"""Models for this film: the room, the lamp, and the duck's shadow kit."""
import croc,numpy as np
import meshes as q
from meshes import M,ID,cap,smin,mc,join,move,box,lathe,sphere,norm,flat
WZ=-2.0
# room: wallpaper with faint stripes, skirting board, planks
P=[box((0+2,4.5,WZ-.1),(30,9.4,.2),(238,214,176))]
for i in range(44): x=-10+i*.62;P.append(flat([[x-.1,.3,WZ+.004],[x+.1,.3,WZ+.004],[x+.1,9,WZ+.004],[x-.1,9,WZ+.004]],[[0,1,2,3]],(228,198,154)))
P+=[box((2,.17,WZ+.03),(30,.34,.07),(250,240,222))]
M['wall']=join(*P)
g=np.random.default_rng(3);P=[]
for j in range(24):
    x=-13+g.random()*2
    while x<17: w=g.uniform(1.6,3.2);c=np.array([190,128,82.])*g.uniform(.90,1.06);z=WZ+.17+j*.34;P.append(box((x+w/2,-.05,z),(w-.018,.10,.322),tuple(c)));x+=w
P.append(box((2,-.10,2),(30,.1,9),(110,66,48)));M['floor']=join(*P)
# lamp: a bulb in an open tin, on a stool. origin = bulb
M['bulb']=join(sphere((0,0,0),(.085,.095,.085),(255,246,200),20,14),lathe([(.04,-.17),(.045,-.08),(.05,-.06)],14,(150,150,165)))
def shade():
    a=[(.07,-.16),(.10,-.15),(.20,.06),(.235,.10),(.215,.10),(.18,.05),(.085,-.12),(.001,-.12)];return lathe(a,28,lambda p:(228,74,66) if p[0]>.0 else (255,240,200))
M['shade']=shade()
M['stool']=join(lathe([(.001,1.05),(.24,1.05),(.255,1.09),(.24,1.13),(.001,1.13)],28,(176,112,66)),*[move(lathe([(.026,0),(.026,1.06)],10,(150,92,56)),(x*.16,0,z*.16)) for x in(-1,1) for z in(-1,1)],box((0,.42,.16),(.32,.05,.03),(150,92,56)),box((0,.42,-.16),(.32,.05,.03),(150,92,56)))
# shears with big zigzag teeth: pivot 0, blade along +x, teeth on the -y side
def blade(p):
    x=np.clip(p[:,0],0,1);tr=np.abs(((x-.03)/.074)%1-.5)*2;ed=-.050*(1-tr)*(p[:,0]>.05)*(p[:,0]<.46)
    d=np.maximum(np.maximum((ed-p[:,1])*.75,p[:,1]-.105+.17*x*x*1.2),np.maximum(p[:,0]-.50,-p[:,0]-.10));return np.maximum(d,np.abs(p[:,2])-.013)
M['zblade']=mc(blade,(-.14,-.09,-.03),(.54,.14,.03),.0056,(214,226,240.))
M['bar']=lathe([(1,0),(1,1)],10,(255,255,255));M['knob']=sphere((0,0,0),1,(255,255,255),16,10)
M['tines']=join(box((0,0,0),(.125,.03,.022),(206,216,232)),*[move(lathe([(.013,0),(.012,.10),(.004,.17)],8,(206,216,232)),(x,.0,0)) for x in(-.05,0,.05)])
# mum: curlers and a rolling pin
def curl():
    c=[lathe([(.001,-.13),(.062,-.13),(.070,-.115),(.062,-.10),(.062,.10),(.070,.115),(.062,.13),(.001,.13)],16,(255,120,170))]
    for i in range(3): c.append(lathe([(.066,-.07+i*.07-.010),(.069,-.07+i*.07),(.066,-.07+i*.07+.010)],16,(255,190,214)))
    return join(*c)
M['curl']=curl()
M['pin']=join(lathe([(.001,-.27),(.085,-.27),(.095,-.25),(.095,.25),(.085,.27),(.001,.27)],20,(226,170,108)),lathe([(.001,-.44),(.034,-.43),(.040,-.38),(.026,-.27)],12,(196,72,66)),lathe([(.026,.27),(.040,.38),(.034,.43),(.001,.44)],12,(196,72,66)))
ID.clear();ID.update({k:i for i,k in enumerate(M)});assert len(ID)<256,len(ID)
