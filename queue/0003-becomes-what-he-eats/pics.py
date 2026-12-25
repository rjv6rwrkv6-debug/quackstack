"""Draws the start pictures and writes the clip jobs. The first four were used; the last shot is drawn by last.py instead."""
from first import *
import json,os
HERE=os.path.dirname(os.path.abspath(__file__))
Q=HERE+'/../../ai';os.makedirs(Q+'/in',exist_ok=True);os.makedirs(Q+'/jobs',exist_ok=True)
s.start(960,1664);K=dict(D=4.95,tx=.085,cy=.555)
F={'chili':shot('chili',[(('chili',.39,.22,.72),dict(ry=-.3,rz=.10))],dict(x=-.24,open=.55,hp=.10,gx=.014,gy=-.010,ps=1.12,wing=.25,lean=.06),**K),
'ice':shot('ice',[(('ice',.42,.20,.50),dict(ry=.55))],dict(x=-.24,open=.12,hp=.16,gx=.014,gy=-.016,ps=1.12,wing=.1),**K),
'balloon':shot('balloon',[(('balloon',.40,.16,.60),dict(y=.55,rz=-.10))],dict(x=-.24,open=.14,hp=-.08,gx=.014,gy=.012,ps=1.12,wing=.2),**K),
'disco':shot('disco',[(('disco',.42,.18,.31),dict(y=.31,ry=.4))],dict(x=-.24,open=.14,hp=.14,gx=.014,gy=-.012,ps=1.12,wing=.1),**K),
'cactus':shot('cactus',[(('cactus',.42,.16,.66),dict(ry=.2))],dict(x=-.24,open=.14,hp=.02,gx=.014,gy=.0,ps=1.12,wing=.1),**K),
'you':shot('you',[],dict(x=0,yaw=.0,open=.06,hp=.10,gx=0,gy=0,ps=1.25,wing=.1),D=4.0)}
for k,im in F.items(): im.resize((480,832),Image.BOX).save(f'{Q}/in/0003-{k}.png')
A="2D anime cartoon, bold ink outlines, bright cel shading. ";Z=" Fast, snappy, bouncy cartoon animation, squash and stretch, steady camera."
P={'chili':"The yellow duck chomps down on the giant red chili pepper and swallows it whole in one gulp. Instantly its whole body flushes bright red from the belly up to the head, its eyes bulge, steam bursts from its head, then it throws its beak wide open and blasts a huge roaring jet of orange fire to the right across the lawn.",
'ice':"The yellow duck opens its beak wide and gulps down the big ice cube in one bite. Right away frost races up its body and the whole duck turns into shiny transparent light blue ice, icicles hang from its beak and wings, snowflakes burst out, it shivers hard and then freezes completely solid like an ice statue with a shocked face.",
'balloon':"The yellow duck opens its beak wide and gulps down the pink balloon in one bite. Right away its body swells up rounder and rounder and turns into a giant shiny pink balloon duck with tiny wings and tiny feet, then it lifts off the ground and floats up into the blue sky, kicking its little feet in surprise.",
'disco':"The yellow duck opens its beak wide and swallows the sparkling mirror ball in one gulp. Right away the sky turns to dark purple night and the duck's whole body becomes covered in shiny mirror tiles like a disco ball, shooting pink, blue and yellow light beams in every direction while it dances happily, bouncing and swinging from side to side.",
'you':"The yellow duck stares straight at the viewer, licks its beak hungrily, leans closer and closer to the camera, opens its huge orange beak wide and swallows the camera, until the dark inside of its mouth fills the whole screen."}
N="photorealistic, 3d render, live action, blurry, morphing, extra limbs, extra beak, deformed, text, subtitles, watermark, static, low quality"
for k,p in list(P.items())[:4]: json.dump(dict(space='zerogpu-aoti/wan2-2-fp8da-aoti-faster',api='/generate_video',files=['input_image'],inputs=dict(input_image=f'ai/in/0003-{k}.png',prompt=A+p+Z,steps=4,negative_prompt=N,duration_seconds=3.3,guidance_scale=1,guidance_scale_2=1,seed=7,randomize_seed=False)),open(f'{Q}/jobs/0003-{k}.json','w'),indent=1)
