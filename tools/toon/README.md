# toon: the cartoon 3D renderer
Software rendering in C (cel shading, ink outlines, shadows, endless zoom from a garden to the globe). No GPU, no AI footage.

- `rast.c`: renderer, ground, sky and globe. `scene.py` compiles it by itself.
- `meshes.py`: every model, built from formulas (`mc` for soft shapes from distance functions, `box`, `lathe`, `sphere`, `flat`, `join`, `move`). Add new models to `M`.
- `scene.py`: `start(w,h)`, `I(mesh, matrix, color, shade, line, flags)`, `duck(pose)` (the channel mascot, posed with `P0` keys), `world(S, ...)` (scenery for a viewer S times duck size), `cam_frame(...)`, `render(frame, instances)`.
- Full film to copy from: `queue/0002-hungry-duck/` (`anim.py` timeline, camera, effects, counter; `snd.py` sound locked to the action; `prev.py` quick preview of every frame).

    python3 anim.py sheet out.png 0 1.5 3        # stills at these seconds
    python3 prev.py                              # all frames at 540x960, about 80 s
    python3 anim.py seg 0 232 s0.mp4             # final frames at 1080x1920; run two halves in parallel, about 4 min in all

What makes it look good: squash and stretch on every action, anticipation before it, the camera pulled in and out with it, blur on the world but never on the character, shade colors that shift hue instead of going gray, ink that is dark brown and not black, 3 to 4 seconds at most per idea.
Sound: measure the rms of each part. Noise (slurps, whooshes) should sit about 6 dB under the character and the music.

Point light and wall shadows (`queue/0002b-real-or-fake/`): set `f.lp[:]=[x,y,z,1]`, `f.ax` (beam direction) and `f.spot` (tan of inner edge, outer edge, shadow map reach); give walls and floors the `SPOT` flag. Things near the lamp then cast truly magnified shadows. Off by default, so older films render as before.

Shadow without its owner (`queue/0009-wrong-sheep/`): the `SHONLY` flag, together with `CAST`, puts a thing in the shadow map and never draws it. So a sheep can throw the shadow of a wolf, at any place and size.

Mirrors (`queue/0010-mirror-lies/`): a mirror is a hole in the wall with a flipped copy of the scene behind it (`flip`). The floor has to stop at the wall, or the two floors flicker. `models.py` there also builds blocks with one outline from the front and another in the mirror, for any two outlines that share their x.

Endless zoom through nested characters (`queue/0011-whos-the-bait/`): every frame is rescaled round the camera's target, so the camera itself never moves and ink stays the same width from a 1-unit fish to a 240-unit scene. `view()` holds the pictures, `backdrop()` replaces the sky, and `tubemesh()` in its `models.py` makes smooth arms along any curve, rebuilt per frame.

Turning the world over (`queue/0012-who-lifts-more/`): `f.R` is the radius of the ground ball in scene units, so shrinking it from 2.5e5 to 1.75 turns the flat ground into a planet you can hold; `on(t, distance, direction)` keeps things standing on it while it shrinks. Roll the camera by pi with it and turn the light with the camera. `f.sand=1` makes the ground a desert, `f.spin` turns the planet round the axis through the origin. Without the `HERO` flag the ground hides what is below it, so a character can be hammered into the ground. All off by default.

Endless zoom in, one set per size (`queue/0013-smaller-every-roar/`): `about(F,k,a)` scales and turns a whole set round the hero's feet, so the old set flies out while the next one grows; `rival()` slides whoever stood beside him to a place behind him as a giant. A set without ground: `f.R=1e-4` and the `back` mesh. Give giants no `CAST` flag, or their shadows are cut off in straight lines.

Water line, guess above and answer below (`queue/0014-wrong-way-to-look/`): the cast is rendered on an empty set (`f.R=1e-4`, everything `HERO`), then `frame()` paints sky and sea behind it using the hero mask, tints what is under the wavy line by depth, and lays the opaque sea over it. `opaq(t)` makes the sea clear or closed. Slow waves use whole periods of the film, so the loop has no jump.

A long way down through a painted wall (`queue/0015-how-long-is-the-worm/`): `ground.py` paints one tall picture (360 px per unit) with every room in it, and `comp()` puts the 3D cast over it with a soft shadow on the wall. `wormmesh()` makes a ringed tube whose rings move when it is pulled. `planet()` draws a whole planet in section; growing its radius while the camera rolls by pi turns the upside-down duck on the far side into the first frame.

One scene at two sizes (`queue/0016-follow-the-egg/`): cups, table, hands and camera live in 'table space'; the raccoon plays at size 1 and the bird behind him at size 8 with the same meshes and the same `cups()` and `handseg()` functions. `zoom()` scales the camera round the one point both scenes share, so the pull back and the dive into the first frame are one move without a cut. Anything without `HERO` is blurred while the camera is close, which turns the bird's belly into wallpaper.

Looking out of a mouth (`queue/0017-do-not-blink/`): `jaws()` paints teeth and gums round the finished picture; `jaw(t)` says how far they are shut and `glow(t)` how much light falls on them, so the same teeth pass for a dark blink first. `room()` in its `models.py` is a corridor with painted lamp light, used from both ends. A sign with a drawing is a fine grid with one color per point (`picture()`). `grade()` turns the set into red emergency light and keeps eyes and teeth white.

Two worlds on one line (`queue/0018-every-hit-doubles/`): the ground is a planet of radius 60 (`on(x,z)` stands things on it), and the ball is the same mesh, so it can grow from a tennis ball to a second Earth without a cut. `flip(sep)` puts a copy of any scene upside down above the first one. `decal()` in its `models.py` paints a mouth on any face, `swing()` drives a racket from a list of hit times, and `hot()` / `stars()` are painted skies laid behind the hero mask.

Falling without moving (`queue/0019-how-deep-does-it-fall/`): the lift stays at the origin and the wall moves. `S(t)` is the way fallen, so a thing at depth s stands at y = S(t)-s, and slowing `_vk` down gives each neighbour its moment. `wall()` paints a tile, blurs it by the speed and colours it by the depth. `mini()` is the whole lift with its rider at toy size, so the yo-yo in his hand is the same scene; `eyes` in the dark draws only the eyeballs. Final encode: `-b:v 9200k` keeps 12 s under 15 MB.

Running round a small planet (`queue/0020-too-fast/`): the runners stay at the top and the planet turns under them (`phi(t)`, a whole number of turns per film, so it loops); `on(angle, x)` places anything ahead of or behind the hero, and what is far enough away sinks below the horizon by itself. `pl0`..`pl3` are the same planet smeared along the track for higher speeds. `_w[0]` changes the radius, so the wide shot is a toy planet with the same characters. The monster's mouth is a real hole: ten meshes from shut to wide open, `TOOTH[i]` holds the teeth for each.

A chase from the ground to the moon (`queue/0021-how-long-is-that-tongue/`): the chase stays at the origin at one size, and the ground behind it is a second render (`back` in `base()`) with the same camera angle and `f.S` set from the length, so 1 m to 30,000 km needs no cut. The tongue leaves along the ray to the origin of the ground, so its root always sits on the same spot. `s.W` is edited at import: cactuses instead of trees and houses. `noshade()` stops towers beside the camera from throwing shadows out of nowhere. `grade()` turns only the sky red (hero mask and horizon). `ground_objs()` drops `HERO` for things that stand in the sand.

A tower of characters (`queue/0022-who-holds-all-this/`): `tower()` chains the frames, each one standing on the one below, so a push at the bottom sways everybody above. The whole scene is moved so that the camera target is the origin (`C` in `base()`), which keeps the shadows sharp at any height. `sky()` paints one tall picture with a colour band per stop; `cam()` is a list of (height, width, pitch). `mouthc()` / `cat()` in its `models.py` make a head with a real mouth in six steps and matching teeth. X-ray: every instance `FLAT` and black, `bones()` in front.

A long house with walls that break (`queue/0023-what-can-stop-him/`): `rooms.py` paints one long back wall and floor; `paper()` looks them up per pixel along the camera ray, so the camera can turn freely, and the renderer draws both planes white, so the 3D shadows land on the paint. A wall is a list of blocks: `plug` is the part that breaks, `simulate()` precomputes the flight of every block (floor, bounce, back wall), and the walls stop at z=1.6 so the side camera looks into the rooms (`ext` and `exb` close them for shots from the front). `rhino()` is painted almost white and coloured per frame (`col`), so he can turn red or blue. The camera list also holds the lens: wide (.95) from the front, long (.5) from the side.
