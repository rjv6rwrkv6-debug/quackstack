# ai: real AI animation, free, without an account
Our own drawing goes in, a moving clip comes out. Model: Wan 2.2 14B image-to-video (Apache 2.0, commercial use allowed) on the public Hugging Face Space `zerogpu-aoti/wan2-2-fp8da-aoti-faster`.
First film made this way: `queue/0003-becomes-what-he-eats/` (copy its files).

**The limit is 3 clips in any 24 hours.** Hugging Face gives every visitor 2 GPU minutes and 3 runs a day. `ai/ledger.json` counts, `clip.py` refuses more. Do not get around it (no extra addresses, no extra accounts, no editing the ledger). A signed-in free account had the same 3 runs a day in April 2026, so it is not worth asking the owner to make one.

## Steps
1. Draw the start pictures with `tools/toon` at 960x1664 and shrink them to exactly 480x832 (`pics.py`). The subject fills the frame, nothing is cut off, the thing that will change is already visible.
2. Write one job per clip, `ai/jobs/NNNN-name.json` (see `queue/0003-.../jobs/`), then commit and push to `main`. The action "AI clips" starts by itself and commits the clips to `ai/out/` in about 3 minutes; `ai/last.txt` says what happened. `git pull`.
   - Prompt: the style first ("2D anime cartoon, bold ink outlines, bright cel shading."), then the action in order, with "Right away" before the change, then "Fast, snappy, bouncy cartoon animation, squash and stretch, steady camera."
   - `steps` 4, `duration_seconds` 3.3 (16 fps; up to 5.0 for a shot with two events). One clear event per clip works best. The negative prompt does nothing at these settings.
3. Look at every second frame of every clip. A clip with a deformed, extra or vanished part of the character is not used. No retakes the same day: draw that shot with `tools/toon` instead (0003 does this for its last shot; the two looks match).
4. Retime in `edit.json` so that each event lands on a beat, then `python3 tools/ai/finish.py edit.json hi` in the background, from the repository root: smooth 30 fps and sharp 1440x2496 frames, about 5 s per frame on two cores (13 s of film: 30 minutes). Do not run other heavy work meanwhile.
5. `comp.py`: camera moves, shake, captions, joining. `snd.py`: sound with `tools/toon/synth.py`.

## Rules
- Only our own characters and our own start pictures. Never existing characters, real people, or realistic scenes that could pass for real.
- Moves of the camera and cuts are ours; the AI only animates.

Files: `clip.py` makes clips, `finish.py` smooths and enlarges (RIFE 4.25 lite, MIT; Real-ESRGAN animevideov3, BSD-3), `probe.py --list` finds other Spaces if this one stops working, `src.py` prints parts of a Space's code, `models.py` fetched the two models in `ai/models/`.
