# How to make the next Short
Goal: original, code-rendered Shorts, each in a different format, added to `queue/`. The GitHub action publishes; production never does.

1. `git pull`. Read `posted.json` and list `queue/`. If 8 or more folders are not in `posted.json`, stop.
2. If the last entry in `posted.json` is not `sent`, or the latest action run failed, report it first.
3. Pick a format different from the last 5. A recolour of an old video does not count as new: YouTube refuses to monetise template content. Ideas: folding paper to the Moon, size comparisons, double pendulums, marble race, coffee production by country over the years, World Cup winners by year, sorting or domino simulations.
4. Quality bar: 1080x1920, 30 fps, 12-35 s, hook inside 1-2 s, understandable on mute, natural motion, clean layout, seamless loop or a twist. Keep text out of the bottom 20% and the right edge.
5. No AI-generated footage, no copied footage or music, no logos, no real people's likeness. Synthesise the sound.
6. Data videos: use real published figures only, checked against the source, with the source named on screen and in the description. If the data cannot be verified, choose another idea.
7. Preview a contact sheet and look at it, then render once. Check the finished file with ffprobe and stills over the whole length, the last frame included.
8. Save `queue/NNNN-name/` (next number) with `video.mp4` (aim for under 5 MB: the repository keeps every file forever), `meta.json` (English title of 100 characters or fewer, description, categoryId) and the source code. `queue/0001-gold-bounce/` is the reference for code and tone.
9. Commit and push to `main`. Do not touch `posted.json`, the workflow or old videos. Do not spend money.
Do not reuse: miniature house building, GravitySelfie.
