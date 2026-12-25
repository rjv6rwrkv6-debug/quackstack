import sys, urllib.request
for sp in sys.argv[1:]:
    s = urllib.request.urlopen('https://huggingface.co/spaces/%s/raw/main/app.py' % sp, timeout=60).read().decode(); print('=====', sp, len(s.splitlines()), 'lines')
    L = s.splitlines(); keep = set()
    for i, l in enumerate(L):
        if any(w in l for w in ('spaces.GPU', 'duration', 'maximum', 'MAX_', 'num_frames', 'frame_rate', 'fps', 'license', 'def ')): keep.add(i)
    for i in sorted(keep): print(i + 1, L[i][:210])
