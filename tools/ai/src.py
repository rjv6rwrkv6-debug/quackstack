"""Print parts of a Space's app.py. usage: src.py OWNER/NAME FROM TO [OWNER/NAME FROM TO ...]"""
import sys, urllib.request
a = sys.argv[1:]
for sp, f, t in zip(a[::3], a[1::3], a[2::3]):
    L = urllib.request.urlopen('https://huggingface.co/spaces/%s/raw/main/app.py' % sp, timeout=60).read().decode().splitlines(); print('=====', sp)
    for i in range(int(f), min(int(t), len(L)) + 1): print(i, L[i - 1][:200])
