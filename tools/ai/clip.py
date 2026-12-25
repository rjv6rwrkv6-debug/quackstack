"""Turn start pictures into short clips on a public Hugging Face Space (free daily GPU allowance).
usage: clip.py [--left] ai/jobs/NAME.json ...
Needs no account: a visitor gets 2 GPU minutes a day. HF_TOKEN of a free account raises that to 5.
Stay inside that allowance: never start extra runs to get a fresh one. --left prints what remains afterwards."""
import json, os, pathlib, re, shutil, sys, time
from gradio_client import Client, handle_file
tok = os.environ.get('HF_TOKEN', '').strip() or None
print('signed in' if tok else 'no account: visitor allowance')
def client(sp):
    try: return Client(sp, token=tok, verbose=False)
    except TypeError: return Client(sp, hf_token=tok, verbose=False)
def call(j, **extra):
    kw = {**j['inputs'], **extra}
    for k in j.get('files', []): kw[k] = handle_file(kw[k])
    job = client(j['space']).submit(**kw, api_name=j['api']); t0 = None
    while not job.done():
        s = job.status()
        if t0 is None and 'PROCESSING' in str(s.code) : t0 = time.time()
        time.sleep(.5)
    return job.result(), time.time() - (t0 or time.time())
left = '--left' in sys.argv; bad = 0; j = None; out = pathlib.Path('ai/out'); out.mkdir(parents=True, exist_ok=True)
for job in [a for a in sys.argv[1:] if a != '--left']:
    j = json.loads(pathlib.Path(job).read_text()); name = pathlib.Path(job).stem; t = time.time()
    try: r, w = call(j)
    except Exception as e: print(name, 'FAILED after', round(time.time() - t), 's:', type(e).__name__, str(e)[:500]); bad += 1; continue
    r = r if isinstance(r, (list, tuple)) else [r]; v = r[0]
    while isinstance(v, dict): v = v.get('video') or v.get('path')
    dst = out / (name + pathlib.Path(str(v)).suffix); shutil.copy(v, dst); print(name, 'ok', dst.stat().st_size, 'bytes; working', round(w), 's of', round(time.time() - t), 's')
if left and j:   # asks for more than a used allowance can give, so it is refused and nothing runs
    try: call(j, steps=18); print('allowance: more than the check asked for')
    except Exception as e: print('allowance:', re.sub(r'<[^>]+>', '', str(e))[:160])
sys.exit(1 if bad and not any(out.iterdir()) else 0)
