"""Turn a start picture into a short clip on a public Hugging Face Space (free daily GPU quota).
usage: clip.py ai/jobs/NAME.json     needs nothing; HF_TOKEN (free account) raises the quota."""
import json, os, pathlib, shutil, sys, time
from gradio_client import Client, handle_file
tok = os.environ.get('HF_TOKEN', '').strip() or None
print('signed in' if tok else 'no account: anonymous quota')
for job in sys.argv[1:]:
    j = json.loads(pathlib.Path(job).read_text()); name = pathlib.Path(job).stem; out = pathlib.Path('ai/out'); out.mkdir(parents=True, exist_ok=True)
    sp = j['space']; t = time.time()
    try: c = Client(sp, token=tok, verbose=False)
    except TypeError: c = Client(sp, hf_token=tok, verbose=False)
    kw = dict(j['inputs'])
    for k in j.get('files', []): kw[k] = handle_file(kw[k])
    try: r = c.predict(**kw, api_name=j['api'])
    except Exception as e: print(name, 'FAILED after', round(time.time() - t), 's:', type(e).__name__, str(e)[:700]); continue
    r = r if isinstance(r, (list, tuple)) else [r]; v = r[0]
    while isinstance(v, dict): v = v.get('video') or v.get('path')
    dst = out / (name + pathlib.Path(str(v)).suffix); shutil.copy(v, dst); print(name, 'ok', dst, dst.stat().st_size, 'bytes in', round(time.time() - t), 's'); print('returned:', [str(x)[:900] for x in r[1:]])
