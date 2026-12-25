"""Turn start pictures into short clips on a public Hugging Face Space, free and without an account.
usage: clip.py ai/jobs/NAME.json ...      with no names: every job that has no clip in ai/out yet
Allowance: Hugging Face gives a visitor 2 GPU minutes and 3 runs a day. GitHub starts every action from a new address, so the
service cannot count us; ai/ledger.json does. At most 3 runs in any 24 hours, and never a way around that.
With a free account's token in HF_TOKEN the account's own allowance applies as well (5 minutes, also 3 runs a day in April 2026)."""
import json, os, pathlib, re, shutil, sys, time
LIMIT = 3; LEDGER = pathlib.Path('ai/ledger.json'); OUT = pathlib.Path('ai/out')
def used(): return [x for x in (json.loads(LEDGER.read_text()) if LEDGER.exists() else []) if time.time() - x['at'] < 86400]
def call(j):
    from gradio_client import Client, handle_file
    tok = os.environ.get('HF_TOKEN', '').strip() or None
    try: c = Client(j['space'], token=tok, verbose=False)
    except TypeError: c = Client(j['space'], hf_token=tok, verbose=False)
    kw = dict(j['inputs'])
    for k in j.get('files', []): kw[k] = handle_file(kw[k])
    return c.predict(**kw, api_name=j['api'])
def note(job): LEDGER.write_text(json.dumps(used() + [{'at': int(time.time()), 'job': job}], indent=1) + '\n')
def main(names):
    OUT.mkdir(parents=True, exist_ok=True); jobs = [pathlib.Path(n) for n in names] or sorted(p for p in pathlib.Path('ai/jobs').glob('*.json') if not list(OUT.glob(p.stem + '.*')))
    if not jobs: print('nothing to do'); return 0
    ok = 0
    for p in jobs:
        u = used()
        if len(u) >= LIMIT: print(p.stem, 'WAITS: %d runs in the last 24 hours, next one in %.1f h' % (len(u), (86400 - (time.time() - min(x['at'] for x in u[-LIMIT:]))) / 3600)); continue
        t = time.time()
        try: r = call(json.loads(p.read_text()))
        except Exception as e:
            print(p.stem, 'FAILED:', type(e).__name__, re.sub(r'<[^>]+>', '', str(e))[:400])
            if 'quota' in str(e) or 'limit' in str(e): print('the allowance is used up: stopping'); break
            note(p.stem + ' (failed)'); continue
        v = r[0] if isinstance(r, (list, tuple)) else r
        while isinstance(v, dict): v = v.get('video') or v.get('path')
        d = OUT / (p.stem + pathlib.Path(str(v)).suffix); shutil.copy(v, d); ok += 1; note(p.stem); print(p.stem, 'ok', d.stat().st_size, 'bytes in', round(time.time() - t), 's')
    print(ok, 'new clips'); return 0
if __name__ == '__main__': sys.exit(main(sys.argv[1:]))
