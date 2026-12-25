"""List public Hugging Face Spaces that turn a picture into video, and how to call them."""
import json, sys, urllib.request, urllib.parse
from gradio_client import Client
def get(u): return json.load(urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'quackstack'}), timeout=60))
if '--list' in sys.argv:
    sys.argv.remove('--list'); seen = {}
    for q in ('ltx-2.5', 'ltx-2-5', 'ltx 2.5', 'wan2-2', 'wan 2.2 i2v', 'wan2.2 14b fast'):
        for s in get('https://huggingface.co/api/spaces?' + urllib.parse.urlencode({'search': q, 'sort': 'likes', 'direction': -1, 'limit': 25, 'full': 'true'})):
            rt = s.get('runtime') or {}; seen[s['id']] = (s.get('likes', 0), rt.get('stage'), (rt.get('hardware') or {}).get('current'), s.get('sdk'), (s.get('cardData') or {}).get('license'))
    for k, v in sorted(seen.items(), key=lambda x: -x[1][0])[:45]: print(v, k)
for sp in sys.argv[1:]:
    print('=====', sp)
    try:
        i = get('https://huggingface.co/api/spaces/' + sp); print('runtime', i.get('runtime', {}).get('stage'), i.get('runtime', {}).get('hardware'), 'models', i.get('models'))
        d = Client(sp, verbose=False).view_api(return_format='dict', print_info=False)
        for n, e in d['named_endpoints'].items():
            print(n, [(p['parameter_name'], p['type'].get('type') if isinstance(p['type'], dict) else p['type'], p.get('parameter_default')) for p in e['parameters']], '->', [r['label'] for r in e['returns']])
    except Exception as x: print('failed:', type(x).__name__, str(x)[:300])
