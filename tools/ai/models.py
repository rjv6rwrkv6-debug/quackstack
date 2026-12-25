"""One-time: fetch the free upscaler (Real-ESRGAN animevideov3, BSD-3) as ONNX and look for a frame interpolator (RIFE, MIT)."""
import json, pathlib, subprocess, sys, urllib.request, urllib.parse
out = pathlib.Path('ai/models'); out.mkdir(parents=True, exist_ok=True)
def get(u): return urllib.request.urlopen(urllib.request.Request(u, headers={'User-Agent': 'quackstack'}), timeout=120).read()
if 'up' in sys.argv:
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'torch', '--index-url', 'https://download.pytorch.org/whl/cpu']); subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'onnx', 'onnxscript', 'numpy'])
    import torch, torch.nn as nn, torch.nn.functional as F
    class Net(nn.Module):   # SRVGGNetCompact
        def __init__(s, nf=64, nc=16, up=4):
            super().__init__(); s.body = nn.ModuleList([nn.Conv2d(3, nf, 3, 1, 1), nn.PReLU(nf)])
            for _ in range(nc): s.body += [nn.Conv2d(nf, nf, 3, 1, 1), nn.PReLU(nf)]
            s.body.append(nn.Conv2d(nf, 3 * up * up, 3, 1, 1)); s.up = up; s.upsampler = nn.PixelShuffle(up)
        def forward(s, x):
            o = x
            for l in s.body: o = l(o)
            return s.upsampler(o) + F.interpolate(x, scale_factor=float(s.up), mode='nearest')
    p = pathlib.Path('/tmp/a.pth'); p.write_bytes(get('https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.5.0/realesr-animevideov3.pth')); d = torch.load(p, map_location='cpu', weights_only=True); d = d.get('params', d)
    n = Net(); n.load_state_dict(d, strict=True); n.eval()
    torch.onnx.export(n, torch.rand(1, 3, 64, 64), str(out / 'up4.onnx'), input_names=['x'], output_names=['y'], dynamic_axes={'x': {2: 'h', 3: 'w'}, 'y': {2: 'H', 3: 'W'}}, opset_version=17, dynamo=False); print('up4', (out / 'up4.onnx').stat().st_size)
if 'find' in sys.argv:
    for q in ('rife onnx', 'rife-onnx', 'rife'):
        for m in json.loads(get('https://huggingface.co/api/models?' + urllib.parse.urlencode({'search': q, 'limit': 20, 'full': 'true'}))):
            f = [s['rfilename'] for s in m.get('siblings', []) if s['rfilename'].endswith(('.onnx', '.zip', '.pkl', '.pth'))]
            print(m['id'], (m.get('cardData') or {}).get('license'), m.get('downloads'), f[:14])
if 'rife' in sys.argv:
    for r, f in (('yuvraj108c/rife-onnx', 'rife49_ensemble_True_scale_1_sim.onnx'), ('t9749/rife-4.25-lite-onnx', 'rife_v425lite.onnx')):
        m = json.loads(get('https://huggingface.co/api/models/' + r)); b = get('https://huggingface.co/%s/resolve/main/%s' % (r, f)); print(r, m.get('tags'), len(b), 'bytes')
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'onnx']); import onnx
        g = onnx.load_model_from_string(b); print(' in', [(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim], i.type.tensor_type.elem_type) for i in g.graph.input], 'out', [(o.name, [d.dim_value or d.dim_param for d in o.type.tensor_type.shape.dim]) for o in g.graph.output], 'opset', g.opset_import[0].version, 'nodes', len(g.graph.node))
        if len(b) < 25e6: (out / f).write_bytes(b)
