"""Turn small 16 fps AI clips (480x832) into smooth, sharp 30 fps frames, on the CPU.
usage: finish.py edit.json OUTDIR      writes OUTDIR/00000.jpg ... at 1440x2496 (room for 1.33x zoom at 1080x1920); skips frames that exist.
edit.json: [{"clip": "ai/out/a.mp4", "keys": [[seconds, source frame], ...]}, ...]   keys retime the clip; times count from the start of the shot.
Motion: RIFE 4.25 lite (MIT). Detail: Real-ESRGAN animevideov3 (BSD-3). About 3.5 s per frame on two cores."""
import json, os, sys, time
import cv2, numpy as np, onnxruntime as ort
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '../../ai/models/'); FPS = 30
o = ort.SessionOptions(); o.intra_op_num_threads = os.cpu_count()
def net(n): return ort.InferenceSession(R + n, o, providers=['CPUExecutionProvider'])
def load(p):
    c = cv2.VideoCapture(p); f = []
    while True:
        ok, im = c.read()
        if not ok: return f
        f.append(cv2.cvtColor(im, cv2.COLOR_BGR2RGB).astype(np.float32).transpose(2, 0, 1)[None] / 255)
def plan(edit):
    out = []
    for s in edit:
        k = s['keys']; n = round(k[-1][0] * FPS)
        for i in range(n): out.append((s['clip'], float(np.interp((i + .0) / FPS, [a for a, _ in k], [b for _, b in k]))))
    return out
if __name__ == '__main__':
    P = plan(json.load(open(sys.argv[1]))); D = sys.argv[2]; os.makedirs(D, exist_ok=True); rife, up = net('rife_v425lite.onnx'), net('up4.onnx'); C = {}; done = {}; t0 = time.time()
    for n, (c, x) in enumerate(P):
        f = os.path.join(D, '%05d.jpg' % n); q = round(x * 8) / 8
        if os.path.exists(f): done[(c, q)] = f; continue
        if (c, q) in done: os.link(done[(c, q)], f); continue
        if c not in C: C = {c: load(c)}
        F = C[c]; i = min(int(q), len(F) - 1); t = q - i; a = F[i]
        if t > 0 and i + 1 < len(F):
            b = F[i + 1]
            if np.abs(a - b).mean() > .16: a = b if t >= .5 else a      # a cut inside the clip: never blend across it
            else:
                H, W = a.shape[2:]; p = ((0, 0), (0, 0), (0, -H % 64), (0, -W % 64)); a = np.clip(rife.run(None, {'img0': np.pad(a, p, 'edge'), 'img1': np.pad(b, p, 'edge'), 'timestep': np.full((1, 1, 1, 1), t, np.float32)})[0][:, :, :H, :W], 0, 1)
        y = (np.clip(up.run(None, {'x': a.astype(np.float32)})[0][0].transpose(1, 2, 0), 0, 1) * 255 + .5).astype(np.uint8)
        cv2.imwrite(f + '.tmp.jpg', cv2.cvtColor(cv2.resize(y, (1440, 2496), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 95]); os.rename(f + '.tmp.jpg', f); done[(c, q)] = f
        if n % 30 == 0: print(n, 'of', len(P), round(time.time() - t0), 's', flush=True)
    print('done', len(P), 'frames', round(time.time() - t0), 's')
