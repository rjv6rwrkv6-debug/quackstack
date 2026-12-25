"""Sound made from formulas. m=Mix(seconds); m.add(time, sound, gain, pan, reverb); m.save('a.wav'). Tails wrap round so a loop has no seam."""
import numpy as np
from numba import njit
from scipy.io import wavfile
from scipy.signal import butter, sosfilt, fftconvolve
sr = 48000; R = np.random.default_rng(5); pi2 = 2 * np.pi
tt = lambda d: np.arange(int(d * sr)) / sr
hz = lambda m: 440 * 2 ** ((m - 69) / 12)
def fade(x, a=.003, b=.02): n = len(x); i = np.arange(n) / sr; return x * np.minimum(1, i / a) * np.minimum(1, (n / sr - i) / b)
def sweep(f): return np.cumsum(f) / sr * pi2
@njit(cache=True)
def svf(x, fc, q, sr, mode):
    lo = 0.; bp = 0.; o = np.empty_like(x)
    for i in range(len(x)):
        f = 2 * np.sin(np.pi * min(fc[i], sr / 7) / sr)
        for _ in range(2): lo += .5 * f * bp; hi = x[i] - lo - bp / q; bp += .5 * f * hi
        o[i] = bp if mode == 0 else lo if mode == 1 else hi
    return o
def noise(d, f, q=2.): n = len(d); return svf(R.standard_normal(n), np.asarray(f, float) * np.ones(n), q, sr, 0)
def lowpass(x, f, q=.8): return svf(x, np.asarray(f, float) * np.ones(len(x)), q, sr, 1)
def highpass(x, f, q=.8): return svf(x, np.asarray(f, float) * np.ones(len(x)), q, sr, 2)
def saw(f, u, n=40): ph = sweep(f * np.ones(len(u))); fm = np.max(f); return sum(np.sin(ph * h) / h for h in range(1, min(n, int(16000 / fm)) + 1)) * .6
# instruments
def pizz(m, d=.5): u = tt(d); f = hz(m); return fade(sum(np.sin(pi2 * f * h * u) * np.exp(-u * (5 + 2.6 * h)) / h ** 1.25 for h in range(1, 9))) * .5
def mar(m, d=.55): u = tt(d); f = hz(m); return fade(np.sin(pi2 * f * u) * np.exp(-u * 7) + .30 * np.sin(pi2 * 3.93 * f * u) * np.exp(-u * 20) + .10 * np.sin(pi2 * 9.2 * f * u) * np.exp(-u * 45), .002) * .55
def bell(m, d=1.6): u = tt(d); f = hz(m); return fade(np.sin(pi2 * f * u + 1.3 * np.exp(-u * 5) * np.sin(pi2 * 3.5 * f * u)) * np.exp(-u * 3.2), .002) * .4
def glass(m, d=1.2): u = tt(d); f = hz(m); return fade(np.sin(pi2 * f * u) * np.exp(-u * 4) + .4 * np.sin(pi2 * 2.76 * f * u) * np.exp(-u * 9) + .2 * np.sin(pi2 * 5.4 * f * u) * np.exp(-u * 16), .001) * .4
def bass(m, d=.24, bite=1.): u = tt(d); f = hz(m); return fade(lowpass(saw(f, u, 24), 260 + 1500 * bite * np.exp(-u * 16), 1.6) * np.exp(-u * 3.) + .5 * np.sin(pi2 * f * u) * np.exp(-u * 3), .002, .03) * .75
def stab(ms, d=.22, f0=3800): u = tt(d); x = sum(saw(hz(m) * k, u, 30) for m in ms for k in (.997, 1.003)) / len(ms); return fade(lowpass(x, 500 + f0 * np.exp(-u * 11), 1.2) * np.exp(-u * 5), .002, .04) * .6
def lead(m, d=.2): u = tt(d); f = hz(m) * (1 + .006 * np.sin(pi2 * 6 * u)); return fade(lowpass(saw(f, u, 30) + .5 * saw(f * 2.004, u, 14), 900 + 4200 * np.exp(-u * 7), 1.5) * np.exp(-u * 3.4), .003, .04) * .45
def power(m, d=1.): u = tt(d); x = sum(saw(hz(n) * k, u, 30) for n in (m, m + 7, m + 12) for k in (.996, 1.004)) / 3; return fade(lowpass(np.tanh(3.2 * x), 3600, .8) * np.exp(-u * 1.3), .003, .05) * .5
# drums
def kick(d=.34): u = tt(d); return fade(np.sin(sweep(48 + 150 * np.exp(-u * 38))) * np.exp(-u * 9) + .25 * noise(u, 3000, 1) * np.exp(-u * 260), .001)
def clap(d=.25): u = tt(d); e = sum(np.where(u >= t, np.exp(-(u - t) * k), 0) for t, k in ((0, 160), (.011, 160), (.022, 26))); return fade(noise(u, 1500, 1.1) * e, .001) * .8
def snap(d=.12): u = tt(d); return fade(noise(u, 2300, 2.6) * np.exp(-u * 62) + .5 * np.sin(pi2 * 1900 * u) * np.exp(-u * 110), .001)
def hat(d=.05): u = tt(d); return fade(highpass(R.standard_normal(len(u)), 7000) * np.exp(-u * (3.2 / d)), .001) * .5
def snare(d=.18): u = tt(d); return fade(np.sin(sweep(170 + 90 * np.exp(-u * 60))) * np.exp(-u * 24) * .7 + highpass(R.standard_normal(len(u)), 1400) * np.exp(-u * 22) * .35, .001)
def boom(f0=120, f1=42, d=.6, k=6.): u = tt(d); x = np.sin(sweep(f1 + (f0 - f1) * np.exp(-u * 22))) * np.exp(-u * k); return fade(x + .25 * noise(u, 900, .8) * np.exp(-u * 60), .002)
# the duck and what it does
def quack(k=0, d=.20, up=0.):   # k: size step (each one deeper and longer; negative = smaller and higher), up: pitch rise
    d = d * (1 + .17 * max(k, 0)); u = tt(d); x = u / d; f0 = 390 * 2 ** (-.40 * k) * (1.12 - .34 * x + .10 * np.sin(np.pi * x) + up * x); ph = sweep(f0); s = 2 ** (-.17 * k); F1 = s * (760 + 900 * np.sin(np.pi * np.minimum(1, x * 1.15)) ** .8); F2 = s * (2300 + 500 * np.sin(np.pi * x)); o = np.zeros(len(u))
    for h in range(1, 46): f = h * f0; g = np.exp(-((f - F1) / (s * 330)) ** 2) + .62 * np.exp(-((f - F2) / (s * 420)) ** 2) + .10 * np.exp(-f / (s * 900)); o += g * np.sin(ph * h + h * .37) * (f < 11000)
    o *= np.minimum(1, u / .010) * np.minimum(1, (d - u) / (.35 * d)) ** 1.3 * (1 + .28 * np.sin(pi2 * (46 + 4 * k) * u)); return o / np.abs(o).max() * .8
def gulp(k=0): d = .30 + .03 * k; u = tt(d); x = u / d; s = 2 ** (-.20 * k); f = s * (430 * np.exp(-x * 3.2) + 95 + 170 * np.exp(-((x - .52) / .13) ** 2)); y = np.sin(sweep(f)) + .35 * np.sin(2 * sweep(f)); env = np.exp(-((x - .16) / .13) ** 2) + .9 * np.exp(-((x - .58) / .16) ** 2); return fade(y * env * .75 + .10 * noise(u, f * 3, 4) * env)
def slurp(d, a, b): u = tt(d); x = u / d; y = noise(u, a * (b / a) ** x, 5) * (x ** 1.3) * (1 + .35 * np.sin(pi2 * 27 * u)); return fade(y * .9, .01, .015)
def slide(d, a, b, wob=.012, fw=24): u = tt(d); x = u / d; return fade(np.sin(sweep(a * (b / a) ** (x ** .8) * (1 + wob * np.sin(pi2 * fw * u)))) * (.4 + .6 * x), .01, .03) * .5
def chomp(k=0): u = tt(.16); return fade(np.sin(sweep(190 * 2 ** (-.15 * k) * np.exp(-u * 24) + 55)) * np.exp(-u * 26) * 1.1 + noise(u, 1700, 1.2) * np.exp(-u * 75) * .8, .001)
def whoosh(d, a, b, q=1.3): u = tt(d); x = u / d; return fade(noise(u, a * (b / a) ** x, q) * np.sin(np.pi * x) ** 1.4, .005, .02)
def fire(d): u = tt(d); fl = 1 + .5 * lowpass(R.standard_normal(len(u)), 18, .7) * 14; x = noise(u, 320, .7) * .9 + noise(u, 1100 * np.clip(fl, .5, 2), .9) * .55 + highpass(R.standard_normal(len(u)), 5200) * .06; return fade(np.tanh(1.4 * x * np.clip(fl, .4, 1.7)) * np.minimum(1, .35 + u / .12), .006, .10)
def steam(d, a, b): u = tt(d); x = u / d; f = a * (b / a) ** x * (1 + .010 * np.sin(pi2 * 31 * u)); return fade((np.sin(sweep(f)) * .5 + .25 * np.sin(sweep(f * 1.51)) + highpass(R.standard_normal(len(u)), 4200) * .22) * (.15 + .85 * x ** 1.6), .02, .015) * .55
def crackle(d, n, lo=2200, hi=7000):   # ice, breaking glass
    o = np.zeros(int((d + .2) * sr))
    for i in range(n): u = tt(R.uniform(.02, .09)); t = d * R.random() ** 1.8; g = np.sin(pi2 * R.uniform(lo, hi) * u) * np.exp(-u * R.uniform(50, 130)) * R.uniform(.2, 1); k = int(t * sr); o[k:k + len(u)] += g
    return o * .5
def squeak(d, a, b): u = tt(d); x = u / d; f = a * (b / a) ** x * (1 + .05 * np.sin(pi2 * (9 + 13 * x) * u)); return fade(np.tanh(2.2 * np.sin(sweep(f)) + .8 * np.sin(2 * sweep(f))) * (.4 + .6 * np.sin(np.pi * x)), .01, .03) * .3
class Mix:
    def __init__(s, dur): s.N = int(round(dur * sr)); s.d = np.zeros((s.N, 2)); s.w = np.zeros((s.N, 2)); s.dur = dur
    def add(s, t, x, g=1., pan=0., rv=0.):
        k = (int(round(t * sr)) + np.arange(len(x))) % s.N; l = np.cos((pan + 1) * np.pi / 4) * 1.414; r = np.sin((pan + 1) * np.pi / 4) * 1.414
        for b, q in ((s.d, 1), (s.w, rv)):
            if q: np.add.at(b[:, 0], k, x * g * l * q); np.add.at(b[:, 1], k, x * g * r * q)
    def gate(s, a, b, f=.02):   # silence between a and b, for a hard stop
        t = np.arange(s.N) / sr; e = np.clip(np.minimum((t - a) / f, (b - t) / f), 0, 1)[:, None]; s.d *= 1 - e; s.w *= 1 - e
    def save(s, path, room=1.7):
        N = s.N; n = int(room * sr); ir = R.standard_normal((n, 2)) * np.exp(-np.arange(n) / sr * 3.6)[:, None]; ir = sosfilt(butter(2, [180, 5200], 'band', fs=sr, output='sos'), ir, axis=0); ir /= np.sqrt((ir ** 2).sum(0))
        W = np.stack([fftconvolve(np.concatenate([s.w[:, c], s.w[:, c]]), ir[:, c])[N:2 * N] for c in (0, 1)], 1); x = s.d + .55 * W
        for sos in (butter(2, 28, 'high', fs=sr, output='sos'), butter(2, 13500, 'low', fs=sr, output='sos')): x = sosfilt(sos, np.concatenate([x, x]), axis=0)[N:]
        bl = int(.02 * sr); p = np.sqrt(np.convolve(np.concatenate([(x ** 2).sum(1)] * 2), np.ones(bl) / bl, 'same')[N // 2:N // 2 + N]); p = np.roll(p, N // 2); x = x * np.minimum(1, (.46 / np.maximum(p, 1e-6)) ** .35)[:, None]
        x = np.tanh(x * .95); x *= .86 / np.abs(x).max(); wavfile.write(path, sr, (x * 32767).astype(np.int16)); s.x = x
        lv = lambda a, b: 20 * np.log10(np.sqrt((x[int(a * sr):int(b * sr)] ** 2).mean()) + 1e-9); print('level per half second', [round(lv(i / 2, i / 2 + .5), 1) for i in range(int(s.dur * 2))])
