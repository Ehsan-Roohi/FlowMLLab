"""The moving picture of the home page: the same particles in two solutions of the same flow, CFD on the left, the neural network on the right.
A dive through a box that is five times deeper than wide, from the moving lid to the floor and back. The end fits to the beginning.
  python draw_video.py still LAYOUT OUT.png SECOND ...      LAYOUT: wide (computer) or tall (phone)
  python draw_video.py part LAYOUT OUT_FOLDER k             part k of 13 (60 pictures each)
Needs paths.npz (trace_paths.py)."""
import io, os, sys, hashlib
import numpy as np
from math import sin, cos, pi, exp, log, sqrt
from functools import lru_cache
from pathlib import Path
from numba import njit
from PIL import Image, ImageDraw, ImageFont
HERE = Path(__file__).resolve().parent; Q = np.load(os.environ.get('PATHS', HERE / 'paths.npz')); PT = (Q['cfd_p'].astype('f8'), Q['pinn_p'].astype('f8')); VL = (Q['cfd_v'].astype('f8'), Q['pinn_v'].astype('f8'))
FPS, LOOP, N, SPACE, GO, TAIL = 30, 780, 936, 312, 2, 60            # pictures, points of a path, distance between two particles on a path, points per picture, length of a trail
PH = np.random.default_rng(11).integers(0, SPACE, PT[0].shape[0]); Y0 = 1 - float(Q['D']); RMS = np.log10(Q['cfd_rms']); YS = Q['ys']
INK, GREY, LINE = (24, 38, 48), (82, 99, 106), (206, 215, 212); BLUE, ORANGE, WINE = (43, 108, 176), (192, 80, 42), (132, 0, 40)
_c = [int(h, 16) for h in ('3b1f6b', '3c54a4', '2a88a8', '3aa27a', 'c7a02c', 'e06a2b', 'b3202c')]; _c = np.array([[v >> 16, v >> 8 & 255, v & 255] for v in _c], float); LUT = np.stack([np.interp(np.linspace(0, 1, 512), np.linspace(0, 1, 7), _c[:, k]) for k in range(3)], 1)   # color of the speed: 10^-9 ... 1 of the speed of the lid
FONTS = Path('C:/Windows/Fonts') if os.name == 'nt' else Path('/mnt/c/Windows/Fonts')
@lru_cache(None)
def font(f, s): return ImageFont.truetype(str(FONTS / dict(reg='segoeui.ttf', mid='seguisb.ttf', bold='segoeuib.ttf', head='georgia.ttf')[f]), s, layout_engine=ImageFont.Layout.BASIC)
clip = lambda x: min(1., max(0., x))
def ease(t, a, b): x = clip((t - a) / (b - a)); return x * x * x * (10 - 15 * x + 6 * x * x)

# ---------------------------------------------------------------- the way of the camera: four stops, then the whole box
EDDY = (.655, -.314, -1.940, -3.547); MOVES = ((2.4, 5.2), (7.0, 10.2), (12.0, 15.2)); OUT, IN = (18.0, 20.6), (23.0, 25.8)
def camera(t, L):
    STOPS = L['stops']; y, e = STOPS[0], EDDY[0]
    for k, (a, b) in enumerate(MOVES): s = ease(t, a, b); y += (STOPS[k + 1] - STOPS[k]) * s; e += (EDDY[k + 1] - EDDY[k]) * s
    w = ease(t, *OUT) - ease(t, *IN); k = L['near']**(1 - w) * L['far']**w; q = (1 / k - 1 / L['near']) / (1 / L['far'] - 1 / L['near'])
    if t > .5 * (OUT[1] + IN[0]): y, e = STOPS[0], EDDY[0]
    return y + (-1.5 - y) * q, k, w, e
class View:
    def __init__(s, az, el, k, cx, cy, y): a, e = np.radians(az), np.radians(el); s.r = np.array([-sin(a), cos(a), 0]); s.v = np.array([cos(e) * cos(a), cos(e) * sin(a), sin(e)]); s.u = np.array([-sin(e) * cos(a), -sin(e) * sin(a), cos(e)]); s.k, s.cx, s.cy, s.y = k, cx, cy, y
    def __call__(s, p):
        q = np.stack([p[..., 0] - .5, p[..., 2] - .5, p[..., 1] - s.y], -1); d = q @ s.v; f = 1 / (1 - d / 9.0); return s.cx + s.k * f * (q @ s.r), s.cy - s.k * f * (q @ s.u), d, f

# ---------------------------------------------------------------- lit tubes: every pixel takes the nearest piece of a trail, so nothing is painted twice
@njit(fastmath=True)
def trail(img, ba, bc, X, Y, R, C, A, box):
    x0, y0, x1, y1 = box; n = len(X); lx, ly = 10**9, 10**9; hx, hy = -1, -1; TX, TY = np.empty(n), np.empty(n)
    for i in range(n): a, b = max(i - 1, 0), min(i + 1, n - 1); dx, dy = X[b] - X[a], Y[b] - Y[a]; l = np.sqrt(dx * dx + dy * dy) + 1e-9; TX[i], TY[i] = dx / l, dy / l
    for i in range(n - 1):
        r = max(R[i], R[i + 1]) + 1.; ax, ay, bx, by = X[i], Y[i], X[i + 1], Y[i + 1]
        u0, u1, v0, v1 = max(x0, int(np.floor(min(ax, bx) - r))), min(x1 - 1, int(np.ceil(max(ax, bx) + r))), max(y0, int(np.floor(min(ay, by) - r))), min(y1 - 1, int(np.ceil(max(ay, by) + r)))
        if u0 > u1 or v0 > v1: continue
        lx, ly, hx, hy = min(lx, u0), min(ly, v0), max(hx, u1), max(hy, v1); dx, dy = bx - ax, by - ay; l2 = dx * dx + dy * dy + 1e-9
        for v in range(v0, v1 + 1):
            for u in range(u0, u1 + 1):
                t = ((u - ax) * dx + (v - ay) * dy) / l2; t = 0. if t < 0 else 1. if t > 1 else t; ex, ey = u - ax - t * dx, v - ay - t * dy; d = np.sqrt(ex * ex + ey * ey); q = R[i] + t * (R[i + 1] - R[i]); c = q - d + .5
                if c <= 0: continue
                a = min(c, 1.) * (A[i] + t * (A[i + 1] - A[i]))
                if a > ba[v, u]:
                    ba[v, u] = a; tx, ty = TX[i] + t * (TX[i + 1] - TX[i]), TY[i] + t * (TY[i + 1] - TY[i]); l = np.sqrt(tx * tx + ty * ty) + 1e-9; w = (ey * tx - ex * ty) / l / max(q, 1.)
                    if i == 0 and t == 0: nx, ny = ex / max(q, 1.), ey / max(q, 1.)
                    else: nx, ny = -w * ty / l, w * tx / l
                    s = .93 - .20 * (.55 * nx + .84 * ny); g = .42 * np.exp(-((nx + .26)**2 + (ny + .40)**2) / .10) * min(1., q / 3.)
                    for m in range(3): z = (C[i, m] + t * (C[i + 1, m] - C[i, m])) * s; bc[v, u, m] = z + (255. - z) * g
    for v in range(ly, hy + 1):
        for u in range(lx, hx + 1):
            a = ba[v, u]
            if a > 0:
                for m in range(3): img[v, u, m] += a * (min(bc[v, u, m], 255.) - img[v, u, m])
                ba[v, u] = 0.
def line(img, S, x0, y0, x1, y1, w, c, a, box, dash=None):
    if dash is None: trail(img, *S, np.array([x0, x1], 'f8'), np.array([y0, y1], 'f8'), np.array([w, w]) / 2, np.array([c, c], 'f8') * 1.06, np.array([a, a], 'f8'), box); return
    l = np.hypot(x1 - x0, y1 - y0); k = 0.
    while k < l: f, g = k / l, min(1., (k + dash) / l); line(img, S, x0 + f * (x1 - x0), y0 + f * (y1 - y0), x0 + g * (x1 - x0), y0 + g * (y1 - y0), w, c, a, box); k += 1.8 * dash
def poly(img, pts, c, a, box):
    x0, y0, x1, y1 = box; k = 2; m = Image.new('L', ((x1 - x0) * k, (y1 - y0) * k)); ImageDraw.Draw(m).polygon([((x - x0) * k, (y - y0) * k) for x, y in pts], fill=255); m = np.asarray(m.resize((x1 - x0, y1 - y0), Image.Resampling.BOX), 'f8')[..., None] / 255 * a; img[y0:y1, x0:x1] += m * (np.array(c, 'f8') - img[y0:y1, x0:x1])

def window(img, S, which, V, box, t, n, thin):
    """One of the two boxes with its particles."""
    P, v = PT[which], VL[which]; u = max(.75, min(1.6, V.k / 300)); P3 = lambda *q: [a[0] for a in V(np.array([q], float))]
    side_x = 0. if V.v[0] > 0 else 1.; side_z = 0. if V.v[1] > 0 else 1.                                                                      # the two far walls
    cut = lambda q: [(float(a), float(b)) for a, b in zip(*V(np.array(q, float))[:2])]
    poly(img, cut([[side_x, Y0, 0], [side_x, Y0, 1], [side_x, 1, 1], [side_x, 1, 0]]), (240, 244, 246), 1., box); poly(img, cut([[0, Y0, side_z], [1, Y0, side_z], [1, 1, side_z], [0, 1, side_z]]), (247, 249, 250), 1., box); poly(img, cut([[0, Y0, 0], [1, Y0, 0], [1, Y0, 1], [0, Y0, 1]]), (226, 232, 236), 1., box)
    for h in range(0, -4, -1): a, b, c = P3(1 - side_x, h, side_z), P3(side_x, h, side_z), P3(side_x, h, 1 - side_z); line(img, S, a[0], a[1], b[0], b[1], 1.3 * u, (205, 214, 219), 1., box); line(img, S, b[0], b[1], c[0], c[1], 1.3 * u, (205, 214, 219), 1., box)
    a, b = P3(side_x, Y0, side_z), P3(side_x, 1, side_z); line(img, S, a[0], a[1], b[0], b[1], 1.6 * u, (176, 188, 195), 1., box)
    for q in ((1 - side_x, side_z), (side_x, 1 - side_z)): a, b, c = P3(q[0], Y0, q[1]), P3(q[0], 1, q[1]), P3(side_x, Y0, side_z); line(img, S, a[0], a[1], c[0], c[1], 1.6 * u, (176, 188, 195), 1., box); line(img, S, a[0], a[1], b[0], b[1], 2.2 * u, INK, .85, box)
    H = (PH[:, None] + SPACE * np.arange(3)[None] + GO * n) % N; J = np.repeat(np.arange(len(P)), 3); H = H.ravel(); hx, hy, hd, _ = V(P[J, H]); m = 80 + V.k * .4
    ok = np.nonzero((hx > box[0] - m) & (hx < box[2] + m) & (hy > box[1] - m) & (hy < box[3] + m))[0]
    for q in ok[np.argsort(hd[ok])]:
        h, j = H[q], J[q]; i = np.arange(h, max(h - TAIL, -1), -2)
        if len(i) < 3: continue
        X, Y, d, f = V(P[j, i]); g = 1 - np.arange(len(i)) / (TAIL / 2); near = np.clip((d + .62) / 1.24, 0, 1); C = LUT[np.clip((v[j, i] + 9) / 9 * 511, 0, 511).astype(int)]; fog = (.52 * (1 - near))[:, None]; C = C * (1 - fog) + 255 * fog
        R = np.maximum(.0112 * V.k * f, thin) * (.22 + .78 * g**.8); R[0] *= 1.18; A = g**.9 * clip(h / 40) * clip((N - 1 - h) / 40); trail(img, *S, X, Y, R, C, A, box)
    top = cut([[0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]]); poly(img, top, WINE, .16, box)
    for z in (.2, .5, .8):
        for k in range(3):
            s = (k / 3 + t / 26 * 6) % 1; a, b = P3(.04 + .76 * s, 1, z), P3(.04 + .76 * s + .17, 1, z); al = sin(pi * s)**.6; line(img, S, a[0], a[1], b[0], b[1], 3.4 * u, WINE, al, box); w = P3(.04 + .76 * s + .11, 1, z - .05), P3(.04 + .76 * s + .11, 1, z + .05); [line(img, S, b[0], b[1], c[0], c[1], 3.4 * u, WINE, al, box) for c in w]
    for a, b in zip(top, top[1:] + top[:1]): line(img, S, a[0], a[1], b[0], b[1], 2.2 * u, INK, .85, box)
    a, b = P3(1 - side_x, Y0, 1 - side_z), P3(1 - side_x, 1, 1 - side_z); line(img, S, a[0], a[1], b[0], b[1], 2.4 * u, INK, .9, box)
    for q in ((1 - side_x, side_z), (side_x, 1 - side_z)): c = P3(q[0], Y0, q[1]); line(img, S, a[0], a[1], c[0], c[1], 2.4 * u, INK, .9, box)

LAY = dict(wide=dict(size=(1920, 840), win=((24, 128, 836, 832), (1084, 128, 1896, 832)), near=430., far=119., stops=(.40, -.46, -1.95, -3.40), lab=((430, 62), (1490, 62)), lab_size=62, sub_size=31, gauge=(960, 150, 66), text=(960, 566), thin=1.5),
           tall=dict(size=(1080, 1240), win=((6, 150, 534, 1044), (546, 150, 1074, 1044)), near=330., far=158., stops=(.02, -.62, -1.95, -2.98), lab=((270, 70), (810, 70)), lab_size=62, sub_size=33, gauge=None, text=(540, 1104), thin=1.7))
def times(v):
    """5, 110, 250,000, 520 million: how many times slower than the lid."""
    k = 10**np.floor(np.log10(v)); r = v / k; r = round(r) if v < 10 else round(r, 1); v = r * k
    return f'{v / 1e6:,.0f} million ×' if v >= 999999 else f'{v:,.0f} ×'
def frame(t, name):
    L = LAY[name]; W, H = L['size']; n = round(t * FPS); t = n / FPS; img = np.full((H, W, 3), 255.); S = np.zeros((H, W)), np.zeros((H, W, 3)); y, k, w, e = camera(t, L); az = -58 + 13 * sin(2 * pi * t / 26)
    for q, b in enumerate(L['win']): window(img, S, q, View(az, 13, k, .5 * (b[0] + b[2]), .5 * (b[1] + b[3]), y), np.array(b), t, n, L['thin'])
    for b in L['win']:
        for m, r in ((np.arange(46), b[1]), (np.arange(46)[::-1], b[3] - 46)): f = np.clip(m / 45, 0, 1)[:, None, None]**1.3; g = 1. if r == b[1] and 1 - y < .5 * (b[3] - b[1]) / k else 0.; f = np.maximum(f, g); q = img[r:r + 46, b[0]:b[2]]; q[:] = 255 + (q - 255) * f
    im = Image.fromarray(np.uint8(np.clip(img + .5, 0, 255))); d = ImageDraw.Draw(im, 'RGBA'); T = lambda x, y, s, f, z, c, a=1., an='ms': a > .01 and d.text((round(x), round(y)), s, font=font(f, z), fill=(*c, round(255 * a)), anchor=an)
    for (x, yy), s, u, c in zip(L['lab'], ('CFD', 'Neural network'), ('computed on 3.1 million cells', 'PINN, trained without CFD data'), (BLUE, ORANGE)): T(x, yy, s, 'bold', L['lab_size'], c); T(x, yy + L['sub_size'] * 1.42, u, 'reg', L['sub_size'], GREY)
    x, yy = L['text']; a = clip(1 - 2.2 * w); v = 10**-np.interp(e, YS, RMS)
    if name == 'wide': T(x, yy, 'The fluid here is', 'reg', 28, GREY, a); T(x, yy + 54, times(v).replace(' million', '').replace(' ×', ''), 'bold', 46, INK, a); T(x, yy + 98, 'million times' if v > 9.99e5 else 'times', 'mid', 31, INK, a); T(x, yy + 136, 'slower than the lid', 'reg', 28, GREY, a); b = clip(2.2 * w - 1.2); [T(x, yy + 20 + 40 * i, s, 'reg', 30, INK if i == 1 else GREY, b) for i, s in enumerate(('A box', 'five times deeper', 'than wide'))]
    else: T(x, yy, times(v).replace(' million ×', ' million times slower than the lid').replace(' ×', ' times slower than the lid'), 'bold', 50, INK, a); T(x, yy + 48, 'moves the fluid at this depth', 'reg', 34, GREY, a); b = clip(2.2 * w - 1.2); T(x, yy + 18, 'A box five times deeper than wide', 'mid', 44, INK, b)
    if L['gauge']:
        x, y0, g = L['gauge']; h = 5 * g; col = LUT[np.clip((np.interp(np.linspace(1, Y0, h), YS, RMS) + 9) / 9 * 511, 0, 511).astype(int)]; im.paste(Image.fromarray(np.uint8(np.repeat((255 - (255 - col) * .72)[:, None], g, 1))), (x - g // 2, y0)); d.rectangle([x - g // 2 - 1, y0 - 1, x + g // 2, y0 + h], outline=(*INK, 230), width=2); d.line([(x - g // 2 - 1, y0 - 2), (x + g // 2, y0 - 2)], fill=(*WINE, 255), width=5)
        half = .5 * (L['win'][0][3] - L['win'][0][1]) / k; a, b = max(-3., (1 - y - half) * g), min(h + 3., (1 - y + half) * g); d.rounded_rectangle([x - g // 2 - 11, round(y0 + a), x + g // 2 + 10, round(y0 + b)], 7, outline=(*INK, 255), width=4)
    return im
if __name__ == '__main__':
    if sys.argv[1] == 'still': [frame(float(s), sys.argv[2]).save(f'{sys.argv[3]}_{float(s):05.2f}.png') for s in sys.argv[4:]]
    else:
        name, out, k = sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]); J = []
        for n in range(60 * k, min(60 * k + 60, LOOP)): b = io.BytesIO(); frame(n / FPS, name).save(b, 'JPEG', quality=97, subsampling=0); J.append(b.getvalue())
        data = b''.join(J); f = out / f'{name}_{k:02d}.mjpeg'
        for _ in range(8):
            f.with_suffix('.tmp').write_bytes(data)
            if f.with_suffix('.tmp').read_bytes() == data: os.replace(f.with_suffix('.tmp'), f); print(f.name, len(J), 'pictures', hashlib.sha256(data).hexdigest()[:12]); break
        else: raise SystemExit('cannot be written')
