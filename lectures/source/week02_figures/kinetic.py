"""Plane Couette flow of a gas from the linearized BGK equation, fully accommodating walls.
c dh/dY = delta (u - h),  u(Y) = pi^-1/2 int h exp(-c^2) dc,  walls u_w = -1/2, +1/2 at Y = 0, 1.
delta = sqrt(pi)/(2 Kn), Kn = lambda/H, lambda = (sqrt(pi)/2) mu sqrt(2RT)/p.  Direct solve of (I-K)u = b."""
import numpy as np
def grid(n, delta):
    # finer near the walls; smallest cell well below a mean free path
    s = np.linspace(-1, 1, n); b = min(4.0, max(1.2, np.log10(delta + 1) * 1.6)); return .5 * (1 + np.tanh(b * s) / np.tanh(b))
def couette_bgk(Kn, n=401, nc=96):
    delta = np.sqrt(np.pi) / (2 * Kn); Y = grid(n, delta)
    x, w = np.polynomial.legendre.leggauss(nc); s = .5 * (x + 1) * 2.45; c = s ** 2; wc = .5 * 2.45 * w * 2 * s * np.exp(-c ** 2) / np.sqrt(np.pi)
    K = np.zeros((n, n)); b = np.zeros(n); fluxK = np.zeros((n, n)); fluxb = np.zeros(n)
    for ck, wk in zip(c, wc):
        for sign in (1, -1):
            order = np.arange(n) if sign > 0 else np.arange(n)[::-1]
            wall = -.5 if sign > 0 else .5
            row = np.zeros(n); amp = 1.0
            K[order[0]] += wk * row; b[order[0]] += wk * amp * wall; fluxb[order[0]] += sign * ck * wk * amp * wall
            for a, z in zip(order[:-1], order[1:]):
                t = delta * abs(Y[z] - Y[a]) / ck; e = np.exp(-t)
                # source u linear in the cell: exact weights
                if t > 1e-4: wz = 1 - (1 - e) / t; wa = (1 - e) / t - e
                else: wz = t / 2 - t * t / 6; wa = t / 2 - t * t / 3
                row = row * e; row[a] += wa; row[z] += wz; amp *= e
                K[z] += wk * row; b[z] += wk * amp * wall
                fluxK[z] += sign * ck * wk * row; fluxb[z] += sign * ck * wk * amp * wall
    u = np.linalg.solve(np.eye(n) - K, b); flux = fluxK @ u + fluxb
    drag = -flux.mean() * 2 * delta          # stress divided by mu U / H
    return Y, u + .5, drag, np.ptp(flux) / abs(flux.mean())
if __name__ == '__main__':
    out = {}
    for Kn in (.01, .02, .03, .05, .1, .2, .3, .5, 1, 2, 3, 5, 10, 30):
        Y, u, drag, sp = couette_bgk(Kn); Y2, u2, d2, _ = couette_bgk(Kn, 201, 64)
        out[f'Y{Kn}'], out[f'u{Kn}'], out[f'd{Kn}'] = Y, u, drag
        print(f'Kn {Kn:6}: drag {drag:.5f} (coarse {d2:.5f}), stress variation {sp:.1e}, wall slip {u[0]:.4f}, slip formula A=Kn: {1/(1+2*Kn):.5f}, with 1.1466: {1/(1+2*1.1466*Kn):.5f}, free molecular {1/(2*Kn):.5f}')
    Y, u, _, _ = couette_bgk(.01, 801, 128); m = abs(Y - .5) < .2; p = np.polyfit(Y[m], u[m], 1)
    print('extrapolated slip length / lambda', p[1] / p[0] / .01, ' expected 1.01619*2/sqrt(pi) =', 1.01619 * 2 / np.sqrt(np.pi))
    # map for the title picture
    lk = np.linspace(-2, 1.5, 71); yy = np.linspace(0, 1, 201); mp = []
    for q in lk: Y, u, _, _ = couette_bgk(10 ** q, 301, 64); mp.append(np.interp(yy, Y, u))
    np.savez('kinetic.npz', lk=lk, yy=yy, mp=np.array(mp).T, **out)
