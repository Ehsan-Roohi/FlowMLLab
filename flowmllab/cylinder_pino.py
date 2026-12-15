"""Autoregressive Fourier neural operator (FNO) and physics-informed FNO (PINO)
for the Week-7 LBM cylinder wake.

The method follows D. Artemyev, *Autoregressive Physics-informed Neural Operator
for Prediction of Laminar Waves Behind a Cylinder*, Zenodo preprint v1 (2026),
doi:10.5281/zenodo.24987469:

* the operator maps ``H`` past states ``(u, v, p)`` plus static channels
  ``(x/D, y/D, standardized Re, solid mask)`` to the next state;
* the physics term matches the discrete incompressible Navier--Stokes residual
  of the prediction to the residual of the reference state (their eq. 9), with
  the time derivative from a backward differentiation formula (BDF) of order
  1--4 and the spatial derivatives from finite differences;
* training uses pushforward unrolling (Brandstetter et al., ICLR 2022).

Differences from the preprint, all chosen for the FlowMLLab data and recorded in
``results/cylinder_pino/README.md``: ``H = 4`` (the seed length used by the
Week-7 baselines), a smaller network, a residual (increment) output, periodic
treatment of ``y`` because the LBM transverse boundary is periodic, and labels
from the weakly compressible D2Q9--TRT LBM rather than a finite-volume solver,
equal data-loss weights for ``(u, v, p)`` (the preprint uses 1, 5, 1), no
re-levelling of the pressure after each step, one constant ``dt U/D`` for every
case, and checkpoint selection on a held-out validation Reynolds number instead
of rollouts at training velocities.

All quantities use the cylinder diameter ``D`` and inflow speed ``U``: the
stored LBM fields are ``u/U``, ``v/U`` and ``p/(rho0 U^2)``, the grid spacing is
``h = 1/12`` and the kinematic viscosity is ``1/Re``.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
import math
from typing import Sequence

import numpy as np
import torch
from torch import nn

BDF = {
    1: (1.0, -1.0),
    2: (1.5, -2.0, 0.5),
    3: (11.0 / 6.0, -3.0, 1.5, -1.0 / 3.0),
    4: (25.0 / 12.0, -4.0, 3.0, -4.0 / 3.0, 0.25),
}


# --------------------------------------------------------------------------
# Discrete Navier--Stokes residual
# --------------------------------------------------------------------------

def _ddx(f: torch.Tensor, h: float) -> torch.Tensor:
    """Second-order central x-derivative; the two edge columns are invalid."""
    return (torch.roll(f, -1, dims=-1) - torch.roll(f, 1, dims=-1)) / (2.0 * h)


def _ddy(f: torch.Tensor, h: float) -> torch.Tensor:
    """Central y-derivative; exact for the periodic LBM transverse boundary."""
    return (torch.roll(f, -1, dims=-2) - torch.roll(f, 1, dims=-2)) / (2.0 * h)


def _lap(f: torch.Tensor, h: float) -> torch.Tensor:
    return (torch.roll(f, -1, dims=-1) + torch.roll(f, 1, dims=-1)
            + torch.roll(f, -1, dims=-2) + torch.roll(f, 1, dims=-2) - 4.0 * f) / (h * h)


def ns_residual(states: torch.Tensor, reynolds: torch.Tensor, *, dt: float,
                h: float, order: int) -> torch.Tensor:
    """Residual of the nondimensional incompressible Navier--Stokes equations.

    ``states`` has shape ``(B, T, 3, ny, nx)`` ordered oldest to newest with
    ``T >= order + 1``; the residual is evaluated at the newest state.  Returns
    ``(B, 3, ny, nx)``: continuity, x-momentum and y-momentum.
    """
    coefficients = BDF[int(order)]
    if states.shape[1] < len(coefficients):
        raise ValueError("not enough history for the requested BDF order")
    new = states[:, -1]
    u, v, p = new[:, 0], new[:, 1], new[:, 2]
    dudt = sum(c * states[:, -1 - j, :2] for j, c in enumerate(coefficients)) / dt
    nu = (1.0 / reynolds).view(-1, 1, 1)
    ux, uy, vx, vy = _ddx(u, h), _ddy(u, h), _ddx(v, h), _ddy(v, h)
    continuity = ux + vy
    mom_x = dudt[:, 0] + u * ux + v * uy + _ddx(p, h) - nu * _lap(u, h)
    mom_y = dudt[:, 1] + u * vx + v * vy + _ddy(p, h) - nu * _lap(v, h)
    return torch.stack((continuity, mom_x, mom_y), dim=1)


def residual_mask(solid: np.ndarray, *, erode: int = 2, x_margin: int = 3) -> np.ndarray:
    """Fluid points at least ``erode`` cells from the cylinder and away from x edges.

    The erosion excludes the staircase representation of the curved wall (the
    LBM uses interpolated Bouzidi bounce-back on the analytical circle).
    """
    solid = np.asarray(solid, dtype=bool)
    grown = solid.copy()
    for _ in range(int(erode)):
        g = grown.copy()
        for axis in (0, 1):
            g |= np.roll(grown, 1, axis) | np.roll(grown, -1, axis)
        grown = g
    mask = ~grown
    mask[:, :x_margin] = False
    mask[:, -x_margin:] = False
    return mask


# --------------------------------------------------------------------------
# Fourier neural operator
# --------------------------------------------------------------------------

class SpectralConv2d(nn.Module):
    def __init__(self, width: int, modes_y: int, modes_x: int):
        super().__init__()
        self.modes_y, self.modes_x = modes_y, modes_x
        scale = 1.0 / (width * width)
        self.w_pos = nn.Parameter(scale * torch.randn(width, width, modes_y, modes_x, dtype=torch.cfloat))
        self.w_neg = nn.Parameter(scale * torch.randn(width, width, modes_y, modes_x, dtype=torch.cfloat))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, ny, nx = x.shape
        xf = torch.fft.rfft2(x.float(), norm="ortho")
        out = torch.zeros(b, c, ny, nx // 2 + 1, dtype=torch.cfloat, device=x.device)
        my, mx = self.modes_y, self.modes_x
        out[:, :, :my, :mx] = torch.einsum("bixy,ioxy->boxy", xf[:, :, :my, :mx], self.w_pos)
        out[:, :, -my:, :mx] = torch.einsum("bixy,ioxy->boxy", xf[:, :, -my:, :mx], self.w_neg)
        return torch.fft.irfft2(out, s=(ny, nx), norm="ortho")


@dataclass
class FNOConfig:
    history: int = 4
    width: int = 48
    layers: int = 4
    modes_y: int = 16
    modes_x: int = 24
    pad_x: int = 8


class FNO2d(nn.Module):
    """Li et al. (2021) FNO with an increment output masked to the fluid.

    Solid cells carry the last history value unchanged, so a seed with the LBM
    convention (zero velocity and pressure inside the cylinder) keeps it.

    Input: ``(B, 3H + 4, ny, nx)`` normalized history plus static channels.
    Output: normalized next state.  The y direction is periodic (LBM), so only
    x is zero-padded.
    """

    def __init__(self, config: FNOConfig):
        super().__init__()
        self.config = config
        w = config.width
        self.lift = nn.Conv2d(3 * config.history + 4, w, 1)
        self.spectral = nn.ModuleList(SpectralConv2d(w, config.modes_y, config.modes_x)
                                      for _ in range(config.layers))
        self.pointwise = nn.ModuleList(nn.Conv2d(w, w, 1) for _ in range(config.layers))
        self.project = nn.Sequential(nn.Conv2d(w, 2 * w, 1), nn.GELU(), nn.Conv2d(2 * w, 3, 1))
        nn.init.zeros_(self.project[-1].weight)
        nn.init.zeros_(self.project[-1].bias)

    def forward(self, history: torch.Tensor, static: torch.Tensor) -> torch.Tensor:
        """``history``: (B, H, 3, ny, nx) normalized; ``static``: (B, 4, ny, nx)."""
        b, hlen, _, ny, nx = history.shape
        x = torch.cat((history.reshape(b, 3 * hlen, ny, nx), static), dim=1)
        x = self.lift(x)
        x = nn.functional.pad(x, (0, self.config.pad_x))
        for index, (spec, point) in enumerate(zip(self.spectral, self.pointwise)):
            x = spec(x) + point(x)
            if index < len(self.spectral) - 1:
                x = nn.functional.gelu(x)
        x = x[..., :nx]
        fluid = 1.0 - static[:, 3:4]
        return history[:, -1] + self.project(x) * fluid


def parameter_count(model: nn.Module) -> int:
    total = 0
    for p in model.parameters():
        total += p.numel() * (2 if p.is_complex() else 1)
    return int(total)


# --------------------------------------------------------------------------
# Data handling
# --------------------------------------------------------------------------

@dataclass
class Normalizer:
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    re_mean: float
    re_std: float

    def encode(self, s: torch.Tensor) -> torch.Tensor:
        m = torch.tensor(self.mean, device=s.device).view(3, 1, 1)
        d = torch.tensor(self.std, device=s.device).view(3, 1, 1)
        return (s - m) / d

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        m = torch.tensor(self.mean, device=z.device).view(3, 1, 1)
        d = torch.tensor(self.std, device=z.device).view(3, 1, 1)
        return z * d + m

    def as_dict(self) -> dict:
        return asdict(self)


def static_channels(solid: np.ndarray, x: np.ndarray, y: np.ndarray, reynolds: float,
                    norm: Normalizer, diameter: float = 12.0) -> np.ndarray:
    ny, nx = solid.shape
    xx = np.broadcast_to(np.asarray(x, np.float32).reshape(1, -1) / diameter, (ny, nx))
    yy = np.broadcast_to(np.asarray(y, np.float32).reshape(-1, 1) / diameter, (ny, nx))
    xx = (xx - xx.mean()) / xx.std()
    yy = (yy - yy.mean()) / yy.std()
    re = np.full((ny, nx), (reynolds - norm.re_mean) / norm.re_std, np.float32)
    return np.stack((xx, yy, re, solid.astype(np.float32)), 0).astype(np.float32)


@torch.no_grad()
def rollout(model: FNO2d, seed_states: np.ndarray, static: np.ndarray, norm: Normalizer,
            steps: int, device: str = "cpu", batch_static: bool = True) -> np.ndarray:
    """Autonomous rollout from ``seed_states`` (H, 3, ny, nx) physical units.

    Returns ``(steps, 3, ny, nx)`` predicted physical states; no reference data
    enters after the seed.  Solid cells are set to physical zero, the LBM
    convention: the network's mask acts in normalized units, where zero decodes
    to the field mean, and finite-difference vorticity next to the wall reads
    those cells.
    """
    model.eval()
    hist = norm.encode(torch.as_tensor(seed_states, device=device)).unsqueeze(0)
    st = torch.as_tensor(static, device=device).unsqueeze(0)
    fluid = 1.0 - st[0, 3:4]
    out = np.empty((steps,) + seed_states.shape[1:], np.float32)
    for k in range(steps):
        nxt = model(hist, st)
        out[k] = (norm.decode(nxt[0]) * fluid).cpu().numpy()
        hist = torch.cat((hist[:, 1:], nxt.unsqueeze(1)), dim=1)
    return out


def bdf_dt(stride_lbm_steps: int, inflow_velocity: float = 0.05, diameter: float = 12.0) -> float:
    return stride_lbm_steps * inflow_velocity / diameter


def relative_l2(truth: np.ndarray, estimate: np.ndarray, mask: np.ndarray) -> float:
    a = estimate[..., mask] - truth[..., mask]
    return float(np.linalg.norm(a) / max(np.linalg.norm(truth[..., mask]), 1e-30))


def probe_strouhal(signal: np.ndarray, dt_star: float, band: Sequence[float] = (0.08, 0.35),
                   pad: int = 16) -> float:
    """Peak frequency of a Hann-windowed, zero-padded probe spectrum (St = f D/U)."""
    s = np.asarray(signal, float)
    s = (s - s.mean()) * np.hanning(len(s))
    n = pad * len(s)
    power = np.abs(np.fft.rfft(s, n=n)) ** 2
    freq = np.fft.rfftfreq(n, d=dt_star)
    keep = (freq > band[0]) & (freq < band[1])
    if not keep.any() or power[keep].max() <= 0:
        return math.nan
    return float(freq[keep][np.argmax(power[keep])])
