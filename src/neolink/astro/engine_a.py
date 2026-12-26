"""Orbit engine A: barycentric n-body, fixed-step RK4 in compiled code, Gauss-Newton in Cartesian coordinates.

Forces: Sun (with its first post-Newtonian term), eight planets and the Moon. The step of 0.1 day keeps the
integration error far below 0.01 arcsec for arcs of years unless the object comes within about 0.02 au of Earth.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import ephem
from .kepler import njit
from .obs import Observations

STEP = 0.1
_GM = ephem.GM_BODIES
_C = ephem.C_AU_DAY


@njit
def _acc(x, v, bodies, a):
    a[:] = 0
    for j in range(len(_GM)):
        d0 = bodies[j, 0] - x[0]
        d1 = bodies[j, 1] - x[1]
        d2 = bodies[j, 2] - x[2]
        r2 = d0 * d0 + d1 * d1 + d2 * d2
        s = _GM[j] / (r2 * math.sqrt(r2))
        a[0] += s * d0
        a[1] += s * d1
        a[2] += s * d2
        if j == 0:  # Schwarzschild term, Sun's own velocity neglected
            r = math.sqrt(r2)
            v2 = v[0] ** 2 + v[1] ** 2 + v[2] ** 2
            rv = -(d0 * v[0] + d1 * v[1] + d2 * v[2])
            f = _GM[0] / (_C * _C * r2 * r)
            g = 4 * _GM[0] / r - v2
            a[0] += f * (-g * d0 + 4 * rv * v[0])
            a[1] += f * (-g * d1 + 4 * rv * v[1])
            a[2] += f * (-g * d2 + 4 * rv * v[2])


@njit
def _track(y0, i0, table, out):
    """Integrate both ways from table row i0. The table has two rows per step; out is filled every second row."""
    a1 = np.empty(3)
    a2 = np.empty(3)
    a3 = np.empty(3)
    a4 = np.empty(3)
    x = np.empty(3)
    w = np.empty(3)
    out[i0] = y0
    for sg in (1, -1):
        h = STEP * sg
        i = i0
        while 0 <= i + 2 * sg < len(table):
            p = out[i, :3]
            q = out[i, 3:]
            _acc(p, q, table[i], a1)
            for k in range(3):
                x[k] = p[k] + h / 2 * q[k]
                w[k] = q[k] + h / 2 * a1[k]
            _acc(x, w, table[i + sg], a2)
            for k in range(3):
                x[k] = p[k] + h / 2 * q[k] + h * h / 4 * a1[k]
                w[k] = q[k] + h / 2 * a2[k]
            _acc(x, w, table[i + sg], a3)
            for k in range(3):
                x[k] = p[k] + h * q[k] + h * h / 2 * a2[k]
                w[k] = q[k] + h * a3[k]
            n = i + 2 * sg
            _acc(x, w, table[n], a4)
            for k in range(3):
                out[n, k] = p[k] + h * q[k] + h * h / 6 * (a1[k] + a2[k] + a3[k])
                out[n, 3 + k] = q[k] + h / 6 * (a1[k] + 2 * a2[k] + 2 * a3[k] + a4[k])
            i = n


@njit
def _at(t, t_first, i0, table, track, y):
    """State at time t: third-order step from the nearest integration node."""
    half = STEP / 2
    i = i0 + 2 * int(round((t - t_first - i0 * half) / STEP))
    lo = i0 % 2
    hi = len(table) - 1 - (len(table) - 1 - i0) % 2
    i = max(lo, min(hi, i))
    h = t - (t_first + i * half)
    a = np.empty(3)
    b = np.empty(3)
    p = track[i, :3]
    q = track[i, 3:]
    _acc(p, q, table[i], a)
    j = i + 2 if i + 2 <= hi else i - 2
    _acc(track[j, :3], track[j, 3:], table[j], b)
    dt = STEP if j > i else -STEP
    for k in range(3):
        jerk = (b[k] - a[k]) / dt
        y[k] = p[k] + q[k] * h + 0.5 * a[k] * h * h + jerk * h**3 / 6
        y[3 + k] = q[k] + a[k] * h + 0.5 * jerk * h * h


@njit
def _observe(states, i0, t_first, table, t, obs, units, dist):
    """Astrometric directions of many starting states (m, 6) at all observations."""
    track = np.empty((len(table), 6))
    y = np.empty(6)
    for m in range(len(states)):
        _track(states[m], i0, table, track)
        for j in range(len(t)):
            tau = 0.0
            for _ in range(4):
                _at(t[j] - tau, t_first, i0, table, track, y)
                n = 0.0
                for k in range(3):
                    n += (y[k] - obs[j, k]) ** 2
                n = math.sqrt(n)
                tau = n / _C
            dist[m, j] = n
            for k in range(3):
                units[m, j, k] = (y[k] - obs[j, k]) / n


class Dynamics:
    """Tabulated force field covering a set of times; reused by every evaluation in a fit."""

    def __init__(self, epoch: float, t_min: float, t_max: float):
        half = STEP / 2
        before = 2 * int(np.ceil((epoch - min(t_min, epoch) + 1.0) / STEP))
        after = 2 * int(np.ceil((max(t_max, epoch) - epoch + 1.0) / STEP))
        self.epoch, self.i0, self.t_first = epoch, before, epoch - before * half
        self.table = ephem.bodies(self.t_first + half * np.arange(before + after + 1))

    def observe(self, states, t, obs) -> tuple[np.ndarray, np.ndarray]:
        states = np.atleast_2d(np.ascontiguousarray(states, float))
        units, dist = np.empty((len(states), len(t), 3)), np.empty((len(states), len(t)))
        _observe(states, self.i0, self.t_first, self.table, np.ascontiguousarray(t), np.ascontiguousarray(obs), units, dist)
        return units, dist

    def states(self, state, times) -> np.ndarray:
        """Barycentric states of one orbit at the given times."""
        track, out = np.empty((len(self.table), 6)), np.empty((len(times), 6))
        _track(np.ascontiguousarray(state, float), self.i0, self.table, track)
        for i, t in enumerate(times):
            _at(float(t), self.t_first, self.i0, self.table, track, out[i])
        return out


@dataclass
class Fit:
    """Result of an orbit fit. `state` is barycentric at `epoch` (JD TDB)."""

    epoch: float
    state: np.ndarray
    cov: np.ndarray
    residuals: np.ndarray  # arcsec, (n, 2), observed minus computed, east and north
    chi2: float
    dof: int
    converged: bool
    engine: str = "A"

    @property
    def rms(self) -> float:
        """Total rms in arcsec, as sqrt(mean(dE^2 + dN^2))."""
        return float(np.sqrt((self.residuals**2).sum(1).mean()))

    def heliocentric(self, states=None) -> np.ndarray:
        s = np.atleast_2d(self.state if states is None else states)
        p, v = ephem.sun_state(self.epoch)
        return s - np.r_[p, v]

    def draws(self, n: int, seed: int = 0) -> np.ndarray:
        """States sampled from the linearised covariance; the first one is the best fit."""
        scale = np.sqrt(np.diag(self.cov))
        w, e = np.linalg.eigh(self.cov / np.outer(scale, scale))
        z = np.random.default_rng(seed).standard_normal((n, 6))
        z[0] = 0
        return self.state + (z * np.sqrt(np.clip(w, 0, None))) @ e.T * scale


_FD = np.r_[np.full(3, 1e-7), np.full(3, 1e-9)]


def fit(obs: Observations, state, epoch: float, max_iter: int = 25, tol: float = 1e-6) -> Fit:
    """Damped Gauss-Newton from a barycentric starting state at `epoch`."""
    dyn = Dynamics(epoch, obs.t.min() - 0.2, obs.t.max())
    y = np.array(state, float)
    lam, best, converged = 0.0, None, False
    shifts = np.concatenate([np.zeros((1, 6)), np.diag(_FD), -np.diag(_FD)])
    for _ in range(max_iter):
        res = obs.offsets(dyn.observe(y + shifts, obs.t, obs.site)[0])
        r = -res[0]
        jac = np.moveaxis(res[1:7] - res[7:13], 0, -1) / (2 * _FD)  # (n, 2, 6)
        b = obs.whiten(r)
        a = np.stack([obs.whiten(jac[..., k]) for k in range(6)], 1)
        c2 = float(b @ b)
        if not np.isfinite(c2):
            break
        if best is not None and c2 > best[0] * (1 + 1e-9) + 1e-9:  # step made it worse: damp and retry
            lam = max(10 * lam, 1e-3)
            if lam > 1e8:
                break
            y = best[1] + _step(best[3], best[2], lam)[0]
            continue
        gain = np.inf if best is None else best[0] - c2
        best = (c2, y, b, a, r)
        lam = lam / 10 if lam > 1e-9 else 0.0
        dx, _ = _step(a, b, lam)
        if gain < tol * max(1.0, c2):
            converged = True
            break
        y = y + dx
    if best is None:
        raise ArithmeticError("orbit fit could not be started from this state")
    c2, y, b, a, r = best
    s = np.linalg.norm(a, axis=0)
    n = (a / s).T @ (a / s)
    cov = np.linalg.pinv(n, rcond=1e-15) / np.outer(s, s)
    return Fit(epoch, y, cov, r, c2, 2 * len(obs) - 6, converged)


def _step(a, b, lam):
    s = np.linalg.norm(a, axis=0)
    n = (a / s).T @ (a / s)
    n[np.diag_indices(6)] *= 1 + lam
    dx = np.linalg.lstsq(n, (a / s).T @ b, rcond=1e-15)[0] / s
    return dx, n
