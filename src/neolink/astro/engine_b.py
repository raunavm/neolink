"""Orbit engine B: a second, separately written fit used to check engine A.

It shares with engine A the observations with their error model, the station table and the ERFA planet positions. The rest differs: heliocentric
equations with indirect terms, an adaptive eighth-order integrator (DOP853), observer positions from astropy, the
unknowns (direction, rate, log distance, distance rate at a middle observation) and the least-squares routine.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicHermiteSpline
from scipy.optimize import least_squares

from . import ephem
from .engine_a import Fit
from .obs import Observations

_PERTURBERS = [i for i in range(10) if i != ephem.SUN]


class _Field:
    def __init__(self, t0: float, t1: float):
        n = max(8, int(np.ceil((t1 - t0) / 0.25)) + 1)
        grid = np.linspace(t0, t1, n)
        h = 0.01
        pos, lo, hi = ephem.bodies(grid), ephem.bodies(grid - h), ephem.bodies(grid + h)
        rel, vel = pos - pos[:, :1], (hi - lo) / (2 * h)
        self.planets = CubicHermiteSpline(grid, rel[:, _PERTURBERS], (vel - vel[:, :1])[:, _PERTURBERS])
        self.gm = ephem.GM_BODIES[_PERTURBERS]

    def rhs(self, t, y):
        s = y.reshape(-1, 6)
        x, v = s[:, :3], s[:, 3:]
        p = self.planets(t)
        r2 = (x * x).sum(1)
        r3 = r2 * np.sqrt(r2)
        d = p[None] - x[:, None]
        acc = -ephem.GM_SUN * x / r3[:, None]
        acc += np.einsum("j,ijk->ik", self.gm, d / ((d * d).sum(-1) ** 1.5)[..., None])
        acc -= (self.gm[:, None] * p / ((p * p).sum(-1) ** 1.5)[:, None]).sum(0)
        k = ephem.GM_SUN / (ephem.C_AU_DAY**2 * r3)
        acc += k[:, None] * ((4 * ephem.GM_SUN / np.sqrt(r2) - (v * v).sum(1))[:, None] * x + 4 * (x * v).sum(1)[:, None] * v)
        return np.concatenate([v, acc], 1).ravel()


def _sites(obs: Observations) -> np.ndarray:
    """Heliocentric observer positions, computed by astropy instead of our own rotation."""
    import astropy.units as u
    from astropy.coordinates import EarthLocation
    from astropy.time import Time
    from astropy.utils import iers

    iers.conf.auto_download = False
    iers.conf.auto_max_age = None
    out = np.empty((len(obs), 3))
    earth = ephem.bodies(obs.t)
    codes = np.array(obs.codes)[obs.group]
    for code in np.unique(codes):
        m = codes == code
        t = Time(obs.t[m], format="jd", scale="tdb")
        xyz = ephem.site_vector(str(code)) * u.au
        loc = EarthLocation.from_geocentric(*xyz)
        gcrs = loc.get_gcrs_posvel(t)[0].xyz.to_value(u.au).T
        out[m] = earth[m, ephem.EARTH] - earth[m, ephem.SUN] + gcrs
    return out


def fit(obs: Observations, state, epoch: float) -> Fit:
    """Fit from the same kind of starting state as engine A (barycentric at `epoch`)."""
    site = _sites(obs)
    k = int(np.argmin(abs(obs.t - np.median(obs.t))))
    field = _Field(min(obs.t.min(), epoch) - 1.0, max(obs.t.max(), epoch) + 1.0)
    u0, e0, n0 = obs.unit[k], obs.east[k], obs.north[k]
    sun_p, sun_v = ephem.sun_state(epoch)
    start = np.asarray(state, float) - np.r_[sun_p, sun_v]
    if abs(obs.t[k] - epoch) > 1e-9:
        start = solve_ivp(field.rhs, (epoch, obs.t[k]), start, method="DOP853", rtol=1e-12, atol=1e-14).y[:, -1]
    v_site = obs.site_v[k] - ephem.sun_state(obs.t[k])[1]

    def to_state(p):
        d = u0 + p[0] * e0 + p[1] * n0
        norm = np.linalg.norm(d)
        d = d / norm
        w = p[2] * e0 + p[3] * n0
        w = (w - (w @ d) * d) / norm
        rho = np.exp(p[4])
        return np.r_[site[k] + rho * d, v_site + p[5] * d + rho * w]

    d = start[:3] - site[k]
    rho = np.linalg.norm(d)
    d /= rho
    rel = start[3:] - v_site
    c = d @ u0
    x, y = (d @ e0) / c, (d @ n0) / c
    dd = (rel - (rel @ d) * d) / rho
    rates = [(dd @ e0 - x * (dd @ u0)) / c, (dd @ n0 - y * (dd @ u0)) / c]
    p0 = np.array([x, y, *rates, np.log(rho), rel @ d])
    scale = np.array([1e-6, 1e-6, 1e-6, 1e-6, 1e-3, 1e-5])
    before, after = np.flatnonzero(obs.t < obs.t[k]), np.flatnonzero(obs.t >= obs.t[k])

    def units(params):
        s0 = np.array([to_state(p) for p in params])
        pos = np.empty((len(params), len(obs), 3))
        for idx, end in ((before, obs.t.min() - 0.5), (after, obs.t.max() + 1e-6)):
            if not len(idx):
                continue
            sol = solve_ivp(field.rhs, (obs.t[k], end), s0.ravel(), method="DOP853", rtol=1e-11, atol=1e-13,
                            dense_output=True, max_step=5.0)  # fmt: skip
            if not sol.success:
                raise ArithmeticError(sol.message)
            pos[:, idx] = _retarded(sol.sol, obs.t[idx], site[idx], len(params), s0, obs.t[k])
        return pos

    def flat(params):
        off = obs.offsets(units(params))
        return np.array([obs.whiten(-o) for o in off])

    def jac(p):
        h = scale * 1e-1
        f = flat(np.concatenate([p + np.diag(h), p - np.diag(h)]))
        return ((f[:6] - f[6:]) / (2 * h[:, None])).T

    sol = least_squares(lambda p: flat(p[None])[0], p0, jac, x_scale=scale, method="trf", xtol=1e-12, ftol=1e-10)
    r = -obs.offsets(units(sol.x[None]))[0]
    s = np.linalg.norm(sol.jac, axis=0)
    cov_p = np.linalg.pinv((sol.jac / s).T @ (sol.jac / s), rcond=1e-15) / np.outer(s, s)
    h = scale * 1e-1
    m = np.array([(to_state(sol.x + dh) - to_state(sol.x - dh)) / (2 * dh.sum()) for dh in np.diag(h)]).T
    sp, sv = ephem.sun_state(obs.t[k])
    return Fit(float(obs.t[k]), to_state(sol.x) + np.r_[sp, sv], m @ cov_p @ m.T, r, float(2 * sol.cost),
               2 * len(obs) - 6, bool(sol.success), engine="B")  # fmt: skip


def _retarded(dense, t, site, n, s0, t0):
    """Unit vectors (n, len(t), 3) from the observer to where the object was when the light left it."""
    out = np.empty((n, len(t), 3))
    drift = ephem.sun_state(t)[1]  # the heliocentric frame itself moves while the light travels
    for j, tj in enumerate(t):
        tau = np.zeros(n)
        for _ in range(4):
            y = np.array([_eval(dense, tj - a, i, s0, t0) for i, a in enumerate(tau)])
            d = y - tau[:, None] * drift[j] - site[j]
            rho = np.linalg.norm(d, axis=1)
            tau = rho / ephem.C_AU_DAY
        out[:, j] = d / rho[:, None]
    return out


def _eval(dense, t, i, s0, t0):
    if abs(t - t0) < 0.02:  # the first point of a direction can fall just outside its integration interval
        x, v = s0[i, :3], s0[i, 3:]
        h = t - t0
        return x + v * h - 0.5 * ephem.GM_SUN * x / np.linalg.norm(x) ** 3 * h * h
    return dense(t)[6 * i : 6 * i + 3]
