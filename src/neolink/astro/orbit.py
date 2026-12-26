"""Everything asked of an orbit once the sightings are known: a first orbit, tests, predictions and size."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import chi2 as chi2_dist

from . import engine_a, engine_b, ephem, kepler
from .obs import Observations
from .obs80 import Tracklet

NEO_Q = 1.3


class NoOrbit(ArithmeticError):
    """No bound orbit joins these tracklets."""


def state_from_link(pts, link) -> tuple[np.ndarray, float]:
    """Barycentric state and epoch (JD TDB) from a Link's attributable parameters."""
    from ..search import linker

    k = int(np.flatnonzero(pts.source == link.anchor)[0])
    r, v = np.empty(3), np.empty(3)
    tau = linker.state_of(np.array(link.params), pts.u[k], pts.east[k], pts.north[k], pts.R[k], pts.V[k], r, v)
    epoch = float(pts.T[k] - tau)
    p, w = ephem.sun_state(epoch)
    return np.r_[r + p, v + w], epoch


def first_orbit(tracklets: Sequence[Tracklet], sigma=None) -> tuple[np.ndarray, float]:
    """Starting state for a set of tracklets believed to be one object (any order, three nights or more)."""
    from ..search import link as search
    from ..search.tracklets import normal_points

    pts = normal_points(tracklets, sigma)
    arc = float(np.ptp(pts.T)) + 1
    best = None
    for gap in sorted({min(arc, g) for g in (15.0, 31.0, 62.0, 200.0)}):
        opt = search.LinkOptions(gap=gap, window=arc, min_arc=0.5, q_max=8.0, chi2_pair=200.0, d2_third=1e4,
                                 chi2_triple=1e4)  # fmt: skip
        for x in search.run(pts, opt).links:
            key = (-len(x.members), x.chi2)
            if best is None or key < best[0]:
                best = (key, x)
        if best is not None and len(best[1].members) == len(pts):
            break
    if best is None:
        raise NoOrbit("no bound orbit joins these tracklets")
    return state_from_link(pts, best[1])


def fit(tracklets: Sequence[Tracklet], start=None, engine: str = "A", sigma=None) -> tuple[engine_a.Fit, Observations]:
    """Full n-body fit of all detections. `start` = (barycentric state, epoch) or None."""
    state, epoch = start or first_orbit(tracklets, sigma)
    obs = Observations.from_tracklets(tracklets, sigma)
    return {"A": engine_a.fit, "B": engine_b.fit}[engine.upper()](obs, state, epoch), obs


@dataclass
class Summary:
    a: float
    e: float
    q: float
    inc: float
    sigma: dict[str, float]
    p_neo: float  # share of the allowed orbits with q < 1.3 au
    p_bound: float
    p_fit: float  # chance of a chi2 this large or larger


def summarise(f: engine_a.Fit, n: int = 2000, seed: int = 0) -> Summary:
    s = kepler.shapes(f.heliocentric(f.draws(n, seed)))
    bound = (s[:, 0] > 0) & (s[:, 1] < 1)
    b = s[bound] if bound.any() else s
    return Summary(
        *(float(x) for x in s[0]),
        sigma=dict(zip(("a", "e", "q", "i"), (float(x) for x in b.std(0)), strict=True)),
        p_neo=float((bound & (s[:, 2] < NEO_Q)).mean()),
        p_bound=float(bound.mean()),
        p_fit=float(chi2_dist.sf(f.chi2, f.dof)) if f.dof > 0 else float("nan"),
    )


def leave_one_out(tracklets: Sequence[Tracklet], f: engine_a.Fit, sigma=None) -> list[dict]:
    """Break test: refit without each tracklet, then ask whether the rest predicts it (position and motion).

    One wrong member shows up as a small `p`. `p_neo` says whether the near-Earth orbit needs that member.
    With two nights left the prediction is loose, and `region_arcsec` says how loose.
    """
    out = []
    order = sorted(tracklets, key=lambda t: t.mjd.min())
    for i, tr in enumerate(order):
        rest = order[:i] + order[i + 1 :]
        row = {"left_out": tr.name, "station": tr.code, "date": tr.date}
        try:
            g, _ = fit(rest, (f.state, f.epoch), sigma=sigma)
            for _ in range(3):
                if g.converged:
                    break
                g, _ = fit(rest, (g.state, g.epoch), sigma=sigma)
        except (ArithmeticError, np.linalg.LinAlgError) as err:
            out.append(row | {"p": None, "error": str(err)})
            continue
        _, cov = predicted_offsets(g, Observations.from_tracklets([tr], sigma))
        # chi2 lost by taking the sighting in. For small errors this is the prediction test (offset against the error
        # ellipse); unlike that one it stays right when two nights leave the orbit so loose that the ellipse bends.
        c2 = max(f.chi2 - g.chi2, 0.0)
        s = summarise(g, 500)
        size = float(np.sqrt(np.linalg.eigvalsh(cov[:2, :2]).max()))
        out.append(row | {"chi2": c2, "dof": 2 * len(tr), "p": float(chi2_dist.sf(c2, 2 * len(tr))), "region_arcsec": size,
                          "p_neo": s.p_neo, "converged": g.converged, "chi2_rest": g.chi2, "dof_rest": g.dof})  # fmt: skip
    return out


def predicted_offsets(f: engine_a.Fit, ob: Observations) -> tuple[np.ndarray, np.ndarray]:
    """Observed minus predicted [arcsec], flat (E1, N1, E2, ...), and the covariance of orbit plus measurement."""
    dyn = engine_a.Dynamics(f.epoch, ob.t.min() - 0.2, ob.t.max())
    h = np.sqrt(np.diag(f.cov)) * 0.1
    states = np.concatenate([f.state[None], f.state + np.diag(h), f.state - np.diag(h)])
    off = ob.offsets(dyn.observe(states, ob.t, ob.site)[0])
    jac = ((off[1:7] - off[7:13]) / (2 * h[:, None, None])).reshape(6, -1).T
    noise = np.diag(np.repeat(ob.sigma**2, 2))
    for g in np.unique(ob.group):
        for ax in (0, 1):
            m = np.zeros(2 * len(ob))
            m[2 * np.flatnonzero(ob.group == g) + ax] = ob.common[0]
            noise += np.outer(m, m)
    return -off[0].ravel(), jac @ f.cov @ jac.T + noise


def ephemeris(f: engine_a.Fit, code: str, mjd_utc, n: int = 1000, seed: int = 0) -> list[dict]:
    """Predicted place, motion and error ellipse at the given times, from draws of the orbit."""
    mjd = np.atleast_1d(np.asarray(mjd_utc, float))
    order = np.argsort(mjd)
    t = ephem.utc_to_tdb(mjd)
    site, _ = ephem.observer(code, mjd)
    later, _ = ephem.observer(code, mjd + 0.01)
    dyn = engine_a.Dynamics(f.epoch, t.min() - 0.3, t.max() + 0.1)
    states = f.draws(n, seed)
    u, d = dyn.observe(states, t[order], site[order])
    u2, _ = dyn.observe(states[:1], t[order] + 0.01, later[order])
    sun = ephem.sun_state(t)[0]
    rows: list[dict] = [{}] * len(mjd)
    for j, i in enumerate(order):
        c = u[0, j]
        east = np.array([-c[1], c[0], 0.0]) / np.hypot(c[0], c[1])
        north = np.cross(c, east)
        xy = np.stack([u[:, j] @ east, u[:, j] @ north], -1) / (u[:, j] @ c)[:, None] / ephem.ARCSEC
        mv = np.array([u2[0, j] @ east, u2[0, j] @ north]) / (u2[0, j] @ c) / ephem.ARCSEC / 0.01 / 1440
        w, e = np.linalg.eigh(np.cov(xy.T))
        w = np.sqrt(np.clip(w, 0, None))
        obj = site[i] + d[0, j] * c - sun[i]
        r, delta, rs = np.linalg.norm(obj), d[0, j], np.linalg.norm(site[i] - sun[i])
        phase = np.degrees(np.arccos(np.clip((r * r + delta**2 - rs**2) / (2 * r * delta), -1, 1)))
        rows[i] = dict(
            mjd_utc=float(mjd[i]), station=code, ra=float(np.degrees(np.arctan2(c[1], c[0])) % 360),
            dec=float(np.degrees(np.arcsin(c[2]))), rate_east=float(mv[0]), rate_north=float(mv[1]),
            sigma_major=float(w[1]), sigma_minor=float(w[0]),
            pa_major=float(np.degrees(np.arctan2(e[0, 1], e[1, 1])) % 180), r=float(r), delta=float(delta),
            phase=float(phase), offsets=xy,
        )  # fmt: skip
    return rows


def phase_law(r, delta, phase_deg, g: float = 0.15):
    """V minus H in the H-G system."""
    t = np.tan(np.radians(np.asarray(phase_deg, float)) / 2)
    f = (1 - g) * np.exp(-3.33 * t**0.63) + g * np.exp(-1.87 * t**1.22)
    return 5 * np.log10(np.asarray(r) * delta) - 2.5 * np.log10(f)


def absolute_magnitude(f: engine_a.Fit, tracklets: Sequence[Tracklet]) -> tuple[float, float]:
    """H and its scatter over tracklets, from the reported magnitudes (colour terms assumed)."""
    from .obs80 import BAND_TO_V

    h = []
    for tr in tracklets:
        if not np.isfinite(tr.mag).any():
            continue
        e = ephemeris(f, tr.code, tr.mjd.mean(), n=2)[0]
        v = float(np.nanmedian(tr.mag)) + BAND_TO_V.get(tr.band[:1], 0.0)
        h.append(v - float(phase_law(e["r"], e["delta"], e["phase"])))
    if not h:
        return float("nan"), float("nan")
    return float(np.mean(h)), float(np.std(h))


def size(h: float, sigma_h: float = 0.3, n: int = 200_000, seed: int = 0) -> dict:
    """Diameter [m] from brightness alone, with the near-Earth albedo distribution of Wright et al. (2016)."""
    if not np.isfinite(h):
        return dict(median=None, low=None, high=None, p140=None)
    g = np.random.default_rng(seed)
    dark = g.random(n) < 0.253
    albedo = np.where(dark, g.rayleigh(0.030, n), g.rayleigh(0.168, n))
    d = 1329e3 / np.sqrt(np.clip(albedo, 0.01, 1)) * 10 ** (-(h + sigma_h * g.standard_normal(n)) / 5)
    lo, mid, hi = np.percentile(d, [16, 50, 84])
    return dict(median=float(mid), low=float(lo), high=float(hi), p140=float((d >= 140).mean()))


def compare(a: engine_a.Fit, b: engine_a.Fit, obs: Observations) -> dict:
    """Do two programs agree on the same data? The orbit of b is put into the equations of a.

    `distance_sigma` is the square root of the chi2 it loses there: below 1, the two differ by less than the errors.
    A program that is wrong in a way its own fit can absorb still shows here, while its chi2 looks fine.
    """
    dyn = engine_a.Dynamics(b.epoch, obs.t.min() - 0.2, obs.t.max())
    off = -obs.offsets(dyn.observe(b.state[None], obs.t, obs.site)[0])[0]
    white = obs.whiten(off)
    lost = float(white @ white) - a.chi2
    gap = float(np.abs(a.residuals - off).max())
    dist = float(np.sqrt(max(lost, 0.0)))
    return dict(largest_offset_arcsec=gap, distance_sigma=dist, chi2_a=a.chi2, chi2_b=b.chi2,
                q_a=float(kepler.shape(*np.split(a.heliocentric()[0], 2))[2]),
                q_b=float(kepler.shape(*np.split(b.heliocentric()[0], 2))[2]),
                agree=bool(a.converged and b.converged and gap < 0.1 and dist < 1.0 and abs(a.chi2 - b.chi2) < 1.0))  # fmt: skip
