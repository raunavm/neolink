"""Compress tracklets to normal points: mean direction, angular rate, observer track and their errors."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

from ..astro import ephem
from ..astro.obs import DEFAULT_SIGMA, STATION_SIGMA, Observations
from ..astro.obs80 import Tracklet

POSITION_FLOOR = 0.15  # arcsec, systematic error of a mean position
RATE_FLOOR = 0.5  # arcsec / day


@dataclass
class NormalPoints:
    """Time-sorted normal points. `source[i]` is the position of point i in the input list."""

    T: np.ndarray
    u: np.ndarray
    east: np.ndarray
    north: np.ndarray
    rate: np.ndarray  # rad/day, on (east, north)
    R: np.ndarray  # heliocentric observer position and velocity
    V: np.ndarray
    sigma_pos: np.ndarray  # rad
    sigma_rate: np.ndarray  # rad/day
    mag: np.ndarray
    source: np.ndarray
    dropped: list[tuple[int, str]] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.T)

    def arrays(self, extra: NormalPoints | None = None) -> tuple:
        """Contiguous arrays in the order the compiled linker expects, with `extra` rows appended."""
        keys = ("T", "u", "east", "north", "rate", "R", "V", "sigma_pos", "sigma_rate")
        parts = [getattr(self, k) for k in keys]
        if extra is not None:
            parts = [np.concatenate([a, getattr(extra, k)]) for a, k in zip(parts, keys, strict=True)]
        return tuple(np.ascontiguousarray(a, float) for a in parts)


def tangent(u) -> tuple[np.ndarray, np.ndarray]:
    c = np.maximum(np.hypot(u[..., 0], u[..., 1]), 1e-9)
    east = np.stack([-u[..., 1] / c, u[..., 0] / c, 0 * c], -1)
    return east, np.cross(u, east)


def normal_points(tracklets: Sequence[Tracklet], sigma: dict[str, float] | None = None) -> NormalPoints:
    """One normal point per tracklet of two or more detections. The rest are listed in `dropped` with the reason."""
    table = {**STATION_SIGMA, **(sigma or {})}
    use, dropped = [], []
    for i, tr in enumerate(tracklets):
        if len(tr) < 2:
            dropped.append((i, "single detection"))
        elif np.ptp(tr.mjd) < 1e-4:
            dropped.append((i, "detections less than 9 s apart"))
        else:
            use.append(i)
    if not use:
        raise ValueError("no tracklet with two or more detections")
    trs = [tracklets[i] for i in use]
    n = np.array([len(t) for t in trs])
    start = np.r_[0, np.cumsum(n)[:-1]]
    owner = np.repeat(np.arange(len(trs)), n)
    mjd, ra, dec = (np.concatenate([getattr(t, k) for t in trs]) for k in ("mjd", "ra", "dec"))
    ra, dec = np.radians(ra), np.radians(dec)
    unit = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1)
    t = ephem.utc_to_tdb(mjd)
    site = np.empty((len(t), 3))
    codes = np.array([x.code for x in trs])[owner]
    for code in np.unique(codes):
        m = codes == code
        site[m] = ephem.observer(code, mjd[m])[0]
    site = site - ephem.sun_state(t)[0]

    def total(x):
        return np.add.reduceat(x, start, axis=0)

    mean_t = total(t - 2400000.5) / n + 2400000.5
    dt = t - mean_t[owner]
    s2 = total(dt * dt)
    u0 = total(unit)
    u0 /= np.linalg.norm(u0, axis=1)[:, None]
    e0, n0 = tangent(u0)
    w = (unit * u0[owner]).sum(1)
    x, y = (unit * e0[owner]).sum(1) / w, (unit * n0[owner]).sum(1) / w
    mx, my, vx, vy = total(x) / n, total(y) / n, total(x * dt) / s2, total(y * dt) / s2
    rss = total((x - mx[owner] - vx[owner] * dt) ** 2 + (y - my[owner] - vy[owner] * dt) ** 2) / ephem.ARCSEC**2
    u1 = u0 + mx[:, None] * e0 + my[:, None] * n0
    u1 /= np.linalg.norm(u1, axis=1)[:, None]
    motion = vx[:, None] * e0 + vy[:, None] * n0
    motion -= (motion * u1).sum(1)[:, None] * u1
    east, north = tangent(u1)
    rate = np.stack([(motion * east).sum(1), (motion * north).sum(1)], -1)
    # error of one detection: the station's value, blended with the tracklet's own scatter
    s0 = np.array([table.get(x.code, DEFAULT_SIGMA) for x in trs])
    s = np.sqrt((4 * s0**2 + rss) / (4 + 2 * (n - 2)))
    mag = np.array([np.nanmedian(x.mag) if np.isfinite(x.mag).any() else np.nan for x in trs])
    o = np.argsort(mean_t, kind="stable")
    return NormalPoints(
        T=mean_t[o], u=u1[o], east=east[o], north=north[o], rate=rate[o],
        R=(total(site) / n[:, None])[o], V=(total(site * dt[:, None]) / s2[:, None])[o],
        sigma_pos=(np.sqrt(s**2 / n + POSITION_FLOOR**2) * ephem.ARCSEC)[o],
        sigma_rate=(np.maximum(np.sqrt(s**2 / s2), RATE_FLOOR) * ephem.ARCSEC)[o],
        mag=mag[o], source=np.array(use)[o], dropped=dropped,
    )  # fmt: skip


def scatter(tracklets: Sequence[Tracklet], minimum: int = 30) -> dict[str, float]:
    """Measured error of one position per axis [arcsec] by station, from the scatter inside its own tracklets.

    Only stations with `minimum` or more tracklets of at least three detections are returned; the rest keep the
    assumed table. Errors common to a whole tracklet do not show up here.
    """
    from scipy.stats import chi2

    per: dict[str, list[tuple[float, int]]] = {}
    for tr in tracklets:
        if len(tr) < 3 or np.ptp(tr.mjd) < 1e-4:
            continue
        ob = Observations.from_tracklets([tr])
        xy = ob.offsets(np.broadcast_to(ob.unit[:1], ob.unit.shape))
        dt = ob.t - ob.t.mean()
        d = xy - xy.mean(0) - dt[:, None] * (xy * dt[:, None]).sum(0) / (dt**2).sum()
        per.setdefault(tr.code, []).append((float((d**2).sum()), 2 * (len(tr) - 2)))
    out = {}
    for code, rows in per.items():
        if len(rows) < minimum:
            continue
        a = np.array(rows)
        out[code] = float(np.sqrt(np.median(a[:, 0] / a[:, 1]) / np.median(chi2.median(a[:, 1]) / a[:, 1])))
    return out
