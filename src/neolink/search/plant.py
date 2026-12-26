"""Plant made-up near-Earth asteroids in real data, to measure what share of them the search returns."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ..astro import ephem
from ..astro.obs import DEFAULT_SIGMA, STATION_SIGMA
from ..astro.obs80 import BAND_TO_V, Tracklet, format_line, parse_line
from ..astro.orbit import phase_law
from .simulate import _orbits, _see, _state


def plant(tracklets: Sequence[Tracklet], n: int = 200, seed: int = 0, cell: float | None = None, chance: float = 0.7,
          h: tuple[float, float] = (18.0, 23.0), sigma: dict | None = None, max_tries: int = 60_000):  # fmt: skip
    """Tracklets of `n` objects that would have three or more nights in this data set, and name -> object.

    `cell` = None takes 1.5 times the usual distance between neighbours, between 0.7 and 6 degrees.
    An object is recorded where the same station has a real tracklet within `cell` degrees that night, at the times
    of that tracklet, when it is brighter than what the station reached that night, and then with probability `chance`.
    """
    rng = np.random.default_rng(seed)
    table = {**STATION_SIGMA, **(sigma or {})}
    use = [t for t in tracklets if len(t) >= 3 and np.isfinite(t.mag).any()]
    if not use:
        raise ValueError("planting needs tracklets with three or more detections and magnitudes")
    ra = np.radians([t.ra[0] for t in use])
    dec = np.radians([t.dec[0] for t in use])
    unit = np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1)
    visits: dict[tuple, list[int]] = {}
    for i, t in enumerate(use):
        visits.setdefault((t.code, t.night), []).append(i)
    keys = list(visits)
    deep = np.array([np.percentile([np.nanmedian(use[i].mag) + BAND_TO_V.get(use[i].band[:1], 0) for i in visits[k]], 90)
                     for k in keys])  # fmt: skip
    mjd = np.array([np.mean([use[i].mjd[0] for i in visits[k]]) for k in keys])
    order = np.argsort(mjd)
    keys, deep, mjd = [keys[i] for i in order], deep[order], mjd[order]
    t = ephem.utc_to_tdb(mjd)
    site = np.stack([ephem.observer(k[0], m)[0].reshape(3) for k, m in zip(keys, mjd, strict=True)]) - ephem.sun_state(t)[0]
    t0 = float(t.mean())
    if cell is None:
        near = []
        for ids in visits.values():
            if len(ids) > 1:
                c = unit[ids] @ unit[ids].T
                np.fill_diagonal(c, -1)
                near.append(np.degrees(np.arccos(np.clip(c.max(1), -1, 1))))
        cell = float(np.clip(1.5 * np.median(np.concatenate(near)), 0.7, 6.0)) if near else 6.0
    cos_cell = np.cos(np.radians(cell))
    out, truth, made = [], {}, 0
    for _ in range(max_tries):
        if made == n:
            break
        state = _state(_orbits(rng, 1, "neo")[0])
        hv = rng.uniform(*h)
        u, rho, r = _see(state, t0, t, site)
        rs = np.linalg.norm(site, axis=1)
        ph = np.degrees(np.arccos(np.clip((r**2 + rho**2 - rs**2) / (2 * r * rho), -1, 1)))
        v = hv + phase_law(r, rho, ph)
        seen, nights = [], set()
        for j in np.flatnonzero((v < deep) & (rng.random(len(t)) < chance)):
            ids = visits[keys[j]]
            c = unit[ids] @ u[j]
            b = int(np.argmax(c))
            if c[b] < cos_cell:
                continue
            seen.append((use[ids[b]], v[j]))
            nights.add(keys[j][1])
        if len(nights) < 3 or max(nights) - min(nights) < 3:
            continue
        made += 1
        for host, mag in seen:
            th = ephem.utc_to_tdb(host.mjd)
            s = ephem.observer(host.code, host.mjd)[0] - ephem.sun_state(th)[0]
            uu, _, _ = _see(state, t0, th, s)
            e = table.get(host.code, DEFAULT_SIGMA) / 3600
            de = np.degrees(np.arcsin(uu[:, 2])) + rng.normal(0, e, len(th))
            al = np.degrees(np.arctan2(uu[:, 1], uu[:, 0])) + rng.normal(0, e, len(th)) / np.cos(np.radians(de))
            name = f"@{len(out):06d}"
            lines = [format_line(name, host.code, *x, mag, "V") for x in zip(host.mjd, al, de, strict=True)]
            p = np.array([parse_line(x)[2:6] for x in lines], float)
            out.append(Tracklet(name, host.code, *p.T, "V", lines))
            truth[name] = f"plant{made:04d}"
    return out, truth
