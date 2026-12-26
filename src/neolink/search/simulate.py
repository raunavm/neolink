"""Synthetic skies with a known answer: used to measure what a search finds and what it invents."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

from ..astro import ephem, kepler
from ..astro.obs80 import Tracklet, format_line, parse_line
from ..astro.orbit import phase_law


@dataclass(frozen=True)
class SkyOptions:
    start: float = 59670.0  # MJD (UTC), near an opposition field at RA 13 h
    nights: int = 30
    neos: int = 25
    main_belt: int = 400
    noise: int = 400  # false tracklets: random place and motion
    field_deg: float = 25.0  # half-width of the surveyed square around opposition
    limit: float = 22.0  # V magnitude
    visit_probability: float = 0.35  # chance that a visible object is recorded on a night
    detections: int = 4
    sigma: float = 0.15  # arcsec per axis
    stations: tuple[str, ...] = ("F51", "F52", "G96")
    seed: int = 1


def _orbits(rng, n: int, kind: str) -> np.ndarray:
    """Heliocentric elements a, e, i, node, peri, M. Simple shapes, not a population model."""
    if kind == "neo":
        q = rng.uniform(0.75, 1.28, n)
        e = rng.uniform(0.15, 0.7, n)
        a = q / (1 - e)
        inc = rng.rayleigh(9.0, n)
    else:
        a = rng.uniform(2.1, 3.3, n)
        e = np.clip(rng.rayleigh(0.1, n), 0, 0.32)
        inc = rng.rayleigh(7.0, n)
    ang = 2 * np.pi * rng.random((3, n))
    return np.stack([a, e, np.radians(inc), *ang], 1)


def _state(el) -> np.ndarray:
    a, e, i, node, peri, m = el
    return kepler.from_elements(
        dict(eccentricity=e, pericenter_distance=a * (1 - e), epoch=0.0, inclination=np.degrees(i),
             lon_asc_node=np.degrees(node), arg_pericenter=np.degrees(peri), pericenter_time=-m / np.sqrt(kepler.MU / a**3))
    )  # fmt: skip


@njit(cache=True)
def _see(state, t0, t, site):
    """Direction, distance and heliocentric distance at times t (two-body, light time)."""
    u, rho, r = np.empty((len(t), 3)), np.empty(len(t)), np.empty(len(t))
    a, b = np.empty(3), np.empty(3)
    for j in range(len(t)):
        tau = 0.0
        for _ in range(3):
            kepler.propagate(state[:3], state[3:], t[j] - t0 - tau, a, b)
            d = a - site[j]
            rho[j] = np.linalg.norm(d)
            tau = rho[j] / ephem.C_AU_DAY
        u[j] = d / rho[j]
        r[j] = np.linalg.norm(a)
    return u, rho, r


def sky(opt: SkyOptions | None = None) -> tuple[list[Tracklet], dict[str, str]]:
    """Tracklets as an 80-column file would give them, and the truth: tracklet name -> object ('' for noise)."""
    opt = opt or SkyOptions()
    rng = np.random.default_rng(opt.seed)
    mid = opt.start + opt.nights / 2
    t_mid = float(ephem.utc_to_tdb(mid))
    earth = ephem.bodies(t_mid)[0]
    anti = earth[ephem.EARTH] - earth[ephem.SUN]
    anti = anti / np.linalg.norm(anti)
    cos_field = np.cos(np.radians(opt.field_deg))
    # one hour of observing around each station's local midnight
    visits = []
    for night in range(opt.nights):
        for code in opt.stations:
            lon = ephem.sites()[code][0]
            midnight = opt.start + night + (-lon / 360) % 1
            m = midnight + np.linspace(-0.02, 0.02, opt.detections) + rng.uniform(-0.1, 0.1)
            t = ephem.utc_to_tdb(m)
            visits.append((night, code, m, t, ephem.observer(code, m)[0] - ephem.sun_state(t)[0]))
    tracklets, truth = [], {}

    def record(name, code, mjd, unit, mag):
        lines = []
        for m, u in zip(mjd, unit, strict=True):
            dec = np.degrees(np.arcsin(u[2])) + rng.normal(0, opt.sigma) / 3600
            ra = np.degrees(np.arctan2(u[1], u[0])) + rng.normal(0, opt.sigma) / 3600 / np.cos(np.radians(dec))
            lines.append(format_line(name, code, m, ra, dec, mag + rng.normal(0, 0.1), "w"))
        p = np.array([parse_line(x)[2:6] for x in lines], float)
        tracklets.append(Tracklet(name, code, *p.T, "w", lines))

    serial = 0
    for kind, wanted in (("neo", opt.neos), ("mba", opt.main_belt)):
        made = tries = 0
        while made < wanted and tries < 400 * wanted + 1000:
            tries += 1
            state = _state(_orbits(rng, 1, kind)[0])
            v = visits[len(visits) // 2]
            u, rho, r = _see(state, t_mid, v[3][:1], v[4][:1])
            if u[0] @ anti < cos_field or not 0.05 < rho[0] < 3:
                continue
            h = rng.uniform(19.0, 23.0) if kind == "neo" else rng.uniform(15.0, 19.0)
            seen = []
            last = -9
            for night, code, m, t, site in visits:
                if night == last or rng.random() > opt.visit_probability / len(opt.stations):
                    continue
                u, rho, r = _see(state, t_mid, t, site)
                rs = np.linalg.norm(site[0])
                ph = np.degrees(np.arccos(np.clip((r[0] ** 2 + rho[0] ** 2 - rs**2) / (2 * r[0] * rho[0]), -1, 1)))
                mag = h + float(phase_law(r[0], rho[0], ph))
                if mag > opt.limit or u[0] @ anti < cos_field:
                    continue
                seen.append((code, m, u, mag))
                last = night
            if kind == "neo" and len(seen) < 3:
                continue
            if not seen:
                continue
            made += 1
            # a leftover file holds what was not linked: ordinary asteroids appear there on one or two nights only
            for code, m, u, mag in seen if kind == "neo" else seen[: 1 + made % 2]:
                serial += 1
                record(f"S{serial:06d}", code, m, u, mag)
                truth[f"S{serial:06d}"] = f"{kind}{made:04d}"
    e, n = np.array([-anti[1], anti[0], 0.0]) / np.hypot(*anti[:2]), None
    n = np.cross(anti, e)
    for _ in range(opt.noise):
        _, code, m, _, _ = visits[rng.integers(len(visits))]
        s = np.tan(np.radians(opt.field_deg))
        x, y = rng.uniform(-s, s, 2) * 0.7
        rate, pa = np.radians(rng.lognormal(np.log(0.3), 0.6)), rng.uniform(0, 2 * np.pi)
        dt = m - m.mean()
        u = anti + (x + rate * np.cos(pa) * dt)[:, None] * e + (y + rate * np.sin(pa) * dt)[:, None] * n
        serial += 1
        record(f"S{serial:06d}", code, m, u / np.linalg.norm(u, axis=1)[:, None], rng.uniform(19, opt.limit))
        truth[f"S{serial:06d}"] = ""
    order = rng.permutation(len(tracklets))  # the file order must not give the answer away
    return [tracklets[i] for i in order], truth


def score(links, tracklets, truth) -> dict:
    """Compare a list of links with the truth of a synthetic sky."""
    members: dict[str, int] = {}
    for tr in tracklets:
        if truth[tr.name].startswith("neo"):
            members[truth[tr.name]] = members.get(truth[tr.name], 0) + 1
    pure, mixed = set(), 0
    for x in links:
        who = {truth[tracklets[i].name] for i in x.members}
        if len(who) == 1 and "" not in who:
            pure |= who
        else:
            mixed += 1
    return dict(objects=len(members), found=len(pure & set(members)), false_links=mixed,
                missed=sorted(set(members) - pure))  # fmt: skip
