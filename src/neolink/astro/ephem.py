"""Time scales, solar-system bodies and observer positions.

Everything comes from ERFA (epv00 for Sun and Earth, moon98, plan94), so no ephemeris file has to be
downloaded. Sun and Earth are good to a few km, which is far below any survey's astrometric error.
All vectors are barycentric, equatorial (ICRS), in au and au/day. Times are JD (TDB) unless named otherwise.
"""

from __future__ import annotations

import csv
from functools import lru_cache
from importlib import resources

import erfa
import numpy as np

GM_SUN = 0.01720209895**2  # au^3 / day^2
C_AU_DAY = 173.1446326846693
AU_KM = 149597870.7
ARCSEC = np.pi / 648000
OBLIQUITY = np.radians(84381.448 / 3600)
_EARTH_MOON = 81.300568

# Sun, Mercury, Venus, Mars, Jupiter, Saturn, Uranus, Neptune, Earth, Moon
_GM_EARTH = GM_SUN / 332946.0487
GM_BODIES = np.array(
    [GM_SUN]
    + [GM_SUN / m for m in (6023600.0, 408523.71, 3098708.0, 1047.3486, 3497.898, 22902.98, 19412.24)]
    + [_GM_EARTH, _GM_EARTH / _EARTH_MOON]
)
EARTH, MOON, SUN = 8, 9, 0


def bodies(jd) -> np.ndarray:
    """Barycentric positions, shape (n, 10, 3), in the order of GM_BODIES."""
    jd = np.atleast_1d(np.asarray(jd, float))
    helio, bary = erfa.epv00(jd, 0.0)
    sun = bary["p"] - helio["p"]
    moon = erfa.moon98(jd, 0.0)["p"]
    out = np.empty((len(jd), 10, 3))
    out[:, SUN] = sun
    for k, planet in enumerate((1, 2, 4, 5, 6, 7, 8), start=1):
        out[:, k] = erfa.plan94(jd, 0.0, planet)["p"] + sun
    out[:, EARTH] = bary["p"]
    out[:, MOON] = bary["p"] + moon
    return out


def sun_state(jd) -> tuple[np.ndarray, np.ndarray]:
    helio, bary = erfa.epv00(np.asarray(jd, float), 0.0)
    return bary["p"] - helio["p"], bary["v"] - helio["v"]


def utc_to_tt(mjd_utc) -> np.ndarray:
    """JD (TT) of a UTC MJD."""
    a, b = erfa.utctai(2400000.5, np.asarray(mjd_utc, float))
    a, b = erfa.taitt(a, b)
    return a + b


def utc_to_tdb(mjd_utc) -> np.ndarray:
    """JD (TDB) of a UTC MJD; the TDB-TT series term is kept, topocentric terms (microseconds) are not."""
    tt = utc_to_tt(mjd_utc)
    g = np.radians(357.53 + 0.98560028 * (tt - 2451545.0))
    return tt + (0.001658 * np.sin(g) + 0.000014 * np.sin(2 * g)) / 86400


@lru_cache(maxsize=1)
def sites() -> dict[str, tuple[float, float, float]]:
    """MPC observatory codes: longitude [deg], rho cos phi', rho sin phi'."""
    with resources.files("neolink.data").joinpath("obscodes.csv").open(encoding="utf-8") as fh:
        return {
            r["code"]: (float(r["longitude_deg"]), float(r["rho_cos_phi"]), float(r["rho_sin_phi"])) for r in csv.DictReader(fh)
        }


def site_vector(code: str) -> np.ndarray:
    """Earth-fixed position of a station in au."""
    try:
        lon, c, s = sites()[code]
    except KeyError:
        raise ValueError(f"observatory code {code!r} has no fixed position (unknown, roving or in space)") from None
    lon = np.radians(lon)
    return np.array([c * np.cos(lon), c * np.sin(lon), s]) * 6378.137 / AU_KM


def observer(code: str, mjd_utc) -> tuple[np.ndarray, np.ndarray]:
    """Barycentric position and velocity of a station. UT1 is taken as UTC (error below 0.4 km)."""
    mjd_utc = np.atleast_1d(np.asarray(mjd_utc, float))
    tt = utc_to_tt(mjd_utc)
    rot = np.swapaxes(erfa.c2t06a(tt, 0.0, 2400000.5, mjd_utc, 0.0, 0.0), -1, -2)
    xyz = site_vector(code)
    omega = 2 * np.pi * 1.00273781191135448  # rad / day
    _, bary = erfa.epv00(tt, 0.0)
    return bary["p"] + rot @ xyz, bary["v"] + rot @ (omega * np.array([-xyz[1], xyz[0], 0.0]))
