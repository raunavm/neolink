"""MPC 80-column optical observations: reading, writing and grouping into tracklets."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field

import erfa
import numpy as np

from . import ephem

_SKIP_NOTE2 = set("SsVvRrXxOo")  # space, roving, radar, deleted, offset lines
# magnitude offsets to V for an average asteroid colour (assumption, 0.1 to 0.2 mag uncertain)
BAND_TO_V = {"V": 0.0, "v": 0.0, "g": -0.35, "r": 0.14, "i": 0.32, "z": 0.26, "y": 0.32, "w": 0.13,
             "R": 0.4, "G": 0.28, "B": -0.8, "I": 0.8, "c": -0.05, "o": 0.33, "C": 0.4, "": -0.0, " ": 0.0}  # fmt: skip


@dataclass(slots=True)
class Tracklet:
    """Detections of one object by one station in one night."""

    name: str
    code: str
    mjd: np.ndarray  # UTC
    ra: np.ndarray  # deg
    dec: np.ndarray  # deg
    mag: np.ndarray  # nan when absent
    band: str = ""
    lines: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.mjd)

    @property
    def date(self) -> str:
        """UT date of the first detection, YYYYMMDD, as the MPC identification format wants it."""
        y, m, d, _ = erfa.jd2cal(2400000.5, float(self.mjd.min()))
        return f"{y:04d}{m:02d}{d:02d}"

    @property
    def night(self) -> int:
        """Local night of the station: MJD of the local noon before the detections."""
        lon = ephem.sites()[self.code][0]
        return int(np.floor(self.mjd.min() + lon / 360 - 0.5))


def count_nights(tracklets: Iterable[Tracklet]) -> int:
    """Nights that count as separate evidence: another local night, and half a day or more after the last one counted."""
    n, last, night = 0, -np.inf, None
    for t in sorted(tracklets, key=lambda x: x.mjd.min()):
        if t.night != night and t.mjd.min() - last >= 0.5:
            n, last, night = n + 1, float(t.mjd.min()), t.night
    return n


def parse_line(line: str) -> tuple | None:
    """(name, code, mjd, ra, dec, mag, band), or None when the line is not a ground-based optical position."""
    s = line.rstrip("\r\n").ljust(80)
    if len(s) != 80 or s[14] in _SKIP_NOTE2:
        return None
    name, code = s[5:12].strip() or s[:5].strip(), s[77:80]
    try:
        y, mo, d = int(s[15:19]), int(s[20:22]), float(s[23:32])
        h = (float(s[32:34]), float(s[35:37]), float(s[38:44]))
        sign = -1.0 if s[44] == "-" else 1.0
        g = (float(s[45:47]), float(s[48:50]), float(s[51:56] or 0))
    except ValueError:
        return None
    try:
        mjd = erfa.cal2jd(y, mo, 1)[1] + d - 1
    except Exception:  # erfa raises its own class for impossible dates
        return None
    mag = float(s[65:70]) if re.fullmatch(r"\s*\d+\.?\d*\s*", s[65:70]) else np.nan
    ra = 15 * (h[0] + h[1] / 60 + h[2] / 3600)
    dec = sign * (g[0] + g[1] / 60 + g[2] / 3600)
    if not (0 <= ra < 360 and -90 <= dec <= 90):
        return None
    return name, code, float(mjd), ra, dec, mag, s[70].strip()


def format_line(name: str, code: str, mjd: float, ra: float, dec: float, mag: float = np.nan, band: str = "") -> str:
    """One 80-column line (positions to 0.001 s and 0.01 arcsec, times to 1e-6 day)."""
    y, m, d, f = erfa.jd2cal(2400000.5, round(float(mjd), 6))
    t = round((ra % 360) / 15 * 3600, 3) % 86400
    a = round(abs(dec) * 3600, 2)
    ra_s = f"{int(t // 3600):02d} {int(t % 3600 // 60):02d} {t % 60:06.3f}"
    de_s = f"{'-' if dec < 0 else '+'}{int(a // 3600):02d} {int(a % 3600 // 60):02d} {a % 60:05.2f}"
    day = f"{d + f:09.6f}"
    mg = f"{mag:5.2f}" if np.isfinite(mag) else "     "
    return f"     {name:<7.7s}  C{y:04d} {m:02d} {day}{ra_s}{de_s}         {mg}{(band or ' ')[0]}      {code}"


def read(lines: Iterable[str]) -> Iterator[Tracklet]:
    """Group lines into tracklets by (name, station, local night). Order of first appearance is kept."""
    groups: dict[tuple, list] = {}
    known = ephem.sites()
    for line in lines:
        p = parse_line(line)
        if p is None or p[1] not in known:
            continue
        lon = known[p[1]][0]
        key = (p[0], p[1], int(np.floor(p[2] + lon / 360 - 0.5)))
        groups.setdefault(key, []).append((p, line.rstrip("\r\n")))
    for (name, code, _), rows in groups.items():
        rows.sort(key=lambda r: r[0][2])
        a = np.array([r[0][2:6] for r in rows], float)
        yield Tracklet(name, code, a[:, 0], a[:, 1], a[:, 2], a[:, 3], rows[0][0][6], [r[1] for r in rows])


def read_file(path) -> list[Tracklet]:
    import gzip

    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "rt", encoding="latin-1") as fh:
        return list(read(fh))
