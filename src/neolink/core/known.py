"""Is a sighting a known asteroid? Asks JPL's small-body identification service around each tracklet."""

from __future__ import annotations

import erfa
import numpy as np

from ..astro.obs80 import Tracklet
from ..imaging.exposure import tangent_plane
from . import net

URL = "https://ssd-api.jpl.nasa.gov/sb_ident.api"


def _hms(ra: float) -> str:
    s = round((ra % 360) / 15 * 3600, 2) % 86400
    return f"{int(s // 3600):02d}-{int(s % 3600 // 60):02d}-{s % 60:05.2f}"


def _dms(dec: float) -> str:
    s = round(abs(dec) * 3600, 1)
    return f"{'M' if dec < 0 else ''}{int(s // 3600):02d}-{int(s % 3600 // 60):02d}-{s % 60:04.1f}"


def _angle(text: str, hours: bool) -> float:
    a = [float(x) for x in text.replace("'", " ").replace('"', " ").replace(":", " ").replace("°", " ").split()]
    v = abs(a[0]) + a[1] / 60 + (a[2] if len(a) > 2 else 0) / 3600
    return (-v if text.strip().startswith("-") else v) * (15 if hours else 1)


def neighbours(tr: Tracklet, half_width: float = 0.1) -> list[dict]:
    """Known objects near the first detection, with their distance and motion relative to the tracklet."""
    i = int(np.argmin(tr.mjd))
    y, m, d, f = erfa.jd2cal(2400000.5, round(float(tr.mjd[i]) * 86400) / 86400)  # to the second, so never 24:00:00
    s = round(f * 86400)
    ra, dec, wide = float(tr.ra[i]), float(tr.dec[i]), half_width / max(0.05, np.cos(np.radians(tr.dec[i])))
    q = {"mpc-code": tr.code, "two-pass": "true", "suppress-first-pass": "true", "mag-required": "false",
         "obs-time": f"{y:04d}-{m:02d}-{d:02d}_{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}",
         "fov-ra-lim": f"{_hms(ra - wide)},{_hms(ra + wide)}",
         "fov-dec-lim": f"{_dms(dec - half_width)},{_dms(dec + half_width)}"}  # fmt: skip
    ans = net.get(URL, q, timeout=300)
    if ans.get("warning") == "no matching records":  # the service's way to say that nothing known is there
        return []
    if "fields_second" not in ans:
        raise net.Offline(f"unexpected answer from the identification service: {str(ans)[:200]}")
    names = [x.lower() for x in ans["fields_second"]]

    def col(*words):
        return next(k for k, x in enumerate(names) if all(w in x for w in words))

    c = dict(name=col("object name"), ra=col("astrometric ra"), dec=col("astrometric dec"), mag=col("magnitude"),
             vra=col("ra rate"), vdec=col("dec rate"))  # fmt: skip
    j = int(np.argmax(tr.mjd))
    hours = (tr.mjd[j] - tr.mjd[i]) * 24
    own = tangent_plane(tr.ra[j], tr.dec[j], tr.ra[i], tr.dec[i]) / hours if hours > 0 else np.zeros(2)
    out = []
    for r in ans.get("data_second_pass") or []:
        ra, dec = _angle(r[c["ra"]], True), _angle(r[c["dec"]], False)
        off = tangent_plane(ra, dec, tr.ra[i], tr.dec[i])
        v = np.array([float(r[c["vra"]]), float(r[c["vdec"]])])
        out.append(dict(name=r[c["name"]].strip(), distance=float(np.hypot(*off)), rate_difference=float(np.hypot(*(v - own))),
                        hours=float(hours), mag=r[c["mag"]]))  # fmt: skip
    return sorted(out, key=lambda x: x["distance"])


def match(tr: Tracklet, near: float = 30.0) -> dict | None:
    """The known object that explains this tracklet, if there is one: close by and moving along."""
    for x in neighbours(tr):
        if x["distance"] <= near and x["rate_difference"] * max(x["hours"], 0.1) <= 2.0:
            return x
    return None
