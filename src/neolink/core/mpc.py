"""The Minor Planet Center's published rules for identifications, the file they ask for, and a read-only status check.

This module writes files. It never sends one: a person does that, in a browser, under their own name.
Rules read on 2026-12-21 from docs.minorplanetcenter.net (identifications: acceptance criteria, submission format).
"""

from __future__ import annotations

from collections.abc import Sequence

from ..astro import kepler
from ..astro.obs80 import Tracklet
from . import net

APPARITION_GAP = 237.0  # days


def acceptance(tracklets: Sequence[Tracklet], rms: float | None = None, sigma: dict | None = None, e: float | None = None,
               converged: bool | None = None) -> dict:  # fmt: skip
    """PASS (not refused by the published rules), REJECT, or NEEDS_FIT when numbers are missing."""
    if not tracklets:
        raise ValueError("no tracklets")
    trs = sorted(tracklets, key=lambda t: t.mjd.min())
    first: dict[int, float] = {}
    for t in trs:
        first.setdefault(t.night, float(t.mjd.min()))
    nights = sorted(first.values())
    arc = max(float(t.mjd.max()) for t in trs) - float(trs[0].mjd.min())
    seasons = [1]
    for a, b in zip(nights, nights[1:], strict=False):
        if b - a > APPARITION_GAP:
            seasons.append(1)
        else:
            seasons[-1] += 1
    why, n = [], len(nights)
    if n < 3:
        why.append("fewer than 3 nights")
    if arc < 3.0:
        why.append("arc shorter than 3 days")
    if n == 3 and arc > 15.0:
        why.append("3 nights over more than 15 days")
    if len(trs[0]) == 1 and len(max(trs, key=lambda t: t.mjd.max())) == 1:
        why.append("starts and ends with a single detection")
    s = sorted(seasons, reverse=True)
    if len(s) == 2 and (s[0] < 3 or s[1] < 2):
        why.append("2 oppositions need 3 and 2 nights")
    if len(s) in (3, 4) and s[0] < 3:
        why.append(f"{len(s)} oppositions need 3 nights in one of them")
    if len(s) >= 5 and s[0] < 3 and s[1] < 2:
        why.append("5 oppositions need 3 nights in one or 2 nights in two of them")
    if converged is False:
        why.append("the orbit fit did not converge")
    missing = converged is None
    if (n == 3 and arc < 15.0) or (n > 3 and arc < 10.0):
        good = None
        if sigma is not None and e is not None:
            good = sigma["a"] < 0.05 and sigma["q"] < 0.05 and sigma["i"] < 0.5 and sigma["e"] < 0.05 and e < 0.5
        if rms is None:
            missing |= good is not True
        elif rms > 0.25:
            missing |= good is None
            if good is False:
                why.append("rms above 0.25 arcsec and a loose orbit")
    return dict(status="REJECT" if why else "NEEDS_FIT" if missing else "PASS", reasons=why, nights=n,
                arc_days=round(arc, 4), nights_per_opposition=seasons)  # fmt: skip


def identification(links: Sequence[dict], name: str, email: str, comment: str = "") -> dict:
    """The JSON document. links: dicts with tracklets, designations (packed) and fit (a Fit or None)."""
    for text in (name, comment):
        if not text.isascii() or any(c in text for c in "{}[]"):
            raise ValueError("the MPC does not take accents or the characters { } [ ] in the header")
    body = {}
    for i, x in enumerate(links):
        row: dict = {}
        if x.get("designations"):
            row["designations"] = list(x["designations"])
        if x.get("tracklets"):
            row["trksubs"] = [[t.name, t.date, t.code] for t in sorted(x["tracklets"], key=lambda t: t.mjd.min())]
        if len(row.get("trksubs", [])) + len(row.get("designations", [])) < 2:
            raise ValueError("a link needs two or more parts")
        if x.get("fit") is not None:
            row["orbit"] = elements(x["fit"])
        body[f"link_{i}"] = row
    return {"header": {"name": name, "email": email, "comment": comment}, "links": body}


def elements(f) -> dict:
    """Elements in the MPC's field names, for the epoch of the fit."""
    el = kepler.to_elements(f.heliocentric()[0], f.epoch)
    keys = ("arg_pericenter", "eccentricity", "epoch", "inclination", "lon_asc_node", "pericenter_distance",
            "pericenter_time")  # fmt: skip
    return {k: round(float(el[k]), 8) for k in keys}


def status(lines: Sequence[str]) -> dict[str, list[str]]:
    """What the MPC says about published sighting lines now ("where are my observations"). Reads only."""
    ans = net.get("https://data.minorplanetcenter.net/api/wamo", body=[x.rstrip("\n") for x in lines], max_age_h=1)
    out: dict[str, list[str]] = {}
    for x in ans.get("found") or []:
        for line, hits in x.items():
            names = {h.get("iau_desig") for h in hits} - {None, "", "None"}
            out.setdefault(", ".join(sorted(names)) or "no designation yet", []).append(line)
    for kind in ("not_found", "malformed"):
        if ans.get(kind):
            out[kind.replace("_", " ")] = [str(x) for x in ans[kind]]
    return out
