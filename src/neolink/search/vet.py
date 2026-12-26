"""From raw links to tested ones: merge duplicates, refit with full dynamics, break tests, near-Earth share."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..astro import kepler, orbit
from ..astro.obs80 import Tracklet, count_nights
from .link import Link
from .tracklets import NormalPoints


@dataclass(frozen=True)
class VetOptions:
    p_fit: float = 0.001
    p_member: float = 0.001  # each member against the orbit of the others
    near_earth: float = 0.95  # share of allowed orbits with q < 1.3 au, needed for the words "near-Earth"
    min_nights: int = 3


def _groups(links: Sequence[Link]) -> list[list[Link]]:
    """Links that share two or more members describe the same object, or compete for it."""
    parent = list(range(len(links)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen: dict[tuple[int, int], int] = {}
    for i, x in enumerate(links):
        m = sorted(x.members)
        for a in range(len(m)):
            for b in range(a + 1, len(m)):
                j = seen.setdefault((m[a], m[b]), i)
                parent[root(i)] = root(j)
    out: dict[int, list[Link]] = {}
    for i, x in enumerate(links):
        out.setdefault(root(i), []).append(x)
    return list(out.values())


def vet(links: Sequence[Link], tracklets: Sequence[Tracklet], pts: NormalPoints, opt: VetOptions | None = None,
        sigma=None) -> list[dict]:  # fmt: skip
    """One record per object, best first. Rejected ones stay in the list with their reasons."""
    opt = opt or VetOptions()
    rows = []
    for group in _groups(links):
        group = sorted(group, key=lambda x: (-len(x.members), x.chi2))
        start = orbit.state_from_link(pts, group[0])
        members = list(group[0].members)
        best = _try(members, tracklets, start, sigma)
        for extra in sorted({m for x in group for m in x.members} - set(members)):  # grow while the fit stays good
            trial = _try([*members, extra], tracklets, start if best is None else (best.state, best.epoch), sigma)
            if trial is not None and (best is None or _p(trial) >= max(0.01, opt.p_fit)):
                members, best = [*members, extra], trial
        if best is None:
            rows.append(_failed(members, tracklets))
            continue
        rows.append(record(members, tracklets, best, opt, sigma))
    owners: dict[int, int] = {}
    for r in rows:
        for m in r["index"]:
            owners[m] = owners.get(m, 0) + (not r["reasons"])
    for r in rows:
        r["shares_member_with_other"] = any(owners[m] > (not r["reasons"]) for m in r["index"])
    rows.sort(key=lambda r: (len(r["reasons"]), -r.get("nights", 0), -(r.get("p_worst_member") or 0)))
    for i, r in enumerate(rows, 1):
        r["id"] = f"L{i:04d}"
    return rows


def _p(f) -> float:
    from scipy.stats import chi2

    return float(chi2.sf(f.chi2, f.dof))


def _try(members, tracklets, start, sigma):
    try:
        f, _ = orbit.fit([tracklets[i] for i in members], start, sigma=sigma)
    except (ArithmeticError, np.linalg.LinAlgError):
        return None
    bound = kepler.shape(*np.split(f.heliocentric()[0], 2))[0] > 0
    return f if f.converged and bound else None


def _failed(members, tracklets) -> dict:
    trs = [tracklets[i] for i in members]
    return dict(index=[int(i) for i in members], members=[t.name for t in trs], reasons=["no converged bound orbit"])


def record(members, tracklets, f, opt: VetOptions, sigma=None) -> dict:
    """All numbers of one link, and the reasons to reject it (an empty list means it passed)."""
    order = sorted(members, key=lambda i: tracklets[i].mjd.min())
    trs = [tracklets[i] for i in order]
    s = orbit.summarise(f)
    left = orbit.leave_one_out(trs, f, sigma)
    h, dh = orbit.absolute_magnitude(f, trs)
    ps = [x["p"] for x in left if x["p"] is not None]
    nights = count_nights(trs)
    reasons = []
    if nights < opt.min_nights:
        reasons.append(f"fewer than {opt.min_nights} nights")
    if s.p_fit < opt.p_fit:
        reasons.append(f"orbit fit too poor (p {s.p_fit:.1e})")
    if len(ps) < len(left) or min(ps, default=0) < opt.p_member:
        reasons.append("a member is not predicted by the others")
    share_without = min((x.get("p_neo", 0.0) for x in left), default=0.0)
    return dict(
        index=[int(i) for i in order], members=[t.name for t in trs], stations=[t.code for t in trs],
        dates=[t.date for t in trs], nights=nights,
        arc_days=round(float(max(t.mjd.max() for t in trs) - trs[0].mjd.min()), 3),
        a=s.a, e=s.e, q=s.q, inc=s.inc, sigma=s.sigma, chi2=f.chi2, dof=f.dof, p_fit=s.p_fit, rms=f.rms,
        p_neo=s.p_neo, p_neo_worst_without_one=share_without, near_earth=bool(s.p_neo >= opt.near_earth),
        p_worst_member=min(ps, default=None), leave_one_out=left, H=h, H_scatter=dh, size_m=orbit.size(h),
        epoch_jd_tdb=f.epoch, state=f.state.tolist(), cov=f.cov.tolist(), reasons=reasons,
    )  # fmt: skip


def load_fit(row: dict):
    """Rebuild the orbit of a stored record (without residuals)."""
    from ..astro.engine_a import Fit

    return Fit(row["epoch_jd_tdb"], np.array(row["state"]), np.array(row["cov"]), np.zeros((1, 2)), row["chi2"],
               row["dof"], True)  # fmt: skip
