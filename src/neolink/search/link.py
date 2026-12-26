"""Run the linker on real or null anchors and collect distinct links."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass

import numpy as np

from . import linker, nulls
from .tracklets import NormalPoints


@dataclass(frozen=True)
class LinkOptions:
    gap: float = 15.0  # days between the anchor and any member
    window: float = 0.0  # longest total arc in days; 0 = twice the gap
    min_separation: float = 0.5  # days between nights
    min_arc: float = 3.0  # days
    q_max: float = 1.45  # au, for the starting grid; the fitted q is not cut
    chi2_pair: float = 18.0  # 2 dof
    d2_third: float = 30.0  # 4 dof
    chi2_triple: float = 40.0  # 6 dof
    max_pairs: int = 2000
    max_links: int = 200
    block: int = 256

    def packed(self) -> tuple:
        return (self.gap, self.window or 2 * self.gap, self.min_separation, self.min_arc, self.q_max,
                self.chi2_pair, self.d2_third, self.chi2_triple)  # fmt: skip


@dataclass
class Link:
    members: tuple[int, ...]  # positions in the caller's tracklet list, ordered by time; -1 = the null anchor
    chi2: float
    a: float
    e: float
    q: float
    inc: float
    sigma_q: float
    anchor: int
    params: tuple[float, ...]  # attributable of the anchor: offsets, rates, ln(distance), distance rate
    finds: int = 1  # starting points that gave exactly this link

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class LinkRun:
    links: list[Link]
    anchors: int
    seconds: float
    pairs_tried: int
    capped: int  # anchors that hit a limit; when > 0 the search is incomplete and says so

    @property
    def complete(self) -> bool:
        return self.capped == 0


def run(pts: NormalPoints, opt: LinkOptions | None = None, anchors=None, null: str | None = None, seed: int = 0,
        progress=None) -> LinkRun:  # fmt: skip
    """Search all anchors (default: every tracklet). `null` names a transformation of `nulls.ARMS`: the anchor is
    moved to where no real object goes with it, the rest of the sky stays as it is, and the same code is run."""
    opt = opt or LinkOptions()
    anchors = np.arange(len(pts)) if anchors is None else np.asarray(anchors, np.int64)
    n = len(pts)
    t0, links, pairs, capped = time.perf_counter(), {}, 0, 0
    H = pts.arrays()
    earth = linker.earth_table(pts.T.min() - opt.gap - 2, pts.T.max() + opt.gap + 2)
    for k in range(0, len(anchors), opt.block):
        ids = anchors[k : k + opt.block]
        if null is None:
            h, rows = H, ids
        else:
            h, rows = pts.arrays(nulls.transform(pts, ids, null, seed)), n + np.arange(len(ids))
        out, count, stats = linker.link_block(rows, h, n, opt.packed(), earth, opt.max_pairs, opt.max_links)
        pairs += int(stats[:, 1].sum())
        capped += int(((stats[:, 4] > 0) | (stats[:, 5] > 0)).sum())
        for i, anchor in enumerate(ids):
            for w in out[i, : count[i]]:
                m = [int(x) for x in w[15 : 15 + int(w[0])]]
                m.sort(key=lambda j: h[0][j])
                members = tuple(int(pts.source[j]) if j < n else -1 for j in m)
                key = members if null is None else (int(anchor), *members)
                finds = links[key].finds + 1 if key in links else 1
                if finds > 1:
                    links[key].finds = finds
                if finds == 1 or w[1] < links[key].chi2:
                    links[key] = Link(members, float(w[1]), *(float(x) for x in w[2:7]),
                                      int(pts.source[anchor]), tuple(float(x) for x in w[7:13]), finds)  # fmt: skip
        if progress:
            progress(min(k + opt.block, len(anchors)), len(anchors))
    found = maximal(list(links.values())) if null is None else list(links.values())
    return LinkRun(sorted(found, key=lambda x: x.chi2), len(anchors), time.perf_counter() - t0, pairs, capped)


def maximal(links: list[Link]) -> list[Link]:
    """Drop links whose members are all contained in a longer link."""
    by_member: dict[int, list[frozenset]] = {}
    kept = []
    for x in sorted(links, key=lambda x: (-len(x.members), x.chi2)):
        s = frozenset(x.members)
        if any(s <= big for big in by_member.get(x.members[0], ())):
            continue
        kept.append(x)
        for m in s:
            by_member.setdefault(m, []).append(s)
    return kept
