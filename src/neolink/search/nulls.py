"""Null skies: anchors changed so that they cannot belong to a real object, searched with the unchanged code.

The number of links they give is the number that chance gives. A list of links is only worth following up when the
real sky gives clearly more, and a class of links "at chance level" is a list of leads, not of finds.

Both changes keep the motion that ordinary asteroids share. Turning or reversing the rate would destroy it, and with it the
usual reason for a chance link: such skies look reassuringly empty and are not used.
"""

from __future__ import annotations

import numpy as np

from ..astro.kepler import COS_EPS, SIN_EPS
from .tracklets import NormalPoints, tangent

_TO_ECL = np.array([[1, 0, 0], [0, COS_EPS, SIN_EPS], [0, -SIN_EPS, COS_EPS]])
ARMS = {
    "jitter": "moved by 0.15 to 0.6 degrees, same rate, night and observer",
    "mirror": "position and rate mirrored at the ecliptic",
}


def transform(pts: NormalPoints, ids, arm: str, seed: int = 0) -> NormalPoints:
    ids = np.asarray(ids)
    u = pts.u[ids].copy()
    w = pts.rate[ids, :1] * pts.east[ids] + pts.rate[ids, 1:] * pts.north[ids]
    if arm == "mirror":
        f = _TO_ECL.T @ np.diag([1.0, 1.0, -1.0]) @ _TO_ECL
        u, w = u @ f.T, w @ f.T
    elif arm == "jitter":
        # one random stream per anchor, so the result does not depend on how anchors are split into blocks
        g = np.array([np.random.default_rng([seed, int(i)]).random(2) for i in ids])
        s, f = np.radians(0.15 + 0.45 * g[:, 0]), 2 * np.pi * g[:, 1]
        d = np.cos(f)[:, None] * pts.east[ids] + np.sin(f)[:, None] * pts.north[ids]
        axis = np.cross(u, d)
        c, s = np.cos(s)[:, None], np.sin(s)[:, None]

        def rot(x):
            return x * c + np.cross(axis, x) * s + axis * (axis * x).sum(1)[:, None] * (1 - c)

        u, w = rot(u), rot(w)
    else:
        raise ValueError(f"unknown null arm {arm!r}; choose from {', '.join(ARMS)}")
    east, north = tangent(u)
    return NormalPoints(
        pts.T[ids], u, east, north, np.stack([(w * east).sum(1), (w * north).sum(1)], -1), pts.R[ids], pts.V[ids],
        pts.sigma_pos[ids], pts.sigma_rate[ids], pts.mag[ids], pts.source[ids],
    )  # fmt: skip
