"""Observation arrays ready for a fit: directions, observer positions and an error model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from . import ephem
from .obs80 import Tracklet

# Error of one position per axis [arcsec]. Assumed values in the range published for these stations; surveys not
# listed get DEFAULT_SIGMA. Override with `sigma=` where a run has measured its own (see search.tracklets.scatter).
STATION_SIGMA = {
    "F51": 0.15, "F52": 0.15, "W84": 0.15, "T09": 0.2, "T12": 0.2, "T14": 0.2, "568": 0.2, "I41": 0.25, "X05": 0.15,
    "G96": 0.45, "V06": 0.45, "I52": 0.45, "703": 0.8, "V00": 0.3, "691": 0.5, "291": 0.4, "704": 1.0, "644": 0.5,
    "T05": 0.7, "T08": 0.7, "M22": 0.7, "W68": 0.7, "C51": 0.8,
}  # fmt: skip
DEFAULT_SIGMA = 0.8
COMMON_SIGMA = 0.08  # error shared by all detections of one tracklet (catalogue, timing)


@dataclass
class Observations:
    t: np.ndarray  # JD TDB
    unit: np.ndarray  # observed directions
    site: np.ndarray  # barycentric observer positions
    site_v: np.ndarray
    sigma: np.ndarray  # arcsec per axis
    common: np.ndarray  # arcsec per axis, shared within a tracklet
    group: np.ndarray  # tracklet index
    names: list[str]
    codes: list[str]
    mag_v: np.ndarray

    def __post_init__(self):
        c = np.hypot(self.unit[:, 0], self.unit[:, 1])
        self.east = np.stack([-self.unit[:, 1] / c, self.unit[:, 0] / c, 0 * c], -1)
        self.north = np.cross(self.unit, self.east)
        self._w = np.zeros((len(self.t), len(self.t)))  # block-diagonal whitening matrix
        for g in np.unique(self.group):
            i = np.flatnonzero(self.group == g)
            cov = np.diag(self.sigma[i] ** 2) + np.outer(self.common[i], self.common[i])
            self._w[np.ix_(i, i)] = np.linalg.inv(np.linalg.cholesky(cov))

    def __len__(self) -> int:
        return len(self.t)

    def offsets(self, units) -> np.ndarray:
        """East and north offsets [arcsec] of directions (..., n, 3) from the observed ones."""
        z = (units * self.unit).sum(-1)
        return np.stack([(units * self.east).sum(-1) / z, (units * self.north).sum(-1) / z], -1) / ephem.ARCSEC

    def whiten(self, r) -> np.ndarray:
        """Residuals (n, 2) in units of their error, correlations within a tracklet removed; flat vector."""
        return (self._w @ r).ravel()

    def select(self, mask) -> Observations:
        i = np.flatnonzero(mask)
        return Observations(
            self.t[i], self.unit[i], self.site[i], self.site_v[i], self.sigma[i], self.common[i], self.group[i],
            self.names, self.codes, self.mag_v[i],
        )  # fmt: skip

    @classmethod
    def from_tracklets(cls, tracklets: Sequence[Tracklet], sigma: dict[str, float] | None = None) -> Observations:
        from .obs80 import BAND_TO_V

        table = {**STATION_SIGMA, **(sigma or {})}
        cols = {k: [] for k in "t u p v s g m".split()}
        for g, tr in enumerate(sorted(tracklets, key=lambda x: x.mjd.min())):
            p, v = ephem.observer(tr.code, tr.mjd)
            ra, dec = np.radians(tr.ra), np.radians(tr.dec)
            cols["t"].append(ephem.utc_to_tdb(tr.mjd))
            cols["u"].append(np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)], -1))
            cols["p"].append(p)
            cols["v"].append(v)
            cols["s"].append(np.full(len(tr), table.get(tr.code, DEFAULT_SIGMA)))
            cols["g"].append(np.full(len(tr), g))
            cols["m"].append(tr.mag + BAND_TO_V.get(tr.band[:1], 0.0))
        order = sorted(tracklets, key=lambda x: x.mjd.min())
        c = {k: np.concatenate(v) for k, v in cols.items()}
        return cls(c["t"], c["u"], c["p"], c["v"], c["s"], np.full(len(c["t"]), COMMON_SIGMA), c["g"],
                   [x.name for x in order], [x.code for x in order], c["m"])  # fmt: skip
