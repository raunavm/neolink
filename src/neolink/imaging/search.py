"""The image test: which sources could be the predicted object, how often chance does the same, one look."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import product

import numpy as np
from scipy.stats import beta, chi2

from .exposure import Exposure, from_plane, tangent_plane


@dataclass(frozen=True)
class Rule:
    """What counts as a hit. Fixed before any image is opened."""

    need: int = 2  # detections in different exposures
    nights: int = 1  # on at least this many nights
    sn_min: float = 5.0
    dmag: float = 1.0  # largest distance from the predicted brightness
    region: float = 0.001  # share of the predicted probability left outside the search region
    joint: float = 0.001  # smallest chance that one orbit gives these offsets
    place_error: float = 0.15  # arcsec, per detection and axis
    max_limit: float = 0.01  # largest false-hit chance (95 % upper limit) at which a look is allowed
    min_recovery: float = 0.8  # smallest share of planted objects that must be found


@dataclass
class Prediction:
    """Where one orbit puts the object in each exposure. Offsets of the orbit draws keep the images tied together."""

    ra: np.ndarray
    dec: np.ndarray
    trail: np.ndarray  # (images, 2) arcsec moved during the exposure
    mag: np.ndarray  # in the band of each image
    offsets: np.ndarray  # (draws, images, 2) arcsec
    night: np.ndarray

    def __post_init__(self):
        n = self.offsets.shape[0]
        self.cov = np.cov(self.offsets.reshape(n, -1).T).reshape((2 * len(self.ra),) * 2)

    def reach(self, rule: Rule) -> float:
        """Radius [arcsec] that holds the search region in every image."""
        big = max(np.linalg.eigvalsh(self.block([i], rule))[-1] for i in range(len(self.ra)))
        return float(np.sqrt(big * chi2.isf(rule.region, 2)))

    def block(self, images: Sequence[int], rule: Rule) -> np.ndarray:
        k = np.array([2 * i + a for i in images for a in (0, 1)])
        return self.cov[np.ix_(k, k)] + rule.place_error**2 * np.eye(len(k))


def predict(f, exposures: Sequence, h: float, draws: int = 1000) -> Prediction:
    """From a fitted orbit and absolute magnitude. `exposures`: anything with mjd, exptime, band, station."""
    from ..astro import orbit
    from ..astro.obs80 import BAND_TO_V

    rows = []
    for e in exposures:
        r = orbit.ephemeris(f, e.station, e.mjd, draws)[0]
        v = h + float(orbit.phase_law(r["r"], r["delta"], r["phase"]))
        rows.append((r["ra"], r["dec"], [r["rate_east"] * e.exptime / 60, r["rate_north"] * e.exptime / 60],
                     v - BAND_TO_V.get(e.band[:1], 0.0), r["offsets"], np.floor(e.mjd)))  # fmt: skip
    ra, dec, trail, mag, off, night = zip(*rows, strict=True)
    return Prediction(*map(np.array, (ra, dec, trail, mag)), np.stack(off, 1), np.array(night))


def limit95(k: int, n: int) -> float:
    """95 % upper limit on a chance when k of n independent tries gave a hit (Clopper-Pearson)."""
    return float(beta.ppf(0.95, k + 1, n - k)) if n > k else 1.0


class Field:
    """All images of one target. With `blind` the predicted places are cut out before anything is measured."""

    def __init__(self, exposures: Sequence, comparisons: Sequence, stars, pred: Prediction, rule: Rule, blind: bool):
        """`exposures` and `comparisons` are functions blank -> Exposure, so that blanking comes first."""
        self.rule, self.pred, self.stars = rule, pred, np.asarray(stars, float)
        self.radius = pred.reach(rule) + 15.0
        cut = [(a, d, self.radius) for a, d in zip(pred.ra, pred.dec, strict=True)] if blind else []
        self.images: list[Exposure] = [make(cut) for make in exposures]
        self.fixed: list[Exposure] = [make(cut) for make in comparisons]
        for e in (*self.images, *self.fixed):
            e.calibrate(self.stars)
        self.found = [self._moving(i, e.sources(pred.trail[i], rule.sn_min)) for i, e in enumerate(self.images)]

    def _others(self, i: int) -> list[Exposure]:
        """Images that show image i's sky at a time when the object was elsewhere."""
        gone = [e for j, e in enumerate(self.images) if j != i and self._moved(i, j)]
        return [*self.fixed, *gone]

    def _moved(self, i: int, j: int) -> bool:
        d = np.hypot(*tangent_plane(self.pred.ra[j], self.pred.dec[j], self.pred.ra[i], self.pred.dec[i]))
        return bool(d > 3 * max(self.images[i].fwhm, self.images[j].fwhm) + np.hypot(*self.pred.trail[i]))

    def _moving(self, i: int, s: np.ndarray, offset=(0.0, 0.0)) -> np.ndarray:
        """Keep sources with the right brightness that are absent at another time. Rows (x, y, S/N, mag)."""
        s = s[np.abs(s[:, 3] - self.pred.mag[i]) <= self.rule.dmag]
        usable, seen = np.zeros(len(s), int), np.zeros(len(s), int)
        for e in self._others(i):
            f, noise = e.fixed_flux(s[:, 0], s[:, 1])
            same = 10 ** (0.4 * (e.zero - self.images[i].zero)) * s[:, 4]  # this source's flux in that image
            deep = np.isfinite(f) & (same > 5 * noise)
            usable += deep
            seen += deep & (f > 3.5 * noise) & (f > 0.3 * same)
        # a star is there most of the time; a cosmic ray in one of several comparison images is not a star
        s = s[(usable > 0) & (2 * seen < usable)]
        return np.concatenate([tangent_plane(s[:, 0], s[:, 1], self.pred.ra[i], self.pred.dec[i]), s[:, 2:4]], 1)

    def hits(self, place=(0.0, 0.0), found=None) -> list[dict]:
        """Sets of sources around a place (offset from the prediction, arcsec) that one orbit can explain."""
        rule, pred = self.rule, self.pred
        cut = chi2.isf(rule.region, 2)
        near = []
        for i, s in enumerate(self.found if found is None else found):
            r = s[:, :2] - np.asarray(place)
            c2 = np.einsum("ij,jk,ik->i", r, np.linalg.inv(pred.block([i], rule)), r)
            near.append([None, *np.flatnonzero(c2 <= cut)])
        out = []
        if sum(len(x) > 1 for x in near) < rule.need:
            return out
        for pick in product(*near):
            im = [i for i, x in enumerate(pick) if x is not None]
            if len(im) < rule.need or len({pred.night[i] for i in im}) < rule.nights:
                continue
            s = np.array([(self.found if found is None else found)[i][pick[i]] for i in im])
            r = (s[:, :2] - np.asarray(place)).ravel()
            c2 = float(r @ np.linalg.solve(pred.block(im, rule), r))
            p = float(chi2.sf(c2, len(r)))
            if p >= rule.joint:
                out.append(dict(images=[self.images[i].name for i in im], index=im, p_orbit=p, sn=s[:, 2].tolist(),
                                mag=s[:, 3].tolist(), offsets=s[:, :2].tolist()))  # fmt: skip
        return sorted(out, key=lambda x: (-len(x["images"]), -x["p_orbit"]))

    def places(self, most: int = 4000, seed: int = 0) -> np.ndarray:
        """Displaced places that do not overlap each other or the true one, usable in as many images as the true one.

        With fewer images chance would have fewer ways to make a hit, and the measured limit would be too kind.
        """
        rng = np.random.default_rng(seed)
        step = 2 * self.pred.reach(self.rule)
        size = max(max(e.data.shape) * e.scale for e in self.images)
        n = int(size // step) + 1
        g = np.stack(np.meshgrid(np.arange(-n, n + 1), np.arange(-n, n + 1)), -1).reshape(-1, 2) * step
        g = g + rng.uniform(-0.5, 0.5, 2) * step
        g = g[np.hypot(*g.T) > self.radius + step]
        n_true = self._usable().sum(0).max()  # the best case inside the error region, not only its centre
        ok = np.zeros(len(g), int)
        for i, e in enumerate(self.images):
            sky = from_plane(g, self.pred.ra[i], self.pred.dec[i])
            other = np.zeros(len(g), bool)
            for c in self._others(i):
                other |= c.good_at(sky[:, 0], sky[:, 1])
            ok += e.good_at(sky[:, 0], sky[:, 1]) & other
        g = g[ok >= max(self.rule.need, n_true)]
        return g[rng.permutation(len(g))[:most]]

    def _usable(self) -> np.ndarray:
        """For every image and every drawn orbit: does the place fall on good pixels here and in a comparison image?"""
        out = np.zeros((len(self.images), len(self.pred.offsets)), bool)
        for i, e in enumerate(self.images):
            ra, dec = from_plane(self.pred.offsets[:, i], self.pred.ra[i], self.pred.dec[i]).T
            for c in self._others(i):
                out[i] |= c.good_at(ra, dec, before_blanking=True)
            out[i] &= e.good_at(ra, dec, before_blanking=True)
        return out

    def coverage(self) -> float:
        """Share of the predicted probability on usable pixels, clear of catalogue stars, in enough images."""
        ok = self._usable()
        for i, e in enumerate(self.images):
            star = tangent_plane(self.stars[:, 0], self.stars[:, 1], self.pred.ra[i], self.pred.dec[i])
            star = star[(np.hypot(*star.T) < 2 * self.radius + 30) & (self.stars[:, 2] < self.pred.mag[i] + 1)]
            for s in star:
                ok[i] &= np.hypot(*(self.pred.offsets[:, i] - s).T) > e.fwhm
        return float((ok.sum(0) >= self.rule.need).mean())

    def recovery(self, places: np.ndarray, n: int = 200, seed: int = 0) -> tuple[int, int]:
        """Plant objects with the predicted motion and brightness at displaced places and search for them."""
        rng = np.random.default_rng(seed)
        places = places[rng.permutation(len(places))[:n]]
        draw = self.pred.offsets[rng.integers(0, len(self.pred.offsets), len(places))]
        found = []
        for i, e in enumerate(self.images):
            k = e.kernel(self.pred.trail[i])
            data, half = e.data.copy(), k.shape[0] // 2
            xy = places + draw[:, i]
            x, y = e.to_pixel(*from_plane(xy, self.pred.ra[i], self.pred.dec[i]).T)
            flux = 10 ** (0.4 * (e.zero - self.pred.mag[i]))
            for a, b in zip(np.rint(np.nan_to_num(y, nan=-1e6)).astype(int), np.rint(np.nan_to_num(x, nan=-1e6)).astype(int),
                            strict=True):  # fmt: skip
                if half <= a < data.shape[0] - half and half <= b < data.shape[1] - half:
                    data[a - half : a + half + 1, b - half : b + half + 1] += flux * k
            data[e.bad] = 0
            found.append(self._moving(i, e.sources(self.pred.trail[i], self.rule.sn_min, data)))
        got = 0
        for p, d in zip(places, draw, strict=True):
            for h in self.hits(p, found):
                gap = np.array(h["offsets"]) - p - d[h["index"]]
                if np.hypot(*gap.T).max() < 1.0:
                    got += 1
                    break
        return got, len(places)

    def trial(self, seed: int = 0) -> dict:
        """The dress rehearsal: false hits and recovery at displaced places. Nothing is read at the true place."""
        g = self.places(seed=seed)
        false = sum(bool(self.hits(p)) for p in g)
        got, tried = self.recovery(g, seed=seed)
        limit, share, cover = limit95(false, len(g)), got / max(tried, 1), self.coverage()
        why = []
        if limit > self.rule.max_limit:
            why.append(f"false-hit limit {limit:.4f} is above {self.rule.max_limit}")
        if share < self.rule.min_recovery:
            why.append(f"only {share:.0%} of the planted objects were found")
        if cover < self.rule.min_recovery:
            why.append(f"only {cover:.0%} of the predicted places can be searched")
        return dict(places=len(g), false_hits=false, limit95=limit, planted=tried, recovered=got, recovery=share,
                    coverage=cover, search_radius_arcsec=self.pred.reach(self.rule), blanked_radius_arcsec=self.radius,
                    fwhm=[e.fwhm for e in self.images], stars=[e.n_stars for e in (*self.images, *self.fixed)],
                    predicted_mag=self.pred.mag.tolist(), rule=asdict(self.rule), ready=not why, reasons=why)  # fmt: skip

    def look(self) -> dict:
        """The answer at the true place. Call it once."""
        h = self.hits()
        verdict = "found" if h else "empty"
        if (
            len(h) > 1
            and len({tuple(map(tuple, np.round(x["offsets"], 1))) for x in h if len(x["images"]) == len(h[0]["images"])}) > 1
        ):
            verdict = "undecided"  # two different sets of sources are equally good
        for x in h:
            sky = [from_plane(o, self.pred.ra[i], self.pred.dec[i]) for o, i in zip(x["offsets"], x["index"], strict=True)]
            x["radec"] = [[float(a), float(d)] for a, d in sky]
            x["mjd"] = [self.images[i].mjd for i in x["index"]]
        return dict(verdict=verdict, hits=h)
