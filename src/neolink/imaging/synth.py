"""Made-up images with stars, noise, spikes and one moving object: for the demo and the tests."""

from __future__ import annotations

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS

from .exposure import from_plane, tangent_plane


def star_field(ra0: float, dec0: float, size: float, n: int = 400, seed: int = 0) -> np.ndarray:
    """Catalogue rows (ra, dec, mag) in a square of `size` arcsec."""
    g = np.random.default_rng(seed)
    mag = 24 - g.exponential(1.6, n)
    return np.concatenate([from_plane(g.uniform(-size / 2, size / 2, (n, 2)), ra0, dec0), np.clip(mag, 15.5, None)[:, None]], 1)


def image(ra0: float, dec0: float, stars, moving=(), pixels: int = 1000, scale: float = 0.27, fwhm: float = 1.1,
          zero: float = 30.5, sky: float = 900.0, spikes: int = 60, seed: int = 0) -> fits.PrimaryHDU:  # fmt: skip
    """`moving`: rows (ra, dec, mag, trail east, trail north) at the middle of the exposure."""
    g = np.random.default_rng(seed)
    w = WCS(naxis=2)
    w.wcs.crpix, w.wcs.crval, w.wcs.ctype = [pixels / 2 + 0.5] * 2, [ra0, dec0], ["RA---TAN", "DEC--TAN"]
    w.wcs.cdelt = [-scale / 3600, scale / 3600]
    d = np.full((pixels, pixels), sky)
    rows = [(*s, 0.0, 0.0) for s in stars] + [tuple(m) for m in moving]
    s = fwhm / scale / 2.3548
    for ra, dec, mag, te, tn in rows:
        x, y = tangent_plane(ra, dec, ra0, dec0) / scale * [-1, 1] + (pixels - 1) / 2
        lx, ly = -te / scale, tn / scale
        n = int(np.hypot(lx, ly) / 2 + 6 * s) + 1
        x0, x1, y0, y1 = int(x) - n, int(x) + n + 1, int(y) - n, int(y) + n + 1
        if x1 <= 0 or y1 <= 0 or x0 >= pixels or y0 >= pixels:
            continue
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, pixels), min(y1, pixels)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        ts = np.linspace(-0.5, 0.5, max(1, int(np.hypot(lx, ly) * 3) | 1))
        for t in ts:
            r2 = (xx - x - t * lx) ** 2 + (yy - y - t * ly) ** 2
            d[y0:y1, x0:x1] += 10 ** (0.4 * (zero - mag)) * np.exp(-r2 / (2 * s * s)) / (2 * np.pi * s * s * len(ts))
    d = g.poisson(d).astype(np.float32)
    for x, y in g.integers(2, pixels - 2, (spikes, 2)):  # cosmic rays: one or two pixels
        d[y, x : x + g.integers(1, 3)] += g.uniform(300, 4000)
    return fits.PrimaryHDU(d, header=w.to_header())
