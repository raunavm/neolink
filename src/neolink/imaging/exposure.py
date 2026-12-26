"""One archive image: background, star width, brightness scale, and a list of trailed sources."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from astropy.io import fits
from astropy.wcs import WCS
from scipy import ndimage, signal


def tangent_plane(ra, dec, ra0: float, dec0: float) -> np.ndarray:
    """Offsets east and north [arcsec] of points close to (ra0, dec0) [deg]."""
    ra, dec, d0 = np.radians(ra), np.radians(dec), np.radians(dec0)
    da = ra - np.radians(ra0)
    den = np.sin(d0) * np.sin(dec) + np.cos(d0) * np.cos(dec) * np.cos(da)
    x = np.cos(dec) * np.sin(da) / den
    y = (np.cos(d0) * np.sin(dec) - np.sin(d0) * np.cos(dec) * np.cos(da)) / den
    return np.stack([x, y], -1) * 206264.80624709636


def from_plane(xy, ra0: float, dec0: float) -> np.ndarray:
    """Inverse of `tangent_plane`: (ra, dec) [deg]."""
    x, y = np.moveaxis(np.asarray(xy, float), -1, 0) / 206264.80624709636
    d0 = np.radians(dec0)
    den = np.cos(d0) - y * np.sin(d0)
    ra = np.radians(ra0) + np.arctan2(x, den)
    dec = np.arctan2(np.sin(d0) + y * np.cos(d0), np.hypot(x, den))
    return np.stack([np.degrees(ra) % 360, np.degrees(dec)], -1)


def background(data: np.ndarray, bad: np.ndarray, block: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Sky level and noise from clipped blocks, interpolated to every pixel."""
    ny, nx = (max(1, s // block) for s in data.shape)
    ys, xs = (np.linspace(0, s, n + 1).astype(int) for s, n in zip(data.shape, (ny, nx), strict=True))
    level, noise = np.full((ny, nx), np.nan), np.full((ny, nx), np.nan)
    for j in range(ny):
        for i in range(nx):
            box = np.s_[ys[j] : ys[j + 1], xs[i] : xs[i + 1]]
            v = data[box][~bad[box]]
            if v.size < 200:
                continue
            for _ in range(5):
                m = np.median(v)
                v = v[np.abs(v - m) <= 3 * 1.4826 * np.median(np.abs(v - m)) + 1e-9]
            level[j, i], noise[j, i] = np.median(v), v.std() * 1.013
    if np.isnan(level).all():
        raise ValueError("the image has no usable sky")
    grid = np.meshgrid(*((np.arange(s) + 0.5) / s * n - 0.5 for s, n in zip(data.shape, (ny, nx), strict=True)),
                       indexing="ij")  # fmt: skip
    out = []
    for a in (level, noise):
        a = np.where(np.isnan(a), np.nanmedian(a), a)
        out.append(ndimage.map_coordinates(ndimage.median_filter(a, 3, mode="nearest"), grid, order=1, mode="nearest"))
    return out[0], out[1]


@dataclass
class Exposure:
    """An image on the sky. `blank` = [(ra, dec, radius arcsec)] is removed before anything is measured."""

    name: str
    data: np.ndarray
    wcs: WCS
    mjd: float  # UTC, middle of the exposure
    exptime: float
    band: str = "r"
    station: str = "500"
    bad: np.ndarray | None = None
    blank: list = field(default_factory=list)

    def __post_init__(self):
        self.data = np.asarray(self.data, float)
        bad = ~np.isfinite(self.data)
        if self.bad is not None:
            if self.bad.shape != self.data.shape:
                raise ValueError(f"{self.name}: mask and image differ in size")
            bad |= np.asarray(self.bad, bool)
        self.scale = float(np.sqrt(abs(np.linalg.det(self.wcs.pixel_scale_matrix)))) * 3600
        self.shift = np.zeros(2)  # catalogue minus image, arcsec
        self.usable = ~bad  # before blanking: geometry only, safe to report
        for ra, dec, radius in self.blank:
            x, y = self.to_pixel(ra, dec)
            r = radius / self.scale + 1
            y0, y1 = (int(np.clip(v, 0, self.data.shape[0])) for v in (y - r, y + r + 2))
            x0, x1 = (int(np.clip(v, 0, self.data.shape[1])) for v in (x - r, x + r + 2))
            yy, xx = np.mgrid[y0:y1, x0:x1]
            bad[y0:y1, x0:x1] |= (xx - x) ** 2 + (yy - y) ** 2 < r * r
        self.bad = bad
        self.data = np.where(bad, np.median(self.data[~bad]) if (~bad).any() else 0.0, self.data)
        level, self.noise = background(self.data, bad)
        self.data = np.where(bad, 0.0, self.data - level)
        self.fwhm = self._star_width()
        self.zero = np.nan
        self.n_stars = 0

    @classmethod
    def open(cls, cfg: dict, blank=()) -> Exposure:
        """From a FITS file. cfg: name, file, ext, mjd, exptime, band, station, and optionally mask, mask_ext,
        mask_ok (mask values that are fine; default only 0)."""
        with fits.open(cfg["file"]) as h:
            hdu = h[cfg.get("ext", 0)]
            data, wcs = np.array(hdu.data, float), WCS(hdu.header)
        bad = None
        if cfg.get("mask"):
            with fits.open(cfg["mask"]) as h:
                bad = ~np.isin(h[cfg.get("mask_ext", cfg.get("ext", 0))].data, cfg.get("mask_ok", [0]))
        return cls(cfg["name"], data, wcs, float(cfg["mjd"]), float(cfg["exptime"]), cfg.get("band", "r"),
                   cfg.get("station", "500"), bad, list(blank))  # fmt: skip

    # --- coordinates -------------------------------------------------------------------------------------------
    def to_pixel(self, ra, dec) -> tuple[np.ndarray, np.ndarray]:
        dec = np.asarray(dec, float)
        ra = np.asarray(ra, float) - self.shift[0] / 3600 / np.cos(np.radians(dec))
        return self.wcs.all_world2pix(ra, dec - self.shift[1] / 3600, 0, quiet=True)

    def to_sky(self, x, y) -> tuple[np.ndarray, np.ndarray]:
        ra, dec = self.wcs.all_pix2world(x, y, 0)
        return ra + self.shift[0] / 3600 / np.cos(np.radians(dec)), dec + self.shift[1] / 3600

    def good_at(self, ra, dec, margin: float = 2.0, before_blanking: bool = False) -> np.ndarray:
        """Is the pixel, with `margin` arcsec around it, inside the image and not masked?"""
        key = "_ok_raw" if before_blanking else "_ok"
        if not hasattr(self, key):
            ok = self.usable if before_blanking else ~self.bad
            n = 2 * int(np.ceil(margin / self.scale)) + 1
            setattr(self, key, ndimage.minimum_filter(ok.astype(np.uint8), n, mode="constant", cval=0) > 0)
        return self._look_up(getattr(self, key), ra, dec, False)

    def _look_up(self, image, ra, dec, outside):
        x, y = self.to_pixel(ra, dec)
        x, y = (np.nan_to_num(np.asarray(v, float), nan=-9.0) for v in (x, y))
        i, j = np.rint(y).astype(int), np.rint(x).astype(int)
        inside = (i >= 0) & (j >= 0) & (i < image.shape[0]) & (j < image.shape[1])
        out = np.full(np.shape(i), outside, dtype=image.dtype if image.dtype != bool else bool)
        out[inside] = image[i[inside], j[inside]]
        return out

    # --- stars -------------------------------------------------------------------------------------------------
    def _star_width(self) -> float:
        g = ndimage.gaussian_filter(self.data, 1.5)
        y, x = np.nonzero((g == ndimage.maximum_filter(g, 25)) & (g > 6 * self.noise))
        widths = []
        for i, j in zip(y, x, strict=True):
            box = np.s_[i - 12 : i + 13, j - 12 : j + 13]
            if min(i, j, self.data.shape[0] - 1 - i, self.data.shape[1] - 1 - j) < 13 or self.bad[box].any():
                continue
            c = self.data[box]
            if g[i, j] < 0.2 * c.max():  # a spike of one or two pixels, not a star
                continue
            lab, _ = ndimage.label(c > c.max() / 2)
            if lab[12, 12]:  # the peak belongs to the brightest spot
                widths.append(2 * np.sqrt((lab == lab[12, 12]).sum() / np.pi) * self.scale)
        if len(widths) < 5:
            raise ValueError(f"{self.name}: fewer than 5 clean stars, the star width cannot be measured")
        return float(np.median(widths))

    def calibrate(self, stars: np.ndarray, search: float = 3.0) -> None:
        """Line the image up with catalogue stars (ra, dec, mag) and set the brightness scale."""
        k = self.kernel((0.0, 0.0))
        flux = self.filtered(k)[0]
        x, y = self.to_pixel(stars[:, 0], stars[:, 1])
        n = int(np.ceil(search / self.scale))
        rows = []
        for xi, yi, mag in zip(x, y, stars[:, 2], strict=True):
            if not (np.isfinite(xi) and n + 1 < xi < flux.shape[1] - n - 2 and n + 1 < yi < flux.shape[0] - n - 2):
                continue
            i, j = int(round(yi)), int(round(xi))
            box = np.s_[i - n : i + n + 1, j - n : j + n + 1]
            if self.bad[box].any():
                continue
            c = flux[box]
            di, dj = np.unravel_index(np.argmax(c), c.shape)
            if c[di, dj] < 10 * self.noise[i, j] / np.sqrt((k**2).sum()) or not (0 < di < 2 * n and 0 < dj < 2 * n):
                continue
            sub = [_vertex(c[di - 1 : di + 2, dj]), _vertex(c[di, dj - 1 : dj + 2])]
            sky = self.to_sky(j - n + dj + sub[1], i - n + di + sub[0])
            rows.append([*tangent_plane(*self.to_sky(xi, yi), *sky), mag + 2.5 * np.log10(c[di, dj])])
        if len(rows) < 5:
            raise ValueError(f"{self.name}: only {len(rows)} catalogue stars could be used, 5 are needed")
        r = np.array(rows)
        mid = np.median(r, 0)
        keep = (np.hypot(*(r[:, :2] - mid[:2]).T) < 1.0) & (np.abs(r[:, 2] - mid[2]) < 0.5)
        if keep.sum() < 5:
            raise ValueError(f"{self.name}: the catalogue does not match the image")
        self.shift = self.shift + np.median(r[keep, :2], 0)
        self.zero = float(np.median(r[keep, 2]))
        self.n_stars = int(keep.sum())
        self.star_scatter = [float(v) for v in 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep], 0)), 0)]
        for key in ("_ok", "_ok_raw"):
            self.__dict__.pop(key, None)

    # --- sources -----------------------------------------------------------------------------------------------
    def kernel(self, trail, width: float = 1.0) -> np.ndarray:
        """Unit-flux picture of a source that moves by `trail` = (east, north) arcsec during the exposure."""
        cy, cx = (s / 2 for s in self.data.shape)
        ra, dec = self.to_sky(cx, cy)
        end = from_plane(trail, float(ra), float(dec))
        x, y = self.to_pixel(*end)
        lx, ly = float(x - cx), float(y - cy)
        s = width * self.fwhm / self.scale / 2.3548
        n = int(np.ceil(np.hypot(lx, ly) / 2 + 3.5 * s))
        yy, xx = np.mgrid[-n : n + 1, -n : n + 1].astype(float)
        k = np.zeros_like(xx)
        for t in np.linspace(-0.5, 0.5, max(1, int(np.hypot(lx, ly) * 2) | 1)):
            k += np.exp(-((xx - t * lx) ** 2 + (yy - t * ly) ** 2) / (2 * s * s))
        return k / k.sum()

    def filtered(self, k: np.ndarray, data: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Best-fit flux of the picture `k` at every pixel, and its S/N (scaled so that empty sky has width 1)."""
        w = (k**2).sum()
        flux = signal.fftconvolve(self.data if data is None else data, k[::-1, ::-1], "same") / w
        sn = flux * np.sqrt(w) / self.noise
        clean = sn[::7, ::7][~self.bad[::7, ::7]]
        spread = 1.4826 * np.median(np.abs(clean - np.median(clean)))
        return flux, sn / max(1.0, float(spread))

    def sources(self, trail, sn_min: float = 5.0, data: np.ndarray | None = None) -> np.ndarray:
        """Trailed sources anywhere in the image: rows (ra, dec, S/N, mag, flux). Narrower-than-star spikes are out."""
        k = self.kernel(trail)
        flux, sn = self.filtered(k, data)
        _, sharp = self.filtered(self.kernel((0.0, 0.0), 0.4), data)
        peak = (sn >= sn_min) & (sn == ndimage.maximum_filter(sn, 5)) & ~self.bad
        peak &= ndimage.maximum_filter(sharp, 3) < sn
        i, j = np.nonzero(peak)
        inside = (i > 0) & (j > 0) & (i < sn.shape[0] - 1) & (j < sn.shape[1] - 1)
        i, j = i[inside], j[inside]
        dy = np.array([_vertex(sn[a - 1 : a + 2, b]) for a, b in zip(i, j, strict=True)]).reshape(-1)
        dx = np.array([_vertex(sn[a, b - 1 : b + 2]) for a, b in zip(i, j, strict=True)]).reshape(-1)
        ra, dec = self.to_sky(j + dx, i + dy) if len(i) else (np.zeros(0), np.zeros(0))
        f = flux[i, j]
        return np.stack([ra, dec, sn[i, j], self.zero - 2.5 * np.log10(np.clip(f, 1e-9, None)), f], -1)

    def fixed_flux(self, ra, dec) -> tuple[np.ndarray, np.ndarray]:
        """Largest flux of a fixed point within a pixel of each place, and its noise (nan where unusable)."""
        if not hasattr(self, "_fixed"):
            k = self.kernel((0.0, 0.0))
            f, sn = self.filtered(k)
            spread = np.where(sn != 0, f / np.where(sn == 0, 1, sn), np.nan)
            self._fixed = ndimage.maximum_filter(f, 3), np.abs(spread)
        good = self.good_at(ra, dec, 1.0)
        f, s = (self._look_up(a, ra, dec, np.nan) for a in self._fixed)
        return np.where(good, f, np.nan), np.where(good, s, np.nan)


def _vertex(v) -> float:
    d = v[0] - 2 * v[1] + v[2]
    return float(np.clip(0.5 * (v[0] - v[2]) / d, -0.5, 0.5)) if d < 0 else 0.0
