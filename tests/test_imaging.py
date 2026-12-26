import numpy as np
from astropy.wcs import WCS

from neolink.imaging import search, synth
from neolink.imaging.exposure import Exposure, from_plane, tangent_plane

RA, DEC = 150.0, 5.0
STARS = synth.star_field(RA, DEC, 330, 700, 1)
RULE = search.Rule(max_limit=0.02)


def make(mag, present, extra=()):
    """Three images of one night and one later; the object moves 1.8 arcsec per exposure."""
    t = np.array([0, 0.02, 0.04])
    ra, dec = from_plane(np.stack([t * 1728, t * 576], -1), RA, DEC).T
    d = np.random.default_rng(1).normal(size=(1000, 2)) * (2.0, 0.4)
    p = search.Prediction(ra, dec, np.array([[1.8, 0.6]] * 3), np.full(3, mag), np.stack([d] * 3, 1), np.zeros(3))
    at = [from_plane(d[7], a, b) for a, b in zip(ra, dec, strict=True)]
    raw = [synth.image(RA, DEC, STARS, ([(*at[i], mag, 1.8, 0.6)] if present else []) + list(extra), seed=i) for i in range(3)]
    raw.append(synth.image(RA, DEC, STARS, seed=9))

    def opener(i):
        return lambda blank: Exposure(f"e{i}", raw[i].data, WCS(raw[i].header), 60000 + [*t, 10][i], 90.0, blank=blank)

    return p, [opener(i) for i in range(3)], [opener(3)]


def field(parts, blind, rule=RULE):
    p, images, fixed = parts
    return search.Field(images, fixed, STARS[STARS[:, 2] < 21], p, rule, blind)


def test_plane_there_and_back():
    xy = np.random.default_rng(0).uniform(-2000, 2000, (50, 2))
    np.testing.assert_allclose(tangent_plane(*from_plane(xy, 359.9, -70.0).T, 359.9, -70.0), xy, atol=1e-6)


def test_bright_object_is_found_and_the_empty_field_is_empty():
    there, away = make(22.2, True), make(22.2, False)
    t = field(there, True).trial()
    assert t["ready"], t["reasons"]
    assert t["recovery"] > 0.85
    got = field(there, False).look()
    assert got["verdict"] == "found"
    assert abs(np.mean(got["hits"][0]["mag"]) - 22.2) < 0.25
    assert field(away, False).look()["verdict"] == "empty"


def test_trial_does_not_depend_on_what_is_at_the_true_place():
    a, b = field(make(22.2, True), True).trial(), field(make(22.2, False), True).trial()
    assert (a["false_hits"], a["places"], a["recovered"], a["coverage"]) == (
        b["false_hits"],
        b["places"],
        b["recovered"],
        b["coverage"],
    )


def test_too_faint_means_no_test():
    t = field(make(24.5, True), True).trial()
    assert not t["ready"]
    assert any("planted" in x for x in t["reasons"])


def test_no_comparison_image_means_no_test():
    p, images, _ = make(22.2, True)
    p.ra[:], p.dec[:] = p.ra[0], p.dec[0]  # the object does not leave its place between the images
    t = search.Field(images, [], STARS[STARS[:, 2] < 21], p, RULE, True).trial()
    assert not t["ready"] and t["coverage"] == 0


def test_fixed_star_is_not_the_object():
    p, images, fixed = make(22.2, False)
    star = (*from_plane((1.0, 0.0), p.ra[1], p.dec[1]), 22.2, 0.0, 0.0)
    raw = [synth.image(RA, DEC, STARS, [star], seed=i) for i in range(4)]
    make_ = [
        lambda blank, i=i: Exposure(f"s{i}", raw[i].data, WCS(raw[i].header), 60000 + i * 0.02, 90.0, blank=blank)
        for i in range(4)
    ]
    assert field((p, make_[:3], make_[3:]), False).look()["verdict"] == "empty"


def test_limit():
    assert abs(search.limit95(0, 299) - 0.00997) < 1e-4
    assert search.limit95(0, 0) == 1.0


def test_wrong_places_have_as_many_images_as_the_true_one():
    p, images, fixed = make(22.2, False)
    f = field((p, images, fixed), True)
    f.images[2].usable[:, :] = True
    everywhere = len(f.places())
    f.images[2]._ok = np.zeros_like(f.images[2].bad)  # the third image shows only the true place
    assert everywhere > 100 and len(f.places()) == 0


def test_a_bad_column_at_the_centre_does_not_lower_the_number_of_images():
    p, images, fixed = make(22.2, False)
    f = field((p, images, fixed), True)
    e = f.images[2]
    x = int(e.to_pixel(p.ra[2], p.dec[2])[0])
    e.usable[:, x - 1 : x + 2] = False  # the column crosses the whole image; the rest of the error region is fine
    g = f.places()
    assert not e.good_at(p.ra[2], p.dec[2], before_blanking=True)
    shown = sum(i.good_at(*search.from_plane(g, p.ra[k], p.dec[k]).T).astype(int) for k, i in enumerate(f.images))
    assert len(g) and shown.min() == 3
