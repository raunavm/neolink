import json

import numpy as np
import pytest

from neolink.astro import engine_a, ephem, kepler, orbit
from neolink.astro.obs import Observations
from neolink.astro.obs80 import format_line, parse_line, read_file

LINKS = ["L60L-180", "L60L-110", "L60L-096", "W60-003"]


@pytest.fixture(scope="module")
def horizons(data):
    return json.loads((data / "horizons.json").read_text())


@pytest.mark.parametrize("name", ["433", "99942"])
def test_orbit_follows_jpl_for_180_days(horizons, name):
    t = np.array(horizons[name]["jd_tdb"])
    y = np.array(horizons[name]["heliocentric_icrf_au_auday"])
    sun = np.concatenate(ephem.sun_state(t), 1)
    k = len(t) // 2
    got = engine_a.Dynamics(t[k], t[0], t[-1]).states((y + sun)[k], t) - sun
    near = np.abs(t - t[k]) <= 180
    assert np.linalg.norm(got - y, axis=1)[near].max() * ephem.AU_KM < 15  # km


def test_places_on_the_sky_match_jpl(horizons):
    h = horizons["433"]
    t = np.array(h["jd_tdb"])
    y = np.array(h["heliocentric_icrf_au_auday"]) + np.concatenate(ephem.sun_state(t), 1)
    see = h["seen_from_F52"]
    mjd = np.array([s["mjd_utc"] for s in see])
    u, _ = engine_a.Dynamics(t[3], t[0], t[-1]).observe(y[3], ephem.utc_to_tdb(mjd), ephem.observer("F52", mjd)[0])
    for s, v in zip(see, u[0], strict=True):
        ra, dec = np.degrees(np.arctan2(v[1], v[0])) % 360, np.degrees(np.arcsin(v[2]))
        assert abs(ra - s["ra"]) * np.cos(np.radians(dec)) * 3.6e6 < 5  # milliarcsec
        assert abs(dec - s["dec"]) * 3.6e6 < 5


def test_elements_there_and_back():
    g = np.random.default_rng(3)
    for _ in range(300):
        el = dict(eccentricity=g.uniform(0.001, 0.97), pericenter_distance=g.uniform(0.1, 3), epoch=2460000.5,
                  inclination=g.uniform(0.1, 175), lon_asc_node=g.uniform(0, 360), arg_pericenter=g.uniform(0, 360),
                  pericenter_time=2460000.5 + g.uniform(-400, 400))  # fmt: skip
        s = kepler.from_elements(el)
        np.testing.assert_allclose(kepler.from_elements(kepler.to_elements(s, 2460000.5)), s, rtol=0, atol=1e-9)


def test_line_there_and_back():
    line = format_line("P21abcd", "F51", 59700.123456, 359.999999, -0.000003, 21.5, "w")
    assert len(line) == 80
    name, code, mjd, ra, dec, mag, band = parse_line(line)
    assert (name, code, band, mag) == ("P21abcd", "F51", "w", 21.5)
    assert abs(mjd - 59700.123456) < 1e-8
    assert min(ra, 360 - ra) < 1e-5 and -1e-5 < dec <= 0


@pytest.mark.parametrize("name", LINKS)
def test_real_links_give_the_orbits_that_were_sent(links, data, name):
    trs = read_file(links / f"{name}.80")
    want = json.loads((data / "link_orbits.json").read_text())[name]
    f, _ = orbit.fit(trs)
    s = orbit.summarise(f)
    assert abs(s.q - want["pericenter_distance"]) < 0.2 * s.sigma["q"] + 1e-4
    assert abs(s.e - want["eccentricity"]) < 0.2 * s.sigma["e"] + 1e-4
    assert s.p_fit > 0.01


@pytest.mark.parametrize("name", LINKS)
def test_both_programs_agree(links, name):
    trs = read_file(links / f"{name}.80")
    a, obs = orbit.fit(trs)
    b, _ = orbit.fit(trs, (a.state, a.epoch), "B")
    c = orbit.compare(a, b, obs)
    assert c["agree"], c


def test_comparison_sees_what_a_fit_hides(links):
    """A missing light time moves the orbit by 10,000 km and leaves the chi2 as it was. That error was once made here."""
    trs = read_file(links / "W60-003.80")
    a, obs = orbit.fit(trs)
    b, _ = orbit.fit(trs, (a.state, a.epoch), "B")
    b.state = b.state + np.r_[7e-5, 0, 0, 0, 0, 0]
    assert not orbit.compare(a, b, obs)["agree"]


def test_a_wrong_member_is_noticed(links):
    """The orbit is fitted with the wrong sighting in it, as it would be in a run."""
    trs = read_file(links / "L60L-096.80")
    good, _ = orbit.fit(trs)
    assert min(x["p"] for x in orbit.leave_one_out(trs, good)) > 1e-3
    bad = trs[1]
    moved = type(bad)(bad.name, bad.code, bad.mjd, bad.ra + 0.05, bad.dec, bad.mag, bad.band, bad.lines)
    mixed = [trs[0], moved, *trs[2:]]
    f, _ = orbit.fit(mixed, (good.state, good.epoch))
    assert min(x["p"] for x in orbit.leave_one_out(mixed, f)) < 1e-3


def test_correlated_errors_are_whitened(links):
    ob = Observations.from_tracklets(read_file(links / "W60-003.80"))
    g = np.random.default_rng(0)
    chi2 = []
    for _ in range(400):
        r = g.normal(size=(len(ob), 2)) * ob.sigma[:, None] + (g.normal(size=(ob.group.max() + 1, 2)) * ob.common[0])[ob.group]
        chi2.append((ob.whiten(r) ** 2).sum())
    assert abs(np.mean(chi2) / (2 * len(ob)) - 1) < 0.05
