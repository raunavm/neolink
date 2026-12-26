import numpy as np
import pytest

from neolink.astro.obs80 import read_file
from neolink.search import link, nulls, plant, simulate, vet
from neolink.search.tracklets import normal_points


@pytest.fixture(scope="module")
def sky():
    trs, truth = simulate.sky(simulate.SkyOptions(neos=20, main_belt=400, noise=400, seed=4))
    pts = normal_points(trs)
    return trs, truth, pts, link.run(pts)


def test_hidden_objects_are_found_and_nothing_is_invented(sky):
    trs, truth, pts, r = sky
    s = simulate.score(r.links, trs, truth)
    assert s["found"] >= s["objects"] - 1
    assert r.complete
    good = [x for x in vet.vet(r.links, trs, pts) if not x["reasons"]]
    assert all(len({truth[m] for m in x["members"]}) == 1 for x in good)
    assert len(good) == len({truth[x["members"][0]] for x in good})  # one record per object


@pytest.mark.parametrize("arm", list(nulls.ARMS))
def test_null_skies_are_empty_here(sky, arm):
    assert len(link.run(sky[2], null=arm, seed=1).links) <= 1


def test_answer_does_not_depend_on_file_order_or_blocks(sky):
    trs, _, _, r = sky
    p = np.random.default_rng(0).permutation(len(trs))
    q = link.run(normal_points([trs[i] for i in p]), link.LinkOptions(block=37))
    a = {frozenset(trs[i].name for i in x.members) for x in r.links}
    b = {frozenset(trs[p[i]].name for i in x.members) for x in q.links}
    assert a == b


def test_one_night_stays_one_tracklet(sky, tmp_path):
    trs, *_ = sky
    f = tmp_path / "sky.80"
    f.write_text("\n".join(x for t in trs for x in t.lines))
    assert len(read_file(f)) == len(trs)


@pytest.mark.parametrize("name", ["L60L-180", "L60L-110", "L60L-096", "W60-003"])
def test_real_links_are_found_again(links, name):
    trs = read_file(links / f"{name}.80")
    r = link.run(normal_points(trs), link.LinkOptions(gap=35, window=60))
    assert max(len(x.members) for x in r.links) >= 3
    assert min(x.q for x in r.links) < 1.3


def test_planted_objects_follow_the_real_nights(sky):
    trs, *_ = sky
    fake, truth = plant.plant(trs, 10, 3)
    assert len(set(truth.values())) == 10
    real = {(t.code, round(float(t.mjd[0]), 6)) for t in trs}
    assert all((t.code, round(float(t.mjd[0]), 6)) in real for t in fake)


def test_null_skies_show_the_chance_level_of_an_ordered_sky():
    """Every object is here for one night, so every link is false. The null skies have to give about as many."""
    trs, truth = simulate.sky(
        simulate.SkyOptions(neos=0, main_belt=2600, noise=0, field_deg=7, sigma=0.8, stations=("703",), seed=1)
    )
    by = {}
    for t in trs:
        by.setdefault(truth[t.name], []).append(t)
    one = [v[-1] if int(k[3:]) % 4 > 1 else v[0] for k, v in by.items()]  # spread over the month
    pts = normal_points(one)
    opt = link.LinkOptions(gap=31, window=45)
    real = sum(x.finds for x in link.run(pts, opt).links)
    null = max(len(link.run(pts, opt, null=a, seed=1).links) for a in nulls.ARMS)
    assert real > 20
    assert null > 0.5 * real
