"""The whole pipeline on a made-up sky with a known answer. No network, about a minute."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from .astro import orbit
from .astro.obs80 import BAND_TO_V
from .core import looks, steps
from .core.files import read_json, sha256, write_json
from .core.run import Run
from .imaging import synth
from .imaging.exposure import from_plane
from .search import simulate
from .search.vet import load_fit


def run(root, seed: int = 1, say=print) -> dict:
    """Returns the score against the hidden truth. Everything the steps see is what a real run would see."""
    t0 = time.perf_counter()
    root = Path(root)
    trs, truth = simulate.sky(simulate.SkyOptions(neos=12, main_belt=250, noise=250, seed=seed))
    data = root / "sky.80"
    root.mkdir(parents=True, exist_ok=True)
    data.write_text("\n".join(x for t in trs for x in t.lines) + "\n")
    r = Run.new(root / "runs", "demo", str(data), "quick", "Which near-Earth asteroids are hidden in this made-up sky?")

    def do(step, **k):
        out = r.do(step, steps.STEP_FUNCTIONS[step], **k)
        say(f"  {step:<10} {'  '.join(f'{a}={b:.3g}' if isinstance(b, float) else f'{a}={b}' for a, b in out.items())}")

    say(
        f"Made-up sky: {len(trs)} sets of sightings, {len({v for v in truth.values() if v.startswith('neo')})} hidden near-Earth asteroids"
    )
    do("scope", link=dict(gap=15.0, window=30.0), plants=30)
    for step in ("intake", "calibrate", "search", "vet"):
        do(step)
    none = write_json(root / "known_answers.json", {t.name: "" for t in trs})  # nothing in this sky is catalogued
    do("known", answers=str(none))
    do("plan", top=3)
    # images of the first two planned targets: one with the object in it, one where the camera missed it
    true = {}
    r.begin("trial")
    for k, name in enumerate(read_json(r.path("plan.json"))[:2]):
        _images(r, name["id"], present=k == 0, seed=seed + k)
        t = steps.trial(r, name["id"])
        d = r.path("targets", name["id"])
        if not t["ready"]:
            say(f"  trial      {name['id']}: refused, {'; '.join(t['reasons'])}")
            continue
        true[name["id"]] = k == 0
        write_json(d / "review.json", dict(reviewer="demo-reviewer", verdict="PASS", trials=t["trials"], notes="made-up data, no judgement needed",
                                           config_sha256=sha256(d / "config.json"), trial_sha256=sha256(d / "trial.json")))  # fmt: skip
        steps.lock(r, name["id"])
        say(f"  trial      {name['id']}: {t['false_hits']} false hits at {t['places']} wrong places (limit {t['limit95']:.4f}), "
            f"{t['recovered']} of {t['planted']} planted objects found")  # fmt: skip
    steps.close_trials(r)
    for step in ("look", "confirm", "package", "report"):
        do(step)
    # only now compare with the truth
    rows = steps.candidates(r)
    named = {x["id"]: {truth[m] for m in x["members"]} for x in rows}
    ok = [x for x in rows if x["label"].startswith(("candidate", "lead"))]
    pure = {next(iter(named[x["id"]])) for x in ok if len(named[x["id"]]) == 1}
    hidden = {v for v in truth.values() if v.startswith("neo")}
    verdicts = {n: read_json(r.path("targets", n, "look.json"))["verdict"] for n in true}
    score = dict(hidden=len(hidden), found=len(pure & hidden), wrong=sum(len(named[x["id"]]) > 1 for x in ok),
                 images_right=all((verdicts[n] == "found") == true[n] for n in true),
                 false_hit_budget_used=looks.spent(root / "runs" / looks.LEDGER), seconds=round(time.perf_counter() - t0, 1))  # fmt: skip
    say(f"Truth opened: {score['found']} of {score['hidden']} hidden asteroids found, {score['wrong']} wrong links, "
        f"both image tests {'right' if score['images_right'] else 'WRONG'}, {score['seconds']} s")  # fmt: skip
    say(f"Results page: {r.path('RESULTS.md')}")
    return score


def _images(r: Run, name: str, present: bool, seed: int) -> None:
    row = next(x for x in read_json(r.path("candidates.json")) if x["id"] == name)
    f = load_fit(row)
    d = r.path("targets", name)
    station, exptime = "W84", 90.0
    last = f.epoch - 2400000.5 + row["arc_days"] / 2
    times = np.floor(last) + 6 + np.array([0.20, 0.215, 0.23])
    eph = orbit.ephemeris(f, station, times, 400)
    ra0, dec0 = eph[1]["ra"], eph[1]["dec"]
    size = 1300
    stars = synth.star_field(ra0, dec0, size * 0.27 * 1.1, 900, seed)
    np.savetxt(d / "stars.csv", stars[stars[:, 2] < 21], delimiter=",", fmt="%.7f", header="ra,dec,mag")
    images, pick = [], 17  # one of the orbits the sightings allow is the true one
    for i, (e, t) in enumerate(zip(eph, times, strict=True)):
        mag = row["H"] + float(orbit.phase_law(e["r"], e["delta"], e["phase"])) - BAND_TO_V["r"]
        sky = from_plane(e["offsets"][pick], e["ra"], e["dec"])
        mv = [(*sky, mag, e["rate_east"] * exptime / 60, e["rate_north"] * exptime / 60)] if present else []
        synth.image(ra0, dec0, stars, mv, size, seed=100 * seed + i).writeto(d / f"image{i}.fits")
        images.append(dict(name=f"image{i}", file=f"image{i}.fits", mjd=float(t), exptime=exptime, band="r", station=station))
    synth.image(ra0, dec0, stars, [], size, seed=100 * seed + 50).writeto(d / "later.fits")
    fixed = [dict(name="later", file="later.fits", mjd=float(times[0] + 20), exptime=exptime, band="r", station=station)]
    write_json(d / "config.json", dict(author="demo-author", images=images, comparisons=fixed, stars="stars.csv",
                                       rule=dict(need=2, max_limit=0.02)))  # fmt: skip
