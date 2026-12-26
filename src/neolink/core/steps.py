"""What each step does. Every function takes the run, writes its files and returns the summary for the state file."""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict

import numpy as np

from ..astro import orbit
from ..astro.ephem import sites
from ..astro.obs80 import Tracklet, count_nights, format_line, read, read_file
from ..search import link, nulls, plant
from ..search.tracklets import normal_points, scatter
from ..search.vet import VetOptions, load_fit, record, vet
from . import claims, known, mpc, net
from .files import now, read_json, sha256, write_json
from .looks import LEDGER, TRIALS, Target
from .looks import rows as ledger_rows
from .run import GateError, Run

TIERS = {
    # surveys pause around full moon, so the search has to reach over 31 days
    # gap and longest arc [days], planted objects
    "quick": dict(gap=31.0, window=45.0, plants=60),
    "full": dict(gap=31.0, window=62.0, plants=300),
}


def _load(run: Run):
    trs = read_file(run.path("tracklets.80"))
    sigma = read_json(run.path("intake.json"))["sigma"]
    return trs, sigma, normal_points(trs, sigma)


def _options(run: Run) -> tuple[link.LinkOptions, VetOptions, dict]:
    s = read_json(run.path("scope.json"))
    return link.LinkOptions(**s["link"]), VetOptions(**s["vet"]), s


def scope(run: Run, **over) -> dict:
    """Limits and pass rules, fixed now. `over`: values that differ from the tier's."""
    tier = TIERS[run.state["tier"]]
    s = dict(question=run.state["question"], link=dict(gap=tier["gap"], window=tier["window"]), vet={}, plants=tier["plants"], seed=0,
             null_anchors=0, arms=list(nulls.ARMS), min_completeness=0.7, chance_factor=3.0, look_budget=0.05,
             made=now())  # fmt: skip
    extra = set(over) - set(s)
    if extra:
        raise GateError(f"unknown scope entries: {', '.join(sorted(extra))}")
    try:  # single entries of link and vet replace single defaults
        over = over | dict(link=asdict(link.LinkOptions(**(s["link"] | over.get("link", {})))),
                           vet=asdict(VetOptions(**(s["vet"] | over.get("vet", {})))))  # fmt: skip
    except TypeError as err:
        raise GateError(f"scope: {err}") from None
    s |= over
    unknown = set(s["arms"]) - set(nulls.ARMS)
    if unknown or not s["arms"]:
        raise GateError(f"null skies to choose from: {', '.join(nulls.ARMS)}")
    return run.finish(
        "scope",
        [write_json(run.path("scope.json"), s)],
        dict(gap=s["link"]["gap"], window=s["link"]["window"], plants=s["plants"], look_budget=s["look_budget"]),
    )


def intake(run: Run) -> dict:
    if sha256(run.state["data"]) != run.state["data_sha256"]:
        raise GateError("the data file is not the one this run was started with; start a new run")
    trs = read_file(run.state["data"])
    if not trs:
        raise GateError("no usable sighting lines (MPC 80-column format) in the data file")
    first: dict[tuple, int] = {}
    double = 0
    keep = []
    for t in trs:
        key = (t.code, round(float(t.mjd[0]), 5), round(float(t.ra[0]), 4), round(float(t.dec[0]), 4))
        if key in first:
            double += 1
            continue
        first[key] = 1
        keep.append(t)
    with open(run.path("tracklets.80"), "w") as f:
        f.writelines(x + "\n" for t in keep for x in t.lines)
    keep = read_file(run.path("tracklets.80"))
    sigma = scatter(keep)
    pts = normal_points(keep, sigma)
    out = dict(tracklets=len(keep), detections=sum(len(t) for t in keep), usable=len(pts), duplicates=double,
               dropped=dict(Counter(why for _, why in pts.dropped)), stations=dict(Counter(t.code for t in keep)),
               first=min(t.date for t in keep), last=max(t.date for t in keep), sigma=sigma)  # fmt: skip
    files = [run.path("tracklets.80"), write_json(run.path("intake.json"), out)]
    return run.finish("intake", files, {k: out[k] for k in ("tracklets", "usable", "first", "last")})


def _in_reach(trs: list[Tracklet], opt: link.LinkOptions) -> bool:
    """Can one of these sightings have two others on other nights within the gap, three days or more in all?"""
    for one in trs:
        near = [t for t in trs if abs(t.mjd.mean() - one.mjd.mean()) <= opt.gap]
        if count_nights(near) >= 3 and np.ptp([t.mjd.mean() for t in near]) >= opt.min_arc:
            return True
    return False


def calibrate(run: Run) -> dict:
    trs, sigma, _ = _load(run)
    opt, vopt, s = _options(run)
    fake, truth = plant.plant(trs, s["plants"], s["seed"] + 1, sigma=sigma)
    if not fake:
        raise GateError("no made-up object would have three nights in this data set: it is too sparse for this search")
    both = [*trs, *fake]
    pts = normal_points(both, sigma)
    r = link.run(pts, opt, anchors=np.flatnonzero(pts.source >= len(trs)))
    good = [x for x in r.links if len({truth.get(both[i].name) for i in x.members}) == 1]
    objects = sorted(set(truth.values()))
    linked = {truth[both[x.members[0]].name] for x in good}
    passed = {truth[both[v["index"][0]].name] for v in vet(good, both, pts, vopt, sigma) if not v["reasons"]}
    near = [o for o in objects if _in_reach([t for t in fake if truth[t.name] == o], opt)]
    if not near:
        raise GateError(f"no planted object has three nights within {opt.gap:g} days of one of them; a longer gap is needed")
    share = len(passed & set(near)) / len(near)
    out = dict(
        planted=len(objects),
        in_reach=len(near),
        linked=len(linked),
        passed=len(passed),
        completeness=share,
        completeness_all=len(passed) / len(objects),
        gap_days=opt.gap,
        missed=sorted(set(objects) - passed),
        note="planted objects had three or more nights in the data; 'in reach' have them within the gap of one sighting",
    )
    f = write_json(run.path("calibration.json"), out)
    if share < s["min_completeness"]:
        raise GateError(
            f"the search returns only {share:.0%} of the planted objects in its reach, {s['min_completeness']:.0%} are needed"
        )
    return run.finish(
        "calibrate", [f], {k: out[k] for k in ("planted", "in_reach", "passed", "completeness", "completeness_all")}
    )


def search(run: Run, progress=None) -> dict:
    _, _, pts = _load(run)
    opt, _, s = _options(run)
    real = link.run(pts, opt, progress=progress)
    n = s["null_anchors"] or len(pts)
    some = np.sort(np.random.default_rng(s["seed"]).permutation(len(pts))[:n])
    scale = len(pts) / len(some)
    arms = {}
    for arm in s["arms"]:
        r = link.run(pts, opt, anchors=some, null=arm, seed=s["seed"])
        arms[arm] = dict(anchors=r.anchors, links=len(r.links), capped=r.capped,
                         by_size=dict(Counter(str(len(x.members)) for x in r.links)))  # fmt: skip
    # Real and null skies are compared in the same unit, links per starting point. A link of the real sky is found from
    # several of its sightings; how many depends on the link, so counts of distinct links cannot be compared.
    out = dict(links=[x.to_dict() for x in real.links], capped=real.capped, seconds=real.seconds, pairs=real.pairs_tried,
               nulls=arms, scale=scale, real_finds=sum(x.finds for x in real.links),
               null_finds=max(a["links"] for a in arms.values()) * scale)  # fmt: skip
    f = write_json(run.path("links.json"), out)
    return run.finish("search", [f], dict(links=len(real.links), finds_real_sky=out["real_finds"],
                                          finds_null_sky=round(out["null_finds"], 1), anchors_over_limit=real.capped))  # fmt: skip


def _null_seen(found: dict, n: int) -> int:
    """Finds of links with n or more sightings in the worse null sky."""
    return max(sum(c for m, c in a["by_size"].items() if int(m) >= n) for a in found["nulls"].values())


def _null_finds(found: dict, n: int) -> float:
    """Finds of links with n or more sightings in the worse null sky, plus one such link: "none seen" is not "impossible".

    One link is found from up to n of its sightings, so it counts n times, as it would in the real sky.
    """
    return (_null_seen(found, n) + n) * found["scale"]


def _above_chance(found: dict, good: list[dict], factor: float) -> None:
    """Compare the links of every length with the null skies, and write the answer into the records."""
    for r in good:
        n = len(r["members"])
        r["similar_finds"] = sum(x["finds"] for x in good if len(x["members"]) >= n)  # these passed the orbit tests
        r["chance_finds"] = _null_finds(found, n)  # these did not have to: a comparison on the safe side
        r["above_chance"] = bool(r["similar_finds"] >= factor * r["chance_finds"])
    # Few links are very long, so their own group is too small to say anything. If no complete null sky has a link that long, a
    # link shares the answer of a group of shorter links that it belongs to: more sightings do not make chance likelier.
    own = [(len(r["members"]), r["above_chance"]) for r in good]
    for r in good:
        n = len(r["members"])
        r["above_chance"] |= found["scale"] == 1 and _null_seen(found, n) == 0 and any(yes and m < n for m, yes in own)


def vetting(run: Run) -> dict:
    trs, sigma, pts = _load(run)
    _, vopt, s = _options(run)
    found = read_json(run.path("links.json"))
    links = [link.Link(**(x | dict(members=tuple(x["members"]), params=tuple(x["params"])))) for x in found["links"]]
    rows = vet(links, trs, pts, vopt, sigma)
    good = [r for r in rows if not r["reasons"]]
    for r in good:
        r["finds"] = sum(x.finds for x in links if set(x.members) <= set(r["index"]))
    _above_chance(found, good, s["chance_factor"])
    f = write_json(run.path("candidates.json"), rows)
    return run.finish("vet", [f], dict(records=len(rows), passed=len(good), near_earth=sum(r["near_earth"] for r in good),
                                       above_chance=sum(r["above_chance"] for r in good)))  # fmt: skip


def known_objects(run: Run, answers: str | None = None, top: int | None = None, progress=None) -> dict:
    """One question to JPL per member, near-Earth candidates first. A refusal ends the questions; the rest stay leads.

    `answers`: a file {tracklet name: known object or ""} for work without network. `top`: ask for the first ones only.
    """
    trs, _, _ = _load(run)
    rows = [r for r in read_json(run.path("candidates.json")) if not r["reasons"]]
    rows.sort(key=lambda r: not r["near_earth"])
    table = read_json(answers) if answers else None
    out, failed, stop, late = {}, [], "", 0
    for k, r in enumerate(rows[:top]):
        names = {}
        for i in r["index"]:
            t = trs[i]
            if table is not None:
                if t.name in table:
                    names[t.name] = table[t.name]
                else:
                    failed.append(t.name)
                continue
            if stop:
                failed.append(t.name)
                continue
            try:
                m = known.match(t)
                names[t.name], late = m["name"] if m else "", 0
            except net.Offline as err:
                failed.append(t.name)
                late += 1
                if isinstance(err, net.Refused) or late == 2:
                    stop = str(err)
        hit = Counter(v for v in names.values() if v)
        best = hit.most_common(1)[0] if hit else ("", 0)
        out[r["id"]] = dict(members=names, checked=len(names) == len(r["index"]),
                            known_as=best[0] if best[1] >= 2 else "", mixed=bool(hit) and best[1] < 2)  # fmt: skip
        if progress:
            progress(k + 1, len(rows[:top]))
    f = write_json(run.path("known.json"), dict(source="file" if answers else "JPL sb_ident", at=now(), failed=failed,
                                                stopped=stop, objects=out))  # fmt: skip
    summary = dict(candidates=len(rows), checked=sum(x["checked"] for x in out.values()),
                   known=sum(bool(x["known_as"]) for x in out.values()), one_member_known=sum(x["mixed"] for x in out.values()),
                   unanswered=len(failed))  # fmt: skip
    return run.finish("known", [f], summary | (dict(stopped=stop) if stop else {}))


def candidates(run: Run) -> list[dict]:
    """All records with everything the run has learned about them so far, and their labels."""
    if not run.path("candidates.json").exists():
        raise GateError("there are no candidates before step vet")
    rows = read_json(run.path("candidates.json"))

    def have(step):  # a file counts only while its step does; IDs are given anew when an earlier step is repeated
        return read_json(run.path(f"{step}.json")) if run.status(step) == "done" else {}

    asked, final = have("known").get("objects", {}), have("confirm")
    f = run.path("designations.json")
    named = read_json(f) if f.exists() else {}
    for r in rows:
        k = asked.get(r["id"], {})
        r["known_checked"], r["known_as"] = k.get("checked", False), k.get("known_as", "")
        if k.get("mixed"):
            r["reasons"] = [*r["reasons"], "one of its sightings belongs to a known asteroid"]
        d = run.path("targets", r["id"])
        r["image"] = None
        if (d / "look.started").exists():  # a look that broke off has been used up and showed nothing
            r["image"] = read_json(d / "look.json")["verdict"] if (d / "look.json").exists() else "undecided"
        elif (d / "lock.json").exists() and run.status("look") in ("done", "skipped"):
            r["image"] = "not done"
        c = final.get(r["id"], {})
        r["engines_agree"] = c.get("engines_agree", False)
        r |= c.get("orbit", {})  # with the image positions in it
        if c.get("reasons"):
            r["reasons"] = [*r["reasons"], *c["reasons"]]
        n = named.get(r["id"], {})
        r["designation"] = n.get("designation", "") if n.get("members") == r["members"] else ""
        r["label"], r["missing"] = claims.label(r)
    return rows


def designate(run: Run, name: str, designation: str) -> None:
    row = next((r for r in candidates(run) if r["id"] == name), None)
    if row is None or not designation.strip():
        raise GateError(f"{name} is not in this run, or the designation is empty")
    f = run.path("designations.json")
    old = read_json(f) if f.exists() else {}
    write_json(f, old | {name: dict(designation=designation.strip(), members=row["members"], at=now())})


def plan(run: Run, top: int = 10, station: str = "W84", reach: float = 40.0) -> dict:
    """Rank what is left and say where each one was on the nights around its arc, for a search of image archives."""
    rows = [r for r in candidates(run) if r["label"] not in ("rejected", "known object")]
    rows.sort(
        key=lambda r: (
            not r["near_earth"],
            -min(r["nights"], 4),
            r["chance_finds"] / r["similar_finds"],
            -(r["p_worst_member"] or 0),
        )
    )
    trs, _, _ = _load(run)
    out = []
    for r in rows[:top]:
        f = load_fit(r)
        t = np.concatenate([trs[i].mjd for i in r["index"]])
        days = np.arange(np.floor(t.min() - reach), t.max() + reach, 5.0) + 0.25
        eph = []
        for e in orbit.ephemeris(f, station, days, 300):
            v = r["H"] + float(orbit.phase_law(e["r"], e["delta"], e["phase"]))
            eph.append({k: round(e[k], 5) for k in ("mjd_utc", "ra", "dec", "rate_east", "rate_north", "sigma_major", "sigma_minor", "pa_major")}
                       | dict(v=round(v, 2)))  # fmt: skip
        out.append({k: r[k] for k in ("id", "members", "nights", "near_earth", "q", "H", "missing", "similar_finds", "chance_finds")}
                   | dict(station=station, ephemeris=eph))  # fmt: skip
        run.path("targets", r["id"]).mkdir(parents=True, exist_ok=True)
    f = write_json(run.path("plan.json"), out)
    return run.finish("plan", [f], dict(targets=[x["id"] for x in out]))


def target(run: Run, name: str) -> Target:
    if not run.path("candidates.json").exists():
        raise GateError("there are no candidates before step vet")
    row = next((r for r in read_json(run.path("candidates.json")) if r["id"] == name), None)
    if row is None or row["reasons"]:
        raise GateError(f"{name} is not a candidate of this run")
    budget = read_json(run.path("scope.json"))["look_budget"]
    return Target(run.path("targets", name), row, run.dir.parent / LEDGER, budget)


def _targets(run: Run) -> list[str]:
    return sorted(p.parent.name for p in run.path("targets").glob("*/config.json")) if run.path("targets").exists() else []


def trial(run: Run, name: str) -> dict:
    """The rehearsal for one target. The step is finished by `lock`, when every target is locked or refused."""
    return target(run, name).trial()


def lock(run: Run, name: str) -> dict:
    return target(run, name).lock()


def close_trials(run: Run) -> dict:
    names, files, summary = _targets(run), [], {}
    if not names:
        raise GateError("no targets/<id>/config.json; write one or skip the step with a reason")
    for n in names:
        d = run.path("targets", n)
        if (d / "lock.json").exists():
            files += [d / f"{k}.json" for k in ("config", "trial", "review", "lock")] + [d / TRIALS]
            summary[n] = "locked"
        elif (d / "trial.json").exists() and not read_json(d / "trial.json")["ready"]:
            files += [d / "config.json", d / "trial.json", d / TRIALS]
            summary[n] = "refused: " + "; ".join(read_json(d / "trial.json")["reasons"])
        else:
            raise GateError(f"{n} is neither locked nor refused by its trial")
    return run.finish("trial", files, summary)


def look(run: Run) -> dict:
    """The one look at every locked target. A target that is refused before its look does not hold up the others."""
    files, summary = [], {}
    ledger_rows(run.dir.parent / LEDGER)  # an edited ledger stops everything
    for n in _targets(run):
        d = run.path("targets", n)
        if not (d / "lock.json").exists():
            continue
        if (d / "look.json").exists():
            out = read_json(d / "look.json")
        elif (d / "look.started").exists():
            out = target(run, n).broken_off()
        else:
            try:
                out = target(run, n).look()
            except (GateError, OSError) as err:  # OSError: a file is gone
                if (d / "look.started").exists():
                    raise
                summary[n] = f"not looked at: {err}"
                continue
        files.append(d / "look.json")
        summary[n] = out["verdict"]
    return run.finish("look", files, summary)


def _night(code: str, mjd: float) -> int:
    return int(np.floor(mjd + sites()[code][0] / 360 - 0.5))


def confirm(run: Run) -> dict:
    """Refit with the image positions, repeat the break tests, and fit again with the second program."""
    trs, sigma, _ = _load(run)
    _, vopt, _ = _options(run)
    out, new = {}, []
    for r in candidates(run):
        if r["label"] in ("rejected", "known object"):
            continue
        mine = [trs[i] for i in r["index"]]
        if r["image"] == "found":
            cfg = {x["name"]: x for x in read_json(run.path("targets", r["id"], "config.json"))["images"]}
            hit = read_json(run.path("targets", r["id"], "look.json"))["hits"][0]
            by_night: dict[tuple, list] = {}
            for im, (ra, dec), m, mag in zip(hit["images"], hit["radec"], hit["mjd"], hit["mag"], strict=True):
                by_night.setdefault((cfg[im]["station"], _night(cfg[im]["station"], m)), []).append(
                    (m, ra, dec, mag, cfg[im].get("band", "r"))
                )
            for (code, night), rows in by_night.items():
                name = f"i{r['id'][1:]}{night % 100:02d}"
                lines = [format_line(name, code, *x) for x in sorted(rows)]
                new += lines
                mine += list(read(lines))
        start = (np.array(r["state"]), r["epoch_jd_tdb"])
        try:
            a, obs = orbit.fit(mine, start, "A", sigma)
            b, _ = orbit.fit(mine, start, "B", sigma)
        except (ArithmeticError, np.linalg.LinAlgError) as err:
            out[r["id"]] = dict(engines_agree=False, reasons=[f"no orbit through all sightings: {err}"])
            continue
        both = orbit.compare(a, b, obs)
        new_row = record(range(len(mine)), mine, a, vopt, sigma)
        why = new_row.pop("reasons")
        for k in ("index", "members", "stations", "dates", "nights", "arc_days"):  # these describe the reported sightings
            new_row.pop(k)
        out[r["id"]] = dict(engines_agree=both["agree"], comparison=both, reasons=why, sightings=len(mine), orbit=new_row)
    files = [write_json(run.path("confirm.json"), out)]
    if new:
        run.path("image_positions.80").write_text("\n".join(new) + "\n")
        files.append(run.path("image_positions.80"))
    run.finish("confirm", files, {})
    labels = Counter(r["label"] for r in candidates(run))
    return run.finish(
        "confirm", files, dict(refitted=len(out), agree=sum(x["engines_agree"] for x in out.values()), labels=dict(labels))
    )


def package(run: Run) -> dict:
    """One identification file per candidate, checked against the published rules. Name and e-mail stay blank."""
    trs, _, _ = _load(run)
    files, summary = [], {}
    for r in candidates(run):
        if not r["label"].startswith("candidate"):
            continue
        f = load_fit(r)
        mine = [trs[i] for i in r["index"]]
        s = orbit.summarise(f)
        gate = mpc.acceptance(mine, r["rms"], s.sigma, s.e, True)
        doc = mpc.identification([dict(tracklets=mine, fit=f)], "YOUR NAME", "YOUR E-MAIL")
        folder = run.path("package", r["id"])
        files.append(write_json(folder / "identification.json", doc))
        files.append(write_json(folder / "rules.json", gate))
        (folder / "sightings.80").write_text("\n".join(x for t in mine for x in t.lines) + "\n")
        files.append(folder / "sightings.80")
        summary[r["id"]] = gate["status"]
    return run.finish("package", files, summary)


def report(run: Run) -> dict:
    """RESULTS.md from the files alone, then the check of its words."""
    from .report import write

    rows = candidates(run)
    path = write(run, rows)
    bad = claims.lint(path.read_text(), rows)
    if bad:
        raise GateError(
            "RESULTS.md says more than the evidence: " + "; ".join(f"line {b['line']} '{b['words']}' ({b['why']})" for b in bad)
        )
    return run.finish("report", [path], dict(Counter(r["label"] for r in rows)))


STEP_FUNCTIONS = dict(scope=scope, intake=intake, calibrate=calibrate, search=search, vet=vetting, known=known_objects,
                      plan=plan, trial=close_trials, look=look, confirm=confirm, package=package, report=report)  # fmt: skip
