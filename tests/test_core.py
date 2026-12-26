import json

import pytest

from neolink.astro.obs80 import Tracklet, read_file
from neolink.core import claims, guard, looks, mpc, net
from neolink.core.files import digest, read_json, sha256, write_json
from neolink.core.run import GateError, Run
from neolink.install import install


@pytest.fixture
def run(tmp_path):
    f = tmp_path / "x.80"
    f.write_text("\n")
    return Run.new(tmp_path / "runs", "r1", str(f))


def done(run, step, text="1"):
    run.begin(step)
    f = run.path(f"{step}.json")
    f.write_text(text)
    run.finish(step, [f], {})


# --- order and checksums ---------------------------------------------------------------------------------------------
def test_steps_keep_their_order(run):
    with pytest.raises(GateError, match="has to wait"):
        run.begin("search")
    done(run, "scope")
    done(run, "intake")
    assert run.next().name == "calibrate"


def test_changed_file_stops_the_run(run):
    done(run, "scope")
    run.path("scope.json").write_text("2")
    with pytest.raises(GateError, match="changed"):
        run.begin("intake")


def test_repeating_a_step_opens_the_later_ones(run):
    for s in ("scope", "intake", "calibrate"):
        done(run, s)
    done(run, "intake")
    assert run.status("calibrate") == "open"


def test_no_way_back_after_a_look(run):
    for s in ("scope", "intake"):
        done(run, s)
    (run.path("targets", "L0001")).mkdir(parents=True)
    run.path("targets", "L0001", "look.started").write_text("x")
    with pytest.raises(GateError, match="new run"):
        run.begin("intake")


def test_only_optional_steps_can_be_skipped(run):
    with pytest.raises(GateError):
        run.skip("scope", "no time")


# --- the look --------------------------------------------------------------------------------------------------------
ROW = dict(members=["a"], state=[0] * 6, cov=[[0]], epoch_jd_tdb=0, H=20, id="L0001")


class Fake(looks.Target):
    """The locks and the ledger are real; the image work is replaced."""

    def field(self, blind):
        class F:
            def trial(_, seed):
                return dict(ready=True, reasons=[], limit95=0.01, recovery=0.9, coverage=1.0, false_hits=0, places=300)

            def look(_):
                return dict(verdict="empty", hits=[])

        return F()


@pytest.fixture
def target(tmp_path):
    d = tmp_path / "targets" / "L0001"
    d.mkdir(parents=True)
    (d / "a.fits").write_text("image")
    (d / "stars.csv").write_text("1,2,3")
    write_json(d / "config.json", dict(author="A", images=[dict(name="a", file="a.fits")], stars="stars.csv"))
    return Fake(d, ROW, tmp_path / "looks.jsonl", 0.015)


def review(t, **over):
    write_json(t.file("review"), dict(reviewer="B", verdict="PASS", trials=t.trials(), config_sha256=sha256(t.file("config")),
                                      trial_sha256=sha256(t.file("trial"))) | over)  # fmt: skip


def test_one_look_and_no_second(target):
    with pytest.raises(GateError, match="no lock"):
        target.look()
    target.trial()
    with pytest.raises(GateError, match="review"):
        target.lock()
    review(target)
    target.lock()
    assert target.look()["verdict"] == "empty"
    with pytest.raises(GateError):
        target.look()
    target.file("look").unlink()  # removing the answer does not give a second look
    with pytest.raises(GateError, match="looked at already"):
        target.look()


@pytest.mark.parametrize(
    "over",
    [
        dict(reviewer="a"),
        dict(reviewer=""),
        dict(verdict="FAIL"),
        dict(config_sha256="0"),
        dict(trial_sha256="0"),
        dict(trials=7),
    ],
)
def test_review_must_be_independent_and_exact(target, over):
    target.trial()
    review(target, **over)
    with pytest.raises(GateError):
        target.lock()


@pytest.mark.parametrize("name", ["a.fits", "stars.csv", "config.json", "trial.json", "review.json"])
def test_change_after_the_lock_stops_the_look(target, name):
    target.trial()
    review(target)
    target.lock()
    f = target.dir / name
    f.write_text(json.dumps(read_json(f) | {"seed": 5}) if name.endswith("json") else f.read_text() + " ")
    with pytest.raises(GateError, match="differs"):
        Fake(target.dir, ROW, target.ledger, target.budget).look()
    assert not (target.dir / "look.started").exists()


def test_changed_orbit_stops_the_look(target):
    target.trial()
    review(target)
    target.lock()
    with pytest.raises(GateError, match="differs"):
        Fake(target.dir, ROW | {"H": 21}, target.ledger, target.budget).look()


def test_budget_and_ledger(target):
    looks.record(target.ledger, dict(limit95=0.008))
    target.trial()
    review(target)
    with pytest.raises(GateError, match="budget"):
        target.lock()
    looks.record(target.ledger, dict(limit95=0.001))
    lines = target.ledger.read_text().splitlines()
    target.ledger.write_text(lines[0].replace("0.008", "0.001") + "\n" + lines[1] + "\n")
    with pytest.raises(GateError, match="edited"):
        looks.spent(target.ledger)


# --- words -----------------------------------------------------------------------------------------------------------
GOOD = dict(reasons=[], known_checked=True, engines_agree=True, above_chance=True, nights=5, near_earth=True)


def test_labels():
    assert claims.label(GOOD)[0].startswith("candidate near-Earth")
    for worse in (dict(known_checked=False), dict(engines_agree=False), dict(above_chance=False), dict(nights=3), dict(image="empty"),
                  dict(shares_member_with_other=True)):  # fmt: skip
        assert claims.label(GOOD | worse)[0] == "lead", worse
    assert claims.label(GOOD | dict(nights=3, image="found"))[0].startswith("candidate")
    assert claims.label(GOOD | dict(known_as="Eros"))[0] == "known object"


def test_lint():
    assert claims.lint("We discovered an asteroid.")
    assert not claims.lint("We discovered 2026 AB1.", [dict(id="L0001", designation="2026 AB1")])
    assert claims.lint("We discovered L0002.", [dict(id="L0001", designation="2026 AB1")])
    assert not claims.lint("This is not a discovery.")
    assert claims.lint("It was not seen in the images.")
    assert not claims.lint("It was not seen in the images.", [dict(image="empty")])
    assert claims.lint("Our AI found three asteroids.")


# --- the MPC ---------------------------------------------------------------------------------------------------------
def tr(day, n=3):
    import numpy as np

    t = 59700.4 + day + np.arange(n) * 0.01
    return Tracklet(f"T{day}", "F51", t, t * 0 + 10, t * 0, t * 0 + 21)


@pytest.mark.parametrize("days, status", [((0, 5), "REJECT"), ((0, 1, 2), "REJECT"), ((0, 8, 20), "REJECT"), ((0, 4, 9), "PASS"),
                                          ((0, 5, 10, 20), "PASS"), ((0, 5, 10, 400), "REJECT"), ((0, 5, 10, 400, 402), "PASS")])  # fmt: skip
def test_acceptance_rules(days, status):
    assert mpc.acceptance([tr(d) for d in days], 0.1, dict(a=0.01, q=0.01, i=0.1, e=0.01), 0.3, True)["status"] == status


def test_identification_file(links):
    from neolink.astro import orbit

    trs = read_file(links / "W60-003.80")
    d = mpc.identification([dict(tracklets=trs, fit=orbit.fit(trs)[0])], "J. Doe", "x")
    k = d["links"]["link_0"]
    assert [len(x) for x in k["trksubs"]] == [3] * len(trs)
    assert len(k["orbit"]) == 7
    with pytest.raises(ValueError):
        mpc.identification([], "J. Doé", "x")


# --- the way out -----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("url", ["https://www.minorplanetcenter.net/submit", "http://ssd-api.jpl.nasa.gov/x", "https://example.org/",
                                 "https://data.minorplanetcenter.net/other", "https://ssd-api.jpl.nasa.gov.evil.org/"])  # fmt: skip
def test_other_addresses_are_refused(url):
    with pytest.raises(PermissionError):
        net.get(url)


def test_offline(tmp_path, monkeypatch):
    monkeypatch.setenv("NEOLINK_CACHE", str(tmp_path))
    with pytest.raises(net.Offline):
        net.get("https://ssd-api.jpl.nasa.gov/sb_ident.api", {"a": 1})


# --- hooks -----------------------------------------------------------------------------------------------------------
def test_guard(run, tmp_path):
    def bash(c):
        return guard.decide(dict(tool_name="Bash", tool_input=dict(command=c), cwd=str(tmp_path)))

    def edit(f):
        return guard.decide(dict(tool_name="Edit", tool_input=dict(file_path=str(f)), cwd=str(tmp_path)))

    d = run.path("targets", "L0001")
    d.mkdir(parents=True)
    (d / "look.started").write_text("")
    (d / "a.fits").write_text("")
    run.path("links.json").write_text("{}")
    (tmp_path / "runs" / "looks.jsonl").write_text("")
    refused = """curl -F file=@x.json https://www.minorplanetcenter.net/submit_ids
curl https://minorplanetcenter.net/cgi-bin/x.cgi
mail -s ids obs@minorplanetcenter.net < x.json
echo {} > runs/r1/run.json
rm runs/r1/targets/L0001/look.started
rm -rf runs/r1
rm -rf runs
rm -rf runs/r1/targets/L0001
cd runs && rm -r r1
rm runs/looks*
mv runs/r1 runs/old
find runs -name look.started -delete
sed -i '' s/a/b/ runs/looks.jsonl
perl -pi -e s/a/b/ runs/r1/links.json
cp x.json runs/r1/links.json
mv run.json runs/r1/
for i in 1; do rm -rf runs/r1; done
if true; then rm runs/r1/run.json; fi
bash -c "rm -rf runs/r1"
bash -lc "rm -rf runs/r1"
nohup rm -rf runs/r1
bash -euo pipefail -c "rm -rf runs/r1"
if false; then ls; elif rm -r runs/r1; then ls; fi
ls; cat x | tee runs/r1/links.json"""
    allowed = """neolink step r1 intake
cat runs/r1/run.json 2>/dev/null
cat runs/r1/run.json > copy.txt
jq '.[] | select(.nights > 3)' runs/r1/links.json
cp runs/r1/links.json /tmp/x.json
npm run build > links.json
rm -f build/scope.json
rm runs/r1/targets/L0001/a.fits
mv b.fits runs/r1/targets/L0001/
neolink mpc-status runs/r1/package/L0001/sightings.80
grep -r submit_ids docs
curl https://docs.minorplanetcenter.net/identifications/submission-format
python -c 'print("it is")'"""
    for c in refused.splitlines():
        assert bash(c), c
    for c in allowed.splitlines():
        assert not bash(c), c
    assert edit(run.path("run.json")) and not edit(tmp_path / "notes.md")
    d = run.path("targets", "L1")
    d.mkdir(parents=True)
    assert not edit(d / "config.json")
    (d / "lock.json").write_text("{}")
    assert edit(d / "config.json")


def test_unfinished_step_is_mentioned_before_stopping(run, tmp_path):
    run.begin("scope")
    assert guard.open_steps(str(tmp_path)) == ["r1: scope"]


def test_install_keeps_what_was_there(tmp_path):
    f = tmp_path / ".claude" / "settings.json"
    mine = {"hooks": {"Stop": [{"hooks": [{"type": "command", "command": "mine"}]}]}, "model": "opus"}
    write_json(f, mine)
    install(tmp_path)
    install(tmp_path)
    s = read_json(f)
    assert s["model"] == "opus"
    assert [h["hooks"][0]["command"] for h in s["hooks"]["Stop"]][0] == "mine"
    assert len(s["hooks"]["Stop"]) == 2 and len(s["hooks"]["PreToolUse"]) == 1
    assert (tmp_path / ".claude/skills/find-asteroids/SKILL.md").exists()


def test_digest_ignores_layout():
    assert digest({"a": 1, "b": [1, 2]}) == digest({"b": [1, 2], "a": 1})


def test_install_keeps_a_neighbour_in_the_same_row(tmp_path):
    f = tmp_path / ".claude" / "settings.json"
    install(tmp_path)
    s = read_json(f)
    s["hooks"]["Stop"][0]["hooks"].append({"type": "command", "command": "my-own-check"})
    write_json(f, s)
    install(tmp_path)
    assert "my-own-check" in f.read_text() and f.read_text().count("neolink hook stop") == 1


# --- found by an independent review ----------------------------------------------------------------------------------
def test_limits_cannot_change_after_the_data(run):
    done(run, "scope")
    done(run, "scope")  # still allowed
    done(run, "intake")
    with pytest.raises(GateError, match="new run"):
        run.begin("scope")


def test_failed_work_does_not_erase_progress(run):
    for s in ("scope", "intake", "calibrate"):
        done(run, s)

    def bad(_):
        raise GateError("no")

    with pytest.raises(GateError):
        run.do("intake", bad)
    assert run.status("calibrate") == "done"


def test_catalogue_can_be_asked_again_after_a_look(run):
    for s in ("scope", "intake", "calibrate", "search", "vet", "known", "plan", "trial", "look", "confirm"):
        done(run, s)
    d = run.path("targets", "L0001")
    d.mkdir(parents=True)
    (d / "look.started").write_text("x")
    done(run, "known")
    assert run.status("look") == "done" and run.status("confirm") == "open"
    with pytest.raises(GateError):
        run.begin("plan")


def _copy(target, tmp_path, run_name):
    import shutil

    d = tmp_path / run_name / "targets" / target.dir.name
    shutil.copytree(target.dir, d)
    return Fake(d, ROW, target.ledger, target.budget)


ROW2 = ROW | dict(members=["a", "b", "c"])


def test_same_object_in_the_same_image_only_once_in_all_runs(target, tmp_path):
    first = Fake(target.dir, ROW2, target.ledger, 1.0)
    again = _copy(first, tmp_path, "r2")
    for t in (first, again):
        t.row, t.budget = ROW2, 1.0
        t.trial()
        review(t)
        t.lock()
    first.look()
    with pytest.raises(GateError, match="no second look"):
        again.look()


def test_locks_reserve_their_part_of_the_budget(target, tmp_path):
    other = _copy(target, tmp_path / "x", "r2")
    a, b = Fake(tmp_path / "x/r2/targets/L0001", ROW, tmp_path / "x/looks.jsonl", 0.015), None
    a.trial()
    review(a)
    a.lock()
    b = Fake(_copy(other, tmp_path / "x", "r3").dir, ROW, tmp_path / "x/looks.jsonl", 0.015)
    b.file("lock").unlink()
    with pytest.raises(GateError, match="promised"):
        b.lock()


@pytest.fixture
def two_targets(run, monkeypatch):
    """A run with two locked targets in step look."""
    from neolink.core import steps

    for s in ("scope", "intake", "calibrate", "search", "vet", "known", "plan"):
        done(run, s)
    ledger, made = run.dir.parent / looks.LEDGER, {}
    for n in ("L0001", "L0002"):
        d = run.path("targets", n)
        d.mkdir(parents=True)
        (d / "a.fits").write_text(n)
        (d / "stars.csv").write_text("1,2,3")
        write_json(d / "config.json", dict(author="A", images=[dict(name="a", file="a.fits")], stars="stars.csv"))
        made[n] = Fake(d, ROW | dict(members=[n]), ledger, 0.025)
    monkeypatch.setattr(steps, "target", lambda r, n: made[n])
    run.begin("trial")
    for t in made.values():
        t.trial()
        review(t)
        t.lock()
    steps.close_trials(run)
    return made


def test_a_refused_target_does_not_hold_up_the_run(run, two_targets):
    from neolink.core import steps

    (run.path("targets", "L0002") / "a.fits").write_text("changed")
    out = run.do("look", steps.look)
    assert out["L0001"] == "empty" and out["L0002"].startswith("not looked at")
    assert run.status("look") == "done" and not (run.path("targets", "L0002") / "look.started").exists()
    assert two_targets["L0001"]._promised() == 0
    (run.path("targets", "L0002") / "a.fits").write_text("L0002")  # the locked file is back: its look is still there
    assert run.do("look", steps.look) == dict(L0001="empty", L0002="empty")
    assert looks.spent(run.dir.parent / looks.LEDGER) == 0.02


def test_a_missing_file_does_not_hold_up_the_run(run, two_targets):
    from neolink.core import steps

    (run.path("targets", "L0001") / "stars.csv").unlink()
    out = run.do("look", steps.look)
    assert out["L0001"].startswith("not looked at") and out["L0002"] == "empty"
    row = GOOD | dict(id="L0001", members=["a"], index=[0])
    write_json(run.path("known.json"), {})
    write_json(run.path("candidates.json"), [row, row | dict(id="L0002")])
    a, b = steps.candidates(run)
    assert (a["label"], a["image"], b["image"]) == ("lead", "not done", "empty")
    assert "its image test was planned and not done" in a["missing"]


def test_two_runs_cannot_look_at_the_same_moment(run, two_targets):
    import threading
    import time

    a, b = two_targets.values()
    a.budget = b.budget = 0.015  # enough for one look
    first = a._seen_before
    a._seen_before = lambda: (time.sleep(0.5), first())
    got = []

    def go(t):
        try:
            got.append(t.look()["verdict"])
        except GateError as err:
            got.append(str(err))

    both = [threading.Thread(target=go, args=(t,)) for t in (a, b)]
    for x in both:
        x.start()
        time.sleep(0.1)
    for x in both:
        x.join()
    assert sorted(got) == ["empty", "the false-hit budget is used up"]


def test_locks_are_counted_again_after_an_earlier_step(run, two_targets):
    from argparse import Namespace

    from neolink import cli

    done(run, "plan")
    assert run.status("trial") == "open"
    args = Namespace(root=str(run.dir.parent), run=run.dir.name, step="trial", target=None, skip=None, lock=False, options=None)
    cli.cmd_step(args)
    assert Run(run.dir).state["steps"]["trial"]["summary"] == dict(L0001="locked", L0002="locked")


def test_an_edited_ledger_stops_the_look(run, two_targets):
    from neolink.core import steps

    (run.dir.parent / looks.LEDGER).write_text('{"before": "x", "limit95": 0}\n')
    with pytest.raises(GateError, match="edited"):
        run.do("look", steps.look)
    assert run.status("look") == "open"


def test_a_skipped_look_gives_its_budget_back(run, two_targets):
    other = _copy(two_targets["L0001"], run.dir.parent, "r9")
    assert other._promised() == 0.02
    run.skip("look", "images withdrawn")
    assert other._promised() == 0


def test_one_link_alone_is_never_above_chance():
    from neolink.core import steps

    empty = dict(nulls=dict(a=dict(by_size={}), b=dict(by_size={})), scale=1.0)
    assert 4 < 3 * steps._null_finds(empty, 4) <= 12
    some = dict(nulls=dict(a=dict(by_size={"3": 2, "4": 1}), b=dict(by_size={"3": 1})), scale=2.0)
    assert steps._null_finds(some, 3) == 12


def test_a_very_long_link_is_not_weaker_than_a_short_one():
    from neolink.core import steps

    def answer(null, *links):
        good = [dict(members=["x"] * n, finds=f) for n, f in links]
        steps._above_chance(dict(nulls=dict(a=dict(by_size=null)), scale=1.0), good, 3.0)
        return [r["above_chance"] for r in good]

    many = [(4, 4)] * 10
    assert answer({}, *many, (14, 25)) == [True] * 11
    assert answer({"14": 9}, *many, (14, 25))[-1] is False  # a null sky has one that long as well
    sampled = [dict(members=["x"] * n, finds=f) for n, f in [*many, (14, 25)]]
    steps._above_chance(dict(nulls=dict(a=dict(by_size={})), scale=2.0), sampled, 3.0)
    assert not sampled[-1]["above_chance"]  # "none seen" in half a null sky is weak
    assert answer({}, (14, 14)) == [False]  # alone, with no group to belong to
    assert answer({"3": 40}, *[(3, 1)] * 30, (6, 6)) == [False] * 31


def test_a_wrong_target_reopens_nothing(sky_run):
    from argparse import Namespace

    from neolink import cli

    before = (sky_run / "run.json").read_text()
    args = Namespace(root=str(sky_run.parent), run="s", step="trial", target="L9999", skip=None, lock=False)
    r = Run(sky_run)
    for s in ("known", "plan"):
        r.state["steps"][s] = dict(status="done", outputs={})
    r.state["steps"]["trial"] = r.state["steps"]["look"] = dict(status="skipped", outputs={})
    r.save()
    ready = (sky_run / "run.json").read_text()
    with pytest.raises(GateError, match="not a candidate"):
        cli.cmd_step(args)
    row = read_json(sky_run / "candidates.json")[0]["id"]
    d = sky_run / "targets" / row
    d.mkdir(parents=True)
    write_json(d / "config.json", dict(author="A"))
    write_json(d / "lock.json", {})
    args.target = row
    with pytest.raises(GateError, match="locked already"):
        cli.cmd_step(args)
    (d / "lock.json").unlink()
    (d / "config.json").unlink()
    d.rmdir()
    after = (sky_run / "run.json").read_text()
    (sky_run / "run.json").write_text(before)
    assert after == ready


def test_no_known_object_near_is_an_answer(monkeypatch):
    import numpy as np

    from neolink.core import known

    asked = []

    def answer(url, q, **_):
        asked.append(q)
        return {"warning": "no matching records", "observer": {}}

    monkeypatch.setattr(net, "get", answer)
    t = 60650 + np.array([1 - 1e-6, 1.01])  # 0.09 s before midnight
    assert known.match(Tracklet("x", "G96", t, t * 0 + 80, t * 0 + 17, t * 0 + 20)) is None
    assert asked[0]["obs-time"].endswith("_00:00:00")
    monkeypatch.setattr(net, "get", lambda *a, **k: {"something": "else"})
    with pytest.raises(net.Offline, match="unexpected"):
        known.match(Tracklet("x", "G96", t, t * 0 + 80, t * 0 + 17, t * 0 + 20))


def test_a_moved_run_keeps_its_lock(target, tmp_path):
    target.trial()
    review(target)
    target.lock()
    assert _copy(target, tmp_path, "moved").look()["verdict"] == "empty"


def test_every_trial_is_on_record(target):
    target.trial()
    target.trial()
    review(target, trials=1)
    with pytest.raises(GateError, match="2 trials"):
        target.lock()


def test_a_broken_look_is_used_up_and_undecided(target):
    class Stops(Fake):
        def field(self, blind):
            if not blind:
                raise KeyboardInterrupt
            return super().field(blind)

    t = Stops(target.dir, ROW, target.ledger, target.budget)
    t.trial()
    review(t)
    t.lock()
    with pytest.raises(KeyboardInterrupt):
        t.look()
    with pytest.raises(GateError, match="looked at already"):
        target.look()
    assert target.broken_off()["verdict"] == "undecided"
    assert looks.spent(target.ledger) == 0.01


def test_one_hawaiian_night_is_one_night():
    from neolink.astro.obs80 import count_nights

    def at(code, mjd):
        import numpy as np

        t = mjd + np.arange(3) * 0.01
        return Tracklet("x", code, t, t * 0, t * 0, t * 0)

    assert count_nights([at("F52", 59700.45), at("F51", 59700.55)]) == 1
    assert count_nights([at("F52", 59700.45), at("F51", 59701.40), at("G96", 59703.3)]) == 3


def test_questions_end_with_a_refusal(run, monkeypatch, sky_run):
    from neolink.core import known, steps

    asked = []

    def refuse(t):
        asked.append(t)
        raise net.Refused("503")

    monkeypatch.setattr(known, "match", refuse)
    r = Run(sky_run)
    out = r.do("known", steps.known_objects)
    assert len(asked) == 1 and out["checked"] == 0 and out["stopped"]
    assert {x["label"] for x in steps.candidates(r)} == {"lead"}


@pytest.fixture(scope="module")
def sky_run(tmp_path_factory):
    """A small run up to step vet."""
    from neolink.core import steps
    from neolink.search import simulate

    root = tmp_path_factory.mktemp("sky")
    trs, _ = simulate.sky(simulate.SkyOptions(neos=5, main_belt=100, noise=100, seed=2))
    (root / "sky.80").write_text("\n".join(x for t in trs for x in t.lines) + "\n")
    r = Run.new(root / "runs", "s", str(root / "sky.80"), question="What can be discovered here?")
    r.do("scope", steps.scope, link=dict(q_max=1.4), plants=10)
    for s in ("intake", "calibrate", "search", "vet"):
        r.do(s, steps.STEP_FUNCTIONS[s])
    return r.dir


def test_scope_merges_single_entries(sky_run):
    s = read_json(sky_run / "scope.json")["link"]
    assert (s["q_max"], s["gap"], s["window"]) == (1.4, 31.0, 45.0)


def test_final_labels_use_the_final_orbit_and_repeat_the_same(sky_run):
    from neolink.core import steps

    r = Run(sky_run)
    rows = steps.candidates(r)
    answers = write_json(sky_run / "a.json", {m: "" for x in rows for m in x["members"]})
    r.do("known", steps.known_objects, answers=str(answers))
    r.do("plan", steps.plan, top=1)
    r.skip("trial", "test")
    r.skip("look", "test")
    r.do("confirm", steps.confirm)
    first = [x["label"] for x in steps.candidates(r)]
    r.do("confirm", steps.confirm)
    assert first == [x["label"] for x in steps.candidates(r)]
    c = read_json(sky_run / "confirm.json")
    k = next(iter(c))
    c[k]["orbit"] |= dict(near_earth=False, q=1.42)
    write_json(sky_run / "confirm.json", c)
    row = next(x for x in steps.candidates(r) if x["id"] == k)
    assert row["q"] == 1.42 and "near-Earth" not in row["label"]


def test_a_question_with_a_big_word_does_not_block_the_report(sky_run):
    from neolink.core import report, steps

    r = Run(sky_run)
    rows = steps.candidates(r)
    assert not claims.lint(report.write(r, rows).read_text(), rows)


def test_only_real_objects_can_be_designated(sky_run):
    from neolink.core import steps

    r = Run(sky_run)
    with pytest.raises(GateError):
        steps.designate(r, "L9999", "2026 AB1")
    steps.designate(r, "L0001", "2026 AB1")
    assert steps.candidates(r)[0]["designation"] == "2026 AB1"
    (sky_run / "designations.json").unlink()
