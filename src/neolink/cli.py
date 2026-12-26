"""Command line: neolink <command>. `neolink --help` lists them."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__


def _show(x) -> None:
    print(json.dumps(x, indent=1, default=str) if isinstance(x, (dict, list)) else x)


def _run(a):
    from .core.run import Run

    return Run(Path(a.root) / a.run)


def cmd_new(a):
    from .core.run import Run

    if not Path(a.data).exists():
        raise SystemExit(f"{a.data} does not exist")
    r = Run.new(a.root, a.run, a.data, a.tier, a.question)
    print(f"Run {a.run} made in {r.dir}. Next: neolink step {a.run} scope")


def cmd_status(a):
    from .core.looks import LEDGER, spent

    if not a.run:
        names = sorted(p.parent.name for p in Path(a.root).glob("*/run.json"))
        return print("\n".join(names) or "no runs yet")
    r = _run(a)
    print(r.table())
    n, bad = r.next(), r.changed()
    print(f"\nNext: {n.name} ({n.does}); done by: {n.who}" if n else "\nAll steps are finished.")
    print(f"False-hit budget used by all looks: {spent(r.dir.parent / LEDGER):.4f}")
    if bad:
        print("CHANGED after their step had finished: " + "; ".join(bad))


def cmd_step(a):
    from .core import steps
    from .core.files import read_json
    from .core.run import GateError

    r = _run(a)
    if a.skip:
        r.skip(a.step, a.skip)
        return print(f"{a.step} skipped: {a.skip}")
    if a.step == "trial" and a.target:  # work on one target inside the step
        if steps.target(r, a.target).file("lock").exists():  # refuse before anything is reopened
            raise GateError("this target is locked already; its trial cannot be repeated")
        if r.status("trial") != "started":
            r.begin("trial")
        return _show(steps.lock(r, a.target) if a.lock else steps.trial(r, a.target))
    if a.step == "trial" and r.status("trial") == "open" and any(r.dir.glob("targets/*/lock.json")):
        r.begin("trial")  # an earlier step was repeated; the locks are still there and only have to be counted again
    if a.step == "trial" and r.status("trial") != "started":
        raise GateError("name a target first: neolink step RUN trial --target ID")
    if a.step not in steps.STEP_FUNCTIONS:
        raise GateError(f"unknown step {a.step!r}")
    more = {}
    if a.step == "scope" and a.options:
        more = read_json(a.options)
    if a.step == "known":
        more = dict(answers=a.answers, top=a.top)
    if a.step == "plan":
        more = dict(top=a.top or 10, station=a.station)
    if a.step in ("search", "known") and sys.stderr.isatty():
        more["progress"] = lambda i, n: print(f"\r{i} of {n}", end="" if i < n else "\n", file=sys.stderr)
    work = steps.STEP_FUNCTIONS[a.step]
    _show(work(r) if a.step == "trial" else r.do(a.step, work, **more))
    n = r.next()
    print(f"Next: {n.name}" if n else "All steps are finished.")


def cmd_show(a):
    from .core import steps

    rows = steps.candidates(_run(a))
    if a.id:
        rows = [r for r in rows if r["id"] == a.id]
        return _show(rows[0] if rows else f"no record {a.id}")
    for r in rows:
        if a.all or r["label"] not in ("rejected", "known object"):
            print(f"{r['id']}  {r.get('nights', 0)} nights  q {r.get('q', float('nan')):.3f}  H {r.get('H', float('nan')):.1f}  "
                  f"{r['label']}  ({'; '.join(r['missing'])})")  # fmt: skip


def cmd_predict(a):
    """Where a candidate was in one image: place, motion, error ellipse and brightness."""
    from .astro import orbit
    from .core import steps
    from .search.vet import load_fit

    r = next((x for x in steps.candidates(_run(a)) if x["id"] == a.id), None)
    if r is None or "state" not in r:
        raise SystemExit(f"no orbit for {a.id}")
    e = orbit.ephemeris(load_fit(r), a.station, a.mjd)[0]
    e.pop("offsets")
    _show(e | dict(v=r["H"] + float(orbit.phase_law(e["r"], e["delta"], e["phase"]))))


def cmd_designate(a):
    """Record what the MPC decided. Only this turns a candidate into something with a designation."""
    from .core import steps

    steps.designate(_run(a), a.id, a.designation)
    print(f"{a.id} = {a.designation}. Write the report again: neolink step {a.run} report")


def cmd_fit(a):
    """Orbit of the sightings in a file, taken as one object, with both programs and the break tests."""
    from .astro import orbit
    from .astro.obs80 import read_file

    trs = read_file(a.file)
    f, obs = orbit.fit(trs)
    g, _ = orbit.fit(trs, (f.state, f.epoch), "B")
    s = orbit.summarise(f)
    h, dh = orbit.absolute_magnitude(f, trs)
    _show(dict(sightings=[(t.name, t.code, t.date) for t in trs], a=s.a, e=s.e, q=s.q, inc=s.inc, sigma=s.sigma, rms=f.rms,
               chi2=f.chi2, dof=f.dof, p_fit=s.p_fit, p_near_earth=s.p_neo, H=h, H_scatter=dh, size_m=orbit.size(h),
               second_program=orbit.compare(f, g, obs), leave_one_out=orbit.leave_one_out(trs, f)))  # fmt: skip


def cmd_rules(a):
    from .astro import orbit
    from .astro.obs80 import read_file
    from .core import mpc

    trs = read_file(a.file)
    f, _ = orbit.fit(trs)
    s = orbit.summarise(f)
    _show(mpc.acceptance(trs, f.rms, s.sigma, s.e, f.converged))


def cmd_mpc_status(a):
    from .core import mpc

    lines = [x for x in Path(a.file).read_text().splitlines() if len(x) == 80]
    _show({k: len(v) for k, v in mpc.status(lines).items()})


def cmd_lint(a):
    from .core import claims, steps

    bad = claims.lint(Path(a.file).read_text(), steps.candidates(_run(a)) if a.run else ())
    for b in bad:
        print(f"{a.file}:{b['line']}: '{b['words']}': {b['why']}")
    return 1 if bad else print("no claim goes beyond the evidence rules")


def cmd_demo(a):
    from . import demo

    s = demo.run(a.folder)
    return 0 if s["wrong"] == 0 and s["images_right"] else 1


def cmd_install(a):
    from .install import install

    for f in install(Path.home() if a.everywhere else Path(a.folder), not a.no_hooks):
        print(f)
    print("Start Claude Code in this folder and type: /find-asteroids <your sightings file>")


def cmd_hook(a):
    from .core import guard

    return guard.main(a.kind)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="neolink", description="Find asteroids in leftover sightings and test every claim.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    def add(name, func, text, *args, run=False):
        q = sub.add_parser(name, help=text, description=text)
        if run:
            q.add_argument("--root", default="runs", help="folder of the runs (default: runs)")
        for names, kw in args:
            q.add_argument(*names, **kw)
        q.set_defaults(func=func)

    name = (["run"], dict(help="name of the run"))
    file = (["file"], dict(help="sightings in the MPC 80-column format"))
    add(
        "demo",
        cmd_demo,
        "run everything on a made-up sky with a known answer",
        (["folder"], dict(nargs="?", default="neolink-demo")),
    )
    add("install", cmd_install, "add the skills, agents and hooks to Claude Code",
        (["folder"], dict(nargs="?", default=".")), (["--everywhere"], dict(action="store_true", help="for all projects")),
        (["--no-hooks"], dict(action="store_true")))  # fmt: skip
    add("new", cmd_new, "start a run", name, (["--data"], dict(required=True)),
        (["--tier"], dict(choices=["quick", "full"], default="quick")), (["--question"], dict(default="")), run=True)  # fmt: skip
    add("status", cmd_status, "steps, next step, changed files", (["run"], dict(nargs="?")), run=True)
    add("step", cmd_step, "do one step", name, (["step"], {}), (["--skip"], dict(metavar="REASON", default="")),
        (["--options"], dict(help="scope: JSON file with limits")), (["--answers"], dict(help="known: JSON file, no network")),
        (["--top"], dict(type=int, help="known, plan: only the first ones")), (["--station"], dict(default="W84", help="plan: MPC code of the camera")),
        (["--target"], dict(help="trial: candidate ID")), (["--lock"], dict(action="store_true", help="trial: lock the reviewed target")),
        run=True)  # fmt: skip
    add(
        "show",
        cmd_show,
        "candidates and their labels",
        name,
        (["id"], dict(nargs="?")),
        (["--all"], dict(action="store_true")),
        run=True,
    )
    add("predict", cmd_predict, "place of a candidate in one image", name, (["id"], {}), (["--station"], dict(required=True)),
        (["--mjd"], dict(type=float, required=True, help="UTC, middle of the exposure")), run=True)  # fmt: skip
    add("designate", cmd_designate, "record a designation given by the MPC", name, (["id"], {}), (["designation"], {}), run=True)
    add("fit", cmd_fit, "orbit and break tests for the sightings in a file", file)
    add("rules", cmd_rules, "check a link against the MPC's published acceptance rules", file)
    add("mpc-status", cmd_mpc_status, "ask the MPC what these sightings belong to now (reads only)", file)
    add("lint", cmd_lint, "find sentences that claim too much", (["file"], {}), (["--run"], {}), run=True)
    add("hook", cmd_hook, "used by Claude Code", (["kind"], dict(choices=["guard", "stop"])))
    return p


def main(argv=None) -> int:
    from .core.net import Offline
    from .core.run import GateError

    a = parser().parse_args(argv)
    try:
        return int(a.func(a) or 0)
    except (GateError, Offline, ArithmeticError, ValueError, OSError) as err:
        print(f"neolink: {err}", file=sys.stderr)
        return 2


def entry() -> None:
    raise SystemExit(main())
