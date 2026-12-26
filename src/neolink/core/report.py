"""The results page. Every number comes from a file of the run."""

from __future__ import annotations

from pathlib import Path

from .files import read_json
from .looks import LEDGER, spent


def write(run, rows: list[dict]) -> Path:
    scope, intake, cal, links = (read_json(run.path(f"{n}.json")) for n in ("scope", "intake", "calibration", "links"))
    good = [r for r in rows if r["label"] not in ("rejected", "known object")]
    out = [f"# Results of run {run.state['name']}", ""]
    if scope["question"]:
        out += [f"Question: {scope['question']} <!-- ok: the user's words -->", ""]
    out += [
        f"- Data: {intake['tracklets']} sets of sightings, {intake['first']} to {intake['last']}, "
        f"{len(intake['stations'])} stations.",
        f"- Search strength: {cal['passed']} of {cal['planted']} planted asteroids came back ({cal['completeness_all']:.0%}); "
        f"{cal['completeness']:.0%} of the {cal['in_reach']} that had three nights within {cal['gap_days']:g} days.",
        f"- Links: {len(links['links'])} in the real sky, found from {links['real_finds']} starting points. The same search on a "
        f"sky without real links: {links['null_finds']:.0f} starting points (the worse of {len(links['nulls'])} null skies).",
    ]
    if links["capped"]:
        out.append(f"- The search is incomplete: {links['capped']} starting points reached a size limit.")
    looks = sorted(run.path("targets").glob("*/look.started")) if run.path("targets").exists() else []
    if looks:
        tries = sum(len((d / "trials.jsonl").read_text().splitlines()) for d in {x.parent for x in looks})
        out.append(f"- Image tests: {len(looks)}, after {tries} trials. Chance of a false hit in all looks so far: below "
                   f"{spent(run.dir.parent / LEDGER):.4f} (95 % limits added up).")  # fmt: skip
    for n, what in run.state["steps"].get("look", {}).get("summary", {}).items():
        if str(what).startswith("not looked at"):
            out.append(f"- Image test of {n} planned and not done ({what}).")
    out += ["", "## Objects", "", "| ID | Label | Nights | Arc (days) | q (au) | H | Size (m, 68 %) | Image | Still missing |",
            "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for r in good:
        d = r["size_m"]
        size = f"{d['median']:.0f} ({d['low']:.0f} to {d['high']:.0f})" if d["median"] else "unknown"
        out.append(f"| {r['id']} | {r['label']} | {r['nights']} | {r['arc_days']:.1f} | {r['q']:.4f} ± {r['sigma']['q']:.1g} | "
                   f"{r['H']:.1f} | {size} | {r['image'] or 'no test'} | {'; '.join(r['missing'])} |")  # fmt: skip
    if not good:
        out.append("| none | | | | | | | | |")
    out += ["", "Errors are one standard deviation from the orbit fit. Sizes come from brightness and an assumed range of "
            "surface albedos, not from a measurement.", "", "## Refused", ""]  # fmt: skip
    bad = [r for r in rows if r["label"] in ("rejected", "known object")]
    out += [f"- {r['id']}: {r['label']}; {'; '.join(r['missing'])}" for r in bad] or ["Nothing was refused."]
    path = run.path("RESULTS.md")
    path.write_text("\n".join(out) + "\n")
    return path
