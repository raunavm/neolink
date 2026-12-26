"""A run is a folder with one state file. Steps go in order, and each one records checksums of what it wrote."""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass
from pathlib import Path

from .files import now, read_json, sha256, write_json

STATE = "run.json"


@dataclass(frozen=True)
class Step:
    name: str
    does: str
    who: str  # which agent does it, or "program"
    optional: bool = False


STEPS = (
    Step("scope", "write down the question, the limits and the pass rules before any data are read", "you"),
    Step("intake", "read the sightings, measure the errors of each station, list what was dropped", "program"),
    Step("calibrate", "plant made-up asteroids in the real data and count how many the search returns", "program"),
    Step("search", "link the sightings and repeat the search on null skies", "program"),
    Step("vet", "full orbit for every link, then leave out one sighting at a time", "neolink-dynamicist"),
    Step("known", "compare every member with the catalogue of known asteroids", "neolink-identifier"),
    Step("plan", "rank the candidates and predict where archive images may show them", "neolink-dynamicist"),
    Step(
        "trial",
        "rehearse the image test at wrong places, get it reviewed, lock it",
        "neolink-imager, then neolink-reviewer",
        True,
    ),
    Step("look", "open the true place once", "program", True),
    Step("confirm", "second orbit program, new break tests, final labels", "neolink-dynamicist"),
    Step("package", "write the identification file for the Minor Planet Center; a person sends it", "you"),
    Step("report", "write the results and check every claim against the evidence", "neolink-reviewer"),
)
ORDER = [s.name for s in STEPS]


class GateError(RuntimeError):
    """The run does not allow this now. The message says why and what to do."""


class Run:
    def __init__(self, folder):
        self.dir = Path(folder)
        if not (self.dir / STATE).exists():
            raise GateError(f"no run in {self.dir}")
        self.state = read_json(self.dir / STATE)

    @classmethod
    def new(cls, root, name: str, data: str, tier: str = "quick", question: str = "") -> Run:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,60}", name):
            raise GateError("a run name may hold letters, digits, '-', '_' and '.'")
        folder = Path(root) / name
        if (folder / STATE).exists():
            raise GateError(f"run {name} exists already")
        write_json(folder / STATE, dict(name=name, data=str(Path(data).resolve()), data_sha256=sha256(data), tier=tier, question=question,
                                        created=now(), steps={}))  # fmt: skip
        return cls(folder)

    # --- state ---------------------------------------------------------------------------------------------------
    def path(self, *parts) -> Path:
        return self.dir.joinpath(*parts)

    def save(self) -> None:
        write_json(self.dir / STATE, self.state)

    def status(self, step: str) -> str:
        return self.state["steps"].get(step, {}).get("status", "open")

    def next(self) -> Step | None:
        return next((s for s in STEPS if self.status(s.name) not in ("done", "skipped")), None)

    def changed(self) -> list[str]:
        """Files of finished steps that are missing or differ from what the step wrote."""
        out = []
        for step, row in self.state["steps"].items():
            for name, want in row.get("outputs", {}).items():
                f = self.dir / name
                if not f.exists() or sha256(f) != want:
                    out.append(f"{name} (step {step})")
        return out

    # --- gates ---------------------------------------------------------------------------------------------------
    def begin(self, step: str) -> None:
        """Check the order, the checksums of everything before, and that no look depends on what would change."""
        if step not in ORDER:
            raise GateError(f"unknown step {step!r}; the steps are {', '.join(ORDER)}")
        waiting = [s for s in ORDER[: ORDER.index(step)] if self.status(s) not in ("done", "skipped")]
        if waiting:
            raise GateError(f"step {step} has to wait for: {', '.join(waiting)}")
        bad = self.changed()
        if bad:
            raise GateError("files were changed after their step had finished: " + "; ".join(bad))
        at = ORDER.index(step)
        if step == "scope" and self.state.get("limits_used"):
            raise GateError("the limits were fixed before the data were read and cannot change now; start a new run")
        looked = any(self.dir.glob("targets/*/look.started"))
        first = at
        if looked and at <= ORDER.index("plan"):
            if step != "known":
                raise GateError("an image has been looked at in this run; to change an earlier step, start a new run")
            first = ORDER.index("confirm")  # open questions to the catalogue may still be answered
        for s in ORDER[first:]:
            self.state["steps"].pop(s, None)
        if step != "scope":
            self.state["limits_used"] = True
        self.state["steps"][step] = dict(status="started", started=now())
        self.save()

    def do(self, step: str, work, **options) -> dict:
        """Begin a step and do its work. If the work is refused or fails, the state goes back to what it was."""
        before = copy.deepcopy(self.state)
        self.begin(step)
        try:
            return work(self, **options)
        except Exception:
            before["limits_used"] = self.state.get("limits_used", False)
            self.state = before
            self.save()
            raise

    def finish(self, step: str, outputs, summary: dict, status: str = "done") -> dict:
        row = self.state["steps"][step]
        names = [str(Path(o).relative_to(self.dir)) for o in outputs]
        row.update(status=status, finished=now(), outputs={n: sha256(self.dir / n) for n in names}, summary=summary)
        self.save()
        return summary

    def skip(self, step: str, reason: str) -> None:
        if not any(s.name == step and s.optional for s in STEPS):
            raise GateError(f"step {step} cannot be skipped")
        if not reason.strip():
            raise GateError("skipping needs a reason")
        if step == "look" and any(self.dir.glob("targets/*/look.started")):
            raise GateError("a look was started in this run; it cannot be skipped: neolink step RUN look")
        self.begin(step)
        self.finish(step, [], dict(reason=reason), "skipped")

    def table(self) -> str:
        rows = []
        for i, s in enumerate(STEPS, 1):
            rows.append(f"{i:2d}  {s.name:<10} {self.status(s.name):<8} {s.does}")
        return "\n".join(rows)
