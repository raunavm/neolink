"""One look per place: review, lock, look, and a ledger that adds up the chance of a false hit."""

from __future__ import annotations

import fcntl
import json
from contextlib import contextmanager
from dataclasses import fields
from pathlib import Path

import numpy as np

from ..imaging.exposure import Exposure
from ..imaging.search import Field, Rule, predict
from ..search.vet import load_fit
from .files import digest, now, read_json, sha256, write_json
from .run import GateError

LEDGER = "looks.jsonl"  # beside the runs, shared by all of them
TRIALS = "trials.jsonl"  # in the folder of a target: every trial, also the discarded ones


def program_sum() -> str:
    """Checksum of the code that decides the answer."""
    root = Path(__file__).parents[1]
    return digest({str(p.relative_to(root)): sha256(p) for d in ("imaging", "astro") for p in sorted((root / d).glob("*.py"))}
                  | {"looks": sha256(__file__)})  # fmt: skip


class Target:
    """One candidate and its images: runs/<run>/targets/<id>/."""

    def __init__(self, folder, row: dict, ledger, budget: float):
        self.dir, self.row, self.ledger, self.budget = Path(folder), row, Path(ledger), budget
        if not self.file("config").exists():
            raise GateError(f"{self.file('config')} is missing: it lists the images, the star list and the author")
        self.cfg = read_json(self.file("config"))
        if not str(self.cfg.get("author", "")).strip():
            raise GateError("config.json needs an author")
        names = {f.name for f in fields(Rule)}
        extra = set(self.cfg.get("rule", {})) - names
        if extra:
            raise GateError(f"unknown rule entries: {', '.join(sorted(extra))}")
        self.rule = Rule(**self.cfg.get("rule", {}))

    def file(self, kind: str) -> Path:
        return self.dir / f"{kind}.json"

    def _images(self, kind: str) -> list[dict]:
        out = []
        for x in self.cfg.get(kind, []):
            y = dict(x)
            for k in ("file", "mask"):
                if y.get(k):
                    y[k] = str((self.dir / y[k]).resolve())
            out.append(y)
        return out

    def sums(self) -> dict:
        """Checksums of everything the answer depends on."""
        data = {f"{x['name']} {k}": sha256(x[k]) for kind in ("images", "comparisons") for x in self._images(kind)
                for k in ("file", "mask") if x.get(k)}  # fmt: skip
        keep = {k: self.row[k] for k in ("members", "state", "cov", "epoch_jd_tdb", "H")}
        return dict(config=sha256(self.file("config")), stars=sha256(self.dir / self.cfg["stars"]), images=digest(data),
                    orbit=digest(keep), program=program_sum())  # fmt: skip

    def field(self, blind: bool) -> Field:
        class Frame:
            def __init__(s, x):
                s.mjd, s.exptime, s.band, s.station = float(x["mjd"]), float(x["exptime"]), x.get("band", "r"), x["station"]

        images, fixed = self._images("images"), self._images("comparisons")
        if len(images) < self.rule.need:
            raise GateError(f"{len(images)} images, but a hit needs {self.rule.need}")
        if len({x["name"] for x in images + fixed}) < len(images + fixed):
            raise GateError("two images have the same name")
        pred = predict(load_fit(self.row), [Frame(x) for x in images], self.row["H"])
        stars = np.loadtxt(self.dir / self.cfg["stars"], delimiter=",", ndmin=2, comments="#")
        make = [lambda blank, x=x: Exposure.open(x, blank) for x in images + fixed]
        try:
            return Field(make[: len(images)], make[len(images) :], stars, pred, self.rule, blind)
        except ValueError as err:
            raise GateError(str(err)) from err

    # --- the four stages -------------------------------------------------------------------------------------------
    def trial(self) -> dict:
        if self.file("lock").exists():
            raise GateError("this target is locked; its trial cannot be repeated")
        if self.dir.joinpath("look.started").exists():
            raise GateError("this place has been looked at")
        sums = self.sums()
        out = self.field(blind=True).trial(self.cfg.get("seed", 0)) | dict(sums=sums, made=now())
        with open(self.dir / TRIALS, "a") as f:
            f.write(json.dumps({k: out[k] for k in ("made", "limit95", "false_hits", "places", "recovery", "coverage", "ready")
                                if k in out} | dict(rule=self.cfg.get("rule", {}), seed=self.cfg.get("seed", 0), config=sums["config"])) + "\n")  # fmt: skip
        out["trials"] = self.trials()
        write_json(self.file("trial"), out)
        return out

    def trials(self) -> int:
        f = self.dir / TRIALS
        return len(f.read_text().splitlines()) if f.exists() else 0

    def _identity(self) -> dict:
        images = [sha256(x["file"]) for x in self._images("images") if x.get("file")]
        return dict(sightings=sorted(self.row["members"]), images=sorted(images))

    def _seen_before(self) -> None:
        """The same object in the same image is one place, whatever the run is called."""
        me = self._identity()
        for r in rows(self.ledger):
            if len(set(r.get("sightings", ())) & set(me["sightings"])) >= 2 and set(r.get("images", ())) & set(me["images"]):
                raise GateError(f"this object was looked at in one of these images on {r['at']}; there is no second look")

    def _promised(self) -> float:
        """Limits of targets, in all runs that share the ledger, that are locked and still wait for their look."""
        total = 0.0
        for f in self.ledger.parent.glob("*/targets/*/lock.json"):
            state = f.parents[2] / "run.json"
            steps = read_json(state)["steps"] if state.exists() else {}
            if steps.get("look", {}).get("status") in ("done", "skipped"):
                continue  # given up; if that step is opened again, `look` itself checks what is left
            if f.parent.resolve() != self.dir.resolve() and not (f.parent / "look.started").exists():
                total += read_json(f.parent / "trial.json")["limit95"]
        return total

    def lock(self) -> dict:
        """Needs a trial that is ready and a review by somebody else that names exactly these files."""
        for kind, what in (("trial", "run the trial first"), ("review", "an independent review is needed")):
            if not self.file(kind).exists():
                raise GateError(f"{kind}.json is missing: {what}")
        t, r = read_json(self.file("trial")), read_json(self.file("review"))
        if not t["ready"]:
            raise GateError("the trial says no: " + "; ".join(t["reasons"]))
        if t["sums"] != self.sums():
            raise GateError("something changed since the trial; repeat it")
        if str(r.get("verdict")).upper() != "PASS":
            raise GateError("the reviewer did not pass it")
        if not str(r.get("reviewer", "")).strip() or r["reviewer"].strip().lower() == self.cfg["author"].strip().lower():
            raise GateError("the reviewer has to be named and cannot be the author")
        if r.get("config_sha256") != t["sums"]["config"] or r.get("trial_sha256") != sha256(self.file("trial")):
            raise GateError("the review is about other versions of config.json or trial.json")
        if r.get("trials") != self.trials():
            raise GateError(f"there were {self.trials()} trials; the review has to give that number after reading {TRIALS}")
        lock = dict(sums=t["sums"], trial=sha256(self.file("trial")), review=sha256(self.file("review")), made=now())
        with alone(self.ledger):
            self._seen_before()
            used = spent(self.ledger) + self._promised()
            if used + t["limit95"] > self.budget:
                raise GateError(
                    f"false-hit budget: {used:.4f} used or promised, this look costs {t['limit95']:.4f}, allowed {self.budget}"
                )
            write_json(self.file("lock"), lock, new=True)
        return lock

    def look(self) -> dict:
        """The one look. It is used up from the moment it starts, also when the program stops half way."""
        if not self.file("lock").exists():
            raise GateError("no lock, no look")
        if (self.dir / "look.started").exists():
            raise GateError("this place has been looked at already; there is no second look")
        lock, t = read_json(self.file("lock")), read_json(self.file("trial"))
        if lock["sums"] != self.sums() or any(lock[k] != sha256(self.file(k)) for k in ("trial", "review")):
            raise GateError("a file differs from the locked version; the look was not started")
        row = dict(run=self.dir.parents[1].name, target=self.dir.name, lock=sha256(self.file("lock")), limit95=t["limit95"])
        row |= self._identity()
        with alone(self.ledger):  # no other run may look between the check and the entry
            if spent(self.ledger) + t["limit95"] > self.budget:
                raise GateError("the false-hit budget is used up")
            self._seen_before()
            try:
                with open(self.dir / "look.started", "x") as f:
                    f.write(now() + "\n")
            except FileExistsError:
                raise GateError("this place has been looked at already; there is no second look") from None
            record(self.ledger, row | dict(at=now()))
        out = self.field(blind=False).look()
        out |= dict(
            limit95=t["limit95"], recovery=t["recovery"], coverage=t["coverage"], lock=sha256(self.file("lock")), at=now()
        )
        write_json(self.file("look"), out, new=True)
        return out

    def broken_off(self) -> dict:
        """The program stopped inside the look. The look is used up and has no answer."""
        t = read_json(self.file("trial"))
        out = dict(verdict="undecided", hits=[], reason="the program stopped during the look", limit95=t["limit95"], at=now())
        write_json(self.file("look"), out, new=True)
        return out


@contextmanager
def alone(ledger):
    """Only one program at a time may check the ledger and write to it."""
    Path(ledger).parent.mkdir(parents=True, exist_ok=True)
    with open(Path(ledger).with_suffix(".busy"), "a") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def rows(ledger) -> list[dict]:
    """Ledger lines. Each holds the checksum of the one before, so a removed or edited line shows."""
    ledger = Path(ledger)
    out, last = [], ""
    for line in ledger.read_text().splitlines() if ledger.exists() else []:
        r = json.loads(line)
        if r["before"] != last:
            raise GateError(f"{ledger} was edited: the chain breaks at line {len(out) + 1}")
        last = digest(r)
        out.append(r)
    return out


def spent(ledger) -> float:
    return float(sum(r["limit95"] for r in rows(ledger)))


def record(ledger, row: dict) -> None:
    old = rows(ledger)
    ledger = Path(ledger)
    ledger.parent.mkdir(parents=True, exist_ok=True)
    with open(ledger, "a") as f:
        f.write(json.dumps(row | {"before": digest(old[-1]) if old else ""}, sort_keys=True) + "\n")
