"""What may be said about a link. Words follow from the evidence, not from hope."""

from __future__ import annotations

import re


def label(row: dict) -> tuple[str, list[str]]:
    """(label, what is missing for the next better one). `row` = a candidate with everything the run knows."""
    if row.get("reasons"):
        return "rejected", list(row["reasons"])
    if row.get("known_as"):
        return "known object", [f"already known as {row['known_as']}"]
    if row.get("designation"):
        return "designated by the MPC", []
    miss = []
    if not row.get("known_checked"):
        miss.append("no complete check against known asteroids")
    if not row.get("engines_agree"):
        miss.append("no second orbit program that agrees")
    seen = row.get("image") == "found"
    if not row.get("above_chance") and not seen:
        miss.append("links like this are expected by chance, and no image confirms it")
    if row.get("image") == "empty":
        miss.append("an image test that would have shown it did not")
    if row.get("image") == "undecided":
        miss.append("the image test was undecided")
    if row.get("image") == "not done":
        miss.append("its image test was planned and not done")
    if row.get("nights", 0) < 4 and not seen:
        miss.append("only three nights, and no image confirms it")
    if row.get("shares_member_with_other"):
        miss.append("one of its sightings is also claimed by another link")
    if miss:
        return "lead", miss
    if row.get("near_earth"):
        return "candidate near-Earth asteroid, linked by us", ["a designation by the Minor Planet Center"]
    return "candidate asteroid, linked by us", ["a designation by the Minor Planet Center"]


RULES = (
    (r"\bdiscover(?:y|ies|ed|s)?\b", "designated", "only the Minor Planet Center's designation makes a discovery"),
    (r"\bconfirmed (?:new )?(?:asteroid|object|neo|near-earth)", "designated", "nothing is confirmed before the MPC decides"),
    (r"\b(?:was|were|is|are) not (?:seen|there|present|visible)\b", "empty_look",
     "'not seen' needs a finished look with a measured recovery; otherwise say that it was not tested"),
    (r"\bhazardous\b", "never", "this program does not compute impact risk"),
    (r"\b(?:proves?|proven|certain(?:ly)?|definitely|guarantee[ds]?)\b", "never", "give the measured chance instead"),
    (r"\b(?:machine learning|ML|AI|neural network) (?:found|discovered|detected)", "never",
     "links are found by orbit computation; say what the agents did"),
)  # fmt: skip


def lint(text: str, rows=()) -> list[dict]:
    """Sentences that say more than the evidence. A line with '<!-- ok: reason -->' is passed over."""
    allowed = [str(r[k]) for r in rows if r.get("designation") for k in ("id", "designation") if r.get(k)]
    have = {"designated": False, "empty_look": any(r.get("image") == "empty" for r in rows),
            "never": False}  # fmt: skip
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        if re.search(r"<!--\s*ok:\s*\S", line):
            continue
        for pattern, needs, why in RULES:
            for m in re.finditer(pattern, line, re.I):
                before = line[max(0, m.start() - 25) : m.start()].lower()
                if needs == "designated" and any(x in line for x in allowed):  # the line names a designated object
                    continue
                if have[needs] or re.search(r"\b(not|no|never|nor|without|zero|0)\b[^.;]*$", before):
                    continue
                out.append(dict(line=n, words=m.group(0), why=why))
    return out
