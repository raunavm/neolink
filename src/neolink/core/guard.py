"""Hooks for Claude Code: a guard before each tool call and a check before the agent stops.

The guard catches honest mistakes early and says why. The real protection is in the files: checksums, the lock, the
one-look marker and the chained ledger, which the programs check again whatever an agent did in between.
"""

from __future__ import annotations

import glob
import json
import re
import shlex
import sys
from pathlib import Path

STATE = {
    "run.json", "scope.json", "intake.json", "tracklets.80", "calibration.json", "links.json", "candidates.json", "known.json",
    "plan.json", "confirm.json", "trial.json", "trials.jsonl", "lock.json", "look.json", "look.started", "designations.json",
}  # fmt: skip
LEDGER = "looks.jsonl"
SUBMIT = r"minorplanetcenter\.net/(?:cgi-bin/|[^\s'\"]*submit(?!ted|ssion-format))"
MAIL = r"[\w.+-]+@(?:minorplanetcenter\.net|cfa\.harvard\.edu)"
MAILERS = {"mail", "mailx", "mutt", "sendmail", "msmtp", "swaks", "curl", "osascript"}
PREFIX = {"sudo", "command", "env", "time", "do", "then", "else", "elif", "nohup", "if", "while", "until", "!", "{"}
SEPARATORS = {";", "&&", "||", "|", "&", "(", ")", "\n"}


def _run_of(path: Path) -> Path | None:
    """The run folder a path lies in, if any."""
    return next((p for p in (path, *path.parents) if (p / "run.json").is_file()), None)


def _is_state(path: Path) -> bool:
    if path.name == LEDGER:
        return any(path.parent.glob("*/run.json"))
    return path.name in STATE and _run_of(path.parent) is not None


def _holds_state(path: Path) -> bool:
    """A state file, or a folder with one below it."""
    if _is_state(path):
        return True
    if not path.is_dir():
        return False
    return any(any(path.glob(p)) for p in ("run.json", "*/run.json", "*/*/run.json")) or (
        _run_of(path) is not None and any(_is_state(x) for x in path.rglob("*") if x.name in STATE)
    )


def _paths(word: str, cwd: Path) -> list[Path]:
    try:
        full = Path(word).expanduser()
        full = full if full.is_absolute() else cwd / full
        if any(c in word for c in "*?["):
            return [Path(x) for x in glob.glob(str(full))]
        return [full]
    except (OSError, RuntimeError, ValueError):
        return []


def _changes(command: str, cwd: Path) -> list[Path]:
    """Files and folders that a shell command would remove, move or write to. Plain commands only, no full shell."""
    lex = shlex.shlex(command.replace("\n", " ; "), posix=True, punctuation_chars=";&|()<>")
    lex.whitespace_split = True
    try:
        words = list(lex)
    except ValueError:  # unbalanced quotes, for example in a here-document
        return []
    out, part = [], []
    for w in [*words, ";"]:
        if w not in SEPARATORS:
            part.append(w)
            continue
        plain, k = [], 0
        while k < len(part):  # take out redirections
            if set(part[k]) <= set("<>&") and ">" in part[k] and k + 1 < len(part):
                out += _paths(part[k + 1], cwd)
                k += 2
            else:
                plain.append(part[k])
                k += 1
        part = []
        while plain and ("=" in plain[0] and "/" not in plain[0].split("=")[0] or plain[0] in PREFIX):
            plain = plain[1:]
        if not plain:
            continue
        name, args = Path(plain[0]).name, [a for a in plain[1:] if not a.startswith("-")]
        flags = [a for a in plain[1:] if a.startswith("-")]
        if name == "cd" and args:
            cwd = (_paths(args[0], cwd) or [cwd])[0]
        elif name in ("rm", "rmdir", "unlink", "truncate", "tee", "shred"):
            out += [p for a in args for p in _paths(a, cwd)]
        elif name in ("bash", "sh", "zsh") and args and any(re.fullmatch("-[a-z]*c", x) for x in flags):
            out += [p for a in args for p in _changes(a, cwd)]
        elif name in ("cp", "mv", "ln", "rsync", "install") and args:
            if name == "mv":  # what is moved away is gone
                out += [p for a in args[:-1] for p in _paths(a, cwd)]
            for p in _paths(args[-1], cwd):  # only the last one is written
                out += [p / Path(a).name for a in args[:-1]] if p.is_dir() else [p]
        elif name in ("sed", "perl") and any(f.startswith("-i") or (name == "perl" and "i" in f[1:4]) for f in flags):
            out += [p for a in args for p in _paths(a, cwd)]
        elif name == "dd":
            out += [p for a in args if a.startswith("of=") for p in _paths(a[3:], cwd)]
        elif name == "find" and args and ("-delete" in plain or "rm" in plain):
            wanted = plain[plain.index("-name") + 1] if "-name" in plain[:-1] else "*"
            out += [x for p in _paths(args[0], cwd) if p.is_dir() for x in p.rglob(wanted)]
    return out


def decide(call: dict) -> str | None:
    """Reason to refuse a tool call, or None."""
    tool, given = call.get("tool_name", ""), call.get("tool_input") or {}
    cwd = Path(call.get("cwd") or ".")
    if tool in ("Bash", "WebFetch"):
        text = str(given.get("command") or given.get("url") or "")
        reads = re.match(r"\s*(?:grep|rg|cat|less|head|tail|ls|echo)\b[^;|&]*$", text)
        mails = MAILERS & {Path(w).name for w in re.findall(r"[\w./-]+", text)}
        if (re.search(SUBMIT, text, re.I) and not reads) or (tool == "Bash" and mails and re.search(MAIL, text, re.I)):
            return ("Nothing is sent to the Minor Planet Center by a program. Give the person the file in package/ and the "
                    "web address; they send it under their own name.")  # fmt: skip
    if tool == "Bash" and any(_holds_state(p) for p in _changes(str(given.get("command", "")), cwd)):
        return ("The state files of a run are written by `neolink` only. To change an early choice, start a new run; "
                "to remove a whole run, ask the user to do it.")  # fmt: skip
    if tool in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
        path = Path(str(given.get("file_path") or given.get("notebook_path") or ""))
        path = path if path.is_absolute() else cwd / path
        if _is_state(path):
            return f"{path.name} is written by `neolink` only."
        if (path.parent / "lock.json").exists() and _run_of(path.parent) and path.name in ("config.json", "review.json"):
            return "This target is locked. Nothing about its test can change any more."
    return None


def open_steps(cwd: str) -> list[str]:
    out = []
    for f in Path(cwd or ".").glob("runs/*/run.json"):
        try:
            state = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        out += [f"{state['name']}: {k}" for k, v in state.get("steps", {}).items() if v.get("status") == "started"]
    return out


def main(kind: str) -> int:
    try:
        call = json.load(sys.stdin)
    except ValueError:
        return 0
    if kind == "guard":
        why = decide(call)
        if why:
            print(json.dumps({"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny",
                                                     "permissionDecisionReason": why}}))  # fmt: skip
    elif kind == "stop" and not call.get("stop_hook_active"):
        waiting = open_steps(call.get("cwd", ""))
        if waiting:
            print(json.dumps({"decision": "block", "reason": "These steps were started and not finished: " + "; ".join(waiting)
                              + ". Finish them, or tell the user plainly what stopped them."}))  # fmt: skip
    return 0
