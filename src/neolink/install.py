"""Put the skills, agents and hooks where Claude Code finds them."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).parent
MARK = "-m neolink hook"


def hooks(python: str) -> dict:
    def entry(kind, matcher=None):
        row = {"hooks": [{"type": "command", "command": f'"{python}" -m neolink hook {kind}', "timeout": 20}]}
        return ({"matcher": matcher} if matcher else {}) | row

    return {"PreToolUse": [entry("guard", "Bash|Write|Edit|MultiEdit|NotebookEdit|WebFetch")], "Stop": [entry("stop")]}


def install(root: Path, with_hooks: bool = True) -> list[str]:
    """Copy into root/.claude. Files of other tools are not touched, and settings.json is merged, not replaced."""
    base = Path(root) / ".claude"
    f = base / "settings.json"
    old = (json.loads(f.read_text()) if f.exists() else {}) if with_hooks else {}  # a broken file stops here, nothing copied
    if not isinstance(old, dict) or not isinstance(old.get("hooks") or {}, dict):
        raise ValueError(f"{f} does not look like a settings file; nothing was changed")
    done = []
    for src in sorted((HERE / "skills").glob("*/SKILL.md")):
        dst = base / "skills" / src.parent.name / "SKILL.md"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        done.append(str(dst))
    for src in sorted((HERE / "agents").glob("*.md")):
        dst = base / "agents" / src.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        done.append(str(dst))
    if with_hooks:
        table = old["hooks"] = old.get("hooks") or {}
        for event, new in hooks(sys.executable).items():
            others = []
            for row in table.get(event) or []:  # take out our own earlier hooks one by one, leave the rest of the row
                kept = [h for h in row.get("hooks", []) if MARK not in h.get("command", "")]
                if kept or not row.get("hooks"):
                    others.append(row | {"hooks": kept} if "hooks" in row else row)
            table[event] = others + new
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(old, indent=2) + "\n")
        done.append(str(f))
    return done
