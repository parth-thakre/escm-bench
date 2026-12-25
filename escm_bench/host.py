"""Host-side helpers shared by the arena, oracle, bridge and sandbox runners."""

from __future__ import annotations

import os
import secrets
from datetime import datetime, timezone
from pathlib import Path

PKG_ROOT = Path(__file__).resolve().parent
REPO_ROOT = PKG_ROOT.parent


def node_env() -> dict[str, str]:
    """Host environment with `NODE_PATH` pointing at the installed `pokemon-showdown` (trusted referees only)."""
    env = dict(os.environ)
    candidates = [env.get("ESCM_BENCH_NODE_MODULES")]
    candidates += [str(p) for p in (Path.cwd() / "node_modules", REPO_ROOT / "node_modules") if p.exists()]
    candidates.append(env.get("NODE_PATH"))
    paths = [c for c in candidates if c]
    if paths:
        env["NODE_PATH"] = os.pathsep.join(dict.fromkeys(paths))
    return env


def sanitized_env() -> dict[str, str]:
    """Minimal allowlisted environment for candidate subprocesses (strips host secrets/API keys)."""
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": "/tmp",
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "LC_ALL": os.environ.get("LC_ALL", "C.UTF-8"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
    }


def default_uid_gid() -> str:
    if hasattr(os, "getuid") and hasattr(os, "getgid"):
        return f"{os.getuid()}:{os.getgid()}"
    return "1000:1000"


def safe_label(label: str) -> str:
    """Model/bot label usable inside a run ID (and so a results file name)."""
    return label.replace("/", "_").replace(":", "_").replace(" ", "_")


def new_run_id(prefix: str) -> str:
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return f"{prefix}_{ts}_{secrets.token_hex(3)}"
