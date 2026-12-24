"""Shared builders for the test suite."""

from __future__ import annotations

import json
import shlex
import struct
import sys
from pathlib import Path
from typing import Any

from escm_bench.arena.runner import ShowdownArenaRunner

REF_BRIDGE = Path(__file__).with_name("ref_bridge.py")
REF_BRIDGE_CMD = shlex.join([sys.executable, str(REF_BRIDGE)])


def write_safetensors(path: Path, tensors: dict[str, tuple[list[int], list[float], str]]) -> None:
    """Write `{name: (shape, values, "F32" | "F16")}`."""
    header: dict[str, object] = {}
    payload = b""
    for name, (shape, vals, dtype) in tensors.items():
        blob = struct.pack(f"<{len(vals)}{ {'F32': 'f', 'F16': 'e'}[dtype] }", *vals)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(payload), len(payload) + len(blob)]}
        payload += blob
    h = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(h)) + h + payload)


def init_battle(runner: ShowdownArenaRunner, seed: list[int], p1: list[dict], p2: list[dict], **extra: Any) -> dict[str, Any]:
    """Start a fog-of-war battle; pass `mode="h2h"` for two externally controlled sides."""
    return runner._rpc({"cmd": "init", "seed": seed, "p1": p1, "p2": p2, "player_policy": "random", "fog_of_war": True, **extra})


def action_id(legal: list[dict[str, Any]], **match: Any) -> int:
    """ID of the first legal action whose fields equal `match`."""
    return next(a["id"] for a in legal if all(a.get(k) == v for k, v in match.items()))
