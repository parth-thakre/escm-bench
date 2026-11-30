"""Regression tests for referee log hygiene (arena fog-of-war log and oracle events tier)."""

from __future__ import annotations

import re

from escm_bench.arena.runner import ShowdownArenaRunner
from escm_bench.arena.scenarios import _mon
from escm_bench.oracle.diff_oracle import run_showdown_oracle

_HP_CMDS = {"switch", "drag", "replace", "-damage", "-heal", "-sethp"}
_HIDDEN_PREFIXES = ("|debug", "|raw", "|split")


def _hp_denominators(line: str) -> tuple[str, int] | None:
    """Return (side, denominator) for an HP-bearing line, or None."""
    parts = line.split("|")
    if len(parts) < 4 or parts[1] not in _HP_CMDS:
        return None
    m_side = re.match(r"^(p[12])[a-z]?:", parts[2])
    if not m_side:
        return None
    hp_idx = 4 if parts[1] in ("switch", "drag", "replace") else 3
    if len(parts) <= hp_idx:
        return None
    m_hp = re.match(r"^(\d+)/(\d+)", parts[hp_idx])
    if not m_hp:
        return None
    return m_side.group(1), int(m_hp.group(2))


def _hostile_teams() -> tuple[list[dict], list[dict]]:
    # Protect (success-chance debug), Toxic Orb / Leftovers / Poison Heal (item & ability handlers)
    # all produce `|debug|` lines in Showdown's Custom Game format, which runs with debug on.
    p1 = [
        _mon("Snorlax", "Snorlax", 50, ["Tackle", "Protect"], "Thick Fat", "Leftovers"),
        _mon("Gengar", "Gengar", 50, ["Shadow Ball", "Protect"], "Cursed Body", "Life Orb"),
    ]
    p2 = [
        _mon("Gliscor", "Gliscor", 50, ["Protect", "Earthquake"], "Poison Heal", "Toxic Orb"),
        _mon("Chansey", "Chansey", 50, ["Seismic Toss", "Protect"], "Natural Cure", "Eviolite"),
    ]
    return p1, p2


def test_arena_h2h_drops_debug_raw_and_splits_per_side() -> None:
    p1, p2 = _hostile_teams()
    runner = ShowdownArenaRunner()
    seen: dict[str, list[str]] = {"p1": [], "p2": []}
    try:
        r = runner._rpc({"cmd": "init", "mode": "h2h", "seed": [3, 1, 4, 1], "p1": p1, "p2": p2, "fog_of_war": True})
        assert r["ok"], r
        for _ in range(12):
            for side in ("p1", "p2"):
                seen[side].extend(r["states"][side]["recent_log"])
            if r["done"]:
                break
            actions = {}
            for side in r["pending_sides"]:
                legal = r["legal_actions"][side]
                # Alternate Protect and attacks to drive debug-heavy paths
                protect = [a for a in legal if a.get("move") == "protect"]
                attack = [a for a in legal if a.get("kind") == "move" and a.get("move") != "protect"]
                pick = (protect if (len(seen[side]) // 3) % 2 == 0 and protect else attack or legal)[0]
                actions[side] = pick["id"]
            r = runner._rpc({"cmd": "step", "actions": actions})
            assert r["ok"], r
    finally:
        runner.close()

    for side, lines in seen.items():
        own = side
        opp = "p2" if side == "p1" else "p1"
        assert lines, f"{side} saw no log lines"
        hp_lines = 0
        for line in lines:
            assert not line.startswith(_HIDDEN_PREFIXES), f"{side} received hidden line: {line}"
            hp = _hp_denominators(line)
            if hp is None:
                continue
            hp_lines += 1
            line_side, denom = hp
            if line_side == opp:
                # Opponent HP must only arrive as the public percentage copy of the split pair
                assert denom == 100, f"{side} saw exact opponent HP: {line}"
            elif line_side == own:
                # Own HP comes from the private copy (exact, level-50 max HP is never 100 here)
                assert denom != 100, f"{side} got the public copy for its own mon: {line}"
        assert hp_lines > 0


def test_arena_single_mode_recent_log_has_no_debug_or_raw() -> None:
    p1, p2 = _hostile_teams()
    runner = ShowdownArenaRunner()
    lines: list[str] = []
    try:
        r = runner._rpc({"cmd": "init", "seed": [9, 9, 9, 9], "p1": p1, "p2": p2, "player_policy": "random", "fog_of_war": True})
        assert r["ok"], r
        for i in range(10):
            lines.extend(r["state"]["recent_log"])
            if r["done"] or not r["legal_actions"]:
                break
            r = runner._rpc({"cmd": "step", "action_id": r["legal_actions"][i % len(r["legal_actions"])]["id"]})
            assert r["ok"], r
    finally:
        runner.close()
    assert lines
    for line in lines:
        assert not line.startswith(_HIDDEN_PREFIXES), line


def test_oracle_events_drop_debug_raw_and_keep_one_line_per_split() -> None:
    p1, p2 = _hostile_teams()
    case = {
        "id": "split_debug_hygiene",
        "format": "gen7customgame@@@!Team Preview",
        "seed": [5, 5, 5, 5],
        "p1": p1,
        "p2": p2,
        "choices": [
            ["move:tackle", "move:protect"],
            ["move:protect", "move:earthquake"],
            ["move:tackle", "move:earthquake"],
        ],
    }
    out = run_showdown_oracle([case])
    trace = out["traces"][0]
    assert "error" not in trace, trace
    all_events = [ev for step in trace["steps"] for ev in step["events"]]
    assert all_events
    for ev in all_events:
        assert not ev.startswith(_HIDDEN_PREFIXES), ev

    # Exactly one switch-in per side at battle start, and it is the secret (exact-HP) copy.
    init = trace["steps"][0]
    switches = [ev for ev in init["events"] if ev.startswith("|switch|")]
    assert len(switches) == 2, switches
    assert [o for o in init["order"] if o.startswith("switch")] == ["switch p1:Snorlax", "switch p2:Gliscor"]
    for ev in switches:
        hp = _hp_denominators(ev)
        assert hp is not None and hp[1] != 100, ev

    # Damage lines likewise appear once each, with exact HP.
    for ev in all_events:
        hp = _hp_denominators(ev)
        if hp is not None:
            assert hp[1] != 100, ev
