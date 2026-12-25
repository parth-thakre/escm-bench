"""Head-to-head determinism, seed-pinning, baseline reseeding, and per-battle/pillar error isolation tests."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path
from typing import Any

import pytest

import escm_bench.submission as submission_mod
from escm_bench.arena.bots import SEED_ENV_VAR, BotDecision, FirstLegalBot, HeuristicSnowballBot, RandomBot, SubprocessBot, TrainerBot
from escm_bench.arena.h2h import derive_battle_seed, run_head_to_head
from escm_bench.arena.runner import run_arena_suite
from escm_bench.contracts import Scorecard

FAKE_REFEREE = r'''
import json, sys
mode, legal = None, [{"id": 1, "kind": "move", "label": "a", "token": "move 1"}, {"id": 2, "kind": "move", "label": "b", "token": "move 2"}]
for line in sys.stdin:
    req = json.loads(line)
    if req["cmd"] == "init":
        sid = req["scenario"]["id"]
        if "crash" in sid: sys.exit(3)
        if "referr" in sid: print(json.dumps({"ok": False, "error": "simulated referee failure"}), flush=True); continue
        mode = req.get("mode")
        out = {"ok": True, "done": False, "pending_sides": ["p1", "p2"], "legal_actions": {"p1": legal, "p2": legal}, "states": {"p1": {}, "p2": {}}} if mode == "h2h" else {"ok": True, "done": False, "legal_actions": legal, "state": {}}
        print(json.dumps(out), flush=True)
    else:
        if "diemid" in sid: sys.exit(9)
        m = {"turn": 1, "winner": "p1" if req["actions"]["p1"] >= req["actions"]["p2"] else "p2", "p1_snowball_reward": 1.0, "p2_snowball_reward": 0.5, "p1_kos_inflicted": 1, "p2_kos_inflicted": 0} if mode == "h2h" else {"turn": 1, "winner": "AI", "ai_won": True, "player_kos": 1, "player_team_size": 6, "ai_kos": 0, "ai_team_size": 2, "blood_drawn": True, "multi_ko": False, "wiped": False, "snowball_reward": 3.0}
        print(json.dumps({"ok": True, "done": True, "metrics": m}), flush=True)
'''

SEED_ECHO_BOT = 'import json, os, sys\nfor line in sys.stdin:\n    print(json.dumps({"action_id": json.loads(line)["legal_actions"][0]["id"], "reason": "seed=" + os.environ.get("ESCM_BENCH_SEED", "none")}), flush=True)\n'


@pytest.fixture()
def fake_referee(tmp_path: Path) -> str:
    script = tmp_path / "fake_referee.py"
    script.write_text(FAKE_REFEREE)
    return shlex.join([sys.executable, str(script)])


def _scen_file(tmp_path: Path, ids: list[str]) -> Path:
    f = tmp_path / "scen.json"
    f.write_text(json.dumps([{"id": i, "p1": [], "p2": []} for i in ids]))
    return f


def test_secret_seeds_differ_and_stay_out_of_suite_key(tmp_path: Path, fake_referee: str) -> None:
    scen = _scen_file(tmp_path, ["a", "b"])
    c1, c2 = [run_head_to_head(FirstLegalBot(), HeuristicSnowballBot(), scenarios_file=scen, referee_cmd=fake_referee, seeds_per_scenario=2) for _ in range(2)]
    s1, s2 = c1.summary, c2.summary
    assert s1["seed_source"] == s2["seed_source"] == "secret" and isinstance(s1["base_seed"], int) and s1["base_seed"] != s2["base_seed"]
    assert [b["seed"] for b in c1.details["battles"]] != [b["seed"] for b in c2.details["battles"]]
    assert s1["suite_key"] == s2["suite_key"] and "seed:secret" in s1["suite_key"] and str(s1["base_seed"]) not in s1["suite_key"]


def test_battle_seeds_are_pinned_and_collision_free() -> None:
    slots = [(2001, 0, 0), (2002, 0, 0), (2001, 1, 0), (2001, 0, 1), (2001 + 65535, 0, 0)]
    seeds = [derive_battle_seed(*slot) for slot in slots]
    assert seeds[0] == [17006, 48072, 13532, 3517] and len({tuple(s) for s in seeds}) == len(slots) and all(1 <= w <= 65535 for s in seeds for w in s)


def test_override_reproduces_real_showdown_run_and_is_recorded() -> None:
    run = lambda seed: run_head_to_head(HeuristicSnowballBot(), HeuristicSnowballBot(), scenario_names=["route_ambush_2v6"], seeds_per_scenario=1, base_seed=seed)
    strip = lambda card: [{k: v for k, v in b.items() if k != "candidate_latencies_ms"} for b in card.details["battles"]]
    a, b, c = run(424242), run(424242), run(99)
    assert a.summary["base_seed"] == b.summary["base_seed"] == 424242 and a.summary["seed_source"] == "override"
    assert "seed:424242" in a.summary["suite_key"] and a.summary["suite_key"] == b.summary["suite_key"] != c.summary["suite_key"]
    assert strip(a) == strip(b) and a.summary["battles"] == 2 and a.summary["errored_battles"] == 0
    assert [x["seed"] for x in c.details["battles"]] != [x["seed"] for x in a.details["battles"]]


def test_subprocess_baseline_cmd_and_seed_env_sanitization(tmp_path: Path, fake_referee: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak")
    bot_py = tmp_path / "seed_bot.py"; bot_py.write_text(SEED_ECHO_BOT)
    bot = SubprocessBot(f"{sys.executable} {bot_py}")
    try:
        assert bot.choose_action({}, [{"id": 1}]).reason == "seed=none"
        bot.reseed(31337)
        assert bot.choose_action({}, [{"id": 1}]).reason == "seed=31337" and bot.extra_env == {SEED_ENV_VAR: "31337"}
        assert "OPENAI_API_KEY" not in (bot._child_env() or {})
    finally:
        bot.close()

    scen = _scen_file(tmp_path, ["a"])
    keys = {run_head_to_head(FirstLegalBot(), FirstLegalBot(), scenarios_file=scen, referee_cmd=fake_referee, seeds_per_scenario=1, base_seed=5).summary["suite_key"].replace(FirstLegalBot.name, "escm-reference")}
    for variant in ("x", "y"):
        card = run_head_to_head(FirstLegalBot(), SubprocessBot(f"{sys.executable} {bot_py} --{variant}", name="escm-reference"), scenarios_file=scen, referee_cmd=fake_referee, seeds_per_scenario=1, base_seed=5)
        assert card.summary["baseline_cmd"] == shlex.join([sys.executable, str(bot_py), f"--{variant}"])
        keys.add(card.summary["suite_key"])
    assert len(keys) == 3


def test_baseline_reseeding_and_candidate_seed_isolation(tmp_path: Path, fake_referee: str) -> None:
    legal = [{"id": i, "kind": "move", "label": f"(Normal, Physical) BP {bp}", "token": f"move {i}", "move": f"m{i}"} for i, bp in enumerate([80, 82, 84, 86, 88], start=1)]
    state: dict[str, Any] = {"ai_active": {"types": ["Fire"]}, "player_active": {"types": ["Water"]}}
    picks = lambda b: [b.choose_action(state, legal).action_id for _ in range(40)]
    assert set(picks(HeuristicSnowballBot())) == {5}
    a1, a2, b = HeuristicSnowballBot(), HeuristicSnowballBot(seed=1), HeuristicSnowballBot()
    a1.reseed(1); b.reseed(2)
    assert picks(a1) == picks(a2) != picks(b) and len(set(picks(a1))) > 1
    r1, r2 = RandomBot(), RandomBot(); r1.reseed(10); r2.reseed(11)
    assert picks(r1) != picks(r2)

    class Spy(FirstLegalBot):
        def __init__(self) -> None: self.seeds: list[int] = []
        def reseed(self, seed: int) -> None: self.seeds.append(seed)
    cand, base = Spy(), Spy()
    card = run_head_to_head(cand, base, scenarios_file=_scen_file(tmp_path, ["a"]), referee_cmd=fake_referee, seeds_per_scenario=1)
    assert base.seeds == [card.summary["base_seed"]] and cand.seeds == []


def test_h2h_and_arena_error_isolation_and_candidate_faults(tmp_path: Path, fake_referee: str) -> None:
    card = run_head_to_head(FirstLegalBot(), FirstLegalBot(), scenarios_file=_scen_file(tmp_path, ["ok1", "crash", "referr", "ok2"]), referee_cmd=fake_referee, seeds_per_scenario=1, base_seed=1)
    s = card.summary
    assert (s["battles_attempted"], s["errored_battles"], s["battles"], s["candidate_fault_battles"], s["candidate_win_rate_pct"]) == (8, 4, 4, 0, 50.0)
    assert [b["scenario_id"] for b in card.details["battles"] if b["error"] is None] == ["ok1", "ok1", "ok2", "ok2"]

    arena = run_arena_suite(FirstLegalBot(), scenarios_file=_scen_file(tmp_path, ["ok1", "crash", "ok2"]), referee_cmd=fake_referee, seeds_per_scenario=1)
    assert (arena.summary["battles"], arena.summary["errored_battles"], arena.summary["snowball_reward_mean"]) == (2, 1, 3.0)

    class Flaky(TrainerBot):
        name, calls = "flaky", 0
        def choose_action(self, state: dict[str, Any], legal_actions: list[dict[str, Any]]) -> BotDecision:
            self.calls += 1
            if self.calls == 1: raise ValueError("candidate exploded")
            return BotDecision(action_id=int(legal_actions[0]["id"]))
    flaky = run_head_to_head(Flaky(), FirstLegalBot(), scenarios_file=_scen_file(tmp_path, ["ok1"]), referee_cmd=fake_referee, seeds_per_scenario=1, base_seed=1)
    assert flaky.summary["candidate_fault_battles"] == 1 and flaky.summary["errored_battles"] == 0 and flaky.summary["candidate_legality_pct"] < 100.0

    scen, ghost = _scen_file(tmp_path, ["ok1"]), str(tmp_path / "no_such_bot")
    c_miss = run_head_to_head(SubprocessBot(ghost, timeout_sec=2.0), FirstLegalBot(), scenarios_file=scen, referee_cmd=fake_referee, seeds_per_scenario=1, base_seed=1)
    b_miss = run_head_to_head(FirstLegalBot(), SubprocessBot(ghost, timeout_sec=2.0), scenarios_file=scen, referee_cmd=fake_referee, seeds_per_scenario=1, base_seed=1)
    assert c_miss.summary["candidate_fault_battles"] == 2 and c_miss.summary["candidate_win_rate_pct"] == 0.0 and b_miss.summary["errored_battles"] == 2 and b_miss.summary["battles"] == 0

    scen_die = _scen_file(tmp_path, ["ok1", "diemid"])
    die_h2h = run_head_to_head(FirstLegalBot(), FirstLegalBot(), scenarios_file=scen_die, referee_cmd=fake_referee, seeds_per_scenario=1, base_seed=1)
    die_arena = run_arena_suite(FirstLegalBot(), scenarios_file=scen_die, referee_cmd=fake_referee, seeds_per_scenario=1)
    assert die_h2h.summary["errored_battles"] == 0 and die_h2h.summary["candidate_fault_battles"] == 2
    assert die_arena.summary["errored_battles"] == 0 and die_arena.summary["candidate_fault_battles"] == 1 and die_arena.summary["snowball_reward_mean"] == 1.5


def test_grade_submission_h2h_pillar_failure_does_not_abort_arena(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    arena_ran: list[bool] = []
    monkeypatch.setattr(submission_mod, "run_head_to_head", lambda **kw: (_ for _ in ()).throw(RuntimeError("referee binary missing")))
    def fake_arena(**kw: Any) -> Scorecard:
        arena_ran.append(True); kw["bot"].close()
        return Scorecard("r", "full_build_arena", "m", "bot-cmd", summary={"battles": 1, "snowball_reward_mean": 4.0, "legality_pct": 100.0, "kos_per_fight": 1.0, "errored_battles": 0})
    monkeypatch.setattr(submission_mod, "run_arena_suite", fake_arena)
    bot_py = tmp_path / "bot.py"; bot_py.write_text(SEED_ECHO_BOT)
    ws = tmp_path / "ws"; ws.mkdir()
    sc = submission_mod.grade_submission(ws, "m", fuzz_count=0, arena_seeds=1, h2h_seeds=1, allow_host_exec=True, allow_missing_report=True, bot_cmd_override=f"{sys.executable} {bot_py}", scenario_names=["route_ambush_2v6"])
    assert arena_ran == [True] and "referee binary missing" in sc.summary["pillar_errors"]["h2h"] and sc.summary["arena_snowball_mean"] == 4.0 and sc.details["h2h"] is None
