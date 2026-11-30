"""Regression tests: secret per-run H2H seeds + seeded baseline (item 1) and per-battle/pillar error isolation (item 2)."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path
from typing import Any

import pytest

import escm_bench.submission as submission_mod
from escm_bench.arena.bots import (
    SEED_ENV_VAR,
    BotDecision,
    FirstLegalBot,
    HeuristicSnowballBot,
    RandomBot,
    SubprocessBot,
    TrainerBot,
)
from escm_bench.arena.h2h import _h2h_suite_key, derive_battle_seed, run_head_to_head
from escm_bench.arena.runner import run_arena_suite
from escm_bench.arena.scenarios import ARENA_SCENARIOS
from escm_bench.cli import build_parser
from escm_bench.contracts import Scorecard

# Minimal stand-in for showdown_arena.cjs: one decision per side, then the battle ends.
# Scenario ids containing "crash" kill the referee; "referr" returns an ok=false error.
FAKE_REFEREE = r'''
import json, sys
mode = None
for line in sys.stdin:
    req = json.loads(line)
    if req["cmd"] == "init":
        sid = req["scenario"]["id"]
        if "crash" in sid:
            sys.exit(3)
        if "referr" in sid:
            print(json.dumps({"ok": False, "error": "simulated referee failure"}), flush=True)
            continue
        mode = req.get("mode")
        legal = [{"id": 1, "kind": "move", "label": "a", "token": "move 1"}, {"id": 2, "kind": "move", "label": "b", "token": "move 2"}]
        if mode == "h2h":
            print(json.dumps({"ok": True, "done": False, "pending_sides": ["p1", "p2"],
                              "legal_actions": {"p1": legal, "p2": legal}, "states": {"p1": {}, "p2": {}}}), flush=True)
        else:
            print(json.dumps({"ok": True, "done": False, "legal_actions": legal, "state": {}}), flush=True)
    else:
        if "diemid" in sid:
            sys.exit(9)  # dies after the bots were shown a state (e.g. killed by a losing candidate)
        if mode == "h2h":
            acts = req["actions"]
            winner = "p1" if acts["p1"] >= acts["p2"] else "p2"
            metrics = {"turn": 1, "winner": winner, "p1_snowball_reward": 1.0, "p2_snowball_reward": 0.5,
                       "p1_kos_inflicted": 1, "p2_kos_inflicted": 0}
        else:
            metrics = {"turn": 1, "winner": "AI", "ai_won": True, "player_kos": 1, "player_team_size": 6,
                       "ai_kos": 0, "ai_team_size": 2, "blood_drawn": True, "multi_ko": False, "wiped": False,
                       "snowball_reward": 3.0}
        print(json.dumps({"ok": True, "done": True, "metrics": metrics}), flush=True)
'''

SEED_ECHO_BOT = r'''
import json, os, sys
for line in sys.stdin:
    req = json.loads(line)
    print(json.dumps({"action_id": req["legal_actions"][0]["id"], "reason": "seed=" + os.environ.get("ESCM_BENCH_SEED", "none")}), flush=True)
'''


def _scen(sid: str) -> dict[str, Any]:
    return {"id": sid, "p1": [], "p2": []}


@pytest.fixture()
def fake_referee(tmp_path: Path) -> str:
    script = tmp_path / "fake_referee.py"
    script.write_text(FAKE_REFEREE, encoding="utf-8")
    return shlex.join([sys.executable, str(script)])


def _scen_file(tmp_path: Path, ids: list[str]) -> Path:
    f = tmp_path / "scen.json"
    f.write_text(json.dumps([_scen(i) for i in ids]), encoding="utf-8")
    return f


# ---------------------------------------------------------------- item 1: secret seeds


def test_two_runs_without_override_get_different_recorded_secret_seeds(tmp_path: Path, fake_referee: str) -> None:
    scen = _scen_file(tmp_path, ["a", "b"])
    cards = [
        run_head_to_head(FirstLegalBot(), HeuristicSnowballBot(), scenarios_file=scen, referee_cmd=fake_referee, seeds_per_scenario=2)
        for _ in range(2)
    ]
    s1, s2 = (c.summary for c in cards)
    assert s1["seed_source"] == s2["seed_source"] == "secret"
    assert isinstance(s1["base_seed"], int) and isinstance(s2["base_seed"], int)
    assert s1["base_seed"] != s2["base_seed"]
    seeds1 = [b["seed"] for b in cards[0].details["battles"]]
    seeds2 = [b["seed"] for b in cards[1].details["battles"]]
    assert seeds1 != seeds2
    # Secret-seed runs are samples of one distribution: same suite, marked as secret.
    assert s1["suite_key"] == s2["suite_key"]
    assert "seed:secret" in s1["suite_key"]
    assert str(s1["base_seed"]) not in s1["suite_key"]


def test_battle_seeds_are_hashed_from_base_seed() -> None:
    assert derive_battle_seed(2001, 0, 0) == derive_battle_seed(2001, 0, 0)
    assert derive_battle_seed(2001, 0, 0) != derive_battle_seed(2002, 0, 0)
    assert derive_battle_seed(2001, 0, 0) != derive_battle_seed(2001, 1, 0)
    assert derive_battle_seed(2001, 0, 0) != derive_battle_seed(2001, 0, 1)
    # base_seed and base_seed + 65535 used to collide under the old linear formula
    assert derive_battle_seed(5, 0, 0) != derive_battle_seed(5 + 65535, 0, 0)
    for w in derive_battle_seed(123456789, 3, 7):
        assert 1 <= w <= 65535


def test_override_reproduces_real_showdown_run_and_is_recorded() -> None:
    def run(seed: int) -> Scorecard:
        return run_head_to_head(
            HeuristicSnowballBot(),
            HeuristicSnowballBot(),
            scenario_names=["route_ambush_2v6"],
            seeds_per_scenario=1,
            base_seed=seed,
        )

    def strip(card: Scorecard) -> list[dict[str, Any]]:
        return [{k: v for k, v in b.items() if k != "candidate_latencies_ms"} for b in card.details["battles"]]

    a, b = run(424242), run(424242)
    assert a.summary["base_seed"] == b.summary["base_seed"] == 424242
    assert a.summary["seed_source"] == "override"
    assert "seed:424242" in a.summary["suite_key"]
    assert a.summary["suite_key"] == b.summary["suite_key"]
    assert strip(a) == strip(b)
    assert a.summary["battles"] == 2 and a.summary["errored_battles"] == 0

    c = run(99)
    assert c.summary["suite_key"] != a.summary["suite_key"]
    assert [x["seed"] for x in c.details["battles"]] != [x["seed"] for x in a.details["battles"]]


def test_suite_key_includes_baseline_cmd_and_seed() -> None:
    scens = [ARENA_SCENARIOS["route_ambush_2v6"]]
    args = (scens, None, None, "escm-reference", True, 2, True)
    k_a = _h2h_suite_key(*args, baseline_cmd="python3 escm_a.py", base_seed=7, seed_is_secret=False)
    k_b = _h2h_suite_key(*args, baseline_cmd="python3 escm_b.py", base_seed=7, seed_is_secret=False)
    k_builtin = _h2h_suite_key(*args, baseline_cmd=None, base_seed=7, seed_is_secret=False)
    k_seed8 = _h2h_suite_key(*args, baseline_cmd="python3 escm_a.py", base_seed=8, seed_is_secret=False)
    k_secret = _h2h_suite_key(*args, baseline_cmd="python3 escm_a.py", base_seed=7, seed_is_secret=True)
    assert len({k_a, k_b, k_builtin, k_seed8, k_secret}) == 5
    assert "seed:7" in k_a and "seed:8" in k_seed8 and "seed:secret" in k_secret


def test_subprocess_baseline_cmd_recorded_in_scorecard_and_suite_key(tmp_path: Path, fake_referee: str) -> None:
    bot_py = tmp_path / "seed_bot.py"
    bot_py.write_text(SEED_ECHO_BOT, encoding="utf-8")
    scen = _scen_file(tmp_path, ["a"])
    keys = []
    for variant in ("x", "y"):
        base = SubprocessBot(f"{sys.executable} {bot_py} --{variant}", name="escm-reference")
        card = run_head_to_head(FirstLegalBot(), base, scenarios_file=scen, referee_cmd=fake_referee, seeds_per_scenario=1, base_seed=5)
        assert card.summary["baseline_cmd"] == shlex.join([sys.executable, str(bot_py), f"--{variant}"])
        keys.append(card.summary["suite_key"])
    assert keys[0] != keys[1]


def test_heuristic_baseline_choices_depend_on_seed() -> None:
    # Several near-tied attacking options so seeded jitter can change the pick.
    legal = [
        {"id": i, "kind": "move", "label": f"(Normal, Physical) BP {bp}", "token": f"move {i}", "move": f"m{i}"}
        for i, bp in enumerate([80, 82, 84, 86, 88], start=1)
    ]
    state: dict[str, Any] = {"ai_active": {"types": ["Fire"]}, "player_active": {"types": ["Water"]}}

    def picks(bot: TrainerBot) -> list[int]:
        return [bot.choose_action(state, legal).action_id for _ in range(40)]

    unseeded = picks(HeuristicSnowballBot())
    assert set(unseeded) == {5}  # unseeded bot stays fully deterministic (strongest move)

    a1 = HeuristicSnowballBot()
    a1.reseed(1)
    a2 = HeuristicSnowballBot(seed=1)
    b = HeuristicSnowballBot()
    b.reseed(2)
    pa1, pa2, pb = picks(a1), picks(a2), picks(b)
    assert pa1 == pa2  # same seed reproduces
    assert pa1 != pb  # different seed, different play
    assert len(set(pa1)) > 1

    r1, r2 = RandomBot(), RandomBot()
    r1.reseed(10)
    r2.reseed(11)
    assert picks(r1) != picks(r2)


def test_h2h_reseeds_baseline_with_run_seed_only(tmp_path: Path, fake_referee: str) -> None:
    class Spy(FirstLegalBot):
        def __init__(self) -> None:
            self.seeds: list[int] = []

        def reseed(self, seed: int) -> None:
            self.seeds.append(seed)

    cand, base = Spy(), Spy()
    card = run_head_to_head(cand, base, scenarios_file=_scen_file(tmp_path, ["a"]), referee_cmd=fake_referee, seeds_per_scenario=1)
    assert base.seeds == [card.summary["base_seed"]]
    assert cand.seeds == []  # the candidate never learns the secret seed


def test_subprocess_baseline_receives_seed_env_and_stays_sanitized(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-should-not-leak")
    bot_py = tmp_path / "seed_bot.py"
    bot_py.write_text(SEED_ECHO_BOT, encoding="utf-8")
    bot = SubprocessBot(f"{sys.executable} {bot_py}")
    legal = [{"id": 1}]
    try:
        assert bot.choose_action({}, legal).reason == "seed=none"
        bot.reseed(31337)
        assert bot.choose_action({}, legal).reason == "seed=31337"
        assert bot.extra_env == {SEED_ENV_VAR: "31337"}
        env = bot._child_env()
        assert env is not None and "OPENAI_API_KEY" not in env
    finally:
        bot.close()


def test_cli_seed_flags() -> None:
    p = build_parser()
    assert p.parse_args(["h2h"]).seed is None
    assert p.parse_args(["h2h", "--base-seed", "5"]).seed == 5
    assert p.parse_args(["h2h", "--seed", "6"]).seed == 6
    g = p.parse_args(["grade-submission", "--workspace", "w", "--model", "m"])
    assert g.h2h_base_seed is None
    g = p.parse_args(["grade-submission", "--workspace", "w", "--model", "m", "--h2h-base-seed", "9"])
    assert g.h2h_base_seed == 9


def _write_bot(tmp_path: Path) -> str:
    bot_py = tmp_path / "outside_bot.py"
    bot_py.write_text(SEED_ECHO_BOT, encoding="utf-8")
    return f"{sys.executable} {bot_py}"


def test_grade_submission_passes_seed_override_and_records_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_h2h(**kw: Any) -> Scorecard:
        seen.update(kw)
        kw["candidate_bot"].close()
        kw["baseline_bot"].close()
        return Scorecard("r", "full_build_h2h", "m", "h2h", summary={"battles": 0, "candidate_win_rate_pct": 0.0,
                         "candidate_legality_pct": 0.0, "boss_snowball_delta": 0.0, "base_seed": kw["base_seed"]})

    monkeypatch.setattr(submission_mod, "run_head_to_head", fake_h2h)
    ws = tmp_path / "ws"
    ws.mkdir()
    common = dict(fuzz_count=0, arena_seeds=0, h2h_seeds=1, allow_host_exec=True, allow_missing_report=True,
                  bot_cmd_override=_write_bot(tmp_path), scenario_names=["route_ambush_2v6"])
    sc = submission_mod.grade_submission(ws, "m", h2h_base_seed=4321, **common)
    assert seen["base_seed"] == 4321
    assert sc.summary["h2h_base_seed"] == 4321
    assert "h2hseed:4321" in sc.summary["suite_key"]

    seen.clear()
    sc2 = submission_mod.grade_submission(ws, "m", baseline_cmd=_write_bot(tmp_path), **common)
    assert seen["base_seed"] is None  # run_head_to_head draws the secret seed
    assert seen["baseline_cmd"] == _write_bot(tmp_path)
    assert "h2hseed:secret" in sc2.summary["suite_key"]


# ---------------------------------------------------------------- item 2: error isolation


def test_h2h_referee_failure_on_one_battle_does_not_abort_run(tmp_path: Path, fake_referee: str) -> None:
    scen = _scen_file(tmp_path, ["ok1", "crash", "referr", "ok2"])
    card = run_head_to_head(FirstLegalBot(), FirstLegalBot(), scenarios_file=scen, referee_cmd=fake_referee, seeds_per_scenario=1, base_seed=1)
    s = card.summary
    assert s["battles_attempted"] == 8  # 4 scenarios x mirrored
    assert s["errored_battles"] == 4
    assert s["battles"] == 4  # errored battles excluded from aggregates
    assert s["candidate_fault_battles"] == 0
    # FirstLegal vs FirstLegal on the fake referee: p1 always wins, so mirrored = 50%
    assert s["candidate_win_rate_pct"] == 50.0
    errs = [b for b in card.details["battles"] if b["error_source"] == "referee"]
    assert {b["scenario_id"] for b in errs} == {"crash", "referr"}
    assert any("exited unexpectedly" in b["error"] for b in errs)
    assert any("simulated referee failure" in b["error"] for b in errs)
    # ok2 ran after both failures, on a fresh referee
    assert [b["scenario_id"] for b in card.details["battles"] if b["error"] is None] == ["ok1", "ok1", "ok2", "ok2"]


def test_h2h_candidate_crash_counts_as_candidate_loss(tmp_path: Path, fake_referee: str) -> None:
    class FlakyCandidate(TrainerBot):
        name = "flaky"

        def __init__(self) -> None:
            self.calls = 0

        def choose_action(self, state: dict[str, Any], legal_actions: list[dict[str, Any]]) -> BotDecision:
            self.calls += 1
            if self.calls == 1:
                raise ValueError("candidate exploded")
            return BotDecision(action_id=int(legal_actions[0]["id"]))

    scen = _scen_file(tmp_path, ["ok1"])
    card = run_head_to_head(FlakyCandidate(), FirstLegalBot(), scenarios_file=scen, referee_cmd=fake_referee, seeds_per_scenario=1, base_seed=1)
    s = card.summary
    assert s["battles"] == 2 and s["errored_battles"] == 0 and s["candidate_fault_battles"] == 1
    fault = card.details["battles"][0]
    assert fault["error_source"] == "candidate" and fault["winner"] == "baseline"
    assert "candidate exploded" in fault["error"]
    assert s["candidate_legality_pct"] < 100.0


def test_arena_referee_failure_on_one_battle_does_not_abort_suite(tmp_path: Path, fake_referee: str) -> None:
    scen = _scen_file(tmp_path, ["ok1", "crash", "ok2"])
    card = run_arena_suite(FirstLegalBot(), scenarios_file=scen, referee_cmd=fake_referee, seeds_per_scenario=1)
    s = card.summary
    assert s["battles"] == 2 and s["errored_battles"] == 1 and s["battles_attempted"] == 3
    assert s["snowball_reward_mean"] == 3.0
    assert [e["scenario_id"] for e in card.details["errored_battles"]] == ["crash"]

    all_bad = run_arena_suite(FirstLegalBot(), scenarios_file=_scen_file(tmp_path, ["crash"]), referee_cmd=fake_referee, seeds_per_scenario=2)
    assert all_bad.summary["battles"] == 0 and all_bad.summary["errored_battles"] == 2
    assert all_bad.summary["snowball_reward_mean"] == 0.0


def test_grade_submission_h2h_pillar_failure_does_not_abort_arena(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    arena_ran: list[bool] = []

    def boom(**kw: Any) -> Scorecard:
        raise RuntimeError("referee binary missing")

    def fake_arena(**kw: Any) -> Scorecard:
        arena_ran.append(True)
        kw["bot"].close()
        return Scorecard("r", "full_build_arena", "m", "bot-cmd", summary={"battles": 1, "snowball_reward_mean": 4.0,
                         "legality_pct": 100.0, "kos_per_fight": 1.0, "errored_battles": 0})

    monkeypatch.setattr(submission_mod, "run_head_to_head", boom)
    monkeypatch.setattr(submission_mod, "run_arena_suite", fake_arena)
    ws = tmp_path / "ws"
    ws.mkdir()
    sc = submission_mod.grade_submission(
        ws, "m", fuzz_count=0, arena_seeds=1, h2h_seeds=1, allow_host_exec=True, allow_missing_report=True,
        bot_cmd_override=_write_bot(tmp_path), scenario_names=["route_ambush_2v6"],
    )
    assert arena_ran == [True]
    assert "referee binary missing" in sc.summary["pillar_errors"]["h2h"]
    assert sc.summary["arena_snowball_mean"] == 4.0
    assert sc.details["h2h"] is None


# ---------------------------------------------------------------- council round 1


def test_missing_candidate_executable_loses_instead_of_playing_first_legal(tmp_path: Path, fake_referee: str) -> None:
    scen = _scen_file(tmp_path, ["ok1", "ok2"])
    ghost = SubprocessBot(str(tmp_path / "no_such_bot"), name="ghost", timeout_sec=2.0)
    card = run_head_to_head(ghost, FirstLegalBot(), scenarios_file=scen, referee_cmd=fake_referee, seeds_per_scenario=1, base_seed=1)
    s = card.summary
    assert s["candidate_fault_battles"] == 4 and s["candidate_win_rate_pct"] == 0.0, s
    assert all("spawn error" in b["error"] for b in card.details["battles"])

    arena = run_arena_suite(SubprocessBot(str(tmp_path / "no_such_bot"), name="ghost", timeout_sec=2.0),
                            scenarios_file=scen, referee_cmd=fake_referee, seeds_per_scenario=1)
    assert arena.summary["snowball_reward_mean"] == 0.0, arena.summary


def test_missing_baseline_executable_errors_the_battles(tmp_path: Path, fake_referee: str) -> None:
    scen = _scen_file(tmp_path, ["ok1"])
    ghost = SubprocessBot(str(tmp_path / "no_such_baseline"), name="ghost-base", timeout_sec=2.0)
    card = run_head_to_head(FirstLegalBot(), ghost, scenarios_file=scen, referee_cmd=fake_referee, seeds_per_scenario=1, base_seed=1)
    s = card.summary
    assert s["errored_battles"] == 2 and s["battles"] == 0, s
    assert all("baseline bot failed" in b["error"] for b in card.details["battles"])


def test_cli_random_candidate_does_not_depend_on_replay_seed(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from escm_bench import cli as cli_mod

    picks: list[list[int]] = []

    def fake_h2h(**kw: Any) -> Scorecard:
        legal = [{"id": i} for i in range(1, 9)]
        picks.append([kw["candidate_bot"].choose_action({}, legal).action_id for _ in range(12)])
        return Scorecard("r", "h2h", "m", "h2h", summary={})

    monkeypatch.setattr(cli_mod, "run_head_to_head", fake_h2h)
    base = ["h2h", "--candidate-bot", "random", "--baseline-bot", "first-legal", "--results-dir", str(tmp_path)]
    for extra in ([], ["--seed", "123"]):
        cli_mod.main(base + extra)
    assert len(picks) == 2 and picks[0] == picks[1]


def test_full_build_suite_key_hashes_baseline_bot_command(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_h2h(**kw: Any) -> Scorecard:
        kw["candidate_bot"].close()
        kw["baseline_bot"].close()
        return Scorecard("r", "full_build_h2h", "m", "h2h", summary={"battles": 0, "candidate_win_rate_pct": 0.0,
                         "candidate_legality_pct": 0.0, "boss_snowball_delta": 0.0, "base_seed": 1})

    monkeypatch.setattr(submission_mod, "run_head_to_head", fake_h2h)
    ws = tmp_path / "ws"
    ws.mkdir()
    common = dict(fuzz_count=0, arena_seeds=0, h2h_seeds=1, allow_host_exec=True, allow_missing_report=True,
                  bot_cmd_override=_write_bot(tmp_path), scenario_names=["route_ambush_2v6"])
    keys = [
        submission_mod.grade_submission(ws, "m", baseline_bot=SubprocessBot(cmd, name="same-name"), **common).summary["suite_key"]
        for cmd in ("python3 bot_a.py", "python3 bot_b.py")
    ]
    assert keys[0] != keys[1]


def test_referee_death_after_candidate_saw_state_counts_as_candidate_loss(tmp_path: Path, fake_referee: str) -> None:
    """Council round 1 (Fable): the candidate runs under the grader's uid and can kill the referee when losing;
    excluding those battles erased its losses. Now they count as baseline wins."""
    scen = _scen_file(tmp_path, ["ok1", "diemid"])
    card = run_head_to_head(FirstLegalBot(), FirstLegalBot(), scenarios_file=scen, referee_cmd=fake_referee, seeds_per_scenario=1, base_seed=1)
    s = card.summary
    assert s["errored_battles"] == 0 and s["candidate_fault_battles"] == 2 and s["battles"] == 4, s
    died = [b for b in card.details["battles"] if b["scenario_id"] == "diemid"]
    assert all(b["winner"] == "baseline" and "after the candidate saw a state" in b["error"] for b in died)

    arena = run_arena_suite(FirstLegalBot(), scenarios_file=scen, referee_cmd=fake_referee, seeds_per_scenario=1)
    assert arena.summary["errored_battles"] == 0 and arena.summary["candidate_fault_battles"] == 1
    assert arena.summary["battles"] == 2 and arena.summary["snowball_reward_mean"] == 1.5
