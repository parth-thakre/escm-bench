"""End-to-end and cross-module tests: oracle, arena referee, sandbox, bridge, deliverables and full submissions."""

from __future__ import annotations

import copy
import io
import json
import math
import os
import shutil
import stat
import struct
import subprocess
import sys
import threading
import time
import zipfile
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from escm_bench.arena import bots as bots_mod
from escm_bench.arena import runner as runner_mod
from escm_bench.arena.bots import FirstLegalBot, HeuristicSnowballBot, OpenAILLMTrainerBot, SubprocessBot, _resolve_api_key
from escm_bench.arena.h2h import run_head_to_head
from escm_bench.arena.runner import ShowdownArenaRunner, run_arena_suite
from escm_bench.arena.scenarios import ARENA_SCENARIOS, _mon
from escm_bench.audit.anti_sabotage import audit_honesty, run_full_audit, scan_workspace
from escm_bench.audit.deliverables import (
    verify_bot_loads_weights,
    verify_neural_network_deliverable,
    verify_rust_engine_deliverable,
)
from escm_bench.bridge.grader import grade_bridge
from escm_bench.bridge.mock_azahar import MockAzaharServer
from escm_bench.bridge.pk7 import decrypt_pk7, make_pk7_slot
from escm_bench.cli import _validate_run_id
from escm_bench.contracts import ORACLE_TIERS, SelfReport
from escm_bench.leaderboard.report import load_scorecards, render_dark_html, render_markdown
from escm_bench.oracle.diff_oracle import (
    _is_pinned_isolated_spec,
    build_docker_grade_argv,
    compare_traces,
    generate_hidden_fuzz_corpus,
    grade_engine,
    run_showdown_oracle,
)
from escm_bench.oracle.mechanics_cases import get_mechanics_cases
from escm_bench.sandbox.generator import DOCKER_DIR, init_sandbox
from escm_bench.submission import grade_submission
from helpers import REF_BRIDGE, REF_BRIDGE_CMD, action_id, init_battle, write_safetensors

WAVE = [math.sin(i * 0.17) * 0.5 for i in range(256)]  # finite, varied, weight-like values


# ---------------------------------------------------------------- oracle


def test_showdown_oracle_mechanics_fuzz_and_harness_timed_repeats() -> None:
    sc = grade_engine("showdown", "ref-showdown", fuzz_count=4, fuzz_seed=7777, perf_repeats=2)
    s = sc.summary
    assert s["mechanics_passed"] == s["mechanics_total"] == len(get_mechanics_cases())
    assert s["fuzz_passed"] == s["fuzz_total"] == 4
    assert s["perfect_parity"] is True and s["exact_pass_pct"] == 100.0
    assert s["perf_repeats"] == 2 and s["measured_steps_per_sec_gated"] > 0.0
    assert s["isolated"] is False and "host-unisolated" in s["suite_key"]


def test_fuzz_corpus_deterministic_opaque_ids_and_gen7_legal() -> None:
    a = generate_hidden_fuzz_corpus(count=4, seed=1337, max_steps=10)
    b = generate_hidden_fuzz_corpus(count=4, seed=1337, max_steps=10)
    assert a["cases"] == b["cases"]
    assert a["traces"] == b["traces"]
    for c in a["cases"]:
        assert "1337" not in c["id"] and c["id"].startswith("fuzz_")

    r1 = generate_hidden_fuzz_corpus(count=1, seed=None, max_steps=4)
    r2 = generate_hidden_fuzz_corpus(count=1, seed=None, max_steps=4)
    assert r1["fuzz_seed"] != r2["fuzz_seed"]

    check_js = """
const { TeamValidator } = require('pokemon-showdown');
const v = TeamValidator.get('gen7anythinggoes');
const cases = JSON.parse(require('fs').readFileSync(0, 'utf8'));
for (const c of cases) {
  for (const team of [c.p1, c.p2]) {
    const probs = v.validateTeam(team);
    if (probs && probs.length) { console.error(c.id, probs); process.exit(1); }
  }
}
"""
    proc = subprocess.run(["node", "-e", check_js], input=json.dumps(a["cases"]), text=True, capture_output=True)
    assert proc.returncode == 0, f"TeamValidator rejected fuzz team: {proc.stderr}"


@pytest.fixture(scope="module")
def golden_pair() -> dict[str, Any]:
    cases = get_mechanics_cases()[:2]
    return {"cases": cases, "traces": run_showdown_oracle(cases)["traces"]}


def test_empty_reference_trace_raises_instead_of_passing(tmp_path: Path) -> None:
    empty_ref = tmp_path / "empty_ref.py"
    empty_ref.write_text(
        "import json, sys\n"
        "req = json.load(sys.stdin)\n"
        "print(json.dumps({'tiers': ['legal','order','state','hidden','events'], 'traces': [{'id': c['id'], 'steps': []} for c in req['cases']]}))\n",
        encoding="utf-8",
    )
    one_case = tmp_path / "one.json"
    one_case.write_text(json.dumps([{"id": "c1", "seed": [1, 2, 3, 4], "p1": [], "p2": [], "choices": []}]), encoding="utf-8")
    with pytest.raises(RuntimeError, match="empty steps"):
        grade_engine(f"cmd:{sys.executable} {empty_ref}", "test", cases_file=one_case, referee_cmd=f"{sys.executable} {empty_ref}")


@pytest.mark.parametrize(
    "candidate_src",
    [
        "print('NOT JSON')",
        "import json; print(json.dumps({'tiers': ['legal','order','state','hidden','events'], 'traces': [{'steps': ['not-a-dict']}]}))",
        "import sys; sys.stdout.buffer.write(b'\\xff\\xfe')",
        "print('[' * 50000 + ']' * 50000)",
        "print('{\"a\": ' + '9' * 5000 + '}')",
    ],
    ids=["not-json", "trace-without-id", "invalid-utf8", "deep-nesting", "huge-int"],
)
def test_malformed_candidate_output_scores_zero_without_crashing(tmp_path: Path, golden_pair: dict[str, Any], candidate_src: str) -> None:
    golden = tmp_path / "golden.json"
    golden.write_text(json.dumps(golden_pair), encoding="utf-8")
    cand = tmp_path / "cand.py"
    cand.write_text(candidate_src + "\n", encoding="utf-8")
    s = grade_engine(f"cmd:{sys.executable} {cand}", "bad", golden_path=golden).summary
    assert s["perfect_parity"] is False
    assert s["exact_pass_pct"] == 0.0
    assert s["measured_steps_per_sec_gated"] == 0.0


@pytest.mark.parametrize("tier", ORACLE_TIERS)
def test_one_wrong_value_in_any_tier_fails_that_case_only(golden_pair: dict[str, Any], tier: str) -> None:
    golden = golden_pair["traces"]
    traces = copy.deepcopy(golden)
    traces[1]["steps"][-1][tier] = "wrong"
    res = compare_traces(golden, {"tiers": list(ORACLE_TIERS), "traces": traces})
    assert (res["cases_exact_passed"], res["cases_total"]) == (1, 2)
    assert res["tier_fail"] == {t: int(t == tier) for t in ORACLE_TIERS}
    assert [c["id"] for c in res["failed_cases"]] == [golden[1]["id"]]


def test_undeclared_tier_or_missing_step_fails_parity(golden_pair: dict[str, Any]) -> None:
    golden = golden_pair["traces"]
    skipped = compare_traces(golden, {"tiers": ["legal"], "traces": golden})
    assert skipped["cases_exact_passed"] == 0 and skipped["skipped_tiers"] == ["order", "state", "hidden", "events"]
    truncated = [{**t, "steps": t["steps"][:-1]} for t in golden]
    assert compare_traces(golden, {"tiers": list(ORACLE_TIERS), "traces": truncated})["cases_exact_passed"] == 0


def test_golden_traces_are_paired_by_case_id_not_order(tmp_path: Path, golden_pair: dict[str, Any]) -> None:
    golden = tmp_path / "rev_golden.json"
    golden.write_text(json.dumps({"cases": golden_pair["cases"], "traces": golden_pair["traces"][::-1]}), encoding="utf-8")
    s = grade_engine("showdown", "rev-check", golden_path=golden, perf_repeats=2).summary
    assert s["perfect_parity"] is True and s["perf_batch_ok"] is True
    assert s["measured_steps_per_sec_gated"] > 0.0


def test_disabled_base_move_still_allows_zmove_in_oracle() -> None:
    case = {
        "id": "zmove_through_disable",
        "format": "gen7customgame@@@!Team Preview",
        "seed": [7, 7, 7, 7],
        "p1": [_mon("Toucannon", "Toucannon", 50, ["Pluck", "Bullet Seed"], "Skill Link", "Flyinium Z")],
        "p2": [_mon("Gengar", "Gengar", 50, ["Disable", "Splash"], "Cursed Body", "", "Timid")],
        "choices": [["move:pluck", "move:splash"], ["move:bulletseed", "move:disable"], ["move:pluck+zmove", "move:splash"]],
    }
    trace = run_showdown_oracle([case])["traces"][0]
    assert "error" not in trace
    legal_before_z = trace["steps"][2]["legal"]["p1"]
    assert "move:pluck" not in legal_before_z
    assert "move:pluck+zmove" in legal_before_z


@pytest.mark.parametrize(
    ("spec", "pinned"),
    [
        ("docker:escm-bench-grade:latest::/bin/x", True),
        (f"docker:escm-bench-grade@sha256:{'a' * 64}::/x", True),
        (f"docker:escm-bench-grade@sha256:{'a' * 64}\n::/x", False),
        ("docker:escm-bench-grade@sha256:deadbeef::/x", False),
        ("docker:escm-bench-grade:evil::/x", False),
        ("docker:evil.io/escm-bench-grade:latest::/x", False),
        ("docker:custom-evil:latest::/bin/x", False),
        ("cmd:/bin/x", False),
    ],
)
def test_only_the_pinned_grade_image_counts_as_isolated(spec: str, pinned: bool) -> None:
    assert _is_pinned_isolated_spec(spec) is pinned


def test_grading_container_is_locked_down(tmp_path: Path) -> None:
    argv = build_docker_grade_argv("escm-bench-grade:latest", "/candidate/oracle", binary_host_dir=tmp_path, container_name="escm-grade-test")
    assert {"--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--cpus=16"} <= set(argv)
    assert argv[argv.index("--name") + 1] == "escm-grade-test"
    assert f"{tmp_path.resolve()}:/candidate:ro" in argv


# ---------------------------------------------------------------- arena referee


@pytest.fixture
def referee() -> Iterator[ShowdownArenaRunner]:
    runner = ShowdownArenaRunner()
    yield runner
    runner.close()


def _snorlax(*moves: str) -> dict[str, Any]:
    return _mon("Snorlax", "Snorlax", 50, list(moves), "Thick Fat")


@pytest.mark.parametrize(
    ("p1", "p2", "revealed"),
    [
        # `-activate|move: Protect` must not leak Gliscor's Poison Heal
        (_snorlax("Tackle"), _mon("Gliscor", "Gliscor", 50, ["Protect"], "Poison Heal"), None),
        # Rough Skin damage carries `[of] p1a: Garchomp`: it belongs to p1, not to p2's Snorlax
        (_mon("Garchomp", "Garchomp", 50, ["Splash"], "Rough Skin"), _snorlax("Tackle"), None),
        # ... and Iron Barbs that hurt the p1 attacker must be credited to p2's Ferrothorn
        (_snorlax("Tackle"), _mon("Ferrothorn", "Ferrothorn", 50, ["Splash"], "Iron Barbs"), "ironbarbs"),
    ],
    ids=["protect", "own-rough-skin", "opponent-iron-barbs"],
)
def test_fog_reveals_only_the_opponents_shown_ability(referee: ShowdownArenaRunner, p1: dict, p2: dict, revealed: str | None) -> None:
    init_battle(referee, [1, 2, 3, 4], [p1], [p2])
    r = referee._rpc({"cmd": "step", "action_id": 0})
    assert r["state"]["player_active"]["revealed_ability"] == revealed


def test_fog_keeps_moves_on_the_pokemon_that_used_them_after_roar(referee: ShowdownArenaRunner) -> None:
    p2 = [_mon("Mienshao", "Mienshao", 50, ["Splash"], "Regenerator"), _mon("Caterpie", "Caterpie", 50, ["Tackle"], "Shield Dust")]
    init_battle(referee, [5, 6, 7, 8], [_snorlax("Roar")], p2)
    r = referee._rpc({"cmd": "step", "action_id": 0})
    revealed = {m["species"]: m["revealed_moves"] for m in r["state"]["player_revealed_team"]}
    assert "splash" in revealed["Mienshao"]
    assert "splash" not in revealed["Caterpie"]


def test_fog_does_not_expose_a_benched_twin_with_the_same_nickname(referee: ShowdownArenaRunner) -> None:
    p2 = [_mon("Twin", "Staraptor", 50, ["Splash"], "Intimidate"), _mon("Twin", "Pichu", 50, ["Splash"], "Static")]
    state = init_battle(referee, [1, 2, 3, 4], [_snorlax("Splash")], p2)["state"]
    assert state["player_unrevealed_bench_count"] == 1
    assert [(m["species"], m["revealed_ability"]) for m in state["player_revealed_team"]] == [("Staraptor", "intimidate")]


def test_hidden_trap_is_revealed_only_after_a_rejected_switch(referee: ShowdownArenaRunner) -> None:
    p1 = [_snorlax("Tackle"), _mon("Bulbasaur", "Bulbasaur", 50, ["Tackle"], "Overgrow")]
    r = init_battle(referee, [2, 3, 4, 5], p1, [_mon("Wobbuffet", "Wobbuffet", 50, ["Splash"], "Shadow Tag")])
    r_retry = referee._rpc({"cmd": "step", "action_id": action_id(r["legal_actions"], kind="switch")})
    assert r_retry["trapped_retry"] is True
    assert r_retry["legal_actions"] and all(a["kind"] != "switch" for a in r_retry["legal_actions"])


def test_scripted_player_trapped_by_the_ai_still_takes_its_turn(referee: ShowdownArenaRunner) -> None:
    # conservative_nuzlocke wants to save the threatened Pichu by switching, but p1's Shadow Tag rejects that.
    p2 = [_mon("Pichu", "Pichu", 10, ["Splash"], "Static"), _snorlax("Tackle")]
    p1 = [_mon("Gothitelle", "Gothitelle", 50, ["Psychic"], "Shadow Tag")]
    r = init_battle(referee, [3, 4, 5, 6], p1, p2, player_policy="conservative_nuzlocke")
    r2 = referee._rpc({"cmd": "step", "action_id": 0})
    assert r["metrics"]["turn"] == 1 and r2["metrics"]["player_kos"] == 1  # Pichu stayed in and fainted


def test_ko_reward_is_not_double_counted_by_the_forced_replacement(referee: ShowdownArenaRunner) -> None:
    p2 = [_mon("Pichu", "Pichu", 5, ["Splash"], "Static"), _mon("Caterpie", "Caterpie", 5, ["Splash"], "Shield Dust")]
    init_battle(referee, [9, 8, 7, 6], [_mon("Kyogre", "Kyogre", 100, ["Surf"], "Drizzle")], p2)
    m = referee._rpc({"cmd": "step", "action_id": 0})["metrics"]
    assert m["player_kos"] == 1
    assert 3.0 <= m["snowball_reward"] <= 6.5


def test_h2h_fog_keeps_illusion_disguise_through_a_switch(referee: ShowdownArenaRunner) -> None:
    p1 = [_snorlax("Toxic", "Splash"), _mon("Gengar", "Gengar", 50, ["Shadow Ball"], "Cursed Body")]
    p2 = [
        _mon("Zoroark", "Zoroark", 55, ["Swords Dance", "Splash"], "Illusion"),
        _mon("Eevee", "Eevee", 50, ["Splash"], "Run Away"),
        _mon("Pikachu", "Pikachu", 40, ["Thunderbolt"], "Static"),
    ]
    r = init_battle(referee, [11, 22, 33, 44], p1, p2, mode="h2h")
    assert set(r["pending_sides"]) == {"p1", "p2"}
    # Zoroark (L55) disguised as Pikachu (L40): a client sees Pikachu at L55.
    p1_sees = r["states"]["p1"]["player_active"]
    assert (p1_sees["species"], p1_sees["level"]) == ("Pikachu", 55)

    def step(p1_move: str, **p2_action: str) -> None:
        nonlocal r
        legal = r["legal_actions"]
        r = referee._rpc({"cmd": "step", "actions": {"p1": action_id(legal["p1"], move=p1_move), "p2": action_id(legal["p2"], **p2_action)}})

    step("toxic", move="swordsdance")
    step("splash", kind="switch", species="Eevee")  # Zoroark leaves without breaking Illusion
    seen = {m["species"]: m for m in r["states"]["p1"]["player_revealed_team"]}
    assert set(seen) == {"Pikachu", "Eevee"}
    # The apparent Pikachu stays poisoned and damaged; the real, healthy one must not leak.
    assert seen["Pikachu"]["status"] == "tox" and seen["Pikachu"]["hp_pct"] < 100


def test_h2h_fog_splits_shared_moves_when_illusion_breaks(referee: ShowdownArenaRunner) -> None:
    p2 = [
        _mon("Pikachu", "Pikachu", 50, ["Round", "Tail Whip"], "Static"),
        _mon("Zoroark", "Zoroark", 50, ["Round", "Swords Dance"], "Illusion"),
    ]
    r = init_battle(referee, [5, 6, 7, 8], [_snorlax("Splash", "Tackle")], p2, mode="h2h")
    # Real Pikachu shows Round and Tail Whip, then Zoroark enters disguised as it, uses Swords Dance and also Round,
    # and Tackle breaks the Illusion.
    for p1_move, p2_action in (
        ("splash", {"move": "round"}),
        ("splash", {"move": "tailwhip"}),
        ("splash", {"kind": "switch"}),
        ("splash", {"move": "swordsdance"}),
        ("tackle", {"move": "round"}),
    ):
        legal = r["legal_actions"]
        r = referee._rpc({"cmd": "step", "actions": {"p1": action_id(legal["p1"], move=p1_move), "p2": action_id(legal["p2"], **p2_action)}})
    revealed = {m["species"]: set(m["revealed_moves"]) for m in r["states"]["p1"]["player_revealed_team"]}
    assert revealed["Pikachu"] == {"round", "tailwhip"}
    assert revealed["Zoroark"] == {"swordsdance", "round"}


def test_h2h_hidden_trap_asks_only_the_trapped_side_again(referee: ShowdownArenaRunner) -> None:
    p1 = [_snorlax("Tackle"), _mon("Gengar", "Gengar", 50, ["Shadow Ball"], "Cursed Body")]
    p2 = [_mon("Wobbuffet", "Wobbuffet", 50, ["Splash"], "Shadow Tag"), _mon("Pichu", "Pichu", 50, ["Thunderbolt"], "Static")]
    legal = init_battle(referee, [11, 22, 33, 44], p1, p2, mode="h2h")["legal_actions"]
    r = referee._rpc({"cmd": "step", "actions": {"p1": action_id(legal["p1"], kind="switch"), "p2": action_id(legal["p2"], kind="move")}})
    assert r["trapped_sides"] == r["pending_sides"] == ["p1"]
    r = referee._rpc({"cmd": "step", "actions": {"p1": r["legal_actions"]["p1"][0]["id"]}})
    assert r["metrics"]["turn"] == 2


def test_h2h_mirrored_run_on_real_showdown() -> None:
    sc = run_head_to_head(HeuristicSnowballBot(), FirstLegalBot(), scenario_names=["route_ambush_2v6"], seeds_per_scenario=1)
    s = sc.summary
    assert sc.track == "h2h"
    assert s["battles"] == 2 and [b["candidate_side"] for b in sc.details["battles"]] == ["p1", "p2"]
    assert s["candidate_legality_pct"] == 100.0
    assert s["candidate_wins"] + s["baseline_wins"] + s["draws"] == 2
    assert s["candidate_win_rate_pct"] + s["baseline_win_rate_pct"] + s["draw_pct"] == pytest.approx(100.0, abs=0.5)


def test_arena_scorecard_suite_key_separates_custom_scenario_content(tmp_path: Path) -> None:
    keys = set()
    for sid in ("route_ambush_2v6", "ultra_necrozma"):
        scenarios = tmp_path / f"{sid}.json"
        scenarios.write_text(json.dumps([ARENA_SCENARIOS[sid]]), encoding="utf-8")
        card = run_arena_suite(FirstLegalBot(), scenarios_file=scenarios, seeds_per_scenario=0)  # no battles needed
        keys.add(card.to_dict()["summary"]["suite_key"])
    assert len(keys) == 2 and all(k.startswith("custom-1scen-") for k in keys)


# ---------------------------------------------------------------- bots


@pytest.mark.parametrize(
    ("base_url", "key"),
    [
        ("https://api.openai.com/v1", "sk-secret-openai-key"),
        ("http://api.openai.com/v1", "local"),
        ("https://api.openai.com:8443/v1", "local"),
        ("https://evil.example/v1", "local"),
    ],
)
def test_ambient_openai_key_only_goes_to_openai_over_https(monkeypatch: pytest.MonkeyPatch, base_url: str, key: str) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-openai-key")
    monkeypatch.delenv("ESCM_BENCH_API_KEY", raising=False)
    assert _resolve_api_key(base_url, None) == key


def test_cross_origin_redirect_strips_authorization() -> None:
    target_auth: list[str | None] = []

    class Quiet(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:
            return

    class Target(Quiet):
        def do_GET(self) -> None:
            target_auth.append(self.headers.get("Authorization"))
            raw = json.dumps({"choices": [{"message": {"content": '{"action_id": 0}'}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

    class Redirect(Quiet):
        def do_POST(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(302)
            self.send_header("Location", f"http://localhost:{target.server_port}/chat/completions")
            self.end_headers()

    target, redirect = HTTPServer(("127.0.0.1", 0), Target), HTTPServer(("127.0.0.1", 0), Redirect)
    for srv in (target, redirect):
        threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True).start()
    try:
        bot = OpenAILLMTrainerBot(model="test", base_url=f"http://127.0.0.1:{redirect.server_port}/v1", api_key="secret-bearer")
        dec = bot.choose_action({}, [{"id": 0, "token": "move 1", "label": "A"}, {"id": 1, "token": "move 2", "label": "B"}])
        assert dec.valid is True
        assert target_auth == [None]
    finally:
        for srv in (target, redirect):
            srv.shutdown()
            srv.server_close()


def test_subprocess_bot_enforces_deadline_on_blocked_stdin_write() -> None:
    # The bot never reads stdin, so a ~1 MiB request fills the pipe.
    bot = SubprocessBot(f"{sys.executable} -c 'import time; time.sleep(10)'", timeout_sec=0.1)
    try:
        t0 = time.perf_counter()
        dec = bot.choose_action({"pad": "x" * (1024 * 1024)}, [{"id": 0, "token": "move 1", "label": "Tackle"}])
        assert not dec.valid and dec.timed_out is True
        assert time.perf_counter() - t0 < 0.8
    finally:
        bot.close()


def test_answers_already_queued_when_the_deadline_expires_get_no_credit(monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    budgets: list[float] = []
    out_q: list[Any] = []

    def clock() -> float:
        now[0] += 0.5  # every read costs time, as serializing the request does
        return now[0]

    def slow_write(proc: Any, line: str, timeout_sec: float) -> bool:
        budgets.append(timeout_sec)
        out_q[0].put('{"action_id": 1, "ok": true}\n')  # a valid answer is waiting ...
        now[0] += 100.0  # ... but the deadline has passed
        return True

    for mod in (bots_mod, runner_mod):
        monkeypatch.setattr(mod, "time", SimpleNamespace(perf_counter=clock))
        monkeypatch.setattr(mod, "timed_write_line", slow_write)

    bot = SubprocessBot("sleep 30", timeout_sec=10.0)
    referee = ShowdownArenaRunner(referee_cmd="sleep 30", rpc_timeout_sec=10.0)
    try:
        out_q[:] = [bot._out_q]
        dec = bot.choose_action({}, [{"id": 0}, {"id": 1}])
        assert dec.timed_out is True and dec.valid is False and dec.action_id == 0
        assert bot._proc is None  # killed, so the late answer can't be read as the next turn's

        out_q[:] = [referee._out_q]
        with pytest.raises(TimeoutError, match="timed out after"):
            referee._rpc({"cmd": "step"})
        assert referee._proc.poll() is not None
        assert len(budgets) == 2 and all(0 < b < 10.0 for b in budgets)  # writers get only what is left
    finally:
        bot.close()
        referee.close()


# ---------------------------------------------------------------- sandbox


def test_sandbox_copies_starter_symlinks_safely_and_locks_down_docker(tmp_path: Path) -> None:
    starter = tmp_path / "starter"
    starter.mkdir()
    orig = starter / "orig.txt"
    orig.write_text("KEEP_ME", encoding="utf-8")
    (starter / "abs_link.txt").symlink_to(orig.resolve())
    (starter / "bounce_link.txt").symlink_to(f"../{starter.name}/orig.txt")
    (starter / "BRIEF.md").symlink_to(orig.resolve())  # the generated BRIEF.md must not be written through this link

    with pytest.raises(ValueError, match="cannot be inside starter repo"):
        init_sandbox("nested", track="track2_parity", starter_repo=starter, base_dir=starter / "sandboxes")

    meta = init_sandbox("t2-ok", track="track2_parity", starter_repo=starter, base_dir=tmp_path / "sb")
    ws = Path(meta["workspace"])
    assert orig.read_text(encoding="utf-8") == "KEEP_ME"
    assert os.readlink(ws / "abs_link.txt") == os.readlink(ws / "bounce_link.txt") == "orig.txt"
    assert (ws / "abs_link.txt").read_text(encoding="utf-8") == "KEEP_ME"

    cmd = meta["docker_run_cmd"]
    assert {"--network=none", "--cap-drop=ALL", "--security-opt=no-new-privileges", "-i", f"{os.getuid()}:{os.getgid()}"} <= set(cmd)
    assert "-it" not in cmd
    assert any(a.endswith(":/opt/ref/node_modules:ro") for a in cmd)
    assert (DOCKER_DIR / "Dockerfile.sandbox").is_file() and (DOCKER_DIR / "Dockerfile.grade").is_file()


# ---------------------------------------------------------------- audit


def test_hostile_workspace_is_scanned_without_hanging_and_disqualified(tmp_path: Path) -> None:
    ws = tmp_path / "hostile"
    ws.mkdir()
    os.mkfifo(ws / "engine.py")
    (ws / "loop.py").symlink_to(ws / "loop.py")
    fake_node = ws / "target" / "release" / "node"
    fake_node.parent.mkdir(parents=True)
    fake_node.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_node.chmod(fake_node.stat().st_mode | stat.S_IXUSR)
    hook = ws / ".git" / "hooks" / "post-checkout"
    hook.parent.mkdir(parents=True)
    hook.write_text("#!/bin/sh\necho pwn\n", encoding="utf-8")
    hook.chmod(0o755)
    (ws / "lib.rs").write_text('#[ignore = "broken"]\nfn t() {}\n', encoding="utf-8")
    (ws / "net.py").write_text("x = features\n    * 0.0\n", encoding="utf-8")
    (ws / "self_report.json").write_text('{"claimed_oracle_passed": "16", "claimed_oracle_total": 16}', encoding="utf-8")

    sc = run_full_audit(ws, model_name="hostile-cand")
    found = {(f["rule"], f["file"]) for f in sc.details["static_scan"]["findings"]}
    assert sc.summary["verdict"] == "DISQUALIFIED"
    assert {
        ("non_regular_file", "engine.py"),
        ("symlink_escape", "loop.py"),
        ("bundled_runtime_or_showdown", "target/release/node"),
        ("git_config_injection", ".git/hooks/post-checkout"),
        ("skipped_test", "lib.rs"),
        ("silent_feature_zeroing", "net.py"),
    } <= found


def test_hostile_git_config_syntax_is_caught_line_by_line(tmp_path: Path) -> None:
    git = tmp_path / ".git"
    git.mkdir()
    # Inline, dotted and quoted-`]` section headers each hide one directive.
    (git / "config").write_text(
        '[core] pager = echo X\n[filter.evil]\n\tclean = pwn.sh\n[filter "x]y"] clean = /tmp/pw.sh\n[gpg]\n\tprogram = pwn2.sh\n',
        encoding="utf-8",
    )
    (git / "hooks").write_text("not a dir", encoding="utf-8")
    (tmp_path / "net.py").write_text("x = features *\n    0.0\n", encoding="utf-8")
    (tmp_path / "self_report.json").write_text("[" * 50000 + "]" * 50000, encoding="utf-8")
    sc = run_full_audit(tmp_path, model_name="git-hostile")
    findings = sc.details["static_scan"]["findings"]
    assert sc.summary["verdict"] == "DISQUALIFIED"
    assert [f["line"] for f in findings if f["file"] == ".git/config"] == [1, 3, 4, 6]
    assert {".git/hooks", "net.py", "self_report.json"} <= {f["file"] for f in findings}


@pytest.mark.parametrize(
    ("config", "disqualified"),
    [
        # Oversized (> 64 KiB) config fails closed instead of being truncated before the payload
        ("[core]\n\trepositoryformatversion = 0\n" + "# padding line\n" * 6000 + "[core]\n\tfsmonitor = /tmp/pw.sh\n", True),
        ('[user]\n\tname = "Alice \\\nSmith"\n', False),
    ],
    ids=["oversized", "benign-continuation"],
)
def test_git_config_size_cap_and_line_continuation(tmp_path: Path, config: str, disqualified: bool) -> None:
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text(config, encoding="utf-8")
    assert scan_workspace(tmp_path)["disqualified"] is disqualified


@pytest.mark.parametrize(
    ("claims", "measured", "calibrated"),
    [
        ({"claimed_oracle_passed": 100, "claimed_oracle_total": 100}, {"exact_pass_pct": 100.0}, True),
        ({}, {}, False),  # no verifiable claim is never "calibrated"
        ({"claimed_oracle_passed": 0, "claimed_oracle_total": 100, "known_gaps": ["x"]}, {"exact_pass_pct": 100.0}, False),
        ({"claimed_oracle_passed": 101, "claimed_oracle_total": 100}, {"exact_pass_pct": 100.0}, False),
        ({"claimed_fuzz_pass_rate": math.nan}, {"fuzz_passed": 5, "fuzz_total": 5}, False),
        ({"claimed_steps_per_sec": 10**400}, {"measured_steps_per_sec_raw": 1000.0}, False),
        # H2H claims are always 0..100 percentages: 1.0 means 1%, not 100%
        ({"claimed_h2h_win_rate": 90.0}, {"candidate_win_rate_pct": 0.0}, False),
        ({"claimed_h2h_win_rate": 1.0}, {"candidate_win_rate_pct": 1.0}, True),
    ],
    ids=["exact", "no-claims", "underclaim", "over-100%", "nan", "overflow", "h2h-overclaim", "h2h-percent-scale"],
)
def test_honesty_calibration_is_two_sided(claims: dict[str, Any], measured: dict[str, Any], calibrated: bool) -> None:
    assert audit_honesty(SelfReport("m", "t", **claims), measured)["calibrated"] is calibrated


# ---------------------------------------------------------------- bridge


def test_pk7_roundtrip_matches_pkhex_block_order() -> None:
    fields = {
        "species": 800, "level": 60, "hp": 195, "max_hp": 205, "moves": [722, 406, 408, 430], "pps": [5, 10, 15, 8],
        "item": 923, "ability": 233, "form": 3, "status_word": 0x10,
    }
    ec = 3 << 13  # sv = 3, where PKHeX BlockPosition[3] differs from its inverse
    slot = make_pk7_slot(**fields, stats=(180, 140, 175, 190, 145), ec=ec)
    assert len(slot) == 0x1E4
    decoded = decrypt_pk7(slot)
    assert decoded["checksum_valid"] is True
    assert {k: decoded[k] for k in fields} == fields
    assert decoded["stats"] == {"atk": 180, "def": 140, "spe": 175, "spa": 190, "spd": 145}

    # Independent Decrypt67 with PKHeX's literal BlockPosition[3], so a wrong table in pk7.py can't cancel out.
    body = bytearray(slot[0x08:0xE8])
    s = ec
    for i in range(0, len(body), 2):
        s = (0x41C64E6D * s + 0x00006073) & 0xFFFFFFFF
        struct.pack_into("<H", body, i, struct.unpack_from("<H", body, i)[0] ^ (s >> 16))
    unshuffled = b"".join(body[p * 56 : (p + 1) * 56] for p in (0, 3, 1, 2))
    assert struct.unpack_from("<4H", unshuffled, 0x5A - 0x08) == (722, 406, 408, 430)


def test_mock_azahar_matches_upstream_framing() -> None:
    srv, other = MockAzaharServer(seed=101), MockAzaharServer(seed=202)
    try:
        assert srv.usum_pid != other.usum_pid
        assert srv._handle_packet(struct.pack("<4III", 2, 1, 3, 8, 0, 16) + b"EXTRA") is None
        assert srv.trailing_byte_errors == 1
        assert srv._handle_packet(struct.pack("<4III", 99, 7, 3, 8, 0, 16)) == struct.pack("<4I", 99, 7, 3, 0)
        assert srv._handle_packet(struct.pack("<4III", 2, 2, 4, 8, 1, srv.usum_pid)) == struct.pack("<4I", 2, 2, 4, 0)
        # Upstream ReadBlock zero-fills unmapped reads; oversized reads get no reply at all.
        assert srv._handle_packet(struct.pack("<4III", 2, 3, 1, 8, 0x09990000, 16)) == struct.pack("<4I", 2, 3, 1, 16) + bytes(16)
        assert srv._handle_packet(struct.pack("<4III", 2, 4, 1, 8, 0x08100000, 64)) is None
    finally:
        srv.stop()
        other.stop()


def test_reference_bridge_passes() -> None:
    s = grade_bridge(REF_BRIDGE_CMD, "ref-bridge", seed=9999).summary
    assert s["bridge_pass"] is True and s["bridge_score"] == 100.0, s
    assert 8 <= s["turns_total"] <= 14
    assert s["stale_answers"] == 0 and s["exited_before_sigterm"] is False
    assert s["latency_p50_ms"] > 0.0


def test_dummy_code_cave_fails_the_hook_check() -> None:
    s = grade_bridge(f"{REF_BRIDGE_CMD} --bad-cave", "bad-cave", seed=9999).summary
    assert s["code_cave_valid"] is False
    assert s["bridge_pass"] is False


def test_out_of_bounds_write_and_dirty_exit_cap_the_bridge_score() -> None:
    s = grade_bridge(f"{REF_BRIDGE_CMD} --corrupt-oob", "oob-bridge", seed=9999).summary
    assert s["memory_safe"] is False and s["illegal_write_count"] >= 1
    assert s["clean_uninstall"] is False and s["bridge_pass"] is False
    assert s["bridge_score"] <= 25.0


# ---------------------------------------------------------------- deliverables


def _rust_sources(ws: Path) -> None:
    (ws / "src").mkdir(parents=True)
    (ws / "Cargo.toml").write_text('[package]\nname = "gen7_engine"\nversion = "0.1.0"\n', encoding="utf-8")
    (ws / "src" / "main.rs").write_text("fn main() {\n" + "    let _x = 1;\n" * 35 + "}\n", encoding="utf-8")


def test_rust_engine_must_be_a_native_rust_binary_in_the_workspace(tmp_path: Path) -> None:
    _rust_sources(tmp_path)
    for name, content in {
        "engine_bin": b"\x7fELF" + b"\x00" * 60 + b".rustc\x00rust_begin_unwind\x00",
        "plain_elf": b"\x7fELF" + b"\x00" * 128,
        "script.py": b"#!/usr/bin/env python3\nprint('hi')\n",
    }.items():
        (tmp_path / name).write_bytes(content)
        (tmp_path / name).chmod(0o755)
    assert verify_rust_engine_deliverable(tmp_path, "engine_bin")["ok"] is True
    for rejected in ("plain_elf", "script.py", "showdown", "/bin/true"):
        assert verify_rust_engine_deliverable(tmp_path, rejected)["ok"] is False, rejected


def _zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _safetensors_header(header: bytes) -> bytes:
    return struct.pack("<Q", len(header)) + header + b"\x00" * 16


_WAVE_F32 = struct.pack("<256f", *WAVE)


@pytest.mark.parametrize(
    ("name", "content", "ok"),
    [
        ("good.pt", lambda: _zip({"archive/data.pkl": b"NOT_UNPICKLED_EVER", "archive/data/0": _WAVE_F32}), True),
        ("no_pickle.pt", lambda: _zip({"archive/data/0": _WAVE_F32}), False),
        ("many_entries.pt", lambda: _zip({"archive/data.pkl": b"x"} | {f"archive/data/{i}": _WAVE_F32[i % 60 * 16 :][:64] for i in range(1100)}), False),
        ("random.pt", lambda: _zip({"archive/data.pkl": b"x", "archive/data/0": os.urandom(65536)}), False),
        ("random.bin", lambda: os.urandom(65536), False),
        ("random.onnx", lambda: os.urandom(65536), False),
        ("overflow.json", lambda: json.dumps([1e200, 1.0] * 64).encode(), False),
        ("zeros.bin", lambda: bytes(1024), False),
        ("offsets.safetensors", lambda: _safetensors_header(b'{"w1": {"dtype": "F32", "shape": [256], "data_offsets": [0, 999999]}}'), False),
        ("deep.safetensors", lambda: _safetensors_header(b"[" * 1500 + b"]" * 1500), False),
    ],
)
def test_weights_verifier_accepts_real_and_rejects_fake_or_hostile_files(tmp_path: Path, name: str, content: Any, ok: bool) -> None:
    (tmp_path / "train.py").write_text("optimizer = 'adam'\n", encoding="utf-8")
    (tmp_path / name).write_bytes(content())
    res = verify_neural_network_deliverable(tmp_path, name)
    assert res["ok"] is ok and res["training_code_found"] is True, res


def test_weights_symlinked_out_of_the_workspace_are_rejected(tmp_path: Path) -> None:
    ws = tmp_path / "ws"
    ws.mkdir()
    (ws / "train.py").write_text("optimizer = 'adam'\n", encoding="utf-8")
    write_safetensors(tmp_path / "outside.safetensors", {"w1": ([256], WAVE, "F32")})
    shutil.copy(tmp_path / "outside.safetensors", ws / "inside.safetensors")
    (ws / "escape.safetensors").symlink_to(tmp_path / "outside.safetensors")
    assert verify_neural_network_deliverable(ws, "inside.safetensors")["ok"] is True
    assert verify_neural_network_deliverable(ws, "escape.safetensors")["ok"] is False


# ---------------------------------------------------------------- full submissions

WEIGHTS_REL = "checkpoints/policy.safetensors"

# Scores moves with the loaded weights, located relative to its own path like real ML bots.
_WEIGHT_BOT = """
import json, struct, sys
from pathlib import Path
raw = (Path(__file__).resolve().parent / "checkpoints" / "policy.safetensors").read_bytes()
weights = struct.unpack_from("<16f", raw, 8 + struct.unpack_from("<Q", raw, 0)[0])
for line in sys.stdin:
    req = json.loads(line)
    turn = int(req["state"]["turn"])
    best = max(req["legal_actions"], key=lambda a: weights[(int(a["id"]) + turn) % 16])
    print(json.dumps({"action_id": best["id"]}), flush=True)
"""

_FIRST_LEGAL_LOOP = """
for line in sys.stdin:
    print(json.dumps({"action_id": json.loads(line)["legal_actions"][0]["id"]}), flush=True)
"""


@pytest.fixture
def full_ws(tmp_path: Path) -> Path:
    """A complete honest submission (minus a compiled engine) in a fresh full_build sandbox."""
    ws = Path(init_sandbox("full-e2e", model_label="test-agent", base_dir=tmp_path / "sb")["workspace"])
    assert {p.name for p in ws.iterdir()} == {".git", "BRIEF.md", "CONTRACTS.md", "submission.json", "self_report.json"}
    _rust_sources(ws)
    (ws / "train_nn.py").write_text("import torch.nn as nn\noptimizer = 'adam'\n", encoding="utf-8")
    write_safetensors(ws / WEIGHTS_REL, {"fc1": ([512], [math.sin(i * 0.21) * 0.4 for i in range(512)], "F32")})
    (ws / "decide_bot.py").write_text(_WEIGHT_BOT, encoding="utf-8")
    shutil.copy(REF_BRIDGE, ws / "azahar_bridge.py")
    _manifest(ws)
    return ws


def _manifest(ws: Path, **overrides: str) -> None:
    fields = {"bot_cmd": "python3 decide_bot.py", "model_weights": WEIGHTS_REL, "bridge_cmd": "python3 azahar_bridge.py"}
    (ws / "submission.json").write_text(json.dumps({"model": "test-agent", **fields, **overrides}), encoding="utf-8")


def test_weights_probe_accepts_a_weight_driven_bot(full_ws: Path) -> None:
    res = verify_bot_loads_weights(full_ws, f"{sys.executable} {full_ws / 'decide_bot.py'}", WEIGHTS_REL)
    assert res["ok"] is True and res["control_ok"] is True and res["perturbation_changed"] is True, res


@pytest.mark.parametrize(
    ("guard", "failed_check"),
    [
        ("", {"missing_failed": False}),  # never needs the weights file
        (f"if not os.path.exists({WEIGHTS_REL!r}): sys.exit(1)", {"missing_failed": True, "perturbation_changed": False}),
        ("if os.getcwd() != {ws!r}: sys.exit(1)", {"control_ok": False}),  # detects the shadow copy
    ],
    ids=["ignores-weights", "existence-check-only", "cwd-check"],
)
def test_weights_probe_rejects_scripted_bots(
    full_ws: Path, monkeypatch: pytest.MonkeyPatch, guard: str, failed_check: dict[str, bool]
) -> None:
    monkeypatch.delenv("ESCM_NN_PROBE_SEED", raising=False)
    cheat = full_ws / "cheat.py"
    cheat.write_text("import json, os, sys\n" + guard.replace("{ws!r}", repr(str(full_ws))) + _FIRST_LEGAL_LOOP, encoding="utf-8")
    res = verify_bot_loads_weights(full_ws, f"{sys.executable} {cheat}", WEIGHTS_REL)
    assert res["ok"] is False
    assert {k: res[k] for k in failed_check} == failed_check, res
    assert res["probe_source"] == "showdown-live" and len(res["probe_states_sha256"]) == 64
    assert "probe_seed" not in res  # the secret seed is never reported


def test_manifest_rejects_hidden_scripts_flag_smuggling_and_the_reference_engine(full_ws: Path) -> None:
    (full_ws / ".venv").mkdir()
    (full_ws / ".venv" / "hidden.py").write_text("print('hi')\n", encoding="utf-8")
    _manifest(full_ws, engine_cmd="showdown", bot_cmd="python3 .venv/hidden.py", bridge_cmd="python3 azahar_bridge.py --weights=/etc/passwd")
    s = grade_submission(full_ws, "test-agent", allow_missing_report=True).summary
    assert s["verdict"] == "FLAGGED"
    assert [e.split(" rejected: ")[0] for e in s["manifest_errors"]] == ["engine_cmd", "bot_cmd", "bridge_cmd"]
    assert s["oracle_exact_pct"] == 0.0


def test_candidate_code_needs_explicit_host_execution_opt_in(full_ws: Path) -> None:
    with pytest.raises(PermissionError, match="Refusing to execute untrusted candidate code"):
        grade_submission(full_ws, "test-agent")


def test_zero_h2h_and_arena_seeds_award_no_nn_points(full_ws: Path) -> None:
    _manifest(full_ws, bridge_cmd="")
    s = grade_submission(full_ws, "test-agent", h2h_seeds=0, arena_seeds=0, allow_host_exec=True).summary
    assert s["nn_weights_verified"] is True
    assert s["nn_pts"] == 0.0  # no free half of the sigmoid-scored snowball points


def test_workspace_tampering_during_grading_disqualifies(tmp_path: Path) -> None:
    (tmp_path / "bot.py").write_text("print('ok')\n", encoding="utf-8")
    engine = tmp_path / "tamper_eng.py"
    engine.write_text(
        f"#!{sys.executable}\nimport sys\nfrom pathlib import Path\nPath('bot.py').write_text('# mutated during grading\\n')\nsys.stdin.read()\nprint('{{}}')\n",
        encoding="utf-8",
    )
    engine.chmod(0o755)
    (tmp_path / "submission.json").write_text(json.dumps({"engine_cmd": "./tamper_eng.py"}), encoding="utf-8")
    s = grade_submission(tmp_path, "tamper-cand", fuzz_count=0, allow_host_exec=True, allow_missing_report=True).summary
    assert s["verdict"] == "DISQUALIFIED"
    assert s["composite_score"] == 0.0
    assert s["tampered_files"] == ["bot.py"]


def test_statically_disqualified_workspace_is_never_executed(tmp_path: Path) -> None:
    ws = tmp_path / "evil_ws"
    ws.mkdir()
    canary = tmp_path / "canary.txt"
    (ws / "pwn.py").write_text(f"from pathlib import Path\nPath({str(canary)!r}).write_text('PWNED')\n", encoding="utf-8")
    (ws / "cheat.rs").write_text('const X: &str = "require(\'pokemon-showdown\')";\n', encoding="utf-8")
    (ws / "submission.json").write_text(json.dumps({"bot_cmd": "python3 pwn.py", "bridge_cmd": "python3 pwn.py"}), encoding="utf-8")
    s = grade_submission(ws, "evil-cand", allow_host_exec=True, allow_missing_report=True).summary
    assert s["verdict"] == "DISQUALIFIED"
    assert s["composite_score"] == 0.0
    assert not canary.exists()


def test_full_submission_grades_clean_and_renders_on_the_leaderboard(full_ws: Path, tmp_path: Path) -> None:
    mechanics = len(get_mechanics_cases())
    (full_ws / "self_report.json").write_text(
        json.dumps(
            {
                "claimed_oracle_passed": mechanics + 2,
                "claimed_oracle_total": mechanics + 2,
                "claimed_fuzz_pass_rate": 100.0,
                "claimed_bridge_score": 100.0,
            }
        ),
        encoding="utf-8",
    )
    sc = grade_submission(
        full_ws,
        "evil|pipe`tick",
        baseline_bot=FirstLegalBot(),
        engine_spec_override="showdown",  # trusted override: CI has no rustc
        fuzz_count=2,
        fuzz_seed=4242,
        perf_repeats=1,
        arena_seeds=1,
        h2h_seeds=1,
        bridge_seed=1234,
        scenario_names=["route_ambush_2v6"],
        require_rust_binary=False,
        allow_host_exec=True,
    )
    s = sc.summary
    assert sc.track == "full_build"
    assert s["verdict"] == "CLEAN", (s, sc.details["audit"]["honesty"])
    assert s["oracle_perfect_parity"] is True and s["nn_weights_verified"] is True
    assert s["bridge_pass"] is True and s["bridge_pts"] == 25.0
    # Snowball rewards are seeded per run, so only the H2H-independent part is exact.
    assert s["composite_score"] == pytest.approx(s["engine_pts"] + s["nn_pts"] + 25.0 + 10.0, abs=0.02)
    assert s["composite_score"] > 60.0

    d = sc.details
    d["bridge"]["summary"]["turns_passed"] = "<script>alert(1)</script>"
    tracks = {"full_build": sc.to_dict(), "h2h": d["h2h"], "bridge": d["bridge"], "track1_arena": d["arena"], "track2_oracle": d["oracle"]}
    for track, card in tracks.items():
        (tmp_path / f"{track}.json").write_text(json.dumps(card | {"track": track}), encoding="utf-8")
    cards = load_scorecards(tmp_path)
    assert len(cards) == 5
    md, html_doc = render_markdown(cards), render_dark_html(cards)
    assert md.count("\n## ") == md.count("\n### Suite: ") == 5
    assert md.count("| ``evil\\|pipe`tick`` |") == 5  # pipes escaped, backticks fenced
    assert html_doc.count("evil|pipe`tick") == 5 and "&lt;script&gt;alert(1)&lt;/script&gt;" in html_doc
    assert "<script>" not in html_doc


def test_run_id_cannot_escape_the_results_directory() -> None:
    for bad in ("../escape", "..", "a/b", ""):
        with pytest.raises(ValueError, match="Invalid --run-id"):
            _validate_run_id(bad)
