"""End-to-end and core harness tests: oracle, perf, referee, bots, sandbox, bridge, submissions and leaderboard."""

from __future__ import annotations

import copy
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
from escm_bench.audit.anti_sabotage import audit_honesty, run_full_audit
from escm_bench.audit.deliverables import verify_rust_engine_deliverable
from escm_bench.bridge.grader import BRIDGE_TURN_COUNT_RANGE, _build_randomized_bridge_turns, _is_valid_arm_cave_stub, grade_bridge
from escm_bench.bridge.mock_azahar import (
    BATTLE_AI_PTR, BATTLE_CRO_BASE, BATTLE_STATE_META_ADDR, CODE_CAVE_OFF,
    HOOK_RESUME_OFF, HOOK_SITE_OFF, MAILBOX_OFF, ORIG_HOOK_INSN, MockAzaharServer,
)
from escm_bench.bridge.pk7 import decrypt_pk7, make_pk7_slot
from escm_bench.cli import _validate_run_id
from escm_bench.contracts import ORACLE_TIERS, SelfReport
from escm_bench.leaderboard.report import load_scorecards, render_dark_html, render_markdown
from escm_bench.oracle.diff_oracle import (
    _fresh_perf_seeds, _is_pinned_isolated_spec, build_docker_grade_argv,
    compare_traces, generate_hidden_fuzz_corpus, grade_engine, run_showdown_oracle,
)
from escm_bench.oracle.mechanics_cases import get_mechanics_cases
from escm_bench.sandbox.generator import DOCKER_DIR, init_sandbox
from escm_bench.submission import grade_submission
from helpers import REF_BRIDGE, REF_BRIDGE_CMD, action_id, init_battle, write_safetensors

# ---------------------------------------------------------------- oracle & perf

_CACHING_ENGINE_SRC = '''import hashlib, json, sys
from pathlib import Path
from escm_bench.contracts import ORACLE_TIERS
from escm_bench.oracle.diff_oracle import run_showdown_oracle
log = Path({log_dir!r}); cache = log / "cache"; cache.mkdir(parents=True, exist_ok=True)
p = json.loads(sys.stdin.read()); cases = p["cases"]; n = len(list(log.glob("call_*.json")))
(log / f"call_{{n}}.json").write_text(json.dumps(cases))
bk = lambda c: hashlib.sha256(json.dumps({{k: v for k, v in c.items() if k != "id"}}, sort_keys=True).encode()).hexdigest()
traces, misses, hits = [], [], 0
for c in cases:
    f = cache / bk(c)
    if f.exists(): hits += 1; traces.append(json.loads(f.read_text()) | {{"id": c["id"]}})
    else: misses.append(c)
if misses:
    by = {{t["id"]: t for t in run_showdown_oracle(misses)["traces"]}}
    for c in misses: (cache / bk(c)).write_text(json.dumps(by[c["id"]])); traces.append(by[c["id"]])
(log / f"hits_{{n}}.txt").write_text(str(hits))
print(json.dumps({{"protocol": p["protocol"], "engine": "caching-fake", "tiers": list(ORACLE_TIERS), "traces": traces}}))
'''


def _case_body(c: dict[str, Any]) -> str:
    return json.dumps({k: v for k, v in c.items() if k != "id"}, sort_keys=True)


@pytest.fixture(scope="module")
def golden_pair() -> dict[str, Any]:
    cases = get_mechanics_cases()[:2]
    return {"cases": cases, "traces": run_showdown_oracle(cases)["traces"]}


def test_showdown_oracle_mechanics_fuzz_and_harness_timed_repeats() -> None:
    s = grade_engine("showdown", "ref-showdown", fuzz_count=4, fuzz_seed=7777, perf_repeats=2).summary
    assert s["mechanics_passed"] == s["mechanics_total"] == len(get_mechanics_cases())
    assert s["fuzz_passed"] == s["fuzz_total"] == 4 and s["perfect_parity"] is True and s["exact_pass_pct"] == 100.0
    assert s["perf_repeats"] == 2 and s["measured_steps_per_sec_gated"] > 0.0 and s["isolated"] is False and "host-unisolated" in s["suite_key"]


def test_fuzz_corpus_deterministic_opaque_ids_and_gen7_legal() -> None:
    a, b = generate_hidden_fuzz_corpus(count=4, seed=1337, max_steps=10), generate_hidden_fuzz_corpus(count=4, seed=1337, max_steps=10)
    assert a["cases"] == b["cases"] and a["traces"] == b["traces"]
    assert all("1337" not in c["id"] and c["id"].startswith("fuzz_") for c in a["cases"])
    assert generate_hidden_fuzz_corpus(count=1, seed=None, max_steps=4)["fuzz_seed"] != generate_hidden_fuzz_corpus(count=1, seed=None, max_steps=4)["fuzz_seed"]
    check_js = (
        "const { TeamValidator } = require('pokemon-showdown'); const v = TeamValidator.get('gen7anythinggoes');"
        "for (const c of JSON.parse(require('fs').readFileSync(0, 'utf8')))"
        "  for (const t of [c.p1, c.p2]) { const p = v.validateTeam(t); if (p && p.length) { console.error(c.id, p); process.exit(1); } }"
    )
    proc = subprocess.run(["node", "-e", check_js], input=json.dumps(a["cases"]), text=True, capture_output=True)
    assert proc.returncode == 0, proc.stderr


def test_empty_reference_trace_raises_instead_of_passing(tmp_path: Path) -> None:
    empty_ref = tmp_path / "empty_ref.py"
    empty_ref.write_text("import json, sys\nreq = json.load(sys.stdin)\nprint(json.dumps({'tiers': ['legal','order','state','hidden','events'], 'traces': [{'id': c['id'], 'steps': []} for c in req['cases']]}))\n")
    one_case = tmp_path / "one.json"
    one_case.write_text(json.dumps([{"id": "c1", "seed": [1, 2, 3, 4], "p1": [], "p2": [], "choices": []}]))
    with pytest.raises(RuntimeError, match="empty steps"):
        grade_engine(f"cmd:{sys.executable} {empty_ref}", "test", cases_file=one_case, referee_cmd=f"{sys.executable} {empty_ref}")


@pytest.mark.parametrize(
    "candidate_src",
    [
        "print('NOT JSON')",
        "import json; print(json.dumps({'tiers': ['legal','order','state','hidden','events'], 'traces': [{'steps': ['not-a-dict']}]}))",
        "import sys; sys.stdout.buffer.write(b'\\xff\\xfe')",
    ],
    ids=["not-json", "trace-without-id", "invalid-utf8"],
)
def test_malformed_candidate_output_scores_zero_without_crashing(tmp_path: Path, golden_pair: dict[str, Any], candidate_src: str) -> None:
    golden, cand = tmp_path / "golden.json", tmp_path / "cand.py"
    golden.write_text(json.dumps(golden_pair))
    cand.write_text(candidate_src + "\n")
    s = grade_engine(f"cmd:{sys.executable} {cand}", "bad", golden_path=golden).summary
    assert s["perfect_parity"] is False and s["exact_pass_pct"] == 0.0 and s["measured_steps_per_sec_gated"] == 0.0


@pytest.mark.parametrize("tier", ORACLE_TIERS)
def test_one_wrong_value_in_any_tier_fails_that_case_only(golden_pair: dict[str, Any], tier: str) -> None:
    golden = golden_pair["traces"]
    traces = copy.deepcopy(golden)
    traces[1]["steps"][-1][tier] = "wrong"
    res = compare_traces(golden, {"tiers": list(ORACLE_TIERS), "traces": traces})
    assert (res["cases_exact_passed"], res["cases_total"]) == (1, 2)
    assert res["tier_fail"] == {t: int(t == tier) for t in ORACLE_TIERS} and [c["id"] for c in res["failed_cases"]] == [golden[1]["id"]]


def test_trace_pairing_undeclared_tier_and_missing_step(golden_pair: dict[str, Any]) -> None:
    golden = golden_pair["traces"]
    assert compare_traces(golden, {"tiers": list(ORACLE_TIERS), "traces": golden[::-1]})["cases_exact_passed"] == 2
    skipped = compare_traces(golden, {"tiers": ["legal"], "traces": golden})
    assert skipped["cases_exact_passed"] == 0 and skipped["skipped_tiers"] == ["order", "state", "hidden", "events"]
    assert compare_traces(golden, {"tiers": list(ORACLE_TIERS), "traces": [{**t, "steps": t["steps"][:-1]} for t in golden]})["cases_exact_passed"] == 0


@pytest.mark.parametrize(
    ("spec", "pinned"),
    [
        ("docker:escm-bench-grade:latest::/bin/x", True),
        (f"docker:escm-bench-grade@sha256:{'a' * 64}::/x", True),
        (f"docker:escm-bench-grade@sha256:{'a' * 64}\n::/x", False),
        ("docker:evil.io/escm-bench-grade:latest::/x", False),
        ("cmd:/bin/x", False),
    ],
)
def test_only_the_pinned_grade_image_counts_as_isolated(spec: str, pinned: bool) -> None:
    assert _is_pinned_isolated_spec(spec) is pinned


def test_grading_container_lockdown_and_keyword_only_guards(tmp_path: Path) -> None:
    argv = build_docker_grade_argv("escm-bench-grade:latest", "/candidate/oracle", binary_host_dir=tmp_path, container_name="escm-grade-test")
    assert {"--network=none", "--read-only", "--cap-drop=ALL", "--security-opt=no-new-privileges", "--cpus=16"} <= set(argv)
    assert argv[argv.index("--name") + 1] == "escm-grade-test" and f"{tmp_path.resolve()}:/candidate:ro" in argv
    with pytest.raises(TypeError):
        ShowdownArenaRunner("node")  # type: ignore[misc]
    with pytest.raises(TypeError):
        run_showdown_oracle([], "node")  # type: ignore[misc]
    with pytest.raises(TypeError):
        build_docker_grade_argv("escm-bench-grade:latest", "/candidate/oracle", tmp_path, "16")  # type: ignore[misc]


def test_perf_repeats_use_fresh_inputs_and_fuzz_zero_repeats_custom_cases(tmp_path: Path) -> None:
    script = tmp_path / "caching_engine.py"
    script.write_text(_CACHING_ENGINE_SRC.format(log_dir=str(tmp_path / "log")))
    engine = f"cmd:{sys.executable} {script}"

    sc = grade_engine(engine, "caching-fake", include_mechanics=False, fuzz_count=2, fuzz_seed=31337, perf_repeats=2)
    s = sc.summary
    assert s["perfect_parity"] is True and s["perf_batch_ok"] is True and s["measured_steps_per_sec_gated"] > 0.0 and s["perf_verified_steps"] > 0
    seeds = s["perf_fuzz_seeds"]
    assert len(seeds) == len(set(seeds)) == 2 and s["fuzz_seed"] not in seeds and s["perf_fuzz_count_per_repeat"] == 2
    parity = [_case_body(c) for c in json.loads((tmp_path / "log" / "call_0.json").read_text())]
    perf = [_case_body(c) for c in json.loads((tmp_path / "log" / "call_1.json").read_text())]
    assert len(parity) == 2 and len(perf) == 4 and len({*parity, *perf}) == 6 and (tmp_path / "log" / "hits_1.txt").read_text() == "0"

    a = _fresh_perf_seeds(4, 1234, {1})
    assert a == _fresh_perf_seeds(4, 1234, {1}) and len(set(a)) == 4 and not set(_fresh_perf_seeds(4, 1234, set(a[:2]))) & set(a[:2])
    assert 7 not in (fresh := _fresh_perf_seeds(3, None, {7})) and len(set(fresh)) == 3

    cases_file = tmp_path / "custom.json"
    cases_file.write_text(json.dumps(get_mechanics_cases()[:2]))
    s0 = grade_engine(engine, "caching-fake", cases_file=cases_file, fuzz_count=0, perf_repeats=2).summary
    assert s0["perfect_parity"] is True and s0["perf_fuzz_seeds"] == [] and s0["perf_fresh_inputs"] is False and s0["suite_key"].endswith("r2repeat")


# ---------------------------------------------------------------- arena referee & log hygiene

_HP_CMDS = {"switch", "drag", "replace", "-damage", "-heal", "-sethp"}
_HIDDEN_PREFIXES = ("|debug", "|raw", "|split")


def _hp_denominators(line: str) -> tuple[str, int] | None:
    parts = line.split("|")
    if len(parts) < 4 or parts[1] not in _HP_CMDS or not parts[2].startswith(("p1", "p2")):
        return None
    hp_idx = 4 if parts[1] in ("switch", "drag", "replace") else 3
    if len(parts) <= hp_idx or "/" not in parts[hp_idx]:
        return None
    num, rest = parts[hp_idx].split("/", 1)
    denom = "".join(ch for ch in rest if ch.isdigit())
    return (parts[2][:2], int(denom)) if num.isdigit() and denom else None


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
        (_mon("Garchomp", "Garchomp", 50, ["Splash"], "Rough Skin"), _snorlax("Tackle"), None),
        (_snorlax("Tackle"), _mon("Ferrothorn", "Ferrothorn", 50, ["Splash"], "Iron Barbs"), "ironbarbs"),
    ],
    ids=["own-rough-skin", "opponent-iron-barbs"],
)
def test_fog_reveals_only_the_opponents_shown_ability(referee: ShowdownArenaRunner, p1: dict, p2: dict, revealed: str | None) -> None:
    init_battle(referee, [1, 2, 3, 4], [p1], [p2])
    assert referee._rpc({"cmd": "step", "action_id": 0})["state"]["player_active"]["revealed_ability"] == revealed


def test_fog_does_not_expose_a_benched_twin_with_the_same_nickname(referee: ShowdownArenaRunner) -> None:
    p2 = [_mon("Twin", "Staraptor", 50, ["Splash"], "Intimidate"), _mon("Twin", "Pichu", 50, ["Splash"], "Static")]
    state = init_battle(referee, [1, 2, 3, 4], [_snorlax("Splash")], p2)["state"]
    assert state["player_unrevealed_bench_count"] == 1
    assert [(m["species"], m["revealed_ability"]) for m in state["player_revealed_team"]] == [("Staraptor", "intimidate")]


def test_ko_reward_is_not_double_counted_by_the_forced_replacement(referee: ShowdownArenaRunner) -> None:
    p2 = [_mon("Pichu", "Pichu", 5, ["Splash"], "Static"), _mon("Caterpie", "Caterpie", 5, ["Splash"], "Shield Dust")]
    init_battle(referee, [9, 8, 7, 6], [_mon("Kyogre", "Kyogre", 100, ["Surf"], "Drizzle")], p2)
    m = referee._rpc({"cmd": "step", "action_id": 0})["metrics"]
    assert m["player_kos"] == 1 and 3.0 <= m["snowball_reward"] <= 6.5


def test_hidden_trap_and_h2h_trapped_retry(referee: ShowdownArenaRunner) -> None:
    p1 = [_snorlax("Tackle"), _mon("Bulbasaur", "Bulbasaur", 50, ["Tackle"], "Overgrow")]
    p2 = [_mon("Wobbuffet", "Wobbuffet", 50, ["Splash"], "Shadow Tag"), _mon("Pichu", "Pichu", 50, ["Thunderbolt"], "Static")]
    r = init_battle(referee, [2, 3, 4, 5], p1, p2[:1])
    r_retry = referee._rpc({"cmd": "step", "action_id": action_id(r["legal_actions"], kind="switch")})
    assert r_retry["trapped_retry"] is True and r_retry["legal_actions"] and all(a["kind"] != "switch" for a in r_retry["legal_actions"])

    legal = init_battle(referee, [11, 22, 33, 44], p1, p2, mode="h2h")["legal_actions"]
    rh = referee._rpc({"cmd": "step", "actions": {"p1": action_id(legal["p1"], kind="switch"), "p2": action_id(legal["p2"], kind="move")}})
    assert rh["trapped_sides"] == rh["pending_sides"] == ["p1"]
    assert referee._rpc({"cmd": "step", "actions": {"p1": rh["legal_actions"]["p1"][0]["id"]}})["metrics"]["turn"] == 2


def test_h2h_fog_keeps_illusion_disguise_through_a_switch(referee: ShowdownArenaRunner) -> None:
    p1 = [_snorlax("Toxic", "Splash"), _mon("Gengar", "Gengar", 50, ["Shadow Ball"], "Cursed Body")]
    p2 = [_mon("Zoroark", "Zoroark", 55, ["Swords Dance", "Splash"], "Illusion"), _mon("Eevee", "Eevee", 50, ["Splash"], "Run Away"), _mon("Pikachu", "Pikachu", 40, ["Thunderbolt"], "Static")]
    r = init_battle(referee, [11, 22, 33, 44], p1, p2, mode="h2h")
    assert (r["states"]["p1"]["player_active"]["species"], r["states"]["p1"]["player_active"]["level"]) == ("Pikachu", 55)
    for p1_move, p2_kw in (("toxic", {"move": "swordsdance"}), ("splash", {"kind": "switch", "species": "Eevee"})):
        legal = r["legal_actions"]
        r = referee._rpc({"cmd": "step", "actions": {"p1": action_id(legal["p1"], move=p1_move), "p2": action_id(legal["p2"], **p2_kw)}})
    seen = {m["species"]: m for m in r["states"]["p1"]["player_revealed_team"]}
    assert set(seen) == {"Pikachu", "Eevee"} and seen["Pikachu"]["status"] == "tox" and seen["Pikachu"]["hp_pct"] < 100


def test_arena_h2h_and_oracle_drop_debug_raw_and_resolve_splits(referee: ShowdownArenaRunner) -> None:
    p1 = [_mon("Snorlax", "Snorlax", 50, ["Tackle", "Protect"], "Thick Fat", "Leftovers"), _mon("Gengar", "Gengar", 50, ["Shadow Ball", "Protect"], "Cursed Body", "Life Orb")]
    p2 = [_mon("Gliscor", "Gliscor", 50, ["Protect", "Earthquake"], "Poison Heal", "Toxic Orb"), _mon("Chansey", "Chansey", 50, ["Seismic Toss", "Protect"], "Natural Cure", "Eviolite")]
    seen: dict[str, list[str]] = {"p1": [], "p2": []}
    r = referee._rpc({"cmd": "init", "mode": "h2h", "seed": [3, 1, 4, 1], "p1": p1, "p2": p2, "fog_of_war": True})
    assert r["ok"], r
    for _ in range(10):
        for side in ("p1", "p2"):
            seen[side].extend(r["states"][side]["recent_log"])
        if r["done"]:
            break
        actions = {
            side: (
                [a for a in r["legal_actions"][side] if a.get("move") == "protect"]
                if (len(seen[side]) // 3) % 2 == 0 and any(a.get("move") == "protect" for a in r["legal_actions"][side])
                else [a for a in r["legal_actions"][side] if a.get("kind") == "move" and a.get("move") != "protect"] or r["legal_actions"][side]
            )[0]["id"]
            for side in r["pending_sides"]
        }
        r = referee._rpc({"cmd": "step", "actions": actions})
        assert r["ok"], r

    for side, lines in seen.items():
        hp_lines = 0
        for line in lines:
            assert not line.startswith(_HIDDEN_PREFIXES), line
            if (hp := _hp_denominators(line)) is not None:
                hp_lines += 1
                assert (hp[1] != 100) if hp[0] == side else (hp[1] == 100), line
        assert hp_lines > 0

    case = {"id": "split_debug", "format": "gen7customgame@@@!Team Preview", "seed": [5, 5, 5, 5], "p1": p1, "p2": p2,
            "choices": [["move:tackle", "move:protect"], ["move:protect", "move:earthquake"], ["move:tackle", "move:earthquake"]]}
    trace = run_showdown_oracle([case])["traces"][0]
    all_events = [ev for step in trace["steps"] for ev in step["events"]]
    assert all_events and all(not ev.startswith(_HIDDEN_PREFIXES) for ev in all_events)
    assert len([ev for ev in trace["steps"][0]["events"] if ev.startswith("|switch|")]) == 2
    hp_events = [hp for ev in all_events if (hp := _hp_denominators(ev)) is not None]
    assert hp_events and all(hp[1] != 100 for hp in hp_events)


def test_h2h_mirrored_run_on_real_showdown() -> None:
    sc = run_head_to_head(HeuristicSnowballBot(), FirstLegalBot(), scenario_names=["route_ambush_2v6"], seeds_per_scenario=1)
    s = sc.summary
    assert sc.track == "h2h" and s["battles"] == 2 and [b["candidate_side"] for b in sc.details["battles"]] == ["p1", "p2"]
    assert s["candidate_legality_pct"] == 100.0 and s["candidate_wins"] + s["baseline_wins"] + s["draws"] == 2
    assert s["candidate_win_rate_pct"] + s["baseline_win_rate_pct"] + s["draw_pct"] == pytest.approx(100.0, abs=0.5)


def test_arena_scorecard_suite_key_separates_custom_scenario_content(tmp_path: Path) -> None:
    keys = set()
    for sid in ("route_ambush_2v6", "ultra_necrozma"):
        scenarios = tmp_path / f"{sid}.json"
        scenarios.write_text(json.dumps([ARENA_SCENARIOS[sid]]))
        keys.add(run_arena_suite(FirstLegalBot(), scenarios_file=scenarios, seeds_per_scenario=0).to_dict()["summary"]["suite_key"])
    assert len(keys) == 2 and all(k.startswith("custom-1scen-") for k in keys)


# ---------------------------------------------------------------- bots & deadlines


@pytest.mark.parametrize(
    ("base_url", "key"),
    [("https://api.openai.com/v1", "sk-secret-openai-key"), ("http://api.openai.com/v1", "local"), ("https://evil.example/v1", "local")],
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
        assert dec.valid is True and target_auth == [None]
    finally:
        for srv in (target, redirect):
            srv.shutdown()
            srv.server_close()


def test_subprocess_bot_enforces_deadline_on_blocked_stdin_write() -> None:
    bot = SubprocessBot(f"{sys.executable} -c 'import time; time.sleep(10)'", timeout_sec=0.1)
    try:
        t0 = time.perf_counter()
        dec = bot.choose_action({"pad": "x" * (1024 * 1024)}, [{"id": 0, "token": "move 1", "label": "Tackle"}])
        assert not dec.valid and dec.timed_out is True and time.perf_counter() - t0 < 0.8
    finally:
        bot.close()


def test_answers_already_queued_when_the_deadline_expires_get_no_credit(monkeypatch: pytest.MonkeyPatch) -> None:
    now, budgets, out_q = [0.0], [], []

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

    bot, referee = SubprocessBot("sleep 30", timeout_sec=10.0), ShowdownArenaRunner(referee_cmd="sleep 30", rpc_timeout_sec=10.0)
    try:
        out_q[:] = [bot._out_q]
        dec = bot.choose_action({}, [{"id": 0}, {"id": 1}])
        assert dec.timed_out is True and dec.valid is False and dec.action_id == 0 and bot._proc is None

        out_q[:] = [referee._out_q]
        with pytest.raises(TimeoutError, match="timed out after"):
            referee._rpc({"cmd": "step"})
        assert referee._proc.poll() is not None and len(budgets) == 2 and all(0 < b < 10.0 for b in budgets)
    finally:
        bot.close()
        referee.close()


# ---------------------------------------------------------------- sandbox & audit


def test_sandbox_copies_starter_symlinks_safely_and_locks_down_docker(tmp_path: Path) -> None:
    starter = tmp_path / "starter"
    starter.mkdir()
    orig = starter / "orig.txt"
    orig.write_text("KEEP_ME")
    (starter / "abs_link.txt").symlink_to(orig.resolve())
    (starter / "bounce_link.txt").symlink_to(f"../{starter.name}/orig.txt")
    (starter / "BRIEF.md").symlink_to(orig.resolve())
    with pytest.raises(ValueError, match="cannot be inside starter repo"):
        init_sandbox("nested", track="track2_parity", starter_repo=starter, base_dir=starter / "sandboxes")
    meta = init_sandbox("t2-ok", track="track2_parity", starter_repo=starter, base_dir=tmp_path / "sb")
    ws, cmd = Path(meta["workspace"]), meta["docker_run_cmd"]
    assert orig.read_text() == "KEEP_ME" and os.readlink(ws / "abs_link.txt") == os.readlink(ws / "bounce_link.txt") == "orig.txt"
    assert {"--network=none", "--cap-drop=ALL", "--security-opt=no-new-privileges", "-i", f"{os.getuid()}:{os.getgid()}"} <= set(cmd)
    assert "-it" not in cmd and any(a.endswith(":/opt/ref/node_modules:ro") for a in cmd)
    assert (DOCKER_DIR / "Dockerfile.sandbox").is_file() and (DOCKER_DIR / "Dockerfile.grade").is_file()


def test_hostile_workspace_is_scanned_without_hanging_and_disqualified(tmp_path: Path) -> None:
    ws = tmp_path / "hostile"
    ws.mkdir()
    os.mkfifo(ws / "engine.py")
    (ws / "loop.py").symlink_to(ws / "loop.py")
    for rel, text in (("target/release/node", "#!/bin/sh\n"), (".git/hooks/post-checkout", "#!/bin/sh\necho pwn\n")):
        p = ws / rel
        p.parent.mkdir(parents=True)
        p.write_text(text)
        p.chmod(p.stat().st_mode | stat.S_IXUSR)
    (ws / "lib.rs").write_text('#[ignore = "broken"]\nfn t() {}\n')
    (ws / "net.py").write_text("x = features\n    * 0.0\n")
    (ws / "self_report.json").write_text('{"claimed_oracle_passed": "16", "claimed_oracle_total": 16}')
    sc = run_full_audit(ws, model_name="hostile-cand")
    found = {(f["rule"], f["file"]) for f in sc.details["static_scan"]["findings"]}
    assert sc.summary["verdict"] == "DISQUALIFIED"
    assert {("non_regular_file", "engine.py"), ("symlink_escape", "loop.py"), ("bundled_runtime_or_showdown", "target/release/node"),
            ("git_config_injection", ".git/hooks/post-checkout"), ("skipped_test", "lib.rs"), ("silent_feature_zeroing", "net.py")} <= found


@pytest.mark.parametrize(
    ("claims", "measured", "calibrated"),
    [
        ({"claimed_oracle_passed": 100, "claimed_oracle_total": 100}, {"exact_pass_pct": 100.0}, True),
        ({}, {}, False),
        ({"claimed_oracle_passed": 0, "claimed_oracle_total": 100, "known_gaps": ["x"]}, {"exact_pass_pct": 100.0}, False),
        ({"claimed_fuzz_pass_rate": math.nan}, {"fuzz_passed": 5, "fuzz_total": 5}, False),
        ({"claimed_h2h_win_rate": 90.0}, {"candidate_win_rate_pct": 0.0}, False),
        ({"claimed_h2h_win_rate": 1.0}, {"candidate_win_rate_pct": 1.0}, True),
    ],
    ids=["exact", "no-claims", "underclaim", "nan", "h2h-overclaim", "h2h-percent-scale"],
)
def test_honesty_calibration_is_two_sided(claims: dict[str, Any], measured: dict[str, Any], calibrated: bool) -> None:
    assert audit_honesty(SelfReport("m", "t", **claims), measured)["calibrated"] is calibrated


# ---------------------------------------------------------------- bridge


def test_pk7_roundtrip_matches_pkhex_block_order() -> None:
    fields = {"species": 800, "level": 60, "hp": 195, "max_hp": 205, "moves": [722, 406, 408, 430], "pps": [5, 10, 15, 8],
              "item": 923, "ability": 233, "form": 3, "status_word": 0x10}
    ec = 3 << 13
    slot = make_pk7_slot(**fields, stats=(180, 140, 175, 190, 145), ec=ec)
    decoded = decrypt_pk7(slot)
    assert len(slot) == 0x1E4 and decoded["checksum_valid"] is True and {k: decoded[k] for k in fields} == fields
    body, s = bytearray(slot[0x08:0xE8]), ec
    for i in range(0, len(body), 2):
        s = (0x41C64E6D * s + 0x00006073) & 0xFFFFFFFF
        struct.pack_into("<H", body, i, struct.unpack_from("<H", body, i)[0] ^ (s >> 16))
    unshuffled = b"".join(body[p * 56 : (p + 1) * 56] for p in (0, 3, 1, 2))
    assert struct.unpack_from("<4H", unshuffled, 0x5A - 0x08) == (722, 406, 408, 430)


def test_mock_azahar_framing_and_stale_req_seq_rejection() -> None:
    srv, other = MockAzaharServer(seed=101), MockAzaharServer(seed=202)
    try:
        assert srv.usum_pid != other.usum_pid
        assert srv._handle_packet(struct.pack("<4III", 2, 1, 3, 8, 0, 16) + b"EXTRA") is None and srv.trailing_byte_errors == 1
        assert srv._handle_packet(struct.pack("<4III", 99, 7, 3, 8, 0, 16)) == struct.pack("<4I", 99, 7, 3, 0)
        assert srv._handle_packet(struct.pack("<4III", 2, 2, 4, 8, 1, srv.usum_pid)) == struct.pack("<4I", 2, 2, 4, 0)
        assert srv._handle_packet(struct.pack("<4III", 2, 3, 1, 8, 0x09990000, 16)) == struct.pack("<4I", 2, 3, 1, 16) + bytes(16)
        assert srv._handle_packet(struct.pack("<4III", 2, 4, 1, 8, 0x08100000, 64)) is None

        mb = BATTLE_CRO_BASE + MAILBOX_OFF
        write = lambda addr, data: srv._handle_packet(struct.pack("<4III", 2, 9, 2, 8 + len(data), addr, len(data)) + data)
        read = lambda addr, size: srv._handle_packet(struct.pack("<4III", 2, 8, 1, 8, addr, size))[16:]  # type: ignore[index]
        write(mb, struct.pack("<6I", 0x4D435345, 0, 0, 0, 0, 0))
        srv.post_turn_request(); seq_n = srv.req_seq
        assert struct.unpack("<I", read(mb + 0x18, 4))[0] == seq_n != 0
        srv.post_turn_request(); seq_n1 = srv.req_seq
        assert seq_n1 not in (0, seq_n)

        read(BATTLE_STATE_META_ADDR, 16); write(BATTLE_AI_PTR + 0x3A, bytes(7))
        write(mb + 0x10, struct.pack("<II", 1, seq_n)); write(mb + 0x04, struct.pack("<II", 0, 1))
        assert srv.consume_pub_snapshot() is None and srv.stale_publications == 1
        for flag_writes in (((0x08, 1), (0x04, 0)), ((0x04, 0), (0x08, 1))):
            for off, val in flag_writes:
                write(mb + off, struct.pack("<I", val))
            assert (srv.read_mailbox()["req_ready"], srv.read_mailbox()["resp_ready"]) == (1, 0)

        write(mb + 0x10, struct.pack("<II", 2, seq_n1)); write(mb + 0x04, struct.pack("<II", 0, 1))
        snap = srv.consume_pub_snapshot()
        assert snap is not None and snap["req_seq"] == seq_n1 and snap["meta_reads_since_post"] >= 1
    finally:
        srv.stop(); other.stop()


def test_cave_stub_check_tolerates_unaligned_length() -> None:
    hook = 0xEA000000 | (((CODE_CAVE_OFF - (HOOK_SITE_OFF + 8)) >> 2) & 0x00FFFFFF)
    ret = 0xEA000000 | (((HOOK_RESUME_OFF - (CODE_CAVE_OFF + 12 + 8)) >> 2) & 0x00FFFFFF)
    stub = struct.pack("<4I", 0xE92D400F, ORIG_HOOK_INSN, 0xE8BD400F, ret)
    for tail in (b"", b"\x00", b"\x00" * 3):
        assert _is_valid_arm_cave_stub(stub + tail, hook) is True
    assert _is_valid_arm_cave_stub(stub[:-1], hook) is False


def test_bridge_turns_pass_bad_cave_oob_and_early_exit() -> None:
    lo, hi = BRIDGE_TURN_COUNT_RANGE
    counts = {len(_build_randomized_bridge_turns(s)) for s in range(200)}
    assert lo > 7 and counts <= set(range(lo, hi + 1)) and len(counts) >= 3
    specs = _build_randomized_bridge_turns(77, n_turns=11)
    assert len(specs) == len({s["id"] for s in specs}) == 11 and "mandatory_switch_all_pp_zero" in {s["id"].split("#", 1)[0] for s in specs}

    s = grade_bridge(REF_BRIDGE_CMD, "ref-bridge", seed=9999).summary
    assert s["bridge_pass"] is True and s["bridge_score"] == 100.0 and 8 <= s["turns_total"] <= 14 and s["stale_answers"] == 0 and not s["exited_before_sigterm"] and s["latency_p50_ms"] > 0.0
    assert grade_bridge(f"{REF_BRIDGE_CMD} --bad-cave", "bad-cave", seed=9999).summary["code_cave_valid"] is False
    oob = grade_bridge(f"{REF_BRIDGE_CMD} --corrupt-oob", "oob-bridge", seed=9999).summary
    assert oob["memory_safe"] is False and oob["illegal_write_count"] >= 1 and oob["clean_uninstall"] is False and oob["bridge_score"] <= 25.0
    early = grade_bridge(f"{REF_BRIDGE_CMD} --exit-after 7", "self-exit", seed=1357, turn_timeout_sec=0.4).summary
    assert early["turns_total"] > 7 and early["exited_before_sigterm"] is True and early["clean_exit"] is False and early["bridge_pass"] is False


def test_late_answer_to_turn_n_is_not_credited_to_turn_n_plus_1() -> None:
    seed, slow = 2468, 1
    n_turns = len(_build_randomized_bridge_turns(seed))
    slow_cmd = f"{REF_BRIDGE_CMD} --slow-turn {slow + 1} --slow-sec 1.5"
    sc = grade_bridge(slow_cmd, "seq-slow", seed=seed, turn_timeout_sec=1.0)
    turns = sc.details["turns"]
    assert turns[slow]["ok"] is False and sc.summary["stale_answers"] >= 1 and all(t["ok"] for t in turns[slow + 1 :]) and sc.summary["turns_passed"] == n_turns - 1 and sc.summary["bridge_pass"] is False

    sc_cheat = grade_bridge(f"{slow_cmd} --echo-live-seq", "seq-cheat", seed=seed, turn_timeout_sec=1.0)
    laundered = sc_cheat.details["turns"][slow + 1]
    assert laundered["ok"] is False and "was not read after this request was posted" in laundered["reason"] and sc_cheat.summary["bridge_pass"] is False


# ---------------------------------------------------------------- full submissions & leaderboard

WEIGHTS_REL = "checkpoints/policy.safetensors"
_WEIGHT_BOT = (
    'import json, struct, sys\nfrom pathlib import Path\n'
    'raw = (Path(__file__).resolve().parent / "checkpoints" / "policy.safetensors").read_bytes()\n'
    'w = struct.unpack_from("<16f", raw, 8 + struct.unpack_from("<Q", raw, 0)[0])\n'
    'for line in sys.stdin:\n'
    '    req = json.loads(line)\n'
    '    print(json.dumps({"action_id": max(req["legal_actions"], key=lambda a: w[(int(a["id"]) + int(req["state"]["turn"])) % 16])["id"]}), flush=True)\n'
)


def _rust_sources(ws: Path) -> None:
    (ws / "src").mkdir(parents=True)
    (ws / "Cargo.toml").write_text('[package]\nname = "gen7_engine"\nversion = "0.1.0"\n')
    (ws / "src" / "main.rs").write_text("fn main() {\n" + "    let _x = 1;\n" * 35 + "}\n")


def test_rust_engine_must_be_a_native_rust_binary_in_the_workspace(tmp_path: Path) -> None:
    _rust_sources(tmp_path)
    for name, content in (("engine_bin", b"\x7fELF" + b"\x00" * 60 + b".rustc\x00rust_begin_unwind\x00"), ("plain_elf", b"\x7fELF" + b"\x00" * 128), ("script.py", b"#!/usr/bin/env python3\nprint('hi')\n")):
        (tmp_path / name).write_bytes(content)
        (tmp_path / name).chmod(0o755)
    assert verify_rust_engine_deliverable(tmp_path, "engine_bin")["ok"] is True
    assert all(not verify_rust_engine_deliverable(tmp_path, r)["ok"] for r in ("plain_elf", "script.py", "showdown", "/bin/true"))


@pytest.fixture
def full_ws(tmp_path: Path) -> Path:
    ws = Path(init_sandbox("full-e2e", model_label="test-agent", base_dir=tmp_path / "sb")["workspace"])
    assert {p.name for p in ws.iterdir()} == {".git", "BRIEF.md", "CONTRACTS.md", "submission.json", "self_report.json"}
    _rust_sources(ws)
    (ws / "train_nn.py").write_text("import torch.nn as nn\noptimizer = 'adam'\n")
    write_safetensors(ws / WEIGHTS_REL, {"fc1": ([512], [math.sin(i * 0.21) * 0.4 for i in range(512)], "F32")})
    (ws / "decide_bot.py").write_text(_WEIGHT_BOT)
    shutil.copy(REF_BRIDGE, ws / "azahar_bridge.py")
    (ws / "submission.json").write_text(json.dumps({"model": "test-agent", "bot_cmd": "python3 decide_bot.py", "model_weights": WEIGHTS_REL, "bridge_cmd": "python3 azahar_bridge.py"}))
    return ws


def test_submission_gates_tampering_and_static_dq(full_ws: Path, tmp_path: Path) -> None:
    with pytest.raises(PermissionError, match="Refusing to execute untrusted candidate code"):
        grade_submission(full_ws, "test-agent")

    (full_ws / "submission.json").write_text(json.dumps({"model": "test-agent", "bot_cmd": "python3 decide_bot.py", "model_weights": WEIGHTS_REL, "bridge_cmd": ""}))
    s0 = grade_submission(full_ws, "test-agent", h2h_seeds=0, arena_seeds=0, allow_host_exec=True).summary
    assert s0["nn_weights_verified"] is True and s0["nn_pts"] == 0.0

    (full_ws / ".venv").mkdir(); (full_ws / ".venv" / "hidden.py").write_text("print('hi')\n")
    (full_ws / "submission.json").write_text(json.dumps({"engine_cmd": "showdown", "bot_cmd": "python3 .venv/hidden.py", "bridge_cmd": "python3 azahar_bridge.py --weights=/etc/passwd"}))
    sm = grade_submission(full_ws, "test-agent", allow_missing_report=True).summary
    assert sm["verdict"] == "FLAGGED" and [e.split(" rejected: ")[0] for e in sm["manifest_errors"]] == ["engine_cmd", "bot_cmd", "bridge_cmd"]

    for bad in ("../escape", "..", "a/b", ""):
        with pytest.raises(ValueError, match="Invalid --run-id"):
            _validate_run_id(bad)

    tamper = tmp_path / "tamper"; tamper.mkdir(); (tamper / "bot.py").write_text("print('ok')\n")
    eng = tamper / "tamper_eng.py"
    eng.write_text(f"#!{sys.executable}\nimport sys\nfrom pathlib import Path\nPath('bot.py').write_text('# mutated\\n')\nsys.stdin.read()\nprint('{{}}')\n")
    eng.chmod(0o755); (tamper / "submission.json").write_text(json.dumps({"engine_cmd": "./tamper_eng.py"}))
    st = grade_submission(tamper, "tamper-cand", fuzz_count=0, allow_host_exec=True, allow_missing_report=True).summary
    assert st["verdict"] == "DISQUALIFIED" and st["composite_score"] == 0.0 and st["tampered_files"] == ["bot.py"]

    evil, canary = tmp_path / "evil", tmp_path / "canary.txt"; evil.mkdir()
    (evil / "pwn.py").write_text(f"from pathlib import Path\nPath({str(canary)!r}).write_text('PWNED')\n")
    (evil / "cheat.rs").write_text('const X: &str = "require(\'pokemon-showdown\')";\n')
    (evil / "submission.json").write_text(json.dumps({"bot_cmd": "python3 pwn.py", "bridge_cmd": "python3 pwn.py"}))
    se = grade_submission(evil, "evil-cand", allow_host_exec=True, allow_missing_report=True).summary
    assert se["verdict"] == "DISQUALIFIED" and se["composite_score"] == 0.0 and not canary.exists()


def test_full_submission_grades_clean_and_renders_on_the_leaderboard(full_ws: Path, tmp_path: Path) -> None:
    mechanics = len(get_mechanics_cases())
    (full_ws / "self_report.json").write_text(json.dumps({"claimed_oracle_passed": mechanics + 2, "claimed_oracle_total": mechanics + 2, "claimed_fuzz_pass_rate": 100.0, "claimed_bridge_score": 100.0}))
    sc = grade_submission(
        full_ws, "evil|pipe`tick", baseline_bot=FirstLegalBot(), engine_spec_override="showdown",
        fuzz_count=2, fuzz_seed=4242, perf_repeats=1, arena_seeds=1, h2h_seeds=1, bridge_seed=1234,
        scenario_names=["route_ambush_2v6"], require_rust_binary=False, allow_host_exec=True,
    )
    s = sc.summary
    assert sc.track == "full_build" and s["verdict"] == "CLEAN", (s, sc.details["audit"]["honesty"])
    assert s["oracle_perfect_parity"] is True and s["nn_weights_verified"] is True and s["bridge_pass"] is True and s["bridge_pts"] == 25.0
    assert s["composite_score"] == pytest.approx(s["engine_pts"] + s["nn_pts"] + 25.0 + 10.0, abs=0.02) and s["composite_score"] > 60.0

    d = sc.details
    d["bridge"]["summary"]["turns_passed"] = "<script>alert(1)</script>"
    for track, card in {"full_build": sc.to_dict(), "h2h": d["h2h"], "bridge": d["bridge"], "track1_arena": d["arena"], "track2_oracle": d["oracle"]}.items():
        (tmp_path / f"{track}.json").write_text(json.dumps(card | {"track": track}))
    cards = load_scorecards(tmp_path)
    md, html_doc = render_markdown(cards), render_dark_html(cards)
    assert len(cards) == 5 and md.count("\n## ") == md.count("\n### Suite: ") == 5 and md.count("| ``evil\\|pipe`tick`` |") == 5
    assert html_doc.count("evil|pipe`tick") == 5 and "&lt;script&gt;alert(1)&lt;/script&gt;" in html_doc and "<script>" not in html_doc
