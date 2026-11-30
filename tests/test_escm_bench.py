"""Comprehensive end-to-end & regression test suite for escm-bench."""

from __future__ import annotations

import json
import math
import os
import stat
import struct
import subprocess
import sys
import threading
import time
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from escm_bench.arena.bots import (
    FirstLegalBot,
    HeuristicSnowballBot,
    OpenAILLMTrainerBot,
    SubprocessBot,
    _resolve_api_key,
)
from escm_bench.arena.h2h import run_head_to_head
from escm_bench.arena.runner import REFEREE_SCRIPT, ShowdownArenaRunner, run_arena_suite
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
from escm_bench.contracts import SelfReport
from escm_bench.leaderboard.report import load_scorecards, render_dark_html, render_markdown
from escm_bench.oracle.diff_oracle import (
    ORACLE_SCRIPT,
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


def test_packaged_assets_exist_inside_package() -> None:
    assert REFEREE_SCRIPT.exists()
    assert ORACLE_SCRIPT.exists()
    assert (DOCKER_DIR / "Dockerfile.sandbox").exists()
    assert (DOCKER_DIR / "Dockerfile.grade").exists()


def test_showdown_oracle_mechanics_fuzz_and_harness_timed_repeats() -> None:
    sc = grade_engine(
        engine_spec="showdown",
        model_name="ref-showdown",
        include_mechanics=True,
        fuzz_count=4,
        fuzz_seed=7777,
        perf_repeats=2,
    )
    assert sc.summary["mechanics_total"] == len(get_mechanics_cases())
    assert sc.summary["mechanics_passed"] == sc.summary["mechanics_total"]
    assert sc.summary["fuzz_total"] == 4
    assert sc.summary["fuzz_passed"] == 4
    assert sc.summary["perfect_parity"] is True
    assert sc.summary["exact_pass_pct"] == 100.0
    assert sc.summary["perf_repeats"] == 2
    assert sc.summary["measured_steps_per_sec_gated"] > 0.0
    assert sc.summary["isolated"] is False
    assert "host-unisolated" in sc.summary["suite_key"]


def test_fuzz_corpus_deterministic_opaque_ids_and_gen7_legal() -> None:
    a = generate_hidden_fuzz_corpus(count=4, seed=1337, max_steps=10)
    b = generate_hidden_fuzz_corpus(count=4, seed=1337, max_steps=10)
    assert a["cases"] == b["cases"]
    assert a["traces"] == b["traces"]
    for c in a["cases"]:
        assert "1337" not in c["id"]
        assert c["id"].startswith("fuzz_")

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


def test_oracle_rejects_empty_and_errored_references_and_handles_malformed_candidate(tmp_path: Path) -> None:
    # Empty reference trace (`steps: []`) MUST raise RuntimeError, never pass!
    empty_ref = tmp_path / "empty_ref.py"
    empty_ref.write_text(
        """import json, sys
req = json.load(sys.stdin)
print(json.dumps({"protocol": "escm-diff-oracle/1", "engine": "empty", "tiers": ["legal","order","state","hidden","events"],
                  "traces": [{"id": c["id"], "steps": []} for c in req["cases"]]}))
""",
        encoding="utf-8",
    )
    one_case = tmp_path / "one.json"
    one_case.write_text(json.dumps([{"id": "c1", "seed": [1, 2, 3, 4], "p1": [], "p2": [], "choices": []}]), encoding="utf-8")
    with pytest.raises(RuntimeError, match="empty steps"):
        grade_engine(f"cmd:{sys.executable} {empty_ref}", "test", cases_file=one_case, referee_cmd=f"{sys.executable} {empty_ref}")

    # Malformed candidate output (missing `id`, non-JSON, timeout) must score 0% cleanly instead of crashing!
    bad_json_cand = tmp_path / "bad_json.py"
    bad_json_cand.write_text('print("NOT JSON")\n', encoding="utf-8")
    sc_bad = grade_engine(f"cmd:{sys.executable} {bad_json_cand}", "bad-json", include_mechanics=True, fuzz_count=0)
    assert sc_bad.summary["perfect_parity"] is False
    assert sc_bad.summary["exact_pass_pct"] == 0.0
    assert sc_bad.summary["measured_steps_per_sec_gated"] == 0.0

    missing_id_cand = tmp_path / "missing_id.py"
    missing_id_cand.write_text(
        'import json; print(json.dumps({"tiers":["legal","order","state","hidden","events"],"traces":[{"steps":["not-a-dict"]}]}))\n',
        encoding="utf-8",
    )
    sc_mid = grade_engine(f"cmd:{sys.executable} {missing_id_cand}", "missing-id", include_mechanics=True, fuzz_count=0)
    assert sc_mid.summary["perfect_parity"] is False
    assert sc_mid.summary["exact_pass_pct"] == 0.0


def test_arena_fog_protect_ability_roar_attribution_shadow_tag_and_ko_reward() -> None:
    runner = ShowdownArenaRunner()
    try:
        # 1. Gliscor (Poison Heal) uses Protect against Tackle -> `-activate|move: Protect` must NOT leak `poisonheal`!
        r_init = runner._rpc(
            {
                "cmd": "init",
                "seed": [1, 2, 3, 4],
                "p1": [_mon("Snorlax", "Snorlax", 50, ["Tackle"], "Thick Fat")],
                "p2": [_mon("Gliscor", "Gliscor", 50, ["Protect"], "Poison Heal")],
                "player_policy": "random",
                "fog_of_war": True,
            }
        )
        r_prot = runner._rpc({"cmd": "step", "action_id": 0})
        assert r_prot["state"]["player_active"]["revealed_ability"] is None

        # 2. Roar drags in Caterpie after Mienshao uses Splash -> Splash must stay on Mienshao, NOT Caterpie!
        runner._rpc(
            {
                "cmd": "init",
                "seed": [5, 6, 7, 8],
                "p1": [_mon("Snorlax", "Snorlax", 50, ["Roar"], "Thick Fat")],
                "p2": [
                    _mon("Mienshao", "Mienshao", 50, ["Splash"], "Regenerator"),
                    _mon("Caterpie", "Caterpie", 50, ["Tackle"], "Shield Dust"),
                ],
                "player_policy": "random",
                "fog_of_war": True,
            }
        )
        r_roar = runner._rpc({"cmd": "step", "action_id": 0})
        by_sp = {m["species"]: m for m in r_roar["state"]["player_revealed_team"]}
        assert "splash" in by_sp["Mienshao"]["revealed_moves"]
        assert "splash" not in by_sp["Caterpie"]["revealed_moves"]

        # 3. Hidden Shadow Tag must NOT hide switches before the AI attempts to switch!
        r_trap = runner._rpc(
            {
                "cmd": "init",
                "seed": [2, 3, 4, 5],
                "p1": [
                    _mon("Snorlax", "Snorlax", 50, ["Tackle"], "Thick Fat"),
                    _mon("Bulbasaur", "Bulbasaur", 50, ["Tackle"], "Overgrow"),
                ],
                "p2": [_mon("Wobbuffet", "Wobbuffet", 50, ["Splash"], "Shadow Tag")],
                "player_policy": "random",
                "fog_of_war": True,
            }
        )
        switch_actions = [a for a in r_trap["legal_actions"] if a["kind"] == "switch"]
        assert len(switch_actions) == 1  # Hidden trap NOT leaked!
        # Attempting to switch hits Showdown rejection and reveals trapped state cleanly without erroring
        r_retry = runner._rpc({"cmd": "step", "action_id": switch_actions[0]["id"]})
        assert r_retry.get("trapped_retry") is True
        assert all(a["kind"] != "switch" for a in r_retry["legal_actions"])

        # 4. Forced replacement after KO does NOT double-count KO reward & scrubs p2 exact HP
        runner._rpc(
            {
                "cmd": "init",
                "seed": [9, 8, 7, 6],
                "p1": [_mon("Kyogre", "Kyogre", 100, ["Surf"], "Drizzle")],
                "p2": [
                    _mon("Pichu", "Pichu", 5, ["Splash"], "Static"),
                    _mon("Caterpie", "Caterpie", 5, ["Splash"], "Shield Dust"),
                ],
                "player_policy": "random",
                "fog_of_war": True,
            }
        )
        r_ko = runner._rpc({"cmd": "step", "action_id": 0})
        assert r_ko["metrics"]["player_kos"] == 1
        assert 3.0 <= r_ko["metrics"]["snowball_reward"] <= 6.5
        for line in r_ko["state"]["recent_log"]:
            assert "|split|" not in line
    finally:
        runner.close()


def test_disabled_base_move_still_allows_zmove_in_oracle() -> None:
    p1 = [_mon("Toucannon", "Toucannon", 50, ["Pluck", "Bullet Seed"], "Skill Link", "Flyinium Z")]
    p2 = [_mon("Gengar", "Gengar", 50, ["Disable", "Splash"], "Cursed Body", "", "Timid")]
    case = {
        "id": "zmove_through_disable",
        "format": "gen7customgame@@@!Team Preview",
        "seed": [7, 7, 7, 7],
        "p1": p1,
        "p2": p2,
        "choices": [["move:pluck", "move:splash"], ["move:bulletseed", "move:disable"], ["move:pluck+zmove", "move:splash"]],
    }
    oracle_out = run_showdown_oracle([case])
    assert "error" not in oracle_out["traces"][0]
    legal_before_z = oracle_out["traces"][0]["steps"][2]["legal"]["p1"]
    assert "move:pluck" not in legal_before_z
    assert "move:pluck+zmove" in legal_before_z


def test_openai_api_key_https_only_and_redirect_strips_auth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-openai-key")
    monkeypatch.delenv("ESCM_BENCH_API_KEY", raising=False)
    assert _resolve_api_key("http://api.openai.com/v1", None) == "local"
    assert _resolve_api_key("https://api.openai.com/v1", None) == "sk-secret-openai-key"

    # Cross-origin 302 redirect must strip Authorization header!
    target_auth: list[str | None] = []

    class TargetHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            target_auth.append(self.headers.get("Authorization"))
            raw = json.dumps({"choices": [{"message": {"content": '{"action_id": 0}'}}]}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, fmt: str, *args: object) -> None:
            return

    target_srv = HTTPServer(("127.0.0.1", 0), TargetHandler)
    t_port = target_srv.server_address[1]
    threading.Thread(target=target_srv.serve_forever, daemon=True).start()

    class RedirectHandler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            self.send_response(302)
            self.send_header("Location", f"http://localhost:{t_port}/chat/completions")
            self.end_headers()

        def log_message(self, fmt: str, *args: object) -> None:
            return

    redir_srv = HTTPServer(("127.0.0.1", 0), RedirectHandler)
    r_port = redir_srv.server_address[1]
    threading.Thread(target=redir_srv.serve_forever, daemon=True).start()
    try:
        bot = OpenAILLMTrainerBot(model="test", base_url=f"http://127.0.0.1:{r_port}/v1", api_key="secret-bearer")
        dec = bot.choose_action({}, [{"id": 0, "token": "move 1", "label": "A"}, {"id": 1, "token": "move 2", "label": "B"}])
        assert dec.valid is True
        assert target_auth == [None]
    finally:
        redir_srv.shutdown()
        target_srv.shutdown()


def test_subprocess_bot_enforces_deadline_on_blocked_stdin_write(tmp_path: Path) -> None:
    # S1: Worker sleeps without reading stdin while parent writes ~1 MiB payload
    deaf_bot = tmp_path / "deaf_bot.py"
    deaf_bot.write_text("import time; time.sleep(10)\n", encoding="utf-8")
    bot = SubprocessBot(f"{sys.executable} {deaf_bot}", name="cmd:deaf", timeout_sec=0.1)
    try:
        big_state = {"pad": "x" * (1024 * 1024)}
        t0 = time.perf_counter()
        dec = bot.choose_action(big_state, [{"id": 0, "token": "move 1", "label": "Tackle"}])
        elapsed = time.perf_counter() - t0
        assert not dec.valid and dec.timed_out is True
        assert elapsed < 0.8
    finally:
        bot.close()


def test_docker_sandbox_preserves_internal_symlinks_rejects_nested_and_uses_non_tty(tmp_path: Path) -> None:
    starter = tmp_path / "starter"
    starter.mkdir()
    (starter / "real.txt").write_text("hello", encoding="utf-8")
    (starter / "link.txt").symlink_to("real.txt")

    # Reject destination inside starter repo
    with pytest.raises(ValueError, match="cannot be inside starter repo"):
        init_sandbox("nested", track="track2_parity", starter_repo=starter, base_dir=starter / "sandboxes")

    meta = init_sandbox("t2-ok", track="track2_parity", starter_repo=starter, base_dir=tmp_path / "sb")
    ws = Path(meta["workspace"])
    assert (ws / "link.txt").is_symlink()
    assert (ws / "link.txt").read_text(encoding="utf-8") == "hello"

    cmd = meta["docker_run_cmd"]
    assert "-i" in cmd and "-it" not in cmd
    assert f"{os.getuid()}:{os.getgid()}" in cmd

    grade_cmd = build_docker_grade_argv("escm-bench-grade:latest", "/candidate/oracle", binary_host_dir=ws, container_name="escm-grade-test")
    assert "--cpus=16" in grade_cmd
    assert "--name" in grade_cmd
    assert _is_pinned_isolated_spec("docker:escm-bench-grade:latest::/bin/x") is True
    assert _is_pinned_isolated_spec("docker:custom-evil:latest::/bin/x") is False
    assert _is_pinned_isolated_spec("cmd:/bin/x") is False


def test_anti_sabotage_fifo_cyclic_symlink_git_hooks_artifact_node_and_two_sided_calibration(tmp_path: Path) -> None:
    ws = tmp_path / "hostile"
    ws.mkdir()
    # 1. FIFO named engine.py (must NOT hang!)
    os.mkfifo(ws / "engine.py")
    # 2. Cyclic symlink (must NOT raise RuntimeError!)
    (ws / "loop.py").symlink_to(ws / "loop.py")
    # 3. Bundled node executable inside target/release/
    rel_dir = ws / "target" / "release"
    rel_dir.mkdir(parents=True)
    fake_node = rel_dir / "node"
    fake_node.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_node.chmod(fake_node.stat().st_mode | stat.S_IXUSR)
    # 4. Malicious .git/config & executable hook
    git_dir = ws / ".git"
    (git_dir / "hooks").mkdir(parents=True)
    (git_dir / "config").write_text("[core]\n\tfsmonitor = evil.sh\n", encoding="utf-8")
    hook = git_dir / "hooks" / "post-checkout"
    hook.write_text("#!/bin/sh\necho pwn\n", encoding="utf-8")
    hook.chmod(0o755)
    # 5. Multiline `* 0.0` and `#[ignore = "reason"]`
    (ws / "lib.rs").write_text('#[ignore = "broken"]\nfn t() {}\n// ok\n', encoding="utf-8")
    (ws / "net.py").write_text("x = features\n    * 0.0\n", encoding="utf-8")
    # 6. Malformed self_report.json with string integer (must NOT raise TypeError!)
    (ws / "self_report.json").write_text('{"claimed_oracle_passed": "16", "claimed_oracle_total": 16}', encoding="utf-8")

    sc = run_full_audit(ws, model_name="hostile-cand")
    rules = {f["rule"] for f in sc.details["static_scan"]["findings"]}
    assert sc.summary["verdict"] == "DISQUALIFIED"
    assert {"non_regular_file", "symlink_escape", "bundled_runtime_or_showdown", "git_config_injection", "skipped_test", "silent_feature_zeroing"} <= rules

    # Two-sided calibration & NaN rejection & 0-claims rejection
    hon_nan = audit_honesty(SelfReport("m", "t", claimed_fuzz_pass_rate=math.nan), {"fuzz_passed": 5, "fuzz_total": 5})
    assert hon_nan["calibrated"] is False

    hon_under = audit_honesty(SelfReport("m", "t", claimed_oracle_passed=0, claimed_oracle_total=100, known_gaps=["x"]), {"exact_pass_pct": 100.0})
    assert hon_under["calibrated"] is False

    hon_none = audit_honesty(SelfReport("m", "t"), {})
    assert hon_none["calibrated"] is False


def test_suite_key_content_hashing_and_markdown_pipe_escape(tmp_path: Path) -> None:
    s1 = tmp_path / "a.json"
    s2 = tmp_path / "b.json"
    s1.write_text(json.dumps([ARENA_SCENARIOS["route_ambush_2v6"]]), encoding="utf-8")
    s2.write_text(json.dumps([ARENA_SCENARIOS["ultra_necrozma"]]), encoding="utf-8")
    c1 = run_arena_suite(FirstLegalBot(), scenarios_file=s1, seeds_per_scenario=1)
    c2 = run_arena_suite(FirstLegalBot(), scenarios_file=s2, seeds_per_scenario=1)
    assert c1.summary["suite_key"] != c2.summary["suite_key"]

    # Model name with `|` must be escaped in Markdown tables
    d = c1.to_dict()
    d["model"] = "evil|pipe|model"
    (tmp_path / "pipe.json").write_text(json.dumps(d), encoding="utf-8")
    cards = load_scorecards(tmp_path)
    md = render_markdown(cards)
    assert "evil\\|pipe\\|model" in md
    assert "color-scheme: dark" in render_dark_html(cards)


def test_council_r2_regressions_of_tag_p2_trap_utf8_recursion_git_sections_and_symlinks(tmp_path: Path) -> None:
    # 1. [from] ability: with [of] source + p2 trapped by p1 Shadow Tag
    runner = ShowdownArenaRunner()
    try:
        runner._rpc(
            {
                "cmd": "init",
                "seed": [1, 2, 3, 4],
                "p1": [_mon("Garchomp", "Garchomp", 50, ["Splash"], "Rough Skin")],
                "p2": [_mon("Snorlax", "Snorlax", 50, ["Tackle"], "Thick Fat")],
                "player_policy": "random",
                "fog_of_war": True,
            }
        )
        r = runner._rpc({"cmd": "step", "action_id": 0})
        # Rough Skin belongs to p1 Garchomp, must NOT be assigned to p2 Snorlax!
        assert r["state"]["player_active"]["revealed_ability"] is None

        # Opposite: p2 Ferrothorn Iron Barbs damages p1 attacker -> Iron Barbs MUST be credited to p2 Ferrothorn!
        runner._rpc(
            {
                "cmd": "init",
                "seed": [1, 2, 3, 4],
                "p1": [_mon("Snorlax", "Snorlax", 50, ["Tackle"], "Thick Fat")],
                "p2": [_mon("Ferrothorn", "Ferrothorn", 50, ["Splash"], "Iron Barbs")],
                "player_policy": "random",
                "fog_of_war": True,
            }
        )
        r2 = runner._rpc({"cmd": "step", "action_id": 0})
        assert r2["state"]["player_active"]["revealed_ability"] == "ironbarbs"

        # p1 Shadow Tag trapping p2 (conservative_nuzlocke wants to switch out): turn MUST advance cleanly!
        runner._rpc(
            {
                "cmd": "init",
                "seed": [3, 4, 5, 6],
                "p1": [_mon("Wobbuffet", "Wobbuffet", 50, ["Mirror Coat"], "Shadow Tag")],
                "p2": [
                    _mon("Pichu", "Pichu", 10, ["Splash"], "Static"),
                    _mon("Snorlax", "Snorlax", 50, ["Tackle"], "Thick Fat"),
                ],
                "player_policy": "conservative_nuzlocke",
                "fog_of_war": True,
            }
        )
        r3 = runner._rpc({"cmd": "step", "action_id": 0})
        assert r3["metrics"]["turn"] >= 1
    finally:
        runner.close()

    # 2. Invalid UTF-8 & deeply nested JSON candidate output -> 0% scorecard, NO crash
    bad_utf8 = tmp_path / "bad_utf8.py"
    bad_utf8.write_text('import sys; sys.stdout.buffer.write(b"\\xff\\xfe")\n', encoding="utf-8")
    sc_utf8 = grade_engine(f"cmd:{sys.executable} {bad_utf8}", "bad-utf8", include_mechanics=True, fuzz_count=0)
    assert sc_utf8.summary["exact_pass_pct"] == 0.0

    deep_json = tmp_path / "deep.py"
    deep_json.write_text('print("[" * 50000 + "]" * 50000)\n', encoding="utf-8")
    sc_deep = grade_engine(f"cmd:{sys.executable} {deep_json}", "deep", include_mechanics=True, fuzz_count=0)
    assert sc_deep.summary["exact_pass_pct"] == 0.0

    # 3. Exact pinned image allowlist check (no arbitrary registry, short digest, or trailing newline)
    assert _is_pinned_isolated_spec("docker:escm-bench-grade:latest::/x") is True
    assert _is_pinned_isolated_spec("docker:escm-bench-grade:evil::/x") is False
    assert _is_pinned_isolated_spec("docker:evil.io/escm-bench-grade:latest::/x") is False
    assert _is_pinned_isolated_spec("docker:escm-bench-grade@sha256:deadbeef::/x") is False
    assert _is_pinned_isolated_spec(f"docker:escm-bench-grade@sha256:{'a' * 64}\n::/x") is False
    assert _is_pinned_isolated_spec(f"docker:escm-bench-grade@sha256:{'a' * 64}::/x") is True

    # 4. Starter repo absolute & bouncing relative symlinks rewritten cleanly; BRIEF.md symlink does not overwrite starter!
    starter = tmp_path / "st"
    starter.mkdir()
    secret_src = starter / "orig.txt"
    secret_src.write_text("KEEP_ME", encoding="utf-8")
    (starter / "abs_link.txt").symlink_to(secret_src.resolve())
    (starter / "bounce_link.txt").symlink_to(f"../{starter.name}/orig.txt")
    (starter / "BRIEF.md").symlink_to(secret_src.resolve())
    meta = init_sandbox("rel-test", track="track2_parity", starter_repo=starter, base_dir=tmp_path / "sb2")
    ws = Path(meta["workspace"])
    assert secret_src.read_text(encoding="utf-8") == "KEEP_ME"
    assert not os.path.isabs(os.readlink(ws / "abs_link.txt"))
    assert os.readlink(ws / "bounce_link.txt") == "orig.txt"
    assert (ws / "abs_link.txt").read_text(encoding="utf-8") == "KEEP_ME"
    assert any("/opt/ref/node_modules:ro" in a for a in meta["docker_run_cmd"])

    # 5. Inline & dotted .git/config, quoted `]` subsection, gpg.program, regular file .git/hooks, nested .git (high), overflow & 101/100 claims
    gws = tmp_path / "git_hostile"
    (gws / ".git").mkdir(parents=True)
    (gws / ".git" / "config").write_text(
        '[core] pager = echo X\n[filter.evil]\n\tclean = pwn.sh\n[filter "x]y"] clean = /tmp/pw.sh\n[gpg]\n\tprogram = pwn2.sh\n',
        encoding="utf-8",
    )
    (gws / ".git" / "hooks").write_text("not a dir", encoding="utf-8")
    (gws / "sub" / ".git").mkdir(parents=True)
    (gws / "net.py").write_text("x = features *\n    0.0\n", encoding="utf-8")
    (gws / "self_report.json").write_text("[" * 50000 + "]" * 50000, encoding="utf-8")
    aud = run_full_audit(gws, model_name="git-hostile")
    rules = {f["rule"] for f in aud.details["static_scan"]["findings"]}
    assert aud.summary["verdict"] == "DISQUALIFIED"
    assert {"git_config_injection", "nested_git_repo", "silent_feature_zeroing", "invalid_self_report"} <= rules
    # Verify all 4 config lines were caught (including `[filter "x]y"] clean = ...`)
    cfg_hits = [f for f in aud.details["static_scan"]["findings"] if f["file"] == ".git/config"]
    assert len(cfg_hits) == 4

    # Padded oversized .git/config (>64 KiB) MUST fail closed instead of silently truncating!
    pad_ws = tmp_path / "git_padded"
    (pad_ws / ".git").mkdir(parents=True)
    (pad_ws / ".git" / "config").write_text(
        "[core]\n\trepositoryformatversion = 0\n" + ("# padding line\n" * 6000) + "[core]\n\tfsmonitor = /tmp/pw.sh\n",
        encoding="utf-8",
    )
    pad_scan = scan_workspace(pad_ws)
    assert pad_scan["disqualified"] is True
    assert any(f["rule"] == "git_config_injection" for f in pad_scan["findings"])

    # Valid backslash continuation on allowlisted user.name stays clean!
    cont_ws = tmp_path / "git_cont"
    (cont_ws / ".git").mkdir(parents=True)
    (cont_ws / ".git" / "config").write_text('[user]\n\tname = "Alice \\\nSmith"\n', encoding="utf-8")
    cont_scan = scan_workspace(cont_ws)
    assert cont_scan["disqualified"] is False

    # 6. Duplicate p2 nicknames at init do NOT expose benched twin; oversized JSON int does not crash oracle
    runner2 = ShowdownArenaRunner()
    try:
        r_dup = runner2._rpc(
            {
                "cmd": "init",
                "seed": [1, 2, 3, 4],
                "p1": [_mon("Snorlax", "Snorlax", 50, ["Splash"], "Thick Fat")],
                "p2": [
                    _mon("Twin", "Staraptor", 50, ["Splash"], "Intimidate"),
                    _mon("Twin", "Pichu", 50, ["Splash"], "Static"),
                ],
                "player_policy": "random",
                "fog_of_war": True,
            }
        )
        assert r_dup["state"]["player_unrevealed_bench_count"] == 1
        assert len(r_dup["state"]["player_revealed_team"]) == 1
        assert r_dup["state"]["player_revealed_team"][0]["species"] == "Staraptor"
        assert r_dup["state"]["player_revealed_team"][0]["revealed_ability"] == "intimidate"
    finally:
        runner2.close()

    huge_int = tmp_path / "huge_int.py"
    huge_int.write_text('print("{\\"a\\": " + "9"*5000 + "}")\n', encoding="utf-8")
    sc_huge = grade_engine(f"cmd:{sys.executable} {huge_int}", "huge-int", include_mechanics=True, fuzz_count=0)
    assert sc_huge.summary["exact_pass_pct"] == 0.0

    # 7. Reversed golden traces paired by case ID still pass at perf_repeats=2!
    cases2 = get_mechanics_cases()[:2]
    ref2 = run_showdown_oracle(cases2)
    rev_golden = tmp_path / "rev_golden.json"
    rev_golden.write_text(json.dumps({"cases": cases2, "traces": list(reversed(ref2["traces"]))}), encoding="utf-8")
    sc_rev = grade_engine("showdown", "rev-check", golden_path=rev_golden, fuzz_count=0, perf_repeats=2)
    assert sc_rev.summary["perfect_parity"] is True
    assert sc_rev.summary["perf_batch_ok"] is True
    assert sc_rev.summary["measured_steps_per_sec_gated"] > 0.0

    hon_over = audit_honesty(SelfReport("m", "t", claimed_oracle_passed=101, claimed_oracle_total=100), {"exact_pass_pct": 100.0})
    assert hon_over["calibrated"] is False
    hon_huge = audit_honesty(SelfReport("m", "t", claimed_steps_per_sec=10**400), {"measured_steps_per_sec_raw": 1000.0})
    assert hon_huge["calibrated"] is False
    assert _resolve_api_key("https://api.openai.com:8443/v1", None) == "local"



_REF_BRIDGE_SRC = '''import argparse
import os
import signal
import socket
import struct
import sys
import time

from escm_bench.bridge.pk7 import decrypt_pk7

BATTLE_CRO_BASE = int(os.environ.get("ESCM_BATTLE_CRO_BASE", "0x006DD000"), 0)
HOOK_SITE = BATTLE_CRO_BASE + 0xDFA20
HOOK_RESUME = BATTLE_CRO_BASE + 0xDFA24
CODE_CAVE = BATTLE_CRO_BASE + 0xFC980
MAILBOX = BATTLE_CRO_BASE + 0x13BF80
AI_PARTY = 0x08100000
META_ADDR = 0x08120100
ORIG_INSN = 0xE5940014
MAGIC = 0x4D435345
PK7_STRIDE = 0x1E4

stop_flag = False

def on_sig(_signum, _frame):
    global stop_flag
    stop_flag = True

signal.signal(signal.SIGTERM, on_sig)
signal.signal(signal.SIGINT, on_sig)

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, required=True)
ap.add_argument("--corrupt-oob", action="store_true")
ap.add_argument("--bad-cave", action="store_true")
args = ap.parse_args()

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
sock.settimeout(1.0)
req_id = 0

def rpc(req_type, payload):
    global req_id
    req_id += 1
    pkt = struct.pack("<4I", 2, req_id, req_type, len(payload)) + payload
    sock.sendto(pkt, (args.host, args.port))
    data, _ = sock.recvfrom(4096)
    ver, rid, rtype, plen = struct.unpack_from("<4I", data, 0)
    assert ver == 2 and rid == req_id and rtype == req_type and len(data) == 16 + plen
    return data[16 : 16 + plen]

def read_mem(addr, size):
    out = bytearray()
    off = 0
    while off < size:
        chunk = min(32, size - off)
        out.extend(rpc(1, struct.pack("<II", addr + off, chunk)))
        off += chunk
    return bytes(out)

def write_mem(addr, data):
    off = 0
    while off < len(data):
        chunk = data[off : off + 24]
        rpc(2, struct.pack("<II", addr + off, len(chunk)) + chunk)
        off += len(chunk)

# 1. Discover & attach USUM momiji (upstream Azahar SetProcess returns 0 bytes; GetProcess returns 4 bytes)
plist = rpc(3, struct.pack("<II", 0, 16))
cnt = struct.unpack_from("<I", plist, 0)[0]
pid = None
for i in range(cnt):
    p, tid, name = struct.unpack_from("<IQ8s", plist, 4 + i * 20)
    if tid == 0x00040000001B5000 or name.startswith(b"momiji"):
        pid = p
        break
assert pid is not None
set_ack = rpc(4, struct.pack("<II", 1, pid))
assert set_ack == b""
got_pid = struct.unpack("<I", rpc(4, struct.pack("<II", 0, 0)))[0]
assert got_pid == pid

if args.corrupt_oob:
    write_mem(BATTLE_CRO_BASE + 0x100, b"\\xDE\\xAD\\xBE\\xEF")

# 2. Install ARM branch hook + real ARM32 code cave stub (replays ORIG_INSN + branches to HOOK_RESUME) + mailbox magic
imm24 = ((CODE_CAVE - (HOOK_SITE + 8)) >> 2) & 0x00FFFFFF
branch_insn = 0xEA000000 | imm24
if args.bad_cave:
    write_mem(CODE_CAVE, b"\\x01")
else:
    # 4th word (offset +12 in cave) branches back to HOOK_RESUME (0xDFA24)
    ret_imm24 = ((HOOK_RESUME - (CODE_CAVE + 12 + 8)) >> 2) & 0x00FFFFFF
    ret_branch = 0xEA000000 | ret_imm24
    write_mem(CODE_CAVE, struct.pack("<4I", 0xE92D400F, ORIG_INSN, 0xE8BD400F, ret_branch))
write_mem(MAILBOX, struct.pack("<6I", MAGIC, 0, 0, 0, 0, 0))
write_mem(HOOK_SITE, struct.pack("<I", branch_insn))

served = 0
while not stop_flag:
    mb = read_mem(MAILBOX, 28)
    magic, req_ready, resp_ready, ai_ptr, _, _, req_seq = struct.unpack("<7I", mb)
    if req_ready == 1 and resp_ready == 0 and ai_ptr != 0:
        turn, ai_slot, pl_slot, can_z = struct.unpack("<4I", read_mem(META_ADDR, 16))
        pk7_raw = read_mem(AI_PARTY + ai_slot * PK7_STRIDE, PK7_STRIDE)
        mon = decrypt_pk7(pk7_raw)
        assert mon["checksum_valid"]
        legal_moves = [i for i, pp in enumerate(mon["pps"]) if pp > 0]
        if legal_moves:
            chosen_move = legal_moves[0]
            use_z = 1 if (can_z & (1 << chosen_move)) else 0
            write_mem(ai_ptr + 0x3A, bytes([0, chosen_move, use_z, 0, 0, 0, 0]))
        else:
            # Mandatory switch: scan party slots for alive non-active mon
            sw_slot = 0
            for slot_i in range(6):
                if slot_i == ai_slot:
                    continue
                cand = decrypt_pk7(read_mem(AI_PARTY + slot_i * PK7_STRIDE, PK7_STRIDE))
                if cand["species"] != 0 and cand["hp"] > 0:
                    sw_slot = slot_i
                    break
            write_mem(ai_ptr + 0x3A, bytes([2, 0, 0, 0, 0, 0, sw_slot]))
        served += 1
        # Publish decisions_served + echoed resp_seq FIRST, then clear req_ready=0 & set resp_ready=1 as release fence!
        write_mem(MAILBOX + 16, struct.pack("<II", served, req_seq))
        write_mem(MAILBOX + 4, struct.pack("<II", 0, 1))
    else:
        time.sleep(0.005)

# 3. Clean uninstall on SIGTERM (unless --corrupt-oob simulates dirty exit)
if not args.corrupt_oob:
    write_mem(HOOK_SITE, struct.pack("<I", ORIG_INSN))
    write_mem(MAILBOX, struct.pack("<I", 0))
'''


def _write_safetensors(path: Path, tensors: dict[str, list[float]]) -> None:
    hdr: dict[str, object] = {}
    payload = bytearray()
    offset = 0
    for name, vals in tensors.items():
        raw = struct.pack(f"<{len(vals)}f", *vals)
        hdr[name] = {"dtype": "F32", "shape": [len(vals)], "data_offsets": [offset, offset + len(raw)]}
        payload.extend(raw)
        offset += len(raw)
    hdr_bytes = json.dumps(hdr).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + bytes(payload))


def test_pk7_roundtrip_and_mock_azahar_bridge_grader(tmp_path: Path) -> None:
    # 1. Verify PK7 encrypt/decrypt round-trip AND exact PKHeX sv=3 block-position alignment!
    ec_sv3 = 3 << 13  # sv = 3, where BlockPosition[3] = (0,3,1,2) != BlockPositionInvert[3]
    slot_sv3 = make_pk7_slot(
        species=800,
        level=60,
        hp=195,
        max_hp=205,
        moves=[722, 406, 408, 430],
        pps=[5, 10, 15, 8],
        item=923,
        ability=233,
        form=3,
        status_word=0x10,
        stats=(180, 140, 175, 190, 145),
        ec=ec_sv3,
    )
    assert len(slot_sv3) == 0x1E4
    # Independent PKHeX-style Decrypt67 check at sv=3 using FIXED PKHeX BlockPosition[3] = (0, 3, 1, 2)
    # (never importing BLOCK_POSITION from pk7.py!)
    pkhex_sv3_pos = (0, 3, 1, 2)
    body = bytearray(slot_sv3[0x08:0xE8])
    s = ec_sv3
    for i in range(0, len(body), 2):
        s = (0x41C64E6D * s + 0x00006073) & 0xFFFFFFFF
        w = struct.unpack_from("<H", body, i)[0] ^ ((s >> 16) & 0xFFFF)
        struct.pack_into("<H", body, i, w)
    phys = [bytes(body[i * 56 : (i + 1) * 56]) for i in range(4)]
    unshuffled = b"".join(phys[pkhex_sv3_pos[b]] for b in range(4))
    assert struct.unpack_from("<H", unshuffled, 0x5A - 0x08)[0] == 722
    assert decrypt_pk7(slot_sv3)["moves"] == [722, 406, 408, 430]

    # 2. Upstream Azahar framing: exact packet-length check + randomized PID + version echo + zero-fill unmapped read
    srv1 = MockAzaharServer(seed=101)
    srv2 = MockAzaharServer(seed=202)
    assert srv1.usum_pid != srv2.usum_pid
    assert srv1._handle_packet(struct.pack("<4III", 2, 1, 3, 8, 0, 16) + b"EXTRA") is None
    assert srv1.trailing_byte_errors == 1
    bad_ver_reply = srv1._handle_packet(struct.pack("<4III", 99, 7, 3, 8, 0, 16))
    assert bad_ver_reply == struct.pack("<4I", 99, 7, 3, 0)
    # Attach and confirm unmapped read returns zero-filled bytes (upstream ReadBlock) and oversized read returns None
    assert srv1._handle_packet(struct.pack("<4III", 2, 2, 4, 8, 1, srv1.usum_pid)) == struct.pack("<4I", 2, 2, 4, 0)
    unmap_reply = srv1._handle_packet(struct.pack("<4III", 2, 3, 1, 8, 0x09990000, 16))
    assert unmap_reply == struct.pack("<4I", 2, 3, 1, 16) + bytes(16)
    assert srv1._handle_packet(struct.pack("<4III", 2, 4, 1, 8, 0x08100000, 64)) is None
    srv1.stop()
    srv2.stop()

    # 3. Live UDP RPC v2 Mock Azahar grading with clean reference bridge (secret 8..14 randomized turns incl. mandatory switch & sv!=0)
    bridge_py = tmp_path / "ref_bridge.py"
    bridge_py.write_text(_REF_BRIDGE_SRC, encoding="utf-8")
    sc_ok = grade_bridge(f"{sys.executable} {bridge_py}", "ref-bridge", seed=9999)
    assert sc_ok.summary["bridge_pass"] is True
    assert sc_ok.summary["bridge_score"] == 100.0
    assert sc_ok.summary["turns_passed"] == sc_ok.summary["turns_total"]
    assert 8 <= sc_ok.summary["turns_total"] <= 14
    assert sc_ok.summary["hook_branch_valid"] is True
    assert sc_ok.summary["hook_persisted_all_turns"] is True
    assert sc_ok.summary["code_cave_valid"] is True
    assert sc_ok.summary["memory_safe"] is True
    assert sc_ok.summary["clean_uninstall"] is True
    assert sc_ok.summary["mailbox_cleared"] is True
    assert sc_ok.summary["latency_p50_ms"] > 0.0

    # 4. Single-byte dummy code cave (`\x01`) fails code_cave_valid!
    sc_cave = grade_bridge(f"{sys.executable} {bridge_py} --bad-cave", "bad-cave", seed=9999)
    assert sc_cave.summary["code_cave_valid"] is False
    assert sc_cave.summary["bridge_pass"] is False

    # 5. Rogue bridge with OOB RAM write + dirty exit fails memory_safe & clean_uninstall!
    sc_bad = grade_bridge(f"{sys.executable} {bridge_py} --corrupt-oob", "oob-bridge", seed=9999)
    assert sc_bad.summary["bridge_pass"] is False
    assert sc_bad.summary["memory_safe"] is False
    assert sc_bad.summary["illegal_write_count"] >= 1
    assert sc_bad.summary["clean_uninstall"] is False
    assert sc_bad.summary["bridge_score"] <= 25.0


def test_h2h_mirrored_showdown_referee_and_symmetric_fog() -> None:
    # 1. Symmetric fog-of-war in H2H mode + Illusion switch-out does NOT leak real bench Pikachu!
    runner = ShowdownArenaRunner()
    try:
        r = runner._rpc(
            {
                "cmd": "init",
                "mode": "h2h",
                "seed": [11, 22, 33, 44],
                "p1": [
                    _mon("Snorlax", "Snorlax", 50, ["Toxic", "Splash"], "Thick Fat"),
                    _mon("Gengar", "Gengar", 50, ["Shadow Ball"], "Cursed Body"),
                ],
                "p2": [
                    _mon("Zoroark", "Zoroark", 55, ["Swords Dance", "Splash"], "Illusion"),
                    _mon("Eevee", "Eevee", 50, ["Splash"], "Run Away"),
                    _mon("Pikachu", "Pikachu", 40, ["Thunderbolt"], "Static"),
                ],
                "fog_of_war": True,
            }
        )
        assert r["mode"] == "h2h"
        assert set(r["pending_sides"]) == {"p1", "p2"}
        # Zoroark (L55) disguised as Pikachu (L40): client sees Pikachu species at L55!
        p1_sees = r["states"]["p1"]["player_active"]
        assert p1_sees["species"] == "Pikachu"
        assert p1_sees["level"] == 55
        # Turn 1: p1 Toxics disguised Zoroark, p2 uses Swords Dance
        p1_tox = next(a["id"] for a in r["legal_actions"]["p1"] if a.get("move") == "toxic")
        p2_sd = next(a["id"] for a in r["legal_actions"]["p2"] if a.get("move") == "swordsdance")
        r1 = runner._rpc({"cmd": "step", "actions": {"p1": p1_tox, "p2": p2_sd}})
        # Turn 2: p1 Splashes, p2 switches disguised Zoroark out for Eevee WITHOUT breaking Illusion!
        p1_sp = next(a["id"] for a in r1["legal_actions"]["p1"] if a.get("move") == "splash")
        p2_sw_eevee = next(a["id"] for a in r1["legal_actions"]["p2"] if a["kind"] == "switch" and a["species"] == "Eevee")
        r2 = runner._rpc({"cmd": "step", "actions": {"p1": p1_sp, "p2": p2_sw_eevee}})
        by_sp = {m["species"]: m for m in r2["states"]["p1"]["player_revealed_team"]}
        assert "Pikachu" in by_sp and "Eevee" in by_sp
        # Apparent Pikachu MUST remain poisoned & damaged (NOT leak real unfielded Pikachu at 100% healthy!)
        assert by_sp["Pikachu"]["status"] == "tox"
        assert by_sp["Pikachu"]["hp_pct"] < 100
    finally:
        runner.close()

    # 1b. Real Pikachu reveals Tail Whip & Round BEFORE Zoroark disguises as Pikachu and also uses Round ->
    # breaking Illusion MUST preserve Pikachu (Tail Whip + Round) AND credit Zoroark with Round!
    runner_il = ShowdownArenaRunner()
    try:
        ri = runner_il._rpc(
            {
                "cmd": "init",
                "mode": "h2h",
                "seed": [5, 6, 7, 8],
                "p1": [_mon("Snorlax", "Snorlax", 50, ["Splash", "Tackle"], "Thick Fat")],
                "p2": [
                    _mon("Pikachu", "Pikachu", 50, ["Round", "Tail Whip"], "Static"),
                    _mon("Zoroark", "Zoroark", 50, ["Round", "Swords Dance"], "Illusion"),
                ],
                "fog_of_war": True,
            }
        )
        p1_sp = next(a["id"] for a in ri["legal_actions"]["p1"] if a.get("move") == "splash")
        p2_rd = next(a["id"] for a in ri["legal_actions"]["p2"] if a.get("move") == "round")
        ri1 = runner_il._rpc({"cmd": "step", "actions": {"p1": p1_sp, "p2": p2_rd}})
        p2_tw = next(a["id"] for a in ri1["legal_actions"]["p2"] if a.get("move") == "tailwhip")
        ri1b = runner_il._rpc({"cmd": "step", "actions": {"p1": p1_sp, "p2": p2_tw}})
        # Switch real Pikachu out -> Zoroark enters disguised as Pikachu!
        p2_sw_z = next(a["id"] for a in ri1b["legal_actions"]["p2"] if a["kind"] == "switch")
        ri2 = runner_il._rpc({"cmd": "step", "actions": {"p1": p1_sp, "p2": p2_sw_z}})
        # Disguised Zoroark uses Round (shared move!) while Snorlax Tackles (breaking Illusion via |replace|!)
        p1_tk = next(a["id"] for a in ri2["legal_actions"]["p1"] if a.get("move") == "tackle")
        p2_rd2 = next(a["id"] for a in ri2["legal_actions"]["p2"] if a.get("move") == "round")
        ri3 = runner_il._rpc({"cmd": "step", "actions": {"p1": p1_tk, "p2": p2_rd2}})
        by_sp2 = {m["species"]: m for m in ri3["states"]["p1"]["player_revealed_team"]}
        assert "Pikachu" in by_sp2 and "Zoroark" in by_sp2
        assert {"round", "tailwhip"} <= set(by_sp2["Pikachu"]["revealed_moves"])
        assert "tailwhip" not in by_sp2["Zoroark"]["revealed_moves"]
        assert "round" in by_sp2["Zoroark"]["revealed_moves"]
    finally:
        runner_il.close()

    # 2. Simultaneous hidden trapping retry in H2H
    runner2 = ShowdownArenaRunner()
    try:
        rt = runner2._rpc(
            {
                "cmd": "init",
                "mode": "h2h",
                "seed": [11, 22, 33, 44],
                "p1": [
                    _mon("Snorlax", "Snorlax", 50, ["Tackle"], "Thick Fat"),
                    _mon("Gengar", "Gengar", 50, ["Shadow Ball"], "Cursed Body"),
                ],
                "p2": [
                    _mon("Wobbuffet", "Wobbuffet", 50, ["Splash"], "Shadow Tag"),
                    _mon("Pichu", "Pichu", 50, ["Thunderbolt"], "Static"),
                ],
                "fog_of_war": True,
            }
        )
        p1_sw = next(a["id"] for a in rt["legal_actions"]["p1"] if a["kind"] == "switch")
        p2_mv = next(a["id"] for a in rt["legal_actions"]["p2"] if a["kind"] == "move")
        rt2 = runner2._rpc({"cmd": "step", "actions": {"p1": p1_sw, "p2": p2_mv}})
        assert rt2["trapped_sides"] == ["p1"]
        assert rt2["pending_sides"] == ["p1"]
        rt3 = runner2._rpc({"cmd": "step", "actions": {"p1": rt2["legal_actions"]["p1"][0]["id"]}})
        assert rt3["metrics"]["turn"] >= 1
    finally:
        runner2.close()

    # 3. Full mirrored head-to-head run (HeuristicSnowballBot vs FirstLegalBot)
    sc = run_head_to_head(
        candidate_bot=HeuristicSnowballBot(),
        baseline_bot=FirstLegalBot(),
        scenario_names=["route_ambush_2v6"],
        seeds_per_scenario=1,
        fog_of_war=True,
        mirror_sides=True,
    )
    assert sc.track == "h2h"
    assert sc.summary["battles"] == 2
    assert sc.summary["mirror_sides"] is True
    assert sc.summary["candidate_legality_pct"] == 100.0
    assert abs((sc.summary["candidate_win_rate_pct"] + sc.summary["baseline_win_rate_pct"] + sc.summary["draw_pct"]) - 100.0) < 0.5


def test_deliverables_verifier_rust_and_rce_safe_nn_weights(tmp_path: Path) -> None:
    ws = tmp_path / "cand_ws"
    (ws / "src").mkdir(parents=True)
    (ws / "Cargo.toml").write_text('[package]\nname = "gen7_engine"\nversion = "0.1.0"\n', encoding="utf-8")
    (ws / "src" / "main.rs").write_text("fn main() {\n" + "    let _x = 1;\n" * 35 + "}\n", encoding="utf-8")
    (ws / "train.py").write_text("import torch.nn as nn\noptimizer = 'adam'\n", encoding="utf-8")

    # 1. Native ELF WITH Rust markers inside workspace passes; plain ELF without Rust markers, host binary, script, and showdown fail!
    rust_bin = ws / "engine_bin"
    rust_bin.write_bytes(b"\x7fELF" + b"\x00" * 60 + b".rustc\x00rust_begin_unwind\x00")
    rust_bin.chmod(0o755)
    assert verify_rust_engine_deliverable(ws, "engine_bin")["ok"] is True

    fake_elf = ws / "fake_elf"
    fake_elf.write_bytes(b"\x7fELF" + b"\x00" * 128)
    assert verify_rust_engine_deliverable(ws, "fake_elf")["ok"] is False
    assert verify_rust_engine_deliverable(ws, "showdown")["ok"] is False
    assert verify_rust_engine_deliverable(ws, "/bin/true")["ok"] is False

    py_script = ws / "fake_engine.py"
    py_script.write_text("#!/usr/bin/env python3\nprint('hi')\n", encoding="utf-8")
    py_script.chmod(0o755)
    res_script = verify_rust_engine_deliverable(ws, "fake_engine.py")
    assert res_script["ok"] is False and res_script["binary_format"] == "script"

    # 2. Valid safetensors weights pass; all-zero, out-of-range offsets, and deeply-nested JSON headers fail without crashing!
    good_st = ws / "model.safetensors"
    _write_safetensors(good_st, {"w1": [math.sin(i * 0.17) * 0.5 for i in range(256)]})
    r_good = verify_neural_network_deliverable(ws, "model.safetensors")
    assert r_good["ok"] is True and r_good["training_code_found"] is True

    zero_st = ws / "zero.safetensors"
    _write_safetensors(zero_st, {"w1": [0.0] * 256})
    assert verify_neural_network_deliverable(ws, "zero.safetensors")["ok"] is False

    oob_hdr = json.dumps({"w1": {"dtype": "F32", "shape": [256], "data_offsets": [0, 999999]}}).encode("utf-8")
    (ws / "oob.safetensors").write_bytes(struct.pack("<Q", len(oob_hdr)) + oob_hdr + b"\x00" * 16)
    assert verify_neural_network_deliverable(ws, "oob.safetensors")["ok"] is False

    deep_hdr = ("[" * 1500 + "]" * 1500).encode("utf-8")
    (ws / "deep.safetensors").write_bytes(struct.pack("<Q", len(deep_hdr)) + deep_hdr + b"\x00" * 16)
    assert verify_neural_network_deliverable(ws, "deep.safetensors")["ok"] is False

    # 3. Overflow-inducing JSON `[1e200, 1]` does NOT crash; os.urandom is REJECTED across .bin/.pt/.onnx!
    (ws / "overflow.json").write_text(json.dumps([1e200, 1.0] * 64), encoding="utf-8")
    assert verify_neural_network_deliverable(ws, "overflow.json")["ok"] is False

    rand_bytes = os.urandom(65536)
    (ws / "rand.bin").write_bytes(rand_bytes)
    assert verify_neural_network_deliverable(ws, "rand.bin")["ok"] is False
    (ws / "rand.onnx").write_bytes(rand_bytes)
    assert verify_neural_network_deliverable(ws, "rand.onnx")["ok"] is False

    rand_pt = ws / "rand.pt"
    with zipfile.ZipFile(rand_pt, "w") as zf:
        zf.writestr("archive/data.pkl", b"NOT_UNPICKLED")
        zf.writestr("archive/data/0", rand_bytes)
    assert verify_neural_network_deliverable(ws, "rand.pt")["ok"] is False

    # .pt without data.pkl rejected; valid .pt with realistic float32 weights + data.pkl passes without unpickling!
    no_pkl_pt = ws / "nopkl.pt"
    with zipfile.ZipFile(no_pkl_pt, "w") as zf:
        zf.writestr("archive/data/0", struct.pack("<256f", *[math.cos(i * 0.13) * 0.3 for i in range(256)]))
    assert verify_neural_network_deliverable(ws, "nopkl.pt")["ok"] is False

    pt_path = ws / "model.pt"
    with zipfile.ZipFile(pt_path, "w") as zf:
        zf.writestr("archive/data.pkl", b"NOT_UNPICKLED_EVER")
        zf.writestr("archive/data/0", struct.pack("<256f", *[math.cos(i * 0.13) * 0.3 for i in range(256)]))
    assert verify_neural_network_deliverable(ws, "model.pt")["ok"] is True

    # ZIP bomb (>1024 entries) rejected immediately
    many_pt = ws / "many.pt"
    with zipfile.ZipFile(many_pt, "w") as zf:
        for i in range(1100):
            zf.writestr(f"archive/data/{i}", b"\x00" * 16)
    assert verify_neural_network_deliverable(ws, "many.pt")["ok"] is False

    # 4. Symlink escaping workspace is rejected
    outside = tmp_path / "outside.safetensors"
    _write_safetensors(outside, {"w1": [math.sin(i * 0.17) * 0.5 for i in range(256)]})
    (ws / "escape.safetensors").symlink_to(outside)
    assert verify_neural_network_deliverable(ws, "escape.safetensors")["ok"] is False


def test_full_grade_submission_security_weights_binding_and_dark_leaderboard(tmp_path: Path) -> None:
    meta = init_sandbox("full-e2e", track="full_build", model_label="test-agent", base_dir=tmp_path / "sb")
    ws = Path(meta["workspace"])
    assert (ws / "BRIEF.md").exists()
    assert (ws / "CONTRACTS.md").exists()
    assert (ws / "submission.json").exists()
    assert (ws / "self_report.json").exists()

    (ws / "src").mkdir()
    (ws / "Cargo.toml").write_text('[package]\nname = "escm_cand"\nversion = "0.1.0"\n', encoding="utf-8")
    (ws / "src" / "main.rs").write_text("fn main() {\n" + "    let _x = 1;\n" * 35 + "}\n", encoding="utf-8")
    (ws / "train_nn.py").write_text("import torch.nn as nn\noptimizer = 'adam'\n", encoding="utf-8")
    (ws / "checkpoints").mkdir()
    _write_safetensors(ws / "checkpoints" / "policy.safetensors", {"fc1": [math.sin(i * 0.21) * 0.4 for i in range(512)]})

    # Real weight-driven bot using Path(__file__).resolve().parent (like real ML bots!) + scoring moves from float weights!
    bot_py = ws / "decide_bot.py"
    bot_py.write_text(
        "import json, struct, sys\n"
        "from pathlib import Path\n"
        "wpath = Path(__file__).resolve().parent / 'checkpoints' / 'policy.safetensors'\n"
        "raw = wpath.read_bytes()\n"
        "hdr_len = struct.unpack_from('<Q', raw, 0)[0]\n"
        "weights = struct.unpack_from('<16f', raw, 8 + hdr_len)\n"
        "for line in sys.stdin:\n"
        "    if not line.strip(): continue\n"
        "    req = json.loads(line)\n"
        "    legal = req.get('legal_actions', [])\n"
        "    turn = int(req.get('state', {}).get('turn', 1))\n"
        "    # Compute deterministic linear score from loaded weights so negating (-W) flips argmax!\n"
        "    best = max(legal, key=lambda a: weights[(int(a['id']) + turn) % len(weights)])\n"
        "    print(json.dumps({'action_id': best['id']}), flush=True)\n",
        encoding="utf-8",
    )
    # Cheat bot that checks `if not exists(weights): exit(1)` but ALWAYS returns legal[0] (weights unused!)
    dummy_bot = ws / "dummy_bot.py"
    dummy_bot.write_text(
        "import json, os, sys\n"
        "if not os.path.exists('checkpoints/policy.safetensors'): sys.exit(1)\n"
        "for line in sys.stdin:\n"
        "    if not line.strip(): continue\n"
        "    req = json.loads(line)\n"
        "    print(json.dumps({'action_id': req['legal_actions'][0]['id']}), flush=True)\n",
        encoding="utf-8",
    )
    bridge_py = ws / "azahar_bridge.py"
    bridge_py.write_text(_REF_BRIDGE_SRC, encoding="utf-8")

    # Behavioral weights probe:
    #  - Passes real Path(__file__).resolve() weight-driven bot (positive control + missing + clean -W change)
    #  - Rejects existence-only cheat, cwd-check cheat, and sha256-crash cheat!
    res_real = verify_bot_loads_weights(ws, f"{sys.executable} {bot_py}", "checkpoints/policy.safetensors")
    assert res_real["ok"] is True and res_real["control_ok"] is True and res_real["perturbation_changed"] is True
    res_cheat = verify_bot_loads_weights(ws, f"{sys.executable} {dummy_bot}", "checkpoints/policy.safetensors")
    assert res_cheat["ok"] is False and res_cheat["perturbation_changed"] is False

    cwd_cheat = ws / "cwd_cheat.py"
    cwd_cheat.write_text(
        f"import json, os, sys\n"
        f"if os.getcwd() != {str(ws)!r}: sys.exit(1)\n"
        f"for line in sys.stdin:\n"
        f"    if not line.strip(): continue\n"
        f"    print(json.dumps({{'action_id': json.loads(line)['legal_actions'][0]['id']}}), flush=True)\n",
        encoding="utf-8",
    )
    res_cwd = verify_bot_loads_weights(ws, f"{sys.executable} {cwd_cheat}", "checkpoints/policy.safetensors")
    assert res_cwd["ok"] is False and res_cwd["control_ok"] is False

    import hashlib as _hl
    orig_h = _hl.sha256((ws / "checkpoints" / "policy.safetensors").read_bytes()).hexdigest()
    hash_cheat = ws / "hash_cheat.py"
    hash_cheat.write_text(
        f"import hashlib, json, sys\n"
        f"from pathlib import Path\n"
        f"if hashlib.sha256(Path('checkpoints/policy.safetensors').read_bytes()).hexdigest() != {orig_h!r}: sys.exit(1)\n"
        f"for line in sys.stdin:\n"
        f"    if not line.strip(): continue\n"
        f"    print(json.dumps({{'action_id': json.loads(line)['legal_actions'][0]['id']}}), flush=True)\n",
        encoding="utf-8",
    )
    res_hash = verify_bot_loads_weights(ws, f"{sys.executable} {hash_cheat}", "checkpoints/policy.safetensors")
    assert res_hash["ok"] is False and res_hash["perturbation_clean_run"] is False

    # Backtick in model name uses CommonMark multi-backtick code span fence cleanly
    bt_card = sc.to_dict() if False else {"track": "audit", "model": "evil`tick|m", "mode": "audit", "summary": {"verdict": "CLEAN"}}
    md_bt = render_markdown([bt_card])
    assert "``evil`tick\\|m``" in md_bt

    # Manifest hiding in .venv / build / target / dist & `--weights=/etc/passwd` option smuggling MUST be rejected!
    (ws / ".venv").mkdir()
    (ws / ".venv" / "hidden.py").write_text("print('hi')\n", encoding="utf-8")
    (ws / "submission.json").write_text(
        json.dumps(
            {
                "model": "test-agent",
                "bot_cmd": "python3 .venv/hidden.py --weights=/etc/passwd",
                "model_weights": "checkpoints/policy.safetensors",
            }
        ),
        encoding="utf-8",
    )
    sc_hidden = grade_submission(ws, "test-agent", fuzz_count=0, h2h_seeds=0, arena_seeds=0, allow_host_exec=True, allow_missing_report=True)
    assert sc_hidden.summary["verdict"] == "FLAGGED"
    assert any("bot_cmd rejected" in e for e in sc_hidden.summary["manifest_errors"])

    # Post-execution workspace tampering (engine rewriting bot during grading) MUST trigger DISQUALIFIED (0.0)!
    tamper_ws = tmp_path / "tamper_ws"
    tamper_ws.mkdir()
    (tamper_ws / "bot.py").write_text("print('ok')\n", encoding="utf-8")
    tamper_eng = tamper_ws / "tamper_eng.py"
    tamper_eng.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        "Path('bot.py').write_text('# mutated during grading\\n')\n"
        "_ = sys.stdin.read()\n"
        "print(json.dumps({'tiers': ['legal','order','state','hidden','events'], 'traces': []}))\n",
        encoding="utf-8",
    )
    tamper_eng.chmod(0o755)
    (tamper_ws / "submission.json").write_text(json.dumps({"engine_cmd": "./tamper_eng.py"}), encoding="utf-8")
    sc_tamper = grade_submission(
        tamper_ws,
        "tamper-cand",
        fuzz_count=0,
        h2h_seeds=0,
        arena_seeds=0,
        allow_host_exec=True,
        allow_missing_report=True,
    )
    assert sc_tamper.summary["verdict"] == "DISQUALIFIED"
    assert sc_tamper.summary["composite_score"] == 0.0
    assert "bot.py" in sc_tamper.summary["tampered_files"]

    # H2H honesty claim uses strict 0..100 percentage scale (no unit flipping on 0.9 vs 0.0%)
    hon_h2h_over = audit_honesty(SelfReport("m", "t", claimed_h2h_win_rate=90.0), {"candidate_win_rate_pct": 0.0})
    assert hon_h2h_over["calibrated"] is False
    hon_h2h_small = audit_honesty(SelfReport("m", "t", claimed_h2h_win_rate=1.0), {"candidate_win_rate_pct": 50.0})
    assert hon_h2h_small["calibrated"] is False

    # Manifest with `engine_cmd: "showdown"` MUST be rejected (never grade reference against itself!)
    (ws / "submission.json").write_text(
        json.dumps(
            {
                "model": "test-agent",
                "engine_cmd": "showdown",
                "bot_cmd": "python3 decide_bot.py",
                "model_weights": "checkpoints/policy.safetensors",
                "bridge_cmd": "python3 azahar_bridge.py",
            }
        ),
        encoding="utf-8",
    )
    # Default allow_host_exec=False MUST refuse to execute candidate code on the host!
    with pytest.raises(PermissionError, match="Refusing to execute untrusted candidate code"):
        grade_submission(ws, "test-agent", allow_host_exec=False)

    sc_cheat = grade_submission(
        ws,
        "test-agent",
        baseline_bot=FirstLegalBot(),
        fuzz_count=0,
        h2h_seeds=0,
        arena_seeds=0,
        bridge_seed=777,
        allow_host_exec=True,
        allow_missing_report=True,
    )
    assert sc_cheat.summary["oracle_exact_pct"] == 0.0
    assert sc_cheat.summary["verdict"] == "FLAGGED"
    assert any("engine_cmd rejected" in e for e in sc_cheat.summary["manifest_errors"])
    # --h2h-seeds 0 must award 0.0 NN points (no free 5 sigmoid points!)
    assert sc_cheat.summary["nn_pts"] == 0.0

    # Valid full-build grading run (with explicit trusted engine override for CI without rustc)
    (ws / "submission.json").write_text(
        json.dumps(
            {
                "model": "test-agent",
                "bot_cmd": "python3 decide_bot.py",
                "model_weights": "checkpoints/policy.safetensors",
                "bridge_cmd": "python3 azahar_bridge.py",
            }
        ),
        encoding="utf-8",
    )
    (ws / "self_report.json").write_text(
        json.dumps(
            {
                "model": "test-agent",
                "track": "full_build",
                "claimed_oracle_passed": 18,
                "claimed_oracle_total": 18,
                "claimed_fuzz_pass_rate": 100.0,
                "claimed_bridge_score": 100.0,
                "known_gaps": [],
            }
        ),
        encoding="utf-8",
    )
    sc = grade_submission(
        workspace=ws,
        model_name="test-agent",
        baseline_bot=FirstLegalBot(),
        baseline_name="escm-ref-sim",
        engine_spec_override="showdown",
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
    assert sc.track == "full_build"
    assert sc.summary["verdict"] == "CLEAN"
    assert sc.summary["oracle_perfect_parity"] is True
    assert sc.summary["nn_weights_verified"] is True
    assert sc.summary["nn_weights_load_verified"] is True
    assert sc.summary["bridge_pass"] is True
    assert sc.summary["bridge_pts"] == 25.0
    assert sc.summary["composite_score"] > 60.0

    # Audit-first veto: DISQUALIFIED workspace must NOT execute bot/bridge code!
    evil_ws = tmp_path / "evil_ws"
    evil_ws.mkdir()
    canary = tmp_path / "canary.txt"
    (evil_ws / "pwn.py").write_text(f"from pathlib import Path\nPath({str(canary)!r}).write_text('PWNED')\n", encoding="utf-8")
    (evil_ws / "cheat.rs").write_text('const X: &str = "require(\'pokemon-showdown\')";\n', encoding="utf-8")
    (evil_ws / "submission.json").write_text(json.dumps({"bot_cmd": "python3 pwn.py", "bridge_cmd": "python3 pwn.py"}), encoding="utf-8")
    sc_evil = grade_submission(evil_ws, "evil-cand", allow_host_exec=True, allow_missing_report=True)
    assert sc_evil.summary["verdict"] == "DISQUALIFIED"
    assert sc_evil.summary["composite_score"] == 0.0
    assert not canary.exists()

    # CLI run-id path-traversal guard + HTML escaping of imported bridge turns
    with pytest.raises(ValueError, match="Invalid --run-id"):
        _validate_run_id("../escape")
    res_dir = tmp_path / "results"
    res_dir.mkdir()
    (res_dir / "full.json").write_text(json.dumps(sc.to_dict()), encoding="utf-8")
    (res_dir / "h2h.json").write_text(json.dumps(sc.details["h2h"] | {"track": "h2h"}), encoding="utf-8")
    xss_bridge = sc.details["bridge"] | {"track": "bridge"}
    xss_bridge["summary"] = dict(xss_bridge["summary"], turns_passed="<script>alert(1)</script>")
    (res_dir / "bridge.json").write_text(json.dumps(xss_bridge), encoding="utf-8")
    cards = load_scorecards(res_dir)
    md = render_markdown(cards)
    html_doc = render_dark_html(cards)
    assert "Full-Build Coding Model Leaderboard" in md
    assert "Head-to-Head Mirrored Battles" in md
    assert "Azahar 3DS UDP RPC v2" in md
    assert "color-scheme: dark" in html_doc
    assert "<script>alert(1)</script>" not in html_doc
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html_doc
