"""Head-to-head mirrored Showdown Arena runner (Candidate Trained NN vs Our `escm` Baseline Model)."""

from __future__ import annotations

import hashlib
import json
import secrets
import shlex
import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from escm_bench.arena.bots import SubprocessBot, TrainerBot
from escm_bench.arena.runner import (
    BaselineUnavailableError,
    CandidateBotError,
    ShowdownArenaRunner,
    _percentile,
    charge_failure_to_candidate,
)
from escm_bench.arena.scenarios import ARENA_SCENARIOS, get_scenarios
from escm_bench.contracts import Scorecard


@dataclass
class H2HBattleResult:
    scenario_id: str
    seed: list[int]
    candidate_side: str  # "p1" | "p2"
    turns: int
    winner: str | None  # "candidate" | "baseline" | None (draw/turn-cap)
    candidate_snowball: float
    baseline_snowball: float
    candidate_kos_inflicted: int
    baseline_kos_inflicted: int
    candidate_decisions: int
    candidate_valid_decisions: int
    candidate_latencies_ms: list[float] = field(default_factory=list)
    # Set when the battle could not finish: "referee" (referee/transport/baseline failure, excluded from
    # the aggregates) or "candidate" (the candidate bot raised; scored as a baseline win).
    error: str | None = None
    error_source: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def new_secret_base_seed() -> int:
    """Fresh unpredictable per-run H2H base seed (32 bits, from `secrets`)."""
    return secrets.randbits(32)


def derive_battle_seed(base_seed: int, scenario_index: int, seed_index: int) -> list[int]:
    """Showdown PRNG seed (4 x 16-bit words) for one scenario/seed slot, derived by hashing.

    Hashing (rather than a linear formula) means nothing about one run's battles predicts another's.
    """
    digest = hashlib.sha256(f"escm-h2h|{int(base_seed)}|{scenario_index}|{seed_index}".encode("utf-8")).digest()
    return [int.from_bytes(digest[i : i + 2], "big") % 65535 + 1 for i in range(0, 8, 2)]


def _baseline_cmd_of(baseline_bot: TrainerBot, baseline_cmd: str | None) -> str | None:
    if baseline_cmd:
        return baseline_cmd
    if isinstance(baseline_bot, SubprocessBot):
        return shlex.join(baseline_bot.argv)
    return None


def _run_one_h2h_battle(
    runner: ShowdownArenaRunner,
    candidate_bot: TrainerBot,
    baseline_bot: TrainerBot,
    scenario: dict[str, Any],
    seed: list[int],
    *,
    candidate_side: str,
    fog_of_war: bool = True,
    max_turns: int = 120,
) -> H2HBattleResult:
    progress = {"candidate_saw_state": False}
    try:
        return _run_one_h2h_battle_inner(
            runner, candidate_bot, baseline_bot, scenario, seed,
            candidate_side=candidate_side, fog_of_war=fog_of_war, max_turns=max_turns, progress=progress,
        )
    except Exception as exc:
        if progress["candidate_saw_state"]:
            raise charge_failure_to_candidate(exc) from exc
        raise


def _run_one_h2h_battle_inner(
    runner: ShowdownArenaRunner,
    candidate_bot: TrainerBot,
    baseline_bot: TrainerBot,
    scenario: dict[str, Any],
    seed: list[int],
    *,
    candidate_side: str,
    fog_of_war: bool,
    max_turns: int,
    progress: dict[str, bool],
) -> H2HBattleResult:
    bots = {
        "p1": candidate_bot if candidate_side == "p1" else baseline_bot,
        "p2": baseline_bot if candidate_side == "p1" else candidate_bot,
    }
    resp = runner._rpc(
        {
            "cmd": "init",
            "mode": "h2h",
            "seed": seed,
            "p1": scenario.get("p1"),
            "p2": scenario.get("p2"),
            "p1_aura": scenario.get("p1_aura"),
            "p2_aura": scenario.get("p2_aura"),
            "scenario": scenario,
            "fog_of_war": fog_of_war,
            "max_turns": max_turns,
        }
    )

    cand_decisions = 0
    cand_valid = 0
    cand_latencies: list[float] = []

    guard = 0
    while not resp["done"] and resp.get("pending_sides") and guard < 800:
        guard += 1
        actions_payload: dict[str, int] = {}
        for side_tag in resp["pending_sides"]:
            legal = resp["legal_actions"][side_tag]
            state = resp["states"][side_tag]
            if side_tag == candidate_side:
                progress["candidate_saw_state"] = True
                try:
                    dec = candidate_bot.choose_action(state, legal)
                except Exception as exc:  # noqa: BLE001 - attribute any candidate crash to the candidate
                    raise CandidateBotError(f"{type(exc).__name__}: {exc}") from exc
                if dec.fatal:
                    # A candidate that can't start or dies must not be played by the first-legal fallback.
                    raise CandidateBotError(dec.reason)
            else:
                dec = bots[side_tag].choose_action(state, legal)
                if dec.fatal:
                    if dec.reason.startswith("bot spawn error"):
                        raise BaselineUnavailableError(f"baseline bot failed: {dec.reason}")  # operator error: excluded
                    raise RuntimeError(f"baseline bot failed: {dec.reason}")  # died mid-game: see charge_failure_to_candidate
            if side_tag == candidate_side:
                cand_decisions += 1
                if dec.valid:
                    cand_valid += 1
                if dec.latency_ms > 0:
                    cand_latencies.append(dec.latency_ms)
            actions_payload[side_tag] = dec.action_id
        resp = runner._rpc({"cmd": "step", "actions": actions_payload})

    m = resp["metrics"]
    raw_winner = m.get("winner")  # "p1" | "p2" | None
    if raw_winner is None:
        winner = None
    elif raw_winner == candidate_side:
        winner = "candidate"
    else:
        winner = "baseline"

    if candidate_side == "p1":
        cand_sb = float(m["p1_snowball_reward"])
        base_sb = float(m["p2_snowball_reward"])
        cand_kos = int(m["p1_kos_inflicted"])
        base_kos = int(m["p2_kos_inflicted"])
    else:
        cand_sb = float(m["p2_snowball_reward"])
        base_sb = float(m["p1_snowball_reward"])
        cand_kos = int(m["p2_kos_inflicted"])
        base_kos = int(m["p1_kos_inflicted"])

    return H2HBattleResult(
        scenario_id=scenario["id"],
        seed=seed,
        candidate_side=candidate_side,
        turns=int(m["turn"]),
        winner=winner,
        candidate_snowball=cand_sb,
        baseline_snowball=base_sb,
        candidate_kos_inflicted=cand_kos,
        baseline_kos_inflicted=base_kos,
        candidate_decisions=cand_decisions,
        candidate_valid_decisions=cand_valid,
        candidate_latencies_ms=cand_latencies,
    )


def _h2h_suite_key(
    scenarios: list[dict[str, Any]],
    scenarios_file: Path | None,
    referee_cmd: str | None,
    baseline_name: str,
    fog_of_war: bool,
    seeds_per_scenario: int,
    mirror_sides: bool,
    *,
    baseline_cmd: str | None = None,
    base_seed: int | None = None,
    seed_is_secret: bool = False,
) -> str:
    ids = [s["id"] for s in scenarios]
    content_hash = hashlib.sha256(
        json.dumps({"scenarios": scenarios, "referee": referee_cmd or "showdown"}, sort_keys=True).encode("utf-8")
    ).hexdigest()[:8]
    if scenarios_file is None and referee_cmd is None and ids == list(ARENA_SCENARIOS.keys()):
        base = f"gen7-h2h-{len(ids)}scen"
    elif scenarios_file is not None or referee_cmd is not None:
        base = f"custom-h2h-{len(ids)}scen-{content_hash}"
    else:
        base = f"gen7-h2h-subset({','.join(sorted(ids))})"
    fog_tag = "fog" if fog_of_war else "nofog"
    mir_tag = "mirrored" if mirror_sides else "p1only"
    base_hash = hashlib.sha256(f"{baseline_name}|{baseline_cmd or 'builtin'}".encode("utf-8")).hexdigest()[:6]
    # Secret-seed runs are independent samples of the same distribution, so they share one suite.
    # A fixed (overridden) seed replays one specific set of games, so each fixed seed is its own suite.
    seed_tag = "seed:secret" if seed_is_secret else f"seed:{base_seed}"
    return f"{base} | vs:{baseline_name}({base_hash}) | {fog_tag} | {mir_tag} | s{seeds_per_scenario} | {seed_tag}"


def run_head_to_head(
    candidate_bot: TrainerBot,
    baseline_bot: TrainerBot,
    *,
    scenario_names: list[str] | None = None,
    scenarios_file: Path | None = None,
    referee_cmd: str | None = None,
    seeds_per_scenario: int = 2,
    base_seed: int | None = None,
    baseline_cmd: str | None = None,
    fog_of_war: bool = True,
    mirror_sides: bool = True,
    track: str = "h2h",
    run_id: str | None = None,
) -> Scorecard:
    """Pit candidate's trained NN bot directly against our reference `escm` model on untouched Showdown.

    `base_seed=None` (the default) draws a secret per-run seed with `secrets`, so the battle PRNG seeds
    and the baseline's seeded choices change every run; pass an int to replay a run exactly. The seed
    is recorded in the scorecard summary as `base_seed`. The baseline bot is reseeded via
    `TrainerBot.reseed(base_seed)` (an external `SubprocessBot` baseline receives it as the
    `ESCM_BENCH_SEED` environment variable).

    A battle that fails before the candidate is shown any state (referee start-up or init), or whose baseline can't
    be started, is recorded with `error_source="referee"`,
    excluded from the aggregates, and the run continues on a fresh referee. A battle where the
    candidate bot itself raises, or where the referee/baseline fails after the candidate has seen a state (the
    candidate could have killed it), is recorded with `error_source="candidate"` and scored as a baseline win.
    """
    seed_is_secret = base_seed is None
    run_seed = new_secret_base_seed() if base_seed is None else int(base_seed)
    resolved_baseline_cmd = _baseline_cmd_of(baseline_bot, baseline_cmd)
    scenarios = get_scenarios(scenario_names, scenarios_file=scenarios_file)
    battles: list[H2HBattleResult] = []
    sides = ("p1", "p2") if mirror_sides else ("p1",)
    baseline_bot.reseed(run_seed)
    runner: ShowdownArenaRunner | None = None
    try:
        for s_idx, scen in enumerate(scenarios):
            for k in range(seeds_per_scenario):
                seed = derive_battle_seed(run_seed, s_idx, k)
                for cand_side in sides:
                    try:
                        if runner is None:
                            runner = ShowdownArenaRunner(referee_cmd=referee_cmd)
                        battles.append(
                            _run_one_h2h_battle(
                                runner,
                                candidate_bot,
                                baseline_bot,
                                scen,
                                seed,
                                candidate_side=cand_side,
                                fog_of_war=fog_of_war,
                            )
                        )
                    except Exception as exc:  # noqa: BLE001 - isolate any per-battle failure
                        source = "candidate" if isinstance(exc, CandidateBotError) else "referee"
                        battles.append(_errored_battle(scen, seed, cand_side, source, exc))
                        # The referee may be dead or mid-battle: start a fresh one for the next battle.
                        if runner is not None:
                            runner.close()
                        runner = None
    finally:
        if runner is not None:
            runner.close()
        candidate_bot.close()
        baseline_bot.close()

    errored = [b for b in battles if b.error_source == "referee"]
    candidate_faults = [b for b in battles if b.error_source == "candidate"]
    battles_all = battles
    battles = [b for b in battles_all if b.error_source != "referee"]

    n = max(1, len(battles))
    cand_wins = sum(1 for b in battles if b.winner == "candidate")
    base_wins = sum(1 for b in battles if b.winner == "baseline")
    draws = sum(1 for b in battles if b.winner is None)

    cand_sb_mean = statistics.mean(b.candidate_snowball for b in battles) if battles else 0.0
    base_sb_mean = statistics.mean(b.baseline_snowball for b in battles) if battles else 0.0
    cand_kos_mean = statistics.mean(b.candidate_kos_inflicted for b in battles) if battles else 0.0
    base_kos_mean = statistics.mean(b.baseline_kos_inflicted for b in battles) if battles else 0.0

    # Side-balanced boss-role (p1) comparison when mirrored
    p1_cand = [b for b in battles if b.candidate_side == "p1"]
    p2_cand = [b for b in battles if b.candidate_side == "p2"]
    cand_boss_sb = statistics.mean(b.candidate_snowball for b in p1_cand) if p1_cand else cand_sb_mean
    base_boss_sb = statistics.mean(b.baseline_snowball for b in p2_cand) if p2_cand else base_sb_mean

    total_dec = sum(b.candidate_decisions for b in battles)
    total_valid = sum(b.candidate_valid_decisions for b in battles)
    all_lat = [x for b in battles for x in b.candidate_latencies_ms]

    suite_key = _h2h_suite_key(
        scenarios,
        scenarios_file,
        referee_cmd,
        baseline_bot.name,
        fog_of_war,
        seeds_per_scenario,
        mirror_sides,
        baseline_cmd=resolved_baseline_cmd,
        base_seed=run_seed,
        seed_is_secret=seed_is_secret,
    )
    summary = {
        "suite_key": suite_key,
        "baseline_model": baseline_bot.name,
        "baseline_cmd": resolved_baseline_cmd,
        "base_seed": run_seed,
        "seed_source": "secret" if seed_is_secret else "override",
        "battles": len(battles),
        "battles_attempted": len(battles_all),
        "errored_battles": len(errored),
        "candidate_fault_battles": len(candidate_faults),
        "mirror_sides": mirror_sides,
        "fog_of_war": fog_of_war,
        "candidate_wins": cand_wins,
        "baseline_wins": base_wins,
        "draws": draws,
        "candidate_win_rate_pct": round(100.0 * cand_wins / n, 1),
        "baseline_win_rate_pct": round(100.0 * base_wins / n, 1),
        "draw_pct": round(100.0 * draws / n, 1),
        "candidate_snowball_mean": round(cand_sb_mean, 3),
        "baseline_snowball_mean": round(base_sb_mean, 3),
        "snowball_reward_delta": round(cand_sb_mean - base_sb_mean, 3),
        "candidate_boss_snowball_mean": round(cand_boss_sb, 3),
        "baseline_boss_snowball_mean": round(base_boss_sb, 3),
        "boss_snowball_delta": round(cand_boss_sb - base_boss_sb, 3),
        "candidate_kos_per_fight": round(cand_kos_mean, 3),
        "baseline_kos_per_fight": round(base_kos_mean, 3),
        "kos_delta": round(cand_kos_mean - base_kos_mean, 3),
        "candidate_legality_pct": round(100.0 * total_valid / max(1, total_dec), 2),
        "candidate_latency_p50_ms": _percentile(all_lat, 50),
        "candidate_latency_p95_ms": _percentile(all_lat, 95),
    }

    safe_model = candidate_bot.name.replace("/", "_").replace(":", "_").replace(" ", "_")
    safe_base = baseline_bot.name.replace("/", "_").replace(":", "_").replace(" ", "_")
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    nonce = hashlib.sha256(f"{time.time_ns()}-{safe_model}-{safe_base}".encode("utf-8")).hexdigest()[:6]
    rid = run_id or f"{track}_{safe_model}_vs_{safe_base}_{ts}_{nonce}"
    return Scorecard(
        run_id=rid,
        track=track,
        model=candidate_bot.name,
        mode=f"h2h-vs-{baseline_bot.name}",
        summary=summary,
        details={"battles": [b.to_dict() for b in battles_all]},
    )


def _errored_battle(
    scenario: dict[str, Any], seed: list[int], candidate_side: str, source: str, exc: BaseException
) -> H2HBattleResult:
    return H2HBattleResult(
        scenario_id=str(scenario.get("id")),
        seed=seed,
        candidate_side=candidate_side,
        turns=0,
        winner="baseline" if source == "candidate" else None,
        candidate_snowball=0.0,
        baseline_snowball=0.0,
        candidate_kos_inflicted=0,
        baseline_kos_inflicted=0,
        # A candidate crash counts as one invalid decision; referee failures don't touch legality.
        candidate_decisions=1 if source == "candidate" else 0,
        candidate_valid_decisions=0,
        error=f"{type(exc).__name__}: {exc}"[:500],
        error_source=source,
    )
