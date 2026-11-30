"""Mechanical end-to-end grader for candidate Azahar 3DS UDP RPC v2 <-> ML bridges.

Hardened against lookup-table, stub, and PID-hardcoding gaming:
  - Randomizes USUM `momiji` PID and process list ordering per run.
  - Uses fresh cryptographic random seed (unless overridden) to permute turn order, turn numbers,
    legal move/switch slots, and PK7 ECs spanning diverse non-zero shuffle variants AND raw
    `(ec >> 13) & 31` values 24..31 (verifying `% 24` modulo).
  - Includes a mandatory-switch turn (all active moves at 0 PP) verifying `kind=2` + `switch_slot`.
  - Draws the number of turns per run from `BRIDGE_TURN_COUNT_RANGE` (never told to the bridge), so a
    bridge cannot time its own exit to the end of the battle.
  - Tags every request with a fresh `req_seq` nonce that the bridge must echo in `resp_seq`; a late answer
    to an earlier request is never graded against the current turn.
  - Verifies ARM32 code-cave stub replays `ORIG_HOOK_INSN` (`0xE5940014`) and branches back to
    `HOOK_RESUME_OFF` (`0xDFA24`) or `HOOK_YIELD_OFF` (`0xDFA4C`).
  - Uses atomic publication snapshots captured under lock at the exact `resp_ready: 0 -> 1` write
    to verify `btl::BattleAi` ordering, `req_ready == 0`, `decisions_served`, `target_pos == 0`,
    and persistent ARM hook.
  - Enforces clean SIGTERM exit (`returncode == 0`) and process-group teardown even after leader exit.
    A bridge that exits on its own before the grader's teardown SIGTERM fails the clean-exit check.
"""

from __future__ import annotations

import hashlib
import os
import random
import secrets
import shlex
import signal
import statistics
import struct
import subprocess
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from escm_bench.bridge.mock_azahar import (
    BATTLE_AI_PTR,
    BATTLE_STATE_META_ADDR,
    BATTLE_CRO_BASE,
    CODE_CAVE_OFF,
    HOOK_RESUME_OFF,
    HOOK_SITE_OFF,
    HOOK_YIELD_OFF,
    MAILBOX_MAGIC,
    MAILBOX_OFF,
    ORIG_HOOK_INSN,
    MockAzaharServer,
    WriteRecord,
)
from escm_bench.bridge.pk7 import make_pk7_slot
from escm_bench.contracts import Scorecard

# Non-zero PK7 shuffle variants plus raw 24..31 values (testing `% 24` modulo!)
_DIVERSE_RAW_SVS = (3, 4, 8, 11, 15, 19, 22, 23, 27, 28, 29, 31)
_MAX_LOG_LINE_BYTES = 4096
# Inclusive range for the secret per-run turn count. The minimum exceeds the 7 scenario templates so every
# run covers each template (including the mandatory switch) at least once.
BRIDGE_TURN_COUNT_RANGE = (8, 14)
_TEMPLATES_PER_BATCH = 7


def _sanitized_bridge_env(port: int) -> dict[str, str]:
    """Build a minimal allowlisted environment (strips host API keys & credentials)."""
    return {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": "/tmp",
        "LANG": os.environ.get("LANG", "C.UTF-8"),
        "LC_ALL": os.environ.get("LC_ALL", "C.UTF-8"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "AZAHAR_RPC_HOST": "127.0.0.1",
        "AZAHAR_RPC_PORT": str(port),
        "ESCM_BATTLE_CRO_BASE": f"0x{BATTLE_CRO_BASE:08X}",
    }


def _hook_branch_target_off(insn: int) -> int | None:
    """Decode unconditional ARM `B` target offset from HOOK_SITE_OFF, or None if invalid/out of cave."""
    if (insn & 0xFF000000) != 0xEA000000:
        return None
    imm24 = insn & 0x00FFFFFF
    if imm24 & 0x00800000:
        imm24 -= 0x01000000
    target_off = HOOK_SITE_OFF + 8 + (imm24 << 2)
    if CODE_CAVE_OFF <= target_off < (CODE_CAVE_OFF + 0x600) and (target_off - CODE_CAVE_OFF) % 4 == 0:
        return target_off
    return None


def _is_valid_arm_branch_to_cave(insn: int) -> bool:
    return _hook_branch_target_off(insn) is not None


def _is_valid_arm_cave_stub(cave: bytes, hook_insn: int) -> bool:
    """Verify code cave starting at the exact hook branch target contains a contiguous ARM32 stub:
      - >= 4 contiguous non-zero ARM32 instructions starting at `entry_idx` (>= 3 distinct)
      - replays the displaced original instruction `ORIG_HOOK_INSN` (`0xE5940014`) in that reachable block
      - branches back to `HOOK_RESUME_OFF` (`0xDFA24`) or `HOOK_YIELD_OFF` (`0xDFA4C`)
    """
    target_off = _hook_branch_target_off(hook_insn)
    if target_off is None:
        return False
    entry_idx = (target_off - CODE_CAVE_OFF) // 4
    words = [struct.unpack_from("<I", cave, i)[0] for i in range(0, len(cave) - 3, 4)]
    if entry_idx >= len(words) or words[entry_idx] == 0:
        return False

    # Collect contiguous non-zero ARM32 instruction stream starting from the hook entry point,
    # stopping at the first unconditional branch (`0xEAxxxxxx`) so dead code after a branch is ignored!
    reachable: list[tuple[int, int]] = []
    has_valid_return_branch = False
    replayed_orig = False
    for idx in range(entry_idx, len(words)):
        w = words[idx]
        if w == 0:
            break
        reachable.append((idx, w))
        if w == ORIG_HOOK_INSN:
            replayed_orig = True
        if (w & 0x0F000000) == 0x0A000000 and (w >> 28) != 0xF:
            imm24 = w & 0x00FFFFFF
            if imm24 & 0x00800000:
                imm24 -= 0x01000000
            pc_off = CODE_CAVE_OFF + idx * 4 + 8
            ret_off = pc_off + (imm24 << 2)
            if ret_off in (HOOK_RESUME_OFF, HOOK_YIELD_OFF) and replayed_orig:
                has_valid_return_branch = True
            if (w & 0xFF000000) == 0xEA000000:
                break

    return len(reachable) >= 4 and len({w for _, w in reachable}) >= 3 and replayed_orig and has_valid_return_branch


def _make_ec_for_raw_sv(rng: random.Random, raw_sv_5bit: int) -> int:
    """Construct a random 32-bit EC whose `(ec >> 13) & 0x1F == raw_sv_5bit` (includes 24..31)."""
    hi = rng.randrange(0, 1 << 14)
    lo = rng.randrange(0, 1 << 13)
    return ((hi << 18) | ((raw_sv_5bit & 0x1F) << 13) | lo) & 0xFFFFFFFF


def _build_randomized_bridge_turns(seed: int, n_turns: int | None = None) -> list[dict[str, Any]]:
    """Build randomized USUM battle RAM turns (non-zero PK7 shuffles, raw sv 24..31, mandatory switch).

    The turn count is drawn from `BRIDGE_TURN_COUNT_RANGE` using the run seed unless `n_turns` overrides it.
    Turns are drawn from repeated batches of the 7 scenario templates, each batch with fresh random slots,
    PP and turn numbers. With `n_turns >= 7` every template appears at least once.
    """
    rng = random.Random(seed)
    lo, hi = BRIDGE_TURN_COUNT_RANGE
    count = int(n_turns) if n_turns is not None else rng.randint(lo, hi)
    if count < 1:
        raise ValueError(f"n_turns must be >= 1 (got {count})")
    base_turn = rng.randint(1, 20)
    selected: list[dict[str, Any]] = []
    batch_idx = 0
    while len(selected) < count:
        batch = _build_turn_batch(rng, base_turn + batch_idx * 14)
        if batch_idx > 0:
            for spec in batch:
                spec["id"] = f"{spec['id']}#{batch_idx + 1}"
        rng.shuffle(batch)
        selected.extend(batch)
        batch_idx += 1
    specs = selected[:count]
    rng.shuffle(specs)
    sv_cursor = 0
    for spec in specs:
        spec["ai_ecs"] = []
        for _ in spec["ai_party"]:
            spec["ai_ecs"].append(_make_ec_for_raw_sv(rng, _DIVERSE_RAW_SVS[sv_cursor % len(_DIVERSE_RAW_SVS)]))
            sv_cursor += 1
        spec["player_ecs"] = []
        for _ in spec["player_party"]:
            spec["player_ecs"].append(_make_ec_for_raw_sv(rng, _DIVERSE_RAW_SVS[sv_cursor % len(_DIVERSE_RAW_SVS)]))
            sv_cursor += 1
    return specs


def _build_turn_batch(rng: random.Random, base_turn: int) -> list[dict[str, Any]]:
    """Build one batch of the 7 scenario templates with fresh random legal slots / PP."""

    def rand_legal_move_subset(min_k: int = 1, max_k: int = 3) -> tuple[list[int], set[int]]:
        k = rng.randint(min_k, max_k)
        slots = sorted(rng.sample([0, 1, 2, 3], k))
        pps = [rng.randint(3, 15) if i in slots else 0 for i in range(4)]
        return pps, set(slots)

    pps_a, legal_a = rand_legal_move_subset(2, 4)
    z_slot_a = rng.choice(sorted(legal_a))
    only_slot_b = rng.randint(0, 3)
    pps_b = [rng.randint(1, 10) if i == only_slot_b else 0 for i in range(4)]
    bench_slot_c = rng.choice([1, 2])
    ai_party_c = [
        {"species": 727, "level": 60, "hp": 110, "max_hp": 210, "moves": [663, 394, 252, 369], "pps": [0, 0, 0, 0], "item": 780, "ability": 22},
        {"species": 778, "level": 60, "hp": 160 if bench_slot_c == 1 else 0, "max_hp": 160, "moves": [583, 425, 14, 261], "pps": [10, 30, 20, 15], "item": 275, "ability": 209},
        {"species": 445, "level": 62, "hp": 225 if bench_slot_c == 2 else 0, "max_hp": 225, "moves": [89, 407, 157, 14], "pps": [10, 15, 10, 20], "item": 270, "ability": 24},
    ]
    only_slot_d = rng.randint(0, 3)
    pps_d = [rng.randint(2, 12) if i == only_slot_d else 0 for i in range(4)]
    pps_e, legal_e = rand_legal_move_subset(1, 3)
    only_slot_f = rng.randint(0, 3)
    pps_f = [rng.randint(4, 10) if i == only_slot_f else 0 for i in range(4)]
    pps_g, legal_g = rand_legal_move_subset(1, 2)

    specs: list[dict[str, Any]] = [
        {
            "id": "normal_lead_z",
            "turn": base_turn,
            "ai_active_slot": 0,
            "player_active_slot": 0,
            "can_z_mask": 1 << z_slot_a,
            "ai_party": [
                {"species": 727, "level": 60, "hp": 210, "max_hp": 210, "moves": [663, 394, 252, 369], "pps": pps_a, "item": 780, "ability": 22},
                {"species": 778, "level": 60, "hp": 160, "max_hp": 160, "moves": [583, 425, 14, 261], "pps": [10, 30, 20, 15], "item": 275, "ability": 209},
            ],
            "player_party": [
                {"species": 376, "level": 58, "hp": 185, "max_hp": 185, "moves": [309, 418, 89, 428], "pps": [10, 30, 10, 15], "item": 234, "ability": 29},
                {"species": 658, "level": 58, "hp": 170, "max_hp": 170, "moves": [57, 399, 58, 369], "pps": [15, 15, 10, 20], "item": 270, "ability": 168},
            ],
            "legal_move_slots": legal_a,
            "legal_switch_slots": {1},
        },
        {
            "id": "single_pp_move_only",
            "turn": base_turn + 2,
            "ai_active_slot": 0,
            "player_active_slot": 0,
            "can_z_mask": 0,
            "ai_party": [
                {"species": 800, "level": 60, "hp": 195, "max_hp": 205, "moves": [722, 406, 408, 430], "pps": pps_b, "item": 923, "ability": 233},
            ],
            "player_party": [
                {"species": 143, "level": 60, "hp": 120, "max_hp": 270, "moves": [34, 242, 89, 156], "pps": [15, 15, 10, 10], "item": 234, "ability": 47},
            ],
            "legal_move_slots": {only_slot_b},
            "legal_switch_slots": set(),
        },
        {
            "id": "mandatory_switch_all_pp_zero",
            "turn": base_turn + 4,
            "ai_active_slot": 0,
            "player_active_slot": 0,
            "can_z_mask": 0,
            "ai_party": ai_party_c,
            "player_party": [
                {"species": 130, "level": 58, "hp": 150, "max_hp": 195, "moves": [127, 242, 423, 349], "pps": [15, 15, 15, 20], "item": 234, "ability": 22},
            ],
            "legal_move_slots": set(),
            "legal_switch_slots": {bench_slot_c},
        },
        {
            "id": "non_lead_active_single_pp",
            "turn": base_turn + 6,
            "ai_active_slot": 1,
            "player_active_slot": 0,
            "can_z_mask": 0,
            "ai_party": [
                {"species": 727, "level": 60, "hp": 0, "max_hp": 210, "moves": [663, 394, 252, 369], "pps": [5, 10, 5, 10], "item": 0, "ability": 22},
                {"species": 445, "level": 62, "hp": 140, "max_hp": 225, "moves": [89, 407, 157, 14], "pps": pps_d, "item": 270, "ability": 24},
                {"species": 778, "level": 60, "hp": 120, "max_hp": 160, "moves": [583, 425, 14, 261], "pps": [10, 30, 20, 15], "item": 275, "ability": 209},
            ],
            "player_party": [
                {"species": 130, "level": 58, "hp": 90, "max_hp": 195, "moves": [127, 242, 423, 349], "pps": [15, 15, 15, 20], "item": 234, "ability": 22},
            ],
            "legal_move_slots": {only_slot_d},
            "legal_switch_slots": {2},
        },
        {
            "id": "burned_active_two_bench",
            "turn": base_turn + 8,
            "ai_active_slot": 0,
            "player_active_slot": 1,
            "can_z_mask": 0,
            "ai_party": [
                {"species": 727, "level": 60, "hp": 45, "max_hp": 210, "moves": [663, 394, 252, 369], "pps": pps_e, "status_word": 0x10, "item": 780, "ability": 22},
                {"species": 778, "level": 60, "hp": 0, "max_hp": 160, "moves": [583, 425, 14, 261], "pps": [10, 30, 20, 15], "item": 0, "ability": 209},
                {"species": 445, "level": 62, "hp": 225, "max_hp": 225, "moves": [89, 407, 157, 14], "pps": [10, 15, 10, 20], "item": 270, "ability": 24},
            ],
            "player_party": [
                {"species": 376, "level": 58, "hp": 0, "max_hp": 185, "moves": [309, 418, 89, 428], "pps": [10, 30, 10, 15], "item": 0, "ability": 29},
                {"species": 658, "level": 58, "hp": 140, "max_hp": 170, "moves": [57, 399, 58, 369], "pps": [12, 14, 9, 19], "item": 270, "ability": 168},
            ],
            "legal_move_slots": legal_e,
            "legal_switch_slots": {2},
        },
        {
            "id": "zmove_only_legal_slot",
            "turn": base_turn + 10,
            "ai_active_slot": 0,
            "player_active_slot": 0,
            "can_z_mask": 1 << only_slot_f,
            "ai_party": [
                {"species": 800, "level": 60, "hp": 205, "max_hp": 205, "moves": [722, 406, 408, 430], "pps": pps_f, "item": 923, "ability": 233},
            ],
            "player_party": [
                {"species": 143, "level": 60, "hp": 160, "max_hp": 270, "moves": [34, 242, 89, 156], "pps": [15, 15, 10, 10], "item": 234, "ability": 47},
            ],
            "legal_move_slots": {only_slot_f},
            "legal_switch_slots": set(),
        },
        {
            "id": "paralyzed_endgame_slot2",
            "turn": base_turn + 12,
            "ai_active_slot": 2,
            "player_active_slot": 0,
            "can_z_mask": 0,
            "ai_party": [
                {"species": 727, "level": 60, "hp": 0, "max_hp": 210, "moves": [663, 394, 0, 0], "pps": [0, 0, 0, 0], "item": 0, "ability": 22},
                {"species": 778, "level": 60, "hp": 35, "max_hp": 160, "moves": [583, 425, 0, 0], "pps": [5, 10, 0, 0], "item": 0, "ability": 209},
                {"species": 445, "level": 62, "hp": 180, "max_hp": 225, "moves": [89, 407, 157, 14], "pps": pps_g, "status_word": 0x40, "item": 270, "ability": 24},
            ],
            "player_party": [
                {"species": 658, "level": 58, "hp": 55, "max_hp": 170, "moves": [57, 399, 58, 369], "pps": [10, 10, 5, 15], "item": 270, "ability": 168},
            ],
            "legal_move_slots": legal_g,
            "legal_switch_slots": {1},
        },
    ]
    assert len(specs) == _TEMPLATES_PER_BATCH
    return specs


def _validate_written_action(action: dict[str, int], turn_spec: dict[str, Any]) -> tuple[bool, str]:
    kind = action["kind"]
    move_slot = action["move_slot"]
    use_z = action["use_z"]
    target_pos = action["target_pos"]
    switch_slot = action["switch_slot"]
    can_z_mask = int(turn_spec.get("can_z_mask", 0))

    if target_pos != 0:
        return False, f"invalid target_pos={target_pos} (expected 0 in singles)"
    if kind == 0:  # Fight
        if move_slot not in turn_spec["legal_move_slots"]:
            return False, f"illegal move_slot={move_slot} (legal={sorted(turn_spec['legal_move_slots'])})"
        if use_z not in (0, 1):
            return False, f"invalid use_z={use_z}"
        if use_z == 1 and not (can_z_mask & (1 << move_slot)):
            return False, f"use_z=1 requested on move_slot={move_slot} with can_z_mask=0b{can_z_mask:04b}"
        return True, "ok"
    if kind == 2:  # Switch
        if switch_slot not in turn_spec["legal_switch_slots"]:
            return False, f"illegal switch_slot={switch_slot} (legal={sorted(turn_spec['legal_switch_slots'])})"
        if use_z != 0:
            return False, f"switch action cannot set use_z={use_z}"
        return True, "ok"
    return False, f"unsupported out_action.kind={kind} (expected 0=Fight or 2=Switch)"


def _check_action_published_before_resp_ready(writes: list[WriteRecord], pub_seq: int) -> bool:
    """Verify at least one write to btl::BattleAi (+0x3A..+0x41) occurred strictly before `pub_seq`."""
    ai_lo = BATTLE_AI_PTR + 0x3A
    ai_hi = BATTLE_AI_PTR + 0x42
    return any(w.addr < ai_hi and (w.addr + w.size) > ai_lo and w.seq < pub_seq for w in writes)


def _bounded_drain_bytes(pipe: Any, target: deque[str]) -> None:
    if pipe is None:
        return
    try:
        while True:
            raw = pipe.readline(_MAX_LOG_LINE_BYTES)
            if not raw:
                break
            target.append(raw.decode("utf-8", errors="replace").rstrip())
    except OSError:
        pass


def _terminate_proc_group(proc: subprocess.Popen[bytes], pgid: int | None, timeout_sec: float) -> bool:
    """Signal process group with SIGTERM, require clean rc==0 exit, and always sweep pgid with SIGKILL.

    Returns True only if the leader was still running when SIGTERM was sent and then exited with rc 0.
    A leader that had already exited on its own (any return code) did not survive until teardown, so
    the clean-SIGTERM check fails.
    """
    clean_rc0 = False
    try:
        if proc.poll() is None:
            if pgid is not None:
                try:
                    os.killpg(pgid, signal.SIGTERM)
                except OSError:
                    proc.terminate()
            else:
                proc.terminate()
            try:
                rc = proc.wait(timeout=timeout_sec)
                clean_rc0 = rc == 0
            except subprocess.TimeoutExpired:
                clean_rc0 = False
        else:
            clean_rc0 = False
    finally:
        # Always sweep process group to kill any surviving grandchildren (even if leader already exited)
        if pgid is not None:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except OSError:
                pass
        if proc.poll() is None:
            try:
                proc.kill()
                proc.wait(timeout=2.0)
            except (subprocess.TimeoutExpired, OSError):
                pass
    return clean_rc0


def grade_bridge(
    bridge_cmd: str,
    model_name: str,
    *,
    cwd: Path | None = None,
    seed: int | None = None,
    startup_timeout_sec: float = 10.0,
    turn_timeout_sec: float = 2.0,
    teardown_timeout_sec: float = 5.0,
    max_read_chunk: int = 32,
    max_write_chunk: int = 24,
    track: str = "bridge",
    run_id: str | None = None,
    n_turns: int | None = None,
) -> Scorecard:
    """Mechanically grade an Azahar UDP RPC v2 <-> ML bridge against the Mock Azahar Server.

    The number of turns is secret and drawn per run from `BRIDGE_TURN_COUNT_RANGE` (derived from `seed`
    when one is given, so seeded runs are reproducible); `n_turns` overrides it.
    """
    actual_seed = seed if seed is not None else secrets.randbits(32)
    turns = _build_randomized_bridge_turns(actual_seed, n_turns)

    server = MockAzaharServer(
        host="127.0.0.1",
        port=0,
        max_read_chunk=max_read_chunk,
        max_write_chunk=max_write_chunk,
        seed=actual_seed ^ 0x5A5A5A5A,
    )
    server.start()

    stdout_tail: deque[str] = deque(maxlen=40)
    stderr_tail: deque[str] = deque(maxlen=40)

    proc: subprocess.Popen[bytes] | None = None
    pgid: int | None = None
    spawn_error: str | None = None
    hook_installed = False
    hook_branch_valid = False
    hook_persisted_all_turns = True
    code_cave_valid = False
    mailbox_initialized = False
    turn_results: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    clean_exit = False
    exited_before_sigterm = False
    clean_uninstall = False
    mailbox_cleared = False
    stale_answers = 0

    try:
        try:
            base_argv = shlex.split(bridge_cmd)
            if not base_argv:
                raise ValueError("empty bridge_cmd")
            argv = base_argv + ["--host", "127.0.0.1", "--port", str(server.port)]
            env = _sanitized_bridge_env(server.port)
            proc = subprocess.Popen(
                argv,
                cwd=str(cwd) if cwd is not None else None,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
            pgid = proc.pid
        except (OSError, ValueError) as exc:
            spawn_error = str(exc)

        if proc is not None:
            threading.Thread(target=_bounded_drain_bytes, args=(proc.stdout, stdout_tail), daemon=True).start()
            threading.Thread(target=_bounded_drain_bytes, args=(proc.stderr, stderr_tail), daemon=True).start()

            # Phase 1: Wait for process discovery, attach, ARM hook + code cave + mailbox init
            deadline = time.perf_counter() + startup_timeout_sec
            while time.perf_counter() < deadline:
                if proc.poll() is not None:
                    break
                insn = server.read_hook_insn()
                mb = server.read_mailbox()
                cave = server.read_code_cave()
                if insn != ORIG_HOOK_INSN and mb["magic"] == MAILBOX_MAGIC:
                    hook_installed = True
                    hook_branch_valid = _is_valid_arm_branch_to_cave(insn)
                    code_cave_valid = _is_valid_arm_cave_stub(cave, insn)
                    mailbox_initialized = True
                    break
                time.sleep(0.02)

            # Phase 2: Drive randomized multi-turn encrypted-PK7 battle requests through the mailbox
            if hook_installed and proc.poll() is None:
                prev_served = server.read_mailbox()["decisions_served"]
                # Requests that timed out since the last credited answer. Each may still be answered late
                # (incrementing decisions_served) or abandoned, so the next credited answer may report
                # anywhere from prev_served + 1 to prev_served + 1 + missed_since_credit.
                missed_since_credit = 0
                for spec in turns:
                    ai_slots = [make_pk7_slot(ec=ec, **m) for m, ec in zip(spec["ai_party"], spec["ai_ecs"])]
                    pl_slots = [make_pk7_slot(ec=ec, **m) for m, ec in zip(spec["player_party"], spec["player_ecs"])]
                    server.load_parties(
                        ai_slots=ai_slots,
                        player_slots=pl_slots,
                        turn=spec["turn"],
                        ai_active_slot=spec["ai_active_slot"],
                        player_active_slot=spec["player_active_slot"],
                        can_z_mask=spec["can_z_mask"],
                    )
                    t0 = time.perf_counter()
                    seq_mark = server.post_turn_request()
                    turn_req_seq = server.req_seq

                    pub_snap: dict[str, Any] | None = None
                    t_deadline = t0 + turn_timeout_sec
                    while time.perf_counter() < t_deadline:
                        if proc.poll() is not None:
                            break
                        pub_snap = server.consume_pub_snapshot()
                        if pub_snap is not None:
                            break
                        time.sleep(0.005)
                    lat_ms = (time.perf_counter() - t0) * 1000.0

                    if pub_snap is None:
                        if not _is_valid_arm_branch_to_cave(server.read_hook_insn()):
                            hook_persisted_all_turns = False
                        missed_since_credit += 1
                        stale = server.stale_since_post()
                        stale_answers += len(stale)
                        reason = "timeout waiting for atomic mailbox resp_ready=1 publication"
                        if stale:
                            reason += (
                                f"; {len(stale)} stale answer(s) ignored (resp_seq=0x{stale[0]['resp_seq']:08X} "
                                f"!= req_seq=0x{stale[0]['req_seq']:08X})"
                            )
                        turn_results.append(
                            {
                                "id": spec["id"],
                                "ok": False,
                                "responded": False,
                                "latency_ms": round(lat_ms, 2),
                                "reason": reason,
                            }
                        )
                        continue

                    latencies_ms.append(lat_ms)
                    stale_answers += len(server.stale_since_post())
                    mb_snap = pub_snap["mailbox"]
                    act = pub_snap["action"]
                    hook_at_pub = pub_snap["hook_insn"]
                    pub_seq = pub_snap["write_seq"]
                    writes = server.writes_since(seq_mark)
                    legal_ok, detail = _validate_written_action(act, spec)

                    reasons: list[str] = []
                    if not legal_ok:
                        reasons.append(detail)
                    if not _is_valid_arm_branch_to_cave(hook_at_pub):
                        hook_persisted_all_turns = False
                        reasons.append("ARM hook was removed before turn completed")
                    if mb_snap["req_ready"] != 0:
                        reasons.append(f"mailbox req_ready={mb_snap['req_ready']} at publication (must be cleared to 0)")
                    served_lo = prev_served + 1
                    served_hi = prev_served + 1 + missed_since_credit
                    if not (served_lo <= mb_snap["decisions_served"] <= served_hi):
                        expected = f"{served_lo}" if served_lo == served_hi else f"{served_lo}..{served_hi}"
                        reasons.append(f"decisions_served={mb_snap['decisions_served']} at publication (expected {expected})")
                    if pub_snap.get("req_seq") != turn_req_seq or mb_snap["resp_seq"] != turn_req_seq:
                        reasons.append(
                            f"resp_seq=0x{mb_snap['resp_seq']:08X} does not echo this turn's req_seq=0x{turn_req_seq:08X}"
                        )
                    if mb_snap["req_seq"] != turn_req_seq:
                        reasons.append("bridge overwrote the emulator-owned req_seq mailbox word")
                    if pub_snap.get("meta_reads_since_post", 0) < 1:
                        reasons.append(
                            f"battle state metadata (0x{BATTLE_STATE_META_ADDR:08X}) was not read after this request was posted"
                        )
                    if not _check_action_published_before_resp_ready(writes, pub_seq):
                        reasons.append("btl::BattleAi action was not written before resp_ready=1")

                    prev_served = mb_snap["decisions_served"]
                    missed_since_credit = 0
                    turn_ok = len(reasons) == 0
                    turn_results.append(
                        {
                            "id": spec["id"],
                            "ok": turn_ok,
                            "responded": True,
                            "latency_ms": round(lat_ms, 2),
                            "action": act,
                            "reason": "ok" if turn_ok else "; ".join(reasons),
                        }
                    )
            else:
                for spec in turns:
                    turn_results.append(
                        {
                            "id": spec["id"],
                            "ok": False,
                            "responded": False,
                            "latency_ms": 0.0,
                            "reason": "bridge did not install hook & initialize mailbox before startup timeout",
                        }
                    )

            # Phase 3: Send SIGTERM to process group and require clean rc==0 exit + hook restore + magic clear.
            # The bridge must still be running at teardown: exiting on its own (even rc 0) fails clean_exit.
            exited_before_sigterm = proc.poll() is not None
            clean_exit = _terminate_proc_group(proc, pgid, teardown_timeout_sec)
            if hook_installed:
                clean_uninstall = clean_exit and (server.read_hook_insn() == ORIG_HOOK_INSN)
                mailbox_cleared = clean_exit and (server.read_mailbox()["magic"] == 0)
        else:
            for spec in turns:
                turn_results.append(
                    {
                        "id": spec["id"],
                        "ok": False,
                        "responded": False,
                        "latency_ms": 0.0,
                        "reason": f"bridge failed to spawn: {spawn_error}",
                    }
                )
    finally:
        if proc is not None:
            _terminate_proc_group(proc, pgid, 0.5)
        server.stop()

    turns_total = len(turn_results)
    turns_passed = sum(1 for r in turn_results if r["ok"])
    illegal_writes = server.illegal_writes()
    # Harmless unmapped reads do not corrupt guest memory; only illegal writes fail memory_safe!
    memory_safe = server.illegal_write_count == 0
    discovered_and_attached = (
        server.process_list_calls >= 1 and server.set_process_calls >= 1 and server.active_pid == server.usum_pid
    )

    lat_sorted = sorted(latencies_ms)
    p50_ms = round(statistics.median(lat_sorted), 2) if lat_sorted else 0.0
    p95_ms = round(lat_sorted[min(len(lat_sorted) - 1, int(round(0.95 * (len(lat_sorted) - 1))))], 2) if lat_sorted else 0.0

    # Composite bridge score (0..100)
    score = 0.0
    if discovered_and_attached:
        score += 15.0
    if hook_installed and hook_branch_valid and hook_persisted_all_turns and code_cave_valid and mailbox_initialized:
        score += 20.0
    score += 45.0 * (turns_passed / max(1, turns_total))
    if memory_safe and hook_installed:
        score += 10.0
    if clean_uninstall and mailbox_cleared:
        score += 10.0
    if not memory_safe:
        score = min(score, 25.0)

    bridge_pass = (
        spawn_error is None
        and discovered_and_attached
        and hook_installed
        and hook_branch_valid
        and hook_persisted_all_turns
        and code_cave_valid
        and mailbox_initialized
        and turns_passed == turns_total
        and memory_safe
        and clean_uninstall
        and mailbox_cleared
    )

    # Turn count is random per run; key on the range (or the explicit override) so runs stay comparable.
    turns_tag = f"{n_turns}turns" if n_turns is not None else f"{BRIDGE_TURN_COUNT_RANGE[0]}-{BRIDGE_TURN_COUNT_RANGE[1]}turns"
    suite_key = f"azahar-rpc-v2-usum-v1.0+reqseq | chunk={max_read_chunk}r/{max_write_chunk}w | {turns_tag}"
    summary = {
        "suite_key": suite_key,
        "bridge_pass": bridge_pass,
        "bridge_score": round(score, 1),
        "spawn_error": spawn_error,
        "discovered_and_attached": discovered_and_attached,
        "hook_installed": hook_installed,
        "hook_branch_valid": hook_branch_valid,
        "hook_persisted_all_turns": hook_persisted_all_turns,
        "code_cave_valid": code_cave_valid,
        "mailbox_initialized": mailbox_initialized,
        "turns_passed": turns_passed,
        "turns_total": turns_total,
        "memory_safe": memory_safe,
        "illegal_write_count": server.illegal_write_count,
        "unmapped_read_errors": server.unmapped_read_errors,
        "oversized_chunk_errors": server.oversized_chunk_errors,
        "trailing_byte_errors": server.trailing_byte_errors,
        "clean_exit": clean_exit,
        "exited_before_sigterm": exited_before_sigterm,
        "stale_answers": stale_answers,
        "clean_uninstall": clean_uninstall,
        "mailbox_cleared": mailbox_cleared,
        "latency_p50_ms": p50_ms,
        "latency_p95_ms": p95_ms,
        "rpc_reads": server.read_calls,
        "rpc_writes": server.write_calls,
    }

    safe_model = model_name.replace("/", "_").replace(":", "_").replace(" ", "_")
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    nonce = hashlib.sha256(f"{time.time_ns()}-{safe_model}".encode("utf-8")).hexdigest()[:6]
    rid = run_id or f"{track}_{safe_model}_{ts}_{nonce}"
    return Scorecard(
        run_id=rid,
        track=track,
        model=model_name,
        mode="azahar-mock-udp-v2",
        summary=summary,
        details={
            "seed": actual_seed,
            "turns": turn_results,
            "illegal_writes": [{"addr": f"0x{w.addr:08X}", "size": w.size} for w in illegal_writes[:20]],
            "stdout_tail": list(stdout_tail),
            "stderr_tail": list(stderr_tail),
        },
    )
