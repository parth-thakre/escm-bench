"""Regression tests for bridge grader fixes: req_seq stale-answer rejection and secret turn count + SIGTERM check."""

from __future__ import annotations

import struct
import subprocess
import sys

import pytest

from escm_bench.bridge.grader import (
    BRIDGE_TURN_COUNT_RANGE,
    _build_randomized_bridge_turns,
    _is_valid_arm_cave_stub,
    _terminate_proc_group,
    grade_bridge,
)
from escm_bench.bridge.mock_azahar import (
    BATTLE_AI_PTR,
    BATTLE_CRO_BASE,
    BATTLE_STATE_META_ADDR,
    CODE_CAVE_OFF,
    HOOK_RESUME_OFF,
    HOOK_SITE_OFF,
    MAILBOX_OFF,
    ORIG_HOOK_INSN,
    MockAzaharServer,
)
from helpers import REF_BRIDGE_CMD

def _attach(srv: MockAzaharServer) -> None:
    assert srv._handle_packet(struct.pack("<4III", 2, 1, 4, 8, 1, srv.usum_pid)) is not None


def _write(srv: MockAzaharServer, addr: int, data: bytes) -> None:
    pkt = struct.pack("<4III", 2, 9, 2, 8 + len(data), addr, len(data)) + data
    assert srv._handle_packet(pkt) == struct.pack("<4I", 2, 9, 2, 0)


def _read(srv: MockAzaharServer, addr: int, size: int) -> bytes:
    resp = srv._handle_packet(struct.pack("<4III", 2, 8, 1, 8, addr, size))
    assert resp is not None
    return resp[16:]


def test_mock_server_ignores_publication_with_stale_req_seq() -> None:
    srv = MockAzaharServer(seed=4321)
    try:
        _attach(srv)
        mb = BATTLE_CRO_BASE + MAILBOX_OFF
        _write(srv, mb, struct.pack("<6I", 0x4D435345, 0, 0, 0, 0, 0))

        srv.post_turn_request()
        seq_n = srv.req_seq
        assert seq_n != 0
        assert struct.unpack("<I", _read(srv, mb + 0x18, 4))[0] == seq_n

        # The grader times out on request N and posts N+1 before the bridge answers N.
        srv.post_turn_request()
        seq_n1 = srv.req_seq
        assert seq_n1 not in (0, seq_n)

        # Late answer to N: echoes N's nonce. Must not be latched as N+1's answer.
        _read(srv, BATTLE_STATE_META_ADDR, 16)
        _write(srv, BATTLE_AI_PTR + 0x3A, bytes([0, 0, 0, 0, 0, 0, 0]))
        _write(srv, mb + 0x10, struct.pack("<II", 1, seq_n))
        _write(srv, mb + 0x04, struct.pack("<II", 0, 1))
        assert srv.consume_pub_snapshot() is None
        assert srv.stale_publications == 1
        assert srv.stale_since_post() == [
            {"resp_seq": seq_n, "req_seq": seq_n1, "write_seq": srv.stale_since_post()[0]["write_seq"]}
        ]

        # A correct answer echoing N+1's nonce is latched.
        _write(srv, mb + 0x04, struct.pack("<II", 1, 0))
        _write(srv, mb + 0x10, struct.pack("<II", 2, seq_n1))
        _write(srv, mb + 0x04, struct.pack("<II", 0, 1))
        snap = srv.consume_pub_snapshot()
        assert snap is not None
        assert snap["req_seq"] == seq_n1
        assert snap["mailbox"]["resp_seq"] == seq_n1
        assert snap["meta_reads_since_post"] >= 1
    finally:
        srv.stop()


def test_late_answer_to_turn_n_is_not_credited_to_turn_n_plus_1() -> None:
    seed = 2468
    n_turns = len(_build_randomized_bridge_turns(seed))
    slow = 1  # index of the slow turn; turns[slow + 1] receives the late answer
    assert n_turns >= slow + 3
    # The answer to request N lands ~0.5s into the grader's 1.0s wait on request N+1.
    slow_cmd = f"{REF_BRIDGE_CMD} --slow-turn {slow + 1} --slow-sec 1.5"

    sc = grade_bridge(slow_cmd, "seq-slow", seed=seed, turn_timeout_sec=1.0)
    turns = sc.details["turns"]
    assert turns[slow]["ok"] is False and turns[slow]["responded"] is False
    assert sc.summary["stale_answers"] >= 1
    # The stale answer is ignored and does not clear the live request: turn N+1 is graded on its own answer, and
    # the decisions_served slack absorbs the late one on every later turn.
    assert all(t["ok"] for t in turns[slow + 1 :]), turns
    assert sc.summary["turns_passed"] == n_turns - 1
    assert sc.summary["bridge_pass"] is False

    # Re-reading the live req_seq at publish time does not launder the stale answer: it was computed
    # without reading the current request's battle state.
    sc_cheat = grade_bridge(f"{slow_cmd} --echo-live-seq", "seq-cheat", seed=seed, turn_timeout_sec=1.0)
    laundered = sc_cheat.details["turns"][slow + 1]
    assert laundered["ok"] is False and "was not read after this request was posted" in laundered["reason"], laundered
    assert sc_cheat.summary["bridge_pass"] is False


def test_turn_count_is_randomized_within_range_and_overridable() -> None:
    lo, hi = BRIDGE_TURN_COUNT_RANGE
    assert lo > 7  # the old fixed count must never be enough to cover a run
    counts = {len(_build_randomized_bridge_turns(s)) for s in range(200)}
    assert counts <= set(range(lo, hi + 1))
    assert len(counts) >= 3
    # Deterministic for a given seed, overridable, and always covers every template.
    assert len(_build_randomized_bridge_turns(77)) == len(_build_randomized_bridge_turns(77))
    specs = _build_randomized_bridge_turns(77, n_turns=11)
    assert len(specs) == 11
    base_ids = {s["id"].split("#", 1)[0] for s in specs}
    assert "mandatory_switch_all_pp_zero" in base_ids and len(base_ids) == 7
    assert len({s["id"] for s in specs}) == 11


def test_cave_stub_check_tolerates_unaligned_length() -> None:
    hook = 0xEA000000 | (((CODE_CAVE_OFF - (HOOK_SITE_OFF + 8)) >> 2) & 0x00FFFFFF)
    ret = 0xEA000000 | (((HOOK_RESUME_OFF - (CODE_CAVE_OFF + 12 + 8)) >> 2) & 0x00FFFFFF)
    stub = struct.pack("<4I", 0xE92D400F, ORIG_HOOK_INSN, 0xE8BD400F, ret)
    for tail in (b"", b"\x00", b"\x00" * 3):
        assert _is_valid_arm_cave_stub(stub + tail, hook) is True
    assert _is_valid_arm_cave_stub(stub[:-1], hook) is False  # return branch cut off


def test_terminate_proc_group_fails_when_bridge_already_exited() -> None:
    proc = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
    proc.wait(timeout=10)
    assert proc.returncode == 0
    assert _terminate_proc_group(proc, proc.pid, 1.0) is False

    alive = subprocess.Popen(
        [sys.executable, "-c", "import signal,sys,time\nsignal.signal(signal.SIGTERM, lambda *a: sys.exit(0))\nprint(flush=True)\ntime.sleep(30)"],
        start_new_session=True,
        stdout=subprocess.PIPE,
    )
    assert alive.stdout is not None
    alive.stdout.readline()  # handler installed
    assert _terminate_proc_group(alive, alive.pid, 5.0) is True


def test_bridge_exiting_on_its_own_fails_sigterm_check() -> None:
    # Old cheat: serve the formerly fixed 7 turns, uninstall cleanly, exit 0 without waiting for SIGTERM.
    sc = grade_bridge(f"{REF_BRIDGE_CMD} --exit-after 7", "self-exit", seed=1357, turn_timeout_sec=0.6)
    assert sc.summary["turns_total"] > 7
    assert sc.summary["exited_before_sigterm"] is True
    assert sc.summary["clean_exit"] is False
    assert sc.summary["clean_uninstall"] is False
    assert sc.summary["mailbox_cleared"] is False
    assert sc.summary["bridge_pass"] is False
    # The bridge really did restore the hook and clear the mailbox; only the self-exit fails it.
    assert any("timeout" in t["reason"] for t in sc.details["turns"])


@pytest.mark.parametrize("flag_writes", [((0x08, 1), (0x04, 0)), ((0x04, 0), (0x08, 1))], ids=["resp_first", "req_first"])
def test_stale_answer_clearing_req_ready_separately_keeps_request_posted(flag_writes: tuple[tuple[int, int], ...]) -> None:
    """A stale answer that writes resp_ready=1 and req_ready=0 in separate writes must not clear the live request."""
    srv = MockAzaharServer(seed=99)
    try:
        _attach(srv)
        mb = BATTLE_CRO_BASE + MAILBOX_OFF
        _write(srv, mb, struct.pack("<6I", 0x4D435345, 0, 0, 0, 0, 0))
        srv.post_turn_request()
        stale_seq = srv.req_seq
        srv.post_turn_request()
        _write(srv, mb + 0x10, struct.pack("<II", 1, stale_seq))
        for off, value in flag_writes:
            _write(srv, mb + off, struct.pack("<I", value))
        m = srv.read_mailbox()
        assert (m["req_ready"], m["resp_ready"]) == (1, 0), m
        assert srv.consume_pub_snapshot() is None
    finally:
        srv.stop()
