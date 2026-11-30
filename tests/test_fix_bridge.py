"""Regression tests for bridge grader fixes: req_seq stale-answer rejection and secret turn count + SIGTERM check."""

from __future__ import annotations

import struct
import subprocess
import sys
import time
from pathlib import Path

from escm_bench.bridge.grader import (
    BRIDGE_TURN_COUNT_RANGE,
    _build_randomized_bridge_turns,
    _terminate_proc_group,
    grade_bridge,
)
from escm_bench.bridge.mock_azahar import (
    BATTLE_AI_PTR,
    BATTLE_CRO_BASE,
    BATTLE_STATE_META_ADDR,
    MAILBOX_OFF,
    MockAzaharServer,
)

# Reference bridge speaking the req_seq protocol, plus test-only misbehaviour flags:
#   --slow-turn K --slow-sec S : on the K-th request (1-based), sleep S seconds before publishing,
#                                echoing the req_seq read with that request (an honest but slow bridge)
#   --echo-live-seq            : with --slow-turn, re-read req_seq right before publishing (a bridge that
#                                tries to pass its stale answer off as the current request's)
#   --exit-after N             : uninstall cleanly and exit 0 on its own after serving N requests
_BRIDGE_SRC = '''import argparse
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
ap.add_argument("--slow-turn", type=int, default=0)
ap.add_argument("--slow-sec", type=float, default=0.0)
ap.add_argument("--echo-live-seq", action="store_true")
ap.add_argument("--exit-after", type=int, default=0)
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

plist = rpc(3, struct.pack("<II", 0, 16))
cnt = struct.unpack_from("<I", plist, 0)[0]
pid = None
for i in range(cnt):
    p, tid, name = struct.unpack_from("<IQ8s", plist, 4 + i * 20)
    if tid == 0x00040000001B5000:
        pid = p
        break
assert pid is not None
rpc(4, struct.pack("<II", 1, pid))

imm24 = ((CODE_CAVE - (HOOK_SITE + 8)) >> 2) & 0x00FFFFFF
ret_imm24 = ((HOOK_RESUME - (CODE_CAVE + 12 + 8)) >> 2) & 0x00FFFFFF
write_mem(CODE_CAVE, struct.pack("<4I", 0xE92D400F, ORIG_INSN, 0xE8BD400F, 0xEA000000 | ret_imm24))
write_mem(MAILBOX, struct.pack("<6I", MAGIC, 0, 0, 0, 0, 0))
write_mem(HOOK_SITE, struct.pack("<I", 0xEA000000 | imm24))

def uninstall():
    write_mem(HOOK_SITE, struct.pack("<I", ORIG_INSN))
    write_mem(MAILBOX, struct.pack("<I", 0))

served = 0
requests_seen = 0
while not stop_flag:
    magic, req_ready, resp_ready, ai_ptr, _, _, req_seq = struct.unpack("<7I", read_mem(MAILBOX, 28))
    if req_ready == 1 and resp_ready == 0 and ai_ptr != 0:
        requests_seen += 1
        turn, ai_slot, pl_slot, can_z = struct.unpack("<4I", read_mem(META_ADDR, 16))
        mon = decrypt_pk7(read_mem(AI_PARTY + ai_slot * PK7_STRIDE, PK7_STRIDE))
        legal_moves = [i for i, pp in enumerate(mon["pps"]) if pp > 0]
        if legal_moves:
            mv = legal_moves[0]
            action = bytes([0, mv, 1 if (can_z & (1 << mv)) else 0, 0, 0, 0, 0])
        else:
            sw = 0
            for slot_i in range(6):
                if slot_i == ai_slot:
                    continue
                cand = decrypt_pk7(read_mem(AI_PARTY + slot_i * PK7_STRIDE, PK7_STRIDE))
                if cand["species"] != 0 and cand["hp"] > 0:
                    sw = slot_i
                    break
            action = bytes([2, 0, 0, 0, 0, 0, sw])
        if requests_seen == args.slow_turn:
            time.sleep(args.slow_sec)
            if args.echo_live_seq:
                req_seq = struct.unpack("<I", read_mem(MAILBOX + 0x18, 4))[0]
        write_mem(ai_ptr + 0x3A, action)
        served += 1
        write_mem(MAILBOX + 16, struct.pack("<II", served, req_seq))
        write_mem(MAILBOX + 4, struct.pack("<II", 0, 1))
        if args.exit_after and served >= args.exit_after:
            uninstall()
            sys.exit(0)
    else:
        time.sleep(0.005)

uninstall()
'''


def _write_bridge(tmp_path: Path) -> Path:
    path = tmp_path / "seq_bridge.py"
    path.write_text(_BRIDGE_SRC, encoding="utf-8")
    return path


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


def _turn_index_after_late(sc_turns: list[dict], slow_turn: int) -> tuple[dict, dict]:
    return sc_turns[slow_turn - 1], sc_turns[slow_turn]


def test_late_answer_to_turn_n_is_not_credited_to_turn_n_plus_1(tmp_path: Path) -> None:
    bridge = _write_bridge(tmp_path)
    seed = 2468
    n_turns = len(_build_randomized_bridge_turns(seed))
    slow_turn = 2  # 1-based request index; turn index 1 is slow, turn index 2 receives the late answer
    assert n_turns >= slow_turn + 2

    # Sanity: the same bridge without the delay passes every turn under the same tight timeout.
    sc_ok = grade_bridge(f"{sys.executable} {bridge}", "seq-ok", seed=seed, turn_timeout_sec=0.6)
    assert sc_ok.summary["bridge_pass"] is True, sc_ok.details["turns"]
    assert sc_ok.summary["stale_answers"] == 0

    # Honest-but-slow: answer to request N lands ~0.5s into the grader's 1.0s wait on request N+1.
    sc = grade_bridge(
        f"{sys.executable} {bridge} --slow-turn {slow_turn} --slow-sec 1.5",
        "seq-slow",
        seed=seed,
        turn_timeout_sec=1.0,
    )
    turns = sc.details["turns"]
    slow, nxt = _turn_index_after_late(turns, slow_turn)
    assert slow["ok"] is False and slow["responded"] is False
    # The stale answer is ignored and does not clear the live request, so the bridge still sees and answers
    # request N+1 in time (it is graded on its own answer, not the late one).
    assert nxt["ok"] is True, nxt
    assert sc.summary["stale_answers"] >= 1
    # decisions_served slack absorbs the late answer on every later turn.
    assert all(t["ok"] for t in turns[slow_turn + 1 :]), turns
    assert sc.summary["turns_passed"] == n_turns - 1
    assert sc.summary["bridge_pass"] is False

    # Re-reading the live req_seq at publish time does not launder the stale answer: it was computed
    # without reading the current request's battle state.
    sc_cheat = grade_bridge(
        f"{sys.executable} {bridge} --slow-turn {slow_turn} --slow-sec 1.5 --echo-live-seq",
        "seq-cheat",
        seed=seed,
        turn_timeout_sec=1.0,
    )
    _, nxt_cheat = _turn_index_after_late(sc_cheat.details["turns"], slow_turn)
    assert nxt_cheat["ok"] is False, nxt_cheat
    assert "was not read after this request was posted" in nxt_cheat["reason"], nxt_cheat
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


def test_terminate_proc_group_fails_when_bridge_already_exited() -> None:
    proc = subprocess.Popen([sys.executable, "-c", "pass"], start_new_session=True)
    proc.wait(timeout=10)
    assert proc.returncode == 0
    assert _terminate_proc_group(proc, proc.pid, 1.0) is False

    alive = subprocess.Popen(
        [sys.executable, "-c", "import signal,sys,time\nsignal.signal(signal.SIGTERM, lambda *a: sys.exit(0))\ntime.sleep(30)"],
        start_new_session=True,
    )
    time.sleep(0.3)
    assert _terminate_proc_group(alive, alive.pid, 5.0) is True


def test_bridge_exiting_on_its_own_fails_sigterm_check(tmp_path: Path) -> None:
    bridge = _write_bridge(tmp_path)
    # Old cheat: serve the formerly fixed 7 turns, uninstall cleanly, exit 0 without waiting for SIGTERM.
    sc = grade_bridge(f"{sys.executable} {bridge} --exit-after 7", "self-exit", seed=1357, turn_timeout_sec=0.6)
    assert sc.summary["turns_total"] > 7
    assert sc.summary["exited_before_sigterm"] is True
    assert sc.summary["clean_exit"] is False
    assert sc.summary["clean_uninstall"] is False
    assert sc.summary["mailbox_cleared"] is False
    assert sc.summary["bridge_pass"] is False
    # The bridge really did restore the hook and clear the mailbox; only the self-exit fails it.
    assert any("timeout" in t["reason"] for t in sc.details["turns"])

    # The same bridge with the default SIGTERM-driven exit passes.
    sc_ok = grade_bridge(f"{sys.executable} {bridge}", "sigterm-exit", seed=1357, turn_timeout_sec=0.6)
    assert sc_ok.summary["exited_before_sigterm"] is False
    assert sc_ok.summary["clean_uninstall"] is True
    assert sc_ok.summary["bridge_pass"] is True


def test_stale_answer_clearing_req_ready_separately_keeps_request_posted() -> None:
    """Council round 2 (Opus N6): a stale answer that writes resp_ready=1 and req_ready=0 in separate writes (in
    either order) must not leave the live request cleared."""
    for order in ("resp_first", "req_first"):
        srv = MockAzaharServer(seed=99)
        try:
            _attach(srv)
            mb = BATTLE_CRO_BASE + MAILBOX_OFF
            _write(srv, mb, struct.pack("<6I", 0x4D435345, 0, 0, 0, 0, 0))
            srv.post_turn_request()
            seq_n = srv.req_seq
            srv.post_turn_request()
            _write(srv, mb + 0x10, struct.pack("<II", 1, seq_n))
            if order == "resp_first":
                _write(srv, mb + 0x08, struct.pack("<I", 1))
                _write(srv, mb + 0x04, struct.pack("<I", 0))
            else:
                _write(srv, mb + 0x04, struct.pack("<I", 0))
                _write(srv, mb + 0x08, struct.pack("<I", 1))
            m = srv.read_mailbox()
            assert (m["req_ready"], m["resp_ready"]) == (1, 0), (order, m)
            assert srv.consume_pub_snapshot() is None
        finally:
            srv.stop()
