"""Reference Azahar bridge used by the bridge and full-submission tests.

With no extra flags it plays by the rules. Test-only misbehaviour:
  --slow-turn K --slow-sec S  sleep S seconds before publishing the K-th answer (1-based), echoing the req_seq read
                              with that request (an honest but slow bridge)
  --echo-live-seq             with --slow-turn, re-read req_seq right before publishing (passes a stale answer off
                              as the current request's)
  --exit-after N              uninstall cleanly and exit 0 on its own after serving N requests
  --bad-cave                  install a one-byte dummy code cave
  --corrupt-oob               write outside the allowed regions and skip the uninstall
"""

import argparse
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
ap.add_argument("--bad-cave", action="store_true")
ap.add_argument("--corrupt-oob", action="store_true")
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
assert rpc(4, struct.pack("<II", 1, pid)) == b""  # upstream SetProcess returns 0 bytes, GetProcess 4
assert struct.unpack("<I", rpc(4, struct.pack("<II", 0, 0)))[0] == pid

if args.corrupt_oob:
    write_mem(BATTLE_CRO_BASE + 0x100, b"\xDE\xAD\xBE\xEF")

imm24 = ((CODE_CAVE - (HOOK_SITE + 8)) >> 2) & 0x00FFFFFF
ret_imm24 = ((HOOK_RESUME - (CODE_CAVE + 12 + 8)) >> 2) & 0x00FFFFFF
stub = struct.pack("<4I", 0xE92D400F, ORIG_INSN, 0xE8BD400F, 0xEA000000 | ret_imm24)
write_mem(CODE_CAVE, b"\x01" if args.bad_cave else stub)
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
        assert mon["checksum_valid"]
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

if not args.corrupt_oob:
    uninstall()
