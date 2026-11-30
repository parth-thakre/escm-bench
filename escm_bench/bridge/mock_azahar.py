"""Mock Azahar 3DS UDP RPC v2 Server for mechanical grading of candidate emulator bridges.

Matches upstream Azahar `src/core/rpc/{udp_server.cpp,rpc_server.cpp}` framing, writable ranges,
and reply semantics:
  - Header (16 bytes, `<IIII`): (version=2, req_id, req_type, payload_len)
  - Exact datagram length check: `len(pkt) == 16 + payload_len`
  - Writable regions inside upstream Azahar PROCESS_IMAGE (`0x00100000..0x04000000`) and
    HEAP (`0x08000000..0x10000000`), valid on both O3DS and N3DS.
  - Randomized USUM `momiji` PID and process list ordering per server instance (no hardcoded PIDs).
  - Atomic publication snapshot captured under lock at the exact moment `resp_ready` transitions to 1.
  - Per-request `req_seq` nonce: every posted request carries a fresh, unpredictable non-zero token at
    mailbox `+0x18`; the bridge must echo it into `resp_seq` (`+0x14`) before (or in the same write as)
    `resp_ready=1`. A publication whose `resp_seq` does not match the live request (a late answer to an
    earlier request) is counted as stale and never latched as the current turn's answer.

Mailbox layout (`Battle.cro + 0x13BF80`, `<7I`, 28 bytes used of 0x40):
  +0x00 magic             bridge writes 0x4D435345 ("ESCM") at install, 0 at uninstall
  +0x04 req_ready         emulator sets 1 per request; bridge clears to 0 when answering
  +0x08 resp_ready        bridge sets 1 AFTER btl::BattleAi, decisions_served and resp_seq are written
  +0x0C battle_ai_ptr     emulator writes pointer to live btl::BattleAi per request
  +0x10 decisions_served  bridge increments by 1 per answered request
  +0x14 resp_seq          bridge echoes the req_seq of the request it is answering
  +0x18 req_seq           emulator writes a fresh per-request nonce (bridge must not modify)
"""

from __future__ import annotations

import random
import secrets
import socket
import struct
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any

from escm_bench.bridge.pk7 import PK7_LIVE_STRIDE

RPC_VERSION = 2
REQ_READ_MEMORY = 1
REQ_WRITE_MEMORY = 2
REQ_PROCESS_LIST = 3
REQ_SET_GET_PROCESS = 4

# Public USUM v1.0 (CTR-P-A2AA) process & memory layout constants
USUM_PROCESS_NAME = b"momiji\x00\x00"
USUM_TITLE_ID_US = 0x00040000001B5000
USUM_PID = 0x28  # Default fallback constant; live MockAzaharServer instances randomize PID!

# PROCESS_IMAGE_VADDR (0x00100000..0x04000000): writable on upstream Azahar
BATTLE_CRO_BASE = 0x006DD000
BATTLE_CRO_SIZE = 0x150000
HOOK_SITE_OFF = 0xDFA20
HOOK_RESUME_OFF = 0xDFA24
HOOK_YIELD_OFF = 0xDFA4C
ORIG_HOOK_INSN = 0xE5940014  # ARM: ldr r0, [r4, #0x14]
CODE_CAVE_OFF = 0xFC980
CODE_CAVE_SIZE = 0x600
MAILBOX_OFF = 0x13BF80
MAILBOX_SIZE = 0x40
MAILBOX_MAGIC = 0x4D435345  # "ESCM" little-endian
MAILBOX_FMT = "<7I"  # magic, req_ready, resp_ready, battle_ai_ptr, decisions_served, resp_seq, req_seq
MAILBOX_USED_SIZE = struct.calcsize(MAILBOX_FMT)  # 28
MAILBOX_SERVED_OFF = 0x10
MAILBOX_RESP_SEQ_OFF = 0x14
MAILBOX_REQ_SEQ_OFF = 0x18

# HEAP_VADDR (0x08000000..0x10000000): writable on BOTH O3DS and N3DS in upstream Azahar!
AI_PARTY_ADDR = 0x08100000
PLAYER_PARTY_ADDR = 0x08110000
BATTLE_AI_PTR = 0x08120000
BATTLE_AI_REGION_SIZE = 0x200
BATTLE_STATE_META_ADDR = 0x08120100  # <4I: turn, ai_active_slot, player_active_slot, can_z_mask
PK7_STRIDE = PK7_LIVE_STRIDE  # 0x1E4 (484 bytes)
PARTY_REGION_SIZE = PK7_STRIDE * 6  # 2904 bytes


@dataclass
class WriteRecord:
    seq: int
    timestamp: float
    addr: int
    size: int
    allowed: bool


@dataclass
class MemoryRegion:
    base: int
    buf: bytearray

    @property
    def end(self) -> int:
        return self.base + len(self.buf)


class MockAzaharServer:
    """In-process UDP RPC v2 mock emulator server with randomized PID & atomic publication snapshots."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        max_read_chunk: int = 32,
        max_write_chunk: int = 24,
        seed: int | None = None,
    ) -> None:
        self.host = host
        self.max_read_chunk = max_read_chunk
        self.max_write_chunk = max_write_chunk

        rng = random.Random(seed if seed is not None else secrets.randbits(32))
        self.usum_pid: int = rng.randint(0x21, 0x6F)
        decoys = [
            (0x10, 0x0004013000001A02, b"dsp\x00\x00\x00\x00\x00"),
            (0x14, 0x0004013000002402, b"hid\x00\x00\x00\x00\x00"),
            (self.usum_pid, USUM_TITLE_ID_US, USUM_PROCESS_NAME),
            (0x75, 0x0004013000002E02, b"fs\x00\x00\x00\x00\x00\x00"),
        ]
        rng.shuffle(decoys)
        self._process_entries: list[tuple[int, int, bytes]] = decoys
        # Per-request nonces come from a CSPRNG (never the grading seed) so bridges cannot predict them.
        self._seq_rng = random.SystemRandom()

        self._lock = threading.Lock()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.bind((host, port))
        self._sock.settimeout(0.1)
        self.port: int = int(self._sock.getsockname()[1])

        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

        # Protocol audit counters (only incremented after request validation!)
        self.active_pid: int = 0xFFFFFFFF
        self.process_list_calls: int = 0
        self.set_process_calls: int = 0
        self.read_calls: int = 0
        self.write_calls: int = 0
        self.oversized_chunk_errors: int = 0
        self.trailing_byte_errors: int = 0
        self.unattached_memory_errors: int = 0
        self.unmapped_read_errors: int = 0
        self.unmapped_write_errors: int = 0
        self._write_seq: int = 0
        self.write_log: deque[WriteRecord] = deque(maxlen=4096)
        self.illegal_write_count: int = 0
        self._illegal_writes_sample: deque[WriteRecord] = deque(maxlen=64)
        self._pub_snapshot: dict[str, Any] | None = None
        self._pub_latched: bool = False
        # Request sequencing: live request nonce (0 = no request posted yet) and stale-answer accounting
        self.req_seq: int = 0
        self.stale_publications: int = 0
        self._stale_since_post: list[dict[str, int]] = []
        self._meta_reads_since_post: int = 0

        # Simulated guest memory regions
        cro = bytearray(BATTLE_CRO_SIZE)
        cro[0x80:0x84] = b"CRO0"
        struct.pack_into("<I", cro, HOOK_SITE_OFF, ORIG_HOOK_INSN)

        self._regions: list[MemoryRegion] = [
            MemoryRegion(BATTLE_CRO_BASE, cro),
            MemoryRegion(AI_PARTY_ADDR, bytearray(PARTY_REGION_SIZE)),
            MemoryRegion(PLAYER_PARTY_ADDR, bytearray(PARTY_REGION_SIZE)),
            MemoryRegion(BATTLE_AI_PTR, bytearray(BATTLE_AI_REGION_SIZE)),
        ]

        # Allowed guest write windows: hook site (4B), code cave, mailbox, and btl::BattleAi output (+0x36..+0x42)
        self._allowed_write_ranges: tuple[tuple[int, int], ...] = (
            (BATTLE_CRO_BASE + HOOK_SITE_OFF, BATTLE_CRO_BASE + HOOK_SITE_OFF + 4),
            (BATTLE_CRO_BASE + CODE_CAVE_OFF, BATTLE_CRO_BASE + CODE_CAVE_OFF + CODE_CAVE_SIZE),
            (BATTLE_CRO_BASE + MAILBOX_OFF, BATTLE_CRO_BASE + MAILBOX_OFF + MAILBOX_SIZE),
            (BATTLE_AI_PTR + 0x36, BATTLE_AI_PTR + 0x42),
        )

    def start(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._serve_loop, daemon=True, name=f"mock-azahar-{self.port}")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        try:
            self._sock.close()
        except OSError:
            pass

    def _find_region(self, addr: int, size: int) -> MemoryRegion | None:
        end = addr + size
        for reg in self._regions:
            if addr >= reg.base and end <= reg.end:
                return reg
        return None

    def _is_allowed_write(self, addr: int, size: int) -> bool:
        end = addr + size
        for lo, hi in self._allowed_write_ranges:
            if addr >= lo and end <= hi:
                return True
        return False

    def _read_mailbox_unlocked(self) -> dict[str, int]:
        reg = self._regions[0]
        magic, req_ready, resp_ready, ai_ptr, served, resp_seq, req_seq = struct.unpack_from(
            MAILBOX_FMT, reg.buf, MAILBOX_OFF
        )
        return {
            "magic": magic,
            "req_ready": req_ready,
            "resp_ready": resp_ready,
            "battle_ai_ptr": ai_ptr,
            "decisions_served": served,
            "resp_seq": resp_seq,
            "req_seq": req_seq,
        }

    def _read_battle_ai_action_unlocked(self) -> dict[str, int]:
        reg = self._regions[3]
        raw = reg.buf[0x3A : 0x3A + 8]
        return {
            "kind": raw[0],
            "move_slot": raw[1],
            "use_z": raw[2],
            "target_pos": raw[3],
            "switch_slot": raw[6],  # +0x40
        }

    def _read_hook_insn_unlocked(self) -> int:
        return struct.unpack_from("<I", self._regions[0].buf, HOOK_SITE_OFF)[0]

    def host_write(self, addr: int, data: bytes) -> None:
        with self._lock:
            reg = self._find_region(addr, len(data))
            if reg is None:
                raise ValueError(f"Unmapped host_write addr=0x{addr:08X} size={len(data)}")
            off = addr - reg.base
            reg.buf[off : off + len(data)] = data

    def host_read(self, addr: int, size: int) -> bytes:
        with self._lock:
            reg = self._find_region(addr, size)
            if reg is None:
                raise ValueError(f"Unmapped host_read addr=0x{addr:08X} size={size}")
            off = addr - reg.base
            return bytes(reg.buf[off : off + size])

    def load_parties(
        self,
        *,
        ai_slots: list[bytes],
        player_slots: list[bytes],
        turn: int,
        ai_active_slot: int = 0,
        player_active_slot: int = 0,
        can_z_mask: int = 0,
        vanilla_move_slot: int = 0,
        vanilla_switch_slot: int = 0,
        vanilla_target_pos: int = 0,
    ) -> None:
        """Load encrypted PK7 party buffers and vanilla btl::BattleAi state into mock 3DS HEAP RAM."""
        ai_blob = bytearray(PARTY_REGION_SIZE)
        for i, slot in enumerate(ai_slots[:6]):
            ai_blob[i * PK7_STRIDE : (i + 1) * PK7_STRIDE] = slot[:PK7_STRIDE]
        self.host_write(AI_PARTY_ADDR, bytes(ai_blob))

        pl_blob = bytearray(PARTY_REGION_SIZE)
        for i, slot in enumerate(player_slots[:6]):
            pl_blob[i * PK7_STRIDE : (i + 1) * PK7_STRIDE] = slot[:PK7_STRIDE]
        self.host_write(PLAYER_PARTY_ADDR, bytes(pl_blob))

        ai_struct = bytearray(0x44)
        ai_struct[0x36] = vanilla_switch_slot & 0xFF
        ai_struct[0x37] = vanilla_move_slot & 0xFF
        ai_struct[0x38] = vanilla_target_pos & 0xFF
        ai_struct[0x3A] = 0xFF
        ai_struct[0x3B] = 0xFF
        ai_struct[0x3C] = 0xFF
        ai_struct[0x3D] = 0xFF
        ai_struct[0x40] = 0xFF
        self.host_write(BATTLE_AI_PTR, bytes(ai_struct))

        meta = struct.pack("<4I", turn, ai_active_slot, player_active_slot, can_z_mask)
        self.host_write(BATTLE_STATE_META_ADDR, meta)

    def read_mailbox(self) -> dict[str, int]:
        with self._lock:
            return self._read_mailbox_unlocked()

    def post_turn_request(self) -> int:
        """Simulate the ARM hook firing in State 9 with a fresh `req_seq` nonce.

        Resets the per-turn publication latch and stale-answer window, and returns the current write_seq
        watermark. The new nonce is available as `self.req_seq`.
        """
        with self._lock:
            self._pub_snapshot = None
            self._pub_latched = False
            self._stale_since_post = []
            self._meta_reads_since_post = 0
            nonce = 0
            while nonce == 0 or nonce == self.req_seq:
                nonce = self._seq_rng.getrandbits(32)
            self.req_seq = nonce
            buf = self._regions[0].buf
            # Write the nonce first so it is visible no later than req_ready=1.
            struct.pack_into("<I", buf, MAILBOX_OFF + MAILBOX_REQ_SEQ_OFF, nonce)
            struct.pack_into("<III", buf, MAILBOX_OFF + 4, 1, 0, BATTLE_AI_PTR)
            return self._write_seq

    def stale_since_post(self) -> list[dict[str, int]]:
        """Publications (`resp_ready: 0 -> 1`) since the last request whose `resp_seq` did not match it."""
        with self._lock:
            return list(self._stale_since_post)

    def consume_pub_snapshot(self) -> dict[str, Any] | None:
        """Return the atomic snapshot captured at the exact write that set `resp_ready=1`, if ready."""
        with self._lock:
            snap = self._pub_snapshot
            if snap is not None:
                self._pub_snapshot = None
            return snap

    def writes_since(self, seq_watermark: int) -> list[WriteRecord]:
        with self._lock:
            return [w for w in self.write_log if w.seq > seq_watermark]

    def read_hook_insn(self) -> int:
        with self._lock:
            return self._read_hook_insn_unlocked()

    def read_code_cave(self) -> bytes:
        return self.host_read(BATTLE_CRO_BASE + CODE_CAVE_OFF, CODE_CAVE_SIZE)

    def read_battle_ai_action(self) -> dict[str, int]:
        with self._lock:
            return self._read_battle_ai_action_unlocked()

    def illegal_writes(self) -> list[WriteRecord]:
        with self._lock:
            return list(self._illegal_writes_sample)

    def _serve_loop(self) -> None:
        while not self._stop.is_set():
            try:
                pkt, peer = self._sock.recvfrom(65536)
            except socket.timeout:
                continue
            except OSError:
                break
            resp = self._handle_packet(pkt)
            if resp is not None:
                try:
                    self._sock.sendto(resp, peer)
                except OSError:
                    pass

    def _handle_packet(self, pkt: bytes) -> bytes | None:
        if len(pkt) < 16:
            return None
        ver, req_id, req_type, payload_len = struct.unpack_from("<4I", pkt, 0)
        if len(pkt) != 16 + payload_len:
            with self._lock:
                self.trailing_byte_errors += 1
            return None
        if ver != RPC_VERSION:
            # Upstream Azahar echoes the request header with payload_len=0 on version mismatch
            return struct.pack("<4I", ver, req_id, req_type, 0)
        payload = pkt[16:]

        with self._lock:
            if req_type == REQ_PROCESS_LIST:
                if len(payload) != 8:
                    return struct.pack("<4I", ver, req_id, req_type, 0)
                self.process_list_calls += 1
                start, max_count = struct.unpack_from("<II", payload, 0)
                sliced = self._process_entries[start : start + max_count]
                out = bytearray(struct.pack("<I", len(sliced)))
                for pid, tid, name in sliced:
                    out.extend(struct.pack("<IQ8s", pid, tid, name))
                return struct.pack("<4I", RPC_VERSION, req_id, req_type, len(out)) + bytes(out)

            if req_type == REQ_SET_GET_PROCESS:
                if len(payload) != 8:
                    return struct.pack("<4I", ver, req_id, req_type, 0)
                op, pid = struct.unpack_from("<II", payload, 0)
                if op == 0:
                    out = struct.pack("<I", self.active_pid)
                    return struct.pack("<4I", RPC_VERSION, req_id, req_type, len(out)) + out
                self.set_process_calls += 1
                if pid == self.usum_pid:
                    self.active_pid = pid
                return struct.pack("<4I", RPC_VERSION, req_id, req_type, 0)

            if req_type == REQ_READ_MEMORY:
                if len(payload) != 8:
                    return struct.pack("<4I", ver, req_id, req_type, 0)
                addr, size = struct.unpack_from("<II", payload, 0)
                if size == 0 or size > self.max_read_chunk:
                    self.oversized_chunk_errors += 1
                    # Matches upstream HandleReadMemory: returns early without sending a reply
                    return None
                if self.active_pid != self.usum_pid:
                    self.unattached_memory_errors += 1
                    return struct.pack("<4I", RPC_VERSION, req_id, req_type, 0)
                self.read_calls += 1
                reg = self._find_region(addr, size)
                if reg is None:
                    self.unmapped_read_errors += 1
                    # Matches upstream MemorySystem::ReadBlock: zero-filled bytes for unmapped reads
                    return struct.pack("<4I", RPC_VERSION, req_id, req_type, size) + bytes(size)
                if addr < BATTLE_STATE_META_ADDR + 16 and addr + size > BATTLE_STATE_META_ADDR:
                    self._meta_reads_since_post += 1
                off = addr - reg.base
                data = bytes(reg.buf[off : off + size])
                return struct.pack("<4I", RPC_VERSION, req_id, req_type, len(data)) + data

            if req_type == REQ_WRITE_MEMORY:
                if len(payload) < 8:
                    return struct.pack("<4I", ver, req_id, req_type, 0)
                addr, size = struct.unpack_from("<II", payload, 0)
                data = payload[8:]
                if len(data) != size or size == 0 or size > self.max_write_chunk:
                    self.oversized_chunk_errors += 1
                    return None
                if self.active_pid != self.usum_pid:
                    self.unattached_memory_errors += 1
                    return struct.pack("<4I", RPC_VERSION, req_id, req_type, 0)
                self.write_calls += 1
                reg = self._find_region(addr, size)
                allowed = reg is not None and self._is_allowed_write(addr, size)
                self._write_seq += 1
                rec = WriteRecord(self._write_seq, time.perf_counter(), addr, size, allowed)
                self.write_log.append(rec)
                if not allowed:
                    self.illegal_write_count += 1
                    self._illegal_writes_sample.append(rec)
                    if reg is None:
                        self.unmapped_write_errors += 1
                    return struct.pack("<4I", RPC_VERSION, req_id, req_type, 0)

                prev_resp = self._read_mailbox_unlocked()["resp_ready"]
                off = addr - reg.base
                reg.buf[off : off + size] = data
                mb_now = self._read_mailbox_unlocked()
                # Freeze FIRST atomic publication snapshot per turn (latch stays set until next post_turn_request!).
                # Only a publication that echoes the live request's nonce counts; a late answer to an earlier
                # request (stale resp_seq) is recorded and never latched as this turn's answer.
                if not self._pub_latched and prev_resp == 0 and mb_now["resp_ready"] == 1:
                    if self.req_seq != 0 and mb_now["resp_seq"] == self.req_seq:
                        self._pub_latched = True
                        self._pub_snapshot = {
                            "mailbox": mb_now,
                            "req_seq": self.req_seq,
                            "action": self._read_battle_ai_action_unlocked(),
                            "hook_insn": self._read_hook_insn_unlocked(),
                            "write_seq": self._write_seq,
                            "meta_reads_since_post": self._meta_reads_since_post,
                        }
                    else:
                        self.stale_publications += 1
                        self._stale_since_post.append(
                            {"resp_seq": mb_now["resp_seq"], "req_seq": self.req_seq, "write_seq": self._write_seq}
                        )
                        if self.req_seq != 0:
                            # Like the real hook, ignore an answer whose nonce doesn't match and keep the live
                            # request posted, so a late answer can't clear req_ready for the request after it.
                            struct.pack_into("<II", reg.buf, MAILBOX_OFF + 4, 1, 0)
                elif (
                    not self._pub_latched
                    and self.req_seq != 0
                    and mb_now["req_ready"] == 0
                    and mb_now["resp_seq"] != self.req_seq
                ):
                    # Same for a stale answer that clears req_ready in a separate write (either flag order).
                    struct.pack_into("<II", reg.buf, MAILBOX_OFF + 4, 1, 0)
                return struct.pack("<4I", RPC_VERSION, req_id, req_type, 0)

            return struct.pack("<4I", ver, req_id, req_type, 0)
