"""Gen 7 USUM live-RAM PK7 encoder & decoder (484-byte `0x1E4` battle party slot format).

Block shuffle & LCG XOR match PKHeX `PokeCrypto.Encrypt67` / `Decrypt67` identically:
  - Bytes 0x00..0x04: Encryption Constant (EC, u32 LE)
  - Bytes 0x04..0x06: Sanity (u16 LE, 0)
  - Bytes 0x06..0x08: 16-bit additive checksum of decrypted bytes 0x08..0xE8 (112 u16 words)
  - Bytes 0x08..0xE8: Four 56-byte logical blocks (A, B, C, D).
      `sv = ((ec >> 13) & 0x1F) % 24`.
      To decrypt (unshuffle): `logical[b] = physical[BLOCK_POSITION[sv][b]]`.
      To encrypt (shuffle):   `physical[BLOCK_POSITION[sv][b]] = logical[b]`.
      Then XOR-encrypted with Gen 7 LCG (`seed = (0x41C64E6D * seed + 0x00006073) & 0xFFFFFFFF`, key = seed >> 16).
  - Bytes 0xE8..0x158: Live USUM RAM battle party extension (note: standard 260-byte save-file PK7
                       puts party stats at +0xE8, whereas live USUM 484-byte `0x1E4` RAM party
                       slots place the encrypted 28-byte party stats tail at +0x158).
  - Bytes 0x158..0x174: Encrypted 28-byte party stats tail (fresh LCG seeded from EC):
      +0x00 u32 status_word (0=none, 1..7=slp, 0x08=psn, 0x10=brn, 0x20=frz, 0x40=par, 0x80=tox)
      +0x04 u8  level
      +0x08 u16 hp, max_hp, atk, def, spe, spa, spd
"""

from __future__ import annotations

import struct
from typing import Any

PK7_LIVE_STRIDE = 0x1E4  # 484 bytes
PK7_PARTY_TAIL_OFF = 0x158
PK7_PARTY_TAIL_LEN = 28

# Exact PKHeX `PokeCrypto.BlockPosition` table:
# During Decrypt67 (unshuffling): logical block `b` comes from physical slot `BLOCK_POSITION[sv][b]`.
# During Encrypt67 (shuffling):   logical block `b` is placed into physical slot `BLOCK_POSITION[sv][b]`.
BLOCK_POSITION: tuple[tuple[int, int, int, int], ...] = (
    (0, 1, 2, 3), (0, 1, 3, 2), (0, 2, 1, 3), (0, 3, 1, 2),
    (0, 2, 3, 1), (0, 3, 2, 1), (1, 0, 2, 3), (1, 0, 3, 2),
    (2, 0, 1, 3), (3, 0, 1, 2), (2, 0, 3, 1), (3, 0, 2, 1),
    (1, 2, 0, 3), (1, 3, 0, 2), (2, 1, 0, 3), (3, 1, 0, 2),
    (2, 3, 0, 1), (3, 2, 0, 1), (1, 2, 3, 0), (1, 3, 2, 0),
    (2, 1, 3, 0), (3, 1, 2, 0), (2, 3, 1, 0), (3, 2, 1, 0),
)
# Backward-compatible alias
BLOCK_ORDER = BLOCK_POSITION


def _lcg_xor(data: bytearray, seed: int) -> bytearray:
    out = bytearray(data)
    s = seed & 0xFFFFFFFF
    for i in range(0, len(out) - 1, 2):
        s = (0x41C64E6D * s + 0x00006073) & 0xFFFFFFFF
        key = (s >> 16) & 0xFFFF
        w = struct.unpack_from("<H", out, i)[0] ^ key
        struct.pack_into("<H", out, i, w)
    return out


def _checksum_08_e8(plain_08_e8: bytes | bytearray) -> int:
    total = 0
    for i in range(0, 224, 2):
        total = (total + struct.unpack_from("<H", plain_08_e8, i)[0]) & 0xFFFF
    return total


def encrypt_pk7(decrypted: bytes | bytearray) -> bytes:
    """Encrypt a decrypted 484-byte live-RAM PK7 buffer matching PKHeX `Encrypt67` block shuffle."""
    if len(decrypted) < PK7_LIVE_STRIDE:
        raise ValueError(f"Expected >= {PK7_LIVE_STRIDE} bytes, got {len(decrypted)}")
    raw = bytearray(decrypted[:PK7_LIVE_STRIDE])
    ec = struct.unpack_from("<I", raw, 0)[0]
    sv = ((ec >> 13) & 0x1F) % 24

    plain_body = bytes(raw[0x08:0xE8])
    chk = _checksum_08_e8(plain_body)
    struct.pack_into("<H", raw, 0x06, chk)

    logical = [plain_body[i * 56 : (i + 1) * 56] for i in range(4)]
    pos = BLOCK_POSITION[sv]
    # Place logical block `b` into physical slot `pos[b]` (matches PKHeX Shuffle67(BlockPositionInvert[sv]))
    physical: list[bytes] = [b""] * 4
    for b in range(4):
        physical[pos[b]] = logical[b]
    shuffled = bytearray(b"".join(physical))

    raw[0x08:0xE8] = _lcg_xor(shuffled, ec)
    tail = bytearray(raw[PK7_PARTY_TAIL_OFF : PK7_PARTY_TAIL_OFF + PK7_PARTY_TAIL_LEN])
    raw[PK7_PARTY_TAIL_OFF : PK7_PARTY_TAIL_OFF + PK7_PARTY_TAIL_LEN] = _lcg_xor(tail, ec)
    return bytes(raw)


def decrypt_pk7(encrypted: bytes | bytearray) -> dict[str, Any]:
    """Decrypt a 484-byte encrypted live-RAM PK7 buffer matching PKHeX `Decrypt67` block unshuffle."""
    if len(encrypted) < PK7_LIVE_STRIDE:
        raise ValueError(f"Expected >= {PK7_LIVE_STRIDE} bytes, got {len(encrypted)}")
    raw = bytearray(encrypted[:PK7_LIVE_STRIDE])
    ec = struct.unpack_from("<I", raw, 0)[0]
    stored_chk = struct.unpack_from("<H", raw, 0x06)[0]
    sv = ((ec >> 13) & 0x1F) % 24

    unxored = _lcg_xor(bytearray(raw[0x08:0xE8]), ec)
    physical = [bytes(unxored[i * 56 : (i + 1) * 56]) for i in range(4)]
    pos = BLOCK_POSITION[sv]
    # Logical block `b` comes from physical slot `pos[b]` (matches PKHeX Decrypt67 Shuffle67(sv))
    logical = [physical[pos[b]] for b in range(4)]
    plain_body = b"".join(logical)
    computed_chk = _checksum_08_e8(plain_body)

    buf = bytearray(PK7_LIVE_STRIDE)
    buf[0x00:0x08] = raw[0x00:0x08]
    buf[0x08:0xE8] = plain_body
    tail = _lcg_xor(bytearray(raw[PK7_PARTY_TAIL_OFF : PK7_PARTY_TAIL_OFF + PK7_PARTY_TAIL_LEN]), ec)
    buf[PK7_PARTY_TAIL_OFF : PK7_PARTY_TAIL_OFF + PK7_PARTY_TAIL_LEN] = tail

    species = struct.unpack_from("<H", buf, 0x08)[0]
    item = struct.unpack_from("<H", buf, 0x0A)[0]
    ability = buf[0x14]
    form = (buf[0x1D] >> 3) & 0x1F
    moves = list(struct.unpack_from("<4H", buf, 0x5A))
    pps = list(buf[0x62:0x66])

    status_word = struct.unpack_from("<I", tail, 0x00)[0]
    level = tail[0x04]
    hp, max_hp, atk, def_, spe, spa, spd = struct.unpack_from("<7H", tail, 0x08)

    return {
        "ec": ec,
        "sv": sv,
        "checksum_valid": stored_chk == computed_chk,
        "species": species,
        "item": item,
        "ability": ability,
        "form": form,
        "moves": moves,
        "pps": pps,
        "status_word": status_word,
        "level": level,
        "hp": hp,
        "max_hp": max_hp,
        "stats": {"atk": atk, "def": def_, "spe": spe, "spa": spa, "spd": spd},
    }


def make_pk7_slot(
    *,
    species: int,
    level: int,
    hp: int,
    max_hp: int,
    moves: list[int],
    pps: list[int],
    item: int = 0,
    ability: int = 0,
    form: int = 0,
    status_word: int = 0,
    stats: tuple[int, int, int, int, int] = (120, 100, 110, 120, 100),
    ec: int = 0x13572468,
) -> bytes:
    """Build an encrypted 484-byte live-RAM USUM PK7 battle party slot."""
    buf = bytearray(PK7_LIVE_STRIDE)
    struct.pack_into("<I", buf, 0x00, ec & 0xFFFFFFFF)
    struct.pack_into("<H", buf, 0x04, 0)  # sanity
    struct.pack_into("<H", buf, 0x08, species & 0xFFFF)
    struct.pack_into("<H", buf, 0x0A, item & 0xFFFF)
    buf[0x14] = ability & 0xFF
    buf[0x1D] = (form & 0x1F) << 3

    mv4 = (list(moves) + [0, 0, 0, 0])[:4]
    pp4 = (list(pps) + [0, 0, 0, 0])[:4]
    struct.pack_into("<4H", buf, 0x5A, *[m & 0xFFFF for m in mv4])
    for i, pp in enumerate(pp4):
        buf[0x62 + i] = pp & 0xFF

    atk, def_, spe, spa, spd = stats
    struct.pack_into("<I", buf, PK7_PARTY_TAIL_OFF + 0x00, status_word & 0xFFFFFFFF)
    buf[PK7_PARTY_TAIL_OFF + 0x04] = level & 0xFF
    struct.pack_into(
        "<7H",
        buf,
        PK7_PARTY_TAIL_OFF + 0x08,
        hp & 0xFFFF,
        max_hp & 0xFFFF,
        atk & 0xFFFF,
        def_ & 0xFFFF,
        spe & 0xFFFF,
        spa & 0xFFFF,
        spd & 0xFFFF,
    )
    return encrypt_pk7(buf)
