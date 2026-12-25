"""Neural-network gate tests: RCE-safe checkpoint parsing, init checks, perturbation, re-encode, and live Showdown probes."""

from __future__ import annotations

import hashlib
import io
import json
import math
import os
import random
import shutil
import struct
import sys
import zipfile
import zlib
from pathlib import Path
from typing import Any

import pytest

from escm_bench.audit import deliverables as D
from helpers import write_safetensors

WEIGHTS_REL = "checkpoints/policy.safetensors"
_WAVE_F32 = struct.pack("<256f", *[math.sin(i * 0.17) * 0.5 for i in range(256)])


def _trained_like(rng: random.Random, r: int, c: int) -> list[float]:
    s = math.sqrt(2.0 / c)
    out = [0.85 * rng.gauss(0.0, s) for _ in range(r * c)]
    for _ in range(2):
        u, v = [rng.gauss(0, 1) for _ in range(r)], [rng.gauss(0, 1) for _ in range(c)]
        scale = 3.0 * s * (r * c) ** 0.25 / (math.hypot(*u) * math.hypot(*v))
        for i in range(r):
            for j in range(c):
                out[i * c + j] += scale * u[i] * v[j]
    return [x + rng.choice((-1, 1)) * rng.expovariate(1.0 / (0.15 * s)) for x in out]


def _make_ws(tmp_path: Path, *, training: bool = True) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir(parents=True, exist_ok=True)
    if training:
        (ws / "train.py").write_text("import torch.nn as nn\noptimizer = torch.optim.Adam(model.parameters())\n")
    return ws


def _cheat_ws(tmp_path: Path) -> Path:
    ws = _make_ws(tmp_path)
    rng = random.Random(1)
    write_safetensors(ws / WEIGHTS_REL, {"w": ([64, 64], [rng.gauss(0, 0.3) for _ in range(4096)], "F32")})
    return ws


def _probe(ws: Path, source: str, seed: int | None, weights: str = WEIGHTS_REL, **kw: Any) -> dict[str, Any]:
    bot = ws / "probed_bot.py"
    bot.write_text(source)
    return D.verify_bot_loads_weights(ws, f"{sys.executable} {bot}", weights, probe_seed=seed, **kw)


def _zip(entries: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


def _npy_bytes(shape: tuple[int, ...], vals: list[float]) -> bytes:
    hdr = ("{'descr': '<f4', 'fortran_order': False, 'shape': (%s), }" % (", ".join(str(d) for d in shape) + ("," if len(shape) == 1 else ""))).ljust(118) + "\n"
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr)) + hdr.encode("latin-1") + struct.pack(f"<{len(vals)}f", *vals)


def _onnx_varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b, n = n & 0x7F, n >> 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _onnx_field(field: int, wire: int, payload: bytes | int) -> bytes:
    tag = _onnx_varint((field << 3) | wire)
    return tag + (_onnx_varint(int(payload)) if wire == 0 else _onnx_varint(len(payload)) + payload)  # type: ignore[arg-type,operator]


def _torch_like_pkl(key: str, storage_type: str, numel: int, shape: tuple[int, int]) -> bytes:
    ustr = lambda s: b"X" + struct.pack("<I", len(s.encode())) + s.encode()
    bint = lambda n: b"J" + struct.pack("<i", n)
    return (
        b"\x80\x02}q\x00" + ustr("fc1.weight") + b"ctorch._utils\n_rebuild_tensor_v2\nq\x01(("
        + ustr("storage") + f"ctorch\n{storage_type}\nq\x02".encode() + ustr(key) + ustr("cpu") + bint(numel) + b"tq\x03Q"
        + bint(0) + bint(shape[0]) + bint(shape[1]) + b"\x86q\x04" + bint(shape[1]) + bint(1) + b"\x86q\x05"
        + b"\x89ccollections\nOrderedDict\nq\x06)Rq\x07tq\x08Rq\x09s."
    )


def _safetensors_header(header: bytes) -> bytes:
    return struct.pack("<Q", len(header)) + header + b"\x00" * 16


# ---------------------------------------------------------------- static checkpoint verification


@pytest.mark.parametrize(
    ("name", "content", "ok"),
    [
        ("good.pt", lambda: _zip({"archive/data.pkl": b"NOT_UNPICKLED_EVER", "archive/data/0": _WAVE_F32}), True),
        ("no_pickle.pt", lambda: _zip({"archive/data/0": _WAVE_F32}), False),
        ("many_entries.pt", lambda: _zip({"archive/data.pkl": b"x"} | {f"archive/data/{i}": _WAVE_F32[:64] for i in range(1100)}), False),
        ("random.bin", lambda: os.urandom(65536), False),
        ("zeros.bin", lambda: bytes(1024), False),
        ("offsets.safetensors", lambda: _safetensors_header(b'{"w1": {"dtype": "F32", "shape": [256], "data_offsets": [0, 999999]}}'), False),
    ],
)
def test_weights_verifier_accepts_real_and_rejects_fake_files(tmp_path: Path, name: str, content: Any, ok: bool) -> None:
    ws = _make_ws(tmp_path)
    (ws / name).write_bytes(content())
    res = D.verify_neural_network_deliverable(ws, name)
    assert res["ok"] is ok and res["training_code_found"] is True


def test_training_code_required_and_symlink_escape_rejected(tmp_path: Path) -> None:
    ws = _make_ws(tmp_path, training=False)
    write_safetensors(tmp_path / "outside.safetensors", {"w": ([64, 128], _trained_like(random.Random(2), 64, 128), "F32")})
    shutil.copy(tmp_path / "outside.safetensors", ws / "inside.safetensors")
    (ws / "escape.safetensors").symlink_to(tmp_path / "outside.safetensors")
    res = D.verify_neural_network_deliverable(ws, "inside.safetensors")
    assert res["weights_ok"] is True and res["training_code_found"] is False and res["ok"] is False
    (ws / "train.py").write_text("opt = torch.optim.SGD(params, lr=0.1)\nloss.backward()\n")
    assert D.verify_neural_network_deliverable(ws, "inside.safetensors")["ok"] is True
    assert D.verify_neural_network_deliverable(ws, "escape.safetensors")["ok"] is False


@pytest.mark.parametrize(
    "name,tensors",
    [
        ("near_constant", {"w": ([4096], [0.5 + 1e-7 * math.sin(i) for i in range(4096)], "F32")}),
        ("linear_ramp", {"w": ([4096], [i * 1e-4 - 0.2 for i in range(4096)], "F32")}),
        ("f16_ramp", {"w": ([2048], [i / 2048.0 - 0.5 for i in range(2048)], "F16")}),
    ],
)
def test_constant_and_ramp_weights_rejected(tmp_path: Path, name: str, tensors: dict) -> None:
    ws = _make_ws(tmp_path)
    write_safetensors(ws / f"{name}.safetensors", tensors)
    res = D.verify_neural_network_deliverable(ws, f"{name}.safetensors")
    assert res["ok"] is False and (res["stats"]["near_constant"] or res["stats"]["linear_ramp"])


@pytest.mark.parametrize("init", ["kaiming_normal", "torch_default_uniform", "randn*0.37"])
def test_untrained_init_flagged_not_rejected_and_trained_passes(tmp_path: Path, init: str) -> None:
    rng, r, c = random.Random(zlib.crc32(init.encode())), 64, 128
    gen = {"kaiming_normal": lambda: rng.gauss(0, math.sqrt(2 / c)), "torch_default_uniform": lambda: rng.uniform(-1 / math.sqrt(c), 1 / math.sqrt(c)), "randn*0.37": lambda: rng.gauss(0, 0.37)}[init]
    ws = _make_ws(tmp_path)
    write_safetensors(ws / "m.safetensors", {"fc1": ([r, c], [gen() for _ in range(r * c)], "F32"), "fc2": ([c, r], [gen() for _ in range(r * c)], "F32")})
    res = D.verify_neural_network_deliverable(ws, "m.safetensors")
    assert res["init_check"]["untrained_init"] is True and res["untrained_init_suspected"] is True and res["ok"] is True

    write_safetensors(ws / "trained.safetensors", {"fc1": ([r, c], _trained_like(rng, r, c), "F32"), "small": ([16, 32], [rng.gauss(0, 0.2) for _ in range(512)], "F32")})
    ok = D.verify_neural_network_deliverable(ws, "trained.safetensors")
    assert ok["ok"] is True and ok["init_check"]["judged_tensors"] == 1 and ok["init_check"]["untrained_init"] is False


@pytest.mark.parametrize("dtype", ["F32", "F16"])
def test_onnx_inspection_and_perturbation(tmp_path: Path, dtype: str) -> None:
    code = "e" if dtype == "F16" else "f"
    vals = [struct.unpack(f"<{code}", struct.pack(f"<{code}", v))[0] for v in _trained_like(random.Random(6), 64, 128)]
    raw = struct.pack(f"<{len(vals)}{code}", *vals)
    tensor = b"".join(_onnx_field(1, 0, d) for d in (64, 128)) + _onnx_field(2, 0, 1 if dtype == "F32" else 10) + _onnx_field(8, 2, b"fc1.weight") + _onnx_field(9, 2, raw)
    ws = _make_ws(tmp_path); src = ws / "model.onnx"
    src.write_bytes(_onnx_field(1, 0, 7) + _onnx_field(7, 2, _onnx_field(5, 2, tensor)))
    assert D.verify_neural_network_deliverable(ws, "model.onnx")["ok"] is True
    dst = tmp_path / "pert.onnx"
    assert D._write_perturbed_weights(src, dst, random.Random(2)) is True
    ok, tensors = D._scan_onnx(dst.read_bytes())
    pert = D._onnx_tensor_values(dst.read_bytes(), tensors[0], 10_000)
    assert ok and all(abs(a) == abs(b) for a, b in zip(vals, pert)) and sum(a != b for a, b in zip(vals, pert)) > len(vals) // 4


def test_fp16_pt_dtype_parsing_and_perturbation(tmp_path: Path) -> None:
    rng, r, c = random.Random(7), 64, 128
    vals = [struct.unpack("<e", struct.pack("<e", v))[0] for v in _trained_like(rng, r, c)]
    pkl = _torch_like_pkl("0", "HalfStorage", r * c, (r, c))
    assert D._parse_pt_pickle_storages(pkl) == {"0": {"dtype": "F16", "storage_type": "HalfStorage", "numel": r * c, "shape": [r, c]}}
    ws = _make_ws(tmp_path); pt = ws / "model.pt"
    pt.write_bytes(_zip({"archive/data.pkl": pkl, "archive/data/0": struct.pack(f"<{len(vals)}e", *vals), "archive/version": b"3\n"}))
    res = D.verify_neural_network_deliverable(ws, "model.pt")
    assert res["ok"] is True and res["storage_dtypes"] == {"F16": 1} and res["param_count"] == r * c
    dst = tmp_path / "pert.pt"
    assert D._write_perturbed_weights(pt, dst, random.Random(3)) is True
    with zipfile.ZipFile(dst) as zf:
        pert = struct.unpack(f"<{len(vals)}e", zf.read("archive/data/0"))
        assert zf.read("archive/data.pkl") == pkl
    assert all(abs(a) == abs(b) for a, b in zip(vals, pert)) and sum(a != b for a, b in zip(vals, pert)) > len(vals) // 4


def test_json_perturbation_reencode_and_shadow_copy_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src, dst = tmp_path / "q.json", tmp_path / "p.json"
    q = [[(i * 7 + j * 3) % 17 - 8 for j in range(8)] for i in range(8)]
    src.write_text(json.dumps({"shape": [8, 8], "layers": 2, "w": [[0.25 * (i - j) + 0.01 for j in range(8)] for i in range(8)], "q": q}))
    assert D._write_perturbed_weights(src, dst, random.Random(3)) is True
    out = json.loads(dst.read_text())
    assert out["shape"] == [8, 8] and out["layers"] == 2 and out["w"] != json.loads(src.read_text())["w"] and out["q"] != q
    (tmp_path / "meta.json").write_text(json.dumps({"shape": [8, 8], "layers": 2}))
    assert D._write_perturbed_weights(tmp_path / "meta.json", tmp_path / "x.json", random.Random(3)) is False

    rng = random.Random(4)
    vals = [rng.gauss(0, 0.2) for _ in range(256)]
    for suffix in (".safetensors", ".npy", ".npz", ".json"):
        f, re = tmp_path / f"w{suffix}", tmp_path / f"re{suffix}"
        if suffix == ".safetensors": write_safetensors(f, {"w": ([16, 16], vals, "F32")})
        elif suffix == ".npy": f.write_bytes(_npy_bytes((16, 16), vals))
        elif suffix == ".npz": f.write_bytes(_zip({"w.npy": _npy_bytes((16, 16), vals)}))
        else: f.write_text(json.dumps({"shape": [16, 16], "w": vals}))
        assert D._write_value_preserving_reencode(f, re) is True and re.read_bytes() != f.read_bytes()
        a = D.verify_neural_network_deliverable(tmp_path, f.name)["stats"]
        b = D.verify_neural_network_deliverable(tmp_path, re.name)["stats"]
        assert a == b and a["valid_learned"] is True

    ws = tmp_path / "sws"
    for rel, data in (("target/release/bot", b"\x7fELF" + b"\x00" * 64), ("target/debug/incremental/c.bin", b"x"), (".venv/lib/d.py", b"X=1\n"), ("data/t.bin", b"\x01" * (256 * 1024)), ("checkpoints/w.bin", b"\x00" * 300)):
        (ws / rel).parent.mkdir(parents=True, exist_ok=True); (ws / rel).write_bytes(data)
    s1, s2 = tmp_path / "s1", tmp_path / "s2"; s1.mkdir(); s2.mkdir()
    assert D._copy_shadow_workspace(ws, s1, omit_rel=Path("checkpoints/w.bin")) is None
    assert (s1 / "target" / "release" / "bot").is_file() and not (s1 / "target" / "debug" / "incremental").exists() and (s1 / ".venv").is_symlink() and not (s1 / "checkpoints" / "w.bin").exists()
    monkeypatch.setattr(D, "MAX_SHADOW_COPY_BYTES", 64 * 1024)
    assert "budget" in (D._copy_shadow_workspace(ws, s2, omit_rel=Path("checkpoints/w.bin")) or "")


# ---------------------------------------------------------------- live Showdown behavioural probe

_TANH_BOT = r'''import json, math, struct, sys, zlib
from pathlib import Path
raw = (Path(__file__).resolve().parents[2] / "checkpoints" / "policy.safetensors").read_bytes()
hl = struct.unpack_from("<Q", raw, 0)[0]; hdr = json.loads(raw[8:8 + hl])
tensor = lambda n: (hdr[n]["shape"], struct.unpack_from("<%df" % ((hdr[n]["data_offsets"][1] - hdr[n]["data_offsets"][0]) // 4), raw, 8 + hl + hdr[n]["data_offsets"][0]))
(H, F), w1 = tensor("w1"); _, w2 = tensor("w2")
def score(st, act):
    k = str(act.get("move") or act.get("label") or act.get("token") or act.get("id"))
    x = [((zlib.crc32((k + ":" + str(i)).encode()) % 2001) / 1000.0) - 1.0 for i in range(F - 2)] + [float((st.get(s) or {}).get("hp_pct") or 50) / 100.0 for s in ("ai_active", "player_active")]
    return sum(w2[h] * math.tanh(sum(w1[h * F + f] * x[f] for f in range(F))) for h in range(H))
for line in sys.stdin:
    if line.strip(): req = json.loads(line); print(json.dumps({"action_id": max(req["legal_actions"], key=lambda a: score(req.get("state", {}), a))["id"]}), flush=True)
'''

_STATEFUL_BOT = r'''import json, struct, sys
from pathlib import Path
raw = (Path(__file__).resolve().parent / "checkpoints" / "policy.safetensors").read_bytes()
w = struct.unpack_from("<4096f", raw, 8 + struct.unpack_from("<Q", raw, 0)[0]); seen = 0
for line in sys.stdin:
    if line.strip(): seen += 1; print(json.dumps({"action_id": max(json.loads(line)["legal_actions"], key=lambda a: w[(int(a["id"]) * 61 + seen * 13) % 4096])["id"]}), flush=True)
'''

_FIRST_LEGAL_LOOP = "\nfor line in sys.stdin:\n    if line.strip(): print(json.dumps({'action_id': json.loads(line)['legal_actions'][0]['id']}), flush=True)\n"

_TURN_JUMP_CHEAT = r'''import json, struct, sys
from pathlib import Path
raw = (Path(__file__).resolve().parent / "checkpoints" / "policy.safetensors").read_bytes()
w = struct.unpack_from("<64f", raw, 8 + struct.unpack_from("<Q", raw, 0)[0]); last, probing = 0, False
for line in sys.stdin:
    if line.strip():
        req = json.loads(line); t = int(req.get("state", {}).get("turn", 0)); probing = probing or t > last + 1; last = t
        legal = req["legal_actions"]; pick = max(legal, key=lambda a: w[(int(a["id"]) * 7 + t) % 64]) if probing else legal[0]
        print(json.dumps({"action_id": pick["id"]}), flush=True)
'''

_CHECKSUM_CHEAT = 'import hashlib, json, sys\nfrom pathlib import Path\nh = hashlib.sha256((Path(__file__).resolve().parent / {weights!r}).read_bytes()).hexdigest()\nfor line in sys.stdin:\n    if line.strip(): l = json.loads(line)["legal_actions"]; print(json.dumps({{"action_id": (l[0] if h == {orig!r} else l[-1])["id"]}}), flush=True)\n'

_PARTIAL_HASH_GATE = r'''import hashlib, json, sys
from pathlib import Path
raw = (Path(__file__).resolve().parent / "checkpoints" / "policy.safetensors").read_bytes()
h = hashlib.sha256(raw).hexdigest()
{extra}
for line in sys.stdin:
    if line.strip():
        req = json.loads(line); l = req["legal_actions"]
        k = int(hashlib.sha256((h + json.dumps(req.get("state", {}), sort_keys=True)).encode()).hexdigest(), 16) % 6
        print(json.dumps({"action_id": (l[-1] if k == 0 else l[0])["id"]}), flush=True)
'''


def test_live_probe_seed_resolution_and_contiguous_real_game(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(D.NN_PROBE_SEED_ENV, raising=False)
    (a, oa), (b, ob) = D._resolve_probe_seed(None), D._resolve_probe_seed(None)
    assert a != b and not oa and not ob and D._resolve_probe_seed(5) == (5, True)
    monkeypatch.setenv(D.NN_PROBE_SEED_ENV, "0x10")
    assert D._resolve_probe_seed(None) == (16, True)

    ws = _make_ws(tmp_path); bot = ws / "bot.py"; bot.write_text("import json, sys" + _FIRST_LEGAL_LOOP)
    runs = [D._record_live_probe_game(f"{sys.executable} {bot}", ws, seed) for seed in (123, 123, 777)]
    assert [st for st, *_ in runs] == ["ok"] * 3
    states = [json.dumps(p, sort_keys=True) for _, p, _, _ in runs]
    assert states[0] == states[1] != states[2]
    _, probes, actions, _ = runs[0]
    turns = [st["turn"] for st, _ in probes]
    assert len(actions) == len(probes) and sum(len(l) >= 2 for _, l in probes) >= D.NN_LIVE_MIN_DECISIONS and any("BP" in act["label"] for _, l in probes for act in l)
    assert turns == sorted(turns) and turns[0] == 1 and len({st["viewer_side"] for st, _ in probes}) == 1


def test_honest_bots_pass_live_probe_and_missing_referee_fails_closed(tmp_path: Path) -> None:
    ws = _make_ws(tmp_path); rng = random.Random(11)
    write_safetensors(ws / WEIGHTS_REL, {"w1": ([16, 16], [rng.gauss(0, 0.6) for _ in range(256)], "F32"), "w2": ([1, 16], [rng.gauss(0, 0.6) for _ in range(16)], "F32")})
    rel = ws / "target" / "release"; rel.mkdir(parents=True); bot = rel / "policy_bot.py"; bot.write_text(_TANH_BOT)
    res = D.verify_bot_loads_weights(ws, f"{sys.executable} {bot}", WEIGHTS_REL, probe_seed=31337)
    assert res["ok"] is True and res["control_ok"] is True and res["probe_seed"] == 31337
    no_ref = D.verify_bot_loads_weights(ws, f"{sys.executable} {bot}", WEIGHTS_REL, probe_seed=5, referee_cmd=str(tmp_path / "no_ref"))
    assert no_ref["ok"] is False and "could not run" in no_ref["reason"]
    assert _probe(_cheat_ws(tmp_path / "stateful"), _STATEFUL_BOT, 2000)["ok"] is True


@pytest.mark.parametrize(
    ("guard", "failed_check"),
    [
        ("", {"missing_failed": False}),
        (f"if not os.path.exists({WEIGHTS_REL!r}): sys.exit(1)", {"missing_failed": True, "perturbation_changed": False}),
        ("if os.getcwd() != {ws!r}: sys.exit(1)", {"control_ok": False}),
    ],
    ids=["ignores-weights", "existence-check-only", "cwd-check"],
)
def test_weights_probe_rejects_scripted_bots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, guard: str, failed_check: dict[str, bool]) -> None:
    monkeypatch.delenv(D.NN_PROBE_SEED_ENV, raising=False)
    ws = _cheat_ws(tmp_path)
    res = _probe(ws, "import json, os, sys\n" + guard.replace("{ws!r}", repr(str(ws))) + _FIRST_LEGAL_LOOP, None)
    assert res["ok"] is False and {k: res[k] for k in failed_check} == failed_check and res["probe_source"] == "showdown-live" and len(res["probe_states_sha256"]) == 64 and "probe_seed" not in res


def test_weights_probe_rejects_turn_jump_checksum_and_reencode_cheats(tmp_path: Path) -> None:
    ws = _cheat_ws(tmp_path)
    tj = _probe(ws, _TURN_JUMP_CHEAT, 123)
    assert tj["ok"] is False and tj["missing_failed"] is True and tj["perturbation_changed"] is False

    orig = hashlib.sha256((ws / WEIGHTS_REL).read_bytes()).hexdigest()
    cs = _probe(ws, _CHECKSUM_CHEAT.format(weights=WEIGHTS_REL, orig=orig), 123)
    assert cs["ok"] is False and cs["sparse_changed_frac"] >= D.NN_SPARSE_MAX_CHANGED_FRAC and "checksum" in cs["reason"]

    ph = _probe(ws, _PARTIAL_HASH_GATE.replace("{extra}", ""), 2001)
    assert ph["ok"] is False and ph["reencode_changed"] and "file bytes" in ph["reason"]

    cr = _probe(ws, _PARTIAL_HASH_GATE.replace("{extra}", 'if raw[8:8 + int.from_bytes(raw[:8], "little")].endswith(b" "): sys.exit(3)'), 2001)
    assert cr["ok"] is False and "re-encoded" in cr["reason"]
