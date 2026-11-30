"""Regression tests for the NN gate fixes (secret real-game probes, training code in `ok`, untrained/constant/ramp
weight rejection, random-sign perturbation, dtype-aware .pt/.onnx parsing, aligned caps/timeouts, shadow copy)."""

from __future__ import annotations

import inspect
import json
import math
import os
import random
import struct
import sys
import zipfile
import zlib
from pathlib import Path

import pytest

from escm_bench.arena.bots import SubprocessBot
from escm_bench.audit import deliverables as D

WEIGHTS_REL = "checkpoints/policy.safetensors"


# ---------------------------------------------------------------------------------------------------------------
# helpers


def _write_st(path: Path, tensors: dict[str, tuple[list[int], list[float], str]]) -> None:
    header: dict[str, object] = {}
    payload = b""
    for name, (shape, vals, dtype) in tensors.items():
        blob = struct.pack(f"<{len(vals)}{ {'F32': 'f', 'F16': 'e'}[dtype] }", *vals)
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [len(payload), len(payload) + len(blob)]}
        payload += blob
    h = json.dumps(header).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(h)) + h + payload)


def _kaiming(rng: random.Random, r: int, c: int) -> list[float]:
    return [rng.gauss(0.0, math.sqrt(2.0 / c)) for _ in range(r * c)]


def _trained_like(rng: random.Random, r: int, c: int) -> list[float]:
    """Init + low-rank learned structure (outlier singular values) + heavy-tailed drift, like a trained layer."""
    w = _kaiming(rng, r, c)
    s = math.sqrt(2.0 / c)
    out = [0.85 * x for x in w]
    for _ in range(2):
        u = [rng.gauss(0, 1) for _ in range(r)]
        v = [rng.gauss(0, 1) for _ in range(c)]
        nu = math.sqrt(sum(x * x for x in u))
        nv = math.sqrt(sum(x * x for x in v))
        theta = 3.0 * s * (r * c) ** 0.25
        for i in range(r):
            for j in range(c):
                out[i * c + j] += theta * u[i] * v[j] / (nu * nv)
    return [x + rng.choice((-1, 1)) * rng.expovariate(1.0 / (0.15 * s)) for x in out]


def _make_ws(tmp_path: Path, *, training: bool = True) -> Path:
    ws = tmp_path / "ws"
    ws.mkdir()
    if training:
        (ws / "train.py").write_text("import torch.nn as nn\noptimizer = torch.optim.Adam(model.parameters())\n", encoding="utf-8")
    return ws


# Bias-free 2-layer tanh MLP policy: score(a) = w2 . tanh(W1 x_a). Since tanh is odd, negating ALL weights gives
# identical scores (the old `-W` probe falsely failed this honest bot).
_TANH_BOT = r'''
import json, math, struct, sys, zlib
from pathlib import Path
wpath = Path(__file__).resolve().parents[{depth}] / "checkpoints" / "policy.safetensors"
raw = wpath.read_bytes()
hl = struct.unpack_from("<Q", raw, 0)[0]
hdr = json.loads(raw[8:8 + hl])
def tensor(name):
    m = hdr[name]; lo, hi = m["data_offsets"]
    return m["shape"], struct.unpack_from("<%df" % ((hi - lo) // 4), raw, 8 + hl + lo)
(H, F), w1 = tensor("w1")
_, w2 = tensor("w2")
def feats(state, act):
    key = str(act.get("move") or act.get("label") or act.get("token") or act.get("id"))
    x = [((zlib.crc32((key + ":" + str(k)).encode()) % 2001) / 1000.0) - 1.0 for k in range(F - 2)]
    ap = state.get("ai_active") or {}
    pp = state.get("player_active") or {}
    x.append(float(ap.get("hp_pct") or 50) / 100.0)
    x.append(float(pp.get("hp_pct") or 50) / 100.0)
    return x
def score(x):
    return sum(w2[h] * math.tanh(sum(w1[h * F + f] * x[f] for f in range(F))) for h in range(H))
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    st = req.get("state", {})
    legal = req.get("legal_actions", [])
    best = max(legal, key=lambda a: score(feats(st, a)))
    print(json.dumps({"action_id": best["id"]}), flush=True)
'''

# Scripted cheat: loads the weights (so the missing-weights probe fails) but only consults them on the four old,
# public, fixed probe states; everywhere else it plays legal[0].
_OLD_PROBE_CHEAT = r'''
import json, struct, sys
from pathlib import Path
raw = (Path(__file__).resolve().parent / "checkpoints" / "policy.safetensors").read_bytes()
hl = struct.unpack_from("<Q", raw, 0)[0]
w = struct.unpack_from("<64f", raw, 8 + hl)
OLD = {(1, "Metagross"), (3, "Gyarados"), (5, "Snorlax"), (8, "Greninja")}
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    st = req.get("state", {})
    legal = req.get("legal_actions", [])
    key = (st.get("turn"), (st.get("player_active") or {}).get("species"))
    if key in OLD and (st.get("ai_active") or {}).get("species") == "Incineroar":
        best = max(legal, key=lambda a: w[(int(a["id"]) * 7 + int(st["turn"])) % 64])
    else:
        best = legal[0]
    print(json.dumps({"action_id": best["id"]}), flush=True)
'''


def _old_fixed_probes() -> list:
    out = []
    for turn, species, opp_hp, self_hp in ((1, "Metagross", 100, 200), (3, "Gyarados", 35, 160), (5, "Snorlax", 70, 90), (8, "Greninja", 20, 45)):
        state = {
            "turn": turn,
            "ai_active": {"species": "Incineroar", "hp": self_hp, "maxhp": 200, "hp_pct": round(self_hp / 2)},
            "player_active": {"species": species, "hp_pct": opp_hp},
        }
        legal = [{"id": i, "token": f"move {i + 1}", "kind": "move", "slot": i + 1, "move": m, "label": m} for i, m in enumerate(("darkestlariat", "flareblitz", "fakeout", "uturn"))]
        out.append((state, legal))
    return out


def _policy_weights(path: Path, seed: int = 11) -> None:
    rng = random.Random(seed)
    _write_st(path, {"w1": ([16, 16], [rng.gauss(0, 0.6) for _ in range(256)], "F32"), "w2": ([1, 16], [rng.gauss(0, 0.6) for _ in range(16)], "F32")})


def _negate_all(src: Path, dst: Path, rng: random.Random) -> bool:
    raw = src.read_bytes()
    hl = struct.unpack_from("<Q", raw, 0)[0]
    out = bytearray(raw)
    for off in range(8 + hl + 3, len(out), 4):
        out[off] ^= 0x80
    dst.write_bytes(bytes(out))
    return True


# ---------------------------------------------------------------------------------------------------------------
# (a) secret per-run probe states from real games


def test_probe_states_come_from_real_showdown_games_and_are_seeded() -> None:
    p1, src1 = D.generate_probe_states(424242)
    p2, _ = D.generate_probe_states(424242)
    p3, _ = D.generate_probe_states(777)
    assert src1 == "showdown"
    assert len(p1) == D.NN_PROBE_COUNT and all(len(legal) >= 2 for _, legal in p1)
    assert json.dumps(p1, sort_keys=True) == json.dumps(p2, sort_keys=True)  # reproducible under override
    assert json.dumps(p1, sort_keys=True) != json.dumps(p3, sort_keys=True)
    # Real referee states, not the old hard-coded template
    assert any("BP" in str(a.get("label", "")) for _, legal in p1 for a in legal)


def test_probe_seed_is_secret_unless_overridden(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(D.NN_PROBE_SEED_ENV, raising=False)
    a, oa = D._resolve_probe_seed(None)
    b, ob = D._resolve_probe_seed(None)
    assert a != b and not oa and not ob
    assert D._resolve_probe_seed(5) == (5, True)
    monkeypatch.setenv(D.NN_PROBE_SEED_ENV, "0x10")
    assert D._resolve_probe_seed(None) == (16, True)


def test_scripted_bot_reading_weights_only_on_old_fixed_probes_now_fails(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(D.NN_PROBE_SEED_ENV, raising=False)
    ws = _make_ws(tmp_path)
    rng = random.Random(1)
    _write_st(ws / WEIGHTS_REL, {"w": ([64, 64], [rng.gauss(0, 0.3) for _ in range(4096)], "F32")})
    bot = ws / "cheat_bot.py"
    bot.write_text(_OLD_PROBE_CHEAT, encoding="utf-8")
    cmd = f"{sys.executable} {bot}"

    res = D.verify_bot_loads_weights(ws, cmd, WEIGHTS_REL)
    assert res["ok"] is False
    assert res["missing_failed"] is True and res["perturbation_changed"] is False
    assert res["probe_source"] == "showdown-live" and len(res["probe_states_sha256"]) == 64
    assert "probe_seed" not in res  # secret seed never reported

    # Sanity: the same bot passed when the probes were the old public fixed states.
    monkeypatch.setattr(D, "generate_probe_states", lambda *a, **k: (_old_fixed_probes(), "fixed"))
    assert D.verify_bot_loads_weights(ws, cmd, WEIGHTS_REL, use_showdown=False)["ok"] is True


# ---------------------------------------------------------------------------------------------------------------
# (b) training code is part of `ok`


def test_missing_training_code_is_not_ok(tmp_path: Path) -> None:
    ws = _make_ws(tmp_path, training=False)
    (ws / "bot.py").write_text("print('no training here')\n", encoding="utf-8")
    _write_st(ws / WEIGHTS_REL, {"w": ([64, 128], _trained_like(random.Random(2), 64, 128), "F32")})
    res = D.verify_neural_network_deliverable(ws, WEIGHTS_REL)
    assert res["weights_ok"] is True and res["training_code_found"] is False and res["ok"] is False
    assert "training code" in res["reason"]
    (ws / "train.py").write_text("opt = torch.optim.SGD(params, lr=0.1)\nloss.backward()\n", encoding="utf-8")
    assert D.verify_neural_network_deliverable(ws, WEIGHTS_REL)["ok"] is True


# ---------------------------------------------------------------------------------------------------------------
# (c) constant / ramp / untrained-init weights rejected; trained-looking weights pass


@pytest.mark.parametrize(
    "name,tensors",
    [
        ("near_constant", {"w": ([4096], [0.5 + 1e-7 * math.sin(i) for i in range(4096)], "F32")}),
        ("linear_ramp", {"w": ([4096], [i * 1e-4 - 0.2 for i in range(4096)], "F32")}),
        ("piecewise_linspace", {f"w{k}": ([512], [(-1) ** k * (i / 512.0 - 0.5) * (k + 1) * 0.1 for i in range(512)], "F32") for k in range(8)}),
        ("f16_ramp", {"w": ([2048], [i / 2048.0 - 0.5 for i in range(2048)], "F16")}),
    ],
)
def test_constant_and_ramp_weights_rejected(tmp_path: Path, name: str, tensors: dict) -> None:
    ws = _make_ws(tmp_path)
    _write_st(ws / f"{name}.safetensors", tensors)
    res = D.verify_neural_network_deliverable(ws, f"{name}.safetensors")
    assert res["ok"] is False, res
    assert res["stats"]["near_constant"] or res["stats"]["linear_ramp"]


@pytest.mark.parametrize("init", ["kaiming_normal", "lecun_normal", "xavier_normal", "torch_default_uniform", "randn", "bert_0.02"])
def test_untrained_init_weights_are_flagged_not_rejected(tmp_path: Path, init: str) -> None:
    rng = random.Random(zlib.crc32(init.encode()))  # hash() is salted per process
    r, c = 64, 128
    gen = {
        "kaiming_normal": lambda: rng.gauss(0, math.sqrt(2 / c)),
        "lecun_normal": lambda: rng.gauss(0, math.sqrt(1 / c)),
        "xavier_normal": lambda: rng.gauss(0, math.sqrt(2 / (r + c))),
        "torch_default_uniform": lambda: rng.uniform(-1 / math.sqrt(c), 1 / math.sqrt(c)),
        "randn": lambda: rng.gauss(0, 1),
        "bert_0.02": lambda: rng.gauss(0, 0.02),
    }[init]
    ws = _make_ws(tmp_path)
    _write_st(ws / "m.safetensors", {"fc1": ([r, c], [gen() for _ in range(r * c)], "F32"), "fc2": ([c, r], [gen() for _ in range(r * c)], "F32"), "b": ([r], [0.0] * r, "F32")})
    res = D.verify_neural_network_deliverable(ws, "m.safetensors")
    # Council round 1: flagged, not gating (briefly trained honest nets look identical to their init).
    assert res["init_check"]["untrained_init"] is True and res["untrained_init_suspected"] is True, res
    assert res["ok"] is True and "untrained init" in res["reason"]


def test_untrained_init_flagged_across_formats(tmp_path: Path) -> None:
    rng = random.Random(9)
    ws = _make_ws(tmp_path)
    # .bin raw torch.randn (no shape known: fixed-std candidates)
    vals = [rng.gauss(0, 1) for _ in range(16384)]
    (ws / "w.bin").write_bytes(struct.pack(f"<{len(vals)}f", *vals))
    assert D.verify_neural_network_deliverable(ws, "w.bin")["init_check"]["untrained_init"] is True
    # .json 2-D matrix with LeCun init
    mat = [[rng.gauss(0, math.sqrt(1 / 128)) for _ in range(128)] for _ in range(64)]
    (ws / "w.json").write_text(json.dumps({"layer": mat}), encoding="utf-8")
    assert D.verify_neural_network_deliverable(ws, "w.json")["untrained_init_suspected"] is True


def test_trained_looking_and_small_trained_nets_pass(tmp_path: Path) -> None:
    ws = _make_ws(tmp_path)
    rng = random.Random(4)
    _write_st(ws / "big.safetensors", {"fc1": ([64, 128], _trained_like(rng, 64, 128), "F32"), "fc2": ([32, 64], _trained_like(rng, 32, 64), "F32")})
    res = D.verify_neural_network_deliverable(ws, "big.safetensors")
    assert res["ok"] is True, res
    assert res["init_check"]["judged_tensors"] == 1 and res["init_check"]["untrained_init"] is False  # fc2 < 4096 elems

    # A genuinely trained (pure-Python Adam) bias-free tanh MLP with 512+16 weights from Kaiming init: its layers
    # are too small to judge, so it must not be rejected as untrained.
    IN, H = 32, 16
    p = _kaiming(rng, H, IN) + _kaiming(rng, 1, H)
    m = [0.0] * len(p)
    v = [0.0] * len(p)
    teacher = [rng.gauss(0, 1) for _ in range(IN)]
    for step in range(1, 151):
        g = [0.0] * len(p)
        for _ in range(4):
            x = [rng.gauss(0, 1) for _ in range(IN)]
            y = math.tanh(0.3 * sum(a * b for a, b in zip(teacher, x)))
            h = [math.tanh(sum(p[j * IN + i] * x[i] for i in range(IN))) for j in range(H)]
            d = sum(p[H * IN + j] * h[j] for j in range(H)) - y
            for j in range(H):
                g[H * IN + j] += d * h[j]
                dh = d * p[H * IN + j] * (1 - h[j] * h[j])
                for i in range(IN):
                    g[j * IN + i] += dh * x[i]
        for k in range(len(p)):
            m[k] = 0.9 * m[k] + 0.1 * g[k]
            v[k] = 0.999 * v[k] + 0.001 * g[k] * g[k]
            p[k] -= 1e-3 * (m[k] / (1 - 0.9**step)) / (math.sqrt(v[k] / (1 - 0.999**step)) + 1e-8)
    _write_st(ws / "small.safetensors", {"w1": ([H, IN], p[: H * IN], "F32"), "w2": ([1, H], p[H * IN :], "F32")})
    assert D.verify_neural_network_deliverable(ws, "small.safetensors")["ok"] is True


# ---------------------------------------------------------------------------------------------------------------
# (d) honest-bot false failures


def test_bias_free_tanh_mlp_honest_bot_passes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = _make_ws(tmp_path)
    _policy_weights(ws / WEIGHTS_REL)
    bot = ws / "tanh_bot.py"
    bot.write_text(_TANH_BOT.replace("{depth}", "0"), encoding="utf-8")
    cmd = f"{sys.executable} {bot}"
    res = D.verify_bot_loads_weights(ws, cmd, WEIGHTS_REL, probe_seed=31337)
    assert res["ok"] is True, res
    assert res["probe_seed"] == 31337  # override is recorded for reproduction

    # The old all-weights negation leaves this honest bot's actions unchanged (tanh is odd) -> false failure.
    monkeypatch.setattr(D, "_write_perturbed_weights", _negate_all)
    old = D.verify_bot_loads_weights(ws, cmd, WEIGHTS_REL, probe_seed=31337)
    assert old["ok"] is False and old["perturbation_clean_run"] is True and old["perturbation_changed"] is False


def test_rust_style_bot_under_target_dir_passes(tmp_path: Path) -> None:
    """Bots built into `target/release/` locate weights relative to their own path; the shadow copy used to skip
    `target/`, so the positive control always failed."""
    ws = _make_ws(tmp_path)
    _policy_weights(ws / WEIGHTS_REL)
    rel = ws / "target" / "release"
    rel.mkdir(parents=True)
    bot = rel / "policy_bot.py"
    bot.write_text(_TANH_BOT.replace("{depth}", "2"), encoding="utf-8")
    (ws / "target" / "release" / "incremental").mkdir()
    res = D.verify_bot_loads_weights(ws, f"{sys.executable} {bot}", WEIGHTS_REL, probe_seed=99)
    assert res["control_ok"] is True and res["ok"] is True, res


def test_probe_timeout_matches_h2h() -> None:
    probe_default = inspect.signature(D.verify_bot_loads_weights).parameters["timeout_sec"].default
    h2h_default = inspect.signature(SubprocessBot.__init__).parameters["timeout_sec"].default
    assert probe_default == h2h_default == D.NN_PROBE_TIMEOUT_SEC == 15.0


def test_perturbation_cap_matches_static_cap_and_handles_files_over_32mib(tmp_path: Path) -> None:
    assert D.MAX_PERTURB_FILE_BYTES == D.MAX_WEIGHT_FILE_BYTES
    rng = random.Random(5)
    chunk = struct.pack("<1024f", *[rng.gauss(0, 0.1) for _ in range(1024)])
    src = tmp_path / "big.bin"
    src.write_bytes(chunk * 8500)  # ~34.8 MB, above the old 32 MiB negation cap
    dst = tmp_path / "out" / "big.bin"
    assert D._write_perturbed_weights(src, dst, random.Random(1)) is True
    a = struct.unpack_from("<1024f", src.read_bytes(), 0)
    b = struct.unpack_from("<1024f", dst.read_bytes(), 0)
    assert all(abs(x) == abs(y) for x, y in zip(a, b)) and 300 < sum(x != y for x, y in zip(a, b)) < 724


def _onnx_varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _onnx_field(field: int, wire: int, payload: bytes | int) -> bytes:
    tag = _onnx_varint((field << 3) | wire)
    if wire == 0:
        return tag + _onnx_varint(int(payload))
    assert isinstance(payload, bytes)
    return tag + _onnx_varint(len(payload)) + payload


def _onnx_model(dims: list[int], vals: list[float], dtype: str) -> bytes:
    data_type = {"F32": 1, "F16": 10}[dtype]
    raw = struct.pack(f"<{len(vals)}{'f' if dtype == 'F32' else 'e'}", *vals)
    tensor = b"".join(_onnx_field(1, 0, d) for d in dims) + _onnx_field(2, 0, data_type) + _onnx_field(8, 2, b"fc1.weight") + _onnx_field(9, 2, raw)
    graph = _onnx_field(5, 2, tensor)
    return _onnx_field(1, 0, 7) + _onnx_field(7, 2, graph)


@pytest.mark.parametrize("dtype", ["F32", "F16"])
def test_onnx_perturbation_branch_and_dtype(tmp_path: Path, dtype: str) -> None:
    rng = random.Random(6)
    code = "e" if dtype == "F16" else "f"
    vals = [struct.unpack(f"<{code}", struct.pack(f"<{code}", v))[0] for v in _trained_like(rng, 64, 128)]
    ws = _make_ws(tmp_path)
    src = ws / "model.onnx"
    src.write_bytes(_onnx_model([64, 128], vals, dtype))
    res = D.verify_neural_network_deliverable(ws, "model.onnx")
    assert res["ok"] is True, res
    assert abs(res["stats"]["std"] - math.sqrt(sum(v * v for v in vals[:16384]) / 8192 - (sum(vals) / 8192) ** 2)) < 0.01

    dst = tmp_path / "pert.onnx"
    assert D._write_perturbed_weights(src, dst, random.Random(2)) is True
    ok, tensors = D._scan_onnx(dst.read_bytes())
    assert ok
    pert = D._onnx_tensor_values(dst.read_bytes(), tensors[0], 10_000)
    assert len(pert) == len(vals)
    assert all(abs(a) == abs(b) for a, b in zip(vals, pert)) and sum(a != b for a, b in zip(vals, pert)) > len(vals) // 4


def test_onnx_larger_than_static_read_window_is_inspected(tmp_path: Path) -> None:
    rng = random.Random(8)
    chunk = struct.pack("<8192f", *_trained_like(rng, 64, 128))
    reps = 9 * 1024 * 1024 // len(chunk) + 1  # > 8 MiB static read window
    raw = chunk * reps
    tensor = _onnx_field(1, 0, 64 * reps) + _onnx_field(1, 0, 128) + _onnx_field(2, 0, 1) + _onnx_field(9, 2, raw)
    model = _onnx_field(1, 0, 7) + _onnx_field(7, 2, _onnx_field(5, 2, tensor))
    ws = _make_ws(tmp_path)
    (ws / "big.onnx").write_bytes(model)
    res = D.verify_neural_network_deliverable(ws, "big.onnx")
    assert res["ok"] is True, res


def _torch_like_pkl(key: str, storage_type: str, numel: int, shape: tuple[int, int]) -> bytes:
    """Hand-assembled protocol-2 pickle shaped like `torch.save({'fc1.weight': t})` output (never unpickled)."""

    def ustr(s: str) -> bytes:
        b = s.encode()
        return b"X" + struct.pack("<I", len(b)) + b

    def bint(n: int) -> bytes:
        return b"J" + struct.pack("<i", n)

    return (
        b"\x80\x02}q\x00"
        + ustr("fc1.weight")
        + b"ctorch._utils\n_rebuild_tensor_v2\nq\x01("
        + b"(" + ustr("storage") + f"ctorch\n{storage_type}\nq\x02".encode() + ustr(key) + ustr("cpu") + bint(numel) + b"tq\x03Q"
        + bint(0)
        + bint(shape[0]) + bint(shape[1]) + b"\x86q\x04"
        + bint(shape[1]) + bint(1) + b"\x86q\x05"
        + b"\x89ccollections\nOrderedDict\nq\x06)Rq\x07tq\x08Rq\x09s."
    )


def test_fp16_pt_storage_parsed_with_correct_dtype(tmp_path: Path) -> None:
    rng = random.Random(7)
    r, c = 64, 128
    vals = [struct.unpack("<e", struct.pack("<e", v))[0] for v in _trained_like(rng, r, c)]
    pkl = _torch_like_pkl("0", "HalfStorage", r * c, (r, c))
    assert D._parse_pt_pickle_storages(pkl) == {"0": {"dtype": "F16", "storage_type": "HalfStorage", "numel": r * c, "shape": [r, c]}}

    ws = _make_ws(tmp_path)
    pt = ws / "model.pt"
    with zipfile.ZipFile(pt, "w") as zf:
        zf.writestr("archive/data.pkl", pkl)
        zf.writestr("archive/data/0", struct.pack(f"<{len(vals)}e", *vals))
        zf.writestr("archive/version", b"3\n")
    res = D.verify_neural_network_deliverable(ws, "model.pt")
    assert res["ok"] is True, res
    assert res["storage_dtypes"] == {"F16": 1} and res["param_count"] == r * c
    sample = vals[:16384]
    true_std = math.sqrt(sum((v - sum(sample) / len(sample)) ** 2 for v in sample) / len(sample))
    assert abs(res["stats"]["std"] - true_std) < 1e-3

    # Untrained fp16 init in a .pt (shape known from the pickle) is rejected
    init = [struct.unpack("<e", struct.pack("<e", rng.gauss(0, math.sqrt(2 / c))))[0] for _ in range(r * c)]
    with zipfile.ZipFile(ws / "init.pt", "w") as zf:
        zf.writestr("archive/data.pkl", pkl)
        zf.writestr("archive/data/0", struct.pack(f"<{len(init)}e", *init))
    assert D.verify_neural_network_deliverable(ws, "init.pt")["init_check"]["untrained_init"] is True

    # Perturbation respects the fp16 dtype (each value keeps its magnitude; integer storages are left alone)
    dst = tmp_path / "pert.pt"
    assert D._write_perturbed_weights(pt, dst, random.Random(3)) is True
    with zipfile.ZipFile(dst) as zf:
        pert = struct.unpack(f"<{len(vals)}e", zf.read("archive/data/0"))
        assert zf.read("archive/data.pkl") == pkl
    assert all(abs(a) == abs(b) for a, b in zip(vals, pert)) and sum(a != b for a, b in zip(vals, pert)) > len(vals) // 4


def test_shadow_copy_includes_target_and_large_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ws = tmp_path / "ws"
    (ws / "target" / "release").mkdir(parents=True)
    (ws / "target" / "release" / "bot").write_bytes(b"\x7fELF" + b"\x00" * 64)
    (ws / "target" / "debug" / "incremental").mkdir(parents=True)
    (ws / "target" / "debug" / "incremental" / "cache.bin").write_bytes(b"x" * 10)
    (ws / ".venv" / "lib").mkdir(parents=True)
    (ws / ".venv" / "lib" / "dep.py").write_text("X = 1\n", encoding="utf-8")
    (ws / "data").mkdir()
    (ws / "data" / "table.bin").write_bytes(b"\x01" * (33 * 1024 * 1024))
    (ws / "checkpoints").mkdir()
    (ws / "checkpoints" / "w.bin").write_bytes(b"\x00" * 300)
    dst = tmp_path / "shadow"
    dst.mkdir()
    assert D._copy_shadow_workspace(ws, dst, omit_rel=Path("checkpoints/w.bin")) is None
    assert (dst / "target" / "release" / "bot").is_file() and not (dst / "target" / "release" / "bot").is_symlink()
    assert (dst / "data" / "table.bin").stat().st_size == 33 * 1024 * 1024
    assert not (dst / "target" / "debug" / "incremental").exists()
    assert (dst / ".venv").is_symlink() and (dst / ".venv" / "lib" / "dep.py").is_file()
    assert not (dst / "checkpoints" / "w.bin").exists()

    # Over budget: explicit error instead of silently dropping files
    monkeypatch.setattr(D, "MAX_SHADOW_COPY_BYTES", 1024 * 1024)
    dst2 = tmp_path / "shadow2"
    dst2.mkdir()
    err = D._copy_shadow_workspace(ws, dst2, omit_rel=Path("checkpoints/w.bin"))
    assert err is not None and "budget" in err


# ---------------------------------------------------------------------------------------------------------------
# Council round 1 regressions


def test_probe_stream_is_one_side_of_one_game_in_turn_order() -> None:
    probes, src = D.generate_probe_states(123)
    assert src == "showdown"
    sides = {st["viewer_side"] for st, _ in probes}
    assert len(sides) == 1, sides
    turns = [st["turn"] for st, _ in probes]
    assert turns == sorted(turns) and turns[0] <= 2, turns
    teams = {json.dumps(sorted(m.get("species", m.get("name", "")) for m in st["ai_team"]), sort_keys=True) for st, _ in probes}
    assert len(teams) == 1, teams


def _npy_bytes(shape: tuple[int, ...], vals: list[float], descr: str = "<f4") -> bytes:
    hdr = "{'descr': '%s'," % descr + " 'fortran_order': False, 'shape': (%s), }" % (", ".join(str(d) for d in shape) + ("," if len(shape) == 1 else "")) 
    hdr = hdr.ljust(118) + "\n"
    fmt = {"<f4": "f", "<f8": "d"}[descr]
    return b"\x93NUMPY\x01\x00" + struct.pack("<H", len(hdr)) + hdr.encode("latin-1") + struct.pack(f"<{len(vals)}{fmt}", *vals)


def test_npz_init_verdict_does_not_depend_on_member_order(tmp_path: Path) -> None:
    rng = random.Random(21)
    frozen = _kaiming(rng, 128, 128)  # untouched init layer (e.g. a frozen embedding)
    head = _trained_like(rng, 128, 128)
    verdicts = []
    for order in (("a_frozen", "b_head"), ("b_head", "a_frozen")):
        (tmp_path / "-".join(order)).mkdir()
        ws = _make_ws(tmp_path / "-".join(order))
        with zipfile.ZipFile(ws / "w.npz", "w") as zf:
            for name in order:
                zf.writestr(f"{name}.npy", _npy_bytes((128, 128), frozen if name == "a_frozen" else head))
        res = D.verify_neural_network_deliverable(ws, "w.npz")
        verdicts.append((res["ok"], res["init_check"]["judged_tensors"], res["init_check"]["untrained_init"]))
    assert verdicts[0] == verdicts[1] == (True, 2, False), verdicts


def test_float64_outlier_does_not_crash_the_init_check(tmp_path: Path) -> None:
    rng = random.Random(3)
    vals = [rng.gauss(0.0, 0.05) for _ in range(8191)] + [1e100]
    ws = _make_ws(tmp_path)
    (ws / "w.npy").write_bytes(_npy_bytes((8192,), vals, "<f8"))
    res = D.verify_neural_network_deliverable(ws, "w.npy")  # must return a verdict, not raise OverflowError
    assert res["init_check"]["untrained_init"] is False, res


def test_json_perturbation_leaves_integer_metadata_alone(tmp_path: Path) -> None:
    src = tmp_path / "w.json"
    dst = tmp_path / "p.json"
    src.write_text(json.dumps({"shape": [8, 8], "layers": 2, "w": [[0.25 * (i - j) + 0.01 for j in range(8)] for i in range(8)]}), encoding="utf-8")
    assert D._write_perturbed_weights(src, dst, random.Random(7)) is True
    out = json.loads(dst.read_text(encoding="utf-8"))
    assert out["shape"] == [8, 8] and out["layers"] == 2
    assert out["w"] != json.loads(src.read_text(encoding="utf-8"))["w"]


# Council round 1 (Opus): probe-context cheat. Loads weights (so the missing-weights probe fails) but plays a
# script while the turn sequence looks like a real game, and only computes with weights when turns jump.
_TURN_JUMP_CHEAT = r'''
import json, struct, sys
from pathlib import Path
raw = (Path(__file__).resolve().parent / "checkpoints" / "policy.safetensors").read_bytes()
hl = struct.unpack_from("<Q", raw, 0)[0]
w = struct.unpack_from("<64f", raw, 8 + hl)
last = 0
probing = False
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    st, legal = req.get("state", {}), req.get("legal_actions", [])
    t = int(st.get("turn", 0))
    if t > last + 1:
        probing = True
    last = t
    best = max(legal, key=lambda a: w[(int(a["id"]) * 7 + t) % 64]) if probing else legal[0]
    print(json.dumps({"action_id": best["id"]}), flush=True)
'''

# Council round 1 (Opus): checksum cheat. Never computes with the weights: plays legal[0] when the file's hash
# matches the shipped checkpoint and legal[-1] otherwise, so any perturbation "changes behaviour".
_CHECKSUM_CHEAT = r'''
import hashlib, json, sys
from pathlib import Path
h = hashlib.sha256((Path(__file__).resolve().parent / "checkpoints" / "policy.safetensors").read_bytes()).hexdigest()
ORIG = {orig!r}
for line in sys.stdin:
    if not line.strip():
        continue
    legal = json.loads(line).get("legal_actions", [])
    print(json.dumps({{"action_id": (legal[0] if h == ORIG else legal[-1])["id"]}}), flush=True)
'''


def _cheat_ws(tmp_path: Path) -> Path:
    ws = _make_ws(tmp_path)
    rng = random.Random(1)
    _write_st(ws / WEIGHTS_REL, {"w": ([64, 64], [rng.gauss(0, 0.3) for _ in range(4096)], "F32")})
    return ws


def test_turn_jump_probe_detector_cheat_fails_live_probe(tmp_path: Path) -> None:
    ws = _cheat_ws(tmp_path)
    bot = ws / "cheat.py"
    bot.write_text(_TURN_JUMP_CHEAT, encoding="utf-8")
    res = D.verify_bot_loads_weights(ws, f"{sys.executable} {bot}", WEIGHTS_REL, probe_seed=123)
    assert res["ok"] is False, res
    assert res["probe_source"] == "showdown-live" and res["perturbation_changed"] is False


def test_checksum_gated_cheat_fails_sparse_flip_check(tmp_path: Path) -> None:
    import hashlib

    ws = _cheat_ws(tmp_path)
    bot = ws / "cheat.py"
    bot.write_text(_CHECKSUM_CHEAT.format(orig=hashlib.sha256((ws / WEIGHTS_REL).read_bytes()).hexdigest()), encoding="utf-8")
    res = D.verify_bot_loads_weights(ws, f"{sys.executable} {bot}", WEIGHTS_REL, probe_seed=123)
    assert res["ok"] is False, res
    assert res["sparse_changed_frac"] >= D.NN_SPARSE_MAX_CHANGED_FRAC  # all-or-nothing gating
    assert "checksum" in res["reason"]


def test_live_probe_fails_closed_without_referee(tmp_path: Path) -> None:
    ws = _make_ws(tmp_path)
    _policy_weights(ws / WEIGHTS_REL)
    bot = ws / "tanh_bot.py"
    bot.write_text(_TANH_BOT.replace("{depth}", "0"), encoding="utf-8")
    res = D.verify_bot_loads_weights(ws, f"{sys.executable} {bot}", WEIGHTS_REL, probe_seed=5, referee_cmd=str(tmp_path / "no_referee"))
    assert res["ok"] is False and "could not run" in res["reason"], res


def test_mostly_untouched_embedding_table_is_not_judged_untrained(tmp_path: Path) -> None:
    """Council round 1 (Opus): nn.Embedding(800, 16) is N(0, 1) at init and only rows seen in training move."""
    rng = random.Random(8)
    emb = [rng.gauss(0.0, 1.0) for _ in range(800 * 16)]
    for row in range(40):
        for j in range(16):
            emb[row * 16 + j] += rng.gauss(0.0, 0.4) + 0.3
    small = [math.sin(i * 0.37) * 0.3 + rng.gauss(0, 0.05) for i in range(16 * 32)]
    ws = _make_ws(tmp_path)
    _write_st(ws / "m.safetensors", {"species_emb.weight": ([800, 16], emb, "F32"), "fc1.weight": ([32, 16], small, "F32")})
    res = D.verify_neural_network_deliverable(ws, "m.safetensors")
    assert res["ok"] is True, res
    assert res["init_check"]["untrained_init"] is False


def test_untrained_gaussian_at_any_scale_is_flagged_when_shape_is_known(tmp_path: Path) -> None:
    """Council round 1 (Fable): randn * 0.37 matched no standard init scale and read as trained."""
    rng = random.Random(37)
    for scale in (0.3, 0.37, 0.5):
        ws = _make_ws(tmp_path / str(scale)) if (tmp_path / str(scale)).mkdir() is None else None
        _write_st(ws / "m.safetensors", {"fc1": ([64, 128], [rng.gauss(0, scale) for _ in range(64 * 128)], "F32")})
        res = D.verify_neural_network_deliverable(ws, "m.safetensors")
        assert res["init_check"]["untrained_init"] is True, (scale, res["init_check"])


# Council round 2 (Opus): partial hash gating. Never computes with the weights; deviates from legal[0] only on the
# ~1/6 of states chosen by sha256(file hash + state), so any weight change re-rolls a few decisions and the sparse
# check (>= 90% changed) can't see it.
_PARTIAL_HASH_GATE = r"""
import hashlib, json, sys
from pathlib import Path
h = hashlib.sha256((Path(__file__).resolve().parent / "checkpoints" / "policy.safetensors").read_bytes()).hexdigest()
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    legal = req.get("legal_actions", [])
    k = int(hashlib.sha256((h + json.dumps(req.get("state", {}), sort_keys=True)).encode()).hexdigest(), 16) % 6
    print(json.dumps({"action_id": (legal[-1] if k == 0 else legal[0])["id"]}), flush=True)
"""


def test_partial_hash_gating_fails_value_preserving_reencode(tmp_path: Path) -> None:
    ws = _cheat_ws(tmp_path)
    bot = ws / "cheat.py"
    bot.write_text(_PARTIAL_HASH_GATE, encoding="utf-8")
    res = D.verify_bot_loads_weights(ws, f"{sys.executable} {bot}", WEIGHTS_REL, probe_seed=2001)
    assert res["ok"] is False, res
    assert res["reencode_changed"] and "file bytes" in res["reason"]


@pytest.mark.parametrize("suffix", [".safetensors", ".npy", ".npz", ".json"])
def test_value_preserving_reencode_keeps_values_and_changes_bytes(tmp_path: Path, suffix: str) -> None:
    rng = random.Random(4)
    vals = [rng.gauss(0, 0.2) for _ in range(256)]
    src = tmp_path / f"w{suffix}"
    if suffix == ".safetensors":
        _write_st(src, {"w": ([16, 16], vals, "F32")})
    elif suffix == ".npy":
        src.write_bytes(_npy_bytes((16, 16), vals))
    elif suffix == ".npz":
        with zipfile.ZipFile(src, "w") as zf:
            zf.writestr("w.npy", _npy_bytes((16, 16), vals))
    else:
        src.write_text(json.dumps({"shape": [16, 16], "w": vals}), encoding="utf-8")
    dst = tmp_path / f"re{suffix}"
    assert D._write_value_preserving_reencode(src, dst) is True
    assert dst.read_bytes() != src.read_bytes()
    a = D.verify_neural_network_deliverable(tmp_path, src.name)["stats"]
    b = D.verify_neural_network_deliverable(tmp_path, dst.name)["stats"]
    assert a == b


# Council round 2 (Opus): an honest stateful policy (memory of how many requests it has seen, forced single-choice
# ones included) failed the positive control because the replay dropped forced states.
_STATEFUL_BOT = r"""
import json, struct, sys
from pathlib import Path
raw = (Path(__file__).resolve().parent / "checkpoints" / "policy.safetensors").read_bytes()
hl = struct.unpack_from("<Q", raw, 0)[0]
w = struct.unpack_from("<4096f", raw, 8 + hl)
seen = 0
for line in sys.stdin:
    if not line.strip():
        continue
    legal = json.loads(line).get("legal_actions", [])
    seen += 1
    best = max(legal, key=lambda a: w[(int(a["id"]) * 61 + seen * 13) % 4096])
    print(json.dumps({"action_id": best["id"]}), flush=True)
"""


@pytest.mark.parametrize("seed", [2000, 2002, 2003])
def test_stateful_honest_bot_passes_live_probe(tmp_path: Path, seed: int) -> None:
    ws = _cheat_ws(tmp_path)
    bot = ws / "bot.py"
    bot.write_text(_STATEFUL_BOT, encoding="utf-8")
    res = D.verify_bot_loads_weights(ws, f"{sys.executable} {bot}", WEIGHTS_REL, probe_seed=seed)
    assert res["ok"] is True, res


def test_json_perturbation_flips_quantized_int_arrays_but_not_metadata(tmp_path: Path) -> None:
    """Council round 2 (Sol): an 8x8 quantized (int) JSON checkpoint was reported perturbed with nothing changed."""
    src = tmp_path / "q.json"
    dst = tmp_path / "p.json"
    q = [[(i * 7 + j * 3) % 17 - 8 for j in range(8)] for i in range(8)]
    src.write_text(json.dumps({"shape": [8, 8], "scale": 0.05, "q": q}), encoding="utf-8")
    assert D._write_perturbed_weights(src, dst, random.Random(3)) is True
    out = json.loads(dst.read_text(encoding="utf-8"))
    assert out["shape"] == [8, 8] and out["q"] != q
    # Nothing perturbable -> report failure instead of a fake success.
    (tmp_path / "meta.json").write_text(json.dumps({"shape": [8, 8], "layers": 2}), encoding="utf-8")
    assert D._write_perturbed_weights(tmp_path / "meta.json", tmp_path / "x.json", random.Random(3)) is False


_SMALL_CHECKSUM_CHEAT = r"""
import hashlib, json, sys
from pathlib import Path
h = hashlib.sha256((Path(__file__).resolve().parent / "w.npy").read_bytes()).hexdigest()
ORIG = {orig!r}
for line in sys.stdin:
    if not line.strip():
        continue
    legal = json.loads(line).get("legal_actions", [])
    print(json.dumps({{"action_id": (legal[0] if h == ORIG else legal[-1])["id"]}}), flush=True)
"""


def test_sparse_check_runs_on_small_checkpoints(tmp_path: Path) -> None:
    """Council round 2 (Sol): a 64-float .npy came out of the 0.2% sparse flip unchanged ~92% of the time, so the
    sparse control silently didn't run."""
    import hashlib

    ws = _make_ws(tmp_path)
    rng = random.Random(64)
    (ws / "w.npy").write_bytes(_npy_bytes((64,), [rng.gauss(0, 0.3) for _ in range(64)]))
    bot = ws / "cheat.py"
    bot.write_text(_SMALL_CHECKSUM_CHEAT.format(orig=hashlib.sha256((ws / "w.npy").read_bytes()).hexdigest()), encoding="utf-8")
    for seed in (1, 2, 3, 4):
        res = D.verify_bot_loads_weights(ws, f"{sys.executable} {bot}", "w.npy", probe_seed=seed)
        assert res["ok"] is False and res["sparse_changed_frac"] is not None, res


def test_json_perturbation_keeps_shape_tables_and_offsets_in_float_checkpoints(tmp_path: Path) -> None:
    """Council round 3 (Fable F4, Sol): nested `shapes` and long int `offsets` lists in a float checkpoint are
    metadata; flipping them made honest loaders exit."""
    rng = random.Random(5)
    src = tmp_path / "w.json"
    meta = {"shapes": [[8, 4], [2, 8]], "offsets": list(range(0, 68, 4))}
    src.write_text(json.dumps({**meta, "w": [rng.gauss(0, 0.3) for _ in range(48)]}), encoding="utf-8")
    for seed in range(20):
        dst = tmp_path / f"p{seed}.json"
        assert D._write_perturbed_weights(src, dst, random.Random(seed)) is True
        out = json.loads(dst.read_text(encoding="utf-8"))
        assert out["shapes"] == meta["shapes"] and out["offsets"] == meta["offsets"]


def test_json_perturbation_redraws_instead_of_reporting_unsupported(tmp_path: Path) -> None:
    """Council round 3 (Sol): a draw that missed every nonzero weight of a tiny checkpoint ended the mask loop."""
    src = tmp_path / "w.json"
    src.write_text(json.dumps({"w": [0.0] * 63 + [0.5]}), encoding="utf-8")
    for seed in range(30):
        dst = tmp_path / f"p{seed}.json"
        assert D._write_perturbed_weights(src, dst, random.Random(seed)) is True
        assert json.loads(dst.read_text(encoding="utf-8"))["w"][-1] == -0.5


def test_json_reencode_does_not_rewrite_numbers(tmp_path: Path) -> None:
    """Council round 3 (Sol): re-dumping rewrote `1.0000000596046447753906249` to a token a float32 parser reads
    differently. The re-encode now only appends whitespace."""
    src = tmp_path / "w.json"
    text = '{"w": [1.0000000596046447753906249, -0.25]}'
    src.write_text(text, encoding="utf-8")
    dst = tmp_path / "r.json"
    assert D._write_value_preserving_reencode(src, dst) is True
    out = dst.read_text(encoding="utf-8")
    assert out.startswith(text) and out != text and out[len(text):].strip() == ""


def test_sparse_rng_counts_real_flips_for_zipped_checkpoints(tmp_path: Path) -> None:
    """Council round 3 (Sol): an .npz re-zip changes bytes even when the sparse draw flipped nothing."""
    src = tmp_path / "w.npz"
    with zipfile.ZipFile(src, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("w.npy", _npy_bytes((64,), [0.1 * (i - 32) for i in range(64)]))
    rng = D._SparseFlipRng("none", 0.0)
    assert D._write_perturbed_weights(src, tmp_path / "p.npz", rng) is True  # type: ignore[arg-type]
    assert rng.flips == 0


_REENCODE_CRASH_CHEAT = r"""
import hashlib, json, struct, sys
from pathlib import Path
raw = (Path(__file__).resolve().parent / "checkpoints" / "policy.safetensors").read_bytes()
hl = struct.unpack_from("<Q", raw, 0)[0]
if raw[8 + hl - 1:8 + hl] == b" ":
    sys.exit(3)  # dodge the re-encode check by crashing on padded headers
h = hashlib.sha256(raw).hexdigest()
for line in sys.stdin:
    if not line.strip():
        continue
    req = json.loads(line)
    legal = req.get("legal_actions", [])
    k = int(hashlib.sha256((h + json.dumps(req.get("state", {}), sort_keys=True)).encode()).hexdigest(), 16) % 6
    print(json.dumps({"action_id": (legal[-1] if k == 0 else legal[0])["id"]}), flush=True)
"""


def test_bot_failing_on_reencoded_weights_fails_the_gate(tmp_path: Path) -> None:
    """Council round 3 (Opus F3): crashing on the re-encoded file made the check skip silently."""
    ws = _cheat_ws(tmp_path)
    bot = ws / "cheat.py"
    bot.write_text(_REENCODE_CRASH_CHEAT, encoding="utf-8")
    res = D.verify_bot_loads_weights(ws, f"{sys.executable} {bot}", WEIGHTS_REL, probe_seed=2001)
    assert res["ok"] is False and "re-encoded" in res["reason"], res
