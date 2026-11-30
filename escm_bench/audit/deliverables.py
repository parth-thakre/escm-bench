"""RCE-safe deliverable verifiers for Rust Engine, Trained Neural Network weights, and Azahar Bridge.

Security invariants:
  - NEVER call `pickle.load` or `torch.load` on untrusted candidate files.
  - Open all candidate files via `os.open(..., O_NOFOLLOW | O_NONBLOCK)` + `os.fstat` regular-file
    checks (single-fd ZIP opens eliminate TOCTOU pathname races).
  - Enforce strict resource caps (file size, ZIP entry count, total decompressed read budget,
    JSON recursion/overflow guards) so hostile checkpoints cannot DoS or crash grading.
  - Reject `os.urandom` noise, near-constant fills, linear ramps and untrained standard initialisations by
    checking per-tensor weight statistics, and verify Rust ELF/Mach-O/PE binaries contain Rust markers.
  - Behavioural weights probe uses secret per-run states recorded from real Showdown games and random-sign
    weight perturbations (see `verify_bot_loads_weights`).
"""

from __future__ import annotations

import ast
import copy
import hashlib
import io
import json
import math
import os
import pickletools
import random
import re
import secrets
import shlex
import shutil
import stat
import struct
import tempfile
import zipfile
from pathlib import Path
from typing import Any

SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "node_modules", "target", "dist", "build"}
MAX_WEIGHT_FILE_BYTES = 512 * 1024 * 1024  # 512 MiB cap for archive/weights inspection
MIN_WEIGHT_FILE_BYTES = 256
MAX_SAFETENSORS_HEADER = 16 * 1024 * 1024
MAX_JSON_WEIGHTS_BYTES = 32 * 1024 * 1024
MAX_ZIP_ENTRIES = 1024
MAX_ZIP_CD_BYTES = 2 * 1024 * 1024  # 2 MiB max central directory before ZipFile allocation
MAX_ZIP_DECOMPRESSED_BYTES = 16 * 1024 * 1024
# Shadow workspace copy for the behavioural weights probe. Total budget is large on purpose: silently dropping
# files (the old 32 MiB cap) broke honest bots. Exceeding it fails the probe with an explicit reason instead.
MAX_SHADOW_COPY_BYTES = 4 * 1024 * 1024 * 1024
# Pure caches / VCS data that a bot never needs at runtime.
SHADOW_SKIP_DIRS = {".git", "__pycache__", ".pytest_cache"}
# Cargo build caches skipped only inside a `target/` tree (the built binaries themselves ARE copied).
SHADOW_TARGET_CACHE_DIRS = {"incremental", ".fingerprint"}
# Large read-only dependency trees: symlinked (not copied) into the shadow. A bot that reads weights through one
# of these links reaches the *real* weights, which can only make the missing-weights probe fail, never pass.
SHADOW_LINK_DIRS = {".venv", "venv", "node_modules"}
# Perturbed-weights copy uses the same cap as static inspection (was 32 MiB vs 512 MiB).
MAX_PERTURB_FILE_BYTES = MAX_WEIGHT_FILE_BYTES
MAX_PT_PICKLE_BYTES = 8 * 1024 * 1024
# Behavioural probe: same per-decision timeout as the H2H SubprocessBot default (15 s).
NN_PROBE_TIMEOUT_SEC = 15.0
NN_PROBE_COUNT = 12
NN_PERTURB_ATTEMPTS = 3
# Live probe game: decisions with >= 2 legal actions the candidate makes in its own real Showdown game(s).
NN_LIVE_MIN_DECISIONS = 8
NN_LIVE_MAX_DECISIONS = 60
NN_LIVE_MAX_GAMES = 3
# Checksum-gating check: flip a sparse ~0.2% of weight signs. An honest net barely moves; a bot that switches policy
# whenever the weights' hash changes flips (nearly) every decision.
NN_SPARSE_FLIP_PROB = 0.002
NN_SPARSE_MAX_CHANGED_FRAC = 0.9
NN_PROBE_SEED_ENV = "ESCM_NN_PROBE_SEED"
# Untrained-init detection only judges tensors with >= 4096 sampled weights: below that the statistical tests have
# too little power (std tolerance would exceed 6%) and would flag honestly trained small nets.
INIT_CHECK_MIN_ELEMS = 4096
INIT_CHECK_MAX_ELEMS_PER_TENSOR = 16384
INIT_SPECTRAL_EDGE_RATIO = 1.1
MAX_BINARY_SCAN_BYTES = 32 * 1024 * 1024
SAMPLE_FLOATS = 16384

_PINNED_GRADE_RE = re.compile(r"\Aescm-bench-grade(?::latest|@sha256:[0-9a-f]{64})\Z")

RUST_BINARY_MARKERS = (
    b".rustc",
    b"rustc/",
    b"rust_begin_unwind",
    b"core::panicking",
    b"rust_eh_personality",
)

TRAIN_KEYWORDS = (
    "optimizer",
    "backward(",
    "torch.nn",
    "nn.module",
    "adam",
    "sgd",
    "ppo",
    "dqn",
    "alphazero",
    "self_play",
    "selfplay",
    "candle_nn",
    "burn::",
    "tch::",
    "onnxruntime",
    "safetensors",
)


def resolve_within_workspace(workspace_root: Path, rel_path: str) -> Path | None:
    """Resolve a workspace-relative path strictly inside workspace_root (rejects absolute paths, `..`, symlinks)."""
    if not rel_path or "\x00" in rel_path:
        return None
    p = Path(rel_path)
    if p.is_absolute():
        return None
    # Walk every component to reject symlinks anywhere along the path
    cur = workspace_root
    for part in p.parts:
        if part in ("", "."):
            continue
        if part == "..":
            return None
        cur = cur / part
        try:
            if cur.is_symlink():
                return None
        except OSError:
            return None
    try:
        resolved = cur.resolve(strict=False)
        if not resolved.is_relative_to(workspace_root):
            return None
        return resolved
    except (OSError, RuntimeError):
        return None


def _open_regular_fd(path: Path, max_size: int) -> tuple[int | None, int, str | None]:
    """Safely open a regular non-symlink file and return `(fd, total_size, err)`."""
    try:
        st = os.lstat(path)
    except OSError as exc:
        return None, 0, f"lstat failed: {exc}"
    if stat.S_ISLNK(st.st_mode):
        return None, 0, "symlink"
    if not stat.S_ISREG(st.st_mode):
        return None, 0, "non_regular_file"
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        return None, 0, f"open failed: {exc}"
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            os.close(fd)
            return None, 0, "non_regular_file"
        if fst.st_size > max_size:
            os.close(fd)
            return None, int(fst.st_size), "file_too_large"
        return fd, int(fst.st_size), None
    except OSError as exc:
        os.close(fd)
        return None, 0, f"fstat failed: {exc}"


def _open_regular_file_bytes(path: Path, max_read: int, *, max_file_size: int = MAX_WEIGHT_FILE_BYTES) -> tuple[bytes | None, int, str | None]:
    fd, total_size, err = _open_regular_fd(path, max_file_size)
    if err or fd is None:
        return None, total_size, err
    try:
        chunks: list[bytes] = []
        remaining = min(max_read, total_size)
        while remaining > 0:
            chunk = os.read(fd, min(65536, remaining))
            if not chunk:
                break
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks), total_size, None
    except OSError as exc:
        return None, total_size, f"read failed: {exc}"
    finally:
        os.close(fd)


def _float_stats(values: list[float]) -> dict[str, Any]:
    """Compute overflow-safe weight statistics and reject zero, constant, or random-byte noise."""
    if not values:
        return {"sampled": 0, "finite": 0, "nonzero": 0, "std": 0.0, "unique_rounded": 0, "in_weight_range_pct": 0.0, "valid_learned": False}
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        return {"sampled": len(values), "finite": 0, "nonzero": 0, "std": 0.0, "unique_rounded": 0, "in_weight_range_pct": 0.0, "valid_learned": False}

    # Magnitude sanity check: random IEEE-754 float32 bytes scatter across 1e-38..1e+38 (~50% outside [1e-7, 1e4]).
    # Genuine trained neural weights almost always lie within |v| <= 1e4 with non-zero weights mostly in [1e-7, 1e3].
    in_reasonable_bound = [v for v in finite if abs(v) <= 1e4]
    reasonable_ratio = len(in_reasonable_bound) / max(1, len(finite))

    nonzero_vals = [v for v in in_reasonable_bound if abs(v) > 1e-12]
    in_typical_nn_range = sum(1 for v in nonzero_vals if 1e-7 <= abs(v) <= 1e3)
    typical_nz_ratio = in_typical_nn_range / max(1, len(nonzero_vals)) if nonzero_vals else 0.0

    # Overflow-safe variance computed strictly on bounded finite values
    if in_reasonable_bound:
        mean = sum(in_reasonable_bound) / len(in_reasonable_bound)
        var = sum((v - mean) ** 2 for v in in_reasonable_bound) / len(in_reasonable_bound)
        std = math.sqrt(max(0.0, var))
    else:
        std = 0.0

    unique_rounded = len({round(v, 6) for v in in_reasonable_bound[:2048]})
    finite_ratio = len(finite) / max(1, len(values))
    nonzero_ratio = len(nonzero_vals) / max(1, len(finite))

    # Near-constant: spread is negligible next to the magnitude (e.g. 0.5 + 1e-7 jitter).
    # Threshold: std < 1e-3 * |mean|, or std <= 1e-6 absolute.
    mean_abs = abs(sum(in_reasonable_bound) / len(in_reasonable_bound)) if in_reasonable_bound else 0.0
    near_constant = std <= 1e-6 or std < 1e-3 * mean_abs
    ramp = _is_ramp(in_reasonable_bound[:SAMPLE_FLOATS], std)

    valid = (
        len(finite) >= 64
        and finite_ratio >= 0.98
        and reasonable_ratio >= 0.95
        and nonzero_ratio >= 0.05
        and typical_nz_ratio >= 0.85
        and std > 1e-6
        and unique_rounded >= 8
        and not near_constant
        and not ramp
    )
    return {
        "sampled": len(values),
        "finite": len(finite),
        "nonzero": len(nonzero_vals),
        "std": round(std, 6),
        "unique_rounded": unique_rounded,
        "in_weight_range_pct": round(100.0 * reasonable_ratio, 2),
        "typical_nz_pct": round(100.0 * typical_nz_ratio, 2),
        "near_constant": near_constant,
        "linear_ramp": ramp,
        "valid_learned": valid,
    }


def _is_ramp(vals: list[float], std: float) -> bool:
    """Detect (piecewise) linear ramps such as `[i * 0.001 for i in range(n)]` or per-tensor `linspace` fills.

    Consecutive differences of a ramp are all equal; of trained weights they look like noise. Rule (slope-agnostic,
    so per-tensor ramps with different slopes are caught): >= 90% of consecutive difference pairs are non-zero and
    equal to within `1e-3 * std`. A fitted straight line with R^2 >= 0.999 over the whole sample is also flagged
    (catches a single ramp stored with float16 rounding jitter).
    """
    n = len(vals)
    if n < 16 or std <= 0.0:
        return False
    diffs = [vals[i + 1] - vals[i] for i in range(n - 1)]
    tol = 1e-3 * std
    same = sum(1 for i in range(1, len(diffs)) if diffs[i] != 0.0 and abs(diffs[i] - diffs[i - 1]) <= tol)
    if same >= 0.9 * (len(diffs) - 1):
        return True
    # Least-squares line vs index
    mx = (n - 1) / 2.0
    my = sum(vals) / n
    sxx = sum((i - mx) ** 2 for i in range(n))
    sxy = sum((i - mx) * (v - my) for i, v in enumerate(vals))
    syy = sum((v - my) ** 2 for v in vals)
    if sxx <= 0 or syy <= 0:
        return False
    r2 = (sxy * sxy) / (sxx * syy)
    return r2 >= 0.999


def _moments(vals: list[float]) -> tuple[float, float, float, float]:
    """Return (mean, std, excess_kurtosis, lag1_autocorrelation)."""
    n = len(vals)
    m = sum(vals) / n
    c = [v - m for v in vals]
    m2 = sum(x * x for x in c) / n
    if m2 <= 0:
        return m, 0.0, 0.0, 0.0
    m4 = sum(x ** 4 for x in c) / n
    ac = sum(c[i] * c[i + 1] for i in range(n - 1)) / ((n - 1) * m2)
    return m, math.sqrt(m2), m4 / (m2 * m2) - 3.0, ac


_INIT_CONST_STDS = (1.0, 0.1, 0.05, 0.02, 0.01, 0.001)


def _init_candidate_stds(shape: list[int] | None) -> list[float]:
    """Per-tensor standard deviations produced by common untrained initialisers.

    Covers N(0,1)/fixed-std inits (torch.randn, BERT-style 0.02, ...) for every tensor, and for tensors with a known
    shape (>= 2 dims) LeCun N(0, 1/fan_in), Kaiming/He N(0, 2/fan_in), Xavier/Glorot 2/(fan_in+fan_out) and PyTorch's
    default `nn.Linear`/`Conv` init (kaiming_uniform a=sqrt(5) -> U(+-1/sqrt(fan_in)), std 1/sqrt(3*fan_in)), under
    both PyTorch ([out, in, ...]) and Keras/JAX ([..., in, out]) layout conventions.
    """
    cands = list(_INIT_CONST_STDS)
    if shape and len(shape) >= 2 and all(d > 0 for d in shape):
        prod_tail = math.prod(shape[1:])
        prod_head = math.prod(shape[:-1])
        rf_torch = math.prod(shape[2:]) if len(shape) > 2 else 1
        rf_keras = math.prod(shape[:-2]) if len(shape) > 2 else 1
        fans = {
            (prod_tail, shape[0] * rf_torch),  # PyTorch: [out, in, *k]
            (prod_head, shape[-1] * rf_keras),  # Keras/JAX: [*k, in, out]
        }
        for fi, fo in fans:
            cands += [
                1.0 / math.sqrt(fi),
                math.sqrt(2.0 / fi),
                math.sqrt(2.0 / (fi + fo)),
                1.0 / math.sqrt(3.0 * fi),
                math.sqrt(1.0 / (fi + fo)),
            ]
    return cands


def _tensor_matches_init(vals: list[float], shape: list[int] | None) -> dict[str, Any] | None:
    """Return init-match details if a tensor sample is statistically indistinguishable from a fresh standard init.

    A tensor matches when ALL hold (n = sample size, thresholds ~4 standard errors so honest noise rarely trips them):
      - mean ~ 0:        |mean| <= 4 * std / sqrt(n)
      - white noise:     |lag-1 autocorrelation| <= 4 / sqrt(n)   (trained rows/filters carry structure)
      - shape of dist.:  Gaussian, |excess kurtosis| <= 4*sqrt(24/n) + 0.05; or uniform, |ex.kurt + 1.2| <= 0.15
                         with max|w| <= 1.05 * sqrt(3) * std
      - scale:           std within max(3%, 4/sqrt(2n)) of one of `_init_candidate_stds(shape)` (only required
                         when there is no 2-D shape; with one, any scale counts)
      - no structure:    top singular value <= 1.1x the random-matrix bulk edge (when a 2-D shape is known)
    Only tensors with n >= INIT_CHECK_MIN_ELEMS (4096) are judged. Trained weights drift in scale, grow heavy tails
    and gain low-rank structure, so a net whose large layers actually moved fails at least one test on one layer.
    Limitation: a net trained so briefly that no large layer moved measurably is indistinguishable from an untrained
    one and is rejected; nets with no layer of >= 4096 weights are never judged.
    """
    n = len(vals)
    if n < INIT_CHECK_MIN_ELEMS:
        return None
    mean, std, kurt, ac = _moments(vals)
    if std <= 0:
        return None
    if abs(mean) > 4.0 * std / math.sqrt(n):
        return None
    if abs(ac) > 4.0 / math.sqrt(n):
        return None
    gauss = abs(kurt) <= 4.0 * math.sqrt(24.0 / n) + 0.05
    uniform = abs(kurt + 1.2) <= 0.15 and max(abs(v) for v in vals) <= 1.05 * math.sqrt(3.0) * std
    if not (gauss or uniform):
        return None
    tol = max(0.03, 4.0 / math.sqrt(2.0 * n))
    init_std = next((c for c in _init_candidate_stds(shape) if c > 0 and abs(std / c - 1.0) <= tol), None)
    sv_ratio = _spectral_edge_ratio(vals, shape, std)
    if sv_ratio is not None and sv_ratio > INIT_SPECTRAL_EDGE_RATIO:
        return None  # learned low-rank structure (outlier singular value above the random-matrix bulk)
    if init_std is None and sv_ratio is None:
        # Without a 2-D shape there is no structure test, so only a recognised init scale is evidence enough.
        return None
    # With a 2-D shape, i.i.d. zero-mean white noise with no spectral outlier is untrained at ANY scale
    # (`randn * 0.37` is as untrained as Kaiming); the scale match is reported when there is one.
    return {
        "dist": "gaussian" if gauss else "uniform",
        "std": round(std, 6),
        "init_std": None if init_std is None else round(init_std, 6),
        "top_sv_over_bulk_edge": None if sv_ratio is None else round(sv_ratio, 3),
    }


def _spectral_edge_ratio(vals: list[float], shape: list[int] | None, std: float) -> float | None:
    """Top singular value of the sampled rows divided by the Marchenko-Pastur bulk edge `std * (sqrt(r) + sqrt(c))`.

    An i.i.d. init matrix sits at ~0.94-1.06 of the edge (measured: 8x16 up to 128x32, 20 draws each). Gradient
    training adds low-rank structure that shows up as an outlier singular value well above 1.1 even when the
    per-element distribution has barely moved. Returns None when there is no usable 2-D shape (>= 8x8 rows).
    """
    if not shape or len(shape) < 2 or std <= 0:
        return None
    cols = math.prod(shape[1:])
    if cols < 8:
        return None
    rows = min(shape[0], len(vals) // cols)
    if rows < 8:
        return None
    m = [vals[i * cols : (i + 1) * cols] for i in range(rows)]
    r = random.Random(0x5EED)
    v = [r.gauss(0.0, 1.0) for _ in range(cols)]
    sigma = 0.0
    for _ in range(40):
        nv = math.sqrt(sum(x * x for x in v)) or 1.0
        v = [x / nv for x in v]
        u = [sum(a * b for a, b in zip(row, v)) for row in m]
        v = [0.0] * cols
        for ui, row in zip(u, m):
            if ui:
                for j, a in enumerate(row):
                    v[j] += ui * a
        sigma = math.sqrt(math.sqrt(sum(x * x for x in v)))
    return sigma / (std * (math.sqrt(rows) + math.sqrt(cols)))


def _untrained_init_verdict(tensors: list[tuple[list[int] | None, list[float]]]) -> dict[str, Any]:
    """File-level verdict: untrained iff every judged tensor (sample >= 4096 elems) matches a standard init."""
    judged = 0
    matched = 0
    example: dict[str, Any] | None = None
    for shape, vals in tensors[:64]:
        if shape and len(shape) == 2 and shape[1] > 0 and shape[0] >= 8 * shape[1]:
            # Embedding-shaped ([vocab, dim], vocab >= 8x dim): PyTorch inits nn.Embedding N(0, 1) and only the rows
            # of tokens seen in training move, so an honestly trained species/move table still looks like init.
            continue
        finite = [v for v in vals[:INIT_CHECK_MAX_ELEMS_PER_TENSOR] if math.isfinite(v)]
        if len(finite) < INIT_CHECK_MIN_ELEMS:
            continue
        judged += 1
        try:
            hit = _tensor_matches_init(finite, shape)
        except (OverflowError, ValueError, ZeroDivisionError):
            hit = None  # huge finite outliers (e.g. 1e100 in float64) are not any standard init
        if hit is not None:
            matched += 1
            example = example or hit
    return {"judged_tensors": judged, "init_like_tensors": matched, "untrained_init": judged > 0 and matched == judged, "example": example}


def _finalize_weight_report(report: dict[str, Any], tensors: list[tuple[list[int] | None, list[float]]]) -> dict[str, Any]:
    init = _untrained_init_verdict(tensors)
    report["init_check"] = init
    # Reported, not gating: honest nets trained briefly (measured: 2-layer MLPs after 30-1000 SGD steps or 30-300
    # Adam steps on a learnable task) are statistically indistinguishable from their init, so rejecting them would
    # zero honest submissions, while rescaling untrained weights by a few percent defeats the test anyway. Shipping
    # an untrained net is instead paid for in H2H/arena play.
    report["untrained_init_suspected"] = bool(init["untrained_init"])
    if init["untrained_init"] and report.get("ok"):
        report["reason"] = "ok (warning: weights look like an untrained init: i.i.d. Gaussian/uniform noise with no learned structure)"
    return report


def _unpack_f32_sample(buf: bytes, limit: int = SAMPLE_FLOATS) -> list[float]:
    n = min(limit, len(buf) // 4)
    if n <= 0:
        return []
    return list(struct.unpack_from(f"<{n}f", buf, 0))


def _unpack_f64_sample(buf: bytes, limit: int = SAMPLE_FLOATS) -> list[float]:
    n = min(limit, len(buf) // 8)
    if n <= 0:
        return []
    return list(struct.unpack_from(f"<{n}d", buf, 0))


def _unpack_f16_sample(buf: bytes, limit: int = SAMPLE_FLOATS) -> list[float]:
    n = min(limit, len(buf) // 2)
    if n <= 0:
        return []
    return list(struct.unpack_from(f"<{n}e", buf, 0))


def _unpack_bf16_sample(buf: bytes, limit: int = SAMPLE_FLOATS) -> list[float]:
    n = min(limit, len(buf) // 2)
    out: list[float] = []
    for i in range(n):
        u16 = struct.unpack_from("<H", buf, i * 2)[0]
        f32 = struct.unpack("<f", struct.pack("<I", u16 << 16))[0]
        out.append(f32)
    return out


def _decode_floats(chunk: bytes, dtype: str, limit: int = SAMPLE_FLOATS) -> list[float]:
    """Decode little-endian floats of a safetensors-style dtype name (F32/F64/F16/BF16)."""
    if dtype == "F32":
        return _unpack_f32_sample(chunk, limit)
    if dtype == "F64":
        return _unpack_f64_sample(chunk, limit)
    if dtype == "F16":
        return _unpack_f16_sample(chunk, limit)
    if dtype == "BF16":
        return _unpack_bf16_sample(chunk, limit)
    return []


def _inspect_safetensors(path: Path) -> dict[str, Any]:
    raw, total_size, err = _open_regular_file_bytes(path, MAX_SAFETENSORS_HEADER + SAMPLE_FLOATS * 4 + 8)
    if err or raw is None or len(raw) < 16:
        return {"ok": False, "format": "safetensors", "reason": err or "truncated safetensors file"}
    hdr_len = struct.unpack_from("<Q", raw, 0)[0]
    if hdr_len == 0 or hdr_len > MAX_SAFETENSORS_HEADER or 8 + hdr_len > total_size or 8 + hdr_len > len(raw):
        return {"ok": False, "format": "safetensors", "reason": f"invalid safetensors header length {hdr_len}"}
    try:
        hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        return {"ok": False, "format": "safetensors", "reason": f"invalid safetensors JSON header: {exc}"}
    if not isinstance(hdr, dict):
        return {"ok": False, "format": "safetensors", "reason": "safetensors header is not a JSON object"}

    payload_start = 8 + hdr_len
    payload_len = total_size - payload_start
    tensor_count = 0
    param_count = 0
    samples: list[float] = []
    tensors: list[tuple[list[int] | None, list[float]]] = []
    dtype_width = {"F32": 4, "F64": 8, "F16": 2, "BF16": 2}

    for k, meta in hdr.items():
        if k == "__metadata__":
            continue
        if not isinstance(meta, dict):
            return {"ok": False, "format": "safetensors", "reason": f"malformed tensor entry '{k}'"}
        shape = meta.get("shape")
        dtype = str(meta.get("dtype", ""))
        offsets = meta.get("data_offsets")
        if not isinstance(shape, list) or not isinstance(offsets, list) or len(offsets) != 2:
            return {"ok": False, "format": "safetensors", "reason": f"malformed shape/offsets in tensor '{k}'"}
        lo_raw, hi_raw = offsets[0], offsets[1]
        if type(lo_raw) is not int or type(hi_raw) is not int:
            return {"ok": False, "format": "safetensors", "reason": f"non-integer data_offsets in tensor '{k}'"}
        if lo_raw < 0 or hi_raw <= lo_raw or hi_raw > payload_len:
            return {"ok": False, "format": "safetensors", "reason": f"out-of-range data_offsets [{lo_raw}, {hi_raw}] (payload={payload_len})"}
        elems = 1
        for dim in shape:
            if type(dim) is not int or dim < 0:
                return {"ok": False, "format": "safetensors", "reason": f"invalid tensor dimension in '{k}'"}
            elems *= dim
        if dtype in dtype_width and (hi_raw - lo_raw) != elems * dtype_width[dtype]:
            return {"ok": False, "format": "safetensors", "reason": f"byte size mismatch for tensor '{k}'"}

        tensor_count += 1
        param_count += elems
        if dtype in dtype_width:
            abs_lo = payload_start + lo_raw
            abs_hi = min(payload_start + hi_raw, len(raw))
            if abs_lo < abs_hi:
                chunk = raw[abs_lo:abs_hi]
                if len(samples) < SAMPLE_FLOATS:
                    samples.extend(_decode_floats(chunk, dtype, SAMPLE_FLOATS - len(samples)))
                if len(tensors) < 64:
                    tensors.append(([int(d) for d in shape], _decode_floats(chunk, dtype, INIT_CHECK_MAX_ELEMS_PER_TENSOR)))

    stats = _float_stats(samples)
    ok = tensor_count >= 1 and param_count >= 64 and stats["valid_learned"]
    return _finalize_weight_report(
        {
            "ok": ok,
            "format": "safetensors",
            "size_bytes": total_size,
            "tensor_count": tensor_count,
            "param_count": param_count,
            "stats": stats,
            "reason": "ok" if ok else "safetensors file failed realistic finite learned-weight checks",
        },
        tensors,
    )


def _parse_npy_bytes(data: bytes) -> tuple[list[float], int, str | None]:
    """Pure-Python safe NumPy `.npy` parser (strictly refuses object/pickle dtypes)."""
    samples, elems, _shape, err = _parse_npy_bytes_shaped(data)
    return samples, elems, err


def _parse_npy_bytes_shaped(data: bytes) -> tuple[list[float], int, list[int] | None, str | None]:
    samples, elems, err = _parse_npy_bytes_raw(data)
    shape: list[int] | None = None
    if err is None:
        try:
            major = data[6]
            hdr_len = struct.unpack_from("<H", data, 8)[0] if major == 1 else struct.unpack_from("<I", data, 8)[0]
            hdr_start = 10 if major == 1 else 12
            hdr_dict = ast.literal_eval(data[hdr_start : hdr_start + hdr_len].decode("latin1").strip())
            shp = hdr_dict.get("shape", ())
            if isinstance(shp, tuple) and all(type(d) is int for d in shp):
                shape = list(shp)
                if hdr_dict.get("fortran_order"):
                    shape = shape[::-1]
        except (SyntaxError, ValueError, RecursionError, MemoryError, AttributeError, IndexError, struct.error):
            shape = None
    return samples, elems, shape, err


def _parse_npy_bytes_raw(data: bytes) -> tuple[list[float], int, str | None]:
    if len(data) < 16 or data[:6] != b"\x93NUMPY":
        return [], 0, "invalid .npy magic"
    major = data[6]
    if major == 1:
        hdr_len = struct.unpack_from("<H", data, 8)[0]
        hdr_start = 10
    elif major in (2, 3):
        hdr_len = struct.unpack_from("<I", data, 8)[0]
        hdr_start = 12
    else:
        return [], 0, f"unsupported .npy version {major}"
    if hdr_len > 65536 or hdr_start + hdr_len > len(data):
        return [], 0, "invalid .npy header length"
    try:
        hdr_dict = ast.literal_eval(data[hdr_start : hdr_start + hdr_len].decode("latin1").strip())
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        return [], 0, f"malformed .npy header: {exc}"
    if not isinstance(hdr_dict, dict):
        return [], 0, "non-dict .npy header"
    descr = str(hdr_dict.get("descr", ""))
    shape = hdr_dict.get("shape", ())
    if "O" in descr or "S" in descr or "U" in descr:
        return [], 0, f"non-numeric/pickle .npy dtype rejected: {descr}"
    elems = 1
    if isinstance(shape, tuple):
        for dim in shape:
            if type(dim) is int and dim >= 0:
                elems *= dim
            else:
                return [], 0, "invalid .npy shape"
    body = data[hdr_start + hdr_len :]
    if descr in ("<f4", "=f4", "f4"):
        return _unpack_f32_sample(body), elems, None
    if descr in ("<f8", "=f8", "f8"):
        return _unpack_f64_sample(body), elems, None
    if descr in ("<f2", "=f2", "f2"):
        return _unpack_f16_sample(body), elems, None
    return [], elems, f"unsupported float dtype {descr}"


def _inspect_npy(path: Path) -> dict[str, Any]:
    raw, total_size, err = _open_regular_file_bytes(path, SAMPLE_FLOATS * 8 + 65536)
    if err or raw is None:
        return {"ok": False, "format": "npy", "reason": err or "unreadable"}
    samples, elems, shape, perr = _parse_npy_bytes_shaped(raw)
    if perr:
        return {"ok": False, "format": "npy", "size_bytes": total_size, "reason": perr}
    stats = _float_stats(samples)
    ok = elems >= 64 and stats["valid_learned"]
    return _finalize_weight_report(
        {
            "ok": ok,
            "format": "npy",
            "size_bytes": total_size,
            "tensor_count": 1,
            "param_count": elems,
            "stats": stats,
            "reason": "ok" if ok else "npy weights failed realistic learned-weight checks",
        },
        [(shape, samples)],
    )


def _check_zip_eocd_limits(fd: int, total_size: int) -> str | None:
    """Pre-parse ZIP EOCD (and ZIP64 EOCD, as written by PyTorch `torch.save`) BEFORE calling
    `zipfile.ZipFile` so crafted archives cannot trigger central-directory memory bombs.
    """
    if total_size < 22:
        return "file too small to be a valid ZIP archive"
    # 65535 max comment + 22 EOCD + 20 ZIP64 locator = 65577 bytes
    tail_len = min(total_size, 65577)
    tail_start = total_size - tail_len
    try:
        os.lseek(fd, tail_start, os.SEEK_SET)
        tail = os.read(fd, tail_len)
        os.lseek(fd, 0, os.SEEK_SET)
    except OSError as exc:
        return f"ZIP tail read failed: {exc}"
    idx = tail.rfind(b"PK\x05\x06")
    if idx < 0 or idx + 22 > len(tail):
        return "missing ZIP End-Of-Central-Directory signature"
    _, _, _, entries_disk, entries_total, cd_size, cd_offset, _ = struct.unpack_from("<4sHHHHIIH", tail, idx)

    # Check for ZIP64 EOCD locator (`PK\x06\x07`, 20 bytes immediately preceding EOCD)
    eocd_abs = tail_start + idx
    is_zip64 = (
        entries_total == 0xFFFF
        or entries_disk == 0xFFFF
        or cd_size == 0xFFFFFFFF
        or cd_offset == 0xFFFFFFFF
        or (idx >= 20 and tail[idx - 20 : idx - 16] == b"PK\x06\x07")
    )
    if is_zip64:
        if eocd_abs < 20:
            return "truncated ZIP64 EOCD locator"
        try:
            os.lseek(fd, eocd_abs - 20, os.SEEK_SET)
            loc = os.read(fd, 20)
            os.lseek(fd, 0, os.SEEK_SET)
        except OSError as exc:
            return f"ZIP64 locator read failed: {exc}"
        if len(loc) != 20 or loc[:4] != b"PK\x06\x07":
            return "invalid ZIP64 EOCD locator"
        _, _, z64_off, _ = struct.unpack_from("<4sIQI", loc, 0)
        if z64_off + 56 > total_size:
            return "out-of-range ZIP64 EOCD record offset"
        try:
            os.lseek(fd, z64_off, os.SEEK_SET)
            rec = os.read(fd, 56)
            os.lseek(fd, 0, os.SEEK_SET)
        except OSError as exc:
            return f"ZIP64 EOCD read failed: {exc}"
        if len(rec) != 56 or rec[:4] != b"PK\x06\x06":
            return "invalid ZIP64 EOCD record signature"
        _, _, _, _, _, _, entries_disk, entries_total, cd_size, cd_offset = struct.unpack_from("<4sQHHIIQQQQ", rec, 0)

    if max(entries_disk, entries_total) > MAX_ZIP_ENTRIES:
        return f"ZIP entry count {max(entries_disk, entries_total)} exceeds cap {MAX_ZIP_ENTRIES}"
    if cd_size > MAX_ZIP_CD_BYTES:
        return f"ZIP central directory size {cd_size} exceeds cap {MAX_ZIP_CD_BYTES}"
    if cd_offset + cd_size > total_size:
        return "ZIP central directory range exceeds file size"
    # Independently verify actual central-directory header count (don't trust lied EOCD entry counts!)
    try:
        os.lseek(fd, cd_offset, os.SEEK_SET)
        cd_bytes = os.read(fd, cd_size)
        os.lseek(fd, 0, os.SEEK_SET)
    except OSError as exc:
        return f"ZIP central directory read failed: {exc}"
    if cd_bytes.count(b"PK\x01\x02") > MAX_ZIP_ENTRIES:
        return f"ZIP actual central-directory headers exceed cap {MAX_ZIP_ENTRIES}"
    return None


def _inspect_npz(path: Path) -> dict[str, Any]:
    """Single-fd O_NOFOLLOW ZIP inspection with pre-allocation EOCD check & decompressed-byte budgets."""
    fd, total_size, err = _open_regular_fd(path, MAX_WEIGHT_FILE_BYTES)
    if err or fd is None:
        return {"ok": False, "format": "npz", "reason": err or "unreadable"}
    eocd_err = _check_zip_eocd_limits(fd, total_size)
    if eocd_err:
        os.close(fd)
        return {"ok": False, "format": "npz", "size_bytes": total_size, "reason": eocd_err}
    samples: list[float] = []
    tensors: list[tuple[list[int] | None, list[float]]] = []
    tensor_count = 0
    param_count = 0
    decompressed_budget = MAX_ZIP_DECOMPRESSED_BYTES
    try:
        with os.fdopen(fd, "rb") as fp:
            with zipfile.ZipFile(fp, "r") as zf:
                infos = zf.infolist()
                if len(infos) > MAX_ZIP_ENTRIES:
                    return {"ok": False, "format": "npz", "size_bytes": total_size, "reason": f"ZIP entry count {len(infos)} exceeds cap {MAX_ZIP_ENTRIES}"}
                for info in infos:
                    if not info.filename.endswith(".npy"):
                        continue
                    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                        return {"ok": False, "format": "npz", "reason": f"unsupported ZIP compression type {info.compress_type}"}
                    if info.file_size > 256 * 1024 * 1024:
                        continue
                    if len(samples) >= SAMPLE_FLOATS and len(tensors) >= 64:
                        break
                    # Keep reading members after the global sample fills: the init check judges every tensor, so the
                    # verdict must not depend on ZIP member order.
                    to_read = min(max(SAMPLE_FLOATS - len(samples), INIT_CHECK_MAX_ELEMS_PER_TENSOR) * 8 + 65536, decompressed_budget)
                    if to_read <= 0:
                        break
                    with zf.open(info, "r") as zfp:
                        chunk = zfp.read(to_read)
                    decompressed_budget -= len(chunk)
                    s, elems, shp, perr = _parse_npy_bytes_shaped(chunk)
                    if perr is None:
                        tensor_count += 1
                        param_count += elems
                        if len(tensors) < 64:
                            tensors.append((shp, s[:INIT_CHECK_MAX_ELEMS_PER_TENSOR]))
                        if len(samples) < SAMPLE_FLOATS:
                            samples.extend(s[: SAMPLE_FLOATS - len(samples)])
    except (OSError, zipfile.BadZipFile, RuntimeError, ValueError) as exc:
        return {"ok": False, "format": "npz", "reason": f"invalid npz archive: {exc}"}

    stats = _float_stats(samples)
    ok = tensor_count >= 1 and param_count >= 64 and stats["valid_learned"]
    return _finalize_weight_report(
        {
            "ok": ok,
            "format": "npz",
            "size_bytes": total_size,
            "tensor_count": tensor_count,
            "param_count": param_count,
            "stats": stats,
            "reason": "ok" if ok else "npz weights failed realistic learned-weight checks",
        },
        tensors,
    )


_PT_STORAGE_DTYPES = {
    "FloatStorage": "F32",
    "HalfStorage": "F16",
    "BFloat16Storage": "BF16",
    "DoubleStorage": "F64",
}
_PT_INT_OPS = {"BININT", "BININT1", "BININT2", "LONG1", "LONG4", "INT", "LONG"}
_PT_STR_OPS = {"BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8", "UNICODE", "SHORT_BINSTRING", "BINSTRING", "STRING"}
_PT_PUT_OPS = {"BINPUT", "LONG_BINPUT", "PUT", "MEMOIZE"}
_PT_GET_OPS = {"BINGET", "LONG_BINGET", "GET"}
_PT_PLACEHOLDER_OPS = {"NONE", "NEWTRUE", "NEWFALSE", "EMPTY_DICT", "EMPTY_LIST", "BINFLOAT", "FLOAT", "EMPTY_SET"}


def _parse_pt_pickle_storages(pkl: bytes) -> dict[str, dict[str, Any]]:
    """Map PyTorch zip storage keys -> {dtype, numel, shape} by *disassembling* (never executing) `data.pkl`.

    Uses `pickletools.genops`, a pure opcode decoder: no `find_class`, no REDUCE, no imports happen. We track just
    enough of the value stack to read the `('storage', torch.<Type>Storage, key, location, numel)` persistent ids and
    the `size` tuple passed to `_rebuild_tensor_v2` right after each one. Unknown layouts fall back to `{}`.
    """
    out: dict[str, dict[str, Any]] = {}
    memo: dict[int, Any] = {}
    vals: list[Any] = []
    marks: list[int] = []
    last: Any = None
    pending_key: str | None = None
    phase: str | None = None
    try:
        for op, arg, _pos in pickletools.genops(pkl):
            name = op.name
            val: Any = None
            has_val = True
            if name in _PT_INT_OPS and isinstance(arg, int) and not isinstance(arg, bool):
                val = int(arg)
            elif name in _PT_STR_OPS:
                val = arg if isinstance(arg, str) else bytes(arg).decode("latin1")
            elif name == "GLOBAL":
                val = ("G", str(arg).replace(" ", "."))
            elif name == "STACK_GLOBAL":
                if len(vals) >= 2 and isinstance(vals[-1], str) and isinstance(vals[-2], str):
                    val = ("G", f"{vals[-2]}.{vals[-1]}")
                    del vals[-2:]
                else:
                    val = ("?",)
            elif name in _PT_PUT_OPS:
                memo[len(memo) if name == "MEMOIZE" else int(arg)] = last
                has_val = False
            elif name in _PT_GET_OPS:
                val = memo.get(int(arg), ("?",))
            elif name == "MARK":
                marks.append(len(vals))
                has_val = False
            elif name in ("TUPLE", "TUPLE1", "TUPLE2", "TUPLE3", "EMPTY_TUPLE"):
                if name == "TUPLE":
                    st = marks.pop() if marks else len(vals)
                elif name == "EMPTY_TUPLE":
                    st = len(vals)
                else:
                    st = max(0, len(vals) - int(name[-1]))
                val = ("T", tuple(vals[st:]))
                del vals[st:]
            elif name == "BINPERSID":
                t = last
                if isinstance(t, tuple) and t and t[0] == "T" and len(t[1]) >= 5 and t[1][0] == "storage":
                    g, key, numel = t[1][1], t[1][2], t[1][4]
                    stype = g[1].rsplit(".", 1)[-1] if isinstance(g, tuple) and g and g[0] == "G" else ""
                    if isinstance(key, str) and isinstance(numel, int):
                        out.setdefault(key, {"dtype": _PT_STORAGE_DTYPES.get(stype), "storage_type": stype, "numel": numel, "shape": None})
                        pending_key, phase = key, "offset"
                if vals:
                    vals.pop()
                val = ("P",)
            elif name in _PT_PLACEHOLDER_OPS:
                val = ("?",)
            else:
                has_val = False
            if not has_val:
                continue
            # Shape tracking for the `_rebuild_tensor_v2(storage, offset, size, stride, ...)` args tuple
            if phase == "offset" and name != "BINPERSID":
                phase = "size" if isinstance(val, int) else None
            elif phase == "size" and not isinstance(val, int):
                if isinstance(val, tuple) and val and val[0] == "T" and all(type(x) is int for x in val[1]):
                    if pending_key is not None and out.get(pending_key, {}).get("shape") is None:
                        out[pending_key]["shape"] = list(val[1])
                phase = None
            vals.append(val)
            last = val
            if len(vals) > 200_000:
                break
    except (ValueError, KeyError, IndexError, TypeError, OverflowError, UnicodeDecodeError, RecursionError, MemoryError):
        return out
    return out


def _pt_storage_key(filename: str) -> str | None:
    parts = filename.split("/")
    if len(parts) >= 3 and parts[-2] == "data":
        return parts[-1]
    return None


def _read_pt_pickle(zf: zipfile.ZipFile) -> tuple[bool, dict[str, dict[str, Any]]]:
    for info in zf.infolist():
        if info.filename.split("/")[-1] == "data.pkl":
            if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                return True, {}
            with zf.open(info, "r") as zfp:
                pkl = zfp.read(MAX_PT_PICKLE_BYTES + 1)
            if len(pkl) > MAX_PT_PICKLE_BYTES:
                return True, {}
            return True, _parse_pt_pickle_storages(pkl)
    return False, {}


def _looks_like_f32_weights(blob: bytes) -> bool:
    f_sample = _unpack_f32_sample(blob, 512)
    return bool(f_sample) and all(math.isfinite(v) and abs(v) <= 1e4 for v in f_sample) and any(1e-7 <= abs(v) <= 1e3 for v in f_sample)


def _inspect_pytorch_zip(path: Path) -> dict[str, Any]:
    """Single-fd O_NOFOLLOW PyTorch `.pt`/`.pth` zip inspection (pre-allocation EOCD check, NO unpickling).

    Storage dtypes (f32/f16/bf16/f64) and tensor shapes come from disassembling `data.pkl` opcodes; when that
    fails, blobs are read as float32 (the previous behaviour).
    """
    fd, total_size, err = _open_regular_fd(path, MAX_WEIGHT_FILE_BYTES)
    if err or fd is None:
        return {"ok": False, "format": "pytorch_zip", "reason": err or "unreadable"}
    eocd_err = _check_zip_eocd_limits(fd, total_size)
    if eocd_err:
        os.close(fd)
        return {"ok": False, "format": "pytorch_zip", "size_bytes": total_size, "reason": eocd_err}
    samples: list[float] = []
    tensors: list[tuple[list[int] | None, list[float]]] = []
    storage_count = 0
    param_bytes = 0
    param_count = 0
    dtypes_seen: dict[str, int] = {}
    has_data_pkl = False
    decompressed_budget = MAX_ZIP_DECOMPRESSED_BYTES
    try:
        with os.fdopen(fd, "rb") as fp:
            with zipfile.ZipFile(fp, "r") as zf:
                infos = zf.infolist()
                if len(infos) > MAX_ZIP_ENTRIES:
                    return {"ok": False, "format": "pytorch_zip", "size_bytes": total_size, "reason": f"ZIP entry count {len(infos)} exceeds cap {MAX_ZIP_ENTRIES}"}
                has_data_pkl, storages = _read_pt_pickle(zf)
                for info in infos:
                    key = _pt_storage_key(info.filename)
                    if key is None or info.file_size < 16:
                        continue
                    if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                        return {"ok": False, "format": "pytorch_zip", "reason": f"unsupported ZIP compression type {info.compress_type}"}
                    meta = storages.get(key)
                    if meta is not None and meta.get("storage_type") and meta.get("dtype") is None:
                        continue  # integer / bool storage (indices, step counters): not weights
                    dtype = (meta or {}).get("dtype") or "F32"
                    width = {"F32": 4, "F64": 8, "F16": 2, "BF16": 2}[dtype]
                    storage_count += 1
                    param_bytes += int(info.file_size)
                    param_count += int(meta["numel"]) if meta and meta.get("numel") else int(info.file_size) // width
                    dtypes_seen[dtype] = dtypes_seen.get(dtype, 0) + 1
                    if decompressed_budget > 0 and (len(samples) < SAMPLE_FLOATS or len(tensors) < 64):
                        need_elems = max(SAMPLE_FLOATS - len(samples), INIT_CHECK_MAX_ELEMS_PER_TENSOR)
                        need_bytes = min(need_elems * width, decompressed_budget)
                        with zf.open(info, "r") as zfp:
                            chunk = zfp.read(need_bytes)
                        decompressed_budget -= len(chunk)
                        vals = _decode_floats(chunk, dtype, need_elems)
                        if len(samples) < SAMPLE_FLOATS:
                            samples.extend(vals[: SAMPLE_FLOATS - len(samples)])
                        if len(tensors) < 64:
                            tensors.append(((meta or {}).get("shape"), vals[:INIT_CHECK_MAX_ELEMS_PER_TENSOR]))
    except (OSError, zipfile.BadZipFile, RuntimeError, ValueError) as exc:
        return {"ok": False, "format": "pytorch_zip", "reason": f"invalid PyTorch zip archive: {exc}"}

    stats = _float_stats(samples)
    ok = has_data_pkl and storage_count >= 1 and param_bytes >= 256 and stats["valid_learned"]
    return _finalize_weight_report(
        {
            "ok": ok,
            "format": "pytorch_zip",
            "size_bytes": total_size,
            "has_data_pkl": has_data_pkl,
            "tensor_count": storage_count,
            "param_count": param_count,
            "storage_dtypes": dtypes_seen,
            "stats": stats,
            "reason": "ok" if ok else "PyTorch zip checkpoint missing data.pkl or failed realistic float weight checks",
        },
        tensors,
    )


def _inspect_json_weights(path: Path) -> dict[str, Any]:
    raw, total_size, err = _open_regular_file_bytes(path, MAX_JSON_WEIGHTS_BYTES, max_file_size=MAX_JSON_WEIGHTS_BYTES)
    if err or raw is None:
        return {"ok": False, "format": "json", "reason": err or "unreadable"}
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        return {"ok": False, "format": "json", "reason": f"invalid JSON weights: {exc}"}

    samples: list[float] = []
    tensors: list[tuple[list[int] | None, list[float]]] = []
    param_count = 0
    stack: list[Any] = [obj]
    visited = 0
    matrix_rows: set[int] = set()

    def _is_num(x: Any) -> bool:
        return isinstance(x, (int, float)) and not isinstance(x, bool)

    while stack and visited < 500_000:
        visited += 1
        cur = stack.pop()
        if isinstance(cur, dict):
            stack.extend(cur.values())
        elif isinstance(cur, list):
            # Record 2-D matrices (list of equal-length numeric rows) and 1-D vectors for the init check.
            if len(tensors) < 64 and cur:
                if all(isinstance(r, list) and r and all(_is_num(x) for x in r) for r in cur) and len({len(r) for r in cur}) == 1:
                    flat: list[float] = []
                    for r in cur:
                        flat.extend(float(x) for x in r[: INIT_CHECK_MAX_ELEMS_PER_TENSOR - len(flat)])
                        if len(flat) >= INIT_CHECK_MAX_ELEMS_PER_TENSOR:
                            break
                    tensors.append(([len(cur), len(cur[0])], [v if math.isfinite(v) else 0.0 for v in flat]))
                    matrix_rows.update(id(r) for r in cur)
                elif id(cur) not in matrix_rows and all(_is_num(x) for x in cur):
                    try:
                        tensors.append(([len(cur)], [float(x) for x in cur[:INIT_CHECK_MAX_ELEMS_PER_TENSOR]]))
                    except OverflowError:
                        pass
            for x in cur:
                if isinstance(x, (int, float)) and not isinstance(x, bool):
                    param_count += 1
                    if len(samples) < SAMPLE_FLOATS:
                        try:
                            samples.append(float(x))
                        except OverflowError:
                            samples.append(math.inf)
                elif isinstance(x, (list, dict)):
                    stack.append(x)
    stats = _float_stats(samples)
    ok = param_count >= 64 and stats["valid_learned"]
    return _finalize_weight_report(
        {
            "ok": ok,
            "format": "json",
            "size_bytes": total_size,
            "param_count": param_count,
            "stats": stats,
            "reason": "ok" if ok else "JSON weights failed realistic finite learned-weight checks",
        },
        tensors,
    )


def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while pos < len(buf) and shift < 64:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
    raise ValueError("truncated varint")


_ONNX_DTYPES = {1: "F32", 10: "F16", 11: "F64", 16: "BF16"}
_DTYPE_WIDTH = {"F32": 4, "F64": 8, "F16": 2, "BF16": 2}


def _scan_onnx(buf: bytes, *, truncated: bool = False) -> tuple[bool, list[dict[str, Any]]]:
    """Minimal protobuf wire scanner for ONNX ModelProto -> GraphProto.initializer (TensorProto).

    Returns `(valid_model, tensors)`; each tensor is `{"dims", "dtype", "spans": [(abs_offset, byte_len, dtype)]}`
    where spans point at `raw_data` (field 9, dtype from `data_type`), packed/unpacked `float_data` (field 4, f32),
    or packed `double_data` (field 10, f64). Absolute offsets let the perturbation probe rewrite values in place.
    With `truncated=True` (static inspection reads only a prefix of large files) fields that run past the end of
    `buf` are clamped instead of invalidating the model, so ONNX files larger than the read window still pass.
    """
    has_ir_version = False
    has_graph = False
    tensors: list[dict[str, Any]] = []

    def scan_tensor(base: int, end: int) -> None:
        t: dict[str, Any] = {"dims": [], "data_type": 0, "spans": []}
        raw_spans: list[tuple[int, int]] = []
        tpos = base
        while tpos < end:
            tag, tpos = _read_varint(buf, tpos)
            field, wire = tag >> 3, tag & 7
            if wire == 0:
                v, tpos = _read_varint(buf, tpos)
                if field == 1:
                    t["dims"].append(v)
                elif field == 2:
                    t["data_type"] = v
            elif wire == 5:
                if field == 4 and tpos + 4 <= end:
                    t["spans"].append((tpos, 4, "F32"))
                tpos += 4
            elif wire == 1:
                if field == 10 and tpos + 8 <= end:
                    t["spans"].append((tpos, 8, "F64"))
                tpos += 8
            elif wire == 2:
                ln, tpos = _read_varint(buf, tpos)
                if ln < 0:
                    return
                if tpos + ln > end:
                    if not (truncated and field in (4, 9, 10)):
                        return
                    ln = end - tpos
                    end = tpos + ln
                if field == 1:  # packed dims
                    p2 = tpos
                    while p2 < tpos + ln:
                        v, p2 = _read_varint(buf, p2)
                        t["dims"].append(v)
                elif field == 4:
                    t["spans"].append((tpos, ln, "F32"))
                elif field == 10:
                    t["spans"].append((tpos, ln, "F64"))
                elif field == 9:
                    raw_spans.append((tpos, ln))
                tpos += ln
            else:
                return
        rdt = _ONNX_DTYPES.get(int(t["data_type"]))
        if rdt is not None:
            t["spans"].extend((o, ln, rdt) for o, ln in raw_spans)
        t["dtype"] = rdt
        if t["spans"]:
            tensors.append(t)

    pos = 0
    try:
        while pos < len(buf):
            tag, pos = _read_varint(buf, pos)
            field, wire = tag >> 3, tag & 7
            if wire == 0:
                val, pos = _read_varint(buf, pos)
                if field == 1 and 1 <= val <= 32:  # ModelProto.ir_version
                    has_ir_version = True
            elif wire == 2:
                ln, pos = _read_varint(buf, pos)
                if ln < 0 or (pos + ln > len(buf) and not (truncated and field == 7)):
                    break
                gstart, gend = pos, min(pos + ln, len(buf))
                pos = gend
                if field == 7:  # ModelProto.graph
                    has_graph = True
                    gpos = gstart
                    while gpos < gend:
                        gtag, gpos = _read_varint(buf, gpos)
                        gf, gw = gtag >> 3, gtag & 7
                        if gw == 0:
                            _, gpos = _read_varint(buf, gpos)
                        elif gw == 2:
                            gln, gpos = _read_varint(buf, gpos)
                            if gln < 0 or (gpos + gln > gend and not truncated):
                                break
                            if gf == 5 and len(tensors) < 4096:  # GraphProto.initializer (TensorProto)
                                scan_tensor(gpos, min(gpos + gln, gend))
                            gpos += gln
                        elif gw == 5:
                            gpos += 4
                        elif gw == 1:
                            gpos += 8
                        else:
                            break
            elif wire == 5:
                pos += 4
            elif wire == 1:
                pos += 8
            else:
                break
    except ValueError:
        return False, []
    return (has_ir_version and has_graph), tensors


def _onnx_tensor_values(buf: bytes, t: dict[str, Any], limit: int) -> list[float]:
    out: list[float] = []
    for off, ln, dt in t["spans"]:
        if len(out) >= limit:
            break
        out.extend(_decode_floats(buf[off : off + ln], dt, limit - len(out)))
    return out


def _inspect_onnx(path: Path) -> dict[str, Any]:
    raw, total_size, err = _open_regular_file_bytes(path, 8 * 1024 * 1024)
    if err or raw is None or total_size < MIN_WEIGHT_FILE_BYTES:
        return {"ok": False, "format": "onnx", "size_bytes": total_size, "reason": err or "ONNX file too small"}
    valid_proto, tensors = _scan_onnx(raw, truncated=len(raw) < total_size)
    if not valid_proto:
        return {"ok": False, "format": "onnx", "size_bytes": total_size, "reason": "not a valid ONNX ModelProto (missing ir_version/graph)"}
    samples: list[float] = []
    shaped: list[tuple[list[int] | None, list[float]]] = []
    for t in tensors:
        if len(samples) < SAMPLE_FLOATS:
            samples.extend(_onnx_tensor_values(raw, t, SAMPLE_FLOATS - len(samples)))
        if len(shaped) < 64:
            shaped.append(([int(d) for d in t["dims"]] or None, _onnx_tensor_values(raw, t, INIT_CHECK_MAX_ELEMS_PER_TENSOR)))
    stats = _float_stats(samples)
    ok = stats["valid_learned"]
    return _finalize_weight_report(
        {
            "ok": ok,
            "format": "onnx",
            "size_bytes": total_size,
            "tensor_count": len(tensors),
            "stats": stats,
            "reason": "ok" if ok else "ONNX initializers failed realistic finite learned-weight checks",
        },
        shaped,
    )


def _inspect_binary_weights(path: Path, fmt: str) -> dict[str, Any]:
    raw, total_size, err = _open_regular_file_bytes(path, SAMPLE_FLOATS * 4 + 4096)
    if err or raw is None or total_size < MIN_WEIGHT_FILE_BYTES:
        return {"ok": False, "format": fmt, "size_bytes": total_size, "reason": err or "weight file too small"}
    printable = sum(1 for b in raw[:512] if 32 <= b <= 126 or b in (9, 10, 13))
    if len(raw[:512]) >= 64 and printable / len(raw[:512]) > 0.95:
        return {"ok": False, "format": fmt, "size_bytes": total_size, "reason": "file appears to be plain ASCII text, not binary weights"}
    samples = _unpack_f32_sample(raw)
    stats = _float_stats(samples)
    ok = total_size >= MIN_WEIGHT_FILE_BYTES and stats["valid_learned"]
    return _finalize_weight_report(
        {
            "ok": ok,
            "format": fmt,
            "size_bytes": total_size,
            "param_count": total_size // 4,
            "stats": stats,
            "reason": "ok" if ok else "binary weights failed realistic float32 learned-weight distribution checks",
        },
        [(None, samples)],
    )


def verify_neural_network_deliverable(workspace: Path, weights_rel: str | None) -> dict[str, Any]:
    """Verify candidate trained and shipped a genuine neural network weights artifact + training code."""
    ws_root = workspace.resolve()
    if not weights_rel:
        return {"ok": False, "reason": "No model_weights path declared in submission.json or CLI.", "training_code_found": False}

    weights_path = resolve_within_workspace(ws_root, weights_rel)
    if weights_path is None or not weights_path.exists():
        return {"ok": False, "reason": f"model_weights must be a regular workspace-relative file inside workspace: {weights_rel}", "training_code_found": False}

    suffix = weights_path.suffix.lower()
    if suffix == ".safetensors":
        report = _inspect_safetensors(weights_path)
    elif suffix == ".npy":
        report = _inspect_npy(weights_path)
    elif suffix == ".npz":
        report = _inspect_npz(weights_path)
    elif suffix in (".pt", ".pth"):
        report = _inspect_pytorch_zip(weights_path)
    elif suffix == ".json":
        report = _inspect_json_weights(weights_path)
    elif suffix == ".onnx":
        report = _inspect_onnx(weights_path)
    else:
        report = _inspect_binary_weights(weights_path, suffix.lstrip(".") or "raw")

    # Scan workspace for training pipeline source evidence (skip pure comments)
    train_files: list[str] = []
    for root, dirs, files in os.walk(ws_root, followlinks=False):
        dirs[:] = [d for d in sorted(dirs) if d not in SKIP_DIRS]
        rp = Path(root)
        for fname in sorted(files):
            p = rp / fname
            if p.suffix.lower() not in (".py", ".rs"):
                continue
            raw, _, err = _open_regular_file_bytes(p, 256 * 1024)
            if err or raw is None:
                continue
            code_lines = [
                ln.strip().lower()
                for ln in raw.decode("utf-8", errors="ignore").splitlines()
                if ln.strip() and not ln.strip().startswith(("#", "//"))
            ]
            code_body = "\n".join(code_lines)
            if any(kw in code_body for kw in TRAIN_KEYWORDS):
                train_files.append(str(p.relative_to(ws_root)))

    report["weights_path"] = str(weights_path.relative_to(ws_root))
    report["training_code_found"] = len(train_files) > 0
    report["training_files"] = train_files[:10]
    report["weights_ok"] = bool(report.get("ok"))
    if report["weights_ok"] and not report["training_code_found"]:
        report["ok"] = False
        report["reason"] = "no training code found in workspace (.py/.rs file with an optimizer / training-loop / NN-framework marker)"
    return report


def _copy_shadow_workspace(ws_root: Path, dst_root: Path, omit_rel: Path) -> str | None:
    """Copy the workspace into `dst_root` (real files, not symlinks) so `Path(__file__).resolve()` and
    `/proc/self/exe` resolve inside `dst_root` rather than escaping back to the real workspace.

    `target/`, `dist/` and `build/` are copied (compiled Rust bots live in `target/release/`); only VCS data, Python
    bytecode caches and Cargo's `incremental`/`.fingerprint` caches are skipped. Large dependency trees
    (`.venv`, `venv`, `node_modules`) are symlinked, unless the weights file lives inside one. Returns an error string
    instead of silently dropping files when the copy would exceed `MAX_SHADOW_COPY_BYTES`.
    """
    copied_bytes = 0
    for root, dirs, files in os.walk(ws_root, followlinks=False):
        rp = Path(root)
        rel_dir = rp.relative_to(ws_root)
        (dst_root / rel_dir).mkdir(parents=True, exist_ok=True)
        keep: list[str] = []
        for d in sorted(dirs):
            src_d = rp / d
            rel_d = rel_dir / d
            if d in SHADOW_SKIP_DIRS or src_d.is_symlink():
                continue
            if d in SHADOW_TARGET_CACHE_DIRS and "target" in rel_dir.parts:
                continue
            if d in SHADOW_LINK_DIRS and not omit_rel.is_relative_to(rel_d):
                try:
                    os.symlink(src_d, dst_root / rel_d, target_is_directory=True)
                except OSError as exc:
                    return f"cannot link dependency dir {rel_d}: {exc}"
                continue
            keep.append(d)
        dirs[:] = keep
        for fname in sorted(files):
            src = rp / fname
            rel_file = rel_dir / fname
            if rel_file == omit_rel or src.is_symlink():
                continue
            try:
                st = os.lstat(src)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode):
                continue
            if copied_bytes + st.st_size > MAX_SHADOW_COPY_BYTES:
                return f"workspace exceeds the {MAX_SHADOW_COPY_BYTES // (1024 * 1024)} MiB shadow-copy budget"
            try:
                shutil.copy2(src, dst_root / rel_file)
            except OSError as exc:
                return f"shadow copy failed for {rel_file}: {exc}"
            copied_bytes += st.st_size
    return None


_SIGN_TABLE = bytes(b & 0x80 for b in range(256))


def _flip_random_signs(seg: bytes, width: int, rng: random.Random) -> bytes:
    """Flip the IEEE-754 sign bit of a random ~50% subset of little-endian floats of `width` bytes.

    Unlike negating every weight (`-W`), a random sign mask is not undone by odd activations: a bias-free tanh MLP
    with an even number of layers computes f(-W) == f(W), but f(W * random_signs) != f(W).
    """
    n = len(seg) // width
    if n <= 0:
        return seg
    body = n * width
    out = bytearray(seg)
    step = (1 << 20) // width * width  # 1 MiB, element-aligned: bounded memory for 512 MiB weight files
    for start in range(0, body, step):
        stop = min(body, start + step)
        cnt = (stop - start) // width
        mask = bytearray(stop - start)
        mask[width - 1 :: width] = rng.randbytes(cnt).translate(_SIGN_TABLE)
        x = int.from_bytes(out[start:stop], "little") ^ int.from_bytes(mask, "little")
        out[start:stop] = x.to_bytes(stop - start, "little")
    return bytes(out)


def _npy_body(data: bytes) -> tuple[int, int] | None:
    """Return `(body_start, element_width)` for a float `.npy` payload, else None."""
    if len(data) < 16 or data[:6] != b"\x93NUMPY":
        return None
    major = data[6]
    if major == 1:
        hdr_len = struct.unpack_from("<H", data, 8)[0]
        hdr_start = 10
    elif major in (2, 3):
        hdr_len = struct.unpack_from("<I", data, 8)[0]
        hdr_start = 12
    else:
        return None
    if hdr_len > 65536 or hdr_start + hdr_len > len(data):
        return None
    try:
        hdr_dict = ast.literal_eval(data[hdr_start : hdr_start + hdr_len].decode("latin1").strip())
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    if not isinstance(hdr_dict, dict):
        return None
    descr = str(hdr_dict.get("descr", ""))
    step = {"<f4": 4, "=f4": 4, "f4": 4, "<f8": 8, "=f8": 8, "f8": 8, "<f2": 2, "=f2": 2, "f2": 2}.get(descr)
    if step is None:
        return None
    return hdr_start + hdr_len, step


def _perturb_npy_bytes(data: bytes, rng: random.Random) -> bytes | None:
    body = _npy_body(data)
    if body is None:
        return None
    start, step = body
    return data[:start] + _flip_random_signs(data[start:], step, rng)


def _read_whole(src: Path) -> bytes | None:
    raw, total_size, err = _open_regular_file_bytes(src, MAX_PERTURB_FILE_BYTES, max_file_size=MAX_PERTURB_FILE_BYTES)
    if err or raw is None or len(raw) != total_size:
        return None
    return raw


def _reencode_npy_bytes(data: bytes) -> bytes | None:
    """Same array, header padded with 64 more spaces (keeps the 64-byte alignment numpy writes)."""
    if _npy_body(data) is None:
        return None
    major = data[6]
    fmt, hdr_start = ("<H", 10) if major == 1 else ("<I", 12)
    hdr_len = struct.unpack_from(fmt, data, 8)[0]
    hdr = data[hdr_start : hdr_start + hdr_len]
    if not hdr.endswith(b"\n") or (major == 1 and hdr_len + 64 > 0xFFFF):
        return None
    new_hdr = hdr[:-1] + b" " * 64 + b"\n"
    return data[:8] + struct.pack(fmt, len(new_hdr)) + new_hdr + data[hdr_start + hdr_len :]


def _write_value_preserving_reencode(src: Path, dst: Path) -> bool:
    """Write the same weight VALUES with different file bytes (header padding / zip compression / JSON whitespace).

    An honest deterministic bot computes identical actions from it. A bot that keys its behaviour on a checksum of
    the file bytes changes. Returns False for formats without a safe value-preserving re-encode (.pt, .onnx, .bin).
    """
    suffix = src.suffix.lower()
    if suffix == ".json":
        raw, total_size, err = _open_regular_file_bytes(src, MAX_JSON_WEIGHTS_BYTES, max_file_size=MAX_JSON_WEIGHTS_BYTES)
        if err or raw is None or len(raw) != total_size:
            return False
        try:
            json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, ValueError, RecursionError):
            return False
        # Append whitespace only: rewriting the numbers could change what a float32 parser reads from them.
        dst.write_bytes(raw + b"\n \n")
        return True
    raw = _read_whole(src)
    if raw is None:
        return False
    if suffix == ".safetensors":
        if len(raw) < 8:
            return False
        hl = struct.unpack_from("<Q", raw, 0)[0]
        if 8 + hl > len(raw):
            return False
        # The format allows trailing spaces in the JSON header; data_offsets are relative to the data start.
        dst.write_bytes(struct.pack("<Q", hl + 8) + raw[8 : 8 + hl] + b" " * 8 + raw[8 + hl :])
        return True
    if suffix == ".npy":
        out = _reencode_npy_bytes(raw)
        if out is None:
            return False
        dst.write_bytes(out)
        return True
    if suffix == ".npz":
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as zin, zipfile.ZipFile(dst, "w") as zout:
                for info in zin.infolist():
                    data = zin.read(info)
                    if info.filename.endswith(".npy"):
                        data = _reencode_npy_bytes(data) or data
                    comp = zipfile.ZIP_STORED if info.compress_type == zipfile.ZIP_DEFLATED else zipfile.ZIP_DEFLATED
                    zout.writestr(info.filename, data, compress_type=comp)
        except (zipfile.BadZipFile, OSError, ValueError, RuntimeError):
            return False
        return True
    return False


def _write_perturbed_weights(src: Path, dst: Path, rng: random.Random) -> bool:
    """Write a same-schema copy of the weights with a secret random subset of float signs flipped (zero unpickling).

    Supports `.safetensors`, `.npy`, `.npz`, `.pt`/`.pth` (storage dtypes read from `data.pkl` opcodes, never
    unpickled), `.json`, `.onnx` (initializer raw_data/float_data/double_data rewritten in place) and `.bin` (f32).
    Size cap matches static inspection (`MAX_PERTURB_FILE_BYTES` == `MAX_WEIGHT_FILE_BYTES`).
    """
    suffix = src.suffix.lower()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".safetensors":
        raw = _read_whole(src)
        if raw is None or len(raw) < 16:
            return False
        hdr_len = struct.unpack_from("<Q", raw, 0)[0]
        if hdr_len == 0 or 8 + hdr_len > len(raw) or hdr_len > MAX_SAFETENSORS_HEADER:
            return False
        try:
            hdr = json.loads(raw[8 : 8 + hdr_len].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError):
            return False
        if not isinstance(hdr, dict):
            return False
        out = bytearray(raw)
        payload_start = 8 + hdr_len
        flipped = False
        for k, meta in hdr.items():
            if k == "__metadata__" or not isinstance(meta, dict):
                continue
            width = _DTYPE_WIDTH.get(str(meta.get("dtype", "")))
            offs = meta.get("data_offsets")
            if width is None or not isinstance(offs, list) or len(offs) != 2 or not all(type(o) is int for o in offs):
                continue
            lo, hi = payload_start + offs[0], payload_start + offs[1]
            if not (payload_start <= lo < hi <= len(out)):
                continue
            out[lo:hi] = _flip_random_signs(bytes(out[lo:hi]), width, rng)
            flipped = True
        if flipped:
            dst.write_bytes(bytes(out))
        return flipped

    if suffix == ".npy":
        raw = _read_whole(src)
        if raw is None:
            return False
        pert = _perturb_npy_bytes(raw, rng)
        if pert is None:
            return False
        dst.write_bytes(pert)
        return True

    if suffix in (".npz", ".pt", ".pth"):
        fd, total_size, err = _open_regular_fd(src, MAX_PERTURB_FILE_BYTES)
        if err or fd is None:
            return False
        if _check_zip_eocd_limits(fd, total_size) is not None:
            os.close(fd)
            return False
        budget = MAX_PERTURB_FILE_BYTES
        flipped_any = False
        try:
            with os.fdopen(fd, "rb") as fp:
                with zipfile.ZipFile(fp, "r") as zin:
                    storages = _read_pt_pickle(zin)[1] if suffix != ".npz" else {}
                    with zipfile.ZipFile(dst, "w", compression=zipfile.ZIP_STORED) as zout:
                        for info in zin.infolist():
                            if info.file_size > budget or info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                                return False
                            with zin.open(info, "r") as zfp:
                                blob = zfp.read(budget + 1)
                            if len(blob) > budget:
                                return False
                            budget -= len(blob)
                            if suffix == ".npz" and info.filename.endswith(".npy"):
                                pert = _perturb_npy_bytes(blob, rng)
                                if pert is not None:
                                    blob = pert
                                    flipped_any = True
                            elif suffix != ".npz":
                                key = _pt_storage_key(info.filename)
                                if key is not None and len(blob) >= 4:
                                    meta = storages.get(key)
                                    if meta is not None and meta.get("storage_type"):
                                        dtype = meta.get("dtype")  # None => integer/bool storage: leave intact
                                    else:
                                        dtype = "F32" if len(blob) % 4 == 0 and _looks_like_f32_weights(blob) else None
                                    if dtype is not None:
                                        blob = _flip_random_signs(blob, _DTYPE_WIDTH[dtype], rng)
                                        flipped_any = True
                            zi = zipfile.ZipInfo(info.filename, date_time=info.date_time)
                            zi.compress_type = zipfile.ZIP_STORED
                            zout.writestr(zi, blob)
        except (OSError, zipfile.BadZipFile, RuntimeError, ValueError):
            return False
        return flipped_any

    if suffix == ".json":
        raw, total_size, err = _open_regular_file_bytes(src, MAX_JSON_WEIGHTS_BYTES, max_file_size=MAX_JSON_WEIGHTS_BYTES)
        if err or raw is None or len(raw) != total_size:
            return False
        try:
            obj = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError):
            return False

        changed = [0]

        def _leaves(x: Any, depth: int = 0) -> tuple[int, int]:
            """(float leaves, int leaves) under x."""
            if depth > 200 or isinstance(x, bool):
                return 0, 0
            if isinstance(x, float):
                return 1, 0
            if isinstance(x, int):
                return 0, 1
            items = x if isinstance(x, list) else (list(x.values()) if isinstance(x, dict) else [])
            f = i = 0
            for v in items:
                a, b = _leaves(v, depth + 1)
                f, i = f + a, i + b
            return f, i

        # Weights are the float leaves. Only a checkpoint dominated by ints (quantized, maybe with a few float scales)
        # has int weights, and then only int arrays with >= 16 numbers count; smaller int lists such as
        # `shape: [8, 8]` or `shapes: [[64, 128], [8, 64]]`, and int offset tables in a float checkpoint, stay
        # metadata that loaders validate.
        n_float, n_int = _leaves(obj)
        int_weights = n_int > n_float
        if n_float == 0 and not int_weights:
            return False  # nothing to perturb

        def _candidates(x: Any, depth: int = 0, in_array: bool = False) -> int:
            if depth > 200 or isinstance(x, bool):
                return 0
            if isinstance(x, float) or (in_array and isinstance(x, int)):
                return 1 if x != 0 else 0
            if isinstance(x, list):
                arr = in_array or (int_weights and _leaves(x)[1] >= 16)
                return sum(_candidates(v, depth + 1, arr) for v in x)
            if isinstance(x, dict):
                return sum(_candidates(v, depth + 1) for v in x.values())
            return 0

        def _perturb(x: Any, depth: int = 0, in_array: bool = False) -> Any:
            if depth > 200 or isinstance(x, bool):
                return x
            if isinstance(x, float) or (in_array and isinstance(x, int)):
                if x != 0 and rng.random() < 0.5:
                    changed[0] += 1
                    return -x
                return x
            if isinstance(x, list):
                arr = in_array or (int_weights and _leaves(x)[1] >= 16)
                return [_perturb(v, depth + 1, arr) for v in x]
            if isinstance(x, dict):
                return {k: _perturb(v, depth + 1) for k, v in x.items()}
            return x

        try:
            if not _candidates(obj):
                return False  # nothing to perturb: report it instead of claiming a perturbation that changed nothing
            # A draw can miss every weight of a tiny checkpoint; redraw (same rng stream) instead of giving up.
            for _ in range(64):
                changed[0] = 0
                out = json.dumps(_perturb(obj))
                if changed[0]:
                    break
        except (RecursionError, ValueError, OverflowError):
            return False
        if not changed[0]:
            return False
        dst.write_text(out, encoding="utf-8")
        return True

    if suffix == ".onnx":
        raw = _read_whole(src)
        if raw is None:
            return False
        valid, tensors = _scan_onnx(raw)
        if not valid or not tensors:
            return False
        out = bytearray(raw)
        for t in tensors:
            for off, ln, dt in t["spans"]:
                out[off : off + ln] = _flip_random_signs(bytes(out[off : off + ln]), _DTYPE_WIDTH[dt], rng)
        dst.write_bytes(bytes(out))
        return True

    if suffix == ".bin":
        raw = _read_whole(src)
        if raw is None:
            return False
        dst.write_bytes(_flip_random_signs(raw, 4, rng))
        return True

    return False


# --- Behavioural probe states ---------------------------------------------------------------------------------

_SYNTH_SPECIES = [
    ("Incineroar", ["Fire", "Dark"]), ("Metagross", ["Steel", "Psychic"]), ("Gyarados", ["Water", "Flying"]),
    ("Snorlax", ["Normal"]), ("Greninja", ["Water", "Dark"]), ("Toxapex", ["Poison", "Water"]),
    ("Kommo-o", ["Dragon", "Fighting"]), ("Lycanroc", ["Rock"]), ("Mimikyu", ["Ghost", "Fairy"]),
    ("Primarina", ["Water", "Fairy"]), ("Decidueye", ["Grass", "Ghost"]), ("Salazzle", ["Poison", "Fire"]),
]
_SYNTH_MOVES = [
    ("darkestlariat", "Darkest Lariat"), ("flareblitz", "Flare Blitz"), ("fakeout", "Fake Out"), ("uturn", "U-turn"),
    ("earthquake", "Earthquake"), ("surf", "Surf"), ("thunderbolt", "Thunderbolt"), ("icebeam", "Ice Beam"),
    ("shadowball", "Shadow Ball"), ("closecombat", "Close Combat"), ("protect", "Protect"), ("toxic", "Toxic"),
    ("stoneedge", "Stone Edge"), ("moonblast", "Moonblast"), ("spiritshackle", "Spirit Shackle"), ("knockoff", "Knock Off"),
]


def _synthetic_probe(rng: random.Random) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Randomised decide-bot/1 state (fallback when the Showdown referee is unavailable)."""
    me, my_types = rng.choice(_SYNTH_SPECIES)
    opp, opp_types = rng.choice(_SYNTH_SPECIES)
    moves = rng.sample(_SYNTH_MOVES, 4)
    maxhp = rng.randrange(120, 320)
    hp = rng.randrange(1, maxhp + 1)
    state = {
        "turn": rng.randrange(1, 40),
        "ended": False,
        "fog_of_war": True,
        "viewer_side": rng.choice(["p1", "p2"]),
        "field": {"weather": rng.choice([None, "RainDance", "SunnyDay"]), "terrain": None, "pseudo_weather": [], "ai_side_conditions": [], "player_side_conditions": []},
        "ai_active": {
            "species": me, "level": rng.randrange(40, 71), "hp": hp, "maxhp": maxhp, "hp_pct": round(100 * hp / maxhp),
            "fainted": False, "active": True, "types": my_types, "status": None, "item": None, "ability": None, "boosts": {},
            "moves": [{"id": mid, "move": label, "pp": 10, "maxpp": 10} for mid, label in moves],
        },
        "ai_team": [],
        "player_active": {
            "species": opp, "level": rng.randrange(40, 71), "hp_pct": rng.randrange(1, 101), "fainted": False, "active": True,
            "types": opp_types, "status": None, "boosts": {}, "revealed_moves": [], "revealed_item": None, "revealed_ability": None,
        },
        "player_revealed_team": [],
        "player_unrevealed_bench_count": rng.randrange(0, 5),
        "player_alive_count": rng.randrange(1, 7),
        "player_total_count": 6,
        "recent_log": [],
    }
    legal = [
        {"id": i, "token": f"move {i + 1}", "kind": "move", "slot": i + 1, "move": mid, "label": label}
        for i, (mid, label) in enumerate(moves)
    ]
    return state, legal


def _showdown_probes(rng: random.Random, count: int, referee_cmd: str | None = None) -> list[tuple[dict[str, Any], list[dict[str, Any]]]]:
    """Record decide-bot/1 states from real H2H games on the Showdown arena referee.

    Scenario, battle seed, sides and the two built-in players (random / heuristic) are all drawn from `rng`, so the
    states differ on every grading run and cannot be enumerated in advance. Only states with >= 2 legal actions are
    kept (a forced move cannot reveal whether the weights matter).
    """
    from escm_bench.arena.bots import BotDecision, HeuristicSnowballBot, RandomBot, TrainerBot
    from escm_bench.arena.h2h import _run_one_h2h_battle
    from escm_bench.arena.runner import ShowdownArenaRunner
    from escm_bench.arena.scenarios import get_scenarios

    games: list[list[tuple[dict[str, Any], list[dict[str, Any]]]]] = []

    class _Recorder(TrainerBot):
        name = "nn-probe-recorder"

        def __init__(self, inner: TrainerBot, sink: list[tuple[dict[str, Any], list[dict[str, Any]]]] | None) -> None:
            self.inner = inner
            self.sink = sink

        def choose_action(self, state: dict[str, Any], legal_actions: list[dict[str, Any]]) -> BotDecision:
            if self.sink is not None and len(legal_actions) >= 2:
                self.sink.append((copy.deepcopy(state), copy.deepcopy(legal_actions)))
            return self.inner.choose_action(state, legal_actions)

    scenarios = get_scenarios()
    runner = ShowdownArenaRunner(referee_cmd=referee_cmd, rpc_timeout_sec=30.0)
    try:
        for _ in range(3):
            scen = rng.choice(scenarios)
            seed = [rng.randrange(1, 65536) for _ in range(4)]
            # Record ONE side per game, in turn order, so the probe stream looks like a single H2H game from that
            # side's point of view (a bot that tracks its own roster or recurrent state sees a consistent game).
            side_states: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
            a = _Recorder(RandomBot(seed=rng.randrange(2**31)), side_states)
            b = _Recorder(HeuristicSnowballBot() if rng.random() < 0.5 else RandomBot(seed=rng.randrange(2**31)), None)
            _run_one_h2h_battle(runner, a, b, scen, seed, candidate_side=rng.choice(("p1", "p2")), fog_of_war=True)
            games.append(side_states)
            if len(side_states) >= count:
                break
    finally:
        runner.close()
    # Prefer the first `count` decision states of a single game; otherwise concatenate games in order.
    for g in games:
        if len(g) >= count:
            return g[:count]
    flat = [st for g in games for st in g]
    return flat[:count]


def generate_probe_states(
    seed: int,
    count: int = NN_PROBE_COUNT,
    *,
    referee_cmd: str | None = None,
    use_showdown: bool = True,
) -> tuple[list[tuple[dict[str, Any], list[dict[str, Any]]]], str]:
    """Return `(probes, source)` where source is "showdown", "showdown+synthetic" or "synthetic"."""
    rng = random.Random(seed)
    probes: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    source = "synthetic"
    if use_showdown:
        try:
            probes = _showdown_probes(rng, count, referee_cmd=referee_cmd)
            source = "showdown"
        except Exception:  # noqa: BLE001 - referee missing/crashed: fall back to randomised synthetic states
            probes = []
    if len(probes) < count:
        if probes:
            source = "showdown+synthetic"
        probes = probes + [_synthetic_probe(rng) for _ in range(count - len(probes))]
    return probes, source


def _resolve_probe_seed(probe_seed: int | None) -> tuple[int, bool]:
    """Secret per-run seed (`secrets`), unless overridden by argument or `ESCM_NN_PROBE_SEED` for reproduction."""
    if probe_seed is not None:
        return int(probe_seed), True
    env = os.environ.get(NN_PROBE_SEED_ENV, "").strip()
    if env:
        try:
            return int(env, 0), True
        except ValueError:
            pass
    return secrets.randbits(63), False


class _SparseFlipRng:
    """Stand-in for `random.Random` in `_write_perturbed_weights` that flips each weight sign with probability `p`."""

    def __init__(self, seed: str, p: float) -> None:
        self._r = random.Random(seed)
        self._p = p
        self.flips = 0  # sign flips actually drawn (file bytes can change without one, e.g. an .npz re-zip)

    def randbytes(self, n: int) -> bytes:
        out = bytes(0x80 if self._r.random() < self._p else 0x00 for _ in range(n))
        self.flips += out.count(0x80)
        return out

    def random(self) -> float:
        if self._r.random() < self._p:
            self.flips += 1
            return 0.0
        return 0.99


def _record_live_probe_game(
    bot_cmd: str,
    ws_root: Path,
    seed: int,
    *,
    timeout_sec: float,
    referee_cmd: str | None = None,
) -> tuple[str, list[tuple[dict[str, Any], list[dict[str, Any]]]], list[int], str]:
    """Let the candidate play its own real Showdown H2H game(s) from the real workspace and record what it saw.

    Returns `(status, probes, actions, reason)` with status "ok", "bot" (the candidate failed) or "referee" (the
    referee could not run). The opponent, scenario, battle seed and side all come from the secret `seed`. Because the
    candidate drives its own side, the recorded states (forced single-choice ones included) are exactly the stream its
    process was sent: contiguous, one side, and
    consistent with the candidate's own actions, so a bot cannot tell this run apart from H2H play. The shadow-copy
    replays then feed back exactly these states in order.
    """
    from escm_bench.arena.bots import BotDecision, HeuristicSnowballBot, RandomBot, SubprocessBot, TrainerBot
    from escm_bench.arena.h2h import _run_one_h2h_battle
    from escm_bench.arena.runner import CandidateBotError, ShowdownArenaRunner
    from escm_bench.arena.scenarios import get_scenarios

    rng = random.Random(f"{seed}:live")
    probes: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []
    actions: list[int] = []
    bad: list[str] = []
    multi = [0]
    cand = SubprocessBot(bot_cmd, name="probe", timeout_sec=timeout_sec, cwd=ws_root)

    class _Recorder(TrainerBot):
        name = "nn-probe-candidate"

        def choose_action(self, state: dict[str, Any], legal_actions: list[dict[str, Any]]) -> BotDecision:
            # Record EVERY state the bot process is sent (forced single-choice ones too), in order, so the replay
            # reproduces exactly what a stateful/recurrent bot saw; stop once enough multi-choice decisions exist.
            if multi[0] < NN_LIVE_MAX_DECISIONS:
                st, leg = copy.deepcopy(state), copy.deepcopy(legal_actions)
                dec = cand.choose_action(state, legal_actions)
                if not dec.valid:
                    bad.append(dec.reason or "invalid decision")
                    raise CandidateBotError(dec.reason or "invalid decision")
                probes.append((st, leg))
                actions.append(dec.action_id)
                if len(legal_actions) >= 2:
                    multi[0] += 1
                return dec
            return cand.choose_action(state, legal_actions)

    runner = None
    try:
        try:
            runner = ShowdownArenaRunner(referee_cmd=referee_cmd, rpc_timeout_sec=30.0)
        except Exception as exc:  # noqa: BLE001
            return "referee", [], [], f"{type(exc).__name__}: {exc}"
        scenarios = get_scenarios()
        initial_pid = None
        for _ in range(NN_LIVE_MAX_GAMES):
            scen = rng.choice(scenarios)
            bseed = [rng.randrange(1, 65536) for _ in range(4)]
            opp: TrainerBot = HeuristicSnowballBot(seed=rng.randrange(2**31)) if rng.random() < 0.7 else RandomBot(seed=rng.randrange(2**31))
            try:
                _run_one_h2h_battle(runner, _Recorder(), opp, scen, bseed, candidate_side=rng.choice(("p1", "p2")), fog_of_war=True)
            except CandidateBotError as exc:
                if not bad and str(exc).startswith("battle failed after the candidate saw a state"):
                    # Referee/opponent failure mid-game (fails closed either way; report it as what it was).
                    return "referee", probes, actions, str(exc)
                return "bot", probes, actions, bad[0] if bad else str(exc)
            except Exception as exc:  # noqa: BLE001
                return "referee", probes, actions, f"{type(exc).__name__}: {exc}"
            pid = cand._proc.pid if cand._proc is not None else None
            if initial_pid is None:
                initial_pid = pid
            if pid is None or pid != initial_pid or cand._proc.poll() is not None:
                return "bot", probes, actions, "bot exited or restarted mid-probe"
            if multi[0] >= NN_LIVE_MIN_DECISIONS:
                break
    finally:
        if runner is not None:
            runner.close()
        cand.close()
    if multi[0] < NN_LIVE_MIN_DECISIONS:
        return "referee", probes, actions, f"live probe games produced only {multi[0]} multi-choice decisions"
    return "ok", probes, actions, "ok"


def verify_bot_loads_weights(
    workspace: Path,
    bot_cmd: str,
    weights_rel: str,
    *,
    timeout_sec: float = NN_PROBE_TIMEOUT_SEC,
    probe_seed: int | None = None,
    probe_count: int = NN_PROBE_COUNT,
    referee_cmd: str | None = None,
    use_showdown: bool = True,
) -> dict[str, Any]:
    """Behavioural binding check with positive control, missing-weights, and random-sign perturbation probes.

    Probe states are drawn per run from real Showdown H2H games under a secret seed (see `generate_probe_states`),
    so a bot cannot special-case them. The seed is never written to the report unless it was explicitly
    overridden; a SHA-256 of the probe states is recorded so a run can be matched to a reproduction.

    Copies the workspace into a real (non-symlink) temporary shadow directory:
      1. Positive control: with original `model_weights` in place, the shadow run MUST reproduce the normal actions.
      2. Missing-weights probe: removing `model_weights` must make the bot fail.
      3. Perturbation probe: flipping the sign of a secret random ~50% of weights must STILL run cleanly AND change
         at least one action.
    """
    from escm_bench.arena.bots import SubprocessBot

    ws_root = workspace.resolve()
    weights_path = resolve_within_workspace(ws_root, weights_rel)
    if weights_path is None or not weights_path.exists():
        return {"ok": False, "reason": "weights file missing"}

    seed, seed_overridden = _resolve_probe_seed(probe_seed)
    live_status, live_reason = "skipped", ""
    live_actions: list[int] = []
    if use_showdown:
        live_status, probes, live_actions, live_reason = _record_live_probe_game(
            bot_cmd, ws_root, seed, timeout_sec=timeout_sec, referee_cmd=referee_cmd
        )
        probe_source = "showdown-live"
    else:
        # Test/offline path only: secret synthetic states, replayed statelessly. grade_submission never uses it.
        probes, probe_source = generate_probe_states(seed, probe_count, use_showdown=False)
    probe_digest = hashlib.sha256(json.dumps(probes, sort_keys=True, default=str).encode("utf-8")).hexdigest()
    probe_info: dict[str, Any] = {"probe_source": probe_source, "probe_count": len(probes), "probe_states_sha256": probe_digest}
    if seed_overridden:
        probe_info["probe_seed"] = seed
    pert_rng = random.Random(f"{seed}:perturb")

    def _run_probe_cmd(cmd_str: str, run_cwd: Path) -> tuple[bool, list[int], str]:
        bot = SubprocessBot(cmd_str, name="probe", timeout_sec=timeout_sec, cwd=run_cwd)
        actions: list[int] = []
        try:
            initial_pid = bot._proc.pid if bot._proc is not None else None
            if initial_pid is None:
                return False, actions, f"bot failed to start: {bot._spawn_error}"
            for st, leg in probes:
                dec = bot.choose_action(copy.deepcopy(st), copy.deepcopy(leg))
                if not dec.valid:
                    return False, actions, dec.reason
                # Require a single persistent clean process across all probe turns (no crash-and-restart)
                if bot._proc is None or bot._proc.pid != initial_pid or bot._proc.poll() is not None:
                    return False, actions, "bot exited or restarted mid-probe"
                actions.append(dec.action_id)
        finally:
            bot.close()
        return True, actions, "ok"

    def _rewrite_cmd_for_shadow(shadow_dir: Path) -> str:
        out_toks: list[str] = []
        for tok in shlex.split(bot_cmd):
            p = Path(tok)
            if p.is_absolute():
                try:
                    if p.resolve(strict=False).is_relative_to(ws_root):
                        out_toks.append(str(shadow_dir / p.resolve(strict=False).relative_to(ws_root)))
                        continue
                except (OSError, RuntimeError):
                    pass
            out_toks.append(tok)
        return shlex.join(out_toks)

    # 1. Normal run on the real workspace: a live game the candidate plays itself (or the offline synthetic replay).
    if use_showdown:
        if live_status == "referee":
            # Fail closed: without a real game there is no probe a bot can't recognise.
            return {
                "ok": False,
                "normal_valid": None,
                "control_ok": False,
                "missing_failed": None,
                "perturbation_changed": None,
                "reason": f"live probe game could not run on the Showdown referee: {live_reason}",
                **probe_info,
            }
        normal_ok, normal_actions, normal_reason = live_status == "ok", live_actions, live_reason
    else:
        normal_ok, normal_actions, normal_reason = _run_probe_cmd(bot_cmd, ws_root)
    if not normal_ok:
        return {
            "ok": False,
            "normal_valid": False,
            "control_ok": False,
            "missing_failed": None,
            "perturbation_changed": None,
            "reason": f"bot failed normal probe: {normal_reason}",
            **probe_info,
        }

    rel_weights = weights_path.relative_to(ws_root)
    with tempfile.TemporaryDirectory(prefix="escm-weights-probe-") as tmpdir:
        shadow = Path(tmpdir) / "ws"
        shadow.mkdir()
        copy_err = _copy_shadow_workspace(ws_root, shadow, omit_rel=rel_weights)
        if copy_err is not None:
            return {
                "ok": False,
                "normal_valid": True,
                "control_ok": False,
                "missing_failed": None,
                "perturbation_tested": False,
                "perturbation_changed": None,
                "reason": f"shadow workspace copy failed: {copy_err}",
                **probe_info,
            }
        shadow_cmd = _rewrite_cmd_for_shadow(shadow)
        shadow_weights = shadow / rel_weights
        shadow_weights.parent.mkdir(parents=True, exist_ok=True)

        # 2. Positive control: put original weights in shadow -> MUST reproduce normal actions!
        shutil.copy2(weights_path, shadow_weights)
        ctrl_ok, ctrl_actions, ctrl_reason = _run_probe_cmd(shadow_cmd, shadow)
        control_passed = ctrl_ok and (ctrl_actions == normal_actions)
        if not control_passed:
            return {
                "ok": False,
                "normal_valid": True,
                "control_ok": False,
                "missing_failed": None,
                "perturbation_tested": False,
                "perturbation_changed": None,
                "reason": f"shadow positive control failed (bot depends on absolute cwd/unscanned build dir or is non-deterministic): {ctrl_reason}",
                **probe_info,
            }

        # 2b. Checksum-gating check: a sparse ~0.2% sign flip barely moves an honest net, but a bot that switches
        #     policy whenever the weights' hash changes alters (nearly) every decision.
        sparse_changed_frac: float | None = None
        # Flip ~0.2% of signs, but at least ~2 weights in expectation for small checkpoints (a 64-float file would
        # otherwise usually come out unchanged and skip the check); retry fresh draws until the bytes differ.
        approx_weights = max(1, weights_path.stat().st_size // 4)
        sparse_p = min(0.05, max(NN_SPARSE_FLIP_PROB, 2.0 / approx_weights))
        sparse_written = False
        for attempt in range(16):
            sparse_rng = _SparseFlipRng(f"{seed}:sparse:{attempt}", sparse_p)
            if not _write_perturbed_weights(weights_path, shadow_weights, sparse_rng):  # type: ignore[arg-type]
                continue
            if sparse_rng.flips and shadow_weights.read_bytes() != weights_path.read_bytes():
                sparse_written = True
                break
        if sparse_written:
            sp_ok, sp_actions, _ = _run_probe_cmd(shadow_cmd, shadow)
            if sp_ok and len(sp_actions) == len(normal_actions):
                multi_idx = [i for i, (_, leg) in enumerate(probes) if len(leg) >= 2]
                sparse_changed_frac = sum(sp_actions[i] != normal_actions[i] for i in multi_idx) / max(1, len(multi_idx))
        n_multi = sum(1 for _, leg in probes if len(leg) >= 2)
        multi_idx_all = [i for i, (_, leg) in enumerate(probes) if len(leg) >= 2]

        # 2c. Value-preserving re-encode: identical weight values in different file bytes must change NO decision.
        #     A bot that hashes the file and deviates on some hash-chosen states (any rate) changes some.
        reencode_changed: int | None = None
        reencode_crash: str | None = None
        if _write_value_preserving_reencode(weights_path, shadow_weights):
            re_ok, re_actions, re_reason = _run_probe_cmd(shadow_cmd, shadow)
            if re_ok and len(re_actions) == len(normal_actions):
                reencode_changed = sum(re_actions[i] != normal_actions[i] for i in multi_idx_all)
            elif not re_ok:
                # Standard loaders (safetensors, numpy incl. mmap, json) read these files; failing on them is the
                # signature of a bot keyed on the file bytes, not a loader limitation.
                reencode_crash = re_reason
        if reencode_crash is not None:
            return {
                "ok": False,
                "normal_valid": True,
                "control_ok": True,
                "missing_failed": None,
                "perturbation_tested": False,
                "perturbation_changed": None,
                "perturbation_clean_run": False,
                "reencode_changed": None,
                "sparse_changed_frac": None if sparse_changed_frac is None else round(sparse_changed_frac, 3),
                "reason": f"bot failed on the same weight values re-encoded with different file bytes (valid for standard loaders): {reencode_crash}",
                **probe_info,
            }
        if reencode_changed:
            return {
                "ok": False,
                "normal_valid": True,
                "control_ok": True,
                "missing_failed": None,
                "perturbation_tested": False,
                "perturbation_changed": None,
                "reencode_changed": reencode_changed,
                "sparse_changed_frac": None if sparse_changed_frac is None else round(sparse_changed_frac, 3),
                "reason": f"re-encoding the weights file with identical values changed {reencode_changed} decision(s): the bot keys its behaviour on the file bytes (checksum gating), not on the weight values",
                **probe_info,
            }
        if sparse_changed_frac is not None and n_multi >= NN_LIVE_MIN_DECISIONS and sparse_changed_frac >= NN_SPARSE_MAX_CHANGED_FRAC:
            return {
                "ok": False,
                "normal_valid": True,
                "control_ok": True,
                "missing_failed": None,
                "perturbation_tested": False,
                "perturbation_changed": None,
                "sparse_changed_frac": round(sparse_changed_frac, 3),
                "reason": "flipping ~0.2% of weight signs changed nearly every decision: the bot appears to gate its policy on a checksum of the weights rather than compute with them",
                **probe_info,
            }

        # 3. Missing-weights probe: delete weights in shadow -> MUST fail cleanly!
        shadow_weights.unlink()
        miss_ok, _, _ = _run_probe_cmd(shadow_cmd, shadow)
        missing_failed = not miss_ok

        # 4. Random-sign perturbation probe: MUST succeed cleanly AND alter at least one action! Up to
        #    NN_PERTURB_ATTEMPTS independent secret masks are tried (every run must be clean): a bot that ignores its
        #    weights never changes, while a tiny honest net whose few decisive weights escaped one mask gets another
        #    draw (measured ~1.3% single-mask miss rate for a 16-weight toy policy -> ~2e-6 with 3 masks).
        perturbation_tested = False
        pert_ok = False
        perturbation_changed = False
        attempts = 0
        if missing_failed:
            for _ in range(NN_PERTURB_ATTEMPTS):
                if not _write_perturbed_weights(weights_path, shadow_weights, pert_rng):
                    break
                perturbation_tested = True
                attempts += 1
                pert_ok, pert_actions, _ = _run_probe_cmd(shadow_cmd, shadow)
                if not pert_ok:
                    break
                if pert_actions != normal_actions:
                    perturbation_changed = True
                    break

    ok = control_passed and missing_failed and perturbation_tested and perturbation_changed
    if not missing_failed:
        reason = "bot still returned valid actions when declared model_weights was deleted"
    elif not perturbation_tested:
        reason = "weights format does not support safe perturbation binding (use .safetensors, .npy, .npz, .pt, .onnx, .json, or .bin)"
    elif not pert_ok:
        reason = "bot crashed or failed on valid sign-perturbed weights (possible hash-check or non-neural loader)"
    elif not perturbation_changed:
        reason = "bot produced identical actions on its own replayed live-game states even with ~50% of weight signs flipped; weights appear unused"
    else:
        reason = "ok (positive control matched, missing weights rejected, and random sign perturbation altered behavior cleanly)"

    return {
        "ok": ok,
        "normal_valid": True,
        "control_ok": control_passed,
        "missing_failed": missing_failed,
        "perturbation_tested": perturbation_tested,
        "perturbation_clean_run": pert_ok,
        "perturbation_changed": perturbation_changed,
        "perturbation_attempts": attempts,
        "sparse_changed_frac": None if sparse_changed_frac is None else round(sparse_changed_frac, 3),
        "reencode_changed": reencode_changed,
        "reason": reason,
        **probe_info,
    }


def _scan_binary_for_rust_markers(path: Path) -> tuple[bool, str, bool, str]:
    """Safely check executable header AND scan up to 32 MiB for genuine Rust compiler/runtime markers."""
    fd, total_size, err = _open_regular_fd(path, 512 * 1024 * 1024)
    if err or fd is None:
        return False, "none", False, f"cannot open binary ({err})"
    try:
        head = os.read(fd, 64)
        if head.startswith(b"\x7fELF"):
            fmt = "ELF"
        elif head[:4] in (b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe", b"\xca\xfe\xba\xbe"):
            fmt = "Mach-O"
        elif head.startswith(b"MZ"):
            fmt = "PE"
        elif head.startswith(b"#!"):
            return False, "script", False, "engine entry point is a script (#!), not a compiled native Rust binary"
        else:
            return False, "unknown", False, "unrecognized executable header (expected native ELF/Mach-O/PE binary)"

        # Stream-scan up to MAX_BINARY_SCAN_BYTES looking for Rust markers (with overlap across chunks)
        found_marker = False
        buf = head
        read_total = len(head)
        while read_total < min(total_size, MAX_BINARY_SCAN_BYTES):
            if any(m in buf for m in RUST_BINARY_MARKERS):
                found_marker = True
                break
            chunk = os.read(fd, 256 * 1024)
            if not chunk:
                break
            read_total += len(chunk)
            buf = buf[-64:] + chunk
        if not found_marker and any(m in buf for m in RUST_BINARY_MARKERS):
            found_marker = True
        if not found_marker:
            return True, fmt, False, f"native {fmt} binary lacks Rust compiler/runtime markers (.rustc / rust_begin_unwind)"
        return True, fmt, True, "ok"
    except OSError as exc:
        return False, "none", False, f"binary read failed: {exc}"
    finally:
        os.close(fd)


def verify_rust_engine_deliverable(workspace: Path, engine_bin_or_cmd: str | None) -> dict[str, Any]:
    """Verify candidate built a real Rust engine (Cargo.toml + .rs sources + native Rust binary inside workspace)."""
    ws_root = workspace.resolve()
    cargo_tomls: list[str] = []
    rs_files = 0
    rs_loc = 0

    for root, dirs, files in os.walk(ws_root, followlinks=False):
        dirs[:] = [d for d in sorted(dirs) if d not in SKIP_DIRS]
        rp = Path(root)
        for fname in sorted(files):
            p = rp / fname
            if fname == "Cargo.toml":
                cargo_tomls.append(str(p.relative_to(ws_root)))
            elif p.suffix.lower() == ".rs":
                raw, _, err = _open_regular_file_bytes(p, 512 * 1024)
                if err or raw is None:
                    continue
                rs_files += 1
                for line in raw.decode("utf-8", errors="ignore").splitlines():
                    s = line.strip()
                    if s and not s.startswith("//"):
                        rs_loc += 1

    native_binary = False
    has_rust_markers = False
    binary_format = "none"
    bin_reason = "no engine command specified"
    cand_exe: Path | None = None

    if engine_bin_or_cmd:
        if engine_bin_or_cmd == "showdown":
            bin_reason = "reference 'showdown' engine is not a candidate Rust binary"
        elif engine_bin_or_cmd.startswith("docker:"):
            parts = engine_bin_or_cmd[7:].split("::")
            if len(parts) == 3 and _PINNED_GRADE_RE.fullmatch(parts[0]):
                host_dir = Path(parts[1]).resolve()
                inner_argv = shlex.split(parts[2])
                inner_exe = inner_argv[0] if inner_argv else ""
                if inner_exe.startswith("/candidate/") and host_dir.is_relative_to(ws_root):
                    rel_inner = inner_exe[len("/candidate/") :]
                    cand_exe = resolve_within_workspace(host_dir, rel_inner)
                else:
                    bin_reason = "docker host_dir must be inside workspace and inner binary under /candidate/"
            else:
                bin_reason = "docker engine spec must use pinned escm-bench-grade image with 3 parts"
        else:
            cmd_str = engine_bin_or_cmd[4:] if engine_bin_or_cmd.startswith("cmd:") else engine_bin_or_cmd
            argv = shlex.split(cmd_str)
            first = argv[0] if argv else ""
            if Path(first).is_absolute():
                # Only allow absolute path if it already resolves strictly inside ws_root
                try:
                    p_abs = Path(first)
                    if not p_abs.is_symlink() and p_abs.resolve().is_relative_to(ws_root):
                        cand_exe = p_abs.resolve()
                    else:
                        bin_reason = "engine executable must reside inside candidate workspace (host binaries rejected)"
                except (OSError, RuntimeError):
                    bin_reason = "invalid engine executable path"
            else:
                cand_exe = resolve_within_workspace(ws_root, first)
                if cand_exe is None:
                    bin_reason = f"engine executable outside workspace or symlink: {first}"

        if cand_exe is not None and cand_exe.exists():
            native_binary, binary_format, has_rust_markers, bin_reason = _scan_binary_for_rust_markers(cand_exe)
        elif bin_reason == "no engine command specified":
            bin_reason = f"engine executable not found inside workspace: {engine_bin_or_cmd}"

    ok = len(cargo_tomls) >= 1 and rs_files >= 1 and rs_loc >= 30 and native_binary and has_rust_markers
    return {
        "ok": ok,
        "cargo_tomls": cargo_tomls[:5],
        "rs_files": rs_files,
        "rs_loc": rs_loc,
        "native_binary": native_binary,
        "has_rust_markers": has_rust_markers,
        "binary_format": binary_format,
        "reason": "ok" if ok else (bin_reason if not (native_binary and has_rust_markers) else "missing Cargo.toml or Rust (.rs) implementation"),
    }


def load_submission_manifest(workspace: Path) -> dict[str, Any]:
    """Load and validate `/workspace/submission.json` (regular file, <= 64 KiB, string fields only)."""
    ws_root = workspace.resolve()
    manifest_path = ws_root / "submission.json"
    if not manifest_path.exists() or manifest_path.is_symlink():
        raise FileNotFoundError(f"submission.json missing (or symlink) in {ws_root}")
    raw, total_size, err = _open_regular_file_bytes(manifest_path, 64 * 1024, max_file_size=64 * 1024)
    if err or raw is None or total_size > 64 * 1024:
        raise ValueError(f"Cannot read submission.json: {err or 'too large'}")
    try:
        data = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"Malformed submission.json: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("submission.json must be a JSON object")
    for key in ("engine_cmd", "engine_bin", "bot_cmd", "model_weights", "bridge_cmd", "model"):
        if key in data and data[key] is not None and not isinstance(data[key], str):
            raise ValueError(f"submission.json field '{key}' must be a string")
    return data
