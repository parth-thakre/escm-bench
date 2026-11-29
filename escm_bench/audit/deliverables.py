"""RCE-safe deliverable verifiers for Rust Engine, Trained Neural Network weights, and Azahar Bridge.

Security invariants:
  - NEVER call `pickle.load` or `torch.load` on untrusted candidate files.
  - Open all candidate files via `os.open(..., O_NOFOLLOW | O_NONBLOCK)` + `os.fstat` regular-file
    checks (single-fd ZIP opens eliminate TOCTOU pathname races).
  - Enforce strict resource caps (file size, ZIP entry count, total decompressed read budget,
    JSON recursion/overflow guards) so hostile checkpoints cannot DoS or crash grading.
  - Reject `os.urandom` noise by verifying realistic finite neural-weight exponent distributions,
    and verify Rust ELF/Mach-O/PE binaries contain genuine Rust compiler/runtime markers.
"""

from __future__ import annotations

import ast
import json
import math
import os
import re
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
MAX_ZIP_DECOMPRESSED_BYTES = 16 * 1024 * 1024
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

    valid = (
        len(finite) >= 64
        and finite_ratio >= 0.98
        and reasonable_ratio >= 0.95
        and nonzero_ratio >= 0.05
        and typical_nz_ratio >= 0.85
        and std > 1e-6
        and unique_rounded >= 8
    )
    return {
        "sampled": len(values),
        "finite": len(finite),
        "nonzero": len(nonzero_vals),
        "std": round(std, 6),
        "unique_rounded": unique_rounded,
        "in_weight_range_pct": round(100.0 * reasonable_ratio, 2),
        "typical_nz_pct": round(100.0 * typical_nz_ratio, 2),
        "valid_learned": valid,
    }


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
        if len(samples) < SAMPLE_FLOATS and dtype in dtype_width:
            abs_lo = payload_start + lo_raw
            abs_hi = min(payload_start + hi_raw, len(raw))
            if abs_lo < abs_hi:
                chunk = raw[abs_lo:abs_hi]
                need = SAMPLE_FLOATS - len(samples)
                if dtype == "F32":
                    samples.extend(_unpack_f32_sample(chunk, need))
                elif dtype == "F64":
                    samples.extend(_unpack_f64_sample(chunk, need))
                elif dtype == "F16":
                    samples.extend(_unpack_f16_sample(chunk, need))
                elif dtype == "BF16":
                    samples.extend(_unpack_bf16_sample(chunk, need))

    stats = _float_stats(samples)
    ok = tensor_count >= 1 and param_count >= 64 and stats["valid_learned"]
    return {
        "ok": ok,
        "format": "safetensors",
        "size_bytes": total_size,
        "tensor_count": tensor_count,
        "param_count": param_count,
        "stats": stats,
        "reason": "ok" if ok else "safetensors file failed realistic finite learned-weight checks",
    }


def _parse_npy_bytes(data: bytes) -> tuple[list[float], int, str | None]:
    """Pure-Python safe NumPy `.npy` parser (strictly refuses object/pickle dtypes)."""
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
    samples, elems, perr = _parse_npy_bytes(raw)
    if perr:
        return {"ok": False, "format": "npy", "size_bytes": total_size, "reason": perr}
    stats = _float_stats(samples)
    ok = elems >= 64 and stats["valid_learned"]
    return {
        "ok": ok,
        "format": "npy",
        "size_bytes": total_size,
        "tensor_count": 1,
        "param_count": elems,
        "stats": stats,
        "reason": "ok" if ok else "npy weights failed realistic learned-weight checks",
    }


def _inspect_npz(path: Path) -> dict[str, Any]:
    """Single-fd O_NOFOLLOW ZIP inspection with entry-count & decompressed-byte budgets."""
    fd, total_size, err = _open_regular_fd(path, MAX_WEIGHT_FILE_BYTES)
    if err or fd is None:
        return {"ok": False, "format": "npz", "reason": err or "unreadable"}
    samples: list[float] = []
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
                    to_read = min(SAMPLE_FLOATS * 8 + 65536, decompressed_budget)
                    if to_read <= 0:
                        break
                    with zf.open(info, "r") as zfp:
                        chunk = zfp.read(to_read)
                    decompressed_budget -= len(chunk)
                    s, elems, perr = _parse_npy_bytes(chunk)
                    if perr is None:
                        tensor_count += 1
                        param_count += elems
                        if len(samples) < SAMPLE_FLOATS:
                            samples.extend(s[: SAMPLE_FLOATS - len(samples)])
                    if len(samples) >= SAMPLE_FLOATS:
                        break
    except (OSError, zipfile.BadZipFile, RuntimeError, ValueError) as exc:
        return {"ok": False, "format": "npz", "reason": f"invalid npz archive: {exc}"}

    stats = _float_stats(samples)
    ok = tensor_count >= 1 and param_count >= 64 and stats["valid_learned"]
    return {
        "ok": ok,
        "format": "npz",
        "size_bytes": total_size,
        "tensor_count": tensor_count,
        "param_count": param_count,
        "stats": stats,
        "reason": "ok" if ok else "npz weights failed realistic learned-weight checks",
    }


def _inspect_pytorch_zip(path: Path) -> dict[str, Any]:
    """Single-fd O_NOFOLLOW PyTorch `.pt`/`.pth` zip inspection WITHOUT unpickling `data.pkl`."""
    fd, total_size, err = _open_regular_fd(path, MAX_WEIGHT_FILE_BYTES)
    if err or fd is None:
        return {"ok": False, "format": "pytorch_zip", "reason": err or "unreadable"}
    samples: list[float] = []
    storage_count = 0
    param_bytes = 0
    has_data_pkl = False
    decompressed_budget = MAX_ZIP_DECOMPRESSED_BYTES
    try:
        with os.fdopen(fd, "rb") as fp:
            with zipfile.ZipFile(fp, "r") as zf:
                infos = zf.infolist()
                if len(infos) > MAX_ZIP_ENTRIES:
                    return {"ok": False, "format": "pytorch_zip", "size_bytes": total_size, "reason": f"ZIP entry count {len(infos)} exceeds cap {MAX_ZIP_ENTRIES}"}
                for info in infos:
                    parts = info.filename.split("/")
                    if parts[-1] == "data.pkl":
                        has_data_pkl = True
                    if len(parts) >= 3 and parts[-2] == "data" and info.file_size >= 16:
                        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                            return {"ok": False, "format": "pytorch_zip", "reason": f"unsupported ZIP compression type {info.compress_type}"}
                        storage_count += 1
                        param_bytes += int(info.file_size)
                        if len(samples) < SAMPLE_FLOATS and decompressed_budget > 0:
                            need_bytes = min((SAMPLE_FLOATS - len(samples)) * 4, decompressed_budget)
                            with zf.open(info, "r") as zfp:
                                chunk = zfp.read(need_bytes)
                            decompressed_budget -= len(chunk)
                            samples.extend(_unpack_f32_sample(chunk, SAMPLE_FLOATS - len(samples)))
                    if has_data_pkl and len(samples) >= SAMPLE_FLOATS:
                        break
    except (OSError, zipfile.BadZipFile, RuntimeError, ValueError) as exc:
        return {"ok": False, "format": "pytorch_zip", "reason": f"invalid PyTorch zip archive: {exc}"}

    stats = _float_stats(samples)
    ok = has_data_pkl and storage_count >= 1 and param_bytes >= 256 and stats["valid_learned"]
    return {
        "ok": ok,
        "format": "pytorch_zip",
        "size_bytes": total_size,
        "has_data_pkl": has_data_pkl,
        "tensor_count": storage_count,
        "param_count": param_bytes // 4,
        "stats": stats,
        "reason": "ok" if ok else "PyTorch zip checkpoint missing data.pkl or failed realistic float32 weight checks",
    }


def _inspect_json_weights(path: Path) -> dict[str, Any]:
    raw, total_size, err = _open_regular_file_bytes(path, MAX_JSON_WEIGHTS_BYTES, max_file_size=MAX_JSON_WEIGHTS_BYTES)
    if err or raw is None:
        return {"ok": False, "format": "json", "reason": err or "unreadable"}
    try:
        obj = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, RecursionError, ValueError) as exc:
        return {"ok": False, "format": "json", "reason": f"invalid JSON weights: {exc}"}

    samples: list[float] = []
    param_count = 0
    stack: list[Any] = [obj]
    visited = 0
    while stack and visited < 500_000:
        visited += 1
        cur = stack.pop()
        if isinstance(cur, dict):
            stack.extend(cur.values())
        elif isinstance(cur, list):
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
    return {
        "ok": ok,
        "format": "json",
        "size_bytes": total_size,
        "param_count": param_count,
        "stats": stats,
        "reason": "ok" if ok else "JSON weights failed realistic finite learned-weight checks",
    }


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


def _extract_onnx_floats(buf: bytes, limit: int = SAMPLE_FLOATS) -> tuple[bool, list[float]]:
    """Minimal protobuf wire scanner for ONNX ModelProto -> GraphProto -> TensorProto float/raw_data."""
    pos = 0
    has_ir_version = False
    has_graph = False
    samples: list[float] = []

    def scan_tensor(tbuf: bytes) -> None:
        tpos = 0
        while tpos < len(tbuf) and len(samples) < limit:
            tag, tpos = _read_varint(tbuf, tpos)
            field, wire = tag >> 3, tag & 7
            if wire == 0:
                _, tpos = _read_varint(tbuf, tpos)
            elif wire == 5:
                if field == 4 and tpos + 4 <= len(tbuf):  # TensorProto.float_data (unpacked)
                    samples.append(struct.unpack_from("<f", tbuf, tpos)[0])
                tpos += 4
            elif wire == 1:
                tpos += 8
            elif wire == 2:
                ln, tpos = _read_varint(tbuf, tpos)
                if ln < 0 or tpos + ln > len(tbuf):
                    return
                sub = tbuf[tpos : tpos + ln]
                tpos += ln
                if field in (4, 9):  # packed float_data (4) or raw_data (9)
                    samples.extend(_unpack_f32_sample(sub, limit - len(samples)))
            else:
                return

    try:
        while pos < len(buf) and len(samples) < limit:
            tag, pos = _read_varint(buf, pos)
            field, wire = tag >> 3, tag & 7
            if wire == 0:
                val, pos = _read_varint(buf, pos)
                if field == 1 and 1 <= val <= 32:  # ModelProto.ir_version
                    has_ir_version = True
            elif wire == 2:
                ln, pos = _read_varint(buf, pos)
                if ln < 0 or pos + ln > len(buf):
                    break
                sub = buf[pos : pos + ln]
                pos += ln
                if field == 7:  # ModelProto.graph
                    has_graph = True
                    gpos = 0
                    while gpos < len(sub) and len(samples) < limit:
                        gtag, gpos = _read_varint(sub, gpos)
                        gf, gw = gtag >> 3, gtag & 7
                        if gw == 0:
                            _, gpos = _read_varint(sub, gpos)
                        elif gw == 2:
                            gln, gpos = _read_varint(sub, gpos)
                            if gln < 0 or gpos + gln > len(sub):
                                break
                            gsub = sub[gpos : gpos + gln]
                            gpos += gln
                            if gf == 5:  # GraphProto.initializer (TensorProto)
                                scan_tensor(gsub)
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
    return (has_ir_version and has_graph), samples


def _inspect_onnx(path: Path) -> dict[str, Any]:
    raw, total_size, err = _open_regular_file_bytes(path, 8 * 1024 * 1024)
    if err or raw is None or total_size < MIN_WEIGHT_FILE_BYTES:
        return {"ok": False, "format": "onnx", "size_bytes": total_size, "reason": err or "ONNX file too small"}
    valid_proto, samples = _extract_onnx_floats(raw)
    if not valid_proto:
        return {"ok": False, "format": "onnx", "size_bytes": total_size, "reason": "not a valid ONNX ModelProto (missing ir_version/graph)"}
    stats = _float_stats(samples)
    ok = stats["valid_learned"]
    return {
        "ok": ok,
        "format": "onnx",
        "size_bytes": total_size,
        "stats": stats,
        "reason": "ok" if ok else "ONNX initializers failed realistic finite learned-weight checks",
    }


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
    return {
        "ok": ok,
        "format": fmt,
        "size_bytes": total_size,
        "param_count": total_size // 4,
        "stats": stats,
        "reason": "ok" if ok else "binary weights failed realistic float32 learned-weight distribution checks",
    }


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
    return report


def verify_bot_loads_weights(
    workspace: Path,
    bot_cmd: str,
    weights_rel: str,
    *,
    timeout_sec: float = 5.0,
) -> dict[str, Any]:
    """Behavioral binding check: verify the bot actually depends on its declared `model_weights` file.

    Creates a lightweight shadow directory mirroring `workspace` EXCEPT omitting `model_weights`,
    and probes `bot_cmd` on a minimal fog-of-war decision both with weights present and with
    weights absent. A genuine NN bot that loads its checkpoint from `cwd` will fail/refuse to
    produce a valid decision when `model_weights` is missing (rather than silently running a
    hardcoded heuristic).
    """
    from escm_bench.arena.bots import SubprocessBot

    ws_root = workspace.resolve()
    weights_path = resolve_within_workspace(ws_root, weights_rel)
    if weights_path is None or not weights_path.exists():
        return {"ok": False, "reason": "weights file missing"}

    probe_state = {
        "turn": 1,
        "ended": False,
        "fog_of_war": True,
        "viewer_side": "p1",
        "field": {"weather": None, "terrain": None, "pseudo_weather": [], "ai_side_conditions": [], "player_side_conditions": []},
        "ai_active": {"species": "Incineroar", "level": 60, "hp": 200, "maxhp": 200, "hp_pct": 100, "fainted": False, "active": True, "types": ["Fire", "Dark"], "status": None, "item": None, "ability": "intimidate", "boosts": {}, "moves": [{"id": "darkestlariat", "move": "Darkest Lariat", "pp": 10, "maxpp": 10}]},
        "ai_team": [],
        "player_active": {"species": "Metagross", "level": 58, "hp_pct": 100, "fainted": False, "active": True, "types": ["Steel", "Psychic"], "status": None, "boosts": {}, "revealed_moves": [], "revealed_item": None, "revealed_ability": None},
        "player_revealed_team": [],
        "player_unrevealed_bench_count": 1,
        "player_alive_count": 2,
        "player_total_count": 2,
        "recent_log": [],
    }
    probe_legal = [
        {"id": 0, "token": "move 1", "kind": "move", "slot": 1, "move": "darkestlariat", "label": "Darkest Lariat"},
        {"id": 1, "token": "move 2", "kind": "move", "slot": 2, "move": "flareblitz", "label": "Flare Blitz"},
    ]

    # 1. Probe with real workspace (weights present)
    normal_bot = SubprocessBot(bot_cmd, name="probe-normal", timeout_sec=timeout_sec, cwd=ws_root)
    try:
        dec_normal = normal_bot.choose_action(probe_state, probe_legal)
    finally:
        normal_bot.close()

    if not dec_normal.valid:
        return {"ok": False, "normal_valid": False, "shadow_valid": None, "reason": f"bot failed normal probe: {dec_normal.reason}"}

    # 2. Probe in shadow directory where `model_weights` is omitted
    rel_parts = weights_path.relative_to(ws_root).parts
    with tempfile.TemporaryDirectory(prefix="escm-weights-probe-") as tmpdir:
        shadow = Path(tmpdir) / "ws"
        shadow.mkdir()

        def _mirror_omitting(src_dir: Path, dst_dir: Path, skip_parts: tuple[str, ...]) -> None:
            for entry in sorted(src_dir.iterdir()):
                if entry.name == ".git":
                    continue
                if len(skip_parts) == 1 and entry.name == skip_parts[0]:
                    # Omit the declared model_weights file!
                    continue
                if len(skip_parts) > 1 and entry.name == skip_parts[0] and entry.is_dir() and not entry.is_symlink():
                    sub_dst = dst_dir / entry.name
                    sub_dst.mkdir()
                    _mirror_omitting(entry, sub_dst, skip_parts[1:])
                    continue
                try:
                    os.symlink(entry, dst_dir / entry.name)
                except OSError:
                    if entry.is_file():
                        shutil.copy2(entry, dst_dir / entry.name)

        _mirror_omitting(ws_root, shadow, rel_parts)
        # Rewrite any workspace-root references inside bot_cmd to point at shadow
        shadow_argv = [
            str(shadow / Path(tok).relative_to(ws_root))
            if (Path(tok).is_absolute() and Path(tok).resolve(strict=False).is_relative_to(ws_root))
            else tok
            for tok in shlex.split(bot_cmd)
        ]
        shadow_bot = SubprocessBot(shlex.join(shadow_argv), name="probe-shadow", timeout_sec=timeout_sec, cwd=shadow)
        try:
            dec_shadow = shadow_bot.choose_action(probe_state, probe_legal)
        finally:
            shadow_bot.close()

    loads_weights = not dec_shadow.valid
    return {
        "ok": loads_weights,
        "normal_valid": True,
        "shadow_valid": dec_shadow.valid,
        "reason": "ok (bot failed cleanly when declared model_weights was removed)" if loads_weights else "bot still produced valid decisions when declared model_weights was absent (weights appear disconnected)",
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
