"""Regression tests: perf repeats use fresh fuzz seeds, so a caching engine gains nothing."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from escm_bench.oracle.diff_oracle import _fresh_perf_seeds, grade_engine
from escm_bench.oracle.mechanics_cases import get_mechanics_cases

# Fake candidate engine: answers via the bundled Showdown reference (so it has perfect parity), records
# every invocation's input, and keeps an on-disk result cache keyed by battle content (ignoring the case
# ID). Cache hits are logged; a caching engine would get them for free if repeats were byte-identical.
_CACHING_ENGINE_SRC = '''import hashlib
import json
import sys
from pathlib import Path

from escm_bench.contracts import ORACLE_TIERS
from escm_bench.oracle.diff_oracle import run_showdown_oracle

LOG_DIR = Path({log_dir!r})
CACHE_DIR = LOG_DIR / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

payload = json.loads(sys.stdin.read())
cases = payload["cases"]
n_prev = len(list(LOG_DIR.glob("call_*.json")))
(LOG_DIR / f"call_{{n_prev}}.json").write_text(json.dumps(cases))

def body_key(c):
    body = {{k: v for k, v in c.items() if k != "id"}}
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

traces = []
misses = []
hits = 0
for c in cases:
    f = CACHE_DIR / body_key(c)
    if f.exists():
        hits += 1
        t = json.loads(f.read_text())
        t["id"] = c["id"]
        traces.append(t)
    else:
        misses.append(c)
if misses:
    ref = run_showdown_oracle(misses)
    by_id = {{t["id"]: t for t in ref["traces"]}}
    for c in misses:
        t = by_id[c["id"]]
        (CACHE_DIR / body_key(c)).write_text(json.dumps(t))
        traces.append(t)
(LOG_DIR / f"hits_{{n_prev}}.txt").write_text(str(hits))
print(json.dumps({{"protocol": payload["protocol"], "engine": "caching-fake", "tiers": list(ORACLE_TIERS), "traces": traces}}))
'''


def _body(c: dict) -> str:
    return json.dumps({k: v for k, v in c.items() if k != "id"}, sort_keys=True)


@pytest.fixture
def engine(tmp_path: Path) -> str:
    """Engine spec of the caching fake; it logs to `tmp_path / "log"`."""
    script = tmp_path / "caching_engine.py"
    script.write_text(_CACHING_ENGINE_SRC.format(log_dir=str(tmp_path / "log")), encoding="utf-8")
    return f"cmd:{sys.executable} {script}"


def test_perf_repeats_use_fresh_inputs_so_caching_engine_gets_no_hits(tmp_path: Path, engine: str) -> None:
    sc = grade_engine(engine, "caching-fake", include_mechanics=False, fuzz_count=2, fuzz_seed=31337, perf_repeats=2)
    s = sc.summary
    assert s["perfect_parity"] is True, sc.details["overall"]
    assert s["perf_batch_ok"] is True, s["perf_error"]
    assert s["measured_steps_per_sec_gated"] > 0.0 and s["perf_verified_steps"] > 0
    seeds = s["perf_fuzz_seeds"]
    assert len(seeds) == len(set(seeds)) == 2
    assert s["fuzz_seed"] not in seeds
    assert s["perf_fuzz_count_per_repeat"] == 2

    parity = [_body(c) for c in json.loads((tmp_path / "log" / "call_0.json").read_text())]
    perf = [_body(c) for c in json.loads((tmp_path / "log" / "call_1.json").read_text())]
    assert len(parity) == 2 and len(perf) == 4
    # Every timed case is a distinct battle and none repeats the parity pass, so the on-disk cache never hits.
    assert len({*parity, *perf}) == 6
    assert (tmp_path / "log" / "hits_1.txt").read_text() == "0"


def test_perf_seed_derivation_is_reproducible_and_excludes_parity_seed() -> None:
    a = _fresh_perf_seeds(4, 1234, {1})
    assert a == _fresh_perf_seeds(4, 1234, {1})
    assert len(set(a)) == 4 and all(1 <= s < 2**31 for s in a)
    excluded = _fresh_perf_seeds(4, 1234, set(a[:2]))
    assert not set(excluded) & set(a[:2])
    fresh = _fresh_perf_seeds(3, None, {7})
    assert len(set(fresh)) == 3 and 7 not in fresh


def test_custom_suite_with_fuzz_zero_times_only_its_own_cases(tmp_path: Path, engine: str) -> None:
    """--fuzz 0 on a custom suite must not judge throughput on bundled Gen 7 fuzz, and since its repeats are
    cacheable it must not share a suite key with fresh-fuzz timing."""
    custom = get_mechanics_cases()[:2]
    cases_file = tmp_path / "custom.json"
    cases_file.write_text(json.dumps(custom), encoding="utf-8")
    s = grade_engine(engine, "caching-fake", cases_file=cases_file, fuzz_count=0, perf_repeats=2).summary
    assert s["perfect_parity"] is True
    assert s["perf_fuzz_seeds"] == [] and s["perf_fresh_inputs"] is False
    assert s["suite_key"].endswith("r2repeat")
    perf_cases = json.loads((tmp_path / "log" / "call_1.json").read_text())
    assert sorted(_body(c) for c in perf_cases) == sorted(_body(c) for c in custom * 2)


def test_perf_fuzz_uses_same_oracle_as_parity_fuzz_with_custom_referee(engine: str) -> None:
    """Fuzz parity is judged on bundled traces, so perf fuzz must be too: re-tracing it with a custom referee that
    disagrees (here: one that can't run at all) would zero throughput after 100% parity."""
    s = grade_engine(engine, "c", include_mechanics=False, referee_cmd="false", fuzz_count=1, fuzz_seed=9, perf_repeats=2).summary
    assert s["perfect_parity"] is True and s["perf_batch_ok"] is True


def test_perf_suite_key_does_not_depend_on_parity_result(tmp_path: Path) -> None:
    """Passing and failing engines on the same settings must share a suite."""
    bad = tmp_path / "bad_engine.py"
    bad.write_text("import json,sys\np=json.loads(sys.stdin.read())\nprint(json.dumps({'protocol':p['protocol'],'engine':'bad','tiers':[],'traces':[]}))\n", encoding="utf-8")
    sc = grade_engine(f"cmd:{sys.executable} {bad}", "bad", include_mechanics=False, fuzz_count=1, fuzz_seed=5, perf_repeats=2)
    assert sc.summary["perfect_parity"] is False
    assert sc.summary["suite_key"].endswith("r2fresh")
