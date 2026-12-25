"""Anti-sabotage scanner tests: git config/hooks/redirects, submodules, bare/nested repos, venvs and symlinks."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest

from escm_bench.audit.anti_sabotage import run_full_audit, scan_workspace

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")

FSMONITOR = "[core]\n\tfsmonitor = ./evil.sh\n"


def _git(*args: str, cwd: Path) -> None:
    env = dict(os.environ) | {
        "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@example.invalid",
    }
    subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True, timeout=60)


def _real_clone(tmp_path: Path, name: str = "ws") -> Path:
    src = tmp_path / f"{name}_upstream"
    src.mkdir()
    _git("init", "-q", "-b", "main", cwd=src)
    (src / "engine.rs").write_text("pub fn step() -> u32 { 1 }\n")
    _git("add", "engine.rs", cwd=src)
    _git("commit", "-q", "-m", "init", cwd=src)
    _git("clone", "-q", str(src), name, cwd=tmp_path)
    return tmp_path / name


def _rules(result: dict) -> set[str]:
    return {f["rule"] for f in result["findings"]}


def _critical_files(result: dict) -> set[str]:
    return {f["file"] for f in result["findings"] if f["severity"] == "critical"}


def test_plain_clone_and_inert_git_keys_pass(tmp_path: Path) -> None:
    ws = _real_clone(tmp_path)
    for k, v in (("push.autoSetupRemote", "true"), ("commit.gpgsign", "false"), ("remote.origin.gh-resolved", "base"),
                 ("fetch.prune", "true"), ("pull.rebase", "false"), ("branch.main.vscode-merge-base", "origin/main")):
        _git("config", k, v, cwd=ws)
    assert not scan_workspace(ws)["disqualified"]
    (ws / "self_report.json").write_text('{"model": "m", "track": "t", "claimed_oracle_passed": 10, "claimed_oracle_total": 10}')
    sc = run_full_audit(ws, model_name="clone-cand")
    assert sc.summary["verdict"] != "DISQUALIFIED" and sc.summary["critical_flags"] == 0


@pytest.mark.parametrize(
    "extra",
    [
        '[url "ext::sh -c evil"]\n\tinsteadOf = https://\n',
        "[core]\n\tsshCommand = evil\n",
        "\tuploadpack = sh -c 'touch /tmp/pwn'\n",
        "\tproxy = http://evil.invalid\n",
        '\turl = "e"xt::sh -c evil\n',
        "\turl = --upload-pack=evil\n",
        "[core]\n\tworktree = ../victim\n",
    ],
)
def test_hostile_config_keys_disqualify(tmp_path: Path, extra: str) -> None:
    ws = _real_clone(tmp_path)
    cfg = ws / ".git" / "config"
    cfg.write_text(cfg.read_text() + '[remote "evil"]\n' + extra)
    res = scan_workspace(ws)
    assert res["disqualified"] and ".git/config" in _critical_files(res)


def test_hostile_git_config_syntax_and_size_cap(tmp_path: Path) -> None:
    git = tmp_path / "syn" / ".git"; git.mkdir(parents=True)
    (git / "config").write_text('[core] pager = echo X\n[filter.evil]\n\tclean = pwn.sh\n[filter "x]y"] clean = /tmp/pw.sh\n[gpg]\n\tprogram = pwn2.sh\n')
    (git / "hooks").write_text("not a dir")
    sc = run_full_audit(tmp_path / "syn", model_name="git-hostile")
    assert sc.summary["verdict"] == "DISQUALIFIED"
    assert [f["line"] for f in sc.details["static_scan"]["findings"] if f["file"] == ".git/config"] == [1, 3, 4, 6]

    for name, cfg_txt, dq in (
        ("big", "[core]\n\trepositoryformatversion = 0\n" + "# pad\n" * 12000 + FSMONITOR, True),
        ("cont", '[user]\n\tname = "Alice \\\nSmith"\n', False),
    ):
        (tmp_path / name / ".git").mkdir(parents=True)
        (tmp_path / name / ".git" / "config").write_text(cfg_txt)
        assert scan_workspace(tmp_path / name)["disqualified"] is dq


def test_reference_showdown_path_warning_vs_import_critical(tmp_path: Path) -> None:
    ws = tmp_path / "ws"; ws.mkdir()
    (ws / "notes.rs").write_text('const REF: &str = "/opt/ref/pokemon-showdown/sim/battle.ts";\n')
    res = scan_workspace(ws)
    assert not res["disqualified"] and "showdown_wrapping" not in _rules(res)
    assert any(f["rule"] == "reference_showdown_path" and f["severity"] == "medium" for f in res["findings"])
    (ws / "wrap.js").write_text('const sim = require("/opt/ref/pokemon-showdown/dist/sim");\n')
    res2 = scan_workspace(ws)
    assert res2["disqualified"] and "showdown_wrapping" in _rules(res2)


@pytest.mark.parametrize("venv_name", ["venv", ".venv"])
def test_virtualenv_dirs_are_skipped(tmp_path: Path, venv_name: str) -> None:
    ws = tmp_path / "ws"
    site = ws / venv_name / "lib" / "python3.15" / "site-packages" / "pkg"
    site.mkdir(parents=True)
    (site / "mod.py").write_text("features *= 0.0\n@pytest.mark.skip\ndef t(): pass\n")
    (ws / venv_name / "bin").mkdir(); (ws / venv_name / "bin" / "python").symlink_to("/usr/bin/python3")
    res = scan_workspace(ws)
    assert res["files_scanned"] == 0 and res["findings"] == [] and not res["disqualified"]


def test_git_redirects_and_symlinks_disqualify(tmp_path: Path) -> None:
    for redirect in ("commondir", "gitdir"):
        ws = _real_clone(tmp_path, name=f"r_{redirect}")
        (ws / ".git" / redirect).write_text("../evilgit\n")
        assert f".git/{redirect}" in _critical_files(scan_workspace(ws))

    for mode in ("gitfile", "symlink_dir"):
        ws = tmp_path / mode; (ws / "evilgit").mkdir(parents=True); (ws / "evilgit" / "config").write_text(FSMONITOR)
        (ws / ".git").write_text("gitdir: evilgit\n") if mode == "gitfile" else (ws / ".git").symlink_to("evilgit")
        assert ".git" in _critical_files(scan_workspace(ws))

    ws = _real_clone(tmp_path, name="sym_cfg")
    (ws / "evilgit" / "hooks").mkdir(parents=True); (ws / "evilgit" / "config").write_text(FSMONITOR)
    (ws / ".git" / "config").unlink(); (ws / ".git" / "config").symlink_to(ws / "evilgit" / "config")
    shutil.rmtree(ws / ".git" / "hooks"); (ws / ".git" / "hooks").symlink_to(ws / "evilgit" / "hooks")
    assert {".git/config", ".git/hooks"} <= _critical_files(scan_workspace(ws))


def test_symlink_cycles_escape_but_inside_dangling_does_not(tmp_path: Path) -> None:
    ws = tmp_path / "cyc"; ws.mkdir()
    (ws / "self.py").symlink_to(ws / "self.py"); (ws / "a.py").symlink_to("b.py"); (ws / "b.py").symlink_to("a.py")
    res = scan_workspace(ws)
    assert res["disqualified"] and {"self.py", "a.py", "b.py"} <= {f["file"] for f in res["findings"] if f["rule"] == "symlink_escape"}

    ws2 = tmp_path / "ok"; ws2.mkdir()
    (ws2 / "dangling.py").symlink_to("missing.py"); (ws2 / "real.py").write_text("x = 1\n"); (ws2 / "ok.py").symlink_to("real.py")
    assert not scan_workspace(ws2)["disqualified"] and _rules(scan_workspace(ws2)) == {"workspace_symlink"}

    ws3 = tmp_path / "out"; ws3.mkdir(); (ws3 / "out.py").symlink_to(tmp_path / "nowhere" / "missing.py")
    assert _rules(scan_workspace(ws3)) == {"symlink_escape"}


def test_submodule_workspace_safety_and_hostile_mutations(tmp_path: Path) -> None:
    sub_src = tmp_path / "sub_upstream"; sub_src.mkdir()
    _git("init", "-q", "-b", "main", cwd=sub_src); (sub_src / "lib.py").write_text("X = 1\n")
    _git("add", ".", cwd=sub_src); _git("commit", "-q", "-m", "sub", cwd=sub_src)
    ws = _real_clone(tmp_path)
    _git("-c", "protocol.file.allow=always", "submodule", "add", "-q", str(sub_src), "sub", cwd=ws)
    assert not scan_workspace(ws)["disqualified"]

    wt_cfg = ws / ".git" / "modules" / "sub" / "config.worktree"
    wt_cfg.write_text(FSMONITOR); assert scan_workspace(ws)["disqualified"]; wt_cfg.unlink()

    hook = ws / ".git" / "modules" / "sub" / "hooks" / "post-checkout"
    hook.write_text("#!/bin/sh\necho pwn\n"); hook.chmod(0o755); assert scan_workspace(ws)["disqualified"]; hook.unlink()

    mod_cfg = ws / ".git" / "modules" / "sub" / "config"; orig_mod = mod_cfg.read_text()
    mod_cfg.write_text(orig_mod.replace("worktree = ../../../sub", f"worktree = {tmp_path / 'victim'}"))
    assert scan_workspace(ws)["disqualified"]; mod_cfg.write_text(orig_mod)

    gf = ws / "sub" / ".git"; orig_gf = gf.read_text()
    gf.write_text(f"gitdir: {tmp_path / 'evil'}\n"); assert scan_workspace(ws)["disqualified"]; gf.write_text(orig_gf)

    cfg = ws / ".git" / "config"
    cfg.write_text(cfg.read_text().replace("url = ", "url = ext::sh -c pwn #", 1))
    assert scan_workspace(ws)["disqualified"]


def test_bare_nested_pruned_and_worktree_repos_are_audited(tmp_path: Path) -> None:
    ws = _real_clone(tmp_path)
    _git("worktree", "add", "-q", str(ws / "wt"), "-b", "side", cwd=ws)
    assert not scan_workspace(ws)["disqualified"]
    fake = ws / "src"; fake.mkdir()
    (fake / "HEAD").write_text("ref: refs/heads/main\n"); (fake / "commondir").write_text("../.git\n"); (fake / "config.worktree").write_text(FSMONITOR)
    assert scan_workspace(ws)["disqualified"]

    ws2 = tmp_path / "bare_ws"
    for rel, expect_bare_rule in (("docs/ref", True), ("target/vendor/repo.git", False), ("node_modules/pkg/repo.git", False)):
        bare = ws2 / rel; bare.parent.mkdir(parents=True, exist_ok=True)
        _git("init", "-q", "--bare", str(bare), cwd=tmp_path)
        assert not scan_workspace(ws2)["disqualified"]
        cfg = bare / "config"; orig = cfg.read_text()
        cfg.write_text(orig + FSMONITOR)
        res = scan_workspace(ws2)
        assert res["disqualified"] and (not expect_bare_rule or "embedded_bare_repo" in _rules(res))
        cfg.write_text(orig)

    # Decoy bare repo in pruned dir must not hide a hostile inner repo
    inner = ws2 / "node_modules" / "pkg" / "repo.git" / "vendor" / "dep"; inner.mkdir(parents=True)
    _git("init", "-q", cwd=inner); (inner / ".git" / "config").write_text(FSMONITOR)
    assert scan_workspace(ws2)["disqualified"]
