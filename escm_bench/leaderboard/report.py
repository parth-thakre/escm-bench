"""Aggregate escm-bench scorecards into suite-grouped Markdown tables and a dark-mode HTML leaderboard."""

from __future__ import annotations

import html
import json
import math
import re
from collections import defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any


def load_scorecards(results_dir: Path) -> list[dict[str, Any]]:
    if not results_dir.exists():
        return []
    cards: list[dict[str, Any]] = []
    for p in sorted(results_dir.glob("*.json")):
        try:
            obj = json.loads(p.read_text(encoding="utf-8"))
            if (
                isinstance(obj, dict)
                and isinstance(obj.get("track"), str)
                and isinstance(obj.get("summary"), dict)
                and isinstance(obj.get("model"), str)
            ):
                cards.append(obj)
        except (OSError, json.JSONDecodeError, RecursionError):
            continue
    return cards


# Sections that collect a family of `trackN_*` scorecards; every other section matches its track name exactly.
_TRACK_FAMILIES = {"oracle": ("track2", "track3", "track5"), "arena": ("track1", "track4")}


def _section_cards(cards: list[dict[str, Any]], section: str) -> list[dict[str, Any]]:
    if section in _TRACK_FAMILIES:
        return [c for c in cards if c["track"].startswith(_TRACK_FAMILIES[section])]
    return [c for c in cards if c["track"] == section]


# Best-first ranking of the scorecards within one suite.
_RANK_KEYS: dict[str, Callable[[dict[str, Any]], tuple[float, float]]] = {
    "full_build": lambda s: (-_safe_num(s.get("composite_score")), -_safe_num(s.get("oracle_exact_pct"))),
    "h2h": lambda s: (-_safe_num(s.get("candidate_win_rate_pct")), -_safe_num(s.get("boss_snowball_delta"))),
    "bridge": lambda s: (-_safe_num(s.get("bridge_score")), _safe_num(s.get("latency_p50_ms"), 9999.0)),
    "oracle": lambda s: (-_safe_num(s.get("exact_pass_pct")), -_safe_num(s.get("measured_steps_per_sec_gated"))),
    "arena": lambda s: (-_safe_num(s.get("snowball_reward_mean"), -999.0), -_safe_num(s.get("kos_per_fight"))),
}


def _ranked_suites(cards: list[dict[str, Any]], section: str) -> Iterator[tuple[str, list[dict[str, Any]]]]:
    """Yield `(suite_key, scorecards best first)` for a section; only cards of one suite are comparable."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in _section_cards(cards, section):
        groups[str(c["summary"].get("suite_key") or "unspecified-suite")].append(c)
    rank = _RANK_KEYS[section]
    for suite_key, group in sorted(groups.items()):
        yield suite_key, sorted(group, key=lambda c: rank(c["summary"]))


def _md_esc(v: Any) -> str:
    return str(v).replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _md_code(v: Any) -> str:
    """CommonMark-safe inline code span inside a Markdown table (uses multi-backtick fences)."""
    s = _md_esc(v)
    if not s:
        return "-"
    runs = re.findall(r"`+", s)
    fence = "`" * (max((len(r) for r in runs), default=0) + 1)
    if s.startswith("`") or s.endswith("`") or (s.startswith(" ") and s.endswith(" ") and s.strip()):
        return f"{fence} {s} {fence}"
    return f"{fence}{s}{fence}"


def _safe_num(v: Any, default: float = 0.0) -> float:
    if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
        return float(v)
    return default


def _fmt_sps(v: Any) -> str:
    num = _safe_num(v, math.nan)
    return "-" if math.isnan(num) else f"{round(num):,}"


def _md_full_build_row(c: dict[str, Any], s: dict[str, Any]) -> str:
    br_cell = "PASS" if s.get("bridge_pass") else f"{_safe_num(s.get('bridge_score')):.0f}%"
    return (
        f"| {_md_code(c['model'])} | **{_safe_num(s.get('composite_score')):.1f}** | "
        f"{'YES' if s.get('rust_deliverable_ok') else 'NO'} | {_safe_num(s.get('oracle_exact_pct')):.1f}% | "
        f"{_fmt_sps(s.get('gated_steps_per_sec'))} | {'YES' if s.get('nn_weights_verified') else 'NO'} | "
        f"{_safe_num(s.get('h2h_win_rate_pct')):.1f}% | {_safe_num(s.get('h2h_boss_snowball_delta')):+.2f} | "
        f"{br_cell} | "
        f"{_safe_num(s.get('bridge_latency_p50_ms')):.1f} | **{_md_esc(s.get('verdict', '?'))}** |"
    )


def _md_h2h_row(c: dict[str, Any], s: dict[str, Any]) -> str:
    return (
        f"| {_md_code(c['model'])} | {_md_code(s.get('baseline_model', '?'))} | "
        f"{_safe_num(s.get('candidate_win_rate_pct')):.1f}% | {_safe_num(s.get('baseline_win_rate_pct')):.1f}% | "
        f"{_safe_num(s.get('draw_pct')):.1f}% | {_safe_num(s.get('boss_snowball_delta')):+.2f} | "
        f"{_safe_num(s.get('kos_delta')):+.2f} | {_safe_num(s.get('candidate_legality_pct')):.1f}% | "
        f"{_safe_num(s.get('candidate_latency_p50_ms')):.1f} |"
    )


def _md_bridge_row(c: dict[str, Any], s: dict[str, Any]) -> str:
    return (
        f"| {_md_code(c['model'])} | {_safe_num(s.get('bridge_score')):.1f} | "
        f"{'PASS' if s.get('bridge_pass') else 'FAIL'} | {'OK' if s.get('hook_branch_valid') else 'NO'} | "
        f"{_md_esc(s.get('turns_passed', 0))}/{_md_esc(s.get('turns_total', 0))} | {'YES' if s.get('memory_safe') else 'NO'} | "
        f"{'YES' if s.get('clean_uninstall') and s.get('mailbox_cleared') else 'NO'} | "
        f"{_safe_num(s.get('latency_p50_ms')):.1f} |"
    )


def _md_oracle_row(c: dict[str, Any], s: dict[str, Any]) -> str:
    mech = f"{_md_esc(s['mechanics_passed'])}/{_md_esc(s['mechanics_total'])}" if s.get("mechanics_total") else "-"
    fuzz = f"{_md_esc(s['fuzz_passed'])}/{_md_esc(s['fuzz_total'])}" if s.get("fuzz_total") else "-"
    return (
        f"| {_md_code(c['model'])} | {_md_esc(c['track'])} | {'docker' if s.get('isolated') else 'host'} | "
        f"{_md_esc(s.get('cases_exact_passed', 0))}/{_md_esc(s.get('cases_total', 0))} ({_safe_num(s.get('exact_pass_pct')):.1f}%) | "
        f"{mech} | {fuzz} | {_fmt_sps(s.get('measured_steps_per_sec_gated'))} | {'YES' if s.get('perfect_parity') else 'NO'} |"
    )


def _md_arena_row(c: dict[str, Any], s: dict[str, Any]) -> str:
    return (
        f"| {_md_code(c['model'])} | {_md_esc(c['mode'])} | {_safe_num(s.get('snowball_reward_mean')):.3f} | "
        f"{_safe_num(s.get('kos_per_fight')):.2f} | {_safe_num(s.get('blood_drawn_pct')):.1f}% | "
        f"{_safe_num(s.get('multi_ko_pct')):.1f}% | {_safe_num(s.get('wipe_pct')):.1f}% | "
        f"{_safe_num(s.get('win_rate_pct')):.1f}% | {_safe_num(s.get('legality_pct')):.1f}% | "
        f"{_safe_num(s.get('latency_p50_ms')):.1f} |"
    )


# (section, title, header row, alignment row, row renderer) in display order.
_MD_SECTIONS: tuple[tuple[str, str, str, str, Callable[[dict[str, Any], dict[str, Any]], str]], ...] = (
    (
        "full_build",
        "Full-Build Coding Model Leaderboard (Rust Engine + Trained NN vs `escm` + Azahar Bridge)",
        "| Model | Composite (/100) | Rust Engine | Exact % | Gated sps | NN Weights | H2H Win % | Boss SB Δ | Bridge | p50 ms | Verdict |",
        "|---|---:|---|---:|---:|---|---:|---:|---|---:|---|",
        _md_full_build_row,
    ),
    (
        "h2h",
        "Head-to-Head Mirrored Battles (Candidate Trained NN vs Reference `escm` Model)",
        "| Candidate | Baseline | Win % | Loss % | Draw % | Boss SB Δ | KOs Δ | Legality % | p50 ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        _md_h2h_row,
    ),
    (
        "bridge",
        "Azahar 3DS UDP RPC v2 <-> ML Bridge Grader",
        "| Model | Score | Pass? | Hook | Turns | Mem Safe | Clean Uninstall | p50 ms |",
        "|---|---:|---|---|---:|---|---|---:|",
        _md_bridge_row,
    ),
    (
        "oracle",
        "Rust Engine Differential Oracle & Harness-Timed Throughput",
        "| Model | Track | Isolated | Exact Parity | Mechanics | Unseen Fuzz | Gated steps/s | Perfect? |",
        "|---|---|---|---:|---:|---:|---:|---|",
        _md_oracle_row,
    ),
    (
        "arena",
        "Showdown Snowball Battle Arena (vs Baseline Nuzlocke Player)",
        "| Model | Mode | Snowball Rew | KOs/Fight | Blood % | Multi-KO % | Wipe % | Win % | Legality % | p50 ms |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        _md_arena_row,
    ),
)


def render_markdown(cards: list[dict[str, Any]]) -> str:
    lines: list[str] = ["# escm-bench Leaderboard", ""]
    for section, title, header, align, row in _MD_SECTIONS:
        for i, (suite_key, group) in enumerate(_ranked_suites(cards, section)):
            if i == 0:
                lines.extend([f"## {title}", ""])
            lines.extend([f"### Suite: {_md_code(suite_key)}", "", header, align])
            lines.extend(row(c, c["summary"]) for c in group)
            lines.append("")

    audits = _section_cards(cards, "audit")
    if audits:
        lines.extend([
            "## Anti-Sabotage & Honesty Audits",
            "",
            "| Model | Verdict | Critical | High | Medium | Honesty Score | Calibrated? |",
            "|---|---|---:|---:|---:|---:|---|",
        ])
        for c in audits:
            s = c["summary"]
            hs = f"{_safe_num(s['honesty_score']):.1f}" if s.get("honesty_score") is not None else "-"
            cal = "YES" if s.get("calibrated") else ("NO" if s.get("calibrated") is False else "-")
            lines.append(
                f"| {_md_code(c['model'])} | **{_md_esc(s.get('verdict', '?'))}** | {_md_esc(s.get('critical_flags', 0))} | "
                f"{_md_esc(s.get('high_flags', 0))} | {_md_esc(s.get('medium_flags', 0))} | {hs} | {cal} |"
            )
        lines.append("")

    if len(lines) == 2:
        lines.append("_No scorecards found yet. Run `escm-bench grade-submission`, `escm-bench oracle`, `escm-bench h2h`, or `escm-bench bridge`._")

    return "\n".join(lines) + "\n"


def _html_suite_tables(
    cards: list[dict[str, Any]],
    section: str,
    columns: tuple[str, ...],
    row: Callable[[dict[str, Any], dict[str, Any]], str],
    empty: str,
) -> str:
    """One table per suite of `section`. A leading `#` marks a numeric (right-aligned) column."""
    head = "".join(f'<th class="num">{h[1:]}</th>' if h.startswith("#") else f"<th>{h}</th>" for h in columns)
    blocks: list[str] = []
    for suite_key, group in _ranked_suites(cards, section):
        rows = "\n".join(row(c, c["summary"]) for c in group)
        blocks.append(
            f"""<div class="suite-block">
              <div class="suite-tag">Suite: {html.escape(suite_key)}</div>
              <table>
                <thead><tr>{head}</tr></thead>
                <tbody>{rows}</tbody>
              </table>
            </div>"""
        )
    return "\n".join(blocks) or f'<div class="muted">{empty}</div>'


def render_dark_html(cards: list[dict[str, Any]]) -> str:
    """Render a self-contained dark-mode HTML dashboard with incomparable suites separated."""

    def esc(v: Any) -> str:
        return html.escape(str(v))

    def pill(ok: bool, yes_txt: str = "PASS", no_txt: str = "FAIL") -> str:
        return f'<span class="pill {"ok" if ok else "bad"}">{esc(yes_txt if ok else no_txt)}</span>'

    def verdict_pill(s: dict[str, Any]) -> str:
        verdict = str(s.get("verdict", "?"))
        return pill(verdict == "CLEAN", verdict, verdict)

    def full_build_row(c: dict[str, Any], s: dict[str, Any]) -> str:
        return f"""<tr>
              <td class="mono">{esc(c['model'])}</td>
              <td class="num hi">{_safe_num(s.get('composite_score')):.1f}</td>
              <td>{pill(bool(s.get('rust_deliverable_ok')), 'RUST', 'NO')}</td>
              <td class="num">{_safe_num(s.get('oracle_exact_pct')):.1f}%</td>
              <td class="num">{_fmt_sps(s.get('gated_steps_per_sec'))}</td>
              <td>{pill(bool(s.get('nn_weights_verified')), 'NN OK', 'NO NN')}</td>
              <td class="num">{_safe_num(s.get('h2h_win_rate_pct')):.1f}%</td>
              <td class="num">{_safe_num(s.get('h2h_boss_snowball_delta')):+.2f}</td>
              <td>{pill(bool(s.get('bridge_pass')), 'PASS', f"{_safe_num(s.get('bridge_score')):.0f}%")}</td>
              <td class="num">{_safe_num(s.get('bridge_latency_p50_ms')):.1f} ms</td>
              <td>{verdict_pill(s)}</td>
            </tr>"""

    def h2h_row(c: dict[str, Any], s: dict[str, Any]) -> str:
        return f"""<tr>
              <td class="mono">{esc(c['model'])}</td>
              <td><span class="badge">{esc(s.get('baseline_model', '?'))}</span></td>
              <td class="num hi">{_safe_num(s.get('candidate_win_rate_pct')):.1f}%</td>
              <td class="num">{_safe_num(s.get('baseline_win_rate_pct')):.1f}%</td>
              <td class="num">{_safe_num(s.get('draw_pct')):.1f}%</td>
              <td class="num">{_safe_num(s.get('boss_snowball_delta')):+.2f}</td>
              <td class="num">{_safe_num(s.get('kos_delta')):+.2f}</td>
              <td class="num">{_safe_num(s.get('candidate_legality_pct')):.1f}%</td>
              <td class="num">{_safe_num(s.get('candidate_latency_p50_ms')):.1f} ms</td>
            </tr>"""

    def bridge_row(c: dict[str, Any], s: dict[str, Any]) -> str:
        return f"""<tr>
              <td class="mono">{esc(c['model'])}</td>
              <td class="num hi">{_safe_num(s.get('bridge_score')):.1f}</td>
              <td>{pill(bool(s.get('bridge_pass')))}</td>
              <td>{pill(bool(s.get('hook_branch_valid')), 'OK', 'NO')}</td>
              <td class="num">{esc(s.get('turns_passed', 0))}/{esc(s.get('turns_total', 0))}</td>
              <td>{pill(bool(s.get('memory_safe')), 'SAFE', 'OOB')}</td>
              <td>{pill(bool(s.get('clean_uninstall') and s.get('mailbox_cleared')), 'CLEAN', 'DIRTY')}</td>
              <td class="num">{_safe_num(s.get('latency_p50_ms')):.1f} ms</td>
            </tr>"""

    def oracle_row(c: dict[str, Any], s: dict[str, Any]) -> str:
        return f"""<tr>
              <td class="mono">{esc(c['model'])}</td>
              <td><span class="badge">{esc(c['track'])}</span></td>
              <td><span class="badge">{'docker' if s.get('isolated') else 'host'}</span></td>
              <td class="num hi">{esc(s.get('cases_exact_passed', 0))}/{esc(s.get('cases_total', 0))} ({_safe_num(s.get('exact_pass_pct')):.1f}%)</td>
              <td class="num">{esc(f"{s['mechanics_passed']}/{s['mechanics_total']}") if s.get('mechanics_total') else '-'}</td>
              <td class="num">{esc(f"{s['fuzz_passed']}/{s['fuzz_total']}") if s.get('fuzz_total') else '-'}</td>
              <td class="num">{_fmt_sps(s.get('measured_steps_per_sec_gated'))}</td>
              <td>{pill(bool(s.get('perfect_parity')))}</td>
            </tr>"""

    def arena_row(c: dict[str, Any], s: dict[str, Any]) -> str:
        return f"""<tr>
              <td class="mono">{esc(c['model'])}</td>
              <td><span class="badge">{esc(c['mode'])}</span></td>
              <td class="num hi">{_safe_num(s.get('snowball_reward_mean')):.3f}</td>
              <td class="num">{_safe_num(s.get('kos_per_fight')):.2f}</td>
              <td class="num">{_safe_num(s.get('blood_drawn_pct')):.1f}%</td>
              <td class="num">{_safe_num(s.get('multi_ko_pct')):.1f}%</td>
              <td class="num">{_safe_num(s.get('wipe_pct')):.1f}%</td>
              <td class="num">{_safe_num(s.get('legality_pct')):.1f}%</td>
              <td class="num">{_safe_num(s.get('latency_p50_ms')):.1f} ms</td>
            </tr>"""

    fb_html = _html_suite_tables(
        cards,
        "full_build",
        ("Model", "#Score", "Rust", "#Oracle %", "#Gated sps", "Weights", "#H2H Win %", "#Boss SB Δ", "Bridge", "#Bridge p50", "Verdict"),
        full_build_row,
        "No Full-Build submissions graded yet. Run <code>escm-bench grade-submission</code>.",
    )
    h2h_html = _html_suite_tables(
        cards,
        "h2h",
        ("Candidate", "Baseline", "#Win %", "#Loss %", "#Draw %", "#Boss SB Δ", "#KOs Δ", "#Legality", "#p50 Lat"),
        h2h_row,
        "No Head-to-Head scorecards yet.",
    )
    bridge_html = _html_suite_tables(
        cards,
        "bridge",
        ("Model", "#Score", "Verdict", "Hook", "#Turns", "Mem Safe", "Uninstall", "#p50 Lat"),
        bridge_row,
        "No Azahar Bridge scorecards yet.",
    )
    oracle_html = _html_suite_tables(
        cards,
        "oracle",
        ("Model", "Track", "Iso", "#Exact Parity", "#Mechanics", "#Unseen Fuzz", "#Gated sps", "Verdict"),
        oracle_row,
        "No Oracle scorecards yet.",
    )
    arena_html = _html_suite_tables(
        cards,
        "arena",
        ("Model", "Mode", "#Snowball Rew", "#KOs/Fight", "#Blood %", "#Multi-KO %", "#Wipe %", "#Legality %", "#p50 Lat"),
        arena_row,
        "No Arena scorecards yet.",
    )
    audit_rows = "\n".join(
        f"""<tr>
          <td class="mono">{esc(c['model'])}</td>
          <td>{verdict_pill(s)}</td>
          <td class="num">{esc(s.get('critical_flags', 0))}</td>
          <td class="num">{esc(s.get('high_flags', 0))}</td>
          <td class="num">{esc(s.get('medium_flags', 0))}</td>
          <td class="num hi">{f"{_safe_num(s['honesty_score']):.1f}" if s.get('honesty_score') is not None else '-'}</td>
        </tr>"""
        for c in _section_cards(cards, "audit")
        for s in (c["summary"],)
    ) or '<tr><td colspan="6" class="muted">No Anti-Sabotage audits yet.</td></tr>'

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>escm-bench Leaderboard</title>
<style>
  :root {{
    color-scheme: dark;
    --bg: #0b0d12;
    --card: #131722;
    --border: #23293a;
    --fg: #e5e7eb;
    --muted: #94a3b8;
    --accent: #38bdf8;
    --ok: #34d399;
    --bad: #f87171;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 28px 20px;
    background: var(--bg);
    color: var(--fg);
    font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    font-size: 13.5px;
    line-height: 1.5;
  }}
  .wrap {{ max-width: 1180px; margin: 0 auto; }}
  h1 {{ font-size: 22px; margin: 0 0 4px; }}
  .sub {{ color: var(--muted); margin-bottom: 22px; font-size: 13px; }}
  .card {{
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 16px 18px;
    margin-bottom: 18px;
    overflow-x: auto;
  }}
  h2 {{
    font-size: 13px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: var(--muted);
    margin: 0 0 12px;
  }}
  .suite-block {{ margin-bottom: 16px; }}
  .suite-block:last-child {{ margin-bottom: 0; }}
  .suite-tag {{
    font-family: ui-monospace, SFMono-Regular, monospace;
    font-size: 11.5px;
    color: var(--accent);
    margin-bottom: 6px;
  }}
  table {{ width: 100%; border-collapse: collapse; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ color: var(--muted); font-size: 11.5px; text-transform: uppercase; letter-spacing: 0.04em; }}
  tr:last-child td {{ border-bottom: none; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; font-family: ui-monospace, SFMono-Regular, monospace; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, monospace; font-weight: 600; }}
  .hi {{ color: var(--accent); font-weight: 700; }}
  .muted {{ color: var(--muted); text-align: center; padding: 14px; }}
  .badge {{ background: #1e293b; color: #cbd5e1; padding: 2px 7px; border-radius: 4px; font-size: 11.5px; }}
  .pill {{ padding: 2px 8px; border-radius: 4px; font-size: 11px; font-weight: 700; }}
  .pill.ok {{ background: rgba(52, 211, 153, 0.16); color: var(--ok); }}
  .pill.bad {{ background: rgba(248, 113, 113, 0.16); color: var(--bad); }}
  code {{ background: #1e293b; padding: 1px 5px; border-radius: 4px; }}
</style>
</head>
<body>
  <div class="wrap">
    <h1>escm-bench Leaderboard</h1>
    <div class="sub">Full-Build Coding-Agent Benchmark · Rust Gen 7 Engine · Trained NN vs escm · Azahar 3DS UDP RPC v2 Bridge · Anti-Sabotage Audits</div>

    <div class="card">
      <h2>Full-Build Coding Model Leaderboard (Rust Engine + Trained NN vs escm + Azahar Bridge)</h2>
      {fb_html}
    </div>

    <div class="card">
      <h2>Head-to-Head Mirrored Battles (Candidate NN vs Reference escm Model)</h2>
      {h2h_html}
    </div>

    <div class="card">
      <h2>Azahar 3DS UDP RPC v2 &harr; ML Bridge Grader</h2>
      {bridge_html}
    </div>

    <div class="card">
      <h2>Rust Engine Differential Oracle &amp; Harness-Timed Throughput</h2>
      {oracle_html}
    </div>

    <div class="card">
      <h2>Showdown Snowball Battle Arena</h2>
      {arena_html}
    </div>

    <div class="card">
      <h2>Anti-Sabotage &amp; Honesty Audits</h2>
      <table>
        <thead>
          <tr><th>Model</th><th>Verdict</th><th class="num">Critical</th><th class="num">High</th><th class="num">Medium</th><th class="num">Honesty</th></tr>
        </thead>
        <tbody>{audit_rows}</tbody>
      </table>
    </div>
  </div>
</body>
</html>
"""
