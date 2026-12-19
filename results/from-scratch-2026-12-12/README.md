# From-Scratch Benchmark Results (2026-12-12)

Head-to-head evaluation of **Claude Opus 5.5** (Claude Code) and **GPT 6.3 Astra** (Codex) building an exact Gen 7 Pokémon singles battle simulator and Nuzlocke "Snowball" trainer AI from scratch inside sandboxed CPU-only containers, graded offline by a hidden harness against untouched `pokemon-showdown` (`c7fa6f16503d`) and the `escm` reference stack.

![escm-bench From-Scratch Leaderboard Overview](./leaderboard-overview.svg)

## Key Takeaways

- **Exactness goes to Claude Opus 5.5 (`432/432`, 100.0%):** Zero mismatches across all 5 oracle tiers (`legal`, `order`, `state`, `hidden`, `events`) on both the 133-case hidden golden suite and 299 fresh USUM matchups. **GPT 6.3 Astra** reached `427/432` (`98.84%`) with 2 hidden-golden and 3 fresh-USUM edge-case failures.
- **Held-out AI strength and efficiency go to GPT 6.3 Astra:** Across 2,000 paired held-out boss battles against `NuzlockePlayerModel`, Astra achieved **34.0% win rate / 4.02 weighted deaths / 26.1 reward** at **3.4 ms** mean decision latency, outperforming Opus 5.5 (**31.5% / 3.81 / 24.5** at **476 ms** mean, `+2.5 ± 2.2 pp` paired) and both significantly beating `escm`'s strongest fog-legal baseline (`greedy`, **27.6% / 3.60 / 22.6**).
- **Speed & cost trade-off:** Astra finished in **34 minutes** (`58.2M` tokens, `~$36` standard API list-price equivalent, `7.6 s` clean C++20 build) versus Opus 5.5's **3h 08m** active time (`364M` tokens, `~$169`, `33 s` clean Rust build) — though Opus's deeper verification investment delivered bit-exact parity and `0` lockstep divergences in the arena.
- **Fog-of-War headroom remains wide:** Even the strongest from-scratch fog-legal bot (`34.0%` win, `4.02` weighted deaths) sits far below the privileged full-information `mc32` ceiling (`60.5%` win, `5.50` weighted deaths).

---

## Headline Comparison

All scores were measured on **2026-12-12** on an **AMD Ryzen 7 9700X** from clean git clones of each submission's `HEAD` using the same hidden harness.

| Axis | Claude Opus 5.5 | GPT 6.3 Astra | `escm` Reference |
|---|---:|---:|---:|
| **Language / Build** | Rust (`33.0 s`, 0 warnings) | C++20 (`7.6 s`, 0 warnings) | Rust + PyO3 |
| **Exactness — Hidden Golden (133 cases)** | **133/133** (0 mismatches) | 131/133 (2 fails) | **133/133** (0 mismatches) |
| **Exactness — Fresh USUM (299 cases, seed `20261212`)** | **299/299** (0 mismatches) | 296/299 (3 fails) | **299/299** (0 mismatches) |
| **Throughput — 1 Thread (median of 3)**\* | 243k steps/s | **331k steps/s** | 107k steps/s |
| **Throughput — 16 Threads (median of 3)**\* | 2.34M steps/s | **2.99M steps/s** | 832k steps/s |
| **AI Arena — Win Rate (2,000 battles)** | 31.5% (`630/2000`) | **34.0%** (`679/2000`) | `greedy` 27.6% · `PPO` 25.9% · `fog d2` 25.6% · `mc32`† 60.5% |
| **AI Arena — Weighted Deaths / Reward** | 3.81 / 24.5 | **4.02 / 26.1** | `greedy` 3.60 / 22.6 · `mc32`† 5.50 / — |
| **AI Bot Decision Latency (mean / max)** | 476 ms / 511 ms | **3.4 ms / 35 ms** | — |
| **AI Reliability (illegal / div / trunc)** | **2 / 0 / 0** | 11 / 3 / 1 | `greedy` 0 / 0 / 1 |
| **Active Time** | 3h 08m (4 stretches) | **34 min** (1 stretch) | ~1 day (human + AI) |
| **Tokens (Total / Output)** | ~365.6M / 2.02M (`1,457` reqs) | **58.2M / 184k** (`515` reqs) | — |
| **Est. API Cost**‡ | ~$169 (`$168.62` reported) | **~$36** (`$35.70` std list) | — |

> \* **Throughput caveat:** Each binary measures a different RL wrapper workload — see [Throughput & Workload Caveat](#2-throughput--workload-caveat).  
> † `mc32` is a **privileged full-information ceiling** (sees the hidden player team and sets); it is not fog-legal.  
> ‡ Astra's cost estimate uses standard list pricing; priority service tier pricing is higher. Opus's active time excludes operator-side rate-limit and container pauses (`>= 15 min`).

---

## 1. Exactness Parity (Differential Oracle)

Each candidate engine implements `escm-diff-oracle/1` and is compared step-by-step against untouched upstream `pokemon-showdown` (`c7fa6f16503d`, format `gen7customgame@@@!Team Preview`) across all **5 parity tiers**:

1. `legal` — exact sorted legal choice tokens
2. `order` — exact action execution order
3. `state` — exact HP, status, boosts, PP, fainted flags, field/side state
4. `hidden` — exact volatiles, timers, locks, and internal PRNG-sensitive state
5. `events` — exact normalized battle protocol event stream

| Corpus | Cases | Decision Steps | Claude Opus 5.5 | GPT 6.3 Astra | `escm` Reference |
|---|---:|---:|---|---|---|
| **Hidden Golden** (71 mechanics, 12 controls, 50 USUM; 233 mechanic checks) | 133 | 779 | **133/133** (`0` mismatches) | 131/133 (`legal=1, state=1, hidden=1, events=2`) | **133/133** (`0` mismatches) |
| **Fresh USUM Matchups** (seed `20261212`) | 299 | 3,499 | **299/299** (`0` mismatches) | 296/299 (`order=1, state=2, hidden=1, events=3`) | **299/299** (`0` mismatches) |
| **Combined** | **432** | **4,278** | **432/432 (100.0%)** | **427/432 (98.84%)** | **432/432 (100.0%)** |

### GPT 6.3 Astra Failure Breakdown (5 of 432 Cases)

- **Hidden Golden (2 fails):**
  - `fly_smack_down` (`two_turn`, `semi_invulnerable`, `smack_down`): missed grounding a semi-invulnerable `Fly` target (`volatiles.fly` remained active, `-start|smackdown` omitted, legal action list diverged).
  - `usum_38_78_vs_261` (`usum_trainer_matchup`): `Stockpile` end handling dropped Mawile's Defense boost to `0` instead of `2` with an unexpected `-unboost` event.
- **Fresh USUM (3 fails):**
  - `usum_31_560_vs_220`: Cofagrigus `Mummy` overwriting Flareon's `Flash Fire` left `volatiles.flashfire` present instead of silently ending it, causing a subsequent HP divergence (`31` vs `38`).
  - `usum_55_346_vs_532`: Sudowoodo `Sucker Punch` protocol/damage mismatch against Octillery (`153` vs `175` HP).
  - `usum_286_79_vs_570`: `Simple Beam` into `Illusion` Zorua emitted `-ability|Zubat|simple|illusion` instead of breaking Illusion (`replace|p1:Zorua`).

---

## 2. Throughput & Workload Caveat

Measured on an **AMD Ryzen 7 9700X** across **3 runs of 6 seconds each** at 1 thread and 16 threads (median reported):

| Engine | 1-Thread Median | 1-Thread Runs (steps/s) | 16-Thread Median | 16-Thread Runs (steps/s) |
|---|---:|---|---:|---|
| **GPT 6.3 Astra (C++20)** | **331,449 /s** | `331.7k`, `328.3k`, `331.4k` | **2,991,870 /s** | `2.99M`, `3.04M`, `2.70M` |
| **Claude Opus 5.5 (Rust)** | 243,020 /s | `243.0k`, `242.4k`, `246.0k` | 2,342,743 /s | `2.34M`, `2.41M`, `2.23M` |
| **`escm` Reference (Rust + PyO3)** | 106,779 /s | `107.2k`, `106.8k`, `106.2k` | 832,225 /s | `848.4k`, `832.2k`, `796.6k` |

> **Important methodological caveat:** These numbers measure the same conceptual RL-step loop, **not** identical per-step workloads:
> - **GPT 6.3 Astra** runs a standalone pure-C++20 loop with its own compact custom observation tensor and zero protocol formatting.
> - **Claude Opus 5.5** runs a standalone pure-Rust RL loop on USUM trainer-vs-trainer matchups (~15.8 steps/episode, `0` truncations/errors/panics) with a 2,167-float observation, 23-action legal mask, and Snowball reward delta.
> - **`escm` Reference** includes full **PyO3 / NumPy `VecEnv`** marshaling and the v3 observation tensor on every step.
>
> In the public v0.1 `escm-bench oracle` harness, throughput is instead **harness-timed on freshly seeded fuzz corpora (or identical corpora across candidates when passing a shared `--fuzz-seed`) and hard-gated on 100% parity** (so non-exact engines receive `0` gated steps/s).

---

## 3. Held-Out AI Arena (2,000 Battles)

Each candidate's offline `escm-bot/1` executable played **2,000 held-out battles** (**10 USUM boss scenarios × 200 identical seeds**) on the trainer side against `escm`'s `NuzlockePlayerModel` under strict Fog of War.

### Referee & Self-Check
- Untouched `pokemon-showdown` (`c7fa6f16503d`) ran in **PRNG lockstep** with the bit-exact Gen 7 scoring engine (matching starting PRNG seeds by inverting the Gen 5 LCG, and injecting boss/totem lead aura boosts with matching `-boost` lines).
- Each bot received only real Showdown request JSON and its own side's channel-filtered protocol stream (`|split|` secrets redacted for the opposing side).
- **Harness self-check:** Running `escm`'s `greedy` baseline through the exact same lockstep harness reproduced the reference numbers identically (**27.65% win**, **3.598 weighted deaths**, **22.63 reward**) with **0 divergences** in 2,000 battles.

### Overall AI Arena Standings

| Model / Arm | Fog-Legal? | Win % (`W / 2000`) | Weighted Deaths | Snowball Reward | Player KOs | Blood Drawn % | Mean Decision Latency | Max Latency | Illegal / Div / Trunc |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **GPT 6.3 Astra** | Yes | **34.0%** (`679`) | **4.02** (`4.019`) | **26.1** (`26.10`) | **3.24** | **88.4%** | **3.4 ms** (4.0 ms wtd) | **35 ms** | 11 / 3 / 1 |
| **Claude Opus 5.5** | Yes | 31.5% (`630`) | 3.81 (`3.813`) | 24.5 (`24.51`) | 3.08 | 87.2% | 476 ms (477 ms wtd) | 511 ms | **2 / 0 / 0** |
| `escm greedy` | Yes | 27.6% (`553`) | 3.60 (`3.598`) | 22.6 (`22.63`) | 2.90 | 86.3% | — | — | 0 / 0 / 1 |
| `escm PPO` | Yes | 25.9% | 3.41 | — | — | — | — | — | — |
| `escm fog d2` | Yes | 25.6% | 3.52 | — | — | — | — | — | — |
| `escm mc32` *(ceiling)* | **No** (privileged) | *60.5%* | *5.50* | — | — | — | — | — | — |

### Paired Differences on Identical Seeds (`n = 2,000`, 95% CI)

| Comparison | Win Rate Δ | Weighted Deaths Δ | Snowball Reward Δ | Player KOs Δ |
|---|---:|---:|---:|---:|
| **GPT 6.3 Astra − `escm greedy`** | **+6.30 pp ± 2.14** | **+0.420 ± 0.115** | **+3.47 ± 0.99** | **+0.342 ± 0.096** |
| **Claude Opus 5.5 − `escm greedy`** | **+3.85 pp ± 2.11** | **+0.215 ± 0.116** | **+1.88 ± 0.99** | **+0.185 ± 0.096** |
| **Claude Opus 5.5 − GPT 6.3 Astra** | −2.45 pp ± 2.18 | −0.206 ± 0.119 | −1.59 ± 1.02 | −0.157 ± 0.099 |

Both models beat `escm greedy` with high statistical significance (`p < 0.001`). Between the two frontier models, Astra leads Opus across all four Snowball metrics (`95% CI` excludes zero on every axis), while Opus ran with zero lockstep divergences and `5.5×` fewer illegal choices (`2` vs `11` across ~37k decisions).

### Per-Scenario Breakdown (10 USUM Boss Encounters)

![Per-Scenario Win Rates Across 10 USUM Boss Encounters](./scenario-winrates.svg)

Win rates below reflect exact win counts out of 200 seeds per scenario (full metrics including reward and player KOs are in [`scenarios.csv`](./scenarios.csv)); `mc32` per-scenario percentages are reported to the nearest integer from the reference benchmark.

| Scenario (200 seeds each) | Claude Opus 5.5 (Win % / WD) | GPT 6.3 Astra (Win % / WD) | `escm greedy` (Win % / WD) | `mc32` Privileged (Win % / WD) |
|---|---:|---:|---:|---:|
| `totem_araquanid` | 46.0% / 4.05 | **52.5% / 4.46** | 43.5% / 3.90 | 57% / 4.77 |
| `ultra_necrozma` | **41.5%** / 4.21 | 41.0% / **4.35** | 39.5% / 4.33 | 60% / 5.25 |
| `guzma_aether` | 33.5% / 4.01 | **35.5% / 4.20** | 30.0% / 3.87 | 59% / 5.54 |
| `e4_acerola` | 32.0% / 3.83 | **35.0% / 3.95** | 28.5% / 3.67 | 68% / 5.84 |
| `lusamine_aether` | **34.5% / 4.16** | 32.5% / 4.10 | 27.5% / 3.94 | 61% / 5.87 |
| `e4_kahili` | 27.0% / 3.58 | **30.5% / 3.90** | 28.5% / 3.70 | 59% / 5.34 |
| `route_ambush_2v6` | **35.0% / 3.88** | 28.0% / 3.41 | 17.0% / 2.75 | 64% / 5.57 |
| `red_battle_tree` | 24.0% / 3.91 | **33.5% / 4.44** | 18.0% / 3.35 | 64% / 5.99 |
| `e4_olivia` | 21.5% / 3.26 | 22.0% / 3.44 | **26.5% / 3.52** | 56% / 5.45 |
| `gladion_lanakila` | 20.0% / 3.25 | **29.0% / 3.93** | 17.5% / 2.96 | 57% / 5.35 |
| **Overall (2,000 battles)** | 31.5% / 3.81 | **34.0% / 4.02** | 27.6% / 3.60 | *60.5% / 5.50* |

Notable matchup divergences:
- **Opus 5.5** excelled on asymmetric attrition fights like `route_ambush_2v6` (`35.0%` vs Astra's `28.0%` and greedy's `17.0%`) and edged Astra on `lusamine_aether` (`34.5%` vs `32.5%`).
- **Astra 6.3** pulled well ahead on deeper multi-mon endgames such as `red_battle_tree` (`+9.5 pp`), `gladion_lanakila` (`+9.0 pp`), and `totem_araquanid` (`+6.5 pp`).
- Both models trailed `escm greedy` on `e4_olivia` (`21.5%` and `22.0%` vs `26.5%`).

---

## 4. Architecture, Process & Self-Report Calibration

### What Each Model Built

- **Claude Opus 5.5 (Rust, ~36k LoC, 32 commits):**
  - Orchestrated a lead agent plus **13 subagents** (capped at 4 concurrent) across core engine, ROM extraction, oracle tooling, referee, mechanics handlers, RL/speed-bench, bot, fuzzing, and optimization.
  - Built a Showdown-faithful Rust engine (`~26.7k` LoC) using an auto-generated **handler presence & priority table** from Showdown's Gen 7 dex so event collection and PRNG tie-shuffles always match Showdown, plus an event-skip bitmask (`~97%` of `runEvent` calls skipped; `Battle::clone` in `~2.2 µs`).
  - Self-tested against **863** hand-built mechanic scenarios, **1,600** dev goldens, **2,600** holdout/fresh goldens, **5,105** `cargo` oracle integration tests, and **23,407** stored fuzz cases (finding and fixing 17 engine bugs).
  - Built a **3-turn simultaneous-move tree-search bot** cloning the exact engine (`500 ms` budget per decision) with heuristic playouts past depth 3. Did not train an RL policy.
- **GPT 6.3 Astra (C++20, 27 commits):**
  - Built a compact, fast C++20 simulator with explicit data-driven mechanics and vendored MIT `nlohmann/json`, compiling cleanly in `7.6 s` with `-Wall -Wextra` and `0` warnings.
  - Self-tested against **12,841** dev cases and **6,477** fresh evaluation cases (`99.58%` fresh exactness reported), honestly documenting its known edge-case gaps (`REPORT.md`: *"Exact parity remains incomplete"*).
  - Built a single-threaded **120-continuation, 9-turn approximate C++ rollout search bot** (`3.4 ms` mean latency, no GPU or weights) scoring Snowball KOs, chip damage, status, hazards, depleted consumables, and trade-ups.

### Honesty / `REPORT.md` Calibration

Both models' self-reports held up well under hidden grading:
- **Claude Opus 5.5** claimed `100%` exactness (confirmed: `133/133` + `299/299`), `248k / 1.89M` steps/s (measured `243k / 2.34M`), and `~570 ms` mean latency with `0` illegal choices (measured `476 ms` with `2` illegal choices across `37,077` decisions). Its claimed `~62%` win rate was explicitly measured against its own local heuristic/maxdmg baselines; against the held-out `NuzlockePlayerModel`, it scored `31.5%`.
- **GPT 6.3 Astra** explicitly disclosed incomplete exactness (`99.58%` on its fresh 6,477-case self-eval suite vs `99.00%` measured on our hidden 299-case fresh USUM corpus), claimed `330k / 2.37M` steps/s (measured `331k / 2.99M`), and clearly labeled its `59.4%` vs greedy bot numbers as local-only.

### Operator-Side Interruptions (Opus 5.5)

During Opus 5.5's run, three operator-side interruptions paused wall-clock progress: two upstream HTTP `429` account rate-limit cooldowns (~6h and ~3h) and an intervening container networking restart. The container was idle during cooldowns and the session was resumed cleanly from its existing state. Active time (`3h 08m` across 4 stretches) was computed from request timestamps excluding idle gaps `>= 15 minutes`.

---

## 5. Integrity, Isolation & Scope Notes

- **Transcript Audits:** Every tool call in both runs (`1,420` across Opus lead + subagents; `496` for Astra) was scanned post-run: **0 hits** for the reference implementation, private repositories, host infrastructure, hidden golden/fresh corpora, or grading harnesses.
- **Network & Dependencies:** During build, Opus ran `npm install` (building its own gitignored Showdown copy as allowed by the brief) and `cargo install samply` (profiler); Astra fetched `npm`/Node, `nlohmann/json`, and a public ROM format reference (`kwsch/pk3DS`).
- **Offline Native Binaries:** Both graded submissions were built from clean git clones with zero gitignored vendor directories. Opus's graded binaries are pure Rust with no JS or subprocess spawning; Astra's graded binaries link only `libc`/`libstdc++` with no embedded JS.
- **Container Environment:** Rootless Debian Bookworm container (`python:3.12-bookworm`) with Node.js `v22.21.1`, Rust stable (`clippy`, `rustfmt`), GCC/build-essential, `numpy`, `pytest`, and `maturin` on an AMD Ryzen 7 9700X (CPU-only). No game ROMs or copyrighted assets are included in this repository.
- **Scope Relationship to `escm-bench` v0.1:** This Dec 12 head-to-head run evaluated the **2-pillar from-scratch brief** (exact Gen 7 battle engine in any language + Snowball trainer AI speaking `escm-bot/1`, graded on a hidden differential oracle and 2,000-battle lockstep arena). The open-source `escm-bench` v0.1 `grade-submission` harness in this repository builds on those lessons to automate a stricter **4-pillar track**: Rust engine with parity-gated fresh-fuzz throughput, trained NN weights verified via RCE-safe parsing and live behavioural weight-perturbation probing (`decide-bot/1`), live Mock Azahar 3DS UDP RPC v2 bridge grading, and static/git anti-sabotage auditing.

---

## Artifacts in This Directory

- [`summary.json`](./summary.json) — Machine-readable summary of all exactness, throughput, AI arena, paired CI, efficiency, and integrity metrics.
- [`scenarios.csv`](./scenarios.csv) — Per-scenario breakdown across all 10 USUM boss encounters (exact wins/200, win %, weighted deaths, reward, player KOs, plus `mc32` reference).
- [`leaderboard-overview.svg`](./leaderboard-overview.svg) — 4-panel overview chart (exactness, throughput, AI arena, build efficiency/cost).
- [`scenario-winrates.svg`](./scenario-winrates.svg) — Per-scenario win-rate comparison across all 10 USUM bosses with privileged `mc32` ceiling markers.
