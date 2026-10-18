# Fusion benchmark: what the pseudo dump holds, whether it replays exactly, and how to tune fusion constants with Optuna (m7/m8/m9)

**Overall status**
- Today `pseudo_eval` reproduces the run byte for byte. But it scores the list as it was before the rank2 step, so it never scores the list we actually submit.
- With about 150 lines of new replay code, every constant in the final fusion chain can be replayed from the data already in the dump. That covers the PubChem gate, the two-engine fusion, the overlay and final rerank, and rank2.
- The dump step itself is the bottleneck: about 4,900 s per 141 molecules. It has to move to an offline step, or get much faster, before a 500-molecule benchmark is practical.

Evidence from real dumps:
- I ran the checks on existing m-line pseudo dumps from earlier sessions: `<scratch>/w4out/m4p/pseudo_dump.json` (m4) and `<scratch>/w5out/m5bp/pseudo_dump.json` (m5b).
- `<scratch>` = `/tmp/claude-1002/-home-ashot-Documents-casmi/1b8071dd-f254-45cf-bd13-0b8852457e3f/scratchpad`.
- Check scripts: `verify_mline.py`, `verify_ref.py`, `bench_real.py`, `bench_replay.py`, `offline_keys.py`, `bench_keys.py`, `rank2_effect.py` in the same folder.
- The fusion cells of m7 match the m4-pseudo notebook exactly: merge, two-engine fusion, tail, GL_COVERED, overlay, final rerank, rank2, the metric functions and the OURS cell. m8 and m9 differ from m7 only in the Engine 2 / Engine 1 cells and the manifest line. So the m4/m5b results apply to m7, m8 and m9.

---

## 1. What the dump contains, and what it leaves out

**Dump cell:** `scripts/prepare_kaggle_e006.py:388-416`.
- It is appended at the end of the notebook (`:2945-2951`).
- Patches add more constants:
  - `:961-962` adds `REL_TH` and `PC_E1` (which contains `rel_promo=150.0`).
  - `:1878-1880` adds `GL_COVERED_ONLY` and `FILL_EMPTY_OURS`.
- The rank2 cell is appended after the dump (`:2954-2958`). The comment there says the dump is "fusion output before the hedge".

| Dump field | Source (cell numbers in built m7; m8 = +1 from cell 13 on) | Contents |
|---|---|---|
| `lists.prefusion` | `PREFUSION_LISTS` = submission.csv read at the start of cell 30, i.e. after the PubChem merge in cell 28 | E1-lite list ≤25 with PubChem slots and promotion already applied; may contain 'CCO' |
| `lists.base_tail` | `BASE_TAIL_CANDIDATES`, end of cell 24 | E1-lite list after poolpop, before the merge (`TOPN=60`; max length 60 on m4) |
| `lists.fusion_overflow` | `FUSION_OVERFLOW`, cell 30 (`fuse2` positions 26–40) | |
| `lists.ours` | `OURS`, cell 15 | A4R top-40 |
| `lists.engine` | `ENG[m]['smiles']`, cell 14 | Engine 2 top-40. **`ENG[m]['keys']` is not dumped** |
| `lists.pubchem` | `PC[m]['pc']` | ≤25 entries, **already reordered by ICE/GL in cell 26** (the PC list is changed in place) |
| `lists.submission*.csv` | final submission before rank2; `submission_reference` (cell 33 output); `e004_control` (cell 35 overlay) | |
| `smiles[s]` | `key=chem.score_key(s)` (stereo kept), `formula=_form2(s)`, `ident=metric_identity(s)` = [ik14, heavy-atom composition] | every non-empty SMILES in every list |
| `ice[m]`, `gl[m]` | `ICE_SCORES.get(m)`, `gl_of(m)` | {SMILES: score\|None}. On m4: 105 finite, 32 all-None, 4 empty |
| `lib_max`, `pc_meta` | `BASE[m][2]`; PC fields `fz_top`, `best_pool_fz`, `S`, `top_pop` | |
| `consts` | ALPHA 0.6, KRR 3.0, ICE_LAM 1.0, GL_LAM 1.0, LIB_TAU 0.9, GL_COVERED_ONLY 'final', FILL_EMPTY_OURS None, OURS_GAP_BETA 1.0, REL_TH 600, PC_E1 (rel_promo 150) | |
| `sources` | source code of `gl_fuse` and `ice_fuse` | |

**Not in the dump but affects the final list**
- **rank2 (the "hedge")** runs after the dump (m7 cell 39). It can be computed from the dump: it needs only `engine[0]` and `key`.
  - On m4/m5b my replay reproduces the logged counters exactly: x1_missing 2 / x1_invalid 0 / same_as_r1 56 / guess 83, and 2/0/59/80.
  - **pseudo_eval does not apply rank2.** Every pseudo MRR reported so far for m-line builds is the list before rank2. EXPERIMENTS.md:991 reports 0.6924 / 0.6925; the shipped list after rank2 scores **0.6868 / 0.6863** (3 better, 10 worse).
- **PubChem gate and promotion (rel>150; S_TAU/POP_TAU; slots; LIB_TAU; REL_TH)** run in cell 28 and are baked into `prefusion`. They can be recomputed from the dump: `base_tail[:25]`, dump `key` used as both BASE and PC keys, `pubchem`, `pc_meta`, `lib_max`. This reproduces `prefusion` **141/141** on both m4 and m5b.
  - PC keys are confirmed equal to dump `key`: 3350/3350 against `pc_lists.json`.
  - BASE pool keys are only approximated by dump `key` (it worked 141/141, but this is not guaranteed). **Dump `BASE[m][1]` to make it safe.**
- **Two-engine fusion and the safe tail (cells 30, 33) that build `submission_reference`** can be recomputed with dump `key` in place of `ENG keys` (ENG keys equal dump `key` 2113/2113). This reproduces `fusion_overflow` and `submission_reference` **141/141**.
- **gl-covered-only**: the flag is in consts and the replay supports it. The replay takes the code from the *current* builder's `GL_COVERED_CELL` (`pseudo_eval.py:31-40`), not from the dump, so an older dump can drift if the builder changes.
- **fill-empty-ours**: not used in m7/m8/m9 (consts value None). The flag is in consts and the replay supports it.
- **E1 bank (m9), the E1 ranker, Engine 2 internals, PubChem channel internals**: these are upstream and cannot be replayed.
  - The PC-list ICE/GL rerank in cell 26 uses `ICE_LAM`/`GL_LAM`, but the dump only holds the reordered list. Changing `GL_LAM`/`ICE_LAM` in a replay therefore no longer matches the notebook, which uses a single `GL_LAM` everywhere.
  - `OURS_CONF` (p1/margin) is loaded in cell 15 but not dumped.

**Tunable constants in the fusion path (m7 cell / m8 cell)**

Replay status: **A** = pseudo_eval can vary it today; **B** = the dump already has the data, only replay code is missing (checked byte for byte on m4/m5b); **C** = needs additional data in the dump.

| Constant | Value | Cell | Status |
|---|---|---|---|
| ALPHA (Engine 2 weight in RRF) | 0.6 | 30 / 31 (fuse2) and 35, 38 via scope | A for the final fusion (`alpha=`); B for cell 30 |
| KRR (RRF offset) | 3.0 | 30, 35, 38 | A only by editing `R.c["KRR"]`; B for cell 30 |
| GL_LAM | 1.0 | 26 / 27 (both PC rerank and BASE), 30, 35, 38 | A for the final fusion; **C** for the PC-list rerank |
| ICE_LAM | 1.0 | 26 (PC rerank), 38 (ICE fallback) | A via `R.c`; C for the PC rerank |
| CELL19_ICE / BASE_ICE | False / False | 30 / 26 | B / C (needs BASE scores and forms) |
| OURS_GAP_BETA / OURS_ALL_BETA / OURS_NOGL_BETA | 1.0 / None / None | 15 / 16 | A (`ours_beta`, scope `gap`/`all`). `nogl` is not modelled, and ALL+GAP together are approximated (`prepare_kaggle_e006.py:331-349`) |
| window, ice_fallback | 40, True | 38 / 39 (notebook only allows 40 or 80) | A |
| GL_COVERED_ONLY | 'final' | 34 / 35 | A (`covered=`) |
| rank2 MODE | 'rank2' (Engine 2 top-1 at position 2, dedup by `score_key`) | 39 / 40 | B |
| LIB_TAU, REL_TH | 0.9, 600 | 8 | B |
| SLOTS_AGG / SLOTS_GENTLE | [2,4,6,8,10] / [4,8,12,16,20] | 8 | B |
| S_TAU, POP_TAU, promotion threshold rel | 6.0, 5.0, 150.0 | 28 / 29 | B |
| POOLPOP_MU, TOPN | 0.15, 60 | 24 / 25 | C (needs scores, pids and popularity before poolpop) |
| POP_LAM, POP_UNION, PC K | 0.25, 200, 25 | 8, 18 | C (runner internals) |
| Engine 2: w_pv; PairTail 0.85/0.15 with top-1 locked (m8 only) | 0.88 | 14 / 15 | C (needs per-ranker scores from eng_runner) |
| ICE_BUDGET / GL_BUDGET | 5400 / 4000 s | 8, 26 | not replayable; changes branch coverage |

## 2. Byte-exactness on the clean m-line

- **pseudo_eval reproduces the run.** On the m4 and m5b dumps (same fusion path as m7/m8/m9), `Replay.run(ice_fallback=False, covered='final')` equals the dumped E004 control, and the kernel variant (`ours_beta=1, gap, covered='final'`) equals the dumped `submission.csv`, both **byte for byte** (`verify_mline.py`). The asserts are at `pseudo_eval.py:234-241`.
- The older E006 dump also reproduces exactly, and its MRR of 0.6963 matches EXPERIMENTS.md:848.
- **`--e2rank2` builds are only partly supported.** The verification passes, but it checks and scores the list before rank2 (rank2 runs after the dump, `prepare_kaggle_e006.py:2954`).
  - Recomputing rank2 from dump data reproduces the logged counters exactly.
  - Its effect on the pseudo-test is −0.006. That is the opposite sign to the LB (c10 / antriksharya e2rank2).
  - A byte-level check of the final list is **UNVERIFIED** because that list is not in the dump. Fix: add a dump cell that runs after rank2.
- **error_decomp_pseudo cannot replay these builds.** `error_decomp_pseudo.py:594-603` calls `D.window(m, **kw)` and `R.run(ice_fallback=False)` without `covered`/`fill_ours`.
  - Without `covered`, 29 molecules on m4 and 32 on m5b do not match.
  - It fails in practice too: `<scratch>/w5out/m5bp/decomp.err` shows "submission.csv не воспроизведён" (submission.csv not reproduced).
  - Fix: copy `cov`/`fill` handling from `pseudo_eval.py:234-239`.
- **The whole upstream chain also reproduces:** PubChem gate → `prefusion` 141/141; fuse2 + tail → `fusion_overflow` and `reference` 141/141.
- **Small replay gaps** that do not affect the current builds:
  - `Replay.finite` uses `dict.get(s, default)`, which does not fall back to the key when `ice[s]` is None. The notebook's `_finite_coverage` does.
  - `ice_lam_final` together with `covered` raises an error (`pseudo_eval.py:140-142`).
  - Strata are hardcoded to the `contributor` column with EAWAG/MLU (`pseudo_eval.py:248`), so new benchmark answers need that column or a new `--strata` option.

## 3. Speed and whether Optuna is feasible

- **Replay cost on real dumps** (`bench_real.py`, this machine, `.venv` Python 3.12.3):
  - 68 ms per replay of 141 molecules, about **0.5 ms per molecule**; 101 ms with OURS in every row.
  - Scoring with `KEY_CACHE` costs about 0.01–0.1 s.
  - Rebuilding the reference (cells 30+33) adds about 0.1 s per 141 molecules.
  - A synthetic 500-molecule dump took 0.25 s per replay and 0.11 s to score.
- **Per Optuna trial at 500 molecules:** about 0.3 s when only final-fusion constants change, about 0.6 s for the full chain (PubChem gate + reference + final + rank2).
  - 2000 trials take about 10–20 minutes on one core.
  - The nested scheme in section 5 (20 folds × 800 trials on halves) is about 40–60 CPU-minutes, or about 5 minutes across 12–14 processes. The machine has 14 physical cores (28 threads) and about 18 GB of free RAM.
  - Optuna's `n_jobs` uses threads and is limited by Python's GIL, so run independent studies per fold in separate processes instead.
  - Precomputing `json.dumps(ident)` once would make replays 2–3× faster (`pseudo_eval.py:66-68` recomputes it on every call).
- **Optuna is not installed in `.venv`** (ModuleNotFoundError). Installing it needs a download, which needs your approval; free disk is 1.2 GB.
  - Without installing anything: scipy 1.18.1 is available (random search plus `differential_evolution`).
  - Or use a Kaggle CPU kernel (4 CPUs). Whether Optuna is in the Kaggle image is UNVERIFIED (check with `pip show optuna` in a kernel). That route also needs the dump uploaded as a dataset.
- **Runtime of the pseudo run itself:**
  - m4-pseudo: about 11,800 s up to cell 33 (`runtime_seconds`) plus 4,948 s for the dump, for 141 molecules.
  - ICE took 4,152 s for 105 molecules, about 40 s each (m6-pseudo log). That fits inside `ICE_BUDGET` 5400 s only up to about 135 ICE-scored molecules.
  - With 400–500 molecules in one kernel the ICE budget will cut coverage. That is presumably also what happens on the hidden 400-molecule run.
  - This matters because branches are chosen on ICE/GL presence (the `if ice and gl` gate). How budget-skipped molecules are represented is UNVERIFIED: either missing entries or the all-None shell seen for uncovered molecules. Settle by reading `ice_runner.py`.
  - Recommendation: per kernel, keep the molecule count close to the hidden ~400 (do not shard into small pieces), and dump the ICE/GL metadata.

## 4. The slow keying step in PSEUDO-DUMP

**Measured:** 9,974 SMILES in 4,865 s (m6), 9,963 in 4,948 s (m4), 9,954 in 4,670 s (E006).
- The cost sits at `prepare_kaggle_e006.py:400`: up to two tautomer canonicalizations per SMILES.
  - `chem.score_key` is not cached (`src/casmi/e1/chem.py:206`).
  - `metric_identity` is cached (`lru_cache`, m7 cell 32), but SMILES not seen before still miss.
- On the pseudo answers, the two keys took 1.57 s per SMILES on average (p90 3.7 s).
- At 500 molecules this extrapolates to about 35k SMILES and about 4–5 hours inside the kernel.

**Facts the fix relies on:**
1. When a SMILES has no stereo marks (`@`, `/`, `\`), `score_key == ident[0]` in **6920/6920** cases in the E006 dump. With stereo marks, 3001/3034. This removes about 70% of the `score_key` calls.
2. Keys the run already has match: Engine 2 keys equal dump `key` 2113/2113, and PC `pc_keys` equal dump `key` 3350/3350.
3. 2,623 of 9,954 SMILES (26%) appear only in `base_tail`, `pubchem` or `fusion_overflow`. The final-fusion replay does not need them; only the reference rebuild and error_decomp do.
4. Offline recomputation is exact:
   - 1200/1200 SMILES give the same key, formula and identity with local RDKit 2026.3.3.
   - The local `src/casmi/e1/chem.py` has sha256 f8828de5…, the same as `e1_own.code_sha256['chem.py']` in the m4 run manifest.
   - Throughput is 16.6 SMILES/s on 24 processes, so about 35k SMILES take about 35 minutes locally, once.
   - A persistent cache makes the m8/m9 dumps nearly free, since most SMILES are shared.

**Proposed fix in `PSEUDO_DUMP` (replacing lines 398-401):**
- (a) Fill in the free keys first: `pc_keys`, `ENG keys`, and `key = ident[0]` for stereo-free SMILES. `ident` comes from `metric_identity`, which is cached.
- (b) Default mode `offline`: compute only `formula` in the kernel (about 1 ms per SMILES), leave `key`/`ident` null for anything still missing, and let a new `scripts/pseudo_keys.py` fill them locally.
  - It runs a `multiprocessing.Pool` of 24, longest SMILES first, with a persistent cache (`artifacts/pseudo/keycache.parquet`).
  - It asserts `rdkit==2026.3.3` and the `chem.py` sha.
- (c) Optional mode `kernel`: a spawn pool with `os.cpu_count()` workers (the log shows `cpu: 4`). The workers run a module written to `/kaggle/working` that holds copies of the cell-32 functions and imports `casmi.e1.chem` from `E1CODE`, checked against a sample of in-process values.
  - Estimated about 600–800 s per 141 molecules, versus 4,865 s now.
- Do **not** cut lists to their top 40: the fusion uses the full prefusion, engine and OURS lists.
- After the fix, the replay asserts are what confirm exactness.

## 5. Optuna objective and validation design

**Gate before any tuning (calibration).** The benchmark must reproduce the LB sign of known fusion changes; otherwise it is no more test-like than MassBank was (EXPERIMENTS.md:771-777):
- OURS in every row, β 1.0: LB −0.016 (c5); the pseudo-test said +0.012.
- β 0.39: LB −0.005.
- OURS in gaps only (c3): LB +0.007.
- ICE+GL in the final fusion: worse on LB.
- rank2 + rel150: c10 − c4 = +0.007 on LB (rank2 alone was −0.006 on MassBank).

If the β-everywhere sign comes out wrong again, stop.

**What to tune.** Freeze any parameter whose branch has fewer than about 30 molecules. On m4-pseudo the branches were: GLACIER 105, OURS-gap 34, ICE-only 0, no Engine 2 list 2.

- **Stage A — final fusion, replayable now or with B-level code.** Current value first; θ0 is always enqueued as trial 0.
  - ALPHA 0.6: [0.2, 2] log scale.
  - KRR 3.0: [1, 30] log scale, applied in cells 30, 35 and 38 together.
  - GL_LAM_FINAL 1.0: [0, 4].
  - ICE_LAM_FALLBACK 1.0: [0, 4].
  - β_gap 1.0: [0, 3]; β_ice 0: [0, 1.5]; β_gl 0: [0, 1]. LB evidence says β_gl should stay near 0; use it as a calibration check.
  - window 40: {25, 40, 60, 80}.
  - rank2: {off, position 2 (current), position 3, position 2 with metric-identity dedup}.
  - `gl_without_ice`: {False (current gate), True}.
  - covered: {final, gl}.
- **Stage B — PubChem gate.** LIB_TAU [0.7, 1.0], REL_TH [0, 2000], promotion rel [0, 800], S_TAU [3, 10], POP_TAU [0, 20], slot schedules as a categorical choice.
  - **Only tune this if the benchmark's mix of in-pool and out-of-pool answers matches the hidden test.**
  - The PubChem channel only returns keys that are not in the pool. If benchmark answers stay in the pool, PubChem can never be right, and the gate will be pushed toward "never promote".
- **Stage C** (needs C-level dump data): POOLPOP_MU, the Engine 2 blend, gating by `OURS_CONF`.

**Objective and sampler.**
- Objective: mean RR@25 of the post-rank2 list, using the metric key with stereo removed (`KEY_CACHE`).
- Optionally weight molecules by source split (enveda / npx / nph / pcl / npo) to match the expected hidden composition.
- Sampler: TPE (`multivariate=True, group=True, n_startup_trials=100`). The objective is piecewise constant, so a gradient-free method fits.

**Nested split-half validation.**
- R = 10 repeats of a 2-way split stratified by source split × branch (glacier / ice / gap / no-engine) × polarity.
- In each half, run 800 trials and choose θ* two ways: the best trial, and the per-parameter median of the top 5% of trials.
- Score θ* on the other half as ΔB = MRR_B(θ*) − MRR_B(θ0), and record per-molecule out-of-sample deltas.
- Report:
  - mean ± SD of the 20 out-of-sample Δ values and the share that are positive;
  - optimism = in-sample Δ − out-of-sample Δ;
  - how much θ* moves between folds (IQR). A flat optimum means shrink toward θ0.
- Choose a shrink factor s ∈ {0.25, 0.5, 0.75, 1} for θ0 + s(θ* − θ0) by out-of-sample score.

**Stability and the decision rule.**
- Average each molecule's out-of-sample delta over repeats, then run a paired bootstrap: 10k resamples stratified by split, 95% percentile CI, better/worse counts, sign test. Report per stratum (split, branch).
- After the final 2000-trial run on all molecules, also report the in-sample bootstrap CI.
- Ship only if:
  - the out-of-sample CI lower bound is above 0 and the gain is at least about +0.005 (LB noise is about ±0.006, see EXPERIMENTS m5a and m6);
  - the enveda timsTOF stratum does not lose;
  - and then as a single LB probe.

---

## Code changes needed
1. `scripts/pseudo_eval.py`
   - `Replay.__init__`: cache the ident strings once; load `_rerank_covered` from `dump['sources']['gl_covered_cell']` when present.
   - New `prefusion_row()` with `merge`/`promote`: a copy of cell 28 with gate parameters (checked 141/141).
   - New `reference_row()`: cells 30+33, taking `alpha, krr, gl_lam, cell19_ice` (checked 141/141).
   - `row()`: add `first=`/`original=` overrides, `krr=`, `ice_lam=`, per-branch β (`beta_gl/beta_ice/beta_gap`, which also models `OURS_NOGL`), `gl_without_ice`, and covered ICE+GL with several scorers (instead of the ValueError at :141).
   - New `rank2(final, mid, mode, pos, dedup)` (a copy of the cell at `prepare_kaggle_e006.py:518`) and `final()`/`rr_vector()`.
   - `main()`: replace the hardcoded strata at :248 with `--strata COL`; print MRR before and after rank2; check against `submission_final.csv` when present; fix `finite()` to fall back to the key when the value is None.
2. `scripts/error_decomp_pseudo.py:594-603`: pass `covered=cov, fill_ours=fill` to `D.window` and to the control `R.run` (as `pseudo_eval.py:234-239` does).
3. `scripts/prepare_kaggle_e006.py`
   - `PSEUDO_DUMP` :398-401: keying fix from section 4, with an `offline`/`kernel` mode.
   - Add to the dump:
     - `eng_keys`, `base_keys` (`BASE[m][1]`), `pc_raw` (`json.load('/kaggle/working/pc_lists.json')`, the PC order before cell 26, plus `pc_fz`), `ours_conf` (`OURS_CONF`), `ice_meta`/`gl_meta`;
     - consts S_TAU, POP_TAU, SLOTS_AGG/GENTLE, PC_REL_PROMO (in every build), TOPN, POOLPOP_MU, CELL19_ICE, BASE_ICE, rank2 MODE, the final-rerank window and ice_fallback;
     - sources `GL_COVERED_CELL` and `E2RANK2_CELL`.
   - New `PSEUDO_DUMP_FINAL` cell appended after rank2 and the FILL guard (:2954-2961) that writes the post-rank2 lists.
   - Optional: stash `BASE_RAW` in cell 24 before poolpop.
   - For the new benchmark: `PSEUDO_COMP_NEW` (:369-377) should copy a filtered `train.parquet` (the benchmark structures' spectra removed) instead of symlinking it.
   - To ship tuned values: split GL_LAM/ICE_LAM into a final-fusion constant separate from the PC-list rerank, relax the window guard (`if window not in (40, 80)` in the final-rerank cell), and add an `OURS_GL_BETA` constant.
4. New `scripts/pseudo_keys.py`: offline keying with a Pool and a persistent cache, with RDKit-version and `chem.py`-sha asserts. Also allow concatenating several shard dumps.
5. New `scripts/fusion_tune.py`: stages A and B, nested split-half CV, bootstrap CIs and the calibration gate, run as one process per fold. Use Optuna if you approve installing it (a download), otherwise a scipy/random-search fallback.