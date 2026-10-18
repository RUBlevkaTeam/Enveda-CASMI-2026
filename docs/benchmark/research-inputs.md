# Runtime inputs of the clean m7/m8/m9 notebooks and what a filtered-train benchmark needs

## Executive summary

- **Train is not filtered today.** All three readers of `train.parquet` (Engine 2, OURS, Engine 1) take it from `COMP`. PSEUDO mode symlinks the original train into `pseudo_comp` unchanged (`scripts/prepare_kaggle_e006.py:369-373`).
- **One small patch covers the library.** Replacing that symlink with a filtered copy gives every engine a filtered spectral library. No other runtime path reads train spectra.
- **Blocker: S0 and S1 saw every train structure.** These FPNets are trained on all folds with no split exclusion (`src/casmi/e1/train.py:70-71`; `artifacts/kaggle/casmi-e1fpnet-hs0/run.py:8`; `artifacts/kaggle/casmi-e1fpnet-s1/run.py:8`). S0 is in the Engine 1 FPNet bank of m7, m8 and m9 and is `fpnet_0` of the PubChem channel. S1 is `fpnet_1` of the PubChem channel and is also in the m9 bank. As built, no train structure is unseen by every component.
- **Smaller leaks:**
  - The megayak rows in m7 and m9 come from an unknown set of structures.
  - ICEBERG and GLACIER have memorised MassSpecGym (MSG) structures.
  - Engines disagree on whether a held-out structure is still a candidate.
- **Runtime:** a single 500-molecule run would take about 13 h, over the 12 h session limit. The stages to fix are the dump's canonicalisation, the final pass, and the ICE budget.

Notation:
- `mN cell K` is the 0-based cell index in `artifacts/kaggle/clean_mN_kernel/casmi26-clean-mN.ipynb`.
- m8 has one extra cell (cell 13, E2-OWN-FP), so its cell numbers from 13 on are m7's + 1. m9's cells match m7's.
- Embedded sources were extracted verbatim into `/tmp/claude-1002/-home-ashot-Documents-casmi/1b8071dd-f254-45cf-bd13-0b8852457e3f/scratchpad/inp/`: `eng_m7/casmi_engine.py`, `eng_runner_m7.py`, `eng_runner_m8.py`, `ours_m7.py` (OURS_SRC, identical in m7/m8/m9), `m7_RUNNER.py`, `m7_CORE.py`, `m7_V17_PATCH.py`. Line numbers for embedded code refer to those files.

---

## 1. Runtime inputs and how each engine gets its library and candidates

### 1.0 Path wiring (m7, m8 and m9 cell 8)

| Variable | Set by | Points to |
|---|---|---|
| `COMP` | `os.path.dirname(find('test.parquet'))` | competition data |
| `POOL_DIR` | `find('pool_meta.parquet')` | `ahmedberatozer/casmi26-v2-pool` |
| `PC_DIR` | `find('pc_smiles.npy')` | `ahmedberatozer/casmi26-pubchem-tier` (per the m7 and m6-pseudo logs) |
| `CASMI_POP_DIR` | `find('pc_lsid.npy')` | dmitriigluzdov popularity prior |

- `find()` returns the shortest path across all of `/kaggle/input`.
- Cell 11 is the smoke switch. Only on commit runs does it symlink `COMP/train.parquet` into `smoke_comp`. Any test whose signature differs from the visible test sets `IS_RERUN=True` and runs everything.

### 1.1 Cells that read `COMP/train.parquet` live

| Engine | Where | What it builds from train |
|---|---|---|
| Engine 2 | m7/m9 cell 14 (m8 cell 15) passes `os.path.join(COMP,'train.parquet')` to `eng_runner.py` | **Library:** `load_library` reads every spectrum (`casmi_engine.py:55-97, 470`). **Candidates:** COCONUT (`coco_*`) + ChEBI/LIPID MAPS (`bio_*`) + the live train structures (`casmi_engine.py:145-173`). Analog representatives also come from the live library (`casmi_engine.py:189-209`). |
| OURS (A4R) | m7 cell 15 sets `CASMI_DATA=COMP` → `config.find_data_dir()` (`src/casmi/config.py:12-16`) | **Library:** `build_row_cache(DATA/'train.parquet')` (`ours_m7.py:73`; `src/casmi/library.py:99-130`), plus the analog index (`ours_m7.py:127-133`). **Candidates:** live train ∪ `coconut.parquet` ∪ `lit.parquet` (`ours_m7.py:75-76, 121-126`). The train-derived flags `n_spec`, `n_libs`, `has_enveda`, `has_public`, `has_train` are computed from the live cache (`src/casmi/features.py:93-117`). |
| Engine 1 | m7 cell 21 (m8 cell 22): `build_spec_cache(os.path.join(COMP,'train.parquet'),'work')` | **Library:** spectra are mapped to structure IDs (`sid`) through `train_structs.parquet` by `inchikey14` (`src/casmi/e1/build.py:52-98`, sid at line 81). `Library` (`speclib.py:133-157`) feeds direct search (`engine.py:269-312`) and analog representatives (`engine.py:121-131, 134-178`). **Candidates:** prebuilt v2-pool, not live train. |
| PubChem channel | m7 cell 18 | Does not read train. Inputs are test + v2-pool (`pool_meta`, `pool_fp`, `fp_bits`) + the tier store (`m7_RUNNER.py:26-30, 73-74`). |
| ICEBERG / GLACIER | m7 cell 26 | Do not read train. Inputs are `te` + candidate lists. |

### 1.2 Prebuilt inputs derived from train, and what each would leak for a held-out structure

Leak classes: (a) library spectrum, (b) pool candidate (acceptable, this is class 2), (c) label or feature.

**`ahmedberatozer/casmi26-v2-pool`** (Engine 1 symlinks in cell 21; PubChem channel)
- Contents: `pool_meta.parquet` (710,701 rows = train ∪ COCONUT, with key / smiles / formula / `src` / `train_sid`, `pool.py:275-282`), `pool_fp.npy`, `fp_bits.npy`, `pool_frag_off.npy` / `pool_frag_mass.npy`, `train_structs.parquet`, `train_fp_sel.npy`.
- (a) No spectra.
- (b) Yes.
  - The held-out structure stays an Engine 1 candidate.
  - The PubChem channel drops it, because its keys are in `pool_keys` (`m7_CORE.py:10-11, 77`; `m7_V17_PATCH` `if k in _W['pool_keys']`).
  - It enters `best_pool_fz` (`m7_RUNNER.py:56-65`).
- (c) No.
  - `train_sid` only links library spectra to candidates (`engine.py:271, 287`). Once the spectra are removed it does nothing.
  - `src` is loaded (`pool.py:281`) but is not one of the 94 FEATURES (`engine.py:73-86`).
  - `train_fp_sel.npy` is only indexed through analogs found in the library (`engine.py:189, 321`).
  - Generation excludes keys already in the pool window (`engine.py:255-258`), so the truth cannot return as a "generated" candidate.

**dmitriigluzdov popularity arrays**
- `pool_lsid` / `pool_lpmid` (m7 cell 24) are PubChem counts aligned row-for-row with v2-pool (assert `len(POOL_POP)==len(P.key)`). No leak, but any pool row edit must be mirrored here.
- `pc_lsid` / `pc_lpmid` (V17 patch) plus the tier store `pc_mass` / `pc_off` / `pc_smiles` are PubChem data. No leak.
- **UNVERIFIED:** whether ahmedberatozer's tier store already excludes train ∪ COCONUT structures. Our own tier does (`scripts/build_pubchem.py:13-14`). To settle it, look up a sample of train keys inside `pc_smiles` mass windows.

**External candidate sources (b only, not train-derived)**
- `prvsiyan/coconut-casmi26-candidates` (`coco_*`, `fp_bits`): COCONUT, about 436k structures (`docs/compliance-2026-10-15.md:109`).
- `sergiomalv/casmi-chebi-lmsd-structures` (`bio_*`, m7 cell 13).

**Engine 2 ranker rows and FPNets**
- `megayak/casmi26-simulated-ranker-rows` `sim_rank_rows_nofp.npz` is used in m7 and m9 (`eng_runner_m7.py` `E.find(...)`; `fit_rankers` at `casmi_engine.py:396-402`).
  - These are third-party simulated queries over train structures.
  - (c) Label leak risk: which structures were used is **UNVERIFIED**. The risk is weak because the 51 features are structure-agnostic.
  - m8 asserts this dataset is not attached (m8 cell 13 `E2_OWN_FP_DROPPED`).
- m8 rows from `kratosyan/casmi-e2rows-long` (`rank_train_ours`, `sim_rank_rows_nofp_ours`, `e2_pair_rows_ours`; m8 cell 13 and `eng_runner_m8.py:24`): query structures exclude our splits (`src/casmi/e2rows.py:14-15`).
- m8 FPNets from `kartu72/casmi-pvfp-long` (`fp_single_long`, `fp_merged_long`): trained with the default `val_key='is_val'`, and `is_val` marks our split structures (`artifacts/kaggle/pvfp_long/run.py:3` passes no `--val_key`; `scripts/build_pv_fpdata.py:20-22, 268`).
  - **UNVERIFIED:** that the `spec.npz` used was built with all 5 splits.

**Engine 1 FPNets and ranker**
- S0 `fpnet_S0.pt`: **(c) label leak.** Trained on all folds with no `@splits` exclusion (`train.py:70`; `casmi-e1fpnet-hs0/run.py:8`). Used in the Engine 1 bank of m7, m8 and m9 (m7 cell 22) and as PubChem `fpnet_0` (m7 cell 17).
- S1 `fpnet_S1.pt`: **(c) label leak**, same reason (`train.py:71`; `casmi-e1fpnet-s1/run.py:8`). PubChem `fpnet_1`, and in the m9 bank.
- H `holdout_H.pt` (m9 bank only): excludes fold 0 and all 5 splits (`train.py:69`; `casmi-e1fpnet-hs0/run.py:8,10`).
- `ranker_e1lite_v3.pkl` (`casmi-e1rank3`): trained on rows whose queries are fold 0 minus the splits and minus the `val_*` structures (`src/casmi/e1/sim.py:15-18`). No leak for split structures.

**OURS weights and tables**
- A4R (`casmi-train-a4ptrain` models): split structures are excluded from training (`scripts/ltr.py:626-630, 656`). Trained with `--drop has_enveda has_public n_libs` (`artifacts/kaggle/train_a4ptrain/run.py` CMDS).
- OURS FPNet `fpnet_f0..f3` (casmi-artifacts; `ours_m7.py:135-149`): built excluding split keys that existed at build time (`scripts/build_fpnet_data.py:57-66`).
  - **UNVERIFIED:** whether the npo split existed then. EXPERIMENTS.md:388 says training "was without npo" at one point. Settle by comparing `holdout_structures` in the fpnet data meta (`build_fpnet_data.py:113`) with the 5-split union.
- `coconut_priors.parquet`: COCONUT-derived. No leak.

**casmi-static**
- `structures.parquet` is per-train-structure (`normalized_smiles` → `metric_key`, `inchikey14`).
  - It only maps live rows to keys (`ours_m7.py:74`; `library.py:212-218`) and supplies a PubChem `pmid` per key.
  - The `true_ik14` output is discarded at inference (`ours_m7.py:124`). No leak.
- `coconut.parquet`: (b).
- `lit.parquet` (PubChem with PMID ≥ 1): **deliberately keeps train structures** (`build_pubchem.py:132-134`), so a held-out structure with publications stays an OURS candidate. Its `in_train` column is not used (`features.py:479-481`). (b).
- `pmid_by_ik14`, `morgan2048(_taut).npy`, `fp_keys.parquet`: PubChem counts and deterministic fingerprints, looked up by key. No leak.

**ICEBERG / GLACIER** (`casmi26-iceberg`, `casmi26-glacier`, msg_all checkpoints)
- Not derived from `train.parquet`, but MSG overlaps the public libraries in train.
- (c) Memorisation of MSG structures (`docs/audit-2026-10-05.md:42,59`; `docs/discussions-2026-10-15.md:114`).

---

## 2. PSEUDO mode and what a filtered train would need

### 2.1 How PSEUDO swaps the test

- `PSEUDO_COMP_NEW` (`prepare_kaggle_e006.py:368-377`) is patched in after the `COMP=` line in cell 8.
  - It creates `/kaggle/working/pseudo_comp`.
  - **It symlinks `COMP/train.parquet` unchanged** (lines 372-373; the comment at 369 says "тот же train", same train).
  - It copies `pseudo_test.parquet` → `test.parquet` and `pseudo_sample_submission.csv` → `sample_submission.csv`, then sets `COMP=pseudo_comp`.
- `PSEUDO_PRE` (386-387) changes the preflight assertion on the `comp` path.
- `PSEUDO_ENG_FILL` (378-385) is inserted after the Engine 2 cell (2949-2951). It gives an empty list to every molecule Engine 2 skipped. Cell 33 asserts that all molecules are covered.
- `PSEUDO_DUMP` (388-415) is appended at the end (2930-2948).
- The pseudo dataset is added to the inputs (2952, 3020).
- The smoke switch sees a different signature, so the run is full (m6p log: `RERUN True | sig b52c41c…`).
- Result: Engine 2, OURS and Engine 1 all see the full train. That was harmless for MassBank structures outside train, but it is wrong for a train-derived benchmark.

### 2.2 Patch so all engines read a filtered train

1. **New dataset** (for example `kratosyan/casmi-bench`).
   - Contents: `bench_test.parquet`, `bench_sample_submission.csv`, `bench_heldout.parquet` (`metric_key` and `inchikey14` of the held-out structures).
   - `bench_test.parquet` uses the same schema as the test file (precedent: `scripts/build_pseudotest.py:131-135`), with no label columns.
   - Keep the answers offline, as with `artifacts/pseudo/answers.csv`.
   - File names must not collide with the names `find()` searches for. Add them to `E1_OWN_FIND_EXTRA` (`prepare_kaggle_e006.py:1137`); the guards are m7 cells 13 and 20 and m8 cell 13.
2. **COMP swap cell**, analogous to `PSEUDO_COMP_NEW`.
   - Stream `COMP/train.parquet` row group by row group with a pyarrow `ParquetWriter`, keeping about 131,072 rows per group. All three readers iterate row groups.
   - Drop every row whose metric key is in H **or** whose `inchikey14` is in H's `inchikey14` set.
   - Get the metric key by mapping `normalized_smiles` → `metric_key` through casmi-static `structures.parquet`, the same mapping OURS uses.
   - The key-group rule matters for two reasons. Engine 1 groups spectra by `inchikey14` sid (`build.py:81`), while Engine 2 indexes the pool by `inchikey14` (`casmi_engine.py:472`). About 1.6% of structures have a metric key that differs from `inchikey14`; the simulation uses "the whole key group" for the same reason (`src/casmi/e1/sim.py:24`).
   - Assert that zero rows of H remain under both keys.
   - The query spectra are themselves train rows, so all of them must be removed too.
3. Reuse `PSEUDO_PRE`, `PSEUDO_ENG_FILL` and `PSEUDO_DUMP` as they are.

### 2.3 Inputs that bypass the filtered train

| # | Input | Problem | Fix |
|---|---|---|---|
| 1 | v2-pool (Engine 1 candidates, PubChem exclusion, `best_pool_fz`) | Held-out structure stays a candidate (class 2) | Keep for class 2. For class 3, mask the held-out keys plus their metric keys (v14) in `Pool.window` (precedent: `DropPool`, `src/casmi/e1/sim.py:39, 147-160`), in the PubChem `pool_keys` (`m7_CORE.py:77`) and in the `best_pool_fz` window (`m7_RUNNER.py:56-63`). Do not delete rows: `pool_lsid`/`pool_lpmid` are row-aligned. |
| 2 | Pool membership differs between engines | After filtering, Engine 1 always has the structure; Engine 2 only if it is in COCONUT/bio (`casmi_engine.py:147-160`); OURS only if it is in COCONUT or lit (PMID ≥ 1); PubChem never | Restrict H to structures present in all COCONUT copies (then every engine treats them as class 2, as a real COCONUT novel structure would be), or inject H into the Engine 2 and OURS pools. |
| 3 | S0 and S1 | Saw all train structures | Swap them for holdout models that exclude H in the benchmark run (H for the bank; PubChem needs two different holdout models, cell 17 asserts two), or retrain S0/S1 with `--exclude-keys @splits`. Caveat: REL_TH 600 and promotion rel > 150 are in raw f·z units of the bank (`docs/compliance-2026-10-15.md` PC-5), so a model swap shifts the gate. |
| 4 | megayak rows (m7, m9) | Unknown query structures | Use m8's own rows (`casmi-e2rows-long`) or regenerate with H excluded. |
| 5 | ICEBERG / GLACIER | Memorised MSG structures | Remove MSG keys from H using `kratosyan/casmi-msg-keys` (`scripts/prepare_kaggle_msgkeys.py:1-10`). |
| 6 | Engine 1 ranker | Saw fold 0 minus the splits | If H is drawn outside the splits, H must also avoid fold 0 and `val_*` (`sim.py:15-16`). |

---

## 3. Runtime and memory

### 3.1 Where the time went (m6-pseudo, 141 molecules / 509 spectra)

From `/tmp/claude-1002/-home-ashot-Documents-casmi/1b8071dd-f254-45cf-bd13-0b8852457e3f/scratchpad/m6p_live.log`. Hardware: 4 CPUs (`cpu: 4`) and 2× T4.

| Stage | Seconds | Per molecule / detail |
|---|---|---|
| Engine 2 subprocess (m8-like: FPNet + pv + PairTail) | 1,234 | Fixed part: library load 116, fingerprinting 254k train structures → pool 354, index 371. Per-molecule part: channels 116, MetFrag 59, ranker fits 547→636, scoring 636→804, runner canonicalisation of top-80 lists 804→1,227. About 5.4 s/mol on top of about 520 s fixed. |
| OURS | 275 | Cache 72 s |
| PubChem channel (`pc_runner`, 4 workers) | 1,585 | 11.2 s/mol |
| Engine 1 cache | 76 | |
| Engine 1 lists | 1,286 | 9.1 s/mol |
| ICEBERG | 4,152 | 137 molecules, 105 covered, 10,261 predictions at 3.34 pred/s; GPU max 4.26 GB |
| GLACIER | 356 | |
| Final metric pass (cell 33) | ≈2,614 | `done 9040s` → `runtime_seconds 11654`; tautomer canonicalisation, about 18.5 s/mol |
| PSEUDO-DUMP | 4,865 | 9,974 SMILES, single-threaded `chem.score_key` + `metric_identity`, about 0.49 s/SMILES |
| **Total** | **≈16.5k (≈4.6 h)** | E006 overlay cells are untimed |

The older E006 pseudo run is consistent: runtime 10,866 s plus dump 4,670 s (`scratchpad/pdump/casmi26-e006-pseudo.log`).

### 3.2 Scaling to about 500 molecules / 1,500 spectra (×3.5)

| Stage | Estimate (s) | Limit |
|---|---|---|
| Engine 2 | ≈3,200 | subprocess timeout 4 h (cell 14) |
| OURS | ≈600 | timeout 3 h |
| PubChem channel | ≈5,600 | timeout 4 h |
| Engine 1 | ≈4,700 | none |
| ICEBERG | 5,400 | capped by the budget: needs about 14k s at pseudo speed |
| GLACIER | ≈1,300 | budget 4,000 |
| Final pass | ≈9,300 | |
| Dump | ≈17,000 | |
| **Total** | **≈47k (≈13 h)** | exceeds the 12 h session; ≈8.5 h without the dump |

### 3.3 What limits a single run

1. **ICEBERG budget.** `ICE_BUDGET=5400` (cell 8); molecules are processed in ascending `lib_max` order (cell 26 `mids = sorted(BASE, key=…)`).
   - Speed varies 12×: 41.8 pred/s on the visible-test smoke run (m7 commit log) versus 3.34 pred/s on the pseudo-test.
   - At pseudo speed, only about 140 of about 385 eligible benchmark molecules would get ICE scores. Coverage drives the gl-covered-only and OURS-gap rules, so it changes what Optuna learns.
   - Hidden-run coverage is **UNVERIFIED**. Log per-molecule ICE time, or raise the budget and emulate the cut offline.
2. **Single-threaded canonicalisation** in cell 33 and in the dump. Fix: a 4-process pool, or reuse the keys already computed (`ENG.keys`, `BASE` keys, `pc_keys`, the `metric_identity` lru_cache).
3. **CPU-bound PubChem and Engine 1** stages (about 20 s/mol combined).
4. **Memory was not logged — UNVERIFIED.** The subprocesses run one after another: Engine 2 (about 3.5 GB library, `casmi_engine.py:56`), OURS (2.54M-row cache + 88.4M-entry index), then Engine 1 inside the kernel (about 133M peaks plus `pool_fp` at 909 MB). Filtering 500 structures barely changes this. Benchmark size mainly affects the Engine 2 records and the OURS feature frame. Disk: the filtered train copy (about 3 GB) plus the Engine 1 `work/` cache (about 1.1 GB) should fit, but the `/kaggle/working` limit is **UNVERIFIED**. Settle with per-stage psutil RSS and disk logging.

**Recommendation:** run 3 shards of about 170 molecules (about 5 h each once the dump is parallelised), at most 2 at a time because of the GPU-session limit. Set the shard ICE budget deliberately, or uncap it and log coverage.

---

## Final table

| input | source | derived from train? | leak type | how to neutralise for the benchmark |
|---|---|---|---|---|
| `train.parquet` (live) | competition; Engine 2 cell 14, OURS cell 15, Engine 1 cell 21 | yes | library; candidate via live train in Engine 2/OURS pools | Filtered copy in the COMP swap cell: drop the metric-key group and `inchikey14` of H, then assert none remain |
| bench `test.parquet` / sample | new dataset | yes (rows of H) | none once removed from train | Test schema, no label columns |
| v2-pool `pool_meta` / `pool_fp` / `pool_frag` / `fp_bits` | ahmedberatozer | yes (train part) | candidate (Engine 1); blocks PubChem; enters `best_pool_fz` | Keep for class 2; for class 3 mask at window level in Engine 1 and PubChem (DropPool pattern) |
| v2-pool `train_structs.parquet` | ahmedberatozer | yes | none once spectra are gone (sid map) | keep |
| v2-pool `train_fp_sel.npy` | ahmedberatozer | yes | none (only through library analogs) | keep |
| `pool_lsid` / `pool_lpmid` | dmitriigluzdov | no (PubChem) | none | mirror any pool row change |
| tier store + `pc_lsid` / `pc_lpmid` | ahmedberatozer / dmitriigluzdov | no | none; whether the tier excludes train is UNVERIFIED | check if class 3 is wanted |
| `coco_*`, `fp_bits` | prvsiyan | no | candidate | restrict H to COCONUT, or inject H |
| `bio_*` | sergiomalv | no | candidate | same |
| `sim_rank_rows_nofp.npz` (m7, m9) | megayak | yes | label (structure set UNVERIFIED; weak) | use own `e2rows` or regenerate excluding H |
| `e2rows-long` rows (m8) | ours | yes | none for split structures (`e2rows.py:14-15`) | confirm split list in `e2rows_inputs.json` |
| `pvfp-long` FPNets (m8) | ours (kartu72) | yes | none for splits by default `is_val` (UNVERIFIED that `spec.npz` holds all 5) | confirm `val_structures` count |
| **S0 `fpnet_S0.pt`** (Engine 1 bank m7/m8/m9; PubChem `fpnet_0`) | casmi-e1fpnet-hs0 | yes, all folds | **label** | swap for a holdout model excluding H, or retrain with `@splits`; recalibrate the PubChem gate |
| **S1 `fpnet_S1.pt`** (PubChem `fpnet_1`; m9 bank) | casmi-e1fpnet-s1 | yes, all folds | **label** | same |
| H `holdout_H.pt` (m9) | casmi-e1fpnet-hs0 | yes, minus fold 0 and splits | none for splits | H inside splits or fold 0 |
| `ranker_e1lite_v3.pkl` | casmi-e1rank3 | yes (fold 0 minus splits and `val_*`) | none for splits | H outside fold-0 queries |
| A4R (+ A3) boosters | casmi-train-a4ptrain / casmi-artifacts | yes | none for splits (`ltr.py:626-630`) | confirm |
| OURS `fpnet_f0..f3` | casmi-artifacts | yes | splits excluded; npo coverage UNVERIFIED | check `holdout_structures` |
| `structures.parquet` | casmi-static | yes | none (key map, `pmid`) | keep; use it to build the filter |
| `coconut.parquet`, `coconut_priors` | casmi-static / casmi-artifacts | no | candidate / none | — |
| `lit.parquet`, `pmid_by_ik14` | casmi-static | no (PubChem, keeps train structures) | candidate (if PMID ≥ 1) | keep (behaves like a real novel literature structure) |
| `morgan2048(_taut)`, `fp_keys` | casmi-static | partly (fingerprints of train structures) | none (key lookup only) | keep |
| ICEBERG / GLACIER checkpoints | ahmedberatozer (MSG msg_all) | no, overlaps train | label (MSG memorisation) | exclude `casmi-msg-keys` structures from H |