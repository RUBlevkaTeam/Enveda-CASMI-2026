# Training provenance of the trained components in m7, m8 and m9

Paths are relative to `/home/ashot/Documents/casmi/Enveda-CASMI-2026`. I read the built notebooks cell by cell. The extracted cell sources are in `/tmp/claude-1002/-home-ashot-Documents-casmi/1b8071dd-f254-45cf-bd13-0b8852457e3f/scratchpad/nb/{m7,m8,m9}.py` and the embedded files in `…/nb/m{7,8,9}_files/`.

Legend for verdicts:
- **CLEAN**: the split's structures were not training labels and were not used for selection.
- **CLEAN\***: clean, with a stated residual risk.
- **LEAKS**: the structures were in the training data.
- **LEAKS(sel)**: the structures were not training labels but were used for checkpoint or recipe selection.
- **UNVERIFIED**: I could not establish it from code or docs.

## 0. Bottom line

1. **The premise is false for every built notebook.**
   - The E1 FPNets S0 and S1 were trained on all of train.parquet by design. Nothing was excluded: no splits, no fold 0 (`scripts/prepare_kaggle_e1fpnet.py:16`, `docs/compliance-2026-10-15.md:410`, `src/casmi/e1/train.py:70-71`).
   - S0 is the E1-lite bank in m7, m8 and m9 (`prepare_kaggle_e006.py:1128-1129`; m7 cell 20, m8 cell 21, m9 cell 20).
   - S0 and S1 are the two PubChem-channel models in all three builds (`prepare_kaggle_e006.py:878-879`; m7 cell 17, m8 cell 18, m9 cell 17).
   - As built, **no structure in train.parquet is unseen by all components**.
2. **Fold 0 cannot be the benchmark.** The E1 ranker v3 and the Engine 2 rankers in m8 are trained on fold-0 queries. A4R, A3, `fpnet_f1..f3`, the full Engine 2 FPNets, S0 and S1 all saw fold 0. Folds 1–3 are no better, because H and everything else trained on them.
3. **The five splits are the only structure sets kept out of the trainable parts.** That covers the E1 ranker, H, A4R, A3, `fpnet_f*` and the e2rows rankers. A clean run therefore needs three changes:
   - replace S0/S1 with H everywhere (bank and both PubChem slots);
   - replace megayak's nofp rows (m7, m9), whose structures cannot be checked, with our own rows;
   - handle the overlap with MassSpecGym (MSG, the training set of ICEBERG/GLACIER).
4. **"enveda" exists in two versions.**
   - The Mac split was made on 2026-09-28, before the precursor filter.
   - The Kaggle split was regenerated in `casmi-train-base` (`scripts/prepare_kaggle_train.py:91-92`) with the filter added in commit eeaba63 on 2026-09-29 (`src/casmi/validation.py:130-131`). Filtering changes `cand_keys`, so `rng.choice` most likely picks a different set of 1500.
   - Components trained on Kaggle exclude the Kaggle version. `fpnet_f0..f3` and A3, trained on the Mac, exclude the Mac version. `casmi-gen-data` ships only npo, nph, npx and pcl (`scripts/prepare_kaggle_gen.py:23,101`).
   - **UNVERIFIED** whether the two versions are the same. To settle it, diff `metric_key` between the Mac `artifacts/splits/enveda.parquet` and the `casmi-train-base` output `art/splits/enveda.parquet`.

## 1. Shared definitions

- **IK14 fold** = `crc32(metric_key) % 4` (`src/casmi/fpnet.py:34-36`, `scripts/build_pv_fpdata.py:53-55`). The E1 code computes it on `train_structs.key` (`src/casmi/e1/train.py:167`). That key is a score_key computed with stereo removed, documented as "the same v14" as the metric key (`src/casmi/e1/sim.py:43-46`). The mismatch rate is recorded only in `sim_s<k>.json:pool_key_check` (UNVERIFIED).
- **How the splits were made.** enveda and npx have no exclusions (`scripts/make_splits.py:47-50`). nph, pcl and npo exclude the other splits and the LTR positives that existed when they were created (`scripts/make_splits.py:51-59`).

## 2. Components

### A. E1 FPNets S0 and S1

**Used in:** the m7 and m8 bank is S0 only. The m9 bank averages S0, S1 and H (m9 cell 20, `E1_OWN_BANK`). The PubChem channel uses S0 and S1 in all three builds.

**Training set and exclusions:**
- Presets: S0 and S1 have `holdout_folds=()` and select the last step (`src/casmi/e1/train.py:68-72`).
- `--exclude-keys @splits` is added only to the presets in `EXCL_PRESETS={"H"}` (`prepare_kaggle_e1fpnet.py:69,284-297`).
- The built kernels confirm it. `artifacts/kaggle/casmi-e1fpnet-hs0/run.py:8` has S0 with `--steps 90000 --hours 10.5` and no exclusion. `artifacts/kaggle/casmi-e1fpnet-s1/run.py:8` has S1 with `--w-bce 0` and no exclusion.

**Verdict:** LEAKS on all five splits and on fold 0.

**Holdout variant:** H (below). The four sweep models Vt\* in `casmi-e1fpnet-var` use the same exclusions as H, with a 1.25 h budget, `--allow-cut` and selection by wmrr (`artifacts/kaggle/casmi-e1fpnet-var/run.py:8`). They could fill the second PubChem slot. Whether they exist and how good they are is UNVERIFIED.

### B. E1 FPNet H (`H/holdout_H.pt`, kernel `casmi-e1fpnet-hs0`; in the m9 bank only)

**Training set:** all structures except fold 0 and the five splits.
- `holdout_folds=(0,)` (`train.py:69`).
- The split keys are matched on `train_structs.key` (`train.py:354-361`) and become `is_hold` (`src/casmi/e1/traindata.py:62-75`).
- The keys come from the five split parquets (`casmi-gen-data` plus `casmi-train-base`), via the kernel template's hold-key collection (`prepare_kaggle_e1fpnet.py:135-147`).

**Selection:** the checkpoint is chosen by `window_mrr` on 1000 fold-0 structures that are not split structures (`train.py:271-288,387-389,453-456`). They are written to `val_H` and recorded in `e1_split.parquet`, which also records `split_holdout` (`prepare_kaggle_e1fpnet.py:224-232`).

**Verdict:**
- Splits: CLEAN\*. There is a single guard, a key match on `train_structs.key`. The size of any residual is UNVERIFIED. To settle it, join `e1_split.parquet` with the split structures' IK14s and count those with `split_holdout=False`.
- Fold 0: CLEAN for training. The 1000 `val_H` structures are LEAKS(sel).

### C. E1 ranker v3 (`ranker_e1lite_v3.pkl`, kernel `casmi-e1rank3`)

**Training rows:** the batches `casmi-e1sim` (6 shards × 3000 planned queries) and `casmi-e1sim2` (6 × 6000) (`artifacts/kaggle/casmi-e1rank3/run.py:11-13`; `casmi-e1sim-s0/run.py:7`; `casmi-e1sim2-s0/run.py:7`). The features come from bank **H** (`casmi-e1sim-s0/run.py:36-37`).

**Query universe:** fold 0 (`--holdout-folds` default `[0]`, `sim.py:677`), excluding:
- `split_holdout`,
- `val_H`,
- the exclude keys, which are the pseudo-test keys plus the keys of the five splits (`casmi-e1sim-s0/run.py:9-10,59-72`).

These are applied in `sim.py:231-258`. The split and pseudo-test keys are checked a second time against the truth key in `sim.py:312`.

**Verdict:** CLEAN on all five splits. LEAKS on fold 0, which is the training fold.

**Variants:** v1 (`casmi-e1rank`) and v2 (`-sweep`) also use only fold 0. No ranker exists for another fold.

### D. PubChem channel

**Models:** `fpnet_0` = S0 and `fpnet_1` = S1 (m7 cell 17, `PC_E1_KERNELS/MODELS`).

**Calibration:** none fitted. The constants come from E006: `REL_TH 600` (m7 cell 8, `LIB_TAU, REL_TH = 0.9, 600.0`) and the promotion threshold `rel > 150` (`PC_E1_INFO`, m7 cell 17). A data-fitted `--pc-calib` exists only with `--pc-ours` (`prepare_kaggle_e006.py:2647-2650,2774-2775`), and none of m7, m8 or m9 uses it.

**Verdict:** LEAKS on all six columns, inherited from S0 and S1. The only holdout option is H, possibly paired with Vt\* for the second slot.

### E. Engine 2 in m7 and m9 (`--e2-nofp`)

**What runs:** `fp_models = []` and only the nofp ranker. It is 4 HGB trained in the notebook on `E.find('sim_rank_rows_nofp.npz')` from **megayak/casmi26-simulated-ranker-rows** (m7 cell 14: embedded `eng_runner.py:16-21` and `casmi_engine.py:396-402,466-493`). There is no pv ranker and no PairTail (`prepare_kaggle_e006.py:2817-2821`).

**Provenance:** megayak's generator is unpublished (`docs/compliance-2026-10-15.md:106`). The row format G, Q, S, X, Y has no structure identity (Q is a library code, `src/casmi/e2rows.py:115-116`).

**Verdict:** UNVERIFIED on every column. It cannot be settled without megayak's generator. A random simulation over train would include about the train-wide share of each split. The replacement is our `sim_rank_rows_nofp_ours.npz`, from `casmi-e2rows-long` or `-lib`.

### F. Engine 2 FPNets in m8 (`fp_single_long.pt`, `fp_merged_long.pt` from `kartu72/casmi-pvfp-long`)

**Training set:** all spectra not in `is_val`. `is_val` marks the five splits' structures, matched by metric key or IK14 (`scripts/build_pv_fpdata.py:20-22,253-257,268-269`). The data kernel fails unless all five splits are present (`prepare_kaggle_pvfp.py:154-159`; `artifacts/kaggle/pvfp_data/run.py:3`). Full models get no `--val_key` (`prepare_kaggle_pvfp.py:410-414`; `artifacts/kaggle/pvfp_long/run.py:3`).

**Selection:** the checkpoint is chosen by hardneg-top1 on `D.va = is_val`, which is the split structures (`src/casmi/pv_fpmodel.py:174,290,330,351`). This is acknowledged in `docs/team-gpu.md:111`.

**Verdict:** LEAKS(sel) on all five splits. LEAKS on fold 0.

kartu72's run used `docs/team-gpu/pvfp_long_run.py`, which matches `artifacts/kaggle/pvfp_long/run.py` from line 6 on. Its actual log is UNVERIFIED; the `run_manifest` `E2_OWN_FP_INFO.fp_summary` would settle it.

**Holdout variants:** `casmi-pvfp-hold0` and `casmi-pvfp-long-hold0`, with `--val_key is_val_f0`, which marks the splits plus fold 0 (`build_pv_fpdata.py:269`). Their checkpoint selection set also includes the splits. The builder forbids them at runtime (`prepare_kaggle_e006.py:2741-2743`).

### G. Engine 2 rankers in m8 (pv HGB, nofp HGB, PairTail LGBMRanker, all on `kratosyan/casmi-e2rows-long`)

**Where they run:** m8 cell 13 (`E2_OWN_FP_KERNELS/ROWS`) and cell 15 (embedded `eng_runner.py:18-26`, `fit_lambda_rankers(_ours_rows(...e2_pair_rows_ours.npz))`).

**Rows:** built with `kartu72/casmi-pvfp-long-hold0`, fold 0, plus pseudo-test exclude keys (`artifacts/kaggle/casmi-e2rows-long-s0/run.py:2,7,8` and its `kernel-metadata.json`). A structure group is used only if every one of its IK14s is held out by `is_val_f0` and none is in `val`, i.e. the splits (`src/casmi/e2rows.py:383-400,539-570`). Pseudo-test keys are checked at `e2rows.py:608-617`.

**Verdict:** CLEAN on all five splits. LEAKS on fold 0. Every variant (`casmi-e2rows`, `-lib`, `-long`) is fold 0.

### H. OURS (A4R, plus A3 and `fpnet_f0..f3`, which it uses at runtime)

**Runtime:** `MODEL='A4R'`, with its `models/` taken from `casmi-train-a4ptrain` (m7 cell 15, OURS-KERNEL). The FPNet logits are the mean over `fpnet_f0..f3`, and fragmentation runs on the top-50 by A3 (embedded `OURS_SRC`, lines 113-173). A3 and `fpnet_f*` come from `casmi-artifacts` (`src/casmi/kaggle_art.py:21-37`). `GEN=False` and `ICE=False`.

**A4R LTR:**
- Stages: base → feat → a4pfeat → a4ptrain (`prepare_kaggle_train.py:91-114`).
- The training populations E, N, P and O exclude every split key, with an assert (`scripts/ltr.py:62-73`, `src/casmi/ltr.py:38-63`). All five split files must be present, because the same stage runs `build-eval` on all five (`prepare_kaggle_train.py:97-98`).
- The populations are drawn from all folds. There are 12 boosters, and booster k is early-stopped on fold k (`src/casmi/ltr.py:197-210,255-265`).
- The recipe (features, weights) was chosen by CALIB on the splits (`EXPERIMENTS.md` §7, §24).
- **Verdict:** splits CLEAN for enveda as built on Kaggle; LEAKS(sel) at the recipe level. Fold 0: LEAKS.
- **Fold-0 variant:** the boosters with `i % 4 == 0` (`scripts/ltr.py:704-710`) were trained without fold-0 queries and early-stopped on them.

**A3 (Mac LTR, rec2fp):** the populations exclude all splits (commit eeaba63; `EXPERIMENTS.md:388,439`).
- **Verdict:** enveda UNVERIFIED (Mac version, see §0.4). npx, nph, pcl and npo CLEAN. Fold 0 LEAKS.

**Morgan FPNet `fpnet_f0..f3`:** data built on the Mac, excluding every split by metric key or IK14 (`scripts/build_fpnet_data.py:57-66`; `EXPERIMENTS.md:426,429`). Model k is trained on folds ≠ k, and the splits get the mean of all four (`scripts/ltr.py:107-110`).
- **Verdict:** enveda UNVERIFIED (Mac version). npx, nph, pcl and npo CLEAN. Fold 0 LEAKS through f1–f3.
- **Fold-0 variant:** `fpnet_f0` on its own. Its checkpoint was selected by BCE on fold 0.

### I. ICEBERG msg_all and GLACIER MSG

**Provenance:** byte-equal to the official ms-pred checkpoints (`EXPERIMENTS.md:874`; `docs/compliance-2026-10-15.md:117-118`). MSG has 28,895 metric keys (`artifacts/kaggle/msgkeys_dataset/result.json`, `msg_keys.parquet`). I read `msg_spec_rows.parquet` locally, read-only. That file holds the train rows that share an MSG key and pass a peak-match prefilter. The counts below are per train library, not per split.
- enveda-180: 20 keys, 0 with a matching spectrum.
- enveda-np-examples (npx's source library): 197 of 250 keys, 0 matching spectra. This agrees with "npx outside MSG ≈ 53 molecules" (`docs/glacier-ft-plan.md:389`). `docs/audit-2026-10-05.md:59` gives npx 97% and pcl 86% on the §14 subset.
- Public libraries (gnps, massbank, mona, riken, …): mostly matching spectra, i.e. the spectrum itself is in MSG.

**Implications:**
- npx, nph, pcl and npo are public-library structures, so GLACIER/ICEBERG memorise the structure. For nph, pcl and npo some query spectra are themselves in MSG (`docs/glacier-ft-plan.md:131`).
- enveda is essentially outside MSG (`glacier-ft-plan.md:123`; `CLAUDE.md:38`).
- Fold 0 leaks in proportion to its public-library share.
- The pseudo-test is MassBank, which is an MSG source, so ICE/GL are probably optimistic on `pseudo_dump` too. UNVERIFIED; join the pseudo-test answers with `msg_keys.parquet` to settle it.

**Verdict:** enveda CLEAN\* (the full structure-level overlap is UNVERIFIED; only spectral-match candidates were counted, 20 keys). npx LEAKS (structure, about 79%). nph, pcl and npo LEAKS (structure and partly spectrum; the shares for nph and npo are UNVERIFIED). Fold 0 LEAKS (partial; the share is UNVERIFIED). There is no holdout variant; filter the benchmark by `msg_keys.parquet`.

## 3. Matrix

Here "enveda" means the Kaggle `casmi-train-base` version. The Mac-trained components are marked separately.

| Component (used in) | enveda | npx | nph | pcl | npo | fold0 |
|---|---|---|---|---|---|---|
| E1 FPNet S0 (bank m7/m8/m9; PC slot 0) | LEAKS | LEAKS | LEAKS | LEAKS | LEAKS | LEAKS |
| E1 FPNet S1 (PC slot 1; m9 bank) | LEAKS | LEAKS | LEAKS | LEAKS | LEAKS | LEAKS |
| E1 FPNet H (m9 bank) | CLEAN\* | CLEAN\* | CLEAN\* | CLEAN\* | CLEAN\* | CLEAN; `val_H` subset LEAKS(sel) |
| E1 ranker v3 (all) | CLEAN | CLEAN | CLEAN | CLEAN | CLEAN | LEAKS |
| PubChem channel = S0+S1, no fitted calibration (all) | LEAKS | LEAKS | LEAKS | LEAKS | LEAKS | LEAKS |
| E2 nofp HGB on megayak rows (m7, m9) | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED | UNVERIFIED |
| E2 FPNets `fp_*_long` (m8) | LEAKS(sel) | LEAKS(sel) | LEAKS(sel) | LEAKS(sel) | LEAKS(sel) | LEAKS |
| E2 pv / nofp / PairTail on e2rows-long (m8) | CLEAN | CLEAN | CLEAN | CLEAN | CLEAN | LEAKS |
| OURS A4R LTR (all) | CLEAN (recipe LEAKS(sel)) | CLEAN (sel) | CLEAN (sel) | CLEAN (sel) | CLEAN (sel) | LEAKS |
| OURS A3 frag selector (all, Mac) | UNVERIFIED | CLEAN | CLEAN | CLEAN | CLEAN | LEAKS |
| OURS Morgan `fpnet_f0..f3` (all, Mac) | UNVERIFIED | CLEAN | CLEAN | CLEAN | CLEAN | LEAKS |
| ICEBERG / GLACIER MSG (all) | CLEAN\* | LEAKS | LEAKS | LEAKS | LEAKS | LEAKS (partial) |

## 4. What this means for the planned benchmark

- **A clean run of the m7, m8 or m9 lineup must:**
  - swap S0 and S1 for H, in the bank and in both PubChem slots (H twice, or H plus Vt\*);
  - swap megayak's nofp rows for our `sim_rank_rows_nofp_ours.npz`.
- **Then the benchmark must come from the five splits.** No other train structures stay outside E1 H, the E1 ranker, the e2rows rankers and A4R.
- **Remaining issues even after those swaps:**
  - the Engine 2 FPNet checkpoint selection on split structures, which affects both the full and the hold0 models;
  - the A4R recipe being chosen on the splits;
  - MSG memorisation, so filter by `msg_keys.parquet`;
  - the two enveda versions, so intersect them or verify they are identical.
- **A timsTOF, NP-heavy set clean of MSG barely exists inside the splits.**
  - npx is timsTOF but only about 53 molecules are outside MSG.
  - enveda is timsTOF but mostly synthetic (`glacier-ft-plan.md:143`).
  - nph, pcl and npo are Orbitrap/QTOF.
- **Getting about 400–500 such molecules would mean retraining with a new exclude list.** The models to retrain are S0, S1, H, the E1 sims and ranker, the pvfp models and rows, and A4R together with `fpnet_f*`. Every trainer already accepts an `--exclude-keys`-style list or a splits file.