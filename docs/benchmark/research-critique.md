**Go/no-go: NO-GO as specified, conditional GO for a smaller benchmark.**

- **As specified (no-go):** 400–500 timsTOF, NP-heavy, novel train structures unseen by every component cannot be built from the current models.
  - S0 and S1 saw all of train, and they run in every build.
  - Only the 5 splits are held out from the other trainers.
  - Only npx (250 structures) has real timsTOF NP spectra, and about 79% of npx is in MassSpecGym.
- **Conditional GO:** about 300 molecules drawn from the splits, after the builder changes listed in §3.

Embedded notebook sources I extracted: `/tmp/claude-1002/-home-ashot-Documents-casmi/1b8071dd-f254-45cf-bd13-0b8852457e3f/scratchpad/crit/` (`m7.py`, `m8.py`, `m9.py`, `ours_src.py`, `eng_casmi_engine.py`, `eng_runner_m7.py`, `pc_CORE.py`, `pc_RUNNER.py`, `pc_V17_PATCH.py`).

## 1. Contradictions between the reports, settled from code

- **C1. pvfp-long: "clean" (splits report) vs "LEAKS(sel)" (provenance report). Provenance is right.**
  - Training uses `~is_val`, but the validation set is `D.va = is_val`, which is the split structures (`src/casmi/pv_fpmodel.py:174`).
  - Validation draws from `D.va` (`:330`), and the checkpoint is saved only when that score improves (`:351`).
  - `is_val` is the split structures, matched by metric key or IK14 (`scripts/build_pv_fpdata.py:255,268`).
- **C2. Whether `--e1-bank H` works. It does not.**
  - The parser requires S0 first: `names[0] != "S0"` → error (`scripts/prepare_kaggle_e006.py:2730-2731`).
  - The cell template asserts `E1_OWN_BANK[0][0] == 'S0'` (`:1358`).
  - The single-model path in m7 cell 22 hard-codes `fpnet.ModelBank([_s0])` after a basename check on `fpnet_S0.pt` (crit/m7.py:575).
- **C3. Whether "H twice" can fill the PubChem slots. It cannot without a builder edit.**
  - The cell asserts two distinct sha256 values (`prepare_kaggle_e006.py:930`).
  - The file names are fixed to `S0/fpnet_S0.pt` and `S1/fpnet_S1.pt` (`:879`).
  - No second holdout model with that layout exists. The Vt\* models are `holdout_Vt*.pt`, trained for 1.25 h with `--allow-cut` (`artifacts/kaggle/casmi-e1fpnet-var/run.py:8`).
- **C4. Replacing megayak rows in m7/m9 with our nofp rows. Not possible today.**
  - `--e2-own-fp` together with `--e2-nofp` is a parse error (`prepare_kaggle_e006.py:2753-2754`).
  - Our `sim_rank_rows_nofp_ours.npz` only comes with `--e2-own-fp` (`:1513,1660`).
- **C5. npx share in MSG: "97%" (audit) vs "≈79%" (provenance). Both are correct; the denominators differ.**
  - 97% is the §14 ICE-evaluated subset (`docs/audit-2026-10-05.md:57`; `docs/audit-2026-10-05/verified_issues.md:147`).
  - I recomputed from the local `artifacts/kaggle/msgkeys_dataset/msg_spec_rows.parquet`: enveda-np-examples has 197 keys in MSG and 0 rows with `in_spec`. So about 53 npx structures are outside MSG, matching `docs/glacier-ft-plan.md:389`.
  - The splits report's out-of-MSG estimates (nph ≈125, npo ≈91, pcl ≈24) extrapolate from that same subset. They are UNVERIFIED.
- **C6. Shard size: "3×170" (inputs report) vs "keep about 400 per kernel" (replay report).**
  - ICE ranks molecules by ascending `lib_max` and stops at `ICE_BUDGET` (crit/m7.py:746), so per-run coverage depends on N.
  - Neither option matches the hidden run. Resolution: shard, set ICE uncapped, log per-molecule ICE time, and emulate the 5400 s cut offline at N≈400.
  - How ice_runner represents skipped molecules is UNVERIFIED (ahmedberatozer package, not read).
- **C7. Citation error in the inputs report.** "`pool.py:275-282`" does not exist; `src/casmi/e1/pool.py` is 59 lines. The claim itself survives: `src` is only loaded (`pool.py:26`) and is not among `FEATURES` (`src/casmi/e1/engine.py:73-86`).

## 2. Spot-checks of the most decision-relevant claims

1. **S0 and S1 leak (trained on all of train). SURVIVES.**
   - Presets have `holdout_folds=()` (`src/casmi/e1/train.py:70-71`).
   - The jobs have no `--exclude-keys` (`artifacts/kaggle/casmi-e1fpnet-hs0/run.py:8`; `artifacts/kaggle/casmi-e1fpnet-s1/run.py:8`).
   - In use: the m7 bank is S0 only (crit/m7.py:575); the PubChem slots are S0 and S1 (`prepare_kaggle_e006.py:878-879`).
   - A side effect: `rel = fz_top − best_pool_fz` is in raw f·z units (crit/m7.py:921). With S0/S1 the held-out truth inflates `best_pool_fz`, so the gate is biased too.
2. **H is CLEAN\* on the splits. SURVIVES, with a weaker guard than the other trainers.**
   - Exclusion is one match of split `metric_key` against `train_structs.key` (`train.py:354-358`, `traindata.py:62-71`). There is no IK14 fallback.
   - To settle the residual: read the H job log line from `train.py:358` (sids matched vs keys). `e1_run.json:n_split_holdout_keys` is only `len(hkeys)` (`scripts/prepare_kaggle_e1fpnet.py:268`), so it cannot settle this.
3. **E1 ranker v3 is CLEAN on the splits. SURVIVES.**
   - The query universe uses `ok = hold & ~split_hold & ~val & ~excl` (`src/casmi/e1/sim.py:254`), plus a v14 check of the truth key (`:312`).
   - Both batches pass `SPLITS` and use bank H (`casmi-e1sim-s0/run.py:10,36`; `casmi-e1sim2-s0/run.py:10,36`).
   - `e1rank3` uses exactly those 12 shards (`casmi-e1rank3/run.py:11`, `kernel-metadata.json`).
   - Bonus finding: m7 feeds S0 logits to a ranker trained on H features, so a swap to H makes E1 more consistent, but it is no longer the production E1.
4. **A4R is CLEAN on the splits. SURVIVES for its query populations.**
   - There is an assert per population (`scripts/ltr.py:65-76`). It runs at the `feat` stage, `build-train` (`scripts/prepare_kaggle_train.py:95-98`).
   - Residual: the CALIB weights and the recipe were chosen on the splits (`prepare_kaggle_train.py:55-60`; EXPERIMENTS §7). The fp\_\* features come from the Mac-trained `fpnet_f*`, so the two-enveda-versions issue applies.
5. **No input leaks library spectra except the live train. SURVIVES.**
   - Engine 2 uses `load_library(train_path)` (crit/eng_casmi_engine.py:470) on `COMP/train.parquet` (crit/m7.py:281).
   - OURS builds its row cache and analog index live (crit/ours_src.py:73,127; `src/casmi/library.py:99-130`) with `CASMI_DATA=COMP` (crit/m7.py:314).
   - E1 builds `work/` fresh with `build_spec_cache(COMP/train.parquet)` (crit/m7.py:554). The v2-pool symlinks hold no spectra (cell 21 file list).
   - ICE/GL and PubChem do not read train.
   - **But the trainers' row files carry spectra-derived features of held-out structures.** megayak's README (data in scratchpad `prov/megayak__casmi26-simulated-ranker-rows/README.md`) lists "enveda-np-examples 250", i.e. **all npx structures** are queries in `sim_rank_rows_nofp.npz`. The m7/m9 E2 ranker therefore LEAKS on npx. This was UNVERIFIED in the provenance report.
6. **PubChem never returns a held-out train structure. SURVIVES.**
   - Keys are filtered against `pool_keys = v2-pool keys` (crit/pc_CORE.py:77,137; crit/pc_V17_PATCH.py:77).
   - Our `lit.parquet` deliberately keeps train structures (`scripts/build_pubchem.py:132-134`).
   - The ahmedberatozer tier has 105.9M structures (`docs/compliance-2026-10-15.md:95`), so it probably contains train structures. That is UNVERIFIED; settle by looking up the pcl answers in the `pc_smiles` mass windows.

Also confirmed: PSEUDO symlinks the full train (`prepare_kaggle_e006.py:369-373`), and rank2 is appended after the dump (`:2954`), so pseudo MRRs are pre-rank2.

## 3. Missing for a go/no-go

**No builder support exists for any of these:**
- a filtered-train COMP swap;
- an E1 bank of H only;
- two distinct holdout PubChem models;
- `--e2-nofp` with our rows;
- class-3 / PubChem-only pool masking (E1 `drop_pid` exists in `engine.py:244-257` but production never passes it; plus PubChem `pool_keys`, `best_pool_fz`, the Engine 2 `POOL`, the OURS pool);
- a dump after rank2.

**Untrained model:** a second holdout E1 FPNet for PubChem slot 1. That is the S1 recipe plus `--holdout-folds 0 --exclude-keys @splits`, about 10.5 h on a T4.

**Calibration does not transfer.** REL_TH 600 and promotion `rel > 150` are raw S0+S1 f·z units. Stage-B gate constants tuned on an H-based benchmark do not transfer to production unless production also switches to H plus a second holdout model. Only rank-based constants (RRF ALPHA/KRR, window, rank2, β) transfer.

**UNVERIFIED counts and identities:**
- Per-split non-MSG counts: join the split `metric_key` with `msg_keys.parquet`, on both `key` and `ik14_msg`. The local file has 28,895 keys; 6,171 have MSG val/test spectra, which matters because ICEBERG msg_all and GLACIER may have seen different folds.
- Whether the Mac and Kaggle enveda splits are the same set. The Kaggle version has 1500 molecules and 4325 spectra (`scratchpad/tbase/casmi-train-base.log:29`).
- Whether `kartu72/casmi-pvfp-long` matches `artifacts/kaggle/pvfp_long/run.py`.

**Key-flavour mismatch for masking.**
- Engine 2 keys train structures by the raw `inchikey14` column (crit/eng_casmi_engine.py:159).
- E1 uses `score_key`, which can keep stereo.
- OURS lit uses `"PC:<ik14>"` (`src/casmi/features.py:466`).
- Class-3 masking must drop the metric v14 ∪ IK14 ∪ `score_key` variants in every engine, or apply a final metric-identity post-filter.
- The train filter must drop by metric key ∪ IK14, then assert none remain.

**Selection biases:**
- Benchmark structures are public-library structures, hence popular. The answer is first by popularity for 67% of np-examples (`docs/discussions-2026-10-15.md:115`). This pushes POOLPOP, POP_LAM and the OURS pmid weights toward "popular wins".
- nph/npo/pcl are sparse Orbitrap/QTOF spectra relabelled as timsTOF.
- The electron-mass correction of −0.000548 Da on positive m/z is applied to the hidden test but probably not to np-examples (UNVERIFIED).

## 4. Recommended design

1. **Source:** the 5 splits only. Drop any structure in MSG (`key` ∪ `ik14_msg`) from classes 2 and 3; MSG is allowed in class 1. Keep enveda only if the Mac and Kaggle versions intersect, and give it weight 0.
2. **Composition, about 300 molecules (not 400–500):**
   - class 1 ≈ 60 npx_a: real timsTOF queries, all np-examples rows of the structure removed, public rows kept;
   - class 2 ≈ 170 nph/npo outside MSG: all train rows removed, COCONUT copies kept;
   - PubChem-only ≈ 30 pcl (plus non-COCONUT npx outside MSG): masked from v2-pool, the Engine 2 pool and `pool_keys`; kept in the tier and lit;
   - class 3 ≈ 40: masked in every pool.
3. **Queries:** npx uses all np-examples rows with the electron correction. nph/npo/pcl use their split queries with `instrument_type='timsTOF'`. Record the true instrument, pmid stratum and class in `answers.csv`.
4. **Train filter:** one filtered parquet removing every benchmark structure by metric key ∪ IK14 (built from casmi-static `structures.parquet`), keeping row groups, with a zero-remaining assert. It goes into a `PSEUDO_COMP_NEW`-style COMP swap.
5. **Model swaps:**
   - E1 bank S0 → H (consistent with the ranker v3 features);
   - PubChem slots → H plus a new holdout S1-recipe model (cheaper fallback: H + Vt4b2, with the bias labelled);
   - m7/m9 Engine 2 rows → `casmi-e2rows-long` `sim_rank_rows_nofp_ours.npz`;
   - m8 Engine 2 stays as it is.
6. **Kept as is, with bias stated:** A4R, A3 and `fpnet_f*` (recipe chosen on the splits); pvfp-long (checkpoint chosen on the splits, optimistic for m8); split structures used as negatives by every trainer (weak); ICE/GL (class 1 may be memorised).
7. **Bias check before tuning:** run m7 vs m7-H on the existing MassBank pseudo-test to measure the size of the S0→H shift.
8. **Dump:** add `eng_keys`, `base_keys`, `pc_raw`, `ours_conf`, per-molecule ICE/GL time, and a post-rank2 dump. Key the SMILES offline (about 35 min locally).
9. **Runtime:** 2 shards of about 150 molecules, run in parallel on 2 GPU sessions. Each takes about 4–5 h:
   - Engine 2 ≈1.3k s, OURS ≈0.4k s, PubChem ≈1.7k s, E1 ≈1.4k s;
   - ICE uncapped ≈6k s at about 40 s/mol, GLACIER ≈0.5k s;
   - final pass ≈2.8k s at 18.5 s/mol.
   The figures come from the m6-pseudo log (`scratchpad/m6p_live.log:72,102,198,206`).
10. **Gate before Optuna:** replay the known LB effects (OURS in every row, c5: −0.016; gap-only, c3: +0.007; rank2 + rel150: +0.007). Stop if the sign for OURS-in-every-row is wrong. Tune only rank-based constants, freeze branches with fewer than 30 molecules, and use nested split-half CV.

**Top 3 risks:**
1. Domain mismatch: only about 60 molecules are real timsTOF NP. Popular library structures and sparse Orbitrap spectra bias the tuning toward popularity and library evidence.
2. An incomplete swap: any S0, S1 or megayak component left in place inflates E1, PubChem or Engine 2 on the benchmark, and Optuna will overweight it. The PubChem gate units also do not transfer.
3. Small N and branch sparsity: the SE of MRR is about 0.02, and ICE coverage emulation may not match the hidden run.