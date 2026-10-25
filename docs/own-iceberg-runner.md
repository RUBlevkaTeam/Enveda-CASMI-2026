<!-- ГРЯЗНЫЙ документ WP11 (содержит сведения из обёртки ahmed). Чистой стороне (агентам, пишущим src/casmi/icr) ЧИТАТЬ НЕЛЬЗЯ. Чистая сторона читает только docs/icr-spec.md и docs/icr-design.md. -->
# WP11: рабочие отчёты грязной стороны (25.10)

Итоговый дизайн — docs/icr-design.md; спецификация — docs/icr-spec.md. Здесь — отчёты задач B, C, D дизайн-воркфлоу (для истории и ревью).


---

## Отчёт C: интеграция в ноутбук и эталоны (taskC)

# Task C: integration map and run plan for `--own-ice` (WP11, ICEBERG)

Everything here was read-only. I made no repo edits, no Kaggle pushes and no downloads. To see the cells I dumped `casmi26-e006-c16h.ipynb` into scratchpad files. `cN:L` below means cell index N (0-based, same numbering as the task), line L inside that cell. `B:L` means `scripts/prepare_kaggle_e006.py`.

## 0. Key findings

1. **The cleanest change rebinds names and touches no call sites.** Mirror OWN-GL: replace only the three lines that bind `ICE_PKG` and `ice_fuse` (c25:59-61). Point `ICE_PKG/wheels` at our wheel directory. Every later use then resolves to our code automatically, with no edits: ICE, GL, N1, `build_ice_input(covered_only=False)`, `rerank` and the `--gl-covered-only` patch anchor `GLC_ICE_OLD` (B:2185).
   - The one extra mandatory edit is c8:74-75. That line looks up `casmi26-iceberg` outside any `try`, so without the patch the notebook fails in setup once the dataset is detached.
2. **c16h still depends on `casmi26-iceberg` for GLACIER and N1, not only for ICE.** The site that GL and N1 use is built from its wheels (c25:104, 146, 1060; `prepare_kaggle_glr.py:47`). There is also a fallback in `glr/api.py:46` (`KAGGLE_WHEELS='/kaggle/input/**/casmi26-iceberg/**/wheels'`). Having our own wheels closes this dependency for GL and N1 as well.
3. **ahmed's `src/ms_pred` is the official 708148c2 code with CRLF line endings.** All 21 files I could compare locally are byte-identical after converting LF to CRLF. Only `ms_pred/LICENSE` was not compared (I have no local copy). The vendor is missing 4 official files: `iceberg/{gen_model,inten_model,joint_model}.py` and `magma/run_magma.py`. The rest are already in `src/casmi/glft/vendor`. `predict_smis.py` is not needed (ahmed doesn't ship it).
4. **ICE scores depend on what else is in the batch.**
   - For the same molecule, identical spectra and the same SMILES, scores differ between references (different candidate sets) in 1073 of 3702 pairs, with max |Δ| = 7.8e-6.
   - Batching runs across molecules (log: "chunk: 11 mols 1507 jobs").
   - So bit-exact output requires reproducing job order, batch packing and chunks exactly.
   - With an identical `ice_in`, `ice_out` is deterministic across sessions.
5. **The commit references cover only a narrow path.** Only `[M+H]+`, eV units, no budget stop, `covered_only=True`. `ice_fuse.rerank` never fires with real ICE scores on a commit run:
   - `BASE_ICE=False` (c25:9).
   - `CELL19_ICE=False` (c29:2) passes `{}`.
   - `fallback_rows=0`, and there is no `pc_changed` in `ice_stats`.
   - So `rerank`, `[M+Na]+`, NCE and budget stops need extra references (§3.4) or a differential test, plus an LB A/A.

## 1. Touch-point map and what `--own-ice` changes

### 1a. Notebook c16h

| Where | What it does now | `--own-ice` action |
|---|---|---|
| c0:23-24, 51-56 (markdown credits) | "ICEBERG inference package `casmi26-iceberg` … licence not stated"; checkpoints "presented by ahmedberatozer … being verified" | `OWN_ICE_ATTR` substitution (like `OWN_GL_ATTR`, B:3859-3869): own runner (MIT, clean room), checkpoint = our export (`casmi-iceberg-ckpt`), wheels from PyPI with their licences. Optionally update the N1 / pc465 licence texts at the same time (EXPERIMENTS §37 deferred this "to the version with our own runner"). Text only, no effect on outputs. |
| c8:13 | `ICE_BUDGET 5400`, `ICE_PC` (anchor `BENCH_ICE_AT`, B:2596) | Leave alone |
| c8:57-72 `simulator_rdkit_wheel(pkg)` | Picks `pkg/wheels/rdkit-2025.3.6-*.whl*`, otherwise `/kaggle/input/**/rdkit-2025.3.6-*.whl` | No change: works with our directory |
| **c8:74-75** | `_simulator_pkg = dirname(find('casmi26-iceberg/**/ice_runner.py'))` + print; **outside `try`** | **Mandatory patch** `OWN_ICE_C8_OLD/NEW`: find our wheels manifest, sha-check the manifest and every wheel, `_simulator_pkg` = the directory containing `wheels/` |
| c11:16 | `ICE_BUDGET = 300` on commit | Leave alone. Our runner must fit in 300 s; ahmed's takes 67-99 s |
| c13:10, c14:14 (+27 / 56) | `FIND_NAMES` include `ice_runner.py`, `MANIFEST.json`; `.whl` clash guards for the E2 outputs | Leave alone. Our datasets must not contain `ice_runner.py`, `fuse.py`, `MANIFEST.json`, `gl_runner.py` (same list as `FORBIDDEN` in `prepare_kaggle_glr.py:58`). The facade is copied to `/tmp/…/ice_runner.py` at run time |
| c16:2 `OURS_SRC` (embedded lines 14, 181-219) | Dead `ICE=False` branch with `find('ice_runner.py')` and `import fuse` inside a string literal | Leave alone; the AST check skips string literals, same as `check_own_gl` |
| c25:26-52 `_claw_preseed_site` | Marker = basenames of `pkg/wheels/*.whl(.ice)` | No change if `ICE_PKG/wheels` points to ours. If the basenames stay identical (with `.ice`), the `.ice_site_ok` marker is byte-identical to c16h |
| **c25:59-61** (inside the ICE `try` 58-113) | `ICE_PKG = dirname(find('casmi26-iceberg/**/ice_runner.py'))`; `sys.path.append(ICE_PKG)`; `import fuse as ice_fuse` | **`OWN_ICE_OLD` → `OWN_ICE_NEW`**, mirroring B:3819-3847. Steps: sha of our manifest + all files; `ICE_PKG='/tmp/icr_pkg'`; facade → `ice_runner.py`; symlinks for code, `ckpt/gen.pt` and `ckpt/inten.pt` (from `casmi-iceberg-ckpt`) and `wheels/`; load our fuse via `spec_from_file_location` as `icr_fuse` and register it in `sys.modules`; `ICER_INFO`. Line 62 (`del V, E, bank …`) stays as is |
| c25:65, 82, 99 `ice_fuse.ice_candidates` | Candidates (65 is dead with `BASE_ICE=False`; 82 is the `ICE_UNION` path; 99 is the `ICE_PC` path) | No change (name rebinding) |
| c25:102-103 `build_ice_input(te, cands)` (`covered_only=True`) | Produces `ice_in` | No change. Witness: `ice_in.json` bytes |
| c25:104-109 | preseed; `run_ice(ICE_PKG, items, workdir, device='cuda', budget_s, site='/kaggle/working/ice_site', extra_args=['--any-rdkit'])`; print meta | No change. Our `run_ice` must dump `ice_in.json` with the same bytes (`json.dump` defaults, spectrum key order `mz, it, prec, adduct, mode, instrument, ce_ev, ce_orig, ce_units`) and call `<pkg>/ice_runner.py pkg fin fout --device --budget --site [--any-rdkit]`, timeout = budget + grace |
| c25:142-144 `gl_items` | Filter of the ICE items to `[M+H]+` | No change. Verified on all 6 references: `gl_in == f(ice_in)` |
| c25:145-146 `run_gl(..., site=ice_site, wheels=join(ICE_PKG,'wheels'))` | GL takes its wheels from ICE_PKG | No change (resolves to ours) |
| c25:180 `N1_SITE=ice_site`; c25:1059-1060 `--wheels join(ICE_PKG,'wheels')` | N1 driver (embedded `glb_driver` calls `setup_env` with `any_rdkit=False`, embedded line 904) | No change; it needs RDKit 2025.03 from our site |
| c25:1221, 1230-1231, 1241-1242 `build_ice_input(..., covered_only=False)` | N1 on the real te, the synthetic `n1x`, and the arm-B guard | No change. Witness: `n1_in.json` bytes |
| c25:1411 `gl_fuse.rerank_multi` | glr (already ours) | No change |
| c25:1423 / 1435 `ice_fuse.rerank` | 1423 dead (`BASE_ICE`); 1435 = PubChem list where `lib_max < LIB_TAU`. Hidden test only | No change. Check with a differential test (§4) |
| c27:157-168 | Reads `ice_out.json.meta.json` `n_mols_scored`; `run_manifest` (anchor `PC_OURS_MANIFEST_AT` B:1143) | Add `OWN_ICE_MANIFEST_ADD`: `ice_runner=(dict(ICER_INFO, loads=ice_fuse.loads_audit(ICE_PKG)) …)`, appended after the same anchor after `OWN_GL_MANIFEST_ADD` |
| c29:37-43 | `ice_fuse.rerank(..., {} because CELL19_ICE=False)` | No change |
| c32:13-18 | assert ICE meta `status=='ok'` | Meta contract (below) |
| c33:36-40 | ICE only as an `ICE_SCORES` gate | No change |
| c34:29-38 | Commit asserts on ICE meta: `status ok`, `device` starts with `cuda`, `rdkit=='2025.03.6'`, no `errors`, `n_pred_fail==0`, `n_feat_fail==0`, `n_mols_scored>0` if `covered>0` | These are the required meta fields |
| c36:66-67, 115-128 `scope["ice_fuse"].rerank` (ICE fallback) | Hidden test only (`[M+Na]+` without `[M+H]+`) | No change. `GLC_ICE_OLD` keeps working |

### 1b. Builder (`B`), mirroring OWN-GL

| B:L | Today | `--own-ice` |
|---|---|---|
| 3809-3870 (OWN_GL_*), 3875 `glr_release`, 3886 `patch_own_gl`, 3901 `check_own_gl` | Pattern to copy | New `ICR_RELEASE` (`scripts/icr_release.json`: `manifest_sha256`, `facade_sha256`, `wheels_manifest_sha256`), `OWN_ICE_CKPT_KERNEL="casmi-iceberg-ckpt"`, `OWN_ICE_CKPT_GLOBS` (`casmi-iceberg-ckpt/**/ckpt/{gen,inten}.pt`), `OWN_ICE_DROP=["ahmedberatozer/casmi26-iceberg"]`, `OWN_ICE_OLD/NEW`, `OWN_ICE_C8_OLD/NEW`, `OWN_ICE_MANIFEST_ADD`, `OWN_ICE_ATTR/NOTE`, `icr_release()`, `patch_own_ice()` |
| `check_own_ice` (new) | — | AST on code only: no `import fuse`; no `sys.path.append/insert(ICE_PKG)`; no `find/glob` literal containing `casmi26-iceberg`; `ice_fuse` assigned exactly once (in OWN-ICE); each checkpoint glob and the wheels-manifest glob appear exactly once. Metadata: `casmi26-iceberg` absent from `dataset_sources` |
| 4483 `--own-gl` | Flag | `--own-ice` requires `--own-gl` (otherwise GL keeps ahmed's wrapper) |
| 4901-4902 | Order: `patch_n1` → `patch_own_gl` | Then `patch_own_ice` |
| 5036-5037 | Attribution | + `OWN_ICE_ATTR` |
| 5056-5059 | datasets: + `casmi-glr`, − `casmi26-glacier` | + `{user}/casmi-icr` (code), − `casmi26-iceberg` |
| 5081-5082 | kernels: + `casmi-glacier-ckpt` | + `casmi-iceberg-ckpt`, + `casmi-sim-wheels` (if the wheels are a kernel output) |
| 5100-5103 | `check_own_gl` | + `check_own_ice` |
| 1004-1020 `CLEAN_ALLOWED` | `casmi26-iceberg` SIM-1, `casmi-glr` | + `{user}/casmi-icr` (only matters for `--clean`; the m-line is frozen) |
| 546 (pseudo dump) | `inspect.getsource(ice_fuse)`, exec'd offline in an empty module | Our ICE fuse must be a single stdlib-only file with no relative imports, same as glr fuse §1.9 |
| 185, 2274-2275, 2551-2556 | Texts ("casmi26-iceberg already attached") | Text edits only |
| Tests | `tests/test_prepare_e006.py:5647` `E006_LINE c16h`; 6101 `test_own_gl_diff_vs_c16`; 6138 `check_own_gl` AST | `E006_LINE["c16i"] = C12A + N1 + ["--pc-cand-gate", "--own-gl", "--own-ice"]`. `test_own_ice_diff_vs_c16h`: only cells {0, 8, 25, 27} change, plus the metadata diff. `test_check_own_ice_ast`. A release-snapshot test like `test_prepare_glr.py:58` |

## 2. Shipping

**Code: a separate dataset `kratosyan/casmi-icr` (MIT) for now, not an extension of `casmi-glr`.**
- Source goes in `src/casmi/icr/`, importing `casmi.glr` helpers read-only (`api.install_site` / `setup_env`, `kernels`, `peaks`, `conds` for NCE). At build time those helpers are copied into the dataset so it is self-contained.
- The ICEBERG-specific replacements (full DGL graph ops: `batch`, `node_subgraph`, `reorder_graph`, `sum_nodes`, GatedGraphConv, `copy_u`/`sum`; `torch_scatter`) go in new modules. `glr/msp.py` stays untouched.
- Vendor: add the 4 official files verbatim and extend the sha256 table in NOTICE.md.
- Why not extend `casmi-glr`:
  - Adding files to `src/casmi/glr` breaks `tests/test_prepare_glr.py:58` until a v3 release.
  - The GL manifest pin in c25:121 would change, making c16h impossible to rebuild byte-for-byte (as already happened to c16g).
  - The GL path would need re-proving.
  - With a separate dataset, c16i differs from c16h only in the ICE path.
- Merge into one `casmi-sim` later, at the next forced GL release.

**Wheels: do not keep reading `casmi26-iceberg`.** Doing so leaves an attached dataset with unlicensed code (R10-style), and today GL and N1 depend on it as well.
- **Recommended route:** a CPU kernel `kratosyan/casmi-sim-wheels` with internet, like `casmi-glacier-ckpt`. It downloads the exact PyPI files, checks sha256 against the pins below and against the PyPI digests, and writes `wheels/<same name>.whl.ice` plus `simwheels_manifest.json` and NOTICE.
- Attach it through `kernel_sources`. This avoids writing 38 MB to the nearly full local disk.
- Keeping the same names, including the `.ice` suffix, gives an identical site and marker. The suffix also hides the files from `rdkit-*.whl` globs (c8:32, `OURS_SRC`).
- Do not add rdkit 2025.3.6 to `kratosyan/rdkit-wheel`: `OURS_SRC` installs `glob(rdkit-*.whl)[0]` from it.

| File (pin = sha256 in ahmed's MANIFEST) | Bytes | Licence |
|---|---|---|
| `rdkit-2025.3.6-cp312-cp312-manylinux_2_28_x86_64.whl` `ed5565d4…7f856` | 36,119,142 | BSD-3-Clause (check bundled `rdkit.libs` notices) |
| `pytorch_lightning-2.6.6-py3-none-any.whl` `71f95c7b…2f167` | 853,045 | Apache-2.0 |
| `torchmetrics-1.9.0-py3-none-any.whl` `bfdcbff3…9ca1` | 983,384 | Apache-2.0 |
| `lightning_utilities-0.15.3-py3-none-any.whl` `6c55f1be…c5f91` | 31,906 | Apache-2.0 |
| `einops-0.8.2-py3-none-any.whl` `54058201…f08193` | 65,638 | MIT |

- If a PyPI digest differs from ahmed's pin, his wheel is not the original; record that and expect a different site.
- glr already replaces PL; einops and torchmetrics are not imported by the vendor. If the ICE runner also uses its own replacements, only rdkit is needed. Dropping the other 4 wheels changes the site, so it would need a separate A/A later. Ship all 5 for c16i.

**Needs your approval:**
1. Downloading the 5 wheels from PyPI (≈38.05 MB, list above), either through the kernel or locally.
2. Running ahmed's `fuse.py` from the attached `casmi26-iceberg` in a CPU Kaggle kernel for the differential test (§4). Every c-line commit already runs it, but the glr replay deliberately did not.

Private pushes and compliant submissions are pre-authorised (memory, 25.10). Your message "ок, оба скачивания разрешаю" doesn't say which two downloads it covers. My task text said "no downloads", so I downloaded nothing — please confirm whether it covers the wheels.

## 3. Parity references

### 3.1 Distinct pairs (sha256; all 12 references were available locally, m11-m14 included)

| Class | References (byte-identical) | `ice_in` sha256 | `ice_out` sha256 | Molecules / candidates / scored / None | `n_pred` |
|---|---|---|---|---|---|
| A | c12, c16, c16g, c16h, c17 | `7821a295…2b3bb1` | `8120233f…b83324` | 12 / 766 / 748 / 18 | 1507 |
| B | c13 | `e5203e96…beb9a2` | `ce7c4707…497930` | 12 / 765 / 747 / 18 | 1505 |
| C | c14, c15 | `f96e1075…a38519e` | `77f87342…1b30ce` | 12 / 771 / 753 / 18 | 1519 |
| D | m11 | `ff60a06e…4e824300` | `f16ebf92…a2db57` | 12 / 771 / 753 / 18 | 1518 |
| E | m12, m13 | `7950770c…770cbad` | `90de510c…427bac0` | 12 / 794 / 776 / 18 | 1569 |
| F | m14 | `a1aafd90…c174e5e8` | `e503463b…174e5e8`¹ | 12 / 796 / 778 / 18 | 1573 |

¹ Full value: `e503463bb7b2765ea35b8d8067e864eab69b61ab4741f510a96d50aeb26a2f77`.

- Total: 6 distinct pairs, 4555 scored values and 108 None (961 unique (molecule, SMILES) pairs across all references).
- Every reference has the same 12 molecules and the same 28 spectra per molecule: all `[M+H]+`, positive, timsTOF, eV.
  - CE: 11 at [40], 8 at [60], 3 at [20], and 6 summed [20,40,60] (`ce_orig '20,40,60'`).
  - `m_06e13d` has `spectra=[]` after the `covered_only` filter, so it is uncovered and all 18 of its candidates are None.
- Meta in every reference: `status ok`, `n_mols_covered`/`scored` 11, `errors []`, `n_pred_fail 0`, `n_bad_smiles 0`, rdkit 2025.03.6, torch 2.10.0+cu128.
  - Speed: 39.5-42.1 pred/s, `t_load` 24-55 s, 67-99 s in total, `max_mem` 3.8-3.9 GB.
  - Log: stubbed `['pygmtools']`, and "ms_pred tautomer mode v2 cache /tmp/ice_ms_pred_cache" (the warm-cache case should go into the spec and the repeat test).
- **Determinism:** with the same `ice_in`, `ice_out` is byte-identical across 5 sessions (A), 2 (C) and 2 (E). Only meta differs (timings).
- **Batch dependence:** see finding 4 (up to 7.8e-6 for the same spectra and SMILES when candidate sets differ).

### 3.2 `covered_only=False` witnesses (`n1_in.json`)

| | c16 ≡ c16g ≡ c16h ≡ c17 | c13 | c15 | m13 |
|---|---|---|---|---|
| sha256 | `81308f3d…28df6f8` | `379a0145…6739702` | `442d980c…0609a04` | `f23288de…c293d743` |

Each holds 11 synthetic `n1x:` molecules and 39 proxies (`NH4p` 28, `WLp` 11). On the commit there are no real N1 molecules (blind 1, with NH4/WL 0).

### 3.3 Coverage matrix

| Path | Covered by commit references? |
|---|---|
| `covered_only=True` / filtering an uncovered molecule | yes (`ice_in`, `m_06e13d`) |
| `covered_only=False` | only via `n1_in` (synthetic `[M+NH4]+` / `[M-H2O+H]+` built from `[M+H]+`); the runner never receives uncovered spectra |
| Summed CE | yes (6/ref) |
| NCE | **no** (eV only) |
| Multiple adducts / `[M+Na]+` | **no** |
| Budget stop | **no** (commit budget 300 s, 75 s used) |
| Bad SMILES / `pred_fail` | **no** |
| `rerank` with real ICE scores | **no** |
| Multiple chunks | **no** (1 chunk) |

### 3.4 Additional references (on Kaggle; attach to the replay as `kernel_sources`, no local download needed)

| Kernel | What it adds |
|---|---|
| `kratosyan/casmi26-bench-m7h` | 300 molecules, test-like adducts including `[M+Na]+`, `IS_RERUN` with a scaled budget; the 22.10 gate counted 20 `ice` branches; ~3046 s of ICE |
| `kratosyan/casmi26-e006-pseudo`, `casmi26-clean-m{3,4,5,6}-pseudo`, `casmi26-clean-min1-pseudo` | MassBank: 141 molecules / 509 spectra, NCE units, a mix of adducts |

Not verified:
- whether `ice_work/` is present in their outputs;
- whether the `casmi26-iceberg` version used then is the current one (`ice_runner.py` `dc0d5d1e…`).

The replay must record both before using these references.

## 4. Validation plan and GPU cost

**Local (CPU):**
- unit tests of the fuse functions (`build_ice_input` both modes, malformed / NaN / missing columns, key order, `json.dump` bytes; `ice_candidates`; `rerank` incl. ties, None/NaN/str, `min_covered`, `top_n`);
- runner fake mode: `out.json` all-null first, chunk checkpoints, `budget` status, meta fields from c34:34-38;
- vendor verbatim test for the 4 files;
- n-gram audit against `ice_runner.py`, `fuse.py`, `shim/**` (PASS = no shared runs of 40 or more tokens beyond interface declarations);
- behavioural review;
- builder tests (§1b).
- Hypothesis to confirm in the spec: ICE `rerank` equals `glr.fuse.rerank_multi(..., [ice], [lam])`. Our repo already claims the z arithmetic is the same (B:2101-2107).

**Differential test (CPU Kaggle kernel, optional, needs your OK):** on 10^5 random cases, ahmed's `fuse.py` from the attached dataset against ours for `build_ice_input`, `ice_candidates`, `rerank` and the `ice_in` dump. The clean side receives only the counterexamples.

**Replay `kratosyan/casmi-icr-replay`** (T4, `GOOD_IMAGE`, no internet; mirrors `prepare_kaggle_glr.py replay`):

| Stage | What | Gate |
|---|---|---|
| S0 | Inventory: sha of the references; whether `ice_work` exists in the bench/pseudo outputs | — |
| S1 | Our `run_ice` on the `ice_in` of 6 references (c16, c13, c14, m11, m12, m14) | Re-dumped `ice_in` byte-identical; `ice_out` byte-identical 6/6 (4555 + 108 None); meta keys `status, n_mols, n_mols_covered, n_mols_scored, n_cands, n_scored, n_pred, n_pred_fail, n_bad_smiles, errors, rdkit, device` equal |
| S2 (CPU) | `te12` = sorted ids[:12] from the competition `test.parquet`; `cands` recovered from each reference's `ice_in` | Our `build_ice_input` → `ice_in` 6/6; `gl_items` → `gl_in` 6/6; N1 code from c16h (sha-pinned; `n1_synthetic_te`, `n1_select`, `glb_core`) with our `covered_only=False` → `n1_in` 4/4 |
| S3 | Repeat c16 in a new process (warm cache); `--bs` diagnostics | exact |
| S4 | GL regression: glr on c16 `gl_in` + N1 driver with **our** site | `gl_out` / `n1_out` exact (proves the wheels change is neutral) |
| S5 (opt.) | pseudo + bench references | exact if the runner version matched; otherwise a report |
| S6 | Budget contract on a large synthetic input with a small `--budget` | Structure only (timing makes values non-exact) |
| Speed | pred/s | ≥ 0.9 × 41; on bench, time ≤ 1.1 × 3046 s. Hidden-test budget is 5400 s, and m10a has already missed it on a slow machine |

**A/A commit c16i** (= c16h + `--own-ice`), expected byte-identical to c16h:

| File | Expected sha256 |
|---|---|
| `ice_in` | `7821a295…` |
| `ice_out` | `8120233f…` |
| `gl_in` | `cc0d37dc…` |
| `gl_out` | `d0d5d6a5…` |
| `n1_in` | `81308f3d…` |
| `n1_out` | `2c9f6d5d…` |
| `eng_lists` | `59a6b5ed…` |
| `experiment_audit_factorial` | `665aa777…` (control `c3a8e2df…`, final `64e657bd…`) |

- Expected log lines: "Simulator RDKit wheel: <ours>", the `.ice_site_ok` marker equal, "CLAW STAGE SCORED | ice=11 gl=11", N1A verdict OK, "matches … True".
- `casmi26-iceberg` must not be attached.

**LB A/A (recommended, 1 submission):** expect exactly 0.443 (c16 and c17 scored 0.443). Any Δ ≠ 0 means an integration error. This is the only end-to-end check of the fallback, PubChem-rerank, `[M+Na]+` and budget paths on the hidden test.

**GPU budget (30 T4-h/week, at most 2 sessions at once):**

| Item | T4-h |
|---|---|
| Replay core S0-S4, S6 | ~0.6 |
| + pseudo | ~0.4 |
| + bench | ~0.9 |
| × 2-3 iterations | 2-5 total |
| c16i commit | 0.35-0.5 |
| LB rerun (if it counts against quota) | 1.5-3 |
| **Total** | **≈ 3-8** |

The wheels, ICE-checkpoint and differential kernels are CPU only. Do not run the replay and c16i at the same time; c16i goes only after the replay passes.

## 5. Ordered run plan

1. Prerequisites:
   - the ICE checkpoint export (`casmi-iceberg-ckpt`, PASS, sha pins);
   - Task A spec (dirty side) covering batching/chunk order, `[M+Na]+`, NCE, `/tmp/ice_ms_pred_cache`, the meta and `out.json` contract, and the `rerank` equivalence;
   - Task B implementation in `src/casmi/icr` + vendor 4 files (CPU).
2. Local tests, n-gram audit, behavioural review.
3. With approval: the `casmi-sim-wheels` CPU kernel (sha = pins = PyPI).
4. `prepare_kaggle_icr.py dataset --release` → private `casmi-icr` + `scripts/icr_release.json`.
5. Optional, with your OK: the CPU differential kernel for fuse.
6. Replay S0-S4, S6 (+S5) until PASS.
7. Builder `--own-ice` + tests; build c16i; `check_own_ice`; diff against c16h = cells {0, 8, 25, 27} + metadata.
8. Commit c16i: A/A against the c16h hashes above.
9. LB A/A (expect 0.443).
10. Then move the line over: `--own-ice` into c17 / final A. Merge `casmi-icr` + `casmi-glr` into `casmi-sim` and drop the PL/torchmetrics/lightning_utilities/einops wheels, each only with a separate A/A.

Working files are in `/tmp/claude-1002/-home-ashot-Documents-casmi/1b8071dd-f254-45cf-bd13-0b8852457e3f/scratchpad/taskc_ice/`:
- per-cell source dumps: `cells/c00.py` … `cells/c37.py`
- reference hash/stats script: `tools/refstats.py`
- kernel-log line extractor: `tools/logtxt.py`


---

## Отчёт B: разрыв с glr/msp (taskB)

**DIRTY-SIDE DOCUMENT.** This analysis compares our code against the behaviour of ahmed's wrapper, so it must not be given to the clean-side implementers. None of his code is copied below; his behaviour is described in prose, with line references for review only.

Path abbreviations used throughout:
- REPO = /home/ashot/Documents/casmi/Enveda-CASMI-2026
- OFF = /tmp/claude-1002/-home-ashot-Documents-casmi/1b8071dd-f254-45cf-bd13-0b8852457e3f/scratchpad/ice/mspred_708148c2/src/ms_pred
- VEN = REPO/src/casmi/glft/vendor/ms_pred
- AH = /tmp/claude-1002/-home-ashot-Documents-casmi/1b8071dd-f254-45cf-bd13-0b8852457e3f/scratchpad/ice/ahmed_iceberg
- Reference outputs: /tmp/claude-1002/-home-ashot-Documents-casmi/1b8071dd-f254-45cf-bd13-0b8852457e3f/scratchpad/<run>_out

## 0. Facts that set the scope

- **What the notebook uses from the wrapper.** c16h cell 25 adds the casmi26-iceberg folder to `sys.path` and imports ahmed's `fuse.py` (25:58-60). It then calls:
  - `ice_candidates` (25:64, 81, 98) and `build_ice_input` (25:101; also 25:1220, 1229, 1240 with `covered_only=False` for the N1 path);
  - `run_ice(..., extra_args=['--any-rdkit'])` (25:104-105), with no `--bs`, so the batch size is 96;
  - `rerank` (25:1422, 1434; 29:39; 36:117 via `scope["ice_fuse"]`).
- **ICE input is shared.** GLACIER takes its `gl_items` from the same ICE `items`, and reads its wheels from `ICE_PKG/wheels` (25:141-145). So `build_ice_input` determines `gl_in.json` and `n1_in.json` as well as `ice_in.json`.
- **Other casmi26-iceberg dependencies.** Cell 8:73 finds the wheel folder by looking for `casmi26-iceberg/**/ice_runner.py`. The cell 25 helper `_claw_preseed_site` writes the site marker from the wrapper's wheel list.
- **The whole ICE meta is copied** into `candidate_audit.json` and `e004_verification.json` under `/stages/ice`. Its key order is: status, n_mols, n_mols_scored, n_mols_covered, n_cands, n_scored, errors, rdkit, torch, device, t_load, n_pred, n_pred_fail, t_pred, n_bad_smiles, pred_per_s, max_mem_gb, seconds, log_tail. GL's meta has different keys (`model`, `n_feat_fail`, `bs_final`, provenance keys).
- **References are deterministic, and there are 6 distinct input→output pairs:**

  | runs | ice_in (sha prefix) | ice_out (sha prefix) |
  |---|---|---|
  | c12 = c16 = c16g = c16h = c17 | 7821a295 | 8120233f |
  | c13 | e5203e96 | ce7c4707 |
  | c14 = c15 | f96e1075 | 77f87342 |
  | m11 | ff60a06e | f16ebf92 |
  | m12 = m13 | 7950770c | 90de510c |
  | m14 | a1aafd90 | e503463b |

- **What the references cover:** 12 molecules and 28 spectra, all `[M+H]+`, timsTOF (so instrument token QTOF), positive mode, eV CE. That means about 1.5k jobs in one chunk, no OOM, no budget stop, SMILES of at most 86 characters (only the `bs` and `bs//2` size tiers), and 18 nulls (one uncovered molecule).
- **What the references do not cover:** `[M+Na]+`, NCE, the summed-CE path (NaN bucket), the `/4` and `/8` size tiers, multi-chunk runs, OOM. These can only be checked by unit tests written from the spec.
- **ahmed's `src/ms_pred` is official 708148c2 with CRLF line endings.** His sizes equal ours plus one byte per line: gen_model 34130+734=34864, inten_model 33766+835=34601, joint_model 7769+199=7968, run_magma 22485+598=23083 (AH/MANIFEST.json).

## 1. Reuse and gap: glr package versus an ICE runner

| glr part (file:line) | ICE verdict | Why |
|---|---|---|
| `write_json` api.py:87-101 | Reuse unchanged | Same atomic replace with `allow_nan=False` (AH/ice_runner.py:41-45) |
| `Log` api.py:69-84 | Reuse; prefix is hardcoded at :80 | Log text is free (glr-spec §8) |
| `sha256_file`, `cpu_model`, `_numba_version`, `_provenance` api.py:104, 231-254, 381-394 | Reuse | Provenance keys go at the end of meta (as accepted for GL in F15) |
| Wheel discovery and `install_site` api.py:113-179 | Reuse, with care | ahmed looks only in `<pkg>/wheels` (AH:60-86). The marker must equal the basenames of the casmi26-iceberg wheel list, which `_claw_preseed_site` writes. Any mismatch reruns pip, and pip fails on the cp-mismatched rdkit wheel. glr's search order (ending with the `KAGGLE_WHEELS` glob) gives the same list while casmi26-iceberg is mounted |
| `_unload` / `setup_env` api.py:188-220 | Reuse the pattern | Needs a model-selection parameter for the vendor loader (msp `load` imports GLACIER modules only, msp.py:419-427). Also needs a `user_cache_dir` redirect (see §2) and must not call `align_onehot` |
| `_torch_runtime` + CUBLAS setting api.py:397-416, 433-434 | Reuse unchanged | Same flags as AH:641-679 |
| `main` skeleton api.py:427-485 | Pattern only | Meta differs: initial status `init` (not `error`), no `model` key, different key order, no `n_feat_fail`/`bs_final`. If the final write fails the runner returns 2; a write failure on bad input raises (AH:639-756) |
| `parse` api.py:338-366 | Do not reuse | ICE options differ: `--bs` default 96, no `--wheels`/`--ckpt`/`--linsat`. argparse prefix abbreviations must behave as in the reference (AH:621-636) |
| conds.py (`is_covered`, `instr_family`, `instr_token`, `nce_value`, `spectrum_ce`, `ce_bucket`) :34-97 | Reuse unchanged | Same rules (AH:354-399) |
| kernels.py (`clean_peaks`, `_weights`, `prep_query`, `entropy_sim`, `SIM_EPS`, `cache=False`) | Reuse unchanged | Same bodies and flags (AH:178-350) |
| `peaks.prep_spectrum` :120-129 | Reuse | Same two-pass clean then `prep_query` (AH:402-407) |
| `peaks.merge` :154-165 | Reuse | Same arithmetic (AH:425-430) |
| `peaks.post` :132-151 | Do not reuse | See the post row in the differences table below |
| `core.canon` / `_canon_record` / `smiles_ok` / `_CANON` :53-112 | Do not reuse | See the SMILES row in the differences table below |
| `core.molecule_plan`, `molecule_jobs`, `_summed`, `_entry_prediction`, `_plan_sims`, `score_molecule` :116-188 | Reuse unchanged | Same semantics (AH:572-617) |
| `core.build_plans` :368-379 | Reuse | Only the error text differs, and that text is free |
| `core.score_all` :396-458 | Reuse with `check=ice_smiles_ok` and an ICE predictor (`predict(jobs, deadline)`, `.cache`) | Same chunk threshold after adding a molecule, same 50-reject guard, first 5 rejects logged, same `n_bad`, same flush rules (AH:694-743) |
| `core.Featurizer` / `batch_size` / `Predictor` :192-365 | Do not reuse | See the batching row below. Only the OOM/quarter-split rule (:342-364) matches AH:522-543 and could be shared |
| `align_onehot` api.py:257-271 | Must not be used | ICE uses the full 4-row instrument table (chem_utils.py:277-283). Truncating it breaks strict loading of FragGNN/IntenGNN |
| `load_model` api.py:285-325 | Pattern only | ICE loads two checkpoints, applies the model patches (§4), and has no LinSAT |
| `pins.py` | Reuse the pattern | Pin sha256 of our `gen.pt` and `inten.pt` |
| facade.py | Reuse the pattern | Private-name load and `sys.dont_write_bytecode` first. ahmed also sets this (AH:32); `ice_site` sits in `/kaggle/working`, which is kernel output |
| `fuse.run_gl` :35-79 | Parameterise or write `run_ice` | Different file names (`ice_in.json`/`ice_out.json`), runner name, no `--wheels`, different timeout-tail text (AH/fuse.py:62-95). Same command shape, timeout = budget + grace, never raises |
| `fuse.rerank_multi` / `_z` / `_clean` / `_value` :83-165 | Reuse | `rerank(smis, keys, scores, formulas, ice, lam, top_n, min_covered)` equals `rerank_multi(..., [ice], [lam], top_n, min_covered)` (single scorer: no tie grid, same z arithmetic, same gate, same sort key). Only difference: a non-numeric string score raises in ahmed's version and becomes None in ours; runner output never contains one |
| — | Missing, new code needed | `build_ice_input` (field mapping; dict key order mid, spectra, cands and mz, it, prec, adduct, mode, instrument, ce_ev, ce_orig, ce_units; float-list and string conversion; a bad row drops only that spectrum; `covered_only` uses exact `mode == 'positive'`, not `is_covered`) and `ice_candidates`. These decide `ice_in.json`, `gl_in.json` and `n1_in.json` byte for byte |

**Where ICE behaviour differs from GL, so GL code must not be used:**

| Area | Detail |
|---|---|
| CE | Rules are identical: 5 eV buckets, minimum 5, and when the bucket is NaN, a merge of the 20/40/60 predictions. The bucket goes into the model as `collision_eng` (sin/cos embedding, gen_model.py:283-291). NaN never reaches the model because a NaN bucket is expanded to 20/40/60 |
| Adducts | Same covered set. The adduct string is passed into `predict_mol`. It feeds `ion2onehot_pos`, and the output m/z values are already shifted by `ion2mass` ∓ electron mass ± k·H, with k up to 6 (joint_model.py:142-151; fragmentation.py:22) |
| Scoring | Identical (`ice_ex_mean` = `gl_ex_mean`) |
| post / binning | Output is unbinned rows of (fragment × H-shift) with `binned_out=False` (joint_model.py:177-191). ahmed's post: drops intensity ≤ 0 but keeps m/z ≤ 0; sums intensities of equal 4-decimal keys; picks top 100 with numpy's default (not stable) argsort of the negated sums, then sorts by m/z; divides by max in float64, then casts to float32 (AH:411-422). GL post uses max-merge, an m/z > 0 filter and a stable sort |
| SMILES | Accept if: it parses, has more than 0 atoms, all element symbols are in `VALID_ELEMENTS`, and the round trip `smiles_from_inchi(inchi_from_smiles(rm_stereo(smi)))` gives a parsable result; any exception rejects (AH:487-504). There is no 100-atom cap and no canonical-key cache. The cache key is the raw SMILES; the model canonicalises internally: stereo removed, InChI, tautomer v2 (joint_model.py:108-111) |
| Batching | Group jobs by (adduct, instr, ce) and process groups in sorted order. Within a group, sort SMILES by (len, smiles). Batch size: let L be the length of the last SMILES in the window [i, i+bs); use bs if L ≤ 60, bs//2 if L ≤ 90, bs//4 if L ≤ 140, else bs//8, never below 1. No dedup, no fail-fast (AH:545-568). `predict_mol` arguments: threshold 0.0, `max_nodes` 100, `precursor_mz` 0.0, instrument list (AH:513-520) |
| Why batching must match | Batch composition changes the numbers: per-batch padding widths with unstable `torch.argsort` on CUDA (gen_model.py:586-663), GEMM shapes, and dense versus sparse random-walk PE at N > 2000 nodes (nn_utils.py:1150-1157) |

## 2. msp coverage of ICEBERG inference call sites

Meaning of the three verdicts:
- **SAME**: msp exists and gives the same values as ahmed's shim.
- **DIFF**: msp exists but behaves differently.
- **MISS**: msp has nothing usable; it is an `_Absent` stub that fails on first use, or the symbol is absent.

**DGL** (msp only provides `graph()` and a DGLGraph with ndata, edata, `edges()`, `num_nodes()`, `num_edges()`, `device`, msp.py:156-201):

| Call site | Needs | msp |
|---|---|---|
| dag_data.py:450 `dgl.graph(data, num_nodes)`; ndata/edata dicts | build graph | SAME on CPU |
| dgl_graph_ops.py:276 `dgl.graph` with CUDA tensors and zero edges | keep device | DIFF: empty edge lists become CPU int64 (msp.py:188-189); ahmed keeps the input device |
| dgl_graph_ops.py:146, 165 `edges(order='eid')` | `order` keyword | MISS: msp `edges()` takes no keywords (msp.py:173) |
| gen_model.py:537, 563 `dgl.batch([...]).to(dev)` | batch, to | MISS |
| gen_model.py:562 `graph.subgraph(bool_mask)` | subgraph | MISS |
| `local_scope`: gen_model.py:271, 358; inten_model.py:488, 568; nn_utils.py:135; dgl_modules.py:144 | scoped ndata/edata | MISS |
| `batch_num_nodes()`: gen_model.py:276-371 (many); inten_model.py:490-564; nn_utils.py:710; dgl_graph_ops.py:240, 626 | segment sizes | MISS |
| `batch_num_edges`, `set_batch_num_nodes/edges` (list or tensor), `batch_size`: dgl_graph_ops.py:134, 241, 283-284, 192-193, 290, 313-314 | batch bookkeeping | MISS |
| `dgl.node_subgraph(g, bool)` + `dgl.NID`: dgl_graph_ops.py:156, 159, 171, 295 | edges kept in edge-id order, stored ids | MISS |
| `dgl.reorder_graph(g, 'custom', permute_config=...)`: dgl_graph_ops.py:187 | default `edge_permute_algo='src'`; ahmed uses a stable argsort on the new source ids | MISS |
| `apply_edges` UDF on all edges: dgl_graph_ops.py:458; on an edge subset: dgl_modules.py:173-178 | edge UDFs | MISS |
| `update_all(fn.u_mul_e, fn.sum)`: dgl_graph_ops.py:464; `update_all(fn.copy_e, fn.sum)`: dgl_modules.py:179 | message passing | MISS |
| `dgl.function.copy_u(u=, out=)`, `fn.sum(msg=, out=)` at import: dgl_modules.py:19-20 | keyword names | SAME at import (absent stub) |
| `dgl.sum_nodes`: dgl_graph_ops.py:424, 432, 467 | readout | MISS |
| `dgl.nn.AvgPooling` (gen_model.py:221, inten_model.py:259) or `GlobalAttentionPooling` (gen :223, inten :261) | pooling; `attn` needs state_dict keys `pool.gate_nn.*` | MISS |
| `dgl.backend.pytorch.pad_packed_tensor` / `pack_padded_tensor`: nn_utils.py:455-457, 481 (Set Transformer) | pad/pack | MISS |
| `is_homogeneous`, `idtype`: dgl_modules.py:145, 170 | only if the vendor forward is kept | MISS |
| `random_walk_pe`: nn_utils.py:1136-1180 | needs `g.edges`, `edata['e_ind']`, device, scatter sum | SAME |

How strict each DGL piece must be:
- **Must match the reference float operation exactly**, because these sum floats: GatedGraphConv aggregation (summed into zeros with `index_add_` over edges in edge-id order), AvgPooling (`index_add_` by segment, then divide by `clamp(count, 1)`), GlobalAttentionPooling (max initialised at −inf, exp, `index_add_`), and anything that changes edge order (subgraph, reorder, batch).
- **Order-insensitive, any correct implementation is bit-exact:**
  - fragment hash and `frag_to_form_vec`: integer-valued floats, so sums are exact;
  - random-walk PE degree sums: long `e_ind`;
  - pad/pack: pure data movement.

**torch_scatter:**

| Call site | msp |
|---|---|
| nn_utils.py:1147 `scatter(sum)` | DIFF operation (`scatter_reduce` sum versus `scatter_add_`), SAME values here because inputs are integers |
| inten_model.py:665 `scatter_softmax` | MISS |
| inten_model.py:669-674 `scatter_add(dim=-1, dim_size=15000)` on floats | DIFF: msp uses `scatter_reduce(sum, include_self=False)`; ahmed and real torch_scatter use `scatter_add_`. Bitwise equality is unverified, so use `scatter_add_` or prove equality on GPU |
| inten_model.py:685-690 `scatter_max` on long `[0]` | SAME |
| dgl_graph_ops.py:43-48 `scatter_min` (empty slot must be 0) | MISS |

**pytorch_lightning:**
- The msp stub (msp.py:304-377) is SAME in effect at inference: `save_hyperparameters` (gen_model.py:72, inten_model.py:56), `freeze`/`eval` (joint_model.py:91-92).
- `load_from_checkpoint` / `from_checkpoints` (joint_model.py:52-63) is not supported, so models are built explicitly.
- ahmed ran real PL 2.6.6 from the wheels; glr's open item F4 applies here too.

**Other dependencies:**
- **platformdirs (critical).** msp treats it as optional (msp.py:37). If it is missing, `Path(user_cache_dir(...))` in chem_utils.py:308 raises, and every prediction fails. Even when installed, it writes `~/.cache/ms-pred/...`. Add an explicit redirect to a private temp folder; ahmed does this (AH:439-440), and glr-spec §8 already lists "подмена `user_cache_dir`" (`user_cache_dir` replacement) as permitted.
- pygmtools (msp provides it; ahmed leaves it absent) and einops (optional stub; used only by slot attention at nn_utils.py:861-938) are not used on this path.
- `run_magma` is imported by inten_model.py:17 and is not vendored yet.

**Vendor forward that must be replaced.** The vendor `GatedGraphConv.forward` asserts on `etypes.min()` (dgl_modules.py:149-152). That assert raises on a batch with no edges at all, for example when every kept fragment is a single atom. The reference instead runs a vectorised per-edge-type forward (AH:467-484): no assert, and the GRU is applied to zero messages. Our own forward is therefore required for parity, and is also needed for speed.

**Inferred hyperparameter (verify).** Both models must use `mpnn_type` GGNN: PNA/GINE reductions (dgl_modules.py:300-337, 588-592) cannot run on the reference shim. Pooling (`avg` or `attn`), `set_layers`, `frag_set_layers`, `pe_embed_k`, `embed_*` and `include_unshifted_mz` are still unknown and must be read from our checkpoint export.

## 3. Vendor: files to add and what they import

**Add verbatim** from 708148c2 (MIT, `LICENSE` sha256 611892e1…, same as our vendored LICENSE-ms-pred). Also add each to NOTICE.md, whose hash table is checked by tests/test_glft_model.py:45-58.

| File | sha256 |
|---|---|
| iceberg/gen_model.py | f2091cd6757139e1f38b3183cd691c8b6aad8c62f9b0a904b15a55b6ba59f4b6 |
| iceberg/inten_model.py | 75d3d0534d213518a35d0cd9d4ee4d3f398f0b1518e2f5083491eba1a6cd572d |
| iceberg/joint_model.py | 6db7008dcd16dd545a19a80350f3de925b3e8bab614c387810924cc5fd601034 |
| magma/run_magma.py | a2d3b71b17aa9eb781b35f06532c55cbff9327e628cb4114bec8d92913c34222 |

**Import closure:**
- All other `ms_pred` imports are already vendored: common, nn_utils (nn_utils, dgl_modules, dgl_graph_ops, transformer_layer, form_embedder, mol_graph), iceberg/dag_data.py, magma/fragmentation.py.
- Third-party at module level: torch, numpy, pandas, rdkit, tqdm (optional), plus the dgl, torch_scatter, pygmtools and pytorch_lightning replacements.
- Module-level side effects: only joint_model.py:13 (a constant) and run_magma.py:586 (inside the `__main__` guard).
- Not needed: predict_smis.py (it imports yaml and `multiprocess.process`).

**Shared-vendor caveat.** `src/casmi/glr/vendor` and `glr/msp.py` are symlinks into glft. Adding vendor files or editing msp.py changes the casmi-glr manifest on the next build, which means a new glr release and a GL replay.

**Does predict_smis.py give the procedure to follow?** It is useful only as the official API contract:
- `load_from_checkpoint` (needs real PL), then `JointModel(gen, inten)`, eval, freeze (predict_smis.py:139-160);
- `predict_mol(threshold, max_nodes=100, canonical_root_smi=True, binned_out)` (:232-244).

It is not the procedure that produced our references. It round-trips SMILES through RDKit and passes `canonical_root_smi=True` (:182, 242), shuffles entries (:205), uses batch 64, and takes top-100 without merging m/z (:257). Following it would break bit-identity with ahmed's outputs.

## 4. Checkpoints: format and construction

- **Official msg_all files** (`gen/best.ckpt`, `inten_contr/best.ckpt`) are full PL checkpoints. `hyper_parameters` is a PL AttributeDict that includes a private `_instantiator` key; there are also optimizer, loops and similar entries.
- **ahmed's files** (`gen.pt` deef0451…, `inten.pt` c49e330e…) are re-saved as `{hyper_parameters: plain dict without private keys, state_dict: OrderedDict}`. Our export (kratosyan/casmi-iceberg-ckpt, other workflow) is meant to match that layout.
- **Loading:**
  1. `torch.load(weights_only=True)`.
  2. Drop hyperparameter keys starting with `_`, as GL does (api.py:309).
  3. `FragGNN(**hp)` (gen_model.py:18-42, absorbs extra keys via `**kwargs`) and `IntenGNN(**hp)` (inten_model.py:21-54).
  4. `load_state_dict(strict=True)` on each.
  5. `JointModel(gen, inten)` (joint_model.py:16-50; builds its tree processors from the sub-models' attributes), then `.to(dev).eval()`.
  6. Install our patches (GatedGraphConv forward, faster pack path, cache-folder redirect).

  `predict_mol` calls `eval()` and `freeze()` itself on every call.
- **Guards:** pin both sha256 values. Before construction, check that the adduct and instrument embedder row counts match the vendor tables, and fail with status `error` if they do not. Never modify the tables.

## 5. Tests needed

**CPU unit tests:**
1. Vendor is verbatim, including the 4 new files.
2. The ICE profile imports the iceberg modules, and the GL profile is unchanged (the existing glr tests still pass).
3. DGL subset against hand vectors:
   - edge order after batch, subgraph and node_subgraph, and stable reorder by source;
   - stored ids;
   - batch bookkeeping;
   - `to()` / device handling with zero edges;
   - `local_scope` restore;
   - `apply_edges` on a subset (zero-fill of a new key);
   - `copy_u` / `copy_e` / `u_mul_e` + sum with 1-D edge-weight broadcasting;
   - `sum_nodes`;
   - the three poolings, including `gate_nn` state_dict keys;
   - pad/pack round trip with zero lengths;
   - the `u=`, `out=`, `msg=` keyword names.
4. torch_scatter:
   - `scatter_min` leaves empty slots at 0;
   - `scatter_softmax` matches the formula;
   - `scatter_add` is bitwise equal to `Tensor.scatter_add_` with many collisions;
   - `scatter_max` on long tensors.
5. Our GatedGraphConv forward is bitwise equal to the vendor forward (on top of our DGL subset) when edges exist, and works on a zero-edge batch where the vendor forward raises. The fast pack path is bitwise equal to the vendor `pack_padded_tensor`.
6. Cache redirect: nothing is written to `~/.cache`; it works when platformdirs is absent.
7. `ice_smiles_ok` table (H/Na/K allowed); the 50-reject guard; the first 5 errors.
8. ICE post table: intensity ≤ 0 dropped; m/z ≤ 0 kept; sum-merge; ties broken like numpy's default unstable argsort; dtype chain; empty input.
9. ICE predictor with a fake model that records batches:
   - condition grouping order and the (len, smiles) sort;
   - size tiers at L = 60/61, 90/91, 140/141 and the `max(1, bs//8)` floor;
   - OOM halving and quarter split; a single key returns None;
   - empty prediction returns None; deadline check before each batch; `t_pred`.
10. `load_model` with tiny random FragGNN/IntenGNN checkpoints (GGNN, hidden 8): strict loading, `_`-key filter, sha pins, row guard, `weights_only` rejecting custom classes, and a CPU end-to-end `predict_mol` smoke test.
11. `main` contract:
    - all-null out.json written first;
    - status `bad_input`, `ok`, `budget` and `error`;
    - ICE meta key order;
    - exit codes;
    - chunked run equals single-chunk run;
    - CLI run equals in-process run;
    - no bytecode written.
12. fuse:
    - `build_ice_input` mapping, key order, NaN/None/numpy inputs, bad-row skip, exact `positive` match;
    - re-dumping each reference `ice_in.json` reproduces its bytes;
    - `ice_candidates` table;
    - `run_ice` exact command line, stale-file removal, timeout tail, never raises;
    - `rerank` vectors, and equality with `rerank_multi([ice])` on random inputs.
13. Clean-room tests: an n-gram audit against `AH/**`, and a check that no derived files are present (modelled on test_glft_cleanroom).

**Kaggle T4 checks:**
14. GPU replay of the 6 reference pairs: `ice_out.json` byte-identical, plus throughput of at least about 40 predictions/s (the commit reference is about 41; on the hidden run, slower throughput means fewer molecules scored within the 5400 s budget).
15. A full commit run c16i: `ice_in`, `ice_out`, `gl_in`, `n1_in` and the submission byte-identical to c16h; audit files identical except timing and provenance keys.

## 6. Prioritised change list (about 6.5–9 person-days in total)

**P0: before any code**
1. **Dirty spec `docs/icr-spec.md`** — 1.5 d. Mirror glr-spec: the CLI and meta contract; the SMILES, post, batching and load rules; operation-level DGL/scatter numerics (§2); the GatedGraphConv no-assert semantics; the cache redirect; the fuse functions; and test vectors taken from the 6 references.
2. **Vendor the 4 files** — 0.5 h. Plus NOTICE update and test.
3. **Clean-room boundary list** — 0.25 h.
   - Forbidden to the clean side: everything under `AH/`, this report, tests/test_prepare_e006.py:955 (`ICE_RERANK_REF` is a verbatim copy of ahmed's `rerank`; `GL_FUSE_REF` too), and scripts/prepare_kaggle_bcsim.py `FAKE_FUSE` (provenance unclear).
   - Allowed: glr modules, msp, vendor, the c16h cells as consumers.

**P1: clean-side implementation**
4. **DGL subset + `scatter_min` / `scatter_softmax` / `scatter_add_`** as a separate module, installed by an ICE-specific loader. Leave msp's GL path untouched; otherwise rebuild the glr release and re-replay GL. — 1–1.5 d with tests.
5. **ICE runner core (`src/casmi/icr`)** — 1–1.5 d.
   - api: CLI, `setup_env` (site plus loader), two-checkpoint load with pins, `main`, meta.
   - core: smiles check, predictor, ICE post.
   - Copy conds, kernels, `prep_spectrum`/`merge`, and plan/score/`score_all` byte-identically, with a test that they stay equal. Do not import glr at runtime.
6. **Model patches** (own GatedGraphConv forward, mask-based pack, cache redirect) — 0.5 d.
7. **Fuse-compatible module** (`build_ice_input`, `ice_candidates`, `run_ice`, `rerank`) — 0.5 d.

**P2: verification**
8. Unit tests, CPU — 1 d.
9. `scripts/prepare_kaggle_icr.py`: dataset casmi-icr plus a GPU replay kernel — 0.5–1 d plus a Kaggle run.
10. n-gram audit and behavioural review by the dirty side — 0.5 d.

**P3: integration and full exit**
11. **`prepare_kaggle_e006.py --own-ice`** — 0.5–1 d.
    - Patch 25:57-60: load our module by path, pin the manifest.
    - Keep the wheel source separate (`ICE_WHEELS`). GL (25:145), the N1 driver and 8:73 still need casmi26-iceberg wheels.
    - Add a `check_own_ice` AST guard, then a commit run c16i diffed against c16h.
12. **Optional: own wheel dataset** (rdkit 2025.3.6 cp312; PL/torchmetrics are not needed with the msp stub; einops is optional) — 0.5 d. This drops casmi26-iceberg completely. It needs permission to download the PyPI wheel.

**Main risks:**
- Operation-level GPU parity of the DGL subset and scatter functions; only the T4 replay can prove it.
- Batch-composition parity.
- The cache-folder handling.
- Unknown hyperparameter branches (pooling type and the others) until the export kernel reports them.
- Throughput against the budget on the hidden run.
- Clean-room contamination through the test file named in step 3.


---

## Отчёт D: происхождение ms_pred (taskD)

# TASK D: provenance of `src/ms_pred` in ahmedberatozer/casmi26-iceberg

## Result

All 22 files under `src/ms_pred/` in his dataset are the official ms-pred @708148c2 files with LF line endings converted to CRLF. Every file is a CRLF match: none matches raw, none differs, and none went unchecked.

How the check was done:
- **Hashes.** For each file I computed the sha256 of our official copy twice: raw (LF) and after LF→CRLF conversion. Every CRLF hash equals the sha256 in `ahmed_iceberg/MANIFEST.json`. No raw hash matches. Our copies contain no `\r` characters.
- **Sizes.** His byte count equals our official byte count plus the number of LF characters, exactly, for every file.
- **Independent cross-check.** The Kaggle API listing (`scratchpad/prov/ahmedberatozer__casmi26-iceberg/files.txt`) gives the same 40 files and the same sizes as the manifest. The only differences are that the listing includes `MANIFEST.json` and the manifest includes `dataset-metadata.json`.
- **Can the manifest be trusted?** For all 11 files we already have locally (`ice_runner.py`, `fuse.py`, the 6 shim files, `README.md`, `LICENSE-NOTICE.txt`), the manifest sha256 matches the actual bytes. That includes the two files that really are stored as CRLF (`shim/torch_scatter/__init__.py` and `MANIFEST.json` itself), so the manifest hashes the bytes as stored.
- **Our official copies.**
  - The vendor files match every sha256 in `src/casmi/glft/vendor/NOTICE.md:20-49` (30/30 rows, no mismatches).
  - Our ms-pred LICENSE has sha256 `611892e1…` (LICENSE ↔ vendor `LICENSE-ms-pred`).
  - The 4 files that are not in our vendor were checked against `scratchpad/ice/mspred_708148c2`.

| file (src/ms_pred/…) | his bytes | official LF bytes | LF count | our official copy | verdict |
|---|---|---|---|---|---|
| LICENSE | 1092 | 1071 | 21 | mspred_708148c2/LICENSE (= vendor/LICENSE-ms-pred) | CRLF match |
| \_\_init\_\_.py | 266 | 255 | 11 | vendor | CRLF match |
| common/\_\_init\_\_.py | 381 | 369 | 12 | vendor | CRLF match |
| common/chem_utils.py | 26034 | 25156 | 878 | vendor | CRLF match |
| common/denoising_utils.py | 3478 | 3390 | 88 | vendor | CRLF match |
| common/fingerprint.py | 1649 | 1607 | 42 | vendor | CRLF match |
| common/misc_utils.py | 96988 | 94387 | 2601 | vendor | CRLF match |
| common/parallel_utils.py | 13635 | 13231 | 404 | vendor | CRLF match |
| common/splitter.py | 2676 | 2582 | 94 | vendor | CRLF match |
| iceberg/dag_data.py | 36155 | 35142 | 1013 | vendor | CRLF match |
| iceberg/gen_model.py | 34864 | 34130 | 734 | mspred_708148c2 | CRLF match |
| iceberg/inten_model.py | 34601 | 33766 | 835 | mspred_708148c2 | CRLF match |
| iceberg/joint_model.py | 7968 | 7769 | 199 | mspred_708148c2 | CRLF match |
| magma/fragmentation.py | 28327 | 27561 | 766 | vendor | CRLF match |
| magma/run_magma.py | 23083 | 22485 | 598 | mspred_708148c2 | CRLF match |
| nn_utils/\_\_init\_\_.py | 378 | 363 | 15 | vendor | CRLF match |
| nn_utils/dgl_graph_ops.py | 18955 | 18483 | 472 | vendor | CRLF match |
| nn_utils/dgl_modules.py | 23408 | 22733 | 675 | vendor | CRLF match |
| nn_utils/form_embedder.py | 10681 | 10406 | 275 | vendor | CRLF match |
| nn_utils/mol_graph.py | 10573 | 10157 | 416 | vendor | CRLF match |
| nn_utils/nn_utils.py | 41337 | 40132 | 1205 | vendor | CRLF match |
| nn_utils/transformer_layer.py | 30192 | 29507 | 685 | vendor | CRLF match |

## Missing files and whether the GitHub API is needed

**There are no gaps.** All 22 files were checked against official copies. The listing has exactly 22 entries under `src/ms_pred/`, so nothing is hidden.

**What his set leaves out compared with official ms-pred:**
- `common/plot_utils.py`, `nn_utils/tune_utils.py` and `nn_utils/base_hyperopt.py`. His `LICENSE-NOTICE.txt:4-5` says these are replaced by empty placeholders at run time.
- `iceberg/predict_smis.py`, `iceberg/graph_mutate.py`, and the `glacier/` and `graphormer/` directories. The ICEBERG import closure does not need them: `dag_data.py` at 708148c2 does not import `graph_mutate`, and the imports of gen/inten/joint/run_magma are all covered.

**GitHub API is not needed for the comparison.** It would only be needed to independently confirm that our 4 non-vendor scratch copies really come from 708148c2. One tree call (`git/trees/708148c2…?recursive=1`) would be enough. The git blob sha1 values of our LF copies to compare against are:

| file | git blob sha1 |
|---|---|
| LICENSE | `9adbe3238e983aca158203d0079c6041d1ad2479` |
| iceberg/gen_model.py | `6b36b145cce4c8bf251f6643a1c2d96e9ec2f07b` |
| iceberg/inten_model.py | `7a36d99e5ceda4affa3d0636208f51a66dd0a4d6` |
| iceberg/joint_model.py | `15bea60b3bd2c11fe18f82e31de0b4e41505815e` |
| magma/run_magma.py | `98c66670a678572b9548ae87c6769d55bd2bc7c1` |
| iceberg/predict_smis.py | `066b030940e3b9f395b1ef3dae7e6450236a3cc0` |

**His own claims agree with this.** `MANIFEST.json:4` gives `ms_pred_commit` 708148c2 and `MANIFEST.json:6` says MIT. `LICENSE-NOTICE.txt:1-5` says the files are unmodified, a subset at 708148c2, with three placeholders.

**Where the CRLF came from.** It looks like a Windows toolchain, probably a git checkout with autocrlf. His own `ice_runner.py`, `fuse.py` and dgl shim are LF, while `shim/torch_scatter/__init__.py` and `MANIFEST.json` are CRLF.

## ice_runner.py: how it loads ms_pred and what it changes at run time (described, not copied)

**Does it import ms_pred from his `src/`? Yes.**
- The docstring (`ice_runner.py:6-7`) says it runs in its own process with its own `sys.path`.
- `setup_env` (`ice_runner.py:135-174`):
  1. If `--site` is not `none`, it first installs the wheels with `install_site`.
  2. It puts `<pkg>/shim`, `<pkg>/src` and the wheel site at the front of `sys.path` (`:137-144`).
  3. It removes every already-loaded `rdkit`, `dgl`, `torch_scatter` and `ms_pred` module from `sys.modules` and clears import caches (`:145-147`).
- So `ms_pred` comes from his `src/ms_pred`, `dgl` and `torch_scatter` from his `shim`, and rdkit from the site installed from his wheels.
- `install_site` (`:60-85`):
  - copies `wheels/*.whl.ice` under the `.whl` name;
  - runs `pip install --no-index --no-deps --no-compile --upgrade --target <site>`;
  - writes a marker file `<site>/.ice_site_ok` containing the wheel basenames joined by newlines, so a later run with the same wheels skips reinstalling.
- The rdkit version must start with 2025.03 unless `--any-rdkit` is passed (`:35`, `:169-172`).

**Does it patch ms_pred at run time? Yes, but it never changes ms_pred source files.**
1. **Placeholder modules** (`:151-157`). Before anything imports them, empty modules are registered for `ms_pred.common.plot_utils`, `ms_pred.nn_utils.tune_utils` and `ms_pred.nn_utils.base_hyperopt`. The `plot_utils` placeholder gets three no-op functions (`plot_mol_as_vector`, `plot_compare_ms`, `plot_ms`), which `common/__init__.py:6` imports by name.
2. **Stubs for missing optional packages** (`:131-132`, `:158-167`). If `pygmtools`, `h5py`, `multiprocess` or `platformdirs` fails to import, a meta-path finder serves a stub module for it in which any attribute access or call succeeds and returns another stub (`:89-128`). In c16h only `pygmtools` was stubbed (meta `log_tail`). It is only used in loss/training code (`inten_model.py:286-323`, `:776`).
3. **Cache directory redirect** (`:435-441`). `ms_pred.common.chem_utils.user_cache_dir` is rebound to `<tempdir>/ice_ms_pred_cache/<name>`. This only affects `_get_tautomer_enumerator` (vendor `chem_utils.py:306-319`), which writes a fixed transform file once. c16h ran with tautomer mode v2 and cache `/tmp/ice_ms_pred_cache`.
4. **Model load** (`:433-453`):
   - imports `gen_model`, `inten_model` and `joint_model` from `ms_pred.iceberg`;
   - loads each checkpoint with `torch.load(weights_only=True)`, builds `FragGNN` / `IntenGNN` from the checkpoint's `hyper_parameters`, and loads the state dict with `strict=True`;
   - wraps them in `JointModel`, moves it to the device and calls `.eval()`;
   - then applies the speed patches below.
5. **Speed patches** (`:455-484`), applied after the model is loaded and used for every prediction:
   - **(a) `pack_padded_tensor`** is replaced both in the `ms_pred.nn_utils` package namespace and in the `ms_pred.nn_utils.nn_utils` module by a mask-based packing of the valid prefixes, in row-major order. Call sites in `joint_model.py:130,133` look it up as `nn_utils.pack_padded_tensor` at call time, so the replacement takes effect. It is pure indexing, so the values are the same as the original's.
   - **(b) `dgl_modules.GatedGraphConv.forward`** is replaced at class level:
     - node features are zero-padded to `out_feats`;
     - edges are grouped by edge type;
     - for each step: the type-i linear layer is applied to the gathered source-node features, messages are summed into destination nodes with `index_add_`, then the GRU is applied.
     - Unlike the original, there is no fast path for `etypes=None` and no `local_scope` or `graph.ndata`. The official path (vendor `dgl_modules.py:143-175`) uses `apply_edges` plus `update_all` sum through the DGL shim.
6. **Determinism settings, not patches** (`:641-642`, `:673-679`):
   - sets `CUBLAS_WORKSPACE_CONFIG=:4096:8` if unset;
   - turns on `torch.use_deterministic_algorithms(True, warn_only=True)` and sets `cudnn.benchmark=False`;
   - predictions run under `torch.no_grad` (`:516-517`).
   - c16h ran on cuda with torch 2.10.0+cu128 and rdkit 2025.03.6.
7. **No patching** in `smiles_ok` (`:487-505`). It only calls `common.VALID_ELEMENTS`, `rm_stereo`, `inchi_from_smiles` and `smiles_from_inchi`.

## What this means for c16h parity

- **The ms_pred code itself carries no risk.** His files are the official 708148c2 content. CPython decodes source with universal newlines (`importlib` `decode_source`), so CRLF and LF compile to identical code objects, literals and docstrings, with the same line numbers.
  - For WP11 we can add `iceberg/gen_model.py`, `inten_model.py`, `joint_model.py` and `magma/run_magma.py` to our vendor from the official LF copies (sha256 `f2091cd6…`, `75d3d053…`, `6db7008d…`, `a2d3b71b…`). Everything else is already vendored.
  - The sha256 values will differ from ahmed's, and that is expected.
- **Everything that differs from plain official ms-pred lives in the run-time patches in `ice_runner.py`.** These need to go into the clean-room spec. The one that matters for bit-exact output is 5(b), the replacement `GatedGraphConv.forward`:
  - c16h's `ice_out.json` was produced with it, so our runner must reproduce that exact computation (per-type linear on gathered source features, `index_add_` sum into destinations, then GRU), with the same deterministic settings on CUDA.
  - It must not assume that the official DGL `update_all` path gives the same bits.
  - 5(a) is pure indexing and safe either way. Patches 1-3 do not change any numbers but are needed for imports and file I/O. The rdkit 2025.03 requirement is critical for the Kekulize fix (`MANIFEST.json:5`).
- **Two dependencies remain outside the ms_pred code** (from the c16h log):
  - glr reuses `/kaggle/working/ice_site` built by `install_site` ("site ready (marker matches)"). The new ICE runner must therefore build an identical site with an identical marker, or glr must install its own.
  - The site's wheels, and the notebook's "Simulator RDKit wheel", are still the `wheels/*.whl.ice` files from his dataset. `LICENSE-NOTICE.txt:10` claims they are unmodified PyPI wheels; checking that would need a PyPI hash lookup (`MANIFEST.json:149-167`), which I did not do.

The comparison script is `/tmp/claude-1002/-home-ashot-Documents-casmi/1b8071dd-f254-45cf-bd13-0b8852457e3f/scratchpad/taskD_scripts/prov.py`. Nothing in the repo was edited and nothing was downloaded.

