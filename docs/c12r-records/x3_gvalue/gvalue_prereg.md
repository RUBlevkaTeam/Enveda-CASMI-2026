# X3 G-VALUE — pre-registration (written 2026-11-04, BEFORE any counterfactual replay)

Purpose: honest upper bound on what a better ICEBERG (inten fine-tune) could change in the c-line ICE value
channel, measured on the bench-m7h dump. Bench is sign-only (EXPERIMENTS §46), so G-VALUE is a NO-GO filter only.

Data
- dump: kratosyan/casmi26-bench-m7h output pseudo_dump.json (sha256 c67cf364...; local copy of the 04.11 audits
  download, no new Kaggle call), keys filled offline by scripts/pseudo_keys.py from the key cache (0 recomputed);
  pseudo_dump_final.json (sha256 5b8b7f72...).
- answers: kratosyan/casmi-bench bench_answers.csv (sha256 f9f7c528...), 300 molecules, answer key column metric_key.

Replay hygiene
- Nothing embedded in the dump is executed: sources gl_fuse <- src/casmi/glr/fuse.py, ice_fuse <-
  src/casmi/icr/fuse.py, gl_covered_cell <- builder GL_COVERED_CELL (T14), e2rank2_cell <- builder E2RANK2_CELL.
- Replay.verify(cell_check=True) must pass byte-equal; additionally the full recompute path with the ICE dict
  unchanged must equal lists.final for all 300 molecules. Otherwise STOP (no counterfactuals).

Counterfactual ICE levels (only finite ICE values are touched; None stays None; dict keys and presence unchanged,
so every branch gate / coverage count / tie grid is identical to L0)
- L0  as dumped (reference).
- N   null control: every finite ICE value -> 0.0 (ICE carries no ordering information). Δ(L0 vs N) = what today's
      ICE value channel delivers.
- A   plausible fine-tune: in every answer-bearing ICE formula group (dict-level group by dump formula, finite
      values, >=1 answer entry by metric key and >=1 non-answer finite member) every answer entry gets
      score += δ_A·σ_g (σ_g = sample std of the group's finite scores; fallback: molecule-level std).
      δ_A by bisection so that dict-level ICE iso-MRR rises by +0.05 over L0.
- B   strongest plausible: same tilt, iso-MRR +0.10 over L0 (≈ ICE lifted from its R1 level 0.679 to A4P's 0.779,
      our best in-block signal; beyond what a 2–6 T4-h fine-tune is expected to reach).
- O   ceiling (not plausible): answer entries = group max + 1e3·(group range + 1) in every answer-bearing group
      -> ICE iso-MRR = 1.0.
- iso-MRR: per answer-bearing group, rank = 1 + #(non-answer > best answer) + 0.5·#(non-answer == best answer);
  mean of 1/rank over groups.

Metrics (each level vs L0; primary list = final after rank2, i.e. what is shipped)
- ΔMRR@25 (unweighted, 300), Δ weighted (bench weight column), Σ ΔRR in molecules.
- f = share of molecules whose top-1 metric identity changes.
- fix / brk (top-1): fix = answer becomes rank 1, brk = answer loses rank 1. RR better / worse counts.
- Δ restricted to: ICE-eligible PubChem rows (lib_max < LIB_TAU, PubChem list, ICE dict), promoted rows,
  ICE-fallback rows (branch 'ice').
- paired bootstrap 95% CI of ΔMRR (2000 resamples, seed 0).

Verdict rule (fixed now)
- NO-GO -> recommend closing X3 by record if ANY of:
  (1) level B fix − brk < 3;
  (2) level B f < 2% (< 6 of 300 molecules);
  (3) level A ΔMRR < +0.004 (spec gate);
  (4) ceiling O ΔMRR < +0.010 (spec gate).
- If none triggers: G-VALUE "not NO-GO" only. It is NOT a GO: the scout still needs the user's approval of the
  deadline extension (critic 1) and any week-2 GO must use the §46 gates (month-plan item 6).
