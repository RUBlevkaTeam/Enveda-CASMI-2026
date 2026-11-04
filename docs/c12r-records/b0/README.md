# B0 v1 — коммит-прогон и сабмит

- Кернел `kratosyan/casmi26-e006-b0` v1 (ноутбук 26d836d4…, GPU T4), push 04.11 ≈ 11:51 UTC → COMPLETE ≈ 12:19, 1 351 с.
- `submission.csv` sha256 c3382f44…. Против c21 v1 меняется один смоук-список, f₁₂ 0, других строк нет.
- `aa_vs_c21v1.txt` — `scripts/compare_aa.py --with-csv --expect-diff`; нарушений MUST-EQUAL нет, `pc_lists` SAME.
- `check.txt` — `scripts/commit_check.py --preset b0`: все маркеры PASS (сторож, 93 файла, бандл d393162f / db00d425, violations 0).
- Остальное — малые файлы вывода кернела (без `submission*.csv`, `e004_candidate_inputs.json`, `*_lists.json`).
- id молекул заменены на `id:` + sha256[:10].
