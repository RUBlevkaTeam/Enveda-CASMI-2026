# A0 v1 — коммит-прогон и сабмит

- Кернел `kratosyan/casmi26-e006-a0` v1 (ноутбук 9895deef…, GPU T4), push 04.11 ≈ 11:51 UTC → COMPLETE ≈ 12:19, 1 481 с.
- Выход совпал с c20 v1: `submission.csv` sha256 ca3cd737…; отличаются только мета, тайминги и e004_verification.
- `aa_vs_c20v1.txt`, `aa_vs_c19v2.txt` — `scripts/compare_aa.py --with-csv` (против c19 — с `--expect-diff`); нарушений MUST-EQUAL нет.
- `check.txt` — `scripts/commit_check.py --preset a0`: все маркеры PASS, f₁₂ 0 против c19 и c20.
- Остальное — малые файлы вывода кернела (без `submission*.csv`, `e004_candidate_inputs.json`, `*_lists.json`).
- id молекул заменены на `id:` + sha256[:10].
