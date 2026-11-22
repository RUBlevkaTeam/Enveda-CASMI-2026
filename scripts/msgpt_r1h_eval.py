"""Оценка проверки MS-GPT на промахах R1h (EXPERIMENTS §165, §172): попадания по ключу метрики среди первых 25 сгенерированных структур.

  .venv/bin/python scripts/msgpt_r1h_eval.py     # выход кернела casmi26-msgpt-r1h в /mnt/raid/ashot/gen/kg_out/msgpt_r1h

Для каждого варианта (base — без адаптера, adapter — с адаптером зеркала) и зерна: у скольких молекул ответ есть среди первых
1 / 10 / 25 структур, на каком месте; отдельно промахи базы (ответа нет в её списке — каждое попадание здесь новый ответ) и
контроль (ответ у базы первый). Повторяемость — пересечение попаданий двух зёрен.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo2_profile as P  # noqa: E402

OUT = Path("/mnt/raid/ashot/gen/kg_out/msgpt_r1h")


def main():
    s = pd.read_csv(ROOT / "artifacts/pseudo_h/msgpt_r1h_set.csv").set_index("molecule_id")
    hits = {}
    for f in sorted(OUT.glob("ranked_*.jsonl")):
        recs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        smi = lambda c: c.get("smiles") or c.get("candidate_smiles") or ""  # noqa: E731
        kc = P.keys_for([smi(c) for r in recs for c in r["candidates"] if smi(c)])
        rows = []
        for r in recs:
            m = r["identifier"]
            ks = []
            for c in r["candidates"]:
                k = kc.get(smi(c))
                if k and k not in ks:
                    ks.append(k)
            a = s.answer_key[m]
            rows.append(dict(m=m, kind=s.kind[m], formula_ok=bool(s.formula_ok[m]), n=len(ks), rank=ks.index(a) + 1 if a in ks else 0))
        d = pd.DataFrame(rows)
        tag = f.stem.replace("ranked_", "")
        hits[tag] = d
        for kind, x in d.groupby("kind"):
            print(f"{tag:18s} {kind:9s} молекул {len(x):2d} (формула лидера верна у {int(x.formula_ok.sum())}) | структур в выдаче (медиана) {int(x.n.median())} | "
                  f"ответ 1-м {int((x['rank'] == 1).sum())}, в первых 10 {int(x['rank'].between(1, 10).sum())}, в первых 25 {int((x['rank'] > 0).sum())} | "
                  f"места попаданий {sorted(x['rank'][x['rank'] > 0].tolist())}")
    names = sorted({t.rsplit("_seed", 1)[0] for t in hits})
    for nm in names:
        seeds = [t for t in hits if t.startswith(nm + "_seed")]
        if len(seeds) == 2:
            a, b = (set(hits[t].m[(hits[t]["rank"] > 0) & (hits[t].kind == "промах")]) for t in seeds)
            print(f"{nm}: промахи базы, возвращённые в обоих зёрнах {len(a & b)}, только в одном {len(a ^ b)}: {sorted(a | b)}")
    if not hits:
        print("нет файлов ranked_*.jsonl в", OUT)


if __name__ == "__main__":
    main()
