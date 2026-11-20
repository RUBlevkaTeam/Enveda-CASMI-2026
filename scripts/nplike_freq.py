"""Частота структуры в генерациях Tay как сигнал отбора изомеров (EXPERIMENTS §152; четвёртый внешний разбор, 20.11).

  .venv/bin/python scripts/nplike_freq.py tables     # частоты по формулам R1h → /mnt/raid/ashot/gen/pcrank_check/nplike_freq_r1h.json
  .venv/bin/python scripts/nplike_freq.py eval       # правила вставки на 3-е место на списках прогона (CASMI_R1H_RUN, по умолчанию run2)

Сборка базы (§121) оставила уникальные структуры и число повторов потеряла. Промежуточные файлы `nplike/parts/b<бин>_w<k>.tsv` хранят
все 87 млн годных генераций (масса, канонический SMILES) до удаления дублей, поэтому частота = число одинаковых строк в бине массы.
Формулы: истинная (ответ) и формула лидера списка. Для каждой — первые TOP структур по частоте. Ключи — официальная функция метрики.
Проверяемое правило разбора: на 3-е место — первый новый кандидат, входящий в частотный топ и в широкий список базы.
"""
import json
import os
import sys
from collections import Counter, defaultdict
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pseudo2_profile as P  # noqa: E402

NP = Path("/mnt/raid/ashot/gen/ext/nplike")
OUT = Path("/mnt/raid/ashot/gen/pcrank_check/nplike_freq_r1h.json")
RUN = P.ROOT / os.environ.get("CASMI_R1H_RUN", "artifacts/pseudo_h/run2")
BIN, TOL, TOP = 10.0, 0.0006, 150


def mol_info(s):
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return CalcMolFormula(m), ExactMolWt(m), Chem.MolToSmiles(m)


def one_bin(job):
    b, targets = job                       # targets: [(формула, масса)]
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    cnt = {f: Counter() for f, _ in targets}
    for p in (NP / "parts").glob(f"b{b:04d}_w*.tsv"):
        with open(p) as fh:
            for line in fh:
                w, _, s = line.rstrip("\n").partition("\t")
                w = float(w)
                for f, m in targets:
                    if abs(w - m) <= TOL:
                        cnt[f][s] += 1
    res = {}
    for f, c in cnt.items():
        top = []
        for s, n in c.most_common():
            if len(top) >= TOP:
                break
            i = mol_info(s)
            if i and i[0] == f:             # в окне массы может оказаться другая формула
                top.append((s, n))
        res[f] = dict(isomers=len(c), samples=sum(c.values()), top=top)
    return res


def load():
    ans = pd.read_csv(P.ROOT / "artifacts/pseudo_h/answers.csv")
    sub = pd.read_csv(RUN / "submission.csv", dtype=str, keep_default_na=False)
    return ans, sub


def tables():
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    ans, sub = load()
    forms = {}
    for s in list(ans.smiles) + [v.split(";")[0] for v in sub.smiles]:
        i = mol_info(s)
        if i and 100 <= i[1] <= 1200:
            forms[i[0]] = i[1]
    jobs = defaultdict(list)
    for f, m in forms.items():
        for b in {int((m - TOL) // BIN), int((m + TOL) // BIN)}:
            jobs[b].append((f, m))
    out = {}
    with Pool(12) as pool:
        for k, r in enumerate(pool.imap_unordered(one_bin, sorted(jobs.items())), 1):
            for f, v in r.items():
                if f in out:                # формула на границе двух бинов: сложить
                    c = Counter(dict(out[f]["top"]))
                    c.update(dict(v["top"]))
                    v = dict(isomers=out[f]["isomers"] + v["isomers"], samples=out[f]["samples"] + v["samples"], top=c.most_common(TOP))
                out[f] = v
            print(f"бинов {k}/{len(jobs)}", flush=True)
    OUT.write_text(json.dumps(out))
    n = [v["isomers"] for v in out.values()]
    print(f"формул {len(out)}, изомеров в базе (медиана) {int(pd.Series(n).median())}, без изомеров {sum(x == 0 for x in n)} → {OUT}")


def evaluate():
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    ans, sub = load()
    fr = json.loads(OUT.read_text())
    ANS = dict(zip(ans.molecule_id.astype(str), ans.metric_key))
    AI = {m: mol_info(s) for m, s in zip(ans.molecule_id.astype(str), ans.smiles)}
    cov = pd.read_csv(P.ROOT / "artifacts/pseudo_h/nplike_coverage.csv")
    seen = dict(zip(cov.m.astype(str), cov.seen))
    ev = pd.read_parquet(RUN / "frozen_candidate_evidence.parquet", columns=["molecule_id", "library_max"])
    lib = {str(m): float(v) for m, v in ev.groupby("molecule_id", sort=False).library_max.first().items()}
    src = {k: {m: [x for x in ((v.get("smiles") or v.get("pc")) if isinstance(v, dict) else v) or [] if isinstance(x, str)] for m, v in d.items()}
           for k, d in json.load(open(RUN / "e004_candidate_inputs.json")).items()}
    src["pc_lists"] = {m: v.get("pc", []) for m, v in json.load(open(RUN / "pc_lists.json")).items()}
    kc = P.keys_for([x for v in sub.smiles for x in v.split(";") if x] + [s for v in fr.values() for s, _ in v["top"]]
                    + [x for d in src.values() for v in d.values() for x in v])
    lists, wide, chan = {}, {}, {}
    for m, v in zip(sub.molecule_id.astype(str), sub.smiles):
        lk = []
        for x in v.split(";"):
            k = kc.get(x)
            if k and k not in lk:
                lk.append(k)
        lists[m] = (lk, mol_info(v.split(";")[0]))
        wide[m] = {kc.get(x) for d in src.values() for x in d.get(m, [])} - {None}
        chan[m] = {c: [k for k in dict.fromkeys(kc.get(x) for x in d.get(m, [])) if k] for c, d in src.items()}

    def ftop(f):
        """Структуры формулы по убыванию частоты: [(ключ, число)], дубли ключа сложены."""
        c = Counter()
        for s, n in fr.get(f, {}).get("top", []):
            if kc.get(s):
                c[kc[s]] += n
        return c.most_common()

    # 1. где ответ стоит по частоте (истинная формула)
    rows = []
    for m, (lk, li) in lists.items():
        f = AI[m][0]
        top = ftop(f)
        ks = [k for k, _ in top]
        new = [k for k in ks if k not in lk]
        base = lk[:25].index(ANS[m]) + 1 if ANS[m] in lk[:25] else 0
        rows.append(dict(m=m, seen=bool(seen.get(m, False)), base=base, isomers=fr.get(f, {}).get("isomers", 0),
                         frank=ks.index(ANS[m]) + 1 if ANS[m] in ks else 0, newrank=new.index(ANS[m]) + 1 if ANS[m] in new else 0,
                         inwide=ANS[m] in wide[m], lead_ok=bool(li) and li[0] == f))
    t = pd.DataFrame(rows)
    print(f"R1h, прогон {RUN.name}: молекул {len(t)}; частоты — первые {TOP} структур формулы")
    for nm, q in (("ответ в списке", t[t.base > 0]), ("ответа в списке нет", t[t.base == 0])):
        for sn in (False, True):
            g = q[q.seen == sn]
            print(f"   {nm}, генератор {'видел' if sn else 'не видел'}: {len(g)}; ответ в частотном топ-{TOP}: {(g.frank > 0).sum()}; "
                  f"место по частоте 1: {(g.frank == 1).sum()}, 2–5: {g.frank.between(2, 5).sum()}, 6–25: {g.frank.between(6, 25).sum()}, 26+: {(g.frank > 25).sum()}"
                  + (f"; первым новым: {(g.newrank == 1).sum()}, вторым новым: {(g.newrank == 2).sum()}, 3–5-м новым: {g.newrank.between(3, 5).sum()}" if nm.endswith("нет") else ""))

    # 2. правила вставки на 3-е место
    def run(rule, formula, skip=()):
        r = dict(n=0, ins=0, ret=[], down=0, d=0.0)
        for m, (lk, li) in lists.items():
            if m in skip or lib.get(m, 0.0) >= 0.9 or len(lk) < 2:
                continue
            f = AI[m][0] if formula == "true" else (li[0] if li else None)
            top = [k for k, _ in ftop(f)] if f else []
            new = [k for k in top if k not in lk]
            pick = rule(top, new, wide[m], lk, chan[m])
            r["n"] += 1
            if not pick:
                continue
            r["ins"] += 1
            nl = (lk[:2] + [pick] + lk[2:])[:25]
            b = 1 / (lk.index(ANS[m]) + 1) if ANS[m] in lk[:25] else 0.0
            a = 1 / (nl.index(ANS[m]) + 1) if ANS[m] in nl else 0.0
            if b == 0 and a > 0:
                r["ret"].append(m + ("*" if seen.get(m) else ""))
            r["down"] += a < b
            r["d"] += a - b
        return r

    rules = {
        "первый новый по частоте": lambda top, new, w, lk, ch: new[0] if new else None,
        "первый новый из частотного топ-2": lambda top, new, w, lk, ch: next((k for k in top[:2] if k not in lk), None),
        "первый новый из топ-2 ∩ широкий список": lambda top, new, w, lk, ch: next((k for k in top[:2] if k not in lk and k in w), None),
        "первый из двух первых новых ∩ широкий список": lambda top, new, w, lk, ch: next((k for k in new[:2] if k in w), None),
        "первый из пяти первых новых ∩ широкий список": lambda top, new, w, lk, ch: next((k for k in new[:5] if k in w), None),
        "первый новый из топ-10 ∩ широкий список": lambda top, new, w, lk, ch: next((k for k in top[:10] if k not in lk and k in w), None),
        # контроль без частот: первый новый кандидат собственных каналов базы (формула не используется)
        "контроль: первый новый канала PubChem базы": lambda top, new, w, lk, ch: next((k for k in ch["pubchem"] if k not in lk), None),
        "контроль: лидер канала PubChem, если он новый": lambda top, new, w, lk, ch: next((k for k in ch["pubchem"][:1] if k not in lk), None),
        "контроль: первый новый из base_tail": lambda top, new, w, lk, ch: next((k for k in ch["base_tail"] if k not in lk), None),
        "контроль: первый новый из engine2": lambda top, new, w, lk, ch: next((k for k in ch["engine2"] if k not in lk), None),
    }
    for formula in ("true", "leader"):
        print(f"\nформула — {'истинная' if formula == 'true' else 'лидера списка'} (возвраты: * — генератор видел структуру при обучении)")
        for nm, rule in rules.items():
            a, b = run(rule, formula), run(rule, formula, skip=("h_d76012",))
            print(f"   {nm:46s} строк {a['n']}, вставок {a['ins']:3d}, возвращено {len(a['ret'])} {a['ret']}, сдвинуто вниз {a['down']:3d}, "
                  f"ΔRR {a['d']:+.2f} | без h_d76012: возвращено {len(b['ret'])}, ΔRR {b['d']:+.2f}")

    # 3. утверждение разбора: тот же бюджет 25 — FPNet-25 против FPNet-23 + две самые частые (молекулы без ответа в списке, истинная формула)
    fp = {k.split(":", 1)[1]: [x for x, _ in v] for k, v in json.load(open(OUT.with_name("isomer_top50_r1h_nplike_true.json"))).items() if v}
    kc.update(P.keys_for([x for v in fp.values() for x in v]))
    print("\nбюджет 25 среди изомеров базы Tay, истинная формула, молекулы без ответа в списке:")
    for sn in (False, True):
        ms = [r["m"] for r in rows if r["base"] == 0 and r["seen"] == sn]
        res = Counter()
        hit = defaultdict(list)
        for m in ms:
            lk = lists[m][0]
            fk = [k for k in dict.fromkeys(kc.get(x) for x in fp.get(m, [])) if k]
            top = [k for k, _ in ftop(AI[m][0])]
            new = [k for k in top if k not in lk]
            for nm, c in (("FPNet-25", fk[:25]), ("FPNet-23 + 2 самые частые", fk[:23] + top[:2]), ("FPNet-23 + 2 самые частые новые", fk[:23] + new[:2]),
                          ("FPNet-20 + 5 самых частых новых", fk[:20] + new[:5]), ("25 самых частых новых", new[:25])):
                if ANS[m] in c:
                    res[nm] += 1
                    hit[nm].append(m)
        print(f"   генератор {'видел' if sn else 'не видел'}, молекул {len(ms)}: " + "; ".join(f"{k} — {v}" for k, v in res.items()))
        only = set(hit["FPNet-23 + 2 самые частые новые"]) - set(hit["FPNet-25"])
        print(f"      добавлены частотой сверх FPNet-25: {sorted(only)}")
    t.to_csv(P.ROOT / "artifacts/pseudo_h/nplike_freq_ranks.csv", index=False)


if __name__ == "__main__":
    tables() if sys.argv[1] == "tables" else evaluate()
