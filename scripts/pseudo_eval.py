"""Офлайн-оценка вариантов финального слияния E006 на псевдотесте (дамп кернела `prepare_kaggle_e006.py --pseudo`).

Повторяет финальный проход E006 (rerank_row оверлея E005–E007): слияние двух списков по ключу метрики
(1/(KRR + r) + ALPHA/(KRR + r)), перестановка групп одной формулы по GLACIER (ICE-член выключен), запасной ICEBERG,
если GLACIER нет; дозаполнение хвоста (safe_extend). Ключи, формулы и ключи метрики SMILES — из дампа, модули
перестановки gl_fuse / ice_fuse — их исходники из дампа (те же, что работают на Kaggle). Сначала сверка: контроль
и вариант кернела должны совпасть с сабмитами прогона побайтно; дальше — сетка вариантов, MRR@25 официальной метрикой
по всем молекулам и по вкладчикам MassBank (страты псевдотеста неравноценны).

  python scripts/pseudo_eval.py --dump pseudo_dump.json --answers answers.csv
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.metric import reciprocal_ranks


def load_module(name: str, src: str):
    d = Path(tempfile.mkdtemp())
    (d / f"{name}.py").write_text(src)
    spec = importlib.util.spec_from_file_location(name, d / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class Replay:
    def __init__(self, dump: dict):
        self.d = dump
        self.L = dump["lists"]
        self.S = dump["smiles"]
        self.c = dump["consts"]
        for stub in ("torch",):                 # модули перестановки импортируют лишнее только в функциях запуска
            sys.modules.setdefault(stub, types.ModuleType(stub))
        self.gl_fuse = load_module("gl_fuse", dump["sources"]["gl_fuse"])
        self.ice_fuse = load_module("ice_fuse", dump["sources"]["ice_fuse"])

    def ident(self, s):
        v = self.S.get(s, {}).get("ident")
        return None if v is None else json.dumps(v)

    def key(self, s):
        return self.S.get(s, {}).get("key") or s

    def form(self, s):
        return self.S.get(s, {}).get("formula") or s

    def fuse(self, lists_weights, limit):
        """metric_fusion E006 на любом числе списков: один голос на ключ метрики в каждом списке."""
        scores, reps = {}, {}
        for cands, w in lists_weights:
            seen = set()
            for c in cands:
                k = self.ident(c)
                if k is None or k in seen:
                    continue
                seen.add(k)
                scores[k] = scores.get(k, 0.0) + w / (self.c["KRR"] + len(seen))
                reps.setdefault(k, c)
        order = sorted(scores, key=lambda k: -scores[k])[:limit]
        return [reps[k] for k in order], [scores[k] for k in order]

    def safe_extend(self, original, extra, limit=25):
        out, seen = [], set()
        for s in list(original) + list(extra):
            s = str(s).strip(); k = self.ident(s)
            if k is not None and k not in seen:
                seen.add(k); out.append(s)
                if len(out) == limit:
                    break
        return out

    def finite(self, scores, cands):
        n = 0
        for s in cands:
            v = scores.get(s, scores.get(self.key(s)))
            try:
                n += v is not None and np.isfinite(float(v))
            except (TypeError, ValueError):
                pass
        return n

    def row(self, mid, *, window=40, ice_fallback=True, alpha=None, gl_lam=None, ice_lam_final=0.0,
            ours_beta=0.0, ours_scope="none"):
        """Финальный список молекулы. ours_scope: 'none' | 'gap' (только без GLACIER и конечных ICE) | 'all'."""
        alpha = self.c["ALPHA"] if alpha is None else alpha
        gl_lam = self.c["GL_LAM"] if gl_lam is None else gl_lam
        original = self.L["submission_reference.csv"][mid]
        first = [s for s in self.L["prefusion"].get(mid, []) if s and s != "CCO"]
        eng = self.L["engine"].get(mid, [])
        if not eng:
            return original
        ice = self.d["ice"].get(mid, {}) or {}
        gl = self.d["gl"].get(mid, {}) or {}
        ours = self.L["ours"].get(mid, [])
        base = [(first, 1.0), (eng, alpha)]
        cands, scores = self.fuse(base, window)
        gap = not gl and not self.finite(ice, cands)
        if ours and ours_beta > 0 and (ours_scope == "all" or (ours_scope == "gap" and gap)):
            cands, scores = self.fuse(base + [(ours, ours_beta)], window)
        keys = [self.key(s) for s in cands]; forms = [self.form(s) for s in cands]
        if ice and gl:
            o = self.gl_fuse.rerank_multi(cands, keys, scores, forms, [ice if ice_lam_final else {}, gl],
                                          [ice_lam_final or self.c["ICE_LAM"], gl_lam], top_n=len(cands))
            cands = [cands[i] for i in o]
        elif ice_fallback and ice and not gl and not (ours_scope == "gap" and gap and ours and ours_beta > 0):
            o = self.ice_fuse.rerank(cands, keys, scores, forms, ice, lam=self.c["ICE_LAM"], top_n=len(cands))
            cands = [cands[i] for i in o]
        return self.safe_extend(cands[:25], cands[25:] + original) if cands else original

    def run(self, **kw):
        return {m: self.row(m, **kw) for m in self.L["submission_reference.csv"]}


def score(preds: dict, answers: pd.DataFrame) -> pd.Series:
    ans = dict(zip(answers.molecule_id, answers.smiles))
    rr = reciprocal_ranks({m: preds[m] for m in ans}, ans)
    return pd.Series(rr).reindex(answers.molecule_id).fillna(0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--answers", required=True)
    args = ap.parse_args()
    dump = json.load(open(args.dump))
    answers = pd.read_csv(args.answers)
    R = Replay(dump)

    # сверка: контроль E004 (= ours0, окно 40, без запасного ICE) и вариант кернела должны совпасть побайтно
    ctrl = R.run(ice_fallback=False)
    assert ctrl == {m: v for m, v in dump["lists"]["submission_e004_control.csv"].items()}, "контроль не воспроизведён"
    beta = dump["consts"].get("OURS_GAP_BETA") or 0.0
    kern = R.run(ours_beta=beta, ours_scope="gap" if beta else "none")
    mism = [m for m, v in kern.items() if v != dump["lists"]["submission.csv"][m]]
    assert not mism, f"вариант кернела не воспроизведён: {len(mism)} молекул, напр. {mism[:3]}"
    print("сверка: контроль и вариант кернела воспроизведены побайтно")

    strata = answers.contributor.where(answers.contributor.isin(["EAWAG", "MLU"]), "other")
    variants = {"E006 (ours0)": dict(), "E004 (без запасного ICE)": dict(ice_fallback=False),
                "окно 80": dict(window=80)}
    for b in (0.5, 1.0, 2.0):
        variants[f"A4P в пробелах β {b}"] = dict(ours_beta=b, ours_scope="gap")
    for b in (0.2, 0.39, 1.0):
        variants[f"A4P везде β {b}"] = dict(ours_beta=b, ours_scope="all")
    for a in (0.3, 1.0):
        variants[f"ALPHA {a}"] = dict(alpha=a)
    for g in (0.5, 2.0):
        variants[f"GL λ {g}"] = dict(gl_lam=g)
    variants["ICE+GL в финале"] = dict(ice_lam_final=1.0)
    rows, base_rr = [], None
    for name, kw in variants.items():
        rr = score(R.run(**kw), answers)
        if base_rr is None:
            base_rr = rr
        d = rr - base_rr
        rows.append(dict(variant=name, mrr=rr.mean(), top1=(rr == 1).mean(), in25=(rr > 0).mean(),
                         better=int((d > 1e-9).sum()), worse=int((d < -1e-9).sum()),
                         **{f"mrr_{s}": rr[strata.values == s].mean() for s in ("EAWAG", "MLU", "other")}))
    print(f"псевдотест: {len(answers)} молекул; страты EAWAG {int((strata == 'EAWAG').sum())}, "
          f"MLU {int((strata == 'MLU').sum())}, прочие {int((strata == 'other').sum())}")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    gap = sum(1 for m in answers.molecule_id
              if not dump["gl"].get(m) and not R.finite(dump["ice"].get(m, {}) or {}, R.L["submission_reference.csv"][m]))
    print(f"молекул без GLACIER и конечных ICE: {gap}")
    for src in ("prefusion", "engine", "pubchem", "ours"):
        ans = dict(zip(answers.molecule_id, answers.smiles))
        rr = reciprocal_ranks({m: R.L[src].get(m, []) or ["C"] for m in ans}, ans, max_rank=100)
        print(f"источник {src}: ответ в списке у {np.mean([v > 0 for v in rr.values()]):.3f}, MRR {np.mean(list(rr.values())):.4f}")


if __name__ == "__main__":
    main()
