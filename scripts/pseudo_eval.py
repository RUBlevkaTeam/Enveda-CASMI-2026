"""Офлайн-оценка вариантов финального слияния E006 на псевдотесте (дамп кернела `prepare_kaggle_e006.py --pseudo`).

Повторяет финальный проход E006 (rerank_row оверлея E005–E007): слияние двух списков по ключу метрики
(1/(KRR + r) + ALPHA/(KRR + r)), перестановка групп одной формулы по GLACIER (ICE-член выключен), запасной ICEBERG,
если GLACIER нет; дозаполнение хвоста (safe_extend). Ключи, формулы и ключи метрики SMILES — из дампа, модули
перестановки gl_fuse / ice_fuse — их исходники из дампа (те же, что работают на Kaggle). Сначала сверка: контроль
и вариант кернела должны совпасть с сабмитами прогона побайтно; дальше — сетка вариантов, MRR@25 официальной метрикой
по всем молекулам и по вкладчикам MassBank (страты псевдотеста неравноценны).
Шаг 0 комбинатора изомеров (docs/isomer-combiner-plan.md §8): covered-only — перестановка групп формулы двигает только
членов со скором симулятора (_rerank_covered — исходник ячейки ноутбука prepare_kaggle_e006.GL_COVERED_CELL), fill —
пустая строка без Engine 2 получает OURS[:25]; отдельная таблица — относительно варианта кернела.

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


def covered_rerank():
    """_rerank_covered из ячейки, которую встраивает prepare_kaggle_e006 (--gl-covered-only): тот же код, что
    на Kaggle."""
    scripts = str(Path(__file__).resolve().parent)
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    from prepare_kaggle_e006 import GL_COVERED_CELL
    g = {"print": lambda *a, **k: None}
    exec(compile(GL_COVERED_CELL, "gl_covered_cell", "exec"), g)
    return g["_rerank_covered"]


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
        self.ms = {}
        self.ice_fuse = load_module("ice_fuse", dump["sources"]["ice_fuse"])
        self.covered = covered_rerank()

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
            ours_beta=0.0, ours_scope="none", ms_lam=0.0, ms_scope="none", covered=None, fill_ours=False):
        """Финальный список молекулы. ours_scope: 'none' | 'gap' (только без GLACIER и конечных ICE) | 'all'.
        ms_scope (скоры MSNet, вес ms_lam в перестановке групп одной формулы): 'none' | 'glacier' (слагаемым к GLACIER)
        | 'gap' (единственным пересчётом у молекул без GLACIER и ICE) | 'all' (везде).
        Шаг 0: covered — None | 'gl' (covered-only только у GLACIER) | 'final' (и у запасного ICE, как
        --gl-covered-only final; контроль ice_fallback=False — тоже covered, как ячейка оверлея); fill_ours — молекула
        без Engine 2 и без настоящих кандидатов (только 'CCO') получает OURS[:25] (только вариант, как ноутбук)."""
        alpha = self.c["ALPHA"] if alpha is None else alpha
        gl_lam = self.c["GL_LAM"] if gl_lam is None else gl_lam
        original = self.L["submission_reference.csv"][mid]
        first = [s for s in self.L["prefusion"].get(mid, []) if s and s != "CCO"]
        eng = self.L["engine"].get(mid, [])
        ours = self.L["ours"].get(mid, [])
        if not eng:
            if fill_ours and ice_fallback and ours and not [s for s in original if s.strip() and s.strip() != "CCO"]:
                return self.safe_extend(list(ours)[:25], []) or original
            return original
        ice = self.d["ice"].get(mid, {}) or {}
        gl = self.d["gl"].get(mid, {}) or {}
        base = [(first, 1.0), (eng, alpha)]
        cands, scores = self.fuse(base, window)
        gap = not gl and not self.finite(ice, cands)
        if ours and ours_beta > 0 and (ours_scope == "all" or (ours_scope == "gap" and gap)):
            cands, scores = self.fuse(base + [(ours, ours_beta)], window)
        keys = [self.key(s) for s in cands]; forms = [self.form(s) for s in cands]
        ms = self.ms.get(mid, {}) if ms_lam > 0 else {}
        if ice and gl:
            extra = [ms] if ms and ms_scope in ("glacier", "all") else []
            if covered:
                if extra or ice_lam_final:
                    raise ValueError("covered-only — один скор симулятора (без MSNet и ICE в финале)")
                o = self.covered(cands, keys, scores, forms, gl, gl_lam, tag="replay")
            else:
                o = self.gl_fuse.rerank_multi(cands, keys, scores, forms, [ice if ice_lam_final else {}, gl] + extra,
                                              [ice_lam_final or self.c["ICE_LAM"], gl_lam] + [ms_lam] * len(extra),
                                              top_n=len(cands))
            cands = [cands[i] for i in o]
        elif ms and not gl and ms_scope in ("gap", "all") and not self.finite(ice, cands):
            o = self.gl_fuse.rerank_multi(cands, keys, scores, forms, [ms], [ms_lam], top_n=len(cands))
            cands = [cands[i] for i in o]
        elif ice_fallback and ice and not gl and not (ours_scope == "gap" and gap and ours and ours_beta > 0):
            if covered == "final":
                o = self.covered(cands, keys, scores, forms, ice, self.c["ICE_LAM"], tag="replay_ice")
            else:
                o = self.ice_fuse.rerank(cands, keys, scores, forms, ice, lam=self.c["ICE_LAM"], top_n=len(cands))
            cands = [cands[i] for i in o]
        return self.safe_extend(cands[:25], cands[25:] + original) if cands else original

    def run(self, **kw):
        return {m: self.row(m, **kw) for m in self.L["submission_reference.csv"]}


def check_covered_identity(R: Replay) -> tuple[int, int]:
    """Тождество _rerank_covered при полном покрытии на реальных окнах дампа: окно слияния молекулы, сужённое до
    кандидатов со скором GLACIER (ICE), переставляется ровно как gl_fuse.rerank_multi(..., [{}, gl]) (ice_fuse.rerank).
    → (окон, сдвинутых позиций)."""
    n_win = n_moved = 0
    for mid in R.L["submission_reference.csv"]:
        first = [s for s in R.L["prefusion"].get(mid, []) if s and s != "CCO"]
        eng = R.L["engine"].get(mid, [])
        if not eng:
            continue
        cands, scores = R.fuse([(first, 1.0), (eng, R.c["ALPHA"])], 40)
        for sim, ref in ((R.d["gl"].get(mid) or {}, "gl"), (R.d["ice"].get(mid) or {}, "ice")):
            idx = [i for i, s in enumerate(cands) if R.finite(sim, [s])]
            if len(idx) < 2:
                continue
            c = [cands[i] for i in idx]
            k, sc, f = [R.key(s) for s in c], [scores[i] for i in idx], [R.form(s) for s in c]
            if ref == "gl":
                want = R.gl_fuse.rerank_multi(c, k, sc, f, [{}, sim], [R.c["ICE_LAM"], R.c["GL_LAM"]], top_n=len(c))
                got = R.covered(c, k, sc, f, sim, R.c["GL_LAM"], tag="identity")
            else:
                want = R.ice_fuse.rerank(c, k, sc, f, sim, lam=R.c["ICE_LAM"], top_n=len(c))
                got = R.covered(c, k, sc, f, sim, R.c["ICE_LAM"], tag="identity")
            assert got == want, f"covered-only при полном покрытии ≠ {ref} rerank: {mid}"
            n_win += 1
            n_moved += sum(a != b for a, b in enumerate(got))
    return n_win, n_moved


def e006_key(smiles: str):
    """Ключ метрики так, как его считает E006 (официальная метрика v14): стереохимия снимается до канонизации таутомера."""
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return Chem.MolToInchiKey(rdMolStandardize.TautomerEnumerator().Canonicalize(m))[:14]


KEY_CACHE: dict = {}


def score(preds: dict, answers: pd.DataFrame) -> pd.Series:
    ans = dict(zip(answers.molecule_id, answers.smiles))
    rr = reciprocal_ranks({m: preds[m] for m in ans}, ans, key_cache=KEY_CACHE)
    return pd.Series(rr).reindex(answers.molecule_id).fillna(0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--ms-scores", default=None, help="скоры MSNet {молекула: {SMILES: скор}} (casmi.msnet_infer)")
    args = ap.parse_args()
    dump = json.load(open(args.dump))
    answers = pd.read_csv(args.answers)
    bad = answers.smiles.astype(str).str.contains(r"\*|\|", regex=True)   # маркушевы структуры (R-группы) — не молекулы
    if bad.any():
        print(f"исключены ответы с R-группами: {answers.molecule_id[bad].tolist()}")
        answers = answers[~bad].reset_index(drop=True)
    R = Replay(dump)
    # ключи метрики: кандидаты — из дампа (функция E006), ответы — той же функцией (быстро и согласованно)
    KEY_CACHE.update({s: v["ident"][0] for s, v in dump["smiles"].items() if v.get("ident")})
    KEY_CACHE.update({s: e006_key(s) for s in answers.smiles})
    if args.ms_scores:
        R.ms = json.load(open(args.ms_scores))

    # сверка: контроль E004 (= ours0, окно 40, без запасного ICE) и вариант кернела должны совпасть побайтно; в дампе
    # сборки с шагом 0 (флаги — в consts) контроль идёт с covered-only (ячейка оверлея), вариант — ещё и с fill
    cov, fill = dump["consts"].get("GL_COVERED_ONLY"), bool(dump["consts"].get("FILL_EMPTY_OURS"))
    ctrl = R.run(ice_fallback=False, covered=cov)
    assert ctrl == {m: v for m, v in dump["lists"]["submission_e004_control.csv"].items()}, "контроль не воспроизведён"
    beta = dump["consts"].get("OURS_GAP_BETA") or 0.0
    kern0 = dict(ours_beta=beta, ours_scope="gap" if beta else "none")
    kern = R.run(**kern0, covered=cov, fill_ours=fill)
    mism = [m for m, v in kern.items() if v != dump["lists"]["submission.csv"][m]]
    assert not mism, f"вариант кернела не воспроизведён: {len(mism)} молекул, напр. {mism[:3]}"
    print("сверка: контроль и вариант кернела воспроизведены побайтно"
          + (f" (шаг 0 в дампе: covered-only {cov}, fill {fill})" if cov or fill else ""))
    n_win, n_moved = check_covered_identity(R)
    print(f"сверка covered-only: покрытая часть {n_win} окон (сдвинуто позиций {n_moved}) ≡ gl_fuse.rerank_multi / "
          "ice_fuse.rerank")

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
    variants["covered-only: GLACIER"] = dict(covered="gl")
    variants["covered-only: GLACIER + запасной ICE"] = dict(covered="final")
    variants["fill-empty OURS"] = dict(fill_ours=True)
    variants["covered-only + fill"] = dict(covered="final", fill_ours=True)
    if R.ms:
        for lam in (0.5, 1.0, 2.0):
            variants[f"MSNet к GLACIER λ {lam}"] = dict(ms_lam=lam, ms_scope="glacier")
        for lam in (0.5, 1.0, 2.0):
            variants[f"MSNet везде λ {lam}"] = dict(ms_lam=lam, ms_scope="all")
        variants["MSNet в пробелах λ 1"] = dict(ms_lam=1.0, ms_scope="gap")
        variants["c3 + MSNet к GLACIER λ 1"] = dict(ours_beta=1.0, ours_scope="gap", ms_lam=1.0, ms_scope="glacier")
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
    # шаг 0 относительно варианта кернела (без флагов шага 0): Δ, лучше/хуже, у скольких молекул сменился список / топ-1
    k_lists = R.run(**kern0)
    k_rr = score(k_lists, answers)
    rows = []
    l0 = {"covered-only (final)": dict(covered="final"), "covered-only (только GLACIER)": dict(covered="gl"),
          "fill-empty OURS": dict(fill_ours=True),
          "L0 = covered-only (final) + fill": dict(covered="final", fill_ours=True)}
    for name, kw in l0.items():
        lists = R.run(**kern0, **kw)
        rr = score(lists, answers)
        d = rr - k_rr
        rows.append(dict(variant=name, mrr=rr.mean(), delta=rr.mean() - k_rr.mean(), better=int((d > 1e-9).sum()),
                         worse=int((d < -1e-9).sum()), changed=sum(lists[m] != k_lists[m] for m in lists),
                         changed_top1=sum(lists[m][:1] != k_lists[m][:1] for m in lists),
                         who=", ".join(f"{m} {x:+.3f}" for m, x in zip(answers.molecule_id, d) if abs(x) > 1e-9)))
    print(f"шаг 0 относительно варианта кернела {kern0} (MRR {k_rr.mean():.4f}):")
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    for src in ("prefusion", "engine", "pubchem", "ours"):
        ans = dict(zip(answers.molecule_id, answers.smiles))
        rr = reciprocal_ranks({m: R.L[src].get(m, []) or ["C"] for m in ans}, ans, max_rank=100, key_cache=KEY_CACHE)
        print(f"источник {src}: ответ в списке у {np.mean([v > 0 for v in rr.values()]):.3f}, MRR {np.mean(list(rr.values())):.4f}")


if __name__ == "__main__":
    main()
