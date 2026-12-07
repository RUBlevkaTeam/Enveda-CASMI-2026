"""Локализация правки на псевдотестах со слепым выбором родителя из train (EXPERIMENTS §153).

  .venv/bin/python scripts/modloc_pseudo.py struct            # таблица структур train: ключ, SMILES, масса → modloc/train_struct.parquet
  .venv/bin/python scripts/modloc_pseudo.py parents h|tln     # родители: спектры train со сдвигом массы одной правки и мод. косинусом ≥ 0.6
  .venv/bin/python scripts/modloc_pseudo.py eval h|tln        # достижимость ответа правкой родителя и его место среди вариантов

Родитель выбирается только по спектру: структура train, масса которой отличается от массы запроса на сдвиг одного правила
casmi.gen3.edits, модифицированный косинус со спектром запроса той же группы аддуктов ≥ 0.6 при ≥ 6 совпавших пиках; первые 5 по сходству.
Ответ запроса среди родителей исключён (по InChIKey14). Варианты правки каждого родителя ранжируются локализацией (casmi.modloc),
объяснением пиков фрагментами кандидата и их суммой; объединённый список по всем родителям — по сумме z с весом сходства родителя.
"""
import pickle
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = Path("/mnt/raid/ashot/gen/modloc")
TRAIN = ROOT / "data/train.parquet"
SETS = {"h": ("artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet", {"": "artifacts/pseudo_h/answers.csv"}, "artifacts/pseudo_h/run2"),
        "tln": ("artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet",
                {"r1t_": "artifacts/pseudo_e180/answers.csv", "r1l_": "artifacts/pseudo_light/answers.csv", "r1n_": "artifacts/pseudo/answers.csv"},
                "artifacts/x1/fork_pseudo_v3_full"),
        "k": ("artifacts/kaggle/casmi_fork_pseudo_k/fpz_test.parquet", {"": "artifacts/pseudo_k/answers.csv"}, "artifacts/pseudo_k/run")}
TAU, MIN_PEAKS, TOPK, TOL = 0.6, 6, 5, 0.004
G = {}


def _quiet():
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")


def struct():
    import pyarrow.parquet as pq
    from casmi import tnet
    from casmi.e1 import chem
    f = pq.ParquetFile(TRAIN)
    parts = []
    for i in range(f.metadata.num_row_groups):
        t = f.read_row_group(i, columns=["inchikey14", "normalized_smiles", "adduct", "precursor_mz", "ingest_lib"]).to_pandas()
        t = t[t.adduct.isin(list(tnet.GROUPS))]
        t["mass"] = chem.neutral_mass(t.precursor_mz.to_numpy(), t.adduct.to_numpy())
        parts.append(t.groupby("inchikey14").agg(smiles=("normalized_smiles", "first"), mass=("mass", "median"), lib=("ingest_lib", "first"), n=("mass", "size")))
        print("группа", i, len(parts[-1]), flush=True)
    s = pd.concat(parts).reset_index().groupby("inchikey14").agg(smiles=("smiles", "first"), mass=("mass", "median"), lib=("lib", "first"), n=("n", "sum"))
    OUT.mkdir(parents=True, exist_ok=True)
    s.reset_index().to_parquet(OUT / "train_struct.parquet", index=False)
    print("структур train с аддуктами групп:", len(s), s.lib.value_counts().head(6).to_dict())


def load_set(which):
    from casmi import tnet
    test_p, ans_files, run = SETS[which]
    test = pd.read_parquet(ROOT / test_p)
    ans = {}
    for pre, fn in ans_files.items():
        t = pd.read_csv(ROOT / fn)
        ans.update({f"{pre}{m}": s for m, s in zip(t.molecule_id, t.smiles)})
    mols = tnet.build_mols(test)
    return test, ans, mols, ROOT / run


def deltas():
    from casmi.gen3 import edits
    return sorted({round(edits.delta_mass(d), 4) for _, d in edits.R1.values()})


def _scan(i):
    """Одна группа строк train: мод. косинус спектров структур-кандидатов с запросами. → {(запрос, ключ, Δ): (сходство, пиков, спектр)}"""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from casmi import tnet
    need, Q = G["need"], G["Q"]
    f = pq.ParquetFile(TRAIN)
    light = f.read_row_group(i, columns=["inchikey14", "adduct"])
    keys, ads = light.column(0).to_pylist(), light.column(1).to_pylist()
    idx = [j for j, (k, a) in enumerate(zip(keys, ads)) if k in need and a in tnet.GROUPS]
    if not idx:
        return {}
    heavy = f.read_row_group(i, columns=["precursor_mz", "ms2_mzs", "ms2_normalized_intensities", "collision_energy_orig"]).take(pa.array(idx))
    pm, mz, it, ce = (heavy.column(c).to_pylist() for c in range(4))
    out = {}
    for j, p, a, b, c in zip(idx, pm, mz, it, ce):
        k, g = keys[j], tnet.GROUPS[ads[j]]
        sp = None
        for qid, d in need[k]:
            ys = Q[qid].get(g)
            if not ys:
                continue
            if sp is None:
                sp = tnet.clean_peaks(a, b, float(p))
            best = max((tnet.modcos(sp, y, d) for y in ys[:4]), key=lambda r: r[0])
            if best[1] < MIN_PEAKS or best[0] < TAU:
                continue
            e = out.setdefault((qid, k, d), dict(sim=0.0, n=0, g=g, spec=[]))
            e["spec"].append((best[0], sp[0].astype(np.float32), sp[1].astype(np.float32), str(c)))
            if best[0] > e["sim"]:
                e["sim"], e["n"] = best[0], best[1]
    for e in out.values():
        e["spec"] = sorted(e["spec"], key=lambda x: -x[0])[:4]
    return out


def parents(which):
    from casmi.e1 import chem
    _quiet()
    test, ans, mols, _ = load_set(which)
    S = pd.read_parquet(OUT / "train_struct.parquet").sort_values("mass").reset_index(drop=True)
    mass = S.mass.to_numpy()
    akey = {}
    from rdkit import Chem
    for m, s in ans.items():
        x = Chem.MolFromSmiles(s)
        akey[m] = Chem.MolToInchiKey(x)[:14] if x is not None else None
    need = defaultdict(list)
    ds_ = deltas()
    n_q = 0
    for qid, mo in mols.items():
        if qid not in ans or not np.isfinite(mo.mass) or not mo.spec:
            continue
        n_q += 1
        for d in ds_:
            lo, hi = np.searchsorted(mass, mo.mass - d - TOL), np.searchsorted(mass, mo.mass - d + TOL)
            for k in S.inchikey14.values[lo:hi]:
                if k != akey[qid]:
                    need[k].append((qid, d))
    print(f"запросов {n_q}, структур-кандидатов в родители {len(need)}, пар (структура, запрос) {sum(len(v) for v in need.values())}", flush=True)
    G["need"], G["Q"] = dict(need), {q: mo.spec for q, mo in mols.items()}
    res = {}
    with Pool(7) as pool:
        for i, r in enumerate(pool.imap_unordered(_scan, range(21)), 1):
            for key, e in r.items():
                o = res.get(key)
                if o is None:
                    res[key] = e
                else:
                    o["spec"] = sorted(o["spec"] + e["spec"], key=lambda x: -x[0])[:4]
                    if e["sim"] > o["sim"]:
                        o["sim"], o["n"] = e["sim"], e["n"]
            print(f"   групп строк {i}/21, найдено пар {len(res)}", flush=True)
    smi = dict(zip(S.inchikey14, S.smiles))
    lib = dict(zip(S.inchikey14, S.lib))
    by_q = defaultdict(list)
    for (qid, k, d), e in res.items():
        by_q[qid].append(dict(key=k, smiles=smi[k], lib=lib[k], delta=d, **e))
    by_q = {q: sorted(v, key=lambda x: -x["sim"])[:TOPK] for q, v in by_q.items()}
    pickle.dump(by_q, open(OUT / f"parents_{which}.pkl", "wb"))
    print(f"запросов с родителем: {len(by_q)} из {n_q}; родителей на запрос (медиана) {np.median([len(v) for v in by_q.values()]) if by_q else 0}")


def _init_eval(which):
    _quiet()
    test, ans, mols, run = load_set(which)
    G.update(ans=ans, mols=mols)


def _eval_one(job):
    from rdkit import Chem
    from casmi import fragments as FR
    from casmi import modloc as ML
    from casmi.e1 import chem
    qid, pars = job
    x = Chem.MolFromSmiles(G["ans"][qid])
    std = chem.standardize_smiles(Chem.MolToSmiles(x)) if x is not None else None
    akey = chem.raw_key(std) if std else None
    mo = G["mols"][qid]
    rows, pool = [], {}

    def z(v):
        v = np.asarray(v, float)
        return (v - v.mean()) / (v.std() + 1e-9) if len(v) > 1 else np.zeros(len(v))

    for pi, p in enumerate(pars):
        try:
            mol, vs = ML.variants(p["smiles"], p["delta"])
        except Exception:
            mol, vs = None, []
        keys = [v["key"] for v in vs]
        row = dict(q=qid, pi=pi, lib=p["lib"], sim=p["sim"], delta=p["delta"], n_var=len(vs), hit=akey in keys, group=p["g"])
        if mol is not None and vs:
            qs = mo.spec.get(p["g"], [])[:4]
            prs = [((np.asarray(s[1], float), np.asarray(s[2], float)), y) for s in p["spec"] for y in qs]
            pol = 1 if p["g"].startswith("p") else -1
            sc = None
            if p["g"] in ("pH", "nH"):
                r = ML.atom_scores(mol, prs, p["delta"], pol)
                if r is not None:
                    sc = np.asarray(ML.rank_variants(vs, r[0]), float)
            ex = np.array([np.nanmean([FR.explain(v["smiles"], y[0], y[1] ** 2, pol)[2] for y in qs]) if qs else 0.0 for v in vs])
            ex = np.nan_to_num(ex, nan=0.0)
            comb = (z(sc) if sc is not None else 0.0) + 0.5 * z(ex)

            def place(s):
                i = keys.index(akey)
                return float(1 + (s > s[i]).sum() + 0.5 * ((s == s[i]).sum() - 1))

            if row["hit"]:
                row.update(p_loc=place(sc) if sc is not None else np.nan, p_ex=place(ex), p_comb=place(comb))
            for k, v, c in zip(keys, vs, comb):                       # объединённый список: лучший балл варианта с весом сходства родителя
                s = float(c) + 2.0 * p["sim"]
                if k not in pool or s > pool[k][0]:
                    pool[k] = (s, v["smiles"])
        rows.append(row)
    order = sorted(pool, key=lambda k: -pool[k][0])
    return dict(q=qid, akey=akey, rows=rows, pool_n=len(order), pool_rank=order.index(akey) + 1 if akey in order else 0,
                top=[(k, pool[k][1]) for k in order[:25]])


def evaluate(which):
    _quiet()
    by_q = pickle.load(open(OUT / f"parents_{which}.pkl", "rb"))
    test, ans, mols, run = load_set(which)
    with Pool(12, initializer=_init_eval, initargs=(which,)) as pool:
        R = list(pool.imap_unordered(_eval_one, list(by_q.items()), chunksize=2))
    pickle.dump(R, open(OUT / f"eval_{which}.pkl", "wb"))
    rows = pd.DataFrame([r for x in R for r in x["rows"]])
    Q = pd.DataFrame([dict(q=x["q"], akey=x["akey"], pool_n=x["pool_n"], pool_rank=x["pool_rank"]) for x in R])
    # есть ли ответ в итоговом списке базы (стандартный InChIKey14 без стерео)
    from rdkit import Chem
    from casmi.e1 import chem
    sub = pd.read_csv(run / "submission.csv", dtype=str, keep_default_na=False)
    kc = {}

    def rk(s):
        if s not in kc:
            std = chem.standardize_smiles(s)
            kc[s] = chem.raw_key(std) if std else None
        return kc[s]

    base = {}
    for m, v in zip(sub.molecule_id.astype(str), sub.smiles):
        ks = [rk(s) for s in v.split(";")]
        base[m] = ks
    Q["base_rank"] = [(base[q].index(a) + 1 if a in base.get(q, []) else 0) for q, a in zip(Q.q, Q.akey)]
    Q["set"] = Q.q.str.slice(0, 3) if which == "tln" else "R1h"
    n_all = sum(1 for q in mols if q in ans)
    print(f"набор {which}: молекул {n_all}, с родителем {len(Q)}; пар (запрос, родитель) {len(rows)}, родители по библиотекам: {rows.lib.value_counts().head(5).to_dict()}")
    for s, q in Q.groupby("set"):
        hit = q[q.pool_rank > 0]
        new = hit[hit.base_rank == 0]
        print(f"  {s}: с родителем {len(q)}; ответ достижим правкой одного из первых {TOPK} родителей: {len(hit)} "
              f"(из них ответа нет в списке базы: {len(new)}; в списке не первым: {int((hit.base_rank > 1).sum())}; первым: {int((hit.base_rank == 1).sum())})")
        if len(hit):
            print(f"     место ответа в объединённом списке продуктов: 1-е {int((hit.pool_rank == 1).sum())}, 2–3 {int(hit.pool_rank.between(2, 3).sum())}, "
                  f"4–10 {int(hit.pool_rank.between(4, 10).sum())}, 11+ {int((hit.pool_rank > 10).sum())}; продуктов на запрос (медиана) {hit.pool_n.median():.0f}")
        if len(new):
            print(f"     те, которых нет в списке базы: {[(r.q, int(r.pool_rank), int(r.pool_n)) for r in new.itertuples()]}")
    h = rows[rows.hit]
    if len(h):
        rnd = np.mean([np.mean(1 / np.arange(1, n + 1)) for n in h.n_var])
        print(f"  пары с достижимым ответом: {len(h)}, вариантов (медиана) {h.n_var.median():.0f}; случайно MRR {rnd:.3f}; "
              f"локализация {np.nanmean(1 / h.p_loc):.3f} (первым {np.nanmean(h.p_loc <= 1):.2f}); объяснение {np.mean(1 / h.p_ex):.3f} "
              f"(первым {np.mean(h.p_ex <= 1):.2f}); сумма {np.mean(1 / h.p_comb):.3f} (первым {np.mean(h.p_comb <= 1):.2f})")
        big = h[h.n_var >= 10]
        if len(big):
            print(f"     при ≥ 10 вариантах: пар {len(big)}, случайно первым {np.mean(1 / big.n_var):.2f}; сумма первым {np.mean(big.p_comb <= 1):.2f}, "
                  f"в первых 3 {np.mean(big.p_comb <= 3):.2f}")
    rows.to_csv(OUT / f"eval_rows_{which}.csv", index=False)
    Q.to_csv(OUT / f"eval_q_{which}.csv", index=False)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "struct":
        struct()
    elif cmd == "parents":
        parents(sys.argv[2])
    else:
        evaluate(sys.argv[2])
