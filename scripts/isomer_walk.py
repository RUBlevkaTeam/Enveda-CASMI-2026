"""Пилот локального поиска изомеров (EXPERIMENTS §137; идея из внешнего разбора §125, arXiv 2610.23617).

  .venv/bin/python scripts/isomer_walk.py run --jobs 12 [--limit 60] [--seeds 15] [--cap 1500] [--beam 10]
  .venv/bin/python scripts/isomer_walk.py report

Вопрос: если ответа нет в PubChem (класс 3), достигает ли его перестройка связей из лучших по FPNet изомеров PubChem той же формулы
и на каком месте по f·z он окажется среди всего порождённого? Набор — R1h (333 молекулы, верная формула, FPNet H: z из
artifacts/pseudo_h/fpz, первые 300 изомеров PubChem по f·z из isomer_top300_r1h_true.json). Ответ из стартового множества удаляется.

Ходы (все сохраняют брутто-формулу и валентности; молекула кекулизована, водороды неявные):
  swap  — две одинарные неароматические связи a–b, c–d → a–c, b–d либо a–d, b–c;
  move  — заместитель b переносится с a на атом c, у которого есть H (a–b + c–H → a–H + c–b);
  shift — двойная связь a=b становится одинарной, одинарная c–d (у обоих есть H) — двойной.
Раунд 1 — соседи S лучших стартовых структур; раунд 2 — соседи B лучших по f·z структур раунда 1.
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "artifacts/pseudo_h/isomer_walk"
TOPS = Path("/mnt/raid/ashot/gen/pcrank_check/isomer_top300_r1h_true.json")
G = {}


def init():
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    q = pd.read_parquet(ROOT / "artifacts/pseudo_h/fpz/fpz_queries.parquet")
    zf = np.load(ROOT / "artifacts/pseudo_h/fpz/fpz_all.npz", allow_pickle=False)
    zmap = dict(zip(zf["gid"].tolist(), zf["z"]))
    G["z"] = {n: zmap[int(g)].astype(np.float32) for n, g in zip(q.name, q.gid)}
    G["fpb"] = np.load(ROOT / "artifacts/x1/pool_fpbits/fp_bits.npy", allow_pickle=False).astype(np.int64)
    a = pd.read_csv(ROOT / "artifacts/pseudo_h/answers.csv")
    G["ans"] = {f"r1h:{m}": (s, k, r) for m, s, k, r in zip(a.molecule_id, a.smiles, a.metric_key, a.ik14)}
    G["tops"] = json.load(open(TOPS))


def prep(smiles):
    """Кекулизованная молекула без стереохимии и явных водородов (водороды пересчитываются после правок)."""
    from rdkit import Chem
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    arom = {b.GetIdx() for b in m.GetBonds() if b.GetIsAromatic()}
    if any(a.GetFormalCharge() or a.GetNumRadicalElectrons() for a in m.GetAtoms()):
        return None                      # заряженные формы в пилоте не трогаем
    try:
        Chem.Kekulize(m, clearAromaticFlags=True)
    except Exception:
        return None
    for a in m.GetAtoms():
        a.SetNumExplicitHs(0)
        a.SetNoImplicit(False)
    try:
        Chem.SanitizeMol(m, Chem.SANITIZE_ALL ^ Chem.SANITIZE_SETAROMATICITY)
    except Exception:
        return None
    return m, arom


def neighbours(smiles, cap, rng):
    """Канонические SMILES соседей одной структуры (не больше cap, случайная подвыборка ходов)."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    p = prep(smiles)
    if p is None:
        return set()
    m, arom = p
    form = CalcMolFormula(m)
    S, D = Chem.BondType.SINGLE, Chem.BondType.DOUBLE
    single = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m.GetBonds() if b.GetBondType() == S and b.GetIdx() not in arom]
    double = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx()) for b in m.GetBonds() if b.GetBondType() == D and b.GetIdx() not in arom]
    hs = [a.GetTotalNumHs() for a in m.GetAtoms()]
    moves = []
    for i, (a, b) in enumerate(single):
        for c, d in single[i + 1:]:
            if len({a, b, c, d}) == 4:
                moves.append(("swap", a, b, c, d))
                moves.append(("swap", a, b, d, c))
    for a, b in single:
        for x, y in ((a, b), (b, a)):
            for c in range(m.GetNumAtoms()):
                if hs[c] > 0 and c not in (x, y) and m.GetBondBetweenAtoms(y, c) is None:
                    moves.append(("move", x, y, c, -1))
    for a, b in double:
        for c, d in single:
            if hs[c] > 0 and hs[d] > 0 and {a, b} != {c, d}:
                moves.append(("shift", a, b, c, d))
    if len(moves) > cap:
        moves = rng.sample(moves, cap)
    out = set()
    for kind, a, b, c, d in moves:
        rw = Chem.RWMol(m)
        try:
            if kind == "swap":
                if rw.GetBondBetweenAtoms(a, c) is not None or rw.GetBondBetweenAtoms(b, d) is not None:
                    continue
                rw.RemoveBond(a, b)
                rw.RemoveBond(c, d)
                rw.AddBond(a, c, S)
                rw.AddBond(b, d, S)
            elif kind == "move":
                rw.RemoveBond(a, b)
                rw.AddBond(c, b, S)
            else:
                rw.GetBondBetweenAtoms(a, b).SetBondType(S)
                rw.GetBondBetweenAtoms(c, d).SetBondType(D)
            x = rw.GetMol()
            Chem.SanitizeMol(x)
            if len(Chem.GetMolFrags(x)) != 1 or CalcMolFormula(x) != form:
                continue
            out.add(Chem.MolToSmiles(x))
        except Exception:
            continue
    return out


def raw_key(s):
    from rdkit import Chem
    m = Chem.MolFromSmiles(s)
    return Chem.MolToInchiKey(m)[:14] if m is not None else None


def metric_key(s):
    from rdkit import Chem
    from rdkit.Chem.MolStandardize import rdMolStandardize
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    try:
        return Chem.MolToInchiKey(rdMolStandardize.TautomerEnumerator().Canonicalize(m))[:14]
    except Exception:
        return None


def fz(smiles, z):
    from casmi.e1.chem import raw_fingerprint
    f = raw_fingerprint(smiles)
    return None if f is None else float(f[G["fpb"]].astype(np.float32) @ z)


def work(job):
    name, n_seeds, cap, beam = job
    t0 = time.time()
    rng = random.Random(hash(name) & 0xFFFF)
    z, (a_smi, a_metric, a_raw) = G["z"][name], G["ans"][name]
    top = G["tops"].get(name) or []
    pc = [(s, v, raw_key(s)) for s, v in top]
    in_pc = next((i + 1 for i, (_, _, k) in enumerate(pc) if k == a_raw), 0)
    pc = [(s, v, k) for s, v, k in pc if k != a_raw]
    seeds = []
    for s, v, k in pc:                       # стартовые: лучшие по f·z, без ответа и его таутомеров
        if len(seeds) >= n_seeds:
            break
        if metric_key(s) != a_metric:
            seeds.append((s, v, k))
    if not seeds:
        return dict(name=name, skip="нет стартовых")
    a_fz = fz(a_smi, z)
    pc_keys = {k for _, _, k in pc}
    res = dict(name=name, in_pc_rank=in_pc, n_pc=len(pc), n_seeds=len(seeds), ans_fz=a_fz, seed_fz_max=seeds[0][1],
               heavy=len([c for c in a_smi if c.isalpha() and c.isupper()]))
    gen, frontier = {}, [s for s, _, _ in seeds]
    for rnd in (1, 2):
        new = set()
        for s in frontier:
            new |= neighbours(s, cap, rng)
        fresh = []
        for s in new:
            if s in gen:
                continue
            k = raw_key(s)
            if k is None or k in pc_keys:
                continue
            v = fz(s, z)
            if v is None:
                continue
            gen[s] = (v, k)
            fresh.append((v, s))
        order = sorted(gen.items(), key=lambda kv: -kv[1][0])
        hit = next((i for i, (s, (v, k)) in enumerate(order) if k == a_raw), None)
        if hit is None:                      # таутомер ответа: ключ метрики у первых 200 по f·z
            hit = next((i for i, (s, _) in enumerate(order[:200]) if metric_key(s) == a_metric), None)
        res[f"n_gen{rnd}"] = len(gen)
        res[f"reach{rnd}"] = hit is not None
        if hit is not None:
            v = order[hit][1][0]
            res[f"rank_gen{rnd}"] = hit + 1
            res[f"rank_all{rnd}"] = hit + 1 + sum(1 for _, pv, _ in pc if pv > v)      # среди порождённых и изомеров PubChem вместе
        res[f"gen_fz_max{rnd}"] = order[0][1][0] if order else None
        res[f"gen_above_ans{rnd}"] = sum(1 for _, (v, _) in order if a_fz is not None and v > a_fz)
        frontier = [s for v, s in sorted(fresh, reverse=True)[:beam]]
        if not frontier:
            break
    res["pc_above_ans"] = sum(1 for _, pv, _ in pc if a_fz is not None and pv > a_fz)
    res["seconds"] = round(time.time() - t0, 1)
    return res


def run(a):
    from multiprocessing import Pool
    init()
    OUT.mkdir(parents=True, exist_ok=True)
    cls = pd.read_csv(ROOT / "artifacts/pseudo_h/noans_gate_table.csv")
    cls = dict(zip("r1h:" + cls.m[cls["sub"] == "r1h"], cls.cls[cls["sub"] == "r1h"]))
    names = [n for n in G["z"] if n in G["ans"] and len(G["tops"].get(n) or []) >= 2]
    names.sort(key=lambda n: ({"N": 0, "T": 1, "L": 2}.get(cls.get(n), 3), n))     # сначала списки без ответа
    if a.limit:
        names = names[:a.limit]
    print("молекул", len(names), {c: sum(cls.get(n) == c for n in names) for c in "NTL"}, flush=True)
    rows, t0 = [], time.time()
    with Pool(a.jobs, initializer=init) as pool:
        for i, r in enumerate(pool.imap_unordered(work, [(n, a.seeds, a.cap, a.beam) for n in names])):
            r["cls"] = cls.get(r["name"], "")
            rows.append(r)
            if (i + 1) % 10 == 0 or i + 1 == len(names):
                pd.DataFrame(rows).to_csv(OUT / f"walk_{a.tag}.csv", index=False)
                print(i + 1, "из", len(names), f"{time.time() - t0:.0f} с", flush=True)
    report(a)


def report(a):
    d = pd.read_csv(OUT / f"walk_{a.tag}.csv")
    d = d[d.get("skip").isna()] if "skip" in d else d
    print(f"молекул {len(d)}; изомеров PubChem (≤ 300) медиана {d.n_pc.median():.0f}; ответ был среди них у {(d.in_pc_rank > 0).mean():.0%}; "
          f"порождено за раунд 1 медиана {d.n_gen1.median():.0f}, за два {d.n_gen2.median():.0f}; секунд на молекулу {d.seconds.median():.0f}")
    for label, x in (("все", d), ("списки без ответа (N)", d[d.cls == "N"]), ("ответ ниже лидера (T)", d[d.cls == "T"]), ("лидер верен (L)", d[d.cls == "L"])):
        if not len(x):
            continue
        s = f"  {label}: {len(x)}"
        for r in (1, 2):
            rk, ra = x.get(f"rank_gen{r}"), x.get(f"rank_all{r}")
            s += (f" | раунд {r}: достигнут {int(x[f'reach{r}'].sum())} ({x[f'reach{r}'].mean():.0%}), среди порождённых 1-й {int((rk == 1).sum())}, ≤ 5 {int((rk <= 5).sum())}, "
                  f"≤ 25 {int((rk <= 25).sum())}; вместе с PubChem ≤ 25: {int((ra <= 25).sum())}")
        print(s)
    ok = d[d.ans_fz.notna()]
    print(f"порождённых с f·z выше ответа: раунд 1 медиана {ok.gen_above_ans1.median():.0f}, раунд 2 {ok.gen_above_ans2.median():.0f}; "
          f"изомеров PubChem выше ответа медиана {ok.pc_above_ans.median():.0f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--jobs", type=int, default=12)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seeds", type=int, default=15)
    ap.add_argument("--cap", type=int, default=1500)
    ap.add_argument("--beam", type=int, default=10)
    ap.add_argument("--tag", default="s15")
    a = ap.parse_args()
    {"run": run, "report": report}[a.cmd](a)
