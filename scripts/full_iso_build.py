"""Поиск по ВСЕМ изомерам формулы лидера: сбор кандидатов и признаков (EXPERIMENTS §191, внешний разбор 23.11).

  .venv/bin/python scripts/full_iso_build.py [--jobs 18]      # → /mnt/raid/ashot/gen/full_iso/<молекула>.npz

Молекулы: псевдотесты h и t (R1h, R1t, R1l, R1n), ответа нет в списке до ExtLib, масса 157–1159 Да. Кандидаты — все структуры локального
PubChem с формулой лидера списка (окно ±0.5 мДа), без повторов по InChIKey14; ответ никуда не добавляется. По кандидату: биты Morgan r2
2048 каноничного таутомера (вход MSNet), ключ метрики (стереохимия снята → таутомер → InChIKey14), скор FPNet f·z (где есть логиты),
простая фрагментация frag_w (casmi.fragments.explain, 30 пиков). Верная структура находится по ключу метрики.
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import isomer_top_local as I  # noqa: E402
import pseudo2_profile as P  # noqa: E402
from frag_pair_isomers import TESTS, query  # noqa: E402

OUT = Path("/mnt/raid/ashot/gen/full_iso")
W = {}


def init():
    from rdkit import RDLogger
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.MolStandardize import rdMolStandardize
    RDLogger.DisableLog("rdApp.*")
    W.update(gen=rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048), te=rdMolStandardize.TautomerEnumerator())
    if "m" not in I.W:
        I.init(np.load(ROOT / "artifacts/x1/pool_fpbits/fp_bits.npy", allow_pickle=False).astype(np.int64))


def chunk(args):
    """Кусок строк хранилища: (SMILES, InChIKey14, ключ метрики, биты таутомера, frag_w, f·z)."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    from casmi.e1.chem import raw_fingerprint
    from casmi.fragments import explain
    lo, hi, formula, q, z = args
    out, seen = [], set()
    for i in range(lo, hi):
        s = bytes(I.W["b"][I.W["o"][i]:I.W["o"][i + 1]]).decode("ascii", "replace")
        m = Chem.MolFromSmiles(s)
        if m is None or CalcMolFormula(m) != formula:
            continue
        k14 = Chem.MolToInchiKey(m)[:14]
        if k14 in seen:
            continue
        seen.add(k14)
        try:
            t0 = W["te"].Canonicalize(m)
        except Exception:  # noqa: BLE001
            t0 = m
        bits = np.packbits(W["gen"].GetFingerprintAsNumPy(t0).astype(np.uint8))
        try:
            m2 = Chem.Mol(m)
            Chem.RemoveStereochemistry(m2)
            mk = Chem.MolToInchiKey(W["te"].Canonicalize(m2))[:14] if m2.GetNumAtoms() != 0 else None
        except Exception:  # noqa: BLE001
            mk = k14
        fw = np.nan
        if q is not None:
            try:
                fw = explain(s, q[0], q[1], q[2])[2]
            except Exception:  # noqa: BLE001
                pass
        fz = np.nan
        if z is not None:
            fp = raw_fingerprint(s)
            if fp is not None:
                fz = float(fp[I.W["fpb"]].astype(np.float32) @ z)
        out.append((s, k14, mk, bits, fw, fz))
    return out


def main():
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=18)
    ap.add_argument("--fpz", nargs="*", default=[])
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    zmap = {}
    for d in a.fpz:
        q = pd.read_parquet(Path(d) / "fpz_queries.parquet")
        zf = np.load(Path(d) / "fpz_all.npz", allow_pickle=False)
        zz = dict(zip(zf["gid"].tolist(), zf["z"]))
        for r in q.itertuples():
            zmap[str(r.name if hasattr(r, "name") else r[1]).split(":")[-1]] = zz[int(r.gid)].astype(np.float32)
    te = pd.concat([pd.read_parquet(ROOT / f) for f in TESTS])
    by = {m: g.to_dict("records") for m, g in te.groupby(te.molecule_id.astype(str), sort=False)}
    tasks = []
    for which in ("h", "t"):
        run, af = P.SETS[which]
        ans = P.answers(af)
        asm = {}
        for pre, f in af.items():
            t = pd.read_csv(ROOT / f)
            asm.update({f"{pre}{m}": str(s).split(",")[0] for m, s in zip(t.molecule_id, t.smiles)})
        sub = pd.read_csv(ROOT / run / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
        kc = P.keys_for([x for v in sub.smiles for x in v.split(";") if x])
        ra = P.ranks(sub, ans, kc)
        lists = {m: [x for x in v.split(";") if x] for m, v in zip(sub.molecule_id, sub.smiles)}
        for m, r in ra.items():
            if r == 0:
                w = ExactMolWt(Chem.MolFromSmiles(asm[m]))
                if 157 <= w <= 1159:
                    f = CalcMolFormula(Chem.MolFromSmiles(lists[m][0]))
                    tasks.append(dict(m=m, set="R1h" if which == "h" else {"r1t": "R1t", "r1l": "R1l", "r1n": "R1n"}[m[:3]], formula=f, ok=f == CalcMolFormula(Chem.MolFromSmiles(asm[m])), key=ans[m],
                                      inlist=[kc.get(x) for x in lists[m]]))
    print("молекул", len(tasks), pd.DataFrame(tasks).groupby(["set", "ok"]).size().to_dict(), "| логитов FPNet", len(zmap), flush=True)
    json.dump(tasks, open(OUT / "tasks.json", "w"))
    init()
    t0, tot = time.time(), 0
    with Pool(a.jobs, initializer=init) as pool:
        for n, t in enumerate(tasks):
            f = OUT / f"{t['m']}.npz"
            if f.exists():
                continue
            mass = I.formula_mass(t["formula"])
            if mass is None:
                continue
            lo, hi = int(np.searchsorted(I.W["m"], mass - 5e-4)), int(np.searchsorted(I.W["m"], mass + 5e-4, "right"))
            z = next((zmap[k] for k in (t["m"], t["m"].split("_", 1)[-1], f"{t['m'][:3]}:{t['m'][4:]}") if k in zmap), None)
            q = query(by.get(t["m"], []))
            step = max(20, (hi - lo) // (a.jobs * 6) + 1)
            parts = pool.map(chunk, [(x, min(x + step, hi), t["formula"], q, z) for x in range(lo, hi, step)], chunksize=1)
            rows, seen = [], set()
            for p in parts:
                for r in p:
                    if r[1] not in seen:
                        seen.add(r[1])
                        rows.append(r)
            if not rows:
                continue
            np.savez_compressed(f, smiles=np.array([r[0] for r in rows]), k14=np.array([r[1] for r in rows]), mk=np.array([r[2] or "" for r in rows]),
                                bits=np.stack([r[3] for r in rows]), frag=np.array([r[4] for r in rows], float), fz=np.array([r[5] for r in rows], float))
            tot += len(rows)
            if n % 10 == 0:
                print(f"{n}/{len(tasks)} {t['m']} {t['formula']}: {len(rows)} изомеров, всего {tot}, {time.time() - t0:.0f} с", flush=True)
    print("готово", tot, f"{time.time() - t0:.0f} с")


if __name__ == "__main__":
    main()
