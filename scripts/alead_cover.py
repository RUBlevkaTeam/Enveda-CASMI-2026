"""Слой атласа на псевдотестах при неполном покрытии хранилища (EXPERIMENTS §142): ключ кандидата остаётся в хранилище с вероятностью f,
если структура есть в очереди загрузки (NP ∪ COCONUT), иначе не остаётся никогда. f = 1 — потолок полной загрузки очереди."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT = Path("/mnt/raid/ashot/casmi/Enveda-CASMI-2026")
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "scripts"))
import unique_fork_pseudo as U  # noqa: E402
from casmi import alead, isdb  # noqa: E402
from rdkit import Chem, RDLogger  # noqa: E402
RDLogger.DisableLog("rdApp.*")
TEST = {"R1h": ("artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet", ""), "R1t/l/n": ("artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet", "r1t_")}
AT = Path("/mnt/raid/ashot/gen/ext/iceberg_atlas")


def main():
    full = isdb.Store(str(AT / "atlas_store_pseudo.npz"))
    pk = set(full.d["pos"][0]) | set(full.d["neg"][0])
    cache = AT / "queue_keys14.txt"
    if cache.exists():
        q = set(cache.read_text().split())
    else:
        n = pd.read_parquet("/mnt/raid/ashot/gen/ext/npkt/natural_products.parquet", columns=["smiles", "mono_mass"])
        n = n[n.mono_mass.between(100, 1200)]
        q = set()
        for s in n.smiles:
            m = Chem.MolFromSmiles(s)
            if m is not None:
                q.add(Chem.MolToInchiKey(m)[:14])
        c = pd.read_parquet(AT / "coconut_queue.parquet")
        print("coconut key14 sample", c.key14.iloc[0], "NP keys", len(q), flush=True)
        q |= set(c.key14.dropna().astype(str))
        cache.write_text("\n".join(sorted(q)))
    inq = pk & q
    v2 = set(np.load(AT / "store_versions/v2/atlas_store.npz")["pos_keys"].tolist())
    print(f"ключей в хранилище псевдотестов {len(pk)}, из них в очереди NP ∪ COCONUT {len(inq)} ({len(inq) / len(pk):.0%}); очередь {len(q)}", flush=True)
    gated = set()
    p = ROOT / "artifacts/pseudo_h/atlas_swap_r1h.csv"
    if p.exists():
        t = pd.read_csv(p)
        gated = set(t.m[t.ans_nist])
    rng = np.random.default_rng(0)
    for name, (run, answers) in U.SETS.items():
        tp, pre = TEST[name]
        L, ans, lib = U.load(run, answers)
        sub = pd.read_csv(ROOT / run / "submission.csv", dtype=str, keep_default_na=False)
        te = pd.read_parquet(ROOT / tp)
        if pre:
            sub = sub[sub.molecule_id.str.startswith(pre)]
            te = te[te.molecule_id.astype(str).str.startswith(pre)]
        ev = pd.read_parquet(ROOT / run / "frozen_candidate_evidence.parquet", columns=["smiles", "metric_key"])
        kc = {s: k for s, k in zip(ev.smiles, ev.metric_key) if isinstance(k, str)}

        def rr(v, k):
            ks = []
            for s in v.split(";"):
                x = kc.get(s)
                if x and x not in ks:
                    ks.append(x)
            return 1 / (ks.index(k) + 1) if k in ks[:25] else 0.0

        base = pd.Series({m: rr(v, ans[m]) for m, v in zip(sub.molecule_id, sub.smiles) if m in ans})
        print(f"== {name}: молекул {len(base)}, MRR {base.mean():.4f}", flush=True)
        for gap in (0.75, 0.5):
            for f in (0.07, 0.21, 0.5, 1.0, -1):
                rows = []
                for seed in range(1 if f in (1.0, -1) else 30):
                    st = isdb.Store.__new__(isdb.Store)
                    st.d = {}
                    for m, (kd, off, mz, w) in full.d.items():
                        if f == -1:      # всё, что скачано для псевдотеста (в том числе структуры вне очереди)
                            keep = kd
                        else:
                            keep = {k: i for k, i in kd.items() if k in inq and (f >= 1.0 or rng.random() < f)}
                        st.d[m] = (keep, off, mz, w)
                    res, rep = alead.apply_layer(sub, te, st, lib, gap2=gap, require_lead=True, log=lambda *x: None)
                    new = pd.Series({m: rr(v, ans[m]) for m, v in zip(res.molecule_id, res.smiles) if m in ans})
                    d = new - base
                    ch = d[(res.set_index("molecule_id").smiles.reindex(d.index) != sub.set_index("molecule_id").smiles.reindex(d.index))]
                    rows.append((len(ch), int((new[ch.index] == 1).sum()), int(((base[ch.index] == 1) & (new[ch.index] < 1)).sum()), float(d.sum())))
                a = np.array(rows, float)
                tag = "всё скачанное" if f == -1 else f"f={f:.2f}"
                print(f"  порог {gap} {tag:>14}: замен {a[:, 0].mean():5.2f}  претендент верен {a[:, 1].mean():5.2f}  верный лидер потерян {a[:, 2].mean():5.2f}"
                      f"  ΔRR {a[:, 3].mean():+.2f} (от {a[:, 3].min():+.2f} до {a[:, 3].max():+.2f}; доля прогонов с минусом {np.mean(a[:, 3] < 0):.0%})", flush=True)


if __name__ == "__main__":
    main()
