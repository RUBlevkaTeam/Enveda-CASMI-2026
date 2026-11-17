"""Срезанные кандидаты широких списков форка под скором атласа ICEBERG — псевдотест R1h (EXPERIMENTS §126).

  .venv/bin/python scripts/atlas_wide.py fetch   # спектры атласа для пула «широкие списки минус итоговые 25» (по одной структуре)
  .venv/bin/python scripts/atlas_wide.py eval

Вопрос (§125): у 30 из 100 молекул R1h без ответа в списке ответ стоял в широких списках форка (base_tail, engine2, pubchem,
fusion_overflow) и был срезан слиянием. Поднимает ли косинус с предсказанным спектром атласа такой ответ в первые места пула?
Группа A — молекулы со срезанным ответом и спектром [M+H]+ / [M-H]- (других аддуктов в атласе нет). Группа B — контроль: столько же
небиблиотечных молекул с верным лидером; на них видно, как часто лучший кандидат пула обходит по косинусу верного лидера (ложная вставка).
"""
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import atlas_r1h as A  # noqa: E402
from casmi import isdb  # noqa: E402

RUN = ROOT / "artifacts/pseudo_h/run"
STORES = ("/mnt/raid/ashot/gen/ext/iceberg_atlas/atlas_store_pseudo.npz", str(ROOT / "artifacts/kaggle/casmi_atlas_store/atlas_store.npz"))
CH = ("base_tail", "engine2", "pubchem", "fusion_overflow", "prefusion")
N_CONTROL = 12


def channel(e, name, m):
    v = e[name].get(m) or []
    if isinstance(v, dict):
        v = v.get("smiles") or v.get("pc") or []
    return [s for s in v if isinstance(s, str) and s]


def jobs():
    e = json.load(open(RUN / "e004_candidate_inputs.json"))
    wc = pd.read_csv(ROOT / "artifacts/pseudo_h/wide_check.csv").set_index("m")
    te = pd.read_parquet(ROOT / "artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet")
    te = te.assign(_m=te.molecule_id.astype(str))
    ads = te[te.adduct.isin(A.ADDUCTS)].groupby("_m").adduct.agg(lambda x: sorted(set(x))).to_dict()
    ev = pd.read_parquet(RUN / "frozen_candidate_evidence.parquet", columns=["molecule_id", "smiles", "metric_key", "library_max"])
    kc = dict(zip(ev.smiles, ev.metric_key))
    lib = ev.groupby(ev.molecule_id.astype(str)).library_max.first().to_dict()
    a = pd.read_csv(ROOT / "artifacts/pseudo_h/answers.csv")
    ans = {str(m): k for m, k in zip(a.molecule_id, a.metric_key)}
    sub = pd.read_csv(RUN / "submission.csv", dtype=str, keep_default_na=False)
    final = {str(m): [x for x in v.split(";") if x][:25] for m, v in zip(sub.molecule_id, sub.smiles)}
    cut = [m for m in wc.index if not wc.inlist[m] and wc.loc[m, ["engine2", "pubchem", "base_tail", "fusion_overflow"]].any() and m in ads]
    ctrl = [m for m in wc.index if m in ads and m in final and final[m] and kc.get(final[m][0]) == ans.get(m) and float(lib.get(m, 0.0)) < 0.9]
    ctrl = sorted(ctrl, key=lambda m: hashlib.sha1(m.encode()).hexdigest())[:N_CONTROL]
    cache, out = {}, []
    for grp, ms in (("A", cut), ("B", ctrl)):
        for m in ms:
            fk = {isdb.raw_key(s, cache) for s in final[m]}
            pool, seen = [], set(fk)
            for name in CH:
                for s in channel(e, name, m):
                    k = isdb.raw_key(s, cache)
                    if k and k not in seen:
                        seen.add(k)
                        pool.append((s, k, name))
            out.append(dict(grp=grp, m=m, ads=ads[m], final=[(s, isdb.raw_key(s, cache)) for s in final[m]], pool=pool, ans_raw=str(wc.ik14[m]), ans=ans[m]))
    return out, te, kc


def stores():
    return [isdb.Store(p) for p in STORES if Path(p).exists()]


def get(ss, s, k, ad):
    """Спектр атласа кандидата: хранилище по ключу, иначе кэш запроса по SMILES. (спектр | None, статус)."""
    for st in ss:
        p = st.get(isdb.MODES[ad], k)
        if p is not None:
            return p, "ok"
    f = A.path(s, ad)
    if not f.exists():
        return None, "нет запроса"
    rec = json.load(gzip.open(f, "rt"))
    if not rec["ok"]:
        return None, "nist" if rec.get("nist") else "нет в атласе"
    return A.spectrum(rec), "ok"


def fetch():
    js, *_ = jobs()
    ss = stores()
    todo = [(j["m"], ad, s) for j in js for ad in j["ads"] for s, k, _ in j["pool"] if all(st.get(isdb.MODES[ad], k) is None for st in ss) and not A.path(s, ad).exists()]
    print("молекул", len(js), {g: sum(j["grp"] == g for j in js) for g in "AB"}, "пул", sum(len(j["pool"]) for j in js), "запросов", len(todo), flush=True)
    cnt, t0 = {}, time.time()
    for i, (m, ad, s) in enumerate(todo):
        r = A.fetch_one(s, ad).split()[0]
        cnt[r] = cnt.get(r, 0) + 1
        if (i + 1) % 100 == 0 or i + 1 == len(todo):
            print(f"{i + 1}/{len(todo)} {cnt} {time.time() - t0:.0f} с", flush=True)


def evaluate():
    js, te, kc = jobs()
    ss = stores()
    rows = []
    for j in js:
        m = j["m"]
        qs = {ad: isdb.query_spectrum(te[(te._m == m) & (te.adduct == ad)].to_dict("records")) for ad in j["ads"]}

        def score(s, k):
            v, st = [], set()
            for ad, q in qs.items():
                p, status = get(ss, s, k, ad)
                st.add(status)
                if p is not None and len(q[0]):
                    v.append(isdb.cosine(q, p))
            return (float(np.mean(v)) if v else np.nan), "/".join(sorted(st))

        fin = [score(s, k) for s, k in j["final"]]
        pool = [score(s, k) for s, k, _ in j["pool"]]
        fc, pc = np.array([c for c, _ in fin]), np.array([c for c, _ in pool])
        r = dict(grp=j["grp"], m=m, ads="+".join(j["ads"]), n_pool=len(pool), pool_scored=int(np.isfinite(pc).sum()), pool_nist=sum("nist" in s for _, s in pool),
                 pool_noreq=sum(s == "нет запроса" for _, s in pool), fin_scored=int(np.isfinite(fc).sum()), fin_max=float(np.nanmax(fc)) if np.isfinite(fc).any() else np.nan,
                 lead_cos=fc[0] if len(fc) else np.nan, pool_max=float(np.nanmax(pc)) if np.isfinite(pc).any() else np.nan)
        if j["grp"] == "A":
            ia = [i for i, (s, k, _) in enumerate(j["pool"]) if k == j["ans_raw"]]
            r["ans_in_pool"] = bool(ia)
            if ia:
                c, st = pool[ia[0]]
                r.update(ans_ch=j["pool"][ia[0]][2], ans_status=st, ans_cos=c)
                if np.isfinite(c):
                    r["ans_rank_pool"] = int((pc[np.isfinite(pc)] > c).sum()) + 1
                    allc = np.concatenate([pc[np.isfinite(pc)], fc[np.isfinite(fc)]])
                    r["ans_rank_all"] = int((allc > c).sum()) + 1
        rows.append(r)
    d = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    for g, name in (("A", "A: ответ срезан слиянием"), ("B", "B: контроль, лидер верен")):
        x = d[d.grp == g]
        print(f"\n== {name}: молекул {len(x)}; пул вне списка — медиана {x.n_pool.median():.0f}, со спектром {x.pool_scored.sum()} из {x.n_pool.sum()}, "
              f"закрыто NIST {x.pool_nist.sum()}, без запроса {x.pool_noreq.sum()}")
        cols = ["m", "ads", "n_pool", "pool_scored", "fin_scored", "lead_cos", "fin_max", "pool_max"] + (["ans_ch", "ans_status", "ans_cos", "ans_rank_pool", "ans_rank_all"] if g == "A" else [])
        print(x[[c for c in cols if c in x]].round(3).to_string(index=False))
    a = d[d.grp == "A"]
    if "ans_rank_pool" in a:
        rk = a.ans_rank_pool.dropna()
        print(f"\nA: ответ найден в пуле по ключу {int(a.ans_in_pool.sum())} из {len(a)}; со спектром {len(rk)}; закрыт NIST {int((a.get('ans_status') == 'nist').sum())}; "
              f"место в пуле: 1-е {int((rk == 1).sum())}, ≤ 3 {int((rk <= 3).sum())}, ≤ 5 {int((rk <= 5).sum())}, ≤ 10 {int((rk <= 10).sum())}; "
              f"1-е среди пула и списка вместе {int((a.ans_rank_all.dropna() == 1).sum())}")
    b = d[d.grp == "B"]
    ok = b[np.isfinite(b.lead_cos) & np.isfinite(b.pool_max)]
    print(f"B: лидер и пул со скором у {len(ok)} из {len(b)}; лучший кандидат пула выше верного лидера у {int((ok.pool_max > ok.lead_cos).sum())}, "
          f"выше на ≥ 0.05 у {int((ok.pool_max > ok.lead_cos + 0.05).sum())}, на ≥ 0.10 у {int((ok.pool_max > ok.lead_cos + 0.10).sum())}")
    d.to_csv(ROOT / "artifacts/pseudo_h/atlas_wide.csv", index=False)


if __name__ == "__main__":
    {"fetch": fetch, "eval": evaluate}[sys.argv[1]]()
