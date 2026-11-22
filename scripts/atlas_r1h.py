"""Атлас ICEBERG на списках форка для псевдотеста R1h (EXPERIMENTS §115): предсказанные спектры кандидатов против скора ICE форка.

  .venv/bin/python scripts/atlas_r1h.py fetch   # кандидаты списков R1h → /mnt/raid/ashot/gen/ext/iceberg_atlas/q/<sha1>.json.gz
  .venv/bin/python scripts/atlas_r1h.py eval
  .venv/bin/python scripts/atlas_r1h.py fetchf  # все изомеры формул R1h (выдача по формуле) → iceberg_atlas/{h_plus,h_minus}
  .venv/bin/python scripts/atlas_r1h.py evalf   # место ответа по косинусу среди ВСЕХ изомеров PubChem из атласа — глубина отбора

Запрос — публичная выдача по одной структуре (`/api/query_smiles?smiles=&adduct=`), по одному с паузой, 429 → ждём Retry-After.
Структуры из NIST'23 сервер без входа не отдаёт (403, requires_nist_access) — такие кандидаты остаются без скора. Берём только
молекулы со спектром [M+H]+ / [M-H]-, у которых ответ есть в списке (у остальных место ответа от пересортировки не меняется).
"""
import gzip
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

RUN = ROOT / os.environ.get("CASMI_R1H_RUN", "artifacts/pseudo_h/run")   # прогон на базе 0.495: artifacts/pseudo_h/run2
Q = Path("/mnt/raid/ashot/gen/ext/iceberg_atlas/q")
ADDUCTS = ("[M+H]+", "[M-H]-")
PAUSE = 1.0


def path(smiles, adduct):
    return Q / (hashlib.sha1(f"{adduct}|{smiles}".encode()).hexdigest() + ".json.gz")


SET = "r1h"   # r1t — псевдотест из Enveda-180 (структуры Enveda в атласе не закрыты): второй аргумент командной строки


def jobs():
    if SET == "r1t":
        run = ROOT / "artifacts/x1/fork_pseudo_v3_full"
        a = pd.read_csv(ROOT / "artifacts/pseudo_e180/answers.csv")
        ans = {f"r1t_{m}": k for m, k in zip(a.molecule_id, a.metric_key) if isinstance(k, str)}
        te = pd.read_parquet(ROOT / "artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet")
        te = te[te.molecule_id.astype(str).str.startswith("r1t_")]
    elif SET in ("k", "k4"):     # набор kozykappa (§158): как есть и исправленная сборка
        run = ROOT / f"artifacts/pseudo_{SET}/run"
        a = pd.read_csv(ROOT / f"artifacts/pseudo_{SET}/answers.csv")
        ans = {str(m): k for m, k in zip(a.molecule_id, a.metric_key)}
        te = pd.read_parquet(ROOT / f"artifacts/kaggle/casmi_fork_pseudo_{SET}/fpz_test.parquet")
    else:
        run = RUN
        a = pd.read_csv(ROOT / "artifacts/pseudo_h/answers.csv")
        ans = {str(m): k for m, k in zip(a.molecule_id, a.metric_key)}
        te = pd.read_parquet(ROOT / "artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet")
    ev = pd.read_parquet(run / "frozen_candidate_evidence.parquet")
    ev = ev[ev.molecule_id.astype(str).isin(set(ans))]
    kc = dict(zip(ev.smiles, ev.metric_key))
    sub = pd.read_csv(run / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
    sub = sub[sub.molecule_id.astype(str).isin(set(ans))]
    ads = te[te.adduct.isin(ADDUCTS)].groupby(te.molecule_id.astype(str)).adduct.agg(lambda x: sorted(set(x))).to_dict()
    out = []
    for m, v in zip(sub.molecule_id, sub.smiles):
        lst = [x for x in v.split(";") if x][:25]
        if m not in ads or ans.get(m) not in {kc.get(x) for x in lst}:
            continue
        out.append((m, ads[m], lst))
    grp = {}
    if SET in ("k", "k4") and (ROOT / f"artifacts/pseudo_{SET}/groups.csv").exists():      # сначала молекулы вне MULTIPLEX
        grp = pd.read_csv(ROOT / f"artifacts/pseudo_{SET}/groups.csv", index_col=0).iloc[:, 0].to_dict()
    out.sort(key=lambda r: (grp.get(r[0]) == "MULTIPLEX", 0 if "[M+H]+" in r[1] else 1, hashlib.sha1(r[0].encode()).hexdigest()))
    return out, ans, kc, ev, te


def fetch_one(smiles, adduct):
    p = path(smiles, adduct)
    if p.exists():
        return "cache"
    url = "https://iceberg-ms.mit.edu/api/query_smiles?" + urllib.parse.urlencode(dict(smiles=smiles, adduct=adduct))
    for attempt in range(10):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl"}), timeout=120) as r:
                d = json.loads(r.read())
            rec = dict(ok=True, inchikey=d.get("inchikey"), precursor_mz=d.get("precursor_mz"),
                       spectra=[[s["collision_energy_ev"], [[p_[0], p_[1]] for p_ in s["peaks"]]] for s in d.get("pred_spectra", [])])
            break
        except urllib.error.HTTPError as e:
            body = e.read()[:400].decode(errors="replace")
            if e.code == 429:
                time.sleep(2 * int(e.headers.get("Retry-After", "30") or 30) + 30 * attempt)
                continue
            if e.code >= 500:       # сбой сервера (502/503/504): это не ответ про структуру, запись не делаем (20.11: 190 ложных отметок)
                if attempt < 2:
                    time.sleep(60)
                    continue
                return f"error {e.code}"
            rec = dict(ok=False, code=e.code, nist="requires_nist_access" in body, body=body[:200])
            break
        except Exception as e:  # noqa: BLE001
            if attempt < 3:
                time.sleep(20)
                continue
            return "error " + repr(e)[:80]
    else:
        return "error 429"
    with gzip.open(str(p) + ".part", "wt") as f:
        json.dump(rec, f)
    Path(str(p) + ".part").rename(p)
    time.sleep(PAUSE)
    return "ok" if rec["ok"] else ("nist" if rec.get("nist") else f"http {rec.get('code')}")


def fetch():
    Q.mkdir(parents=True, exist_ok=True)
    js, *_ = jobs()
    total = sum(len(l) * len(a) for _, a, l in js)
    print("молекул", len(js), "запросов", total, flush=True)
    n, cnt, t0 = 0, {}, time.time()
    for i, (m, ads, lst) in enumerate(js):
        for ad in ads:
            for s in lst:
                r = fetch_one(s, ad).split()[0]
                cnt[r] = cnt.get(r, 0) + 1
                n += 1
        print(f"{i + 1}/{len(js)} {m} запросов {n}/{total} {cnt} {time.time() - t0:.0f} с", flush=True)


def spectrum(rec, top=150):
    """Все энергии: каждый спектр нормируется на максимум, по m/z (0.01) берётся максимум, sqrt, норма 1."""
    d = {}
    for _, peaks in rec["spectra"]:
        mx = max((p[1] for p in peaks), default=0) or 1.0
        for mz, v in peaks:
            k = round(mz, 2)
            d[k] = max(d.get(k, 0.0), v / mx)
    if not d:
        return None
    mz = np.array(sorted(d))
    w = np.array([d[k] for k in mz])
    keep = np.sort(np.argsort(-w)[:top])
    mz, w = mz[keep], np.sqrt(w[keep])
    return mz, w / max(np.linalg.norm(w), 1e-12)


def evaluate():
    from isdb_npx import match, query_spectrum

    js, ans, kc, ev, te = jobs()
    ice = {(m, s): v for m, s, v in zip(ev.molecule_id, ev.smiles, ev.ice)}
    te = te.assign(_m=te.molecule_id.astype(str))
    rows = []
    for m, ads, lst in js:
        if not all(path(s, ad).exists() for s in lst for ad in ads):
            continue
        cos, nist = np.full(len(lst), np.nan), np.zeros(len(lst), bool)
        acc = [[] for _ in lst]
        for ad in ads:
            q = query_spectrum(te[(te._m == m) & (te.adduct == ad)].to_dict("records"))
            for i, s in enumerate(lst):
                rec = json.load(gzip.open(path(s, ad), "rt"))
                if not rec["ok"]:
                    nist[i] |= bool(rec.get("nist"))
                    continue
                sp = spectrum(rec)
                if sp is not None:
                    acc[i].append(match(q, sp)[0])
        for i, v in enumerate(acc):
            if v:
                cos[i] = float(np.mean(v))
        i0 = [i for i, s in enumerate(lst) if kc.get(s) == ans[m]][0]
        rows.append(dict(m=m, ads="+".join(ads), n=len(lst), base=i0 + 1, scored=int(np.isfinite(cos).sum()), nist=int(nist.sum()), ans_scored=bool(np.isfinite(cos[i0])),
                         ans_nist=bool(nist[i0]), cos=cos, i0=i0, ice=np.array([ice.get((m, s), np.nan) for s in lst], float)))
    r = pd.DataFrame(rows)
    print(f"молекул с полным набором ответов сервера {len(r)} из {len(js)}; кандидатов {int(r.n.sum())}, со спектром атласа {int(r.scored.sum())} "
          f"({r.scored.sum() / r.n.sum():.1%}), закрыты как NIST {int(r.nist.sum())} ({r.nist.sum() / r.n.sum():.1%})")
    print(f"ответ: со спектром {int(r.ans_scored.sum())}, закрыт как NIST {int(r.ans_nist.sum())}, прочее {int((~r.ans_scored & ~r.ans_nist).sum())}")
    z = lambda v: (v - np.nanmean(v)) / (np.nanstd(v) + 1e-9)  # noqa: E731

    def fused(x, lam, col="cos", freeze=False, fill="mean"):
        s = x[col]
        if np.isfinite(s).sum() < 2:
            return x.base
        zs = z(s)
        zs = np.where(np.isfinite(zs), zs, 0.0 if fill == "mean" else np.nanmin(zs))
        sc = z(-np.log(np.arange(1, x.n + 1))) + lam * zs
        if freeze:
            sc[0] = np.inf
        return 1 + int(np.sum(sc > sc[x.i0])) if not (freeze and x.i0 == 0) else 1

    def line(name, q, rk):
        d = 1 / rk - 1 / q.base
        print(f"  {name:38s} MRR {(1 / q.base).mean():.4f} → {(1 / rk).mean():.4f} (Δ {d.mean():+.4f}) 1-е {int((q.base == 1).sum())} → {int((rk == 1).sum())} лучше {int((d > 0).sum())} хуже {int((d < 0).sum())}")

    t = pd.read_csv(ROOT / "artifacts/pseudo_h/answers.csv")
    innp = {str(m_) for m_, v in zip(t.molecule_id, t.in_np) if bool(v)} if SET == "r1h" else set()
    r["np"] = r.m.isin(innp)
    r["anchor"] = r.m.str.startswith("a_")
    for name, q in [("все", r), ("h, есть в таблице NP", r[r.np & ~r.anchor]), ("h, нет в таблице NP", r[~r.np & ~r.anchor]), ("якоря", r[r.anchor]),
                    ("[M+H]+", r[r.ads.str.contains(r"\+H")]), ("только [M-H]-", r[r.ads == "[M-H]-"]), ("ответ со спектром атласа", r[r.ans_scored]),
                    ("ответ закрыт как NIST", r[r.ans_nist])]:
        if not len(q):
            continue
        print(f"{name}: молекул {len(q)}")
        for lam in (0.25, 0.5, 1.0, 2.0):
            line(f"атлас LAM {lam}", q, q.apply(fused, axis=1, lam=lam))
        line("атлас LAM 0.5, лидер заморожен", q, q.apply(fused, axis=1, lam=0.5, freeze=True))
        line("атлас LAM 1.0, без спектра = минимум", q, q.apply(fused, axis=1, lam=1.0, fill="min"))
        line("ICE форка LAM 0.5 (уже в списке)", q, q.apply(fused, axis=1, lam=0.5, col="ice"))
        solo = lambda x, col: (1 + int(np.nansum(x[col] > x[col][x.i0]))) if np.isfinite(x[col][x.i0]) else x.n  # noqa: E731
        qq = q[q.ans_scored & q.ice.map(lambda v: np.isfinite(v).any())]
        if len(qq):
            print(f"  один скор, молекул {len(qq)}: атлас MRR {(1 / qq.apply(solo, axis=1, col='cos')).mean():.3f}, ICE форка MRR {(1 / qq.apply(solo, axis=1, col='ice')).mean():.3f}, "
                  f"список форка {(1 / qq.base).mean():.3f}")


def formula_targets():
    """Молекулы R1h с основным аддуктом и ответом в PubChem: (id, формула, аддукты, группа потери, число изомеров в окне массы)."""
    r = pd.read_csv(ROOT / "artifacts/pseudo_h/wide_check.csv")
    pc = json.load(open(ROOT / "artifacts/pseudo_h/pubchem_presence.json"))
    te = pd.read_parquet(ROOT / "artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet")
    ads = te[te.adduct.isin(ADDUCTS)].groupby(te.molecule_id.astype(str)).adduct.agg(lambda x: sorted(set(x))).to_dict()
    wide = r.prefusion | r.engine2 | r.pubchem | r.base_tail | r.fusion_overflow
    r["grp"] = np.where(r.inlist, "в списке", np.where(wide, "срезан", "не найден"))
    r = r[r.m.isin(ads) & r.m.map(lambda m: pc.get(m, 0) > 0) & (r.n_window > 0)]
    r = r.assign(prio=r.grp.map({"не найден": 0, "срезан": 0, "в списке": 1})).sort_values(["prio", "n_window"])
    return [(x.m, x.formula, ads[x.m], x.grp, int(x.n_window)) for x in r.itertuples()], te


def fetch_formulas(max_isomers=6000, inlist_limit=40):
    import atlas_npx as A

    A.MAX_MB, A.PAUSE = 450, 5.0
    t, _ = formula_targets()
    lost = [x for x in t if x[3] != "в списке" and x[4] <= max_isomers]
    keep = lost + [x for x in t if x[3] == "в списке" and x[4] <= max_isomers][:inlist_limit]
    jobs_, seen = [], set()
    for m, f, ads, grp, n in keep:
        for ad in ads:
            if (f, ad) not in seen:
                seen.add((f, ad))
                jobs_.append((f, ad))
    print("молекул", len(keep), "из них потерянных", len(lost), "файлов", len(jobs_), flush=True)
    for i, (f, ad) in enumerate(jobs_):
        A.fetch_one((i, len(jobs_), f, ad))


def eval_formulas():
    import atlas_npx as A
    from isdb_npx import match, query_spectrum

    t, te = formula_targets()
    a = pd.read_csv(ROOT / "artifacts/pseudo_h/answers.csv")
    ik = dict(zip(a.molecule_id.astype(str), a.ik14))
    te = te.assign(_m=te.molecule_id.astype(str))
    rows = []
    for m, f, ads, grp, n in t:
        best = None
        for ad in ads:
            p = A.AT / A.DIRS[ad] / f"{f}.mgf"
            if not p.exists():
                continue
            lib = A.read_atlas(p)
            q = query_spectrum(te[(te._m == m) & (te.adduct == ad)].to_dict("records"))
            if ik[m] not in lib:
                best = best or dict(m=m, grp=grp, ad=ad, n=len(lib), rank=0)
                continue
            mine = match(q, lib[ik[m]])[0]
            rk = 1 + sum(match(q, v)[0] > mine for k, v in lib.items() if k != ik[m])
            if best is None or best["rank"] == 0 or rk < best["rank"]:
                best = dict(m=m, grp=grp, ad=ad, n=len(lib), rank=rk)
        if best:
            rows.append(best)
    r = pd.DataFrame(rows)
    r.to_csv(ROOT / "artifacts/pseudo_h/atlas_formula_ranks.csv", index=False)
    for g, q in r.groupby("grp"):
        h = q[q["rank"] > 0]
        print(f"{g}: молекул с файлом {len(q)}, ответ есть в открытом атласе {len(h)}; изомеров медиана {q.n.median():.0f}; место ответа по косинусу: "
              f"1-е {int((h['rank'] == 1).sum())}, ≤ 5 {int((h['rank'] <= 5).sum())}, ≤ 25 {int((h['rank'] <= 25).sum())}, ≤ 100 {int((h['rank'] <= 100).sum())}, медиана {h['rank'].median() if len(h) else float('nan'):.0f}")


def swap_sim():
    """Правило слоя: лидера меняет первый по атласу, если отрыв его z-скора от лидера ≥ T; старый лидер уходит на 2-е место."""
    from isdb_npx import match, query_spectrum

    js, ans, kc, ev, te = jobs()
    lib = {str(m): float(v) for m, v in ev.groupby("molecule_id", sort=False).library_max.first().items()}
    te = te.assign(_m=te.molecule_id.astype(str))
    rows = []
    for m, ads, lst in js:
        if not all(path(s, ad).exists() for s in lst for ad in ads):
            continue
        acc, nist = [[] for _ in lst], np.zeros(len(lst), bool)
        for ad in ads:
            q = query_spectrum(te[(te._m == m) & (te.adduct == ad)].to_dict("records"))
            for i, s in enumerate(lst):
                rec = json.load(gzip.open(path(s, ad), "rt"))
                if not rec["ok"]:
                    nist[i] |= bool(rec.get("nist"))
                    continue
                sp = spectrum(rec)
                if sp is not None:
                    acc[i].append(match(q, sp)[0])
        cos = np.array([np.mean(v) if v else np.nan for v in acc])
        i0 = [i for i, s in enumerate(lst) if kc.get(s) == ans[m]][0]
        ok = np.isfinite(cos)
        if ok.sum() < 3:
            continue
        z = (cos - np.nanmean(cos)) / (np.nanstd(cos) + 1e-9)
        top = int(np.nanargmax(cos))
        second = np.sort(z[ok])[-2]
        rows.append(dict(m=m, lib=lib.get(m, 0.0), i0=i0, top=top, ans_scored=bool(ok[i0]), ans_nist=bool(nist[i0]), lead_scored=bool(ok[0]), cos_top=float(cos[top]),
                         gap_lead=float(z[top] - z[0]) if ok[0] else np.nan, gap_2=float(z[top] - second), z_lead=float(z[0]) if ok[0] else np.nan, n_scored=int(ok.sum())))
    r = pd.DataFrame(rows)
    r.to_csv(ROOT / f"artifacts/pseudo_h/atlas_swap_{SET}.csv", index=False)
    for name, q in (("все молекулы с ответом в списке", r), ("ответ не закрыт как NIST (как у структур Enveda)", r[~r.ans_nist])):
        base = (1 / (q.i0 + 1)).sum()
        print(f"== {SET} · {name}: молекул {len(q)}, лидер верен {int((q.i0 == 0).sum())}, сумма RR {base:.1f}")
        # боевое правило слоя (casmi.alead.decide: отрыв от второго ≥ 0.75 и у прежнего лидера есть оценка) — поправка 22.11, §166
        d = q[(q.top != 0) & (q.lib < 0.9) & q.lead_scored & (q.gap_2 >= 0.75)]
        gain = sum((1 - 1 / (x.i0 + 1)) if x.top == x.i0 else (-0.5 if x.i0 == 0 else (1 / (x.i0 + 2) - 1 / (x.i0 + 1) if x.i0 < x.top else 0.0)) for x in d.itertuples())
        print(f"   БОЕВОЕ ПРАВИЛО (отрыв от второго ≥ 0.75, у лидера есть оценка): замен {len(d)}, претендент верен {int((d.top == d.i0).sum())}, "
              f"лидер был верен {int((d.i0 == 0).sum())} → {gain:+.2f} RR")
        for col, grid in (("gap_lead", (0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0)), ("gap_2", (0.0, 0.25, 0.5, 0.75, 1.0, 1.5))):
            for t in grid:
                d = q[(q.top != 0) & (q.lib < 0.9) & q.lead_scored & (q[col] >= t)] if col == "gap_lead" else q[(q.top != 0) & (q.lib < 0.9) & (q[col] >= t)]
                good, bad = int((d.top == d.i0).sum()), int((d.i0 == 0).sum())
                # прирост: верный претендент 1 − старый RR; верный лидер уходит на 2-е (−0.5); ответ между ними сдвигается на одно место вниз
                gain = sum((1 - 1 / (x.i0 + 1)) if x.top == x.i0 else (-0.5 if x.i0 == 0 else (1 / (x.i0 + 2) - 1 / (x.i0 + 1) if x.i0 < x.top else 0.0)) for x in d.itertuples())
                print(f"   {'отрыв от лидера' if col == 'gap_lead' else 'отрыв от второго'} ≥ {t:4.2f}: замен {len(d):3d}, претендент верен {good:2d}, лидер был верен {bad:2d} → {gain:+.2f} RR ({gain / max(1, len(q)):+.4f} на молекулу)")


if __name__ == "__main__":
    SET = sys.argv[2] if len(sys.argv) > 2 else "r1h"
    dict(swap=swap_sim, fetch=fetch, eval=evaluate, fetchf=fetch_formulas, evalf=eval_formulas)[sys.argv[1]]()
