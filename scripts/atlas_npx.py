"""Атлас ICEBERG (предсказанные спектры PubChem, модель NIST'23) как скорер изомеров (EXPERIMENTS §112): офлайн на np-examples.

  .venv/bin/python scripts/atlas_npx.py fetch   # формулы np-examples → /mnt/raid/ashot/gen/ext/iceberg_atlas/{h_plus,h_minus}/<формула>.mgf
  .venv/bin/python scripts/atlas_npx.py eval

Атлас: https://iceberg-ms.mit.edu (Coley group; 91 424 208 структур PubChem, [M+H]+ и [M-H]-, несколько энергий на структуру;
структуры NIST'23 исключены). Выходы хост разрешил (745134). Загрузка — публичная выдача по одной формуле (`/download_mgf`),
запросы идут по одному с паузой; файл кладётся в кэш и повторно не качается. Оценка — как в scripts/isdb_npx.py: кандидаты — изомеры
формулы из таблицы NP, плюс место ответа среди ВСЕХ изомеров PubChem из атласа.
"""
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from casmi.e1 import chem  # noqa: E402
from isdb_npx import match, query_spectrum  # noqa: E402

KT = Path("/mnt/raid/ashot/gen/ext/npkt")
AT = Path("/mnt/raid/ashot/gen/ext/iceberg_atlas")
DIRS = {"[M+H]+": "h_plus", "[M-H]-": "h_minus"}
MAX_MB = 250
PAUSE = 20.0


def targets():
    n = pd.read_parquet(KT / "natural_products.parquet", columns=["ik14", "scorer_key", "formula", "n_references"]).drop_duplicates("scorer_key")
    cols = ["inchikey14", "normalized_smiles", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    t = ds.dataset(ROOT / "data/train.parquet").to_table(columns=cols, filter=pc.field("ingest_lib") == "enveda-np-examples").to_pandas()
    key = {ik: chem.score_key(s) for ik, s in t.drop_duplicates("inchikey14")[["inchikey14", "normalized_smiles"]].values}
    return n, t, key


def fetch_one(job):
    i, total, f, ad = job
    out = AT / DIRS[ad] / f"{f}.mgf"
    if out.exists() or out.with_suffix(".skip").exists():
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    url = "https://iceberg-ms.mit.edu/download_mgf?" + urllib.parse.urlencode(dict(formula=f, adduct=ad))
    t0 = time.time()
    for attempt in range(12):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "curl"})
            with urllib.request.urlopen(req, timeout=900) as r, open(str(out) + ".part", "wb") as o:
                size = 0
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    size += len(b)
                    if size > MAX_MB << 20:
                        raise RuntimeError("too big")
                    o.write(b)
            Path(str(out) + ".part").rename(out)
            print(f"{i + 1}/{total} {f} {ad} {size / 1e6:.1f} МБ {time.time() - t0:.0f} с", flush=True)
            break
        except urllib.error.HTTPError as e:
            Path(str(out) + ".part").unlink(missing_ok=True)
            if e.code == 429:       # сервер просит подождать: ждём столько, сколько он сказал, и ещё столько же
                wait = 2 * int(e.headers.get("Retry-After", "30") or 30) + 30 * attempt
                time.sleep(wait)
                continue
            out.with_suffix(".skip").write_text(repr(e))
            print(f"{i + 1}/{total} {f} {ad} пропуск: {e!r}", flush=True)
            break
        except Exception as e:  # noqa: BLE001
            Path(str(out) + ".part").unlink(missing_ok=True)
            out.with_suffix(".skip").write_text(repr(e))
            print(f"{i + 1}/{total} {f} {ad} пропуск: {e!r}", flush=True)
            break
    time.sleep(PAUSE)


def fetch(workers=1):
    """Сначала цели с малым числом ссылок (на них офлайн честнее), сначала [M+H]+. Сервер ограничивает частоту (429, Retry-After 30):
    один запрос за раз, пауза PAUSE между файлами, при 429 — ожидание по Retry-After."""
    from concurrent.futures import ThreadPoolExecutor

    n, t, key = targets()
    formula, refs = dict(zip(n.scorer_key, n.formula)), dict(zip(n.scorer_key, n.n_references.fillna(0)))
    byf = n.groupby("formula").size()
    jobs = {}
    for ik, g in t.groupby("inchikey14"):
        x = key[ik]
        if x in formula and byf.get(formula[x], 0) >= 2:
            for ad in DIRS:
                if (g.adduct == ad).any():
                    k = (formula[x], ad)
                    jobs[k] = min(jobs.get(k, 1e9), (0 if ad == "[M+H]+" else 1) * 1e6 + refs.get(x, 0))
    order = sorted(jobs, key=lambda k: jobs[k])
    print("файлов нужно", len(order), flush=True)
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(fetch_one, [(i, len(order), f, ad) for i, (f, ad) in enumerate(order)]))


def read_atlas(path):
    """ik14 → (mz, вес): по структуре максимум по энергиям после нормировки каждого спектра, sqrt, норма 1."""
    acc, key, peaks = {}, None, []
    with open(path, errors="replace") as f:
        for line in f:
            c = line[0]
            if c.isdigit():
                a, b = line.split()[:2]
                peaks.append((round(float(a), 2), float(b)))
            elif line.startswith("BEGIN"):
                key, peaks = None, []
            elif line.startswith("INCHIKEY="):
                key = line[9:23]
            elif line.startswith("END") and key and peaks:
                mx = max(p[1] for p in peaks) or 1.0
                d = acc.setdefault(key, {})
                for m, v in peaks:
                    v /= mx
                    if v > d.get(m, 0.0):
                        d[m] = v
    out = {}
    for k, d in acc.items():
        mz = np.array(sorted(d))
        w = np.sqrt(np.array([d[m] for m in mz]))
        out[k] = (mz, w / max(np.linalg.norm(w), 1e-12))
    return out


def evaluate():
    n, t, key = targets()
    refs, formula, raw = dict(zip(n.scorer_key, n.n_references.fillna(0))), dict(zip(n.scorer_key, n.formula)), dict(zip(n.scorer_key, n.ik14))
    byf = n.groupby("formula").scorer_key.agg(list).to_dict()
    rows, cache = [], {}
    for ik, g in t.groupby("inchikey14"):
        x = key[ik]
        if x not in formula or len(byf.get(formula[x], [])) < 2:
            continue
        cands = byf[formula[x]]
        sc, allrank, used, n_all = {c: [] for c in cands}, [], [], 0
        for ad, sub in DIRS.items():
            q = g[g.adduct == ad]
            p = AT / sub / f"{formula[x]}.mgf"
            if not len(q) or not p.exists():
                continue
            if p not in cache:
                cache[p] = read_atlas(p)
            lib = cache[p]
            if raw[x] not in lib:
                continue
            qs = query_spectrum(q.to_dict("records"))
            used.append(ad)
            for c in cands:
                sc[c].append(match(qs, lib[raw[c]])[0] if raw[c] in lib else None)
            mine = match(qs, lib[raw[x]])[0]
            allrank.append(1 + sum(match(qs, v)[0] > mine for k, v in lib.items() if k != raw[x]))
            n_all = max(n_all, len(lib))
        if not used:
            continue
        cos = np.array([np.mean([s for s in sc[c] if s is not None]) if any(s is not None for s in sc[c]) else np.nan for c in cands])
        cos = np.where(np.isfinite(cos), cos, np.nanmin(cos))
        pop = np.array([np.log1p(refs.get(c, 0)) for c in cands])
        z = lambda v: (v - v.mean()) / (v.std() + 1e-9)  # noqa: E731
        i = cands.index(x)
        rk = lambda s: 1 + int(np.sum(s > s[i]))  # noqa: E731
        r = dict(n=len(cands), n_all=n_all, refs=refs.get(x, 0), modes="+".join(used), all=int(np.min(allrank)), pop=rk(pop), cos=rk(cos))
        for lam in (0.5, 1.0, 2.0):
            r[f"pop+{lam}cos"] = rk(z(pop) + lam * z(cos))
        rows.append(r)
    r = pd.DataFrame(rows)
    print(f"целей {len(r)} (ответ есть в атласе, ≥ 2 изомеров NP), изомеров NP медиана {r.n.median():.0f}, всех изомеров PubChem в атласе медиана {r.n_all.median():.0f}")
    print(f"  среди ВСЕХ изомеров PubChem по косинусу: 1-е {(r['all'] == 1).mean():.3f}, в первых 5 {(r['all'] <= 5).mean():.3f}, в первых 25 {(r['all'] <= 25).mean():.3f}, MRR {(1 / r['all']).mean():.3f}")
    for c in [c for c in r.columns if c not in ("n", "n_all", "modes", "refs", "all")]:
        print(f"  {c:12s} MRR {(1 / r[c]).mean():.3f}  1-е место {(r[c] == 1).mean():.3f}  в первых 3 {(r[c] <= 3).mean():.3f}")
    r["bin"] = pd.qcut(r.refs, 4, labels=["низ", "ниже ср.", "выше ср.", "верх"], duplicates="drop")
    for b, q in r.groupby("bin", observed=True):
        print(f"  ссылок {b} (n {len(q)}, медиана {q.refs.median():.0f}): pop {(1 / q['pop']).mean():.3f} / {(q['pop'] == 1).mean():.2f}; cos {(1 / q.cos).mean():.3f} / {(q.cos == 1).mean():.2f}; "
              f"pop+1.0cos {(1 / q['pop+1.0cos']).mean():.3f} / {(q['pop+1.0cos'] == 1).mean():.2f}")


if __name__ == "__main__":
    fetch() if sys.argv[1] == "fetch" else evaluate()
