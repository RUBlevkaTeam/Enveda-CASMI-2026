"""Профиль мест ответа по стадиям прогона форка на псевдотесте (EXPERIMENTS §151).

  .venv/bin/python scripts/pseudo2_profile.py h    # R1h, прогон на базе 0.495: artifacts/pseudo_h/run2
  .venv/bin/python scripts/pseudo2_profile.py t    # R1t/R1l/R1n: artifacts/x1/fork_pseudo_t2

Для каждого промежуточного файла `submission*.csv` прогона: MRR@25 и число молекул с ответом на 1-м, 2-м, 3–25-м местах и без ответа
(официальный ключ метрики: без стерео, канонический таутомер, InChIKey14). Между соседними стадиями — что стадия сделала: сколько
ответов вернула в список, сколько вытеснила, сколько лидеров добавила и потеряла. Считаются механизмы, а не только MRR (§146).
Ключи кэшируются в /mnt/raid/ashot/gen/pcrank_check/mkey_cache.json.
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
CACHE = Path("/mnt/raid/ashot/gen/pcrank_check/mkey_cache.json")
SETS = {"h": ("artifacts/pseudo_h/run2", {"": "artifacts/pseudo_h/answers.csv"}),
        "t": ("artifacts/x1/fork_pseudo_t2", {"r1t_": "artifacts/pseudo_e180/answers.csv", "r1l_": "artifacts/pseudo_light/answers.csv",
                                             "r1n_": "artifacts/pseudo/answers.csv"}),
        "k": ("artifacts/pseudo_k/run", {"": "artifacts/pseudo_k/answers.csv"}),
        "k4": ("artifacts/pseudo_k4/run", {"": "artifacts/pseudo_k4/answers.csv"})}
# порядок стадий в ноутбуке базы: внутри замороженного пайплайна e004 → e006 → вставка лидера Engine 2 на 2-е место (baseline0465),
# дальше ячейки 6 → 8 → 13 → 14 → 15 (сеть n035net) → 16 (ExtLib) → fr3to25 и p5tail (итог); место `reference` в цепочке не установлено
STAGES = ["submission_reference", "submission_e004_control", "submission_e006_control", "submission_baseline0465",
          "submission_public0466", "submission_control_V2", "variants/submission_CUSTOM", "submission_before_mass_lead",
          "submission_before_rr8", "submission_pre_n035net", "submission_pre_apex_extlib", "submission"]


def _key(s):
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    from casmi.metric import metric_ik14
    try:
        return metric_ik14(s)
    except Exception:  # noqa: BLE001
        return None


def keys_for(smiles):
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    todo = sorted(set(smiles) - set(cache))
    if todo:
        with Pool(8) as p:
            for s, k in zip(todo, p.imap(_key, todo, chunksize=64)):
                cache[s] = k
        tmp = CACHE.with_suffix(".part")
        tmp.write_text(json.dumps(cache))
        tmp.rename(CACHE)
    return cache


def answers(files):
    ans = {}
    for pre, f in files.items():
        t = pd.read_csv(ROOT / f)
        ans.update({f"{pre}{m}": k for m, k in zip(t.molecule_id, t.metric_key) if isinstance(k, str) and len(k) == 14})
    return ans


def ranks(sub, ans, kc):
    r = {}
    for m, v in zip(sub.molecule_id.astype(str), sub.smiles):
        if m not in ans:
            continue
        lk = []
        for x in v.split(";"):
            k = kc.get(x)
            if k and k not in lk:
                lk.append(k)
        r[m] = lk[:25].index(ans[m]) + 1 if ans[m] in lk[:25] else 0
    return r


def main(which):
    run, af = SETS[which]
    run = ROOT / run
    ans = answers(af)
    subs = {s: pd.read_csv(run / f"{s}.csv", dtype=str, keep_default_na=False) for s in STAGES if (run / f"{s}.csv").exists()}
    kc = keys_for([x for t in subs.values() for v in t.smiles for x in v.split(";") if x])
    prev = None
    print(f"{'стадия':34s} {'n':>4s} {'MRR':>7s} {'1':>4s} {'2':>4s} {'3-25':>5s} {'нет':>4s} | к предыдущей: ΔRR, вернула, вытеснила, +лидеры, −лидеры")
    for s, t in subs.items():
        r = ranks(t, ans, kc)
        v = list(r.values())
        rr = sum(1 / x for x in v if x)
        line = f"{s:34s} {len(v):4d} {rr / len(v):7.4f} {sum(x == 1 for x in v):4d} {sum(x == 2 for x in v):4d} {sum(x > 2 for x in v):5d} {sum(x == 0 for x in v):4d}"
        if prev is not None:
            c = [m for m in r if m in prev]
            d = sum((1 / r[m] if r[m] else 0) - (1 / prev[m] if prev[m] else 0) for m in c)
            line += (f" | {d:+6.2f}, {sum(prev[m] == 0 and r[m] > 0 for m in c)}, {sum(prev[m] > 0 and r[m] == 0 for m in c)}, "
                     f"{sum(prev[m] != 1 and r[m] == 1 for m in c)}, {sum(prev[m] == 1 and r[m] != 1 for m in c)}")
            lost = sorted(prev[m] for m in c if prev[m] > 0 and r[m] == 0)
            if lost:
                line += f"; места вытесненных: {lost}"
        print(line, flush=True)
        prev = r
    return subs, ans, kc


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "h")
