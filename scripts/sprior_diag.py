"""Диагностика SPRIOR на списках R1t (EXPERIMENTS §180): почему 79.5% среди изомеров кампании не превращаются в пользу на списках.

  .venv/bin/python scripts/sprior_diag.py

(1) калибровка: z = (наблюдаемое − прогноз для ОТВЕТА) / sd по спектрам R1t — у калиброванной модели среднее 0, разброс 1;
(2) «ответ выше доли кандидатов списка» по правдоподобию — тот же показатель, что и для изомеров, но соперники — кандидаты базы
    (PubChem / COCONUT / генерация), а не структуры кампании; отдельно по величинам.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo2_profile as P  # noqa: E402
from casmi import sprior  # noqa: E402


def main():
    model = sprior.Model("/mnt/raid/ashot/gen/sprior/v1")
    run, af = P.SETS["t"]
    run = ROOT / run
    ans = P.answers(af)
    sub = pd.read_csv(run / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
    sub = sub[sub.molecule_id.astype(str).str.startswith("r1t_")]
    te = pd.read_parquet(ROOT / "artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet")
    te = te.assign(_m=te.molecule_id.astype(str))
    kc = P.keys_for([x for v in sub.smiles for x in v.split(";") if x])
    z = {o: [] for o in sprior.OBS}
    pct = {o: [] for o in (*sprior.OBS, "все три")}
    for m, v in zip(sub.molecule_id.astype(str), sub.smiles):
        c = [x for x in v.split(";") if x]
        F = [sprior.features(x) for x in c]
        c = [x for x, f in zip(c, F) if f is not None]
        X = np.stack([f for f in F if f is not None]) if c else None
        sp = model.molecule_spectra(te[te._m == m].to_dict("records"))
        ks = [kc.get(x) for x in c]
        if not sp or len(c) < 3 or ans.get(m) not in ks:
            continue
        i0 = ks.index(ans[m])
        for ad, ce, o in sp:
            for ob in sprior.OBS:
                bst, sd = model.m[(ad, ce, ob)]
                z[ob].append((o[ob] - float(bst.predict(X[i0:i0 + 1])[0])) / sd)
        tot = {ob: model.loglik(sp, X, obs=(ob,)) for ob in sprior.OBS}
        tot["все три"] = sum(tot[ob] for ob in sprior.OBS)
        for ob, vv in tot.items():
            oth = np.delete(vv, i0)
            pct[ob].append(float((oth < vv[i0]).mean() + 0.5 * (oth == vv[i0]).mean()))
    rng = np.random.default_rng(0)
    print(f"R1t: молекул с ответом в списке и спектрами под модели {len(pct['все три'])}")
    for ob in sprior.OBS:
        a = np.array(z[ob])
        print(f"   калибровка {ob:8s}: спектров {len(a)}, среднее z {a.mean():+.2f}, sd z {a.std():.2f}, |z| > 2 у {100 * (np.abs(a) > 2).mean():.0f}%")
    for ob, v in pct.items():
        v = np.array(v)
        b = v[rng.integers(0, len(v), size=(4000, len(v)))].mean(1)
        print(f"   {ob:8s}: ответ выше {100 * v.mean():.1f}% кандидатов списка [{100 * np.percentile(b, 2.5):.1f}; {100 * np.percentile(b, 97.5):.1f}]")


if __name__ == "__main__":
    main()
