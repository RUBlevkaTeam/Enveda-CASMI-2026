"""Судья для вставок яруса VT, вариант 1б: GLACIER + ICEBERG на 50 структурах яруса (EXPERIMENTS §229, идея 1 из §227).

  .venv/bin/python scripts/make_vt_judge_gl.py build    # датасет kratosyan/casmi-vt-judge + кернел casmi26-vt-judge (GPU, окружение replay)
  .venv/bin/python scripts/make_vt_judge_gl.py eval <папка вывода кернела>

Стенд — как vt_judge_bench.py (§228): прогоны pseudo3 p509b h / tln, 50 структур яруса в порядке автора; только молекулы с ответом
среди них (h 30, t 5) — порядок внутри яруса влияет на RR только у них. В кернеле GLACIER и ICEBERG на всех 50, но скор есть только
у молекул со спектрами [M+H]+ / [M+Na]+ — 15 из 35 (ревью 12.12); у остальных судьи сохраняют порядок автора. Судьи (заданы до счёта): z(GL), z(ICE), z(GL)+z(ICE) и смеси с местом автора −log(1+i) + w·z, w ∈ {0.5, 1, 2}.
Критерий закрытия (§227): нет судьи с ≥ 3 дополнительными первыми местами без потерь там, где ответ у автора первый.
Метки (место ответа) остаются локально; в датасет идут только спектры и кандидаты в случайном порядке.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import make_isomer_deep as D  # noqa: E402

DS = ROOT / "artifacts/kaggle/casmi_vt_judge"
KD = ROOT / "artifacts/kaggle/vt_judge_kernel"
LAB = ROOT / "artifacts/kaggle/vt_judge_labels.json"
RUNS = {"h": "p509b_h", "t": "p509b_tln"}
W = (0.5, 1.0, 2.0)

MAIN = r'''

# ---------- VT judge bench: GLACIER + ICEBERG on 50 tier structures (kratosyan, EXPERIMENTS §229) ----------
if __name__ == "__main__":
    import pandas as pd
    os.makedirs(WORK, exist_ok=True)
    st = {}
    setup(st)
    log("setup", json.dumps({k: st[k] for k in ("icr", "glr", "site") if k in st}, default=str)[:600])
    te = pd.read_parquet(find("vt_test.parquet"))
    cands = read_json(find("vt_cands.json"))
    items = CTX["ice_fuse"].build_ice_input(te, cands)
    log("items", len(items), sum(len(it["cands"]) for it in items), "with spectra", sum(bool(it["spectra"]) for it in items))
    t = time.time()
    gl = CTX["gl_fuse"].run_gl(GL_PKG, items, workdir=os.path.join(OUT, "gl_work"), device="cuda", budget_s=6000.0, site=SITE, log=log)
    log("gl done", round(time.time() - t), sum(v is not None for d in gl.values() for v in d.values()))
    t = time.time()
    ice = CTX["ice_fuse"].run_ice(ICE_PKG, items, workdir=os.path.join(OUT, "ice_work"), device="cuda", budget_s=6000.0, site=SITE, log=log)
    log("ice done", round(time.time() - t), sum(v is not None for d in ice.values() for v in d.values()))
    with open(os.path.join(OUT, "vt_scores.json"), "w") as f:
        json.dump({"ice": ice, "gl": gl}, f)
    log("VT-JUDGE DONE")
'''


def build():
    rng = np.random.default_rng(0)
    cands, labels, tests = {}, {}, []
    for which, run in RUNS.items():
        vt = json.load(open(f"/mnt/raid/ashot/gen/pseudo3/{run}/x/vt_lists.json"))
        import pseudo2_profile as P
        a = P.answers(P.SETS[which][1])
        te = pd.read_parquet(ROOT / f"artifacts/kaggle/casmi_c3ins_pseudo/{which}_test.parquet")
        te["molecule_id"] = te.molecule_id.astype(str)
        for m, v in vt.items():
            keys = [str(k)[:14] for k in v["keys"]]
            if a.get(m) not in keys:
                continue
            perm = rng.permutation(len(keys))
            cands[m] = [v["smiles"][i] for i in perm]
            labels[m] = dict(set=which, author=[v["smiles"][i] for i in range(len(keys))], answer=v["smiles"][keys.index(a[m])])
        tests.append(te[te.molecule_id.isin(set(cands))])
    DS.mkdir(parents=True, exist_ok=True)
    pd.concat(tests, ignore_index=True).to_parquet(DS / "vt_test.parquet", index=False)
    (DS / "vt_cands.json").write_text(json.dumps(cands))
    (DS / "dataset-metadata.json").write_text(json.dumps(dict(title="casmi-vt-judge", id="kratosyan/casmi-vt-judge", licenses=[dict(name="CC0-1.0")]), indent=1))
    LAB.write_text(json.dumps(labels))
    src = (D.REPLAY / "run.py").read_text().splitlines(keepends=True)
    cut = next(i for i, l in enumerate(src) if l.startswith("def env_info("))
    KD.mkdir(parents=True, exist_ok=True)
    (KD / "run.py").write_text("".join(src[:cut]) + MAIN)
    meta = json.loads((D.REPLAY / "kernel-metadata.json").read_text())
    meta.update(id="kratosyan/casmi26-vt-judge", title="casmi26-vt-judge", code_file="run.py", is_private=True,
                dataset_sources=["kratosyan/casmi-glr", "kratosyan/casmi-icr", "kratosyan/casmi-vt-judge"],
                kernel_sources=["kratosyan/casmi-glacier-ckpt", "kratosyan/casmi-iceberg-ckpt", "kratosyan/casmi-sim-wheels"])
    (KD / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    print("молекул", len(cands), {s: sum(l["set"] == s for l in labels.values()) for s in RUNS}, "кандидатов", sum(len(v) for v in cands.values()))


def z(d, lst):
    v = np.array([d.get(s) if d.get(s) is not None else np.nan for s in lst], float)
    ok = np.isfinite(v)
    if ok.sum() < 3:
        return np.zeros(len(lst)), ok
    return np.where(ok, (v - np.nanmean(v)) / (np.nanstd(v) + 1e-9), 0.0), ok


def evaluate(out_dir):
    lab = json.loads(LAB.read_text())
    sc = json.loads((Path(out_dir) / "vt_scores.json").read_text())
    judges = ["author", "gl", "ice", "gl+ice"] + [f"{j}·w{w}" for j in ("gl", "ice", "gl+ice") for w in W]
    res = {j: [0, 0, 0.0, 0] for j in judges}          # первым, в первых 6, сумма 1/место, потеряно первых
    cov = []
    for m, l in lab.items():
        L = l["author"]; r0 = L.index(l["answer"])
        zg, og = z((sc.get("gl") or {}).get(m) or {}, L)
        zi, oi = z((sc.get("ice") or {}).get(m) or {}, L)
        cov.append((og.mean(), oi.mean(), bool(og[r0]), bool(oi[r0])))
        base = -np.log1p(np.arange(len(L)))
        sig = {"gl": zg, "ice": zi, "gl+ice": zg + zi}
        orders = {"author": np.arange(len(L)), **{k: np.argsort(-v, kind="stable") for k, v in sig.items()},
                  **{f"{k}·w{w}": np.argsort(-(base + w * v), kind="stable") for k, v in sig.items() for w in W}}
        for j, o in orders.items():
            rk = int(np.where(o == r0)[0][0])
            t = res[j]; t[0] += rk == 0; t[1] += rk < 6; t[2] += 1 / (rk + 1); t[3] += (r0 == 0 and rk != 0)
    c = np.array(cov, float)
    print(f"молекул {len(lab)}; доля кандидатов со скором GL {c[:, 0].mean():.2f}, ICE {c[:, 1].mean():.2f}; у ответа скор GL {int(c[:, 2].sum())}, ICE {int(c[:, 3].sum())}")
    for j, (n1, n6, rr, lo) in res.items():
        print(f"   {j:12s}: первым {n1:2d}, в первых 6 {n6:2d}, сумма 1/место {rr:6.2f}, потеряно первых {lo}")


if __name__ == "__main__":
    build() if sys.argv[1] == "build" else evaluate(sys.argv[2])
