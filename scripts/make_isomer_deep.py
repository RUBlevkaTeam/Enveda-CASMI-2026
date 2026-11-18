"""GLACIER → ICEBERG по ВСЕМ изомерам PubChem формулы, без отбора через FPNet (EXPERIMENTS §131).

  .venv/bin/python scripts/make_isomer_deep.py build   # кандидаты из локального хранилища PubChem → датасет kratosyan/casmi-isomer-deep + кернел casmi26-isomer-deep
  .venv/bin/python scripts/make_isomer_deep.py eval <папка вывода кернела>   # место ответа по GL / ICE, метки остаются здесь

Диагноз §131: там, где наша FPNet «слепа» (f·z верной структуры ≤ 0), ответ лежит в PubChem в 90% случаев, но на ≈ 700-м месте по FPNet —
и не доходит ни до списка, ни до ICEBERG / GLACIER, которые на таких молекулах ответ видят. Замер: молекулы псевдотестов без ответа в
списке базы (группа BN — FPNet слепа, SN — видит) и контроль с верным лидером (LC); спектры [M+H]+ / [M+Na]+ (другие ICEBERG не покрывает);
кандидаты — все изомеры верной формулы из PubChem (до CAP, случайная выборка с ответом внутри). В кернеле: GLACIER на всех, ICEBERG на
первых TOP_ICE по GLACIER. Кернел — как scripts/make_isomer_ice.py (§84), окружение replay-кернела.
"""
from __future__ import annotations

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
STORE = Path("/mnt/raid/ashot/gen/pubchem_store")
CACHE = Path("/mnt/raid/ashot/gen/pcrank_check")
DS = ROOT / "artifacts/kaggle/casmi_isomer_deep"
KD = ROOT / "artifacts/kaggle/isomer_deep_kernel"
REPLAY = ROOT / "artifacts/kaggle/icr_replay"
ANS = {"": "artifacts/pseudo_h/answers.csv", "r1t_": "artifacts/pseudo_e180/answers.csv", "r1l_": "artifacts/pseudo_light/answers.csv", "r1n_": "artifacts/pseudo/answers.csv"}
TESTS = ("artifacts/kaggle/casmi_fork_pseudo_h/fpz_test.parquet", "artifacts/kaggle/casmi_fork_pseudo/fpz_test.parquet")
CAP, TOP_ICE, N_CTRL = 3000, 300, 25
W = {}

MAIN = r'''

# ---------- deep isomers: GLACIER on all, ICEBERG on GLACIER's top (kratosyan, EXPERIMENTS §131) ----------
if __name__ == "__main__":
    import pandas as pd
    os.makedirs(WORK, exist_ok=True)
    st = {}
    setup(st)
    log("setup", json.dumps({k: st[k] for k in ("icr", "glr", "site") if k in st}, default=str)[:600])
    te = pd.read_parquet(find("iso_test.parquet"))
    cands = read_json(find("iso_cands.json"))
    items = CTX["ice_fuse"].build_ice_input(te, cands)
    log("items", len(items), sum(len(it["cands"]) for it in items), "with spectra", sum(bool(it["spectra"]) for it in items))
    t = time.time()
    gl = CTX["gl_fuse"].run_gl(GL_PKG, items, workdir=os.path.join(OUT, "gl_work"), device="cuda", budget_s=21000.0, site=SITE, log=log)
    log("gl done", round(time.time() - t), sum(v is not None for d in gl.values() for v in d.values()))
    with open(os.path.join(OUT, "iso_scores_gl.json"), "w") as f:
        json.dump({"gl": gl}, f)
    top = {}
    for it in items:
        d = gl.get(it["mid"], {}) or {}
        sc = sorted(((v, s) for s, v in d.items() if v is not None), reverse=True)[:__TOP_ICE__]
        if sc:
            top[it["mid"]] = [s for _, s in sc]
    items2 = CTX["ice_fuse"].build_ice_input(te, top)
    log("ice items", len(items2), sum(len(it["cands"]) for it in items2))
    t = time.time()
    ice = CTX["ice_fuse"].run_ice(ICE_PKG, items2, workdir=os.path.join(OUT, "ice_work"), device="cuda", budget_s=12000.0, site=SITE, log=log)
    log("ice done", round(time.time() - t), sum(v is not None for d in ice.values() for v in d.values()))
    with open(os.path.join(OUT, "iso_scores.json"), "w") as f:
        json.dump({"ice": ice, "gl": gl}, f)
    log("ISO-DEEP DONE")
'''


def init():
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    W.update(m=np.load(STORE / "pc_mass.npy", mmap_mode="r", allow_pickle=False), o=np.load(STORE / "pc_off.npy", mmap_mode="r", allow_pickle=False),
             b=np.load(STORE / "pc_smiles.npy", mmap_mode="r", allow_pickle=False))


def isomers(task):
    """Все изомеры формулы в хранилище PubChem: {первый блок InChIKey: SMILES}."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    import isomer_top_local as I
    m, formula = task
    mass = I.formula_mass(formula)
    out = {}
    if mass is None:
        return m, out
    a, b = int(np.searchsorted(W["m"], mass - 5e-4)), int(np.searchsorted(W["m"], mass + 5e-4, "right"))
    for i in range(a, b):
        s = bytes(W["b"][W["o"][i]:W["o"][i + 1]]).decode("ascii", "replace")
        mol = Chem.MolFromSmiles(s)
        if mol is None or CalcMolFormula(mol) != formula:
            continue
        out.setdefault(Chem.MolToInchiKey(mol)[:14], s)
    return m, out


def build():
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog("rdApp.*")
    sc = Path(os.environ.get("SCRATCH", "/tmp"))
    b = pd.read_csv(sc / "fp_blind.csv").set_index("m")       # scratchpad/fp_blind.py: класс списка, f·z ответа, место среди изомеров по FPNet
    te = pd.concat([pd.read_parquet(ROOT / p) for p in TESTS], ignore_index=True)
    te["molecule_id"] = te.molecule_id.astype(str)
    cov = set(te.molecule_id[te.adduct.isin(["[M+H]+", "[M+Na]+"]) & te.ionization_mode.astype(str).str.lower().str.startswith("pos")])
    ans = {}
    for pre, f in ANS.items():
        a = pd.read_csv(ROOT / f)
        ans.update({f"{pre}{m}": str(s).split(",")[0] for m, s in zip(a.molecule_id, a.smiles)})
    ok = b[(b.lib < 0.9) & b["rank"].notna() & b.index.isin(cov)]
    grp = {m: "BN" if (r.cls == "N" and r.fz_true <= 0) else "SN" if r.cls == "N" else "L" for m, r in ok.iterrows() if r.cls in ("N", "L")}
    rng = np.random.default_rng(0)
    ctrl = sorted(m for m, g in grp.items() if g == "L")
    ctrl = set(rng.choice(ctrl, size=min(N_CTRL, len(ctrl)), replace=False).tolist())
    order = [m for g in ("BN", "SN") for m in sorted(grp) if grp[m] == g] + sorted(ctrl)      # целевая группа первой: бюджет раннера режет хвост
    tasks, key = [], {}
    for m in order:
        mol = Chem.MolFromSmiles(ans[m])
        key[m] = Chem.MolToInchiKey(mol)[:14]
        tasks.append((m, CalcMolFormula(mol)))
    cands, labels = {}, {}
    with Pool(10, initializer=init) as pool:
        for m, iso in pool.imap(isomers, tasks, chunksize=1):
            if key[m] not in iso or len(iso) < 10:
                continue
            ks = sorted(iso)
            if len(ks) > CAP:
                pick = set(rng.choice(ks, size=CAP, replace=False).tolist())
                pick.add(key[m])
                ks = sorted(pick)
            ks = [ks[i] for i in rng.permutation(len(ks))]     # порядок случайный: место ответа в файле ничего не выдаёт
            cands[m] = [iso[k] for k in ks]
            labels[m] = dict(group="LC" if m in ctrl else grp[m], answer=iso[key[m]], n_iso=len(iso), n_sent=len(ks), sub=str(ok["sub"][m]),
                             fp_rank=float(ok["rank"][m]), fz_true=float(ok.fz_true[m]))
    DS.mkdir(parents=True, exist_ok=True)
    te[te.molecule_id.isin(set(cands))].to_parquet(DS / "iso_test.parquet", index=False)
    (DS / "iso_cands.json").write_text(json.dumps(cands))
    (DS / "dataset-metadata.json").write_text(json.dumps(dict(title="casmi-isomer-deep", id="kratosyan/casmi-isomer-deep", licenses=[dict(name="CC0-1.0")]), indent=1))
    (CACHE / "isomer_deep_labels.json").write_text(json.dumps(labels))
    src = (REPLAY / "run.py").read_text().splitlines(keepends=True)
    cut = next(i for i, l in enumerate(src) if l.startswith("def env_info("))
    KD.mkdir(parents=True, exist_ok=True)
    (KD / "run.py").write_text("".join(src[:cut]) + MAIN.replace("__TOP_ICE__", str(TOP_ICE)))
    meta = json.loads((REPLAY / "kernel-metadata.json").read_text())
    meta.update(id="kratosyan/casmi26-isomer-deep", title="casmi26-isomer-deep", code_file="run.py", is_private=True,
                dataset_sources=["kratosyan/casmi-glr", "kratosyan/casmi-icr", "kratosyan/casmi-isomer-deep"],
                kernel_sources=["kratosyan/casmi-glacier-ckpt", "kratosyan/casmi-iceberg-ckpt", "kratosyan/casmi-sim-wheels"])
    (KD / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
    lab = pd.DataFrame(labels).T
    print("молекул", len(cands), lab.group.value_counts().to_dict(), "по наборам", lab["sub"].value_counts().to_dict(), "| кандидатов", sum(len(v) for v in cands.values()),
          "| изомеров формулы: медиана", int(lab.n_iso.median()), "макс", int(lab.n_iso.max()), "| урезано до", CAP, "у", int((lab.n_iso > CAP).sum()))


def evaluate(out_dir):
    lab = json.loads((CACHE / "isomer_deep_labels.json").read_text())
    p = Path(out_dir)
    sc = json.loads((p / "iso_scores.json").read_text()) if (p / "iso_scores.json").exists() else json.loads((p / "iso_scores_gl.json").read_text())
    rows = []
    for m, l in lab.items():
        r = dict(m=m, group=l["group"], sub=l["sub"], n_iso=l["n_iso"], n_sent=l["n_sent"], fp_rank=l["fp_rank"])
        for name in ("gl", "ice"):
            d = (sc.get(name) or {}).get(m) or {}
            v = {s: x for s, x in d.items() if x is not None}
            a = v.get(l["answer"])
            r[f"{name}_n"] = len(v)
            if a is not None:
                r[name] = (sum(x > a for x in v.values()) + 1) * (l["n_iso"] / l["n_sent"] if name == "gl" else 1.0)     # выборка → оценка места среди всех изомеров
        rows.append(r)
    d = pd.DataFrame(rows)
    d.to_csv(CACHE / "isomer_deep_ranks.csv", index=False)
    pd.set_option("display.width", 220)
    for g, x in d.groupby("group"):
        s = [f"молекул {len(x)}, изомеров (медиана) {int(x.n_iso.median())}", f"FPNet: медиана {x.fp_rank.median():.0f}, ≤ 25 у {int((x.fp_rank <= 25).sum())}"]
        for name in ("gl", "ice"):
            if name in x:
                v = x[name].dropna()
                s.append(f"{name}: со скором {len(v)}, медиана {v.median():.0f}, 1-е {int((v <= 1).sum())}, ≤ 5 {int((v <= 5).sum())}, ≤ 25 {int((v <= 25).sum())}, ≤ 100 {int((v <= 100).sum())}")
        print(f"== {g}: " + " | ".join(s))


if __name__ == "__main__":
    build() if sys.argv[1] == "build" else evaluate(sys.argv[2])
