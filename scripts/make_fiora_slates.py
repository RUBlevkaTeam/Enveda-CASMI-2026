"""FIORA-OS на наборах кандидатов псевдотестов: выбирает ли она верную структуру и портит ли верных лидеров (EXPERIMENTS §191).

  .venv/bin/python scripts/make_fiora_slates.py     # датасет kratosyan/casmi-fiora-slates + CPU-кернел kratosyan/casmi-fiora-slates-run

Наборы (R1h, R1t, R1n; R1l исключён — 15 из 19 ответов есть в MSnLib, обучении FIORA; R1h / R1t / R1n — 0 ответов):
  miss — ответа нет в списке, верная структура в первых 25 изомерах по сумме четырёх моделей: эти 25 + лидер списка (первым);
  list — ответ в списке на местах 1–5: места 1–5 (лидер первым). Только структуры с формулой лидера.
Аддукт [M+H]+, если есть такой спектр, иначе [M-H]-; CE 20 / 40 / 60. В датасете нет ответов; метки — /mnt/raid/ashot/gen/fiora/labels.json.
Кернел: установка и воркер FIORA из нашего кернела casmi-iso5-f0smoke (вендор e19ef82, веса OS v1.0.0 через манифест), CPU, 4 процесса.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo2_profile as P  # noqa: E402
from full_iso_eval import D, TESTS, z  # noqa: E402

SRC = Path("/mnt/raid/ashot/gen/ext/f0smoke/casmi-iso5-f0smoke.py")
GEN = Path("/mnt/raid/ashot/gen/fiora")
DS = ROOT / "artifacts/kaggle/casmi_fiora_slates"
KD = ROOT / "artifacts/kaggle/fiora_slates_kernel"

MAIN = r'''
def main():
    global WPATH
    roots = [os.path.dirname(p) for p in glob.glob("/kaggle/input/**/fiora_manifest.json", recursive=True) if CFG["src_slug"] in p]
    assert len(roots) == 1, roots
    root = roots[0]
    man = json.load(open(os.path.join(root, "fiora_manifest.json")))
    bad = [r for r, v in man["files"].items() if not os.path.isfile(os.path.join(root, *r.split("/"))) or sha256(os.path.join(root, *r.split("/"))) != v["sha256"]]
    assert not bad, bad[:5]
    shutil.rmtree(WORK, ignore_errors=True)
    os.makedirs(os.path.join(WORK, "whl"))
    whl = []
    for p in sorted(glob.glob(os.path.join(root, "wheels", "*.whl.fio"))):
        d = os.path.join(WORK, "whl", os.path.basename(p)[:-4])
        shutil.copyfile(p, d)
        whl.append(d)
    site = os.path.join(WORK, "site")
    r = subprocess.run([sys.executable, "-m", "pip", "--isolated", "install", "--disable-pip-version-check", "--no-input", "--no-index", "--no-deps", "--target", site, *whl],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-800:]
    WPATH = os.path.join(WORK, "fiora_worker.py")
    open(WPATH, "w").write(WORKER)
    items = json.load(open(glob.glob("/kaggle/input/**/fiora_items.json", recursive=True)[0]))
    log("предсказаний", len(items), "ядер", os.cpu_count())
    base = {"prepend": [site, os.path.join(root, "vendor", "fiora")], "state": os.path.join(root, "weights", "fiora_OS_v1.0.0_state.pt"),
            "params": os.path.join(root, "weights", "fiora_OS_v1.0.0_params.json"), "min_prob": CFG["min_prob"], "item_timeout": CFG["item_timeout"],
            "chunk_timeout": CFG["chunk_timeout"], "chunk": CFG["chunk"], "dev": "cpu", "mode": "batch"}
    out = worker_par(dict(base, items=items), "run", os.cpu_count() or 4, 1)
    log("ok", out["ok"], "секунд", out["t_predict"], "ошибки", out["error"], "откатов пачек", out["batch_fallbacks"])
    res = {p["id"]: dict(mz=p["mz"], it=p["intensity"]) for p in out["preds"] if p.get("ok")}
    log("предсказано", len(res), "из", len(items), Counter(p.get("reason") for p in out["preds"] if not p.get("ok")))
    with gzip.open(os.path.join(OUT, "fiora_preds.json.gz"), "wt") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
'''


def main():
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    form = lambda s: (lambda m: CalcMolFormula(m) if m is not None else None)(Chem.MolFromSmiles(s))  # noqa: E731
    te = pd.concat([pd.read_parquet(ROOT / f) for f in TESTS])
    te = te.assign(m=te.molecule_id.astype(str))
    ads = te.groupby("m").adduct.agg(set).to_dict()
    ev = pd.read_parquet(D / "eval.parquet").set_index("m")
    items, labels = [], {}

    def add(m, kind, smiles, keys, ans):
        mode = "[M+H]+" if "[M+H]+" in ads.get(m, ()) else "[M-H]-" if "[M-H]-" in ads.get(m, ()) else None
        if mode is None:
            return
        labels[f"{kind}|{m}"] = dict(smiles=smiles, keys=keys, ans=ans, mode=mode)
        for i, s in enumerate(smiles):
            for ce in (20.0, 40.0, 60.0):
                items.append(dict(id=f"{kind}|{m}|{i}|{int(ce)}", smiles=s, mode=mode, ce=ce, instrument="HCD"))

    for which in ("h", "t"):
        run, af = P.SETS[which]
        ans = P.answers(af)
        sub = pd.read_csv(ROOT / run / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
        kc = P.keys_for([x for v in sub.smiles for x in v.split(";") if x])
        for m, v in zip(sub.molecule_id.astype(str), sub.smiles):
            if m not in ans or m.startswith("r1l"):
                continue
            lst = [x for x in v.split(";") if x]
            f0 = form(lst[0])
            ks = [kc.get(x) for x in lst]
            if ans[m] in ks:
                five = [(s, k) for s, k in zip(lst[:5], ks[:5]) if form(s) == f0]
                if len(five) >= 2 and ans[m] in [k for _, k in five]:
                    add(m, "list", [s for s, _ in five], [k for _, k in five], ans[m])
            elif m in ev.index and ev.has.get(m, False) and ev["сумма 4"].get(m, 1e9) <= 25:
                d, sc = np.load(D / f"{m}.npz"), np.load(D / f"{m}.sc.npz")
                tot = sum(z(sc[k]) for k in ("fpnet", "msnet", "dreams", "frag"))
                o = [int(i) for i in np.argsort(-tot, kind="stable")[:25]]
                add(m, "miss", [lst[0]] + [str(d["smiles"][i]) for i in o], [ks[0]] + [str(d["mk"][i]) for i in o], ans[m])
    GEN.mkdir(parents=True, exist_ok=True)
    DS.mkdir(parents=True, exist_ok=True)
    KD.mkdir(parents=True, exist_ok=True)
    json.dump(labels, open(GEN / "labels.json", "w"))
    json.dump(items, open(DS / "fiora_items.json", "w"))
    (DS / "dataset-metadata.json").write_text(json.dumps(dict(title="casmi-fiora-slates", id="kratosyan/casmi-fiora-slates", licenses=[dict(name="other")])))
    lab = pd.DataFrame([dict(kind=k.split("|")[0], set="R1h" if k.split("|")[1][0] in "ah" else k.split("|")[1][:3], n=len(v["smiles"]), lead=v["keys"][0] == v["ans"], mode=v["mode"]) for k, v in labels.items()])
    print(lab.groupby(["kind", "set"]).agg(молекул=("n", "size"), кандидатов=("n", "sum"), лидер_верен=("lead", "sum")), "\nпредсказаний", len(items))
    src = SRC.read_text().splitlines(keepends=True)
    cut = next(i for i, l in enumerate(src) if l.startswith("def summarize("))
    code = "".join(src[:cut]).replace('"soft_deadline": 840, "hard_deadline": 1020', '"soft_deadline": 28000, "hard_deadline": 30000').replace('"chunk": 48', '"chunk": 16')
    assert '"hard_deadline": 30000' in code and '"chunk": 16' in code
    code += MAIN
    compile(code, "run", "exec")
    (KD / "run.py").write_text(code)
    m = json.loads((SRC.parent / "kernel-metadata.json").read_text())
    (KD / "kernel-metadata.json").write_text(json.dumps(dict(id="kratosyan/casmi-fiora-slates-run", title="casmi-fiora-slates-run", code_file="run.py", language="python", kernel_type="script", is_private=True,
        enable_gpu=False, enable_tpu=False, enable_internet=False, dataset_sources=["kratosyan/casmi-fiora-slates"], kernel_sources=["kratosyan/casmi-fiora-wheels"], competition_sources=[], model_sources=[],
        docker_image=m["docker_image"]), indent=1))


if __name__ == "__main__":
    main()
