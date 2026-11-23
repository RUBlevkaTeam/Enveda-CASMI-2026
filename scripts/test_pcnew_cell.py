"""Локальный прогон ячейки make_fork_pcnew.CELL на 60 молекулах R1t: сверка с независимым расчётом по ключам метрики (EXPERIMENTS §190)."""
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_fork_pcnew as M  # noqa: E402
import pseudo2_profile as P  # noqa: E402

run, af = P.SETS["t"]
run = P.ROOT / run
ans = P.answers(af)
sub = pd.read_csv(run / "submission_pre_apex_extlib.csv", dtype=str, keep_default_na=False)
sub = sub[sub.molecule_id.str.startswith("r1t_")].head(60)
pc = json.load(open(run / "pc_lists.json"))
with tempfile.TemporaryDirectory(dir="/mnt/raid/ashot/gen/tmp") as t:
    t = Path(t)
    sub.to_csv(t / "submission.csv", index=False)
    json.dump({m: pc[m] for m in sub.molecule_id if m in pc}, open(t / "pc_lists.json", "w"))
    exec(M.CELL, dict(ROOT=t, PIPELINE_DONE=True, IS_RERUN=True, pd=pd))
    b = pd.read_csv(t / "submission.csv", dtype=str, keep_default_na=False)
    kc = P.keys_for([x for q in (sub, b) for v in q.smiles for x in v.split(";")] + [x for m in sub.molecule_id for x in pc.get(m, {}).get("pc", [])])
    r = P.ranks(b, ans, kc)
    want = {}
    for m, v in zip(sub.molecule_id, sub.smiles):
        ks = {kc.get(x) for x in v.split(";")}
        new = [k for k in dict.fromkeys(kc.get(x) for x in pc.get(m, {}).get("pc", [])) if k and k not in ks]
        want[m] = new.index(ans[m]) + 1 if ans[m] in new else 0
    print("совпало с независимым расчётом:", sum(r[m] == want[m] for m in want), "из", len(want), "| места", sorted(x for x in r.values() if x), "| не совпали", {m: (r[m], want[m]) for m in want if r[m] != want[m]})
    # сторож: пустой канал → ответ базы
    sub.to_csv(t / "submission.csv", index=False)
    json.dump({}, open(t / "pc_lists.json", "w"))
    exec(M.CELL, dict(ROOT=t, PIPELINE_DONE=True, IS_RERUN=True, pd=pd))
    print("сторож оставил базу:", pd.read_csv(t / "submission.csv", dtype=str, keep_default_na=False).smiles.tolist() == sub.smiles.tolist())
    (t / "pc_lists.json").unlink()
    exec(M.CELL, dict(ROOT=t, PIPELINE_DONE=True, IS_RERUN=True, pd=pd))
    print("нет файла — база:", pd.read_csv(t / "submission.csv", dtype=str, keep_default_na=False).smiles.tolist() == sub.smiles.tolist())
