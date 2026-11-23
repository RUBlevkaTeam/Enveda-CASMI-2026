"""Прогон ячейки двух проходов (make_fork_alead.CELL + CELL2) на списках R1n/R1t/R1l и R1h с настоящими хранилищами (EXPERIMENTS §188).

  .venv/bin/python scripts/test_alead_two_pass_cell.py

Ожидание: то же, что scripts/alead_two_pass.py (h: замен первого прохода 7; второй меняет только нетронутые строки).
"""
import shutil
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "scripts"))
import make_fork_alead as M  # noqa: E402
import pseudo2_profile as P  # noqa: E402
from alead_store_check import TEST  # noqa: E402

AT = Path("/mnt/raid/ashot/gen/ext/iceberg_atlas")
src = {"isdb.py": (R / "src/casmi/isdb.py").read_text(), "alead.py": (R / "src/casmi/alead.py").read_text()}
cell = M.CELL.replace("__MODE__", repr("layer")).replace("__GAP2__", "0.75").replace("__SRC__", repr(src)).replace("__RUNNER__", repr((R / "scripts/kaggle_alead_runner.py").read_text()))
for which in ("h", "t"):
    run, af = P.SETS[which]
    with tempfile.TemporaryDirectory(dir="/mnt/raid/ashot/gen/tmp") as w:
        w = Path(w)
        (w / "comp").mkdir()
        for n in ("submission.csv", "submission_pre_apex_extlib.csv"):
            shutil.copy(R / run / "submission_pre_apex_extlib.csv", w / n)
        shutil.copy(R / run / "frozen_candidate_evidence.parquet", w)
        shutil.copy(R / TEST[which], w / "comp/test.parquet")
        g = dict(ROOT=w, COMP=w / "comp", NB_T0=time.time(), PIPELINE_DONE=True, IS_RERUN=True, pd=pd)
        exec(cell.replace("def _al_layer", f"def _al_store():\n    return {str(AT / 'store_versions/v2/atlas_store.npz')!r}\n\n\ndef _al_layer"), g)
        one = pd.read_csv(w / "submission.csv", dtype=str, keep_default_na=False)
        exec(M.CELL2.replace("def _al2_layer", f"def _al2_store():\n    return {str(AT / 'atlas_store_np.npz')!r}\n\n\ndef _al2_layer"), g)
        two, base = pd.read_csv(w / "submission.csv", dtype=str, keep_default_na=False), pd.read_csv(w / "submission_pre_alead.csv", dtype=str, keep_default_na=False)
        ch1, ch2 = base.smiles != one.smiles, one.smiles != two.smiles
        print("ИТОГ", which, "первый проход", int(ch1.sum()), "второй", int(ch2.sum()), "пересечение", int((ch1 & ch2).sum()))
        assert not (ch1 & ch2).any()
