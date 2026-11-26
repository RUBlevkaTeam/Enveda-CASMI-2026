"""Оценка полных прогонов баз 0.516 на псевдотестах (EXPERIMENTS §206): `make_fork_pseudo3.py` → pseudo_lists.zip от сокомандников.

  .venv/bin/python scripts/pseudo3_eval.py h      # R1h; tln — R1t + R1l + R1n

Списки лежат в /mnt/raid/ashot/gen/pseudo3/<база>_<набор>/x (распакованный pseudo_lists.zip). Печать: (1) профиль по этапам каждой базы
(MRR, места ответа, ΔRR к предыдущему этапу); (2) итог баз с ExtLib и без его вклада (у ExtLib на псевдотестах возможна утечка: ответ
лежит во внешней библиотеке); (3) сравнение баз по молекулам и простые слияния: где лидеры баз разные — 1-е место одной, 2-е другой.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import pseudo2_profile as P  # noqa: E402

G = Path("/mnt/raid/ashot/gen/pseudo3")
COMMON = ["submission_reference", "submission_e004_control", "submission_e006_control", "submission_baseline0465", "submission_public0466",
          "submission_control_V2", "variants/submission_CUSTOM", "submission_before_mass_lead"]
ORDER = {"vt509b": COMMON + ["submission_before_rr8", "submission_pre_n035net", "submission_pre_alead", "alead/submission_alead",
                             "submission_pre_apex_extlib", "submission_pre_aprior", "submission_pre_uniq", "submission_pre_npx", "submission_pre_e180x",
                             "submission_before_vt", "submission"],
         "p509b": COMMON + ["submission_pre_dualsync", "submission_pre_n1c", "submission_pre_n1c_dl1", "submission_pre_alead", "alead/submission_alead",
                            "submission_pre_apex_extlib", "submission_pre_p5tail", "submission_pre_fr325", "submission_pre_aprior", "submission_pre_uniq",
                            "submission_pre_npx", "submission_pre_e180x", "submission_before_vt", "submission"]}
ANS = {"h": {"": "artifacts/pseudo_h/answers.csv"},
       "tln": {"r1t_": "artifacts/pseudo_e180/answers.csv", "r1l_": "artifacts/pseudo_light/answers.csv", "r1n_": "artifacts/pseudo/answers.csv"}}


def rr(r):
    return {m: (1 / x if x else 0.0) for m, x in r.items()}


def boot(d, n=4000):
    d = np.asarray(d, float)
    b = d[np.random.default_rng(0).integers(0, len(d), (n, len(d)))].sum(1)
    return f"{d.sum():+.2f} [{np.percentile(b, 2.5):+.2f}; {np.percentile(b, 97.5):+.2f}]"


def main(which):
    ans = P.answers(ANS[which])
    subs = {}
    for base, order in ORDER.items():
        x = G / f"{base}_{which}" / "x"
        if not x.exists():
            print(base, "нет прогона", x)
            continue
        subs[base] = {s: pd.read_csv(x / f"{s}.csv", dtype=str, keep_default_na=False) for s in order if (x / f"{s}.csv").exists()}
    kc = P.keys_for([v for b in subs.values() for t in b.values() for s in t.smiles for v in s.split(";") if v])
    R = {}
    for base, st in subs.items():
        print(f"\n== {base} / {which}")
        print(f"{'этап':34s} {'n':>4s} {'MRR':>7s} {'1':>4s} {'2':>4s} {'3-25':>5s} {'нет':>4s} | ΔRR к предыдущему, +лидеры / −лидеры")
        prev = None
        R[base] = {}
        for s, t in st.items():
            r = P.ranks(t, ans, kc)
            R[base][s] = r
            v = list(r.values())
            line = (f"{s:34s} {len(v):4d} {sum(1 / x for x in v if x) / len(v):7.4f} {sum(x == 1 for x in v):4d} {sum(x == 2 for x in v):4d} "
                    f"{sum(x > 2 for x in v):5d} {sum(x == 0 for x in v):4d}")
            if prev is not None:
                a, b = rr(prev), rr(r)
                d = sum(b[m] - a[m] for m in r)
                if abs(d) > 1e-9 or any(prev[m] != r[m] for m in r):
                    line += f" | {d:+6.2f}, {sum(prev[m] != 1 and r[m] == 1 for m in r)} / {sum(prev[m] == 1 and r[m] != 1 for m in r)}"
                else:
                    line += " | без изменений"
            print(line)
            prev = r
    if len(R) < 2:
        return
    a, b = R["vt509b"], R["p509b"]
    fa, fb = rr(a["submission"]), rr(b["submission"])
    ms = sorted(fa)
    print(f"\n== итог: vt509b {sum(fa.values()) / len(ms):.4f}, p509b {sum(fb.values()) / len(ms):.4f}; p509b − vt509b ΣRR {boot([fb[m] - fa[m] for m in ms])}")
    # вклад ExtLib: разница pre_apex_extlib → следующий этап в каждой базе; итог без ExtLib = итог − этот вклад по молекулам
    for base, nxt in (("vt509b", "submission_pre_aprior"), ("p509b", "submission_pre_p5tail")):
        e0, e1 = rr(R[base]["submission_pre_apex_extlib"]), rr(R[base][nxt])
        print(f"   ExtLib в {base}: ΣRR {sum(e1[m] - e0[m] for m in ms):+.2f}, изменённых молекул {sum(abs(e1[m] - e0[m]) > 1e-9 for m in ms)}")
    ea = {m: rr(a["submission_pre_aprior"])[m] - rr(a["submission_pre_apex_extlib"])[m] for m in ms}
    eb = {m: rr(b["submission_pre_p5tail"])[m] - rr(b["submission_pre_apex_extlib"])[m] for m in ms}
    print(f"   без вклада ExtLib: p509b − vt509b {boot([(fb[m] - eb[m]) - (fa[m] - ea[m]) for m in ms])}")
    ra, rb = a["submission"], b["submission"]
    print(f"   по молекулам: лучше p509b {sum(fb[m] > fa[m] + 1e-9 for m in ms)}, лучше vt509b {sum(fa[m] > fb[m] + 1e-9 for m in ms)}, "
          f"1-е только у p509b {sum(rb[m] == 1 and ra[m] != 1 for m in ms)}, только у vt509b {sum(ra[m] == 1 and rb[m] != 1 for m in ms)}")
    # слияния списков: чередование и «лидер одной, второй — лидер другой»
    la = dict(zip(*[subs["vt509b"]["submission"][c] for c in ("molecule_id", "smiles")]))
    lb = dict(zip(*[subs["p509b"]["submission"][c] for c in ("molecule_id", "smiles")]))

    def keys(s):
        out = []
        for x in s.split(";"):
            k = kc.get(x)
            if k and k not in out:
                out.append(k)
        return out

    def score(lists):
        r = {}
        for m in ms:
            L = lists[m][:25]
            r[m] = 1 / (L.index(ans[m]) + 1) if ans[m] in L else 0.0
        return r

    KA = {m: keys(la[m]) for m in ms}
    KB = {m: keys(lb[m]) for m in ms}
    print(f"   лидеры баз различаются у {sum(KA[m][:1] != KB[m][:1] for m in ms)} молекул из {len(ms)}")
    for name, first, second in (("vt509b, на 2-е лидер p509b", KA, KB), ("p509b, на 2-е лидер vt509b", KB, KA)):
        L = {}
        for m in ms:
            x = list(first[m])
            if second[m] and second[m][0] != x[0]:
                if second[m][0] in x:
                    x.remove(second[m][0])
                x.insert(1, second[m][0])
            L[m] = x
        s = score(L)
        print(f"   слияние «{name}»: MRR {sum(s.values()) / len(ms):.4f}, к vt509b {boot([s[m] - fa[m] for m in ms])}, к p509b {boot([s[m] - fb[m] for m in ms])}")
    L = {}
    for m in ms:
        x = []
        for p, q in zip(KA[m] + [None] * 25, KB[m] + [None] * 25):
            for k in (p, q):
                if k and k not in x:
                    x.append(k)
        L[m] = x
    s = score(L)
    print(f"   чередование vt509b / p509b: MRR {sum(s.values()) / len(ms):.4f}, к vt509b {boot([s[m] - fa[m] for m in ms])}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "h")
