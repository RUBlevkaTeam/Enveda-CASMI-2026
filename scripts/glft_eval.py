"""Трек B, оценка GLACIER на окнах A4R валидации (docs/glacier-ft-plan.md §4): G0 — официальный GL и ворота K0,
G5 — дообученный GL против официального (те же пары, те же окна).

Вход — артефакты этапов BlockGate+ (как у bc-eval --sim): bc/<tag>/meta.json и eval_<сплит>_<режим>_{rows,win,mol}.parquet
(bccore), кадры признаков валидации ltr/<tag>/eval_*.parquet и ltr/<bb_tag>/eval_enveda_bb.parquet (a4pfeat / evalbb —
SMILES строк окна), скоры GL пар валидации (prepare_kaggle_bcsim.py merge → bc/gl_scores.parquet: molecule_id,
cand_smiles, gl, build), по желанию bc/<tag>/gl_queries.parquet (страт sumCE) и наборы весов CALIB (results/).

Что считается по каждому сплит × режим (a, c и enveda_bb) и по пулам (NP-OUT = nph/npo/pcl c вне MSG, TIMS = enveda_bb,
npx вне MSG, sumCE, IN-SPEC):
  1. iso-MRR только по GL в блоке формулы ответа (casmi.glft.evaluate) против A4R на тех же членах и случайного порядка;
     со --gl-new — Δ iso-MRR нового набора против базы (парный бутстреп, кластер — молекула сплита);
  2. сквозная метрика: окно A4R + финальная перестановка GL covered-only (λ = --lam, код ноутбука через
     scripts/ltr.py m2_gl_orders) — MRR базы против A4R и нового против базы, CALIB (точечные веса + все наборы;
     решения — с IN-SPEC на уровне базы, как M2);
  3. --k0: чувствительность K0 — «GL лучше на δ iso-MRR» (перестановки скоров, --k0-seeds повторов), Δ сквозной
     метрики против базы и вердикт K0 (PASS / KILL / INCOMPLETE);
     K0 смотрит и на NP-OUT: если даже при +0.05 сквозная Δ NP-OUT ≤ 0, ветка GO-NP закрыта (go_np_reachable);
  4. со --gl-new — итог G5: GO-NP / GO-T / NO-GO / INCOMPLETE (--pseudo-delta — Δ псевдотеста, если замерен;
     --k0-json — итог G0: закрытая там ветка GO-NP не открывается; --manifest — manifest.json данных дообучения: все
     оцениваемые сплиты были исключены из дообучения (имена и хэш ключей V1), страт NP-OUT-LHO — молекулы NP-OUT, чьи
     запросы [M+H]+ только из отложенных библиотек (их нет в B): подтверждение P1 на V1 берётся с него, иначе прирост
     может быть выученным стилем библиотеки, а не NP-химией).
Продукты: results/glft_<name>.json и results/glft_<name>_mol.parquet (молекулы × сценарии).

  python scripts/glft_eval.py eval --bc-tag bc1 --gl artifacts/bc/gl_scores.parquet --k0 --name g0          # G0
  python scripts/glft_eval.py merge --bc-tag bc1 --src bc/glft/F2 --out artifacts/bc/gl_scores_F2.parquet  # шарды нового GL
  python scripts/glft_eval.py eval --bc-tag bc1 --gl artifacts/bc/gl_scores.parquet \\
      --gl-new artifacts/bc/gl_scores_F2.parquet --name g5_F2                                                # G5
На Kaggle — CPU-кернел scripts/prepare_kaggle_glft_eval.py (входы — выходы этапов bccore, a4pfeat, evalbb и шардов GL).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ltr as lcli  # noqa: E402  scripts/ltr.py: окна, SMILES строк окна, скоры GL, перестановка covered-only

from casmi import calib, config, validation  # noqa: E402
from casmi.glft import data as gd  # noqa: E402
from casmi.glft import evaluate as ev  # noqa: E402

IN_SPEC = "IN-SPEC"
NP_OUT = ("nph_c", "npo_c", "pcl_c")
CALIB_MODES = ("a", "c")
LHO_MIN_N = 20          # подтверждение P1 на V1 — со страта NP-OUT-LHO, если в нём столько оцениваемых молекул


def _py(x):
    return lcli._py(x)


# ---------------- входы ----------------

def load_inputs(art: Path, bc_tag: str, splits: list[str] | None, modes: list[str]) -> tuple[dict, list]:
    """meta.json сборки bc и наборы валидации: [(сплит × режим, win, mol, SMILES строк окна)] — окна и SMILES сверяются
    с кадрами признаков (ltr.m2_window_smiles: окно не от этого кадра — ошибка)."""
    bdir = art / lcli.BC_DIR / bc_tag
    meta = json.loads((bdir / "meta.json").read_text())
    sets = [e for e in meta.get("eval_sets", [])
            if (splits is None or e["split"] in splits) and e["mode"] in set(modes) | {"bb"}]
    if not sets:
        raise ValueError(f"в {bdir} нет наборов валидации для {splits} × {modes}")
    out = []
    for e in sets:
        stem, key = f"eval_{e['split']}_{e['mode']}", f"{e['split']}_{e['mode']}"
        rows, win, mol = (pd.read_parquet(bdir / f"{stem}_{x}.parquet") for x in ("rows", "win", "mol"))
        tag = meta.get("bb_tag") if e["mode"] == "bb" else meta.get("tag")
        fp = art / "ltr" / str(tag) / f"{stem}.parquet"
        if not tag or not fp.exists():
            raise FileNotFoundError(f"нет кадра признаков {fp} (SMILES строк окна; этапы a4pfeat / evalbb)")
        smi = lcli.m2_window_smiles(pd.read_parquet(fp, columns=["molecule_id", "cand_smiles", "_form"]), win, rows, key)
        mol = mol.assign(molecule_id=mol["molecule_id"].astype(str))
        win = win.assign(molecule_id=win["molecule_id"].astype(str), _q=win["_q"].astype(str))
        out.append((key, e, win, mol, smi))
    return meta, out


def read_scores(path: Path, build_id: str | None, col: str, check_build: bool = True) -> tuple[dict, pd.DataFrame]:
    return lcli.read_gl_valid(path, build_id if check_build else None, col)


def check_pairs(key: str, e: dict, win, mol, smi, pairs: pd.DataFrame, name: str) -> dict:
    """Пары скоров — от этих окон (ltr.m2_gl_pairs_check); stale — ошибка (скоры для других окон)."""
    have = set(zip(pairs["molecule_id"], pairs["cand_smiles"]))
    mine = None
    if {"split", "modes"} <= set(pairs.columns):
        sel = (pairs["split"].astype(str).to_numpy() == e["split"]) & pairs["modes"].astype(str).str.split(",").apply(
            lambda x: e["mode"] in x).to_numpy()
        mine = set(zip(pairs["molecule_id"].to_numpy()[sel], pairs["cand_smiles"].to_numpy()[sel]))
    mh = set(mol.loc[mol["has_mh"].to_numpy() == 1, "molecule_id"].astype(str)) if "has_mh" in mol.columns \
        else set(mol["molecule_id"].astype(str))
    ck = lcli.m2_gl_pairs_check(win, smi, mh, have, mine)
    if ck["status"] == "stale":
        raise ValueError(f"{name}: пары GL {key} не от этих окон (нет {ck['n_missing']} из {ck['n_expected']}, "
                         f"лишних {ck['n_extra']})")
    return ck


# ---------------- сквозная метрика ----------------

def e2e_rr(cache: list, smi, glw: np.ndarray, rr0: pd.Series, lam: float, n_win: int) -> tuple[pd.Series, int]:
    """Окно A4R + финальная перестановка GL covered-only → rr всех молекул сплита (вне окна — rr0) и смены топ-1."""
    orders = lcli.m2_gl_orders(cache, smi, glw, lam)
    rr_w, _, top1 = lcli.m2_apply(cache, orders, n_win)
    rr = rr0.copy()
    rr.loc[rr_w.index] = rr_w.to_numpy()
    return rr, top1


def scenario(key: str, e: dict, win, mol, smi, glv_b: dict, glv_n: dict | None, args, sumce: set,
             lho: set | None = None) -> pd.DataFrame:
    """Молекулы одного сплит × режим: страты, rr A4R / GLb / GLn / K0, iso-поля базы (b_*) и нового (n_*); lho —
    молекулы, чьи запросы [M+H]+ только из отложенных библиотек."""
    cache = lcli.l1_cache(win, 25)
    m = mol.set_index("molecule_id")
    rr0 = m["rr0"].astype(np.float64)
    chk = rr0.reindex([str(c[0]) for c in cache]).to_numpy()
    if not np.allclose(chk, [c[7] for c in cache], atol=1e-12):
        raise ValueError(f"{key}: rr окна ≠ rr0 таблицы молекул (окно пересобрано?)")
    groups = ev.window_groups(win)
    glb = lcli.m2_gl_window(win, smi, glv_b)
    isob = ev.iso_per_molecule(win, glb, groups)
    pm = pd.DataFrame({"molecule_id": m.index.astype(str), "scenario": key, "split": e["split"], "mode": e["mode"]})
    for c in ("msg", "has_mh", "nomh", "lib_max", "no_annot", "found", "in_win"):
        pm[c] = m[c].to_numpy() if c in m.columns else np.nan
    pm["msg"] = pm["msg"].fillna("NA").astype(str)
    pm["sumce"] = pm["molecule_id"].isin(sumce)
    pm["lho"] = pm["molecule_id"].isin(lho or set())
    pm["rr_A4R"] = rr0.to_numpy()
    rr_b, t_b = e2e_rr(cache, smi, glb, rr0, args.lam, len(win))
    pm["rr_GLb"] = rr_b.reindex(m.index).to_numpy()
    ib = isob.set_index("molecule_id")
    for c in ("status", "n_block", "n_cov", "rr_gl", "rr_a4r", "rr_rand", "gain"):
        pm[f"b_{c}"] = ib[c].reindex(pm["molecule_id"]).to_numpy()
    pm["b_status"] = pm["b_status"].fillna("not_in_window")
    if glv_n is not None:
        gln = lcli.m2_gl_window(win, smi, glv_n)
        ison = ev.iso_per_molecule(win, gln, groups).set_index("molecule_id")
        rr_n, _ = e2e_rr(cache, smi, gln, rr0, args.lam, len(win))
        pm["rr_GLn"] = rr_n.reindex(m.index).to_numpy()
        for c in ("status", "n_cov", "rr_gl"):
            pm[f"n_{c}"] = ison[c].reindex(pm["molecule_id"]).to_numpy()
        pm["n_status"] = pm["n_status"].fillna("not_in_window")
    if args.k0:
        for t in args.k0_targets:
            q = ev.k0_rate(isob, t)
            acc_rr, acc_iso = np.zeros(len(pm)), np.zeros(len(isob))
            for r in range(args.k0_seeds):
                rng = np.random.default_rng(zlib.crc32(f"{key}|{t}|{r}".encode()))
                gs = ev.improve_scores(glb, isob, q, rng)
                rr_s, _ = e2e_rr(cache, smi, gs, rr0, args.lam, len(win))
                acc_rr += rr_s.reindex(m.index).to_numpy()
                acc_iso += np.nan_to_num(ev.iso_per_molecule(win, gs, groups)["rr_gl"].to_numpy())
            pm[f"rr_K0_{t:g}"] = acc_rr / args.k0_seeds
            pm[f"iso_K0_{t:g}"] = pd.Series(acc_iso / args.k0_seeds, index=isob["molecule_id"]).reindex(
                pm["molecule_id"]).to_numpy()
            pm.attrs.setdefault("k0_q", {})[f"{t:g}"] = q
    pm.attrs["top1_GLb"] = t_b
    return pm


# ---------------- сводки ----------------

def _cl(d: pd.DataFrame) -> np.ndarray:
    return (d["split"].astype(str) + "|" + d["molecule_id"].astype(str)).to_numpy()


def iso_block(d: pd.DataFrame, has_new: bool, k0_targets, n_boot: int) -> dict:
    """iso-сводка набора молекул (статусы базы, GL против A4R на тех же членах, Δ нового против базы, K0)."""
    b = d.rename(columns={f"b_{c}": c for c in ("status", "n_block", "n_cov", "rr_gl", "rr_a4r", "rr_rand", "gain")})
    out = {"base": ev.iso_summary(b, _cl(d), n_boot)}
    if has_new:
        n = d.rename(columns={"n_status": "status", "n_rr_gl": "rr_gl"})
        out["new_vs_base"] = ev.iso_compare(b[["molecule_id", "status", "rr_gl"]], n[["molecule_id", "status", "rr_gl"]],
                                            _cl(d), n_boot)
    ok = (d["b_status"] == "ok").to_numpy()
    for t in k0_targets:
        c = f"iso_K0_{t:g}"
        if c in d.columns and ok.any():
            out[f"K0_{t:g}"] = float((d.loc[ok, c] - d.loc[ok, "b_rr_gl"]).mean())
    return out


def e2e_block(d: pd.DataFrame, has_new: bool, k0_targets, n_boot: int) -> dict:
    cl = _cl(d)
    out = {"n": int(len(d)), "mrr_A4R": float(d["rr_A4R"].mean()) if len(d) else None,
           "GLb-A4R": ev.delta_row(d["rr_A4R"], d["rr_GLb"], cl, n_boot)}
    if has_new:
        out["GLn-GLb"] = ev.delta_row(d["rr_GLb"], d["rr_GLn"], cl, n_boot)
    for t in k0_targets:
        c = f"rr_K0_{t:g}"
        if c in d.columns:
            out[f"K0_{t:g}-GLb"] = ev.delta_row(d["rr_GLb"], d[c], cl, n_boot)
    return out


def pools(pm: pd.DataFrame) -> dict[str, np.ndarray]:
    """Пулы молекул по сценариям (кластер бутстрепа — молекула сплита)."""
    sc, msg, mode = pm["scenario"].to_numpy(), pm["msg"].astype(str).to_numpy(), pm["mode"].to_numpy()
    ac = np.isin(mode, CALIB_MODES)
    lho = pm["lho"].to_numpy(bool) if "lho" in pm.columns else np.zeros(len(pm), bool)
    return {"NP-OUT": np.isin(sc, NP_OUT) & (msg == "OUT"), "NP-OUT-LHO": np.isin(sc, NP_OUT) & (msg == "OUT") & lho,
            "TIMS": sc == "enveda_bb",
            "npx": np.isin(sc, ("npx_a", "npx_c")), "npx-OUT": np.isin(sc, ("npx_a", "npx_c")) & (msg == "OUT"),
            "sumCE": np.isin(sc, ("enveda_bb", "npx_c")) & pm["sumce"].to_numpy(bool),
            "mode_a": mode == "a", "OUT_ac": ac & (msg == "OUT"), "IN-STRUCT_ac": ac & (msg == "IN-STRUCT"),
            "IN-SPEC_ac": ac & (msg == IN_SPEC), "all_ac": ac}


def calib_cmp(pm: pd.DataFrame, new: str, base: str, wsets: dict, n_boot: int, clean: bool) -> dict:
    """Δ CALIB (сценарии режимов a / c, точечные веса — парный бутстреп; все наборы весов); clean — IN-SPEC на уровне
    базы (спектр запроса в MSG: GLACIER на нём учился)."""
    rn, rb = {}, {}
    for k, d in pm[pm["mode"].isin(CALIB_MODES)].groupby("scenario"):
        idx = d["molecule_id"].astype(str).to_numpy()
        b = pd.Series(d[base].to_numpy(np.float64), index=idx)
        n = pd.Series(d[new].to_numpy(np.float64), index=idx)
        if clean:
            n = n.where(~pd.Series(d["msg"].astype(str).eq(IN_SPEC).to_numpy(), index=idx), b)
        rn[k], rb[k] = n, b
    point = {k: w for k, w in wsets["point"].items() if k in rn}
    if not point:
        return {"delta": None, "ci": [None, None], "robustness": [], "missing": sorted(wsets["point"])}
    dc, lo, hi = calib.paired_bootstrap(rn, rb, point, n_boot=n_boot)
    rob = calib.robustness_table(rn, rb, wsets)
    return {"delta": dc, "ci": [lo, hi], "robustness": rob.reset_index(names="set").to_dict("records"),
            "missing": sorted(k for k, w in wsets["point"].items() if w > 0 and k not in rn)}


def load_weights(art: Path) -> dict:
    try:
        return calib.load_weight_sets(art / "results")
    except FileNotFoundError:
        import error_decomp as ed
        return {"point": dict(ed.POINT_WEIGHTS)}


def summarize(pm: pd.DataFrame, args, wsets: dict) -> dict:
    has_new = "rr_GLn" in pm.columns
    k0t = list(args.k0_targets) if args.k0 else []
    out = {"scenarios": {}, "pools": {}, "calib": {}}
    for k, d in pm.groupby("scenario", sort=False):
        s = {"iso": iso_block(d, has_new, k0t, args.n_boot), "e2e": e2e_block(d, has_new, k0t, args.n_boot),
             "iso_by_msg": {x: iso_block(g, has_new, (), args.n_boot)["base"] for x, g in d.groupby("msg")}}
        s["k0_q"] = (pm.attrs.get("k0_q") or {}).get(k)
        out["scenarios"][k] = s
    for name, msk in pools(pm).items():
        d = pm[msk]
        if len(d):
            out["pools"][name] = {"iso": iso_block(d, has_new, k0t, args.n_boot),
                                  "e2e": e2e_block(d, has_new, k0t, args.n_boot)}
    pairs = [("rr_GLb", "rr_A4R", "GLb-A4R")]
    if has_new:
        pairs.append(("rr_GLn", "rr_GLb", "GLn-GLb"))
    pairs += [(f"rr_K0_{t:g}", "rr_GLb", f"K0_{t:g}-GLb") for t in k0t]
    for new, base, name in pairs:
        out["calib"][name] = {"clean": calib_cmp(pm, new, base, wsets, args.n_boot, True),
                              "all": calib_cmp(pm, new, base, wsets, args.n_boot, False)}
    if k0t:
        t = ev.K0_TARGET if ev.K0_TARGET in k0t else k0t[len(k0t) // 2]
        sc = out["scenarios"]
        d = {"calib": out["calib"][f"K0_{t:g}-GLb"]["clean"]["delta"],
             "npx_c": (sc.get("npx_c") or {}).get("e2e", {}).get(f"K0_{t:g}-GLb", {}).get("delta"),
             "enveda_bb": (sc.get("enveda_bb") or {}).get("e2e", {}).get(f"K0_{t:g}-GLb", {}).get("delta")}
        npo_e2e = (out["pools"].get("NP-OUT") or {}).get("e2e", {})
        np_vals = {f"{tt:g}": (npo_e2e.get(f"K0_{tt:g}-GLb") or {}).get("delta") for tt in k0t}
        out["k0"] = {"target": t, **ev.k0_verdict(d, np_vals)}
    if has_new:
        po, sc = out["pools"], out["scenarios"]
        lho = (po.get("NP-OUT-LHO") or {}).get("iso", {}).get("new_vs_base")
        use_lho = bool(lho and (lho.get("n") or 0) >= LHO_MIN_N)
        npo = lho if use_lho else (po.get("NP-OUT") or {}).get("iso", {}).get("new_vs_base")
        tb = (po.get("TIMS") or {}).get("iso", {}).get("new_vs_base")
        v1_np = (npo["delta"], npo["ci"][0]) if npo and npo["n"] else None
        v1_np_pool = "NP-OUT-LHO" if use_lho else "NP-OUT"
        m = {"np_out": v1_np, "tims": {"enveda_bb": (tb["delta"], tb["ci"][0])} if tb and tb["n"] else {},
             "calib": out["calib"]["GLn-GLb"]["clean"]["delta"],
             "npx_c": (sc.get("npx_c") or {}).get("e2e", {}).get("GLn-GLb", {}).get("delta"),
             "enveda_bb": (sc.get("enveda_bb") or {}).get("e2e", {}).get("GLn-GLb", {}).get("delta"),
             "mode_a": (po.get("mode_a") or {}).get("e2e", {}).get("GLn-GLb", {}).get("delta"),
             "pseudo": args.pseudo_delta}
        k0j = getattr(args, "k0_json", None)
        if k0j:
            m["go_np_reachable"] = (json.loads(Path(k0j).read_text()).get("k0") or {}).get("go_np_reachable")
        basis = f"V1 (без V2): P1 — V1 {v1_np_pool}, P2 — enveda_bb"
        v2 = json.loads(Path(args.v2_json).read_text())["splits"] if getattr(args, "v2_json", None) else None
        if v2:
            b, a = (v2.get("V2-B") or {}).get("cmp"), (v2.get("V2-A") or {}).get("cmp")
            m["np_out"] = (b["delta"], b["ci"][0]) if b and b.get("n") else None
            if a and a.get("n"):
                m["tims"]["V2-A"] = (a["delta"], a["ci"][0])
            basis = f"V2 + V1: P1 — V2-B (V1 {v1_np_pool} — подтверждение знака), P2 — V2-A и enveda_bb"
        out["final"] = {"inputs": m, **ev.final_verdict(m), "basis": basis}
        if v2:   # подтверждение P1 на V1 NP-OUT: знак Δ не против V2-B
            ok = None if v1_np is None or v1_np[0] is None else bool(v1_np[0] >= 0)
            out["final"]["go_np"][f"P1 V1 {v1_np_pool}>=0"] = ok
            if out["final"]["verdict"] == "GO-NP" and ok is not True:
                out["final"]["verdict"] = "GO-T" if ev._all(out["final"]["go_t"]) is True else (
                    "INCOMPLETE" if ok is None else "NO-GO")
    return out


def _f(x, nd: int = 4, sign: bool = True) -> str:
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def _d(r: dict | None) -> str:
    if not r or r.get("delta") is None:
        return "—"
    lo, hi = r["ci"]
    return f"{r['delta']:+.4f} [{lo:+.4f}, {hi:+.4f}] ({r['fix']}/{r['brk']})"


def markdown(s: dict) -> str:
    has_new = s["gl_new"] is not None
    L = [f"## GLACIER на окнах A4R: {s['name']} (bc {s['bc_tag']}, λ {s['lam']})", "",
         "| сценарий | n | оцен. iso | iso GL | iso A4R | случ. | MRR A4R | Δ GLb−A4R (fix/brk)"
         + (" | Δ iso new−base | Δ GLn−GLb" if has_new else "") + " |",
         "|---|---|---|---|---|---|---|---" + ("|---|---" if has_new else "") + "|"]
    for k, r in list(s["scenarios"].items()) + [(f"**{k}**", v) for k, v in s["pools"].items()]:
        b, e = r["iso"]["base"], r["e2e"]
        row = (f"| {k} | {e['n']} | {b['n_eval']} | {_f(b.get('iso_gl'), 3, False)} | "
               f"{_f(b.get('iso_a4r'), 3, False)} | {_f(b.get('iso_rand'), 3, False)} | {_f(e['mrr_A4R'], 3, False)} | "
               f"{_d(e['GLb-A4R'])}")
        if has_new:
            row += f" | {_d(r['iso'].get('new_vs_base'))} | {_d(e.get('GLn-GLb'))}"
        L.append(row + " |")
    L.append("")
    for name, c in s["calib"].items():
        cl, al = c["clean"], c["all"]
        L.append(f"- CALIB {name}: {_f(cl['delta'])} [{_f(cl['ci'][0])}, {_f(cl['ci'][1])}] (без IN-SPEC в решении); "
                 f"все молекулы {_f(al['delta'])}" + (f"; нет сценариев {cl['missing']}" if cl.get("missing") else ""))
    if "k0" in s:
        k = s["k0"]
        L += ["", f"**K0** (iso-MRR GL +{k['target']:g} во всех блоках): {k['verdict']} — "
              + ", ".join(f"{a} {_f(b)}" for a, b in k["values"].items())
              + f"; NP-OUT {', '.join(f'+{a}: {_f(b)}' for a, b in (k.get('np_out') or {}).items())}, "
              f"GO-NP достижима: {k.get('go_np_reachable')}, ветки {k.get('branches')}", ""]
        L.append("| сценарий / пул | " + " | ".join(f"Δ iso K0 {t:g} | Δ MRR K0 {t:g}" for t in s["k0_targets"]) + " |")
        L.append("|---|" + "---|---|" * len(s["k0_targets"]))
        for k_, r in list(s["scenarios"].items()) + list(s["pools"].items()):
            cells = []
            for t in s["k0_targets"]:
                cells.append(_f(r["iso"].get(f"K0_{t:g}")))
                cells.append(_d(r["e2e"].get(f"K0_{t:g}-GLb")))
            L.append(f"| {k_} | " + " | ".join(cells) + " |")
    if "final" in s:
        f = s["final"]
        L += ["", f"**Итог G5: {f['verdict']}** ({f['basis']})",
              "- GO-NP: " + ", ".join(f"{a} {b}" for a, b in f["go_np"].items()),
              "- GO-T: " + ", ".join(f"{a} {b}" for a, b in f["go_t"].items())]
    return "\n".join(L)


# ---------------- манифест данных дообучения ----------------

def check_manifest(man: dict, art: Path, sets: list) -> dict:
    """Все оцениваемые сплиты были исключены из дообучения: имена — в manifest.v1_splits; если файлы сплитов есть —
    хэш ключей ответов этих сплитов = manifest.keys_sha.v1 (иначе дообучение видело другие ответы)."""
    names = list(man.get("v1_splits") or [])
    ev_splits = sorted({e["split"] for _, e, *_ in sets})
    miss = sorted(set(ev_splits) - set(names))
    if miss:
        raise ValueError(f"манифест данных: сплиты оценки {miss} не исключались из дообучения (v1_splits {names})")
    sd = art / "splits"
    status = "names"
    if names and all((sd / f"{n}.parquet").exists() for n in names):
        keys = set().union(*(validation.Split.load(sd, n).holdout_keys for n in names))
        sha = gd.keys_sha(keys)
        if sha != (man.get("keys_sha") or {}).get("v1"):
            raise ValueError(f"манифест данных: хэш ключей V1 {sha[:12]}… ≠ {str((man.get('keys_sha') or {}).get('v1'))[:12]}… "
                             f"— дообучение исключало другие ответы")
        status = "keys_sha"
    return {"status": status, "v1_splits": names, "eval_splits": ev_splits,
            "v2b_holdout_libs": list(man.get("v2b_holdout_libs") or [])}


def lho_molecules(art: Path, split: str, libs: list[str]) -> set | None:
    """Молекулы сплита, у которых все запросы [M+H]+ (вход GL) из отложенных библиотек; нет файла сплита — None."""
    p = art / "splits" / f"{split}.parquet"
    if not libs or not p.exists():
        return None
    q = pd.read_parquet(p)
    if "ingest_lib" not in q.columns:
        return None
    q = q[q["adduct"].astype(str).str.strip().eq("[M+H]+").to_numpy()]
    g = q.groupby(q["molecule_id"].astype(str))["ingest_lib"].agg(lambda x: set(map(str, x)))
    return {m for m, ls in g.items() if ls and ls <= set(libs)}


# ---------------- команда ----------------

def cmd_eval(args) -> dict:
    t0 = time.time()
    art = config.artifacts_dir()
    meta, sets = load_inputs(art, args.bc_tag, args.splits, args.modes)
    bid = (meta.get("train") or {}).get("build_id")
    gl_b = Path(args.gl) if args.gl else art / lcli.BC_DIR / "gl_scores.parquet"
    glv_b, pairs_b = read_scores(gl_b, bid, args.gl_col, not args.no_build_check)
    glv_n = None
    if args.gl_new:
        glv_n, pairs_n = read_scores(Path(args.gl_new), bid, args.gl_new_col, not args.no_build_check)
    gq_path = art / lcli.BC_DIR / args.bc_tag / "gl_queries.parquet"
    sumce = ev.sumce_molecules(pd.read_parquet(gq_path)) if gq_path.exists() else set()
    man_info, lho = None, {}
    if args.manifest:
        man_info = check_manifest(json.loads(Path(args.manifest).read_text()), art, sets)
        for sp in sorted({e["split"] for _, e, *_ in sets}):
            lho[sp] = lho_molecules(art, sp, man_info["v2b_holdout_libs"])
        man_info["lho"] = {k: (None if v is None else len(v)) for k, v in lho.items()}
        print(f"  манифест данных: {man_info}", flush=True)
    if args.k0_json and not Path(args.k0_json).exists():
        raise FileNotFoundError(f"--k0-json {args.k0_json}: нет итога G0")
    checks, parts = {}, []
    for key, e, win, mol, smi in sets:
        checks[key] = {"base": check_pairs(key, e, win, mol, smi, pairs_b, gl_b.name)}
        if glv_n is not None:
            checks[key]["new"] = check_pairs(key, e, win, mol, smi, pairs_n, Path(args.gl_new).name)
        pm = scenario(key, e, win, mol, smi, glv_b, glv_n, args, sumce, lho.get(e["split"]))
        parts.append(pm)
        ok = pm["b_status"].eq("ok")
        print(f"  {key}: {len(pm)} молекул, iso оценено {int(ok.sum())}, iso GL {pm.loc[ok, 'b_rr_gl'].mean():.4f} "
              f"(A4R {pm.loc[ok, 'b_rr_a4r'].mean():.4f}), MRR A4R {pm['rr_A4R'].mean():.4f} → GLb "
              f"{pm['rr_GLb'].mean():.4f}" + (f" → GLn {pm['rr_GLn'].mean():.4f}" if glv_n is not None else "")
              + f" ({time.time() - t0:.0f}s)", flush=True)
    k0q = {p["scenario"].iloc[0]: p.attrs.get("k0_q") for p in parts if len(p)}
    pm = pd.concat(parts, ignore_index=True)
    pm.attrs["k0_q"] = k0q
    wsets = load_weights(art)
    s = summarize(pm, args, wsets)
    summary = {"name": args.name, "bc_tag": args.bc_tag, "build_id": bid, "lam": args.lam, "gl_base": str(gl_b),
               "gl_new": args.gl_new, "n_sumce": len(sumce), "k0_targets": list(args.k0_targets) if args.k0 else [],
               "k0_seeds": args.k0_seeds if args.k0 else 0, "weights": wsets["point"], "weight_sets": list(wsets),
               "pairs_check": checks, "manifest": man_info, "k0_json": args.k0_json, **s,
               "seconds": round(time.time() - t0)}
    res = art / "results"
    res.mkdir(exist_ok=True)
    lcli._write_text(res / f"glft_{args.name}.json", json.dumps(_py(summary), indent=1, ensure_ascii=False))
    pm.to_parquet(lcli._dst(res / f"glft_{args.name}_mol.parquet"), index=False)
    print(markdown(summary))
    return summary


SHARD_RE = r"gl_scores_(\d+)of(\d+)\.parquet"


def merge_shards(art: Path, bc_tag: str, src: str, out: Path, cands: Path | None = None) -> dict:
    """Шарды скоров GL (кернел prepare_kaggle_glft_score.py: <src>/gl_scores_<k>of<n>.parquet, пары шарда —
    crc32(molecule_id) % n == k, как у bcsim) → один файл в формате bc/gl_scores.parquet. Проверки: все k из n;
    V1 (cands не задан) — сборка bc = текущей и объединение пар = парам валидации gl_cands.parquet; бенч V2 (cands —
    v2_cands.parquet) — объединение пар = парам бенча."""
    import re
    bdir = art / lcli.BC_DIR / bc_tag
    files = {}
    for p in sorted((art / src).glob("gl_scores_*of*.parquet")):
        m = re.fullmatch(SHARD_RE, p.name)
        if m:
            files[(int(m.group(1)), int(m.group(2)))] = p
    if not files:
        raise FileNotFoundError(f"нет шардов {art / src}/gl_scores_<k>of<n>.parquet")
    ns = {n for _, n in files}
    if len(ns) != 1:
        raise ValueError(f"шарды разной нарезки: {sorted(files)}")
    n = ns.pop()
    miss = sorted(set(range(n)) - {k for k, _ in files})
    if miss:
        raise ValueError(f"нет шардов {miss} из {n}")
    g = pd.concat([pd.read_parquet(p) for _, p in sorted(files.items())], ignore_index=True)
    if cands is None:
        bid = (json.loads((bdir / "meta.json").read_text()).get("train") or {}).get("build_id")
        got = set(g["build"].astype(str)) if "build" in g.columns else {"?"}
        if got != {str(bid)}:
            raise ValueError(f"шарды {src}: сборка bc {sorted(got)}, строки {bc_tag} — {bid}")
        c = pd.read_parquet(bdir / "gl_cands.parquet")
        c = c[c["set"] == "valid"]
    else:
        c = pd.read_parquet(cands)
    want = set(zip(c["molecule_id"].astype(str), c["cand_smiles"]))
    have = set(zip(g["molecule_id"].astype(str), g["cand_smiles"]))
    if g.duplicated(["molecule_id", "cand_smiles"]).any() or have != want:
        what = "бенча" if cands else "валидации gl_cands"
        raise ValueError(f"шарды {src}: пары ≠ парам {what} ({len(have)} против {len(want)}, "
                         f"дублей {int(g.duplicated(['molecule_id', 'cand_smiles']).sum())})")
    g["gl"] = pd.to_numeric(g["gl"], errors="coerce").astype(np.float64)
    out.parent.mkdir(parents=True, exist_ok=True)
    g.to_parquet(lcli._dst(out), index=False)
    info = {"src": src, "n_shards": n, "n_pairs": int(len(g)), "scored": float(np.isfinite(g["gl"]).mean()),
            "status": {str(a): int(b) for a, b in g["status"].value_counts().items()} if "status" in g.columns else {}}
    print(f"  шарды {src}: {info} → {out}", flush=True)
    return info


def _score_map(path: Path, col: str = "gl") -> dict:
    g = pd.read_parquet(path)
    v = pd.to_numeric(g[col], errors="coerce").to_numpy(np.float64)
    ok = np.isfinite(v)
    return dict(zip(zip(g["molecule_id"].astype(str).to_numpy()[ok], g["cand_smiles"].to_numpy()[ok]), v[ok]))


def cmd_v2(args) -> dict:
    """Бенч V2 (v2_cands.parquet из glft_prep): iso-MRR GL по сплитам V2-A / V2-B / V2-X, база против нового."""
    c = pd.read_parquet(args.cands)
    base = _score_map(Path(args.gl))
    new = _score_map(Path(args.gl_new)) if args.gl_new else base
    r = ev.v2_compare(c, base, new, args.n_boot)
    out = {"cands": str(args.cands), "gl_base": str(args.gl), "gl_new": args.gl_new, "splits": r}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(_py(out), indent=1, ensure_ascii=False))
    for k, x in r.items():
        print(f"  {k}: оценено {x['n_eval']} из {x['n']}, iso GL база {_f(x['iso_base'], 4, False)} → новый "
              f"{_f(x['iso_new'], 4, False)} (случайно {_f(x['rand'], 4, False)}); Δ {_d(x['cmp'])}", flush=True)
    return out


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("eval", help="G0 / G5: iso-MRR GL, сквозная метрика, K0, итог")
    e.add_argument("--bc-tag", default="bc1")
    e.add_argument("--gl", default=None, help="скоры GL базы (официальный; по умолчанию artifacts/bc/gl_scores.parquet)")
    e.add_argument("--gl-col", default="gl")
    e.add_argument("--gl-new", default=None, help="скоры нового GL (дообученный) в том же формате")
    e.add_argument("--gl-new-col", default="gl")
    e.add_argument("--no-build-check", action="store_true", help="не сверять колонку build скоров со сборкой bc")
    e.add_argument("--splits", nargs="+", default=None, help="по умолчанию — все наборы meta.json")
    e.add_argument("--modes", nargs="+", default=list(CALIB_MODES), choices=list(CALIB_MODES))
    e.add_argument("--lam", type=float, default=lcli.M2_GL_LAM, help="вес z(GL) финальной перестановки (GL_LAM)")
    e.add_argument("--n-boot", type=int, default=1000)
    e.add_argument("--k0", action="store_true", help="чувствительность K0 и вердикт")
    e.add_argument("--k0-targets", nargs="+", type=float, default=list(ev.K0_TARGETS))
    e.add_argument("--k0-seeds", type=int, default=10)
    e.add_argument("--pseudo-delta", type=float, default=None, help="Δ MRR псевдотеста нового GL (если замерен)")
    e.add_argument("--v2-json", default=None, help="итог glft_eval.py v2 (бенч V2) — в итог G5 (P1 по V2-B, P2 + V2-A)")
    e.add_argument("--manifest", default=None,
                   help="manifest.json данных дообучения (G5): сверка исключённых сплитов V1, страт NP-OUT-LHO")
    e.add_argument("--k0-json", default=None, help="итог G0 (results/glft_g0.json): закрытая ветка GO-NP")
    e.add_argument("--name", default="g0")
    v = sub.add_parser("v2", help="бенч V2: iso-MRR GL по сплитам, база против нового")
    v.add_argument("--cands", required=True, help="v2_cands.parquet (glft_prep)")
    v.add_argument("--gl", required=True, help="скоры базы (molecule_id, cand_smiles, gl)")
    v.add_argument("--gl-new", default=None)
    v.add_argument("--out", default=None)
    v.add_argument("--n-boot", type=int, default=1000)
    m = sub.add_parser("merge", help="шарды скоров нового GL → один файл (формат bc/gl_scores.parquet)")
    m.add_argument("--bc-tag", default="bc1")
    m.add_argument("--src", required=True, help="папка шардов внутри artifacts, например bc/glft/F2")
    m.add_argument("--out", required=True)
    m.add_argument("--cands", default=None, help="v2_cands.parquet — шарды бенча V2 (без сверки сборки bc)")
    return ap


def main(argv: list[str] | None = None):
    args = build_parser().parse_args(argv)
    if args.cmd == "eval":
        return cmd_eval(args)
    if args.cmd == "v2":
        return cmd_v2(args)
    if args.cmd == "merge":
        return merge_shards(config.artifacts_dir(), args.bc_tag, args.src, Path(args.out),
                            Path(args.cands) if args.cands else None)


if __name__ == "__main__":
    main()
