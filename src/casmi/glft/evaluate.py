"""Оценка GLACIER на окнах A4R валидации (трек B, docs/glacier-ft-plan.md §4): G0 (официальный GL) и G5 (дообученный
против официального).

Окно — кадр blockgate.select_blocks (bc-build: bc/<tag>/eval_<сплит>_<режим>_win.parquet): строки топ-60 A4R молекулы в
порядке _wrank, группа формулы _form, метка label (1 — ключ ответа). Скор GL строки окна — по (molecule_id, SMILES)
(scripts/ltr.py m2_gl_window), NaN — нет скора (раннер не покрыл кандидата или у молекулы нет спектра [M+H]+).

iso-MRR GL — качество модели в чистом виде: место ответа по скору GL среди ПОКРЫТЫХ членов блока его формулы в окне
(конкуренты — покрытые члены блока, кроме строк ответа; ничьи — среднее 1/место; ответ без скора или без покрытых
конкурентов — молекула не оценивается). Рядом — место ответа по A4R среди тех же членов и случайный порядок H(n)/n.

Чувствительность K0: «GL лучше на δ iso-MRR» моделируется перестановкой скоров — у доли q блоков ответ меняется скором с
ближайшим покрытым конкурентом выше (поднимается на одно место по GL; набор значений блока тот же, масштаб z не
меняется); q подбирается так, чтобы ожидаемый прирост iso-MRR сценария был δ. Сквозная метрика (окно A4R + финальная
перестановка GL covered-only) на таких скорах показывает, переносится ли прирост качества GL в MRR.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

# ---------------- ворота (заданы заранее, docs/glacier-ft-plan.md §4) ----------------
K0_TARGET = 0.03                     # моделируемый прирост iso-MRR GL во всех блоках
K0_TARGETS = (0.01, 0.03, 0.05)      # кривая чувствительности (вердикт — по K0_TARGET)
K0_MIN = {"calib": 0.001, "npx_c": 0.005, "enveda_bb": 0.005}   # отсечь, если ВСЕ Δ ниже
K0_NP_TARGET = 0.05                  # ветка GO-NP достижима, только если сквозная Δ NP-OUT при этой цели > K0_NP_MIN
K0_NP_MIN = 0.0

GO_NP = {"np_out_delta": 0.015, "np_out_lo": 0.0, "tims_delta": 0.0, "tims_lo": -0.005}
GO_T = {"np_out_delta": -0.005, "np_out_lo": -0.015, "tims_delta": 0.02, "tims_lo": 0.0}
E2E_MIN = {"calib": 0.0, "npx_c_np": -0.005, "npx_c_t": 0.0, "enveda_bb": 0.0, "mode_a": -0.003, "pseudo": -0.007}

ISO_STATUS = ("ok", "no_answer", "ans_uncovered", "single")


# ---------------- iso-MRR по блоку формулы ответа ----------------

def window_groups(win: pd.DataFrame) -> list[tuple[str, np.ndarray]]:
    """[(molecule_id, позиции строк окна в порядке места)] — порядок молекул как в окне (как ltr.l1_cache)."""
    out = []
    for q, ix in win.groupby("molecule_id", sort=False).indices.items():
        ix = np.asarray(ix, np.int64)
        out.append((str(q), ix[np.argsort(win["_wrank"].to_numpy()[ix], kind="stable")]))
    return out


def _rr_tied(scores: np.ndarray, pa: float) -> float:
    """1/место значения pa среди scores (конкуренты) при ничьих — среднее по случайному разрыву."""
    hi = int((scores > pa).sum()) + 1
    t = int((scores == pa).sum()) + 1
    return float(np.mean(1.0 / np.arange(hi, hi + t)))


def harmonic_rand(n: int) -> float:
    """Ожидаемое 1/место при случайном порядке n членов: H(n)/n."""
    return float(sum(1.0 / k for k in range(1, n + 1)) / n) if n > 0 else float("nan")


def iso_molecule(lab: np.ndarray, forms: np.ndarray, wrank: np.ndarray, g: np.ndarray) -> dict:
    """Одна молекула (строки окна в порядке места): статус, размер блока и покрытие, rr ответа по GL / A4R / случайно и
    перестановка K0 (локальные позиции ответа и ближайшего конкурента выше по GL, прирост rr от неё)."""
    out = {"status": "no_answer", "n_block": 0, "n_cov": 0, "rr_gl": np.nan, "rr_a4r": np.nan, "rr_rand": np.nan,
           "swap_a": -1, "swap_j": -1, "gain": 0.0}
    ans = np.flatnonzero(lab > 0)
    if not len(ans):
        return out
    block = np.flatnonzero(forms == forms[ans[0]])
    out["n_block"] = int(len(block))
    cov = block[np.isfinite(g[block])]
    out["n_cov"] = int(len(cov))
    a_cov, comp = cov[lab[cov] > 0], cov[lab[cov] <= 0]
    if not len(a_cov):
        out["status"] = "ans_uncovered"
        return out
    if not len(comp):
        out["status"] = "single"
        return out
    out["status"] = "ok"
    a = int(a_cov[np.argmax(g[a_cov])])
    pa = float(g[a])
    gc = g[comp]
    out["rr_gl"] = _rr_tied(gc, pa)
    out["rr_a4r"] = 1.0 / (int((wrank[comp] < wrank[a_cov].min()).sum()) + 1)
    out["rr_rand"] = harmonic_rand(len(comp) + 1)
    above = np.flatnonzero(gc > pa)
    if len(above):
        j = int(comp[above[np.argmin(gc[above])]])
        g2 = g.copy()
        g2[a], g2[j] = g[j], g[a]
        out.update(swap_a=a, swap_j=j, gain=_rr_tied(g2[comp], float(g2[a])) - out["rr_gl"])
    return out


def iso_per_molecule(win: pd.DataFrame, glw: np.ndarray, groups: list | None = None) -> pd.DataFrame:
    """iso_molecule по всем молекулам окна → кадр (molecule_id, status, n_block, n_cov, rr_gl, rr_a4r, rr_rand, swap_a,
    swap_j — позиции строк в кадре окна (−1 — нет), gain)."""
    glw = np.asarray(glw, np.float64)
    if len(glw) != len(win):
        raise ValueError(f"скоры GL — {len(glw)} строк, окно — {len(win)}")
    groups = window_groups(win) if groups is None else groups
    lab = win["label"].to_numpy()
    forms = win["_form"].to_numpy()
    wr = win["_wrank"].to_numpy()
    rows = []
    for q, ix in groups:
        r = iso_molecule(lab[ix], forms[ix], wr[ix], glw[ix])
        for k in ("swap_a", "swap_j"):
            r[k] = int(ix[r[k]]) if r[k] >= 0 else -1
        rows.append({"molecule_id": q, **r})
    cols = ["molecule_id", "status", "n_block", "n_cov", "rr_gl", "rr_a4r", "rr_rand", "swap_a", "swap_j", "gain"]
    return pd.DataFrame(rows, columns=cols)


def k0_rate(iso: pd.DataFrame, target: float) -> float:
    """Доля q перестановок K0, при которой ожидаемый прирост iso-MRR оцениваемых молекул = target (≤ 1)."""
    ok = iso["status"].to_numpy() == "ok"
    g = float(iso.loc[ok, "gain"].mean()) if ok.any() else 0.0
    return float(min(1.0, target / g)) if g > 0 else 0.0


def improve_scores(glw: np.ndarray, iso: pd.DataFrame, q: float, rng: np.random.Generator) -> np.ndarray:
    """Скоры GL «лучшей модели» K0: у каждой молекулы с перестановкой (gain > 0) с вероятностью q ответ меняется скором
    с ближайшим покрытым конкурентом выше."""
    out = np.asarray(glw, np.float64).copy()
    m = (iso["gain"].to_numpy() > 0) & (iso["swap_a"].to_numpy() >= 0)
    take = m & (rng.random(len(iso)) < q)
    a, j = iso["swap_a"].to_numpy()[take], iso["swap_j"].to_numpy()[take]
    out[a], out[j] = glw[j], glw[a]
    return out


# ---------------- бутстреп и сводки ----------------

def boot_mean(d, clusters=None, n_boot: int = 1000, seed: int = 0) -> tuple[float | None, float | None, float | None]:
    """Среднее и 95% ДИ: ресэмплинг кластеров (молекула сплита — её строки режимов вместе), статистика — сумма значений
    выборки / число её строк; без кластеров — каждая строка свой кластер. Пусто — None."""
    d = np.asarray(d, np.float64)
    if not len(d):
        return None, None, None
    codes = (np.arange(len(d)) if clusters is None else pd.factorize(np.asarray(clusters))[0])
    s, n = np.bincount(codes, d), np.bincount(codes).astype(np.float64)
    idx = np.random.default_rng(seed).integers(0, len(s), size=(n_boot, len(s)))
    lo, hi = np.percentile(s[idx].sum(1) / n[idx].sum(1), [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)


def delta_row(r0, r1, clusters=None, n_boot: int = 1000) -> dict:
    """Парное сравнение rr (новый r1 против базы r0) на одних молекулах: средние, Δ с ДИ, починки / поломки 1-го места."""
    r0, r1 = np.asarray(r0, np.float64), np.asarray(r1, np.float64)
    dm, lo, hi = boot_mean(r1 - r0, clusters, n_boot)
    fix, brk = int(((r0 < 1) & (r1 == 1)).sum()), int(((r0 == 1) & (r1 < 1)).sum())
    return {"n": int(len(r0)), "mrr0": float(r0.mean()) if len(r0) else None,
            "mrr1": float(r1.mean()) if len(r1) else None, "delta": dm, "ci": [lo, hi], "fix": fix, "brk": brk}


def iso_summary(iso: pd.DataFrame, clusters=None, n_boot: int = 1000) -> dict:
    """Сводка iso-MRR: статусы; на оцениваемых — GL, A4R на тех же членах, случайный порядок, Δ GL − A4R с ДИ."""
    st = {s: int((iso["status"] == s).sum()) for s in ISO_STATUS}
    ok = (iso["status"] == "ok").to_numpy()
    out = {"n": int(len(iso)), "status": st, "n_eval": int(ok.sum())}
    if ok.any():
        cl = None if clusters is None else np.asarray(clusters)[ok]
        d = iso.loc[ok]
        out.update(iso_gl=float(d["rr_gl"].mean()), iso_a4r=float(d["rr_a4r"].mean()),
                   iso_rand=float(d["rr_rand"].mean()), n_cov_median=float(d["n_cov"].median()),
                   gl_vs_a4r=delta_row(d["rr_a4r"], d["rr_gl"], cl, n_boot))
    return out


def iso_compare(base: pd.DataFrame, new: pd.DataFrame, clusters=None, n_boot: int = 1000) -> dict:
    """iso-MRR GL: новый набор скоров против базы на молекулах, оцениваемых в обоих (те же строки окна; base и new —
    iso_per_molecule одного окна, порядок строк общий)."""
    if len(base) != len(new) or (base["molecule_id"].to_numpy() != new["molecule_id"].to_numpy()).any():
        raise ValueError("iso_compare: кадры разных окон")
    both = (base["status"].to_numpy() == "ok") & (new["status"].to_numpy() == "ok")
    cl = None if clusters is None else np.asarray(clusters)[both]
    r = delta_row(base["rr_gl"].to_numpy()[both], new["rr_gl"].to_numpy()[both], cl, n_boot)
    r["n_only_base"] = int(((base["status"] == "ok") & (new["status"] != "ok")).sum())
    r["n_only_new"] = int(((base["status"] != "ok") & (new["status"] == "ok")).sum())
    return r


# ---------------- суммарные спектры (страт sumCE) ----------------

def _ce_values(v) -> list[float]:
    if v is None:
        return []
    if isinstance(v, (list, tuple, np.ndarray)):
        out = []
        for x in np.asarray(v, dtype=object).ravel():
            try:
                f = float(x)
            except (TypeError, ValueError):
                continue
            if math.isfinite(f):
                out.append(f)
        return out
    try:
        f = float(v)
    except (TypeError, ValueError):
        return []
    return [f] if math.isfinite(f) else []


def is_summed_ce(ce_ev, ce_orig=None) -> bool:
    """Суммарный спектр «20,40,60»: несколько значений CE в collision_energy_ev или запятая в collision_energy_orig."""
    if len(_ce_values(ce_ev)) > 1:
        return True
    return isinstance(ce_orig, str) and "," in ce_orig


def sumce_molecules(queries: pd.DataFrame) -> set[str]:
    """Молекулы, у которых есть спектр [M+H]+ с суммарной CE (вход GL: только [M+H]+, gl_items ноутбука)."""
    if queries is None or not len(queries):
        return set()
    q = queries[queries["adduct"].astype(str).str.strip().to_numpy() == "[M+H]+"]
    ev = q["collision_energy_ev"] if "collision_energy_ev" in q.columns else pd.Series([None] * len(q), index=q.index)
    orig = (q["collision_energy_orig"] if "collision_energy_orig" in q.columns
            else pd.Series([None] * len(q), index=q.index))
    hit = [is_summed_ce(a, b) for a, b in zip(ev, orig)]
    return set(q.loc[np.asarray(hit, bool), "molecule_id"].astype(str))


# ---------------- ворота ----------------

def _ge(v, t) -> bool | None:
    return None if v is None or (isinstance(v, float) and not math.isfinite(v)) else bool(v >= t)


def _gt(v, t) -> bool | None:
    return None if v is None or (isinstance(v, float) and not math.isfinite(v)) else bool(v > t)


def k0_verdict(d: dict, np_out: dict | None = None) -> dict:
    """K0 (после G0): трек отсекается (KILL), если ВСЕ Δ сквозной метрики при моделируемом приросте iso-MRR K0_TARGET
    ниже порогов K0_MIN (узкое место — слияние, а не качество GL). Хоть один порог взят — PASS; без данных по
    взятому — INCOMPLETE.
    np_out — {цель K0 (строка '0.03', '0.05'): сквозная Δ пула NP-OUT}: ветка GO-NP достижима (go_np_reachable), только
    если при цели K0_NP_TARGET Δ NP-OUT > K0_NP_MIN; иначе даже идеальный по направлению прирост GL на NP не переходит
    в MRR (A4R в блоках NP сильнее GL) — остаётся только GO-T, а NP — задача слияния (λ по домену / уверенность)."""
    crit = {k: _ge(d.get(k), t) for k, t in K0_MIN.items()}
    if any(v is True for v in crit.values()):
        verdict = "PASS"
    elif all(v is False for v in crit.values()):
        verdict = "KILL"
    else:
        verdict = "INCOMPLETE"
    np_out = np_out or {}
    v_np = np_out.get(f"{K0_NP_TARGET:g}")
    reach = _gt(v_np, K0_NP_MIN)
    branches = [] if verdict == "KILL" else (["GO-NP", "GO-T"] if reach is not False else ["GO-T"])
    return {"verdict": verdict, "criteria": {f"{k}>=+{t}": crit[k] for k, t in K0_MIN.items()},
            "values": {k: d.get(k) for k in K0_MIN}, "np_out": np_out, "go_np_reachable": reach,
            "branches": branches}


def _all(c: dict) -> bool | None:
    if any(v is False for v in c.values()):
        return False
    if any(v is None for v in c.values()):
        return None
    return True


def final_verdict(m: dict) -> dict:
    """Итог G5 (дообученный против официального), пороги заданы заранее (§4):
    m: np_out — (Δ, нижняя граница ДИ) iso-MRR GL на NP вне MSG (V2-B, иначе V1 nph/npo/pcl c clean OUT);
       tims — {набор: (Δ, нижняя граница)} iso-MRR на timsTOF (V2-A, V1 enveda_bb);
       calib, npx_c, enveda_bb, mode_a, pseudo — Δ сквозной метрики (pseudo — псевдотест; None — нет замера);
       go_np_reachable — из K0 (False — ветка GO-NP закрыта заранее; None / нет ключа — не учитывается).
    GO-NP — критерий задачи (прирост на NP вне MSG без потерь на timsTOF); GO-T — только timsTOF (решает пользователь);
    NO-GO; INCOMPLETE — не хватает чисел для решения."""
    npd, nplo = m.get("np_out") or (None, None)
    tims = m.get("tims") or {}
    common = {"calib>=0": _ge(m.get("calib"), E2E_MIN["calib"]),
              "mode_a>=-0.003": _ge(m.get("mode_a"), E2E_MIN["mode_a"]),
              "pseudo>=-0.007": _ge(m.get("pseudo"), E2E_MIN["pseudo"])}
    np_c = {"P1 np_out>=+0.015": _ge(npd, GO_NP["np_out_delta"]), "P1 np_out_lo>0": _gt(nplo, GO_NP["np_out_lo"]),
            **{f"P2 {k}>=0": _ge(v[0], GO_NP["tims_delta"]) for k, v in tims.items()},
            **{f"P2 {k}_lo>-0.005": _gt(v[1], GO_NP["tims_lo"]) for k, v in tims.items()},
            "npx_c>=-0.005": _ge(m.get("npx_c"), E2E_MIN["npx_c_np"]),
            "enveda_bb>=0": _ge(m.get("enveda_bb"), E2E_MIN["enveda_bb"]), **common}
    if not tims:
        np_c["P2 timsTOF"] = None
    if isinstance(m.get("go_np_reachable"), bool):
        np_c["K0 GO-NP reachable"] = m["go_np_reachable"]
    t_c = {"np_out>=-0.005": _ge(npd, GO_T["np_out_delta"]), "np_out_lo>-0.015": _gt(nplo, GO_T["np_out_lo"]),
           **{f"{k}>=+0.02": _ge(v[0], GO_T["tims_delta"]) for k, v in tims.items()},
           **{f"{k}_lo>0": _gt(v[1], GO_T["tims_lo"]) for k, v in tims.items()},
           "npx_c>=0": _ge(m.get("npx_c"), E2E_MIN["npx_c_t"]), **common}
    if not tims:
        t_c["timsTOF"] = None
    a_np, a_t = _all(np_c), _all(t_c)
    if a_np is True:
        v = "GO-NP"
    elif a_np is None:
        v = "INCOMPLETE"
    elif a_t is True:
        v = "GO-T"
    elif a_t is None:
        v = "INCOMPLETE"
    else:
        v = "NO-GO"
    return {"verdict": v, "go_np": np_c, "go_t": t_c}


# ---------------- бенч V2: блок — все кандидаты молекулы ----------------

def iso_from_pairs(cands: pd.DataFrame, scores: dict) -> pd.DataFrame:
    """Бенч V2 (кандидаты молекулы — один блок формулы, casmi.glft.data.select_v2): cands — molecule_id, split,
    cand_smiles, label; scores — {(molecule_id, SMILES): скор}. → кадр iso_per_molecule (+ split); rr_a4r здесь —
    порядок строк бенча (смысла не несёт)."""
    c = cands.reset_index(drop=True)
    win = pd.DataFrame({"molecule_id": c["molecule_id"].astype(str).to_numpy(), "_form": 0,
                        "label": c["label"].to_numpy(), "_wrank": c.groupby("molecule_id").cumcount().to_numpy() + 1})
    g = np.array([scores.get((m, s), np.nan) for m, s in zip(win["molecule_id"], c["cand_smiles"])], np.float64)
    iso = iso_per_molecule(win, g)
    return iso.merge(c.groupby("molecule_id")["split"].first().rename("split").reset_index().assign(
        molecule_id=lambda x: x["molecule_id"].astype(str)), on="molecule_id", how="left")


def _ok_mean(d: pd.DataFrame, col: str) -> float | None:
    ok = (d["status"] == "ok").to_numpy()
    return float(d.loc[ok, col].mean()) if ok.any() else None


def v2_compare(cands: pd.DataFrame, base: dict, new: dict, n_boot: int = 1000) -> dict:
    """iso-MRR GL на бенче V2 по сплитам (V2-A / V2-B / V2-X): база, новый, случайный порядок и Δ нового против базы на
    молекулах, оцениваемых в обоих (бутстреп по молекулам)."""
    ib, inn = iso_from_pairs(cands, base), iso_from_pairs(cands, new)
    out = {}
    for s in sorted(ib["split"].dropna().unique()):
        m = (ib["split"] == s).to_numpy()
        b, n = ib[m].reset_index(drop=True), inn[m].reset_index(drop=True)
        out[str(s)] = {"n": int(m.sum()), "n_eval": int((b["status"] == "ok").sum()),
                       "iso_base": _ok_mean(b, "rr_gl"), "iso_new": _ok_mean(n, "rr_gl"), "rand": _ok_mean(b, "rr_rand"),
                       "cmp": iso_compare(b, n, None, n_boot)}
    return out
