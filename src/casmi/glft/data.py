"""G2: строки train.parquet → элементы дообучения GLACIER и бенч V2 (docs/glacier-ft-plan.md §2).

Элемент — пара «спектр × CE» (как в ms-pred: ключ "{spec}_collision {CE}"): структура (SMILES, ключ метрики), аддукт,
токен прибора, CE-корзина и пики-таргет.

Правила входа — те же, что у раннера GL на инференсе (спецификация gl_ex_mean, свои реализации):
  покрытые спектры — положительная мода и аддукт [M+H]+ / [M+Na]+;
  прибор — 'Orbitrap', если семейство instrument_type = 1 (Orbitrap / FT), иначе 'QTOF' (timsTOF тоже 'QTOF':
           у чекпойнта MSG два слота);
  CE — единицы NCE: среднее чисел из collision_energy_orig, иначе среднее collision_energy_ev; корзина
       round(CE / 5) · 5, не меньше 5. Суммарный спектр «20,40,60» (несколько значений) в v1 не берётся.
Таргет — как raw_spec ms-pred (data_scripts/forms/01_assign_subformulae.py --use-all, MassSpec.process_spec_file):
  пики с m/z ≤ прекурсор + 1 и интенсивностью > 0 → деление на максимум → корень → топ-k по интенсивности (k = 50,
  умолчание --max-formulae) → интенсивность > 0.001. Положительные m/z строк enveda-180 сдвигаются на −ELECTRON ровно
  один раз (в train не исправлены, в скрытом тесте исправлены; публичные библиотеки не сдвигаются).

Источники: A — enveda-180 (timsTOF), B — публичные библиотеки (Orbitrap / QTOF, без enveda-np-examples — это сплит
npx), с ограничением строк на структуру и долей структур MassSpecGym (повтор против забывания). Отложенные библиотеки
(по умолчанию семья зеркал gnps / pluskal_ms2 / spectraverse) в B не входят целиком: из них берутся только ответы и
спектры запросов V2-B, чтобы прирост на V2-B нельзя было объяснить выученным стилем библиотеки (CE, чистка пиков).

Исключения — по ключу метрики (таутомерный дубль — тот же ключ), строго по формуле: убираются все структуры, чья
каноническая формула совпадает с формулой любого ответа валидации V1 (все сплиты), псевдотеста и бенча V2. Так ни один
кандидат блока при оценке не виден при дообучении. Предохранитель: если строгое исключение V1 снимает больше
max_excl_share строк A или B — для V1 уровень структур (ответы + кандидаты блоков V1 из gl_cands), V2 и псевдотест —
всегда по формуле. Общая доля снятых строк A / B (V1 + псевдотест + V2) ограничена отдельно (glft_prep --max-total-excl:
иначе V2 уменьшается); ответы V2 — по одному на формулу и только из формул с ≤ max_family структур train (большие
семьи изомеров Enamine сняли бы при исключении по формуле слишком много A). Внутренний val — crc32(ключ) % val_mod == 0.
"""
from __future__ import annotations

import hashlib
import math
import re
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from casmi.adducts import ELECTRON, canonical_formula

COV_ADDUCTS = ("[M+H]+", "[M+Na]+")
LIB_A = "enveda-180"
LIB_NOT_B = ("enveda-180", "enveda-np-examples")
B_HOLDOUT_LIBS = ("gnps", "pluskal_ms2", "spectraverse")   # семья зеркал (docs/audit-2026-10-05): вне B, источник V2-B
V1_SPLITS = ("enveda", "npx", "nph", "pcl", "npo")       # сплиты V1 по умолчанию (если нет bc/<tag>/meta.json)
INSTR_SLOTS = {"Orbitrap": 0, "QTOF": 1}          # таблица прибора чекпойнта MSG (2 слота)
B_FAMILIES = (1, 2)                               # B: Orbitrap / FT и TOF (QTOF) — приборы MassSpecGym
META_COLS = ["ingest_lib", "normalized_smiles", "molecular_formula", "ionization_mode", "instrument_type", "adduct",
             "precursor_mz", "collision_energy_ev", "collision_energy_orig", "collision_energy_orig_units"]
SPEC_COLS = ["ms2_mzs", "ms2_normalized_intensities", "base_peak_intensity", "adduct", "ionization_mode",
             "instrument_type", "precursor_mz", "collision_energy_orig", "collision_energy_ev",
             "collision_energy_orig_units"]   # колонки спектра запроса (формат test.parquet, как gl_queries)


@dataclass
class PrepConfig:
    top_k: int = 50                 # пиков таргета (ms-pred --max-formulae, умолчание)
    inten_thresh: float = 0.001     # порог интенсивности таргета (после корня)
    ppm_max: float = 10.0           # |precursor_error_ppm| (битые записи библиотек)
    sum_ce: bool = False            # суммарные спектры «20,40,60» (v1 — нет)
    b_per_key: int = 4              # строк B на структуру (разные корзины CE — первыми)
    b_in_msg_share: float = 0.2     # доля строк B со структурами MassSpecGym
    a_per_key: int | None = None    # строк A на структуру (None — все)
    val_mod: int = 20               # внутренний val: crc32(ключ) % val_mod == 0 (5%)
    max_excl_share: float = 0.25    # предохранитель строгого исключения V1
    n_shards: int = 16
    seed: int = 0
    extra: dict = field(default_factory=dict)


# ---------------- правила раннера (спецификация gl_ex_mean; своя реализация) ----------------

def instr_family(s) -> int:
    """Семейство прибора: 0 timsTOF, 1 Orbitrap / FT, 2 TOF, 3 ловушка, 4 QQQ, 5 прочее / нет."""
    if s is None or (isinstance(s, float) and math.isnan(s)):
        return 5
    t = str(s).lower()
    if "timstof" in t:
        return 0
    if any(x in t for x in ("orbitrap", "qft", "ftms", "hybrid ft", "itft", "exactive", "ft-icr", "fticr")):
        return 1
    if "tof" in t:
        return 2
    if any(x in t for x in ("trap", "qit", "lit")):
        return 3
    if any(x in t for x in ("qq", "quattro", "triple")):
        return 4
    return 5


def instr_token(s) -> str:
    return "Orbitrap" if instr_family(s) == 1 else "QTOF"


def _numbers(s) -> list[float]:
    return [float(x) for x in re.findall(r"[0-9]+\.?[0-9]*", str(s))]


def _ev_values(v) -> list[float]:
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


def spectrum_ce(ce_ev, ce_orig, ce_units) -> float:
    """CE спектра: NCE — среднее чисел collision_energy_orig, иначе среднее collision_energy_ev; нет — NaN."""
    if ce_units == "NCE":
        v = _numbers(ce_orig)
        return float(np.mean(v)) if v else float("nan")
    v = _ev_values(ce_ev)
    return float(np.mean(v)) if v else float("nan")


def ce_bucket(ce: float) -> float:
    if not (ce is not None and math.isfinite(ce)):
        return float("nan")
    return max(5.0, float(np.round(ce / 5.0) * 5.0))


def is_summed(ce_ev, ce_orig) -> bool:
    return len(_ev_values(ce_ev)) > 1 or (isinstance(ce_orig, str) and "," in ce_orig)


def is_positive(mode) -> bool:
    return mode == 1 or (isinstance(mode, str) and mode.strip().lower() in ("positive", "pos", "+", "1"))


def target_peaks(mz, it, prec: float, e_shift: bool = False, top_k: int = 50,
                 thresh: float = 0.001) -> tuple[np.ndarray, np.ndarray]:
    """Пики-таргет ms-pred (raw_spec): m/z ≤ прекурсор + 1, интенсивность > 0 → / максимум → корень → топ-k →
    > thresh; e_shift — положительные m/z (и прекурсор) на −ELECTRON. → (m/z float64, интенсивность float32) по m/z."""
    mz = np.asarray(mz, np.float64)
    it = np.asarray(it, np.float64)
    prec = float(prec)
    if e_shift:
        mz, prec = mz - ELECTRON, prec - ELECTRON
    keep = (mz <= prec + 1.0) & (it > 0) & np.isfinite(mz) & np.isfinite(it)
    mz, it = mz[keep], it[keep]
    if not len(it):
        return np.zeros(0, np.float64), np.zeros(0, np.float32)
    it = np.sqrt(it / it.max())
    o = np.argsort(-it, kind="stable")[:top_k]
    mz, it = mz[o], it[o]
    m = it > thresh
    mz, it = mz[m], it[m]
    o = np.argsort(mz, kind="stable")
    return mz[o], it[o].astype(np.float32)


# ---------------- разметка строк ----------------

def row_flags(meta: pd.DataFrame, cfg: PrepConfig = PrepConfig()) -> pd.DataFrame:
    """Строки train (META_COLS) → src (A / B / ''), ce (корзина), instr (токен), e_shift, why (причина отказа; '' —
    годна)."""
    lib = meta["ingest_lib"].astype(str).to_numpy()
    src = np.where(lib == LIB_A, "A", np.where(np.isin(lib, LIB_NOT_B), "", "B"))
    pos = np.array([is_positive(x) for x in meta["ionization_mode"]], bool)
    add = meta["adduct"].astype(str).str.strip().isin(COV_ADDUCTS).to_numpy()
    ev, orig, units = (meta[c].to_numpy() for c in ("collision_energy_ev", "collision_energy_orig",
                                                     "collision_energy_orig_units"))
    ce = np.array([ce_bucket(spectrum_ce(a, b, c)) for a, b, c in zip(ev, orig, units)], np.float64)
    summed = np.array([is_summed(a, b) for a, b in zip(ev, orig)], bool)
    fam = np.array([instr_family(x) for x in meta["instrument_type"]], np.int64)
    tok = np.where(fam == 1, "Orbitrap", "QTOF")
    ppm = (pd.to_numeric(meta["precursor_error_ppm"], errors="coerce").to_numpy(np.float64)
           if "precursor_error_ppm" in meta.columns else np.zeros(len(meta)))
    why = np.full(len(meta), "", dtype=object)
    for cond, name in ((src == "", "lib"), (~pos, "neg"), (~add, "adduct"), (~np.isfinite(ce), "ce_nan"),
                       (summed & (not cfg.sum_ce), "summed"), ((src == "B") & ~np.isin(fam, B_FAMILIES), "instr"),
                       (np.abs(np.nan_to_num(ppm, nan=0.0)) > cfg.ppm_max, "ppm")):
        why[(why == "") & cond] = name
    return pd.DataFrame({"src": src, "ce": ce, "instr": tok, "family": fam, "summed": summed,
                         "e_shift": (src == "A") & pos, "why": why}, index=meta.index)


def formula_from_smiles(smi) -> str | None:
    """Каноническая формула по SMILES (RDKit CalcMolFormula → adducts.canonical_formula); не разобран — None."""
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdMolDescriptors
        RDLogger.DisableLog("rdApp.*")
        m = Chem.MolFromSmiles(str(smi)) if isinstance(smi, str) and smi else None
        return canonical_formula(rdMolDescriptors.CalcMolFormula(m)) if m is not None else None
    except Exception:  # noqa: BLE001 — заряд / экзотика: формула неизвестна
        return None


def canon_forms(forms) -> np.ndarray:
    """Канонические формулы (adducts.canonical_formula; заряд и скобки снимаются), None — не разобрана."""
    s = pd.Series(np.asarray(forms, dtype=object))
    m = {}
    for f in pd.unique(s.dropna()):
        try:
            m[f] = canonical_formula(str(f))
        except ValueError:
            m[f] = None
    return s.map(m).to_numpy(object)


# ---------------- исключения ----------------

def exclusion_mask(keys, forms, ans_keys: set, ans_forms: set, extra_keys: set = frozenset()) -> np.ndarray:
    """Строки, которые нельзя брать в дообучение: ключ — ответ (или из extra_keys), либо каноническая формула — формула
    ответа (ans_forms пуст — только по ключам)."""
    k = pd.Series(np.asarray(keys, dtype=object)).astype(str)
    out = np.array(k.isin(set(ans_keys) | set(extra_keys)).to_numpy(), dtype=bool)
    if ans_forms:
        out = out | pd.Series(np.asarray(forms, dtype=object)).isin(set(ans_forms)).to_numpy()
    return out


def choose_v1_level(frac: dict, max_share: float) -> str:
    """Предохранитель: строгое исключение V1 по формуле снимает > max_share строк A или B — уровень структур."""
    return "structure" if any(v > max_share for v in frac.values() if v is not None) else "formula"


def apply_exclusions(keys, forms, src, v1: dict, other: list[dict], max_share: float) -> tuple[np.ndarray, dict]:
    """Маска исключения по всем наборам. v1 — {'keys', 'forms', 'cand_keys'}: по формуле или (предохранитель) по
    структурам; other — наборы {'name', 'keys', 'forms'} всегда по формуле. → (маска, отчёт)."""
    src = np.asarray(src)
    rep = {"v1": {}, "other": {}}
    m_form = exclusion_mask(keys, forms, v1["keys"], v1["forms"])
    frac = {s: float(m_form[src == s].mean()) if (src == s).any() else None for s in ("A", "B")}
    level = choose_v1_level(frac, max_share)
    if level == "formula":
        mask = m_form
    else:
        mask = exclusion_mask(keys, forms, v1["keys"], set(), v1.get("cand_keys", set()))
    rep["v1"] = {"level": level, "formula_share": frac, "n_keys": len(v1["keys"]), "n_forms": len(v1["forms"]),
                 "n_cand_keys": len(v1.get("cand_keys", ())), "removed": int(mask.sum())}
    for o in other:
        mo = exclusion_mask(keys, forms, o["keys"], o["forms"])
        rep["other"][o["name"]] = {"n_keys": len(o["keys"]), "n_forms": len(o["forms"]), "removed": int(mo.sum()),
                                   "removed_new": int((mo & ~mask).sum())}
        mask = mask | mo
    rep["removed_total"] = int(mask.sum())
    rep["removed_share"] = {s: float(mask[src == s].mean()) if (src == s).any() else None for s in ("A", "B")}
    return mask, rep


def total_ok(rep: dict, max_total: float) -> bool:
    """Общая доля снятых исключениями строк A и B не выше max_total."""
    return all(v is None or v <= max_total for v in rep["removed_share"].values())


def assert_disjoint(item_keys, item_forms, sets: list[dict], v1_level: str) -> None:
    """Проверка после отбора: ни один ключ ответа (и ни одна формула при исключении по формуле) не попал в элементы."""
    ik = set(pd.Series(np.asarray(item_keys, dtype=object)).astype(str))
    ifm = set(pd.Series(np.asarray(item_forms, dtype=object)).dropna())
    for s in sets:
        hit = ik & set(s["keys"])
        assert not hit, f"утечка {s['name']}: ключи ответов в элементах ({sorted(hit)[:3]})"
        if s["forms"] and (s["name"] != "v1" or v1_level == "formula"):
            hf = ifm & set(s["forms"])
            assert not hf, f"утечка {s['name']}: формулы ответов в элементах ({sorted(hf)[:3]})"
        if s["name"] == "v1" and v1_level == "structure":
            hc = ik & set(s.get("cand_keys", ()))
            assert not hc, f"утечка v1: кандидаты блоков в элементах ({sorted(hc)[:3]})"


# ---------------- отбор строк ----------------

def crc_mod(keys, mod: int) -> np.ndarray:
    return np.array([zlib.crc32(str(k).encode()) % mod for k in keys], np.int64)


def sample_rows(fl: pd.DataFrame, keys, msg, cfg: PrepConfig) -> np.ndarray:
    """Годные строки после исключений → отобранные: A — все (или ≤ a_per_key на структуру), B — ≤ b_per_key на
    структуру (сначала разные корзины CE и аддукты, потом случайно) и структуры MSG — не больше b_in_msg_share строк B.
    fl — row_flags (+ колонка ok). → булева маска по строкам fl."""
    rng = np.random.default_rng(cfg.seed)
    d = pd.DataFrame({"key": np.asarray(keys, dtype=object), "msg": np.asarray(msg, dtype=object),
                      "src": fl["src"].to_numpy(), "ce": fl["ce"].to_numpy(), "ok": fl["ok"].to_numpy(bool),
                      "r": rng.random(len(fl))})
    d["pos"] = np.arange(len(d))
    keep = np.zeros(len(d), bool)
    for s, cap in (("A", cfg.a_per_key), ("B", cfg.b_per_key)):
        x = d[d["ok"] & (d["src"] == s)]
        if not len(x):
            continue
        if cap is None:
            keep[x["pos"].to_numpy()] = True
            continue
        x = x.sort_values(["key", "r"])
        first = ~x.duplicated(["key", "ce"])                        # по строке на корзину CE — первыми
        x = x.assign(_p=(~first).astype(int)).sort_values(["key", "_p", "r"])
        x = x[x.groupby("key").cumcount() < cap]
        keep[x["pos"].to_numpy()] = True
    b = keep & (d["src"].to_numpy() == "B")
    inb = b & (d["msg"].to_numpy() == "IN")
    n_b, n_in = int(b.sum()), int(inb.sum())
    lim = int(cfg.b_in_msg_share * max(n_b - n_in, 0) / max(1e-9, 1 - cfg.b_in_msg_share))
    if n_in > lim:                                                  # структуры MSG целиком — случайная часть
        kin = np.array(pd.unique(d.loc[inb, "key"]), dtype=object)
        rng.shuffle(kin)
        cnt = d.loc[inb].groupby("key").size().reindex(kin).to_numpy()
        take = set(kin[np.cumsum(cnt) <= lim])
        drop = inb & ~d["key"].isin(take).to_numpy()
        keep &= ~drop
    return keep


# ---------------- бенч V2 ----------------

def select_v2(structs: pd.DataFrame, pool: pd.DataFrame, n: dict, exclude: set, seed: int = 0,
              max_iso: int = 20, max_family: int | None = 50) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Бенч V2 (только GLACIER, iso-MRR): structs — по структуре train: key, smiles, form, a_ok (есть годный спектр
    enveda-180 [M+H]+), b_ok (годный публичный [M+H]+ Orbitrap / QTOF из отложенных библиотек), coconut, msg, npx
    (ответ сплита npx); pool — key, smiles, form (train ∪ COCONUT). n — {'V2-A': число, 'V2-B': число} (V2-X — все
    npx). Ответы V2-A / V2-B — по одному на формулу и только из формул с ≤ max_family структур train (исключение по
    формуле снимает всю семью). Блок — ответ + до max_iso изомеров той же канонической формулы из пула (≥ 1 изомер,
    иначе структура не берётся).
    → (кандидаты: molecule_id, split, cand_smiles, cand_key, label; ответы: molecule_id, split, key, smiles, form)."""
    rng = np.random.default_rng(seed)
    pool = pool.dropna(subset=["form"]).drop_duplicates("key").reset_index(drop=True)
    by_form = pool.groupby("form", sort=False).indices          # формула → позиции в пуле (без кадров на группу)
    p_key = pool["key"].astype(str).to_numpy()
    p_smi = pool["smiles"].to_numpy()
    st = structs.dropna(subset=["form"]).drop_duplicates("key")
    fam = st["form"].map(st["form"].value_counts())             # структур train той же формулы
    st = st[~st["key"].astype(str).isin(exclude)]
    has_iso = st["form"].map(lambda f: len(by_form.get(f, ())) >= 2).to_numpy(bool)
    small = np.ones(len(st), bool) if max_family is None else (fam.reindex(st.index).to_numpy() <= max_family)
    st = st[has_iso & small]
    out = st["msg"].astype(str).eq("OUT").to_numpy()
    pick = {"V2-A": st[out & st["a_ok"].to_numpy(bool)],
            "V2-B": st[out & st["b_ok"].to_numpy(bool) & st["coconut"].to_numpy(bool) & ~st["a_ok"].to_numpy(bool)]}
    chosen, used, used_f = {}, set(), set()
    for name in ("V2-A", "V2-B"):
        x = pick[name][~pick[name]["key"].isin(used) & ~pick[name]["form"].isin(used_f)]
        x = x.iloc[rng.permutation(len(x))].drop_duplicates("form")             # одна структура на формулу
        k = min(int(n.get(name, 0)), len(x))
        chosen[name] = x.iloc[:k].sort_index()
        used |= set(chosen[name]["key"])
        used_f |= set(chosen[name]["form"])
    # V2-X — npx: исключены из дообучения сплитом V1, сюда — все с изомерами в пуле
    npx = structs[structs["npx"].to_numpy(bool)].dropna(subset=["form"]).drop_duplicates("key")
    chosen["V2-X"] = npx[npx["form"].map(lambda f: len(by_form.get(f, ())) >= 2).to_numpy(bool)]
    cands, answers = [], []
    tag = {"V2-A": "v2a", "V2-B": "v2b", "V2-X": "v2x"}
    for name, x in chosen.items():
        for i, r in enumerate(x.itertuples(index=False)):
            mid = f"{tag[name]}_{i:05d}"
            pos = by_form[r.form]
            iso = pos[p_key[pos] != str(r.key)]
            if len(iso) > max_iso:
                iso = iso[np.sort(rng.choice(len(iso), max_iso, replace=False))]
            answers.append({"molecule_id": mid, "split": name, "key": r.key, "smiles": r.smiles, "form": r.form})
            cands.append({"molecule_id": mid, "split": name, "cand_smiles": r.smiles, "cand_key": r.key, "label": 1})
            for j in iso:
                cands.append({"molecule_id": mid, "split": name, "cand_smiles": p_smi[j], "cand_key": p_key[j],
                              "label": 0})
    c = pd.DataFrame(cands, columns=["molecule_id", "split", "cand_smiles", "cand_key", "label"])
    c = c.drop_duplicates(["molecule_id", "cand_smiles"])
    return c, pd.DataFrame(answers, columns=["molecule_id", "split", "key", "smiles", "form"])


# ---------------- элементы ----------------

def build_items(rows: pd.DataFrame, cfg: PrepConfig) -> pd.DataFrame:
    """Отобранные строки с пиками (row_id, key, smiles, form, adduct, instr, ce, src, msg, lib, precursor_mz, e_shift,
    ms2_mzs, ms2_normalized_intensities) → элементы: таргет-пики (target_peaks), val, без строк с пустым таргетом."""
    mzs, its, npk = [], [], []
    for mz, it, prec, sh in zip(rows["ms2_mzs"], rows["ms2_normalized_intensities"], rows["precursor_mz"],
                                rows["e_shift"]):
        m, i = target_peaks(mz, it, prec, bool(sh), cfg.top_k, cfg.inten_thresh)
        mzs.append(m)
        its.append(i)
        npk.append(len(m))
    out = rows.drop(columns=["ms2_mzs", "ms2_normalized_intensities"]).assign(mz=mzs, it=its, n_peaks=npk)
    out["prec"] = out["precursor_mz"].to_numpy(np.float64) - np.where(out["e_shift"].to_numpy(bool), ELECTRON, 0.0)
    out["val"] = crc_mod(out["key"], cfg.val_mod) == 0
    out["shard"] = crc_mod(out["key"], cfg.n_shards)
    out = out[out["n_peaks"].to_numpy() > 0]
    return out.sort_values(["shard", "key", "adduct", "ce", "row_id"], kind="stable").reset_index(drop=True)


ITEM_COLS = ["row_id", "key", "smiles", "form", "adduct", "instr", "ce", "src", "msg", "lib", "prec", "e_shift",
             "val", "shard", "n_peaks", "mz", "it"]


def write_items(items: pd.DataFrame, out: Path, n_shards: int) -> list[str]:
    out.mkdir(parents=True, exist_ok=True)
    names = []
    for k in range(n_shards):
        d = items[items["shard"].to_numpy() == k]
        name = f"items_{k:02d}of{n_shards:02d}.parquet"
        d[ITEM_COLS].to_parquet(out / name, index=False)
        names.append(name)
    return names


def file_sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def keys_sha(keys) -> str:
    return hashlib.sha256("\n".join(sorted(map(str, keys))).encode()).hexdigest()


def config_dict(cfg: PrepConfig) -> dict:
    return asdict(cfg)
