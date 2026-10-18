"""Разложение ошибки финального списка E006 (+ голос A4P в пробелах) на псевдотесте MassBank: где теряется MRR.

Исход молекулы (классы не пересекаются):
  R1     — ответ на 1-м месте;
  REPR   — выше ответа (или при ответе вне всех списков — где угодно среди кандидатов) стоит то же вещество в другой
           записи с другим ключом метрики: резонансная / зарядовая форма (тот же граф тяжёлых атомов и число H у каждого
           атома, порядки связей и заряды не важны) или та же стандартная InChI (подвижные H), которую канонизация
           таутомера метрики развела → потеря на записи, не на полноте и не на ранжировании; базовый класс — в cls_base;
  ISO    — ответ в топ-25 ниже 1-го места, на 1-м месте изомер (та же брутто-формула) → не различили изомеры;
  FORM   — ответ в топ-25 ниже 1-го места, на 1-м месте другая формула → ошибка выбора формулы / массы / аддукта;
  DEEP   — ответ есть в каком-то списке кандидатов дампа, но не в топ-25 (подкласс: на 1-м месте изомер или нет);
  ABSENT — ответа нет ни в одном списке → не хватило полноты кандидатов.
Таблицы: классы со вкладом в MRR и потерей до 1.0 (в целом и по стратам: вкладчик MassBank, сигнал в блоке формулы
ответа, lib_max, набор аддуктов), присутствие ответа в списках-источниках, какой сигнал починил бы ISO, оракулы
(идеальная перестановка изомеров, идеальный выбор формулы отдельно от сжатия блока формулы, потолок полноты), разбор
FORM/DEEP/ABSENT по формуле и массе.

Финальный список — submission.csv дампа (до rank2; --post-rank2 — отправленный: после rank2 и FILL, Replay.final при
θ0, сверка с lists.final итога <дамп>_final.json, если он есть). Окно слияния (≤ окна кандидатов после перестановки
групп формулы по GLACIER / ICEBERG) восстанавливается Replay из pseudo_eval.py с константами прогона
(Replay.row_kw(θ0): β OURS по веткам, окно, covered, fill); сначала сверка: Replay обязан воспроизвести контроль и
submission.csv побайтно, MRR по совпадениям тождеств (ключ метрики + тяжёлые атомы) — совпасть с официальной метрикой.
Страты — вкладчик MassBank (EAWAG / MLU / прочие) или колонка --strata как есть (бенчмарк: source_split, cls, polarity).

  python scripts/error_decomp_pseudo.py --dump pseudo_dump.json --answers answers.csv \
      [--spectra pseudo_test.parquet] [--out decomp.json] [--no-official] [--strata source_split] [--post-rank2]
~10 мин (официальная метрика канонизирует ответы и кандидатов заново), с --no-official ~2 мин.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pseudo_eval import KEY_CACHE, RANK2_MODES, Replay, e006_key, read_answers, score  # noqa: E402

from casmi import _official_metric as official  # noqa: E402
from casmi.metric import mrr  # noqa: E402

CLASSES = ["R1", "REPR", "ISO", "FORM", "DEEP", "ABSENT"]
PROTON = 1.007276
ADDUCT_SHIFT = {"[M+H]+": PROTON, "[M-H]-": -PROTON, "[M+Na]+": 22.989218, "[M+NH4]+": 18.033823,
                "[M+K]+": 38.963158, "[M+Cl]-": 34.969402, "[M+CH2O2-H]-": 44.998201, "[M+HCOO]-": 44.998201}
# частые разности масс «1-е место − ответ»: другой аддукт, потеря / присоединение, гомолог
MASS_DELTAS = {"H2": 2.01565, "CH2": 14.01565, "O": 15.99491, "NH3": 17.02655, "H2O": 18.01056, "Na−H": 21.98194,
               "CO": 27.99491, "K−H": 37.95588, "CO2": 43.98983, "HCOOH": 46.00548}
# источники в дампе: что это за список
ORIGIN = (("E1", "E1 глубокий (base_tail)"), ("E2", "E2 (engine)"), ("A4P", "A4P (ours)"), ("PC", "PubChem"))
SOURCES = [("E1+PubChem-слоты (prefusion)", "prefusion"), ("E1 глубокий (base_tail)", "base_tail"),
           ("E2 (engine)", "engine"), ("A4P (ours)", "ours"), ("PubChem", "pubchem"),
           ("хвост слияния 26–40 (fusion_overflow)", "fusion_overflow")]


# ------------------------------------------------------------------------------------------- химия -------
def _rd():
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors
    from rdkit.Chem.MolStandardize import rdMolStandardize
    return Chem, Descriptors, rdMolDescriptors, rdMolStandardize


def parent_smiles(smiles: str) -> str | None:
    """Соль → нейтральный крупнейший фрагмент (у MassBank часть ответов — натриевые соли)."""
    Chem, _, _, std = _rd()
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    m = std.Uncharger().uncharge(std.LargestFragmentChooser().choose(m))
    return Chem.MolToSmiles(m)


def formula_of(smiles: str) -> str | None:
    Chem, _, rdm, _ = _rd()
    m = Chem.MolFromSmiles(smiles)
    return rdm.CalcMolFormula(m) if m is not None else None


def mass_of(smiles: str) -> float:
    Chem, D, _, _ = _rd()
    m = Chem.MolFromSmiles(smiles)
    return float(D.ExactMolWt(m)) if m is not None else float("nan")


def identity(smiles: str):
    """(ключ метрики, состав тяжёлых атомов) — то же, что metric_identity в E006 и пара ворот официальной метрики."""
    k = official.canonicalize_smiles_to_ik14(smiles)
    c = official.heavy_atom_composition(smiles)
    return (k, c) if k and c else None


def variant_keys(smiles: str):
    """Ключи «того же вещества в другой записи» (стереохимия снята), или None:
      res   — резонансный скелет: граф тяжёлых атомов + число H у каждого атома (метка изотопа, чтобы канонизация SMILES
              его различала) + суммарный заряд; порядки связей и заряды атомов отброшены. Совпадает у резонансных и
              зарядово-разделённых форм (пирилий-олат ↔ хиноидное основание, нитро N+(=O)O- ↔ N(=O)=O), различает
              амид / имидовую кислоту, положение двойной связи, гидрирование;
      ik    — InChIKey14 стандартной InChI без канонизации таутомера RDKit: совпадает у таутомеров с подвижными H InChI;
      loose — свободный скелет рецензента: формула InChI без H + слой /c. Шире «того же вещества» (ловит и
              позиционные изомеры двойной связи, и дигидро-аналоги) — только для сверки, в класс не идёт."""
    from rdkit.rdBase import BlockLogs
    Chem = _rd()[0]
    _block = BlockLogs()                                    # предупреждения InChI о нестандартных структурах — в тишину
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    q = Chem.RWMol()
    for at in m.GetAtoms():
        h = at.GetTotalNumHs()
        x = Chem.Atom(at.GetAtomicNum())
        x.SetNoImplicit(True)
        x.SetNumExplicitHs(h)
        x.SetIsotope(h + 1)
        q.AddAtom(x)
    for b in m.GetBonds():
        q.AddBond(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), Chem.BondType.SINGLE)
    q.UpdatePropertyCache(strict=False)
    Chem.FastFindRings(q)
    res = (Chem.MolToSmiles(q), sum(a.GetFormalCharge() for a in m.GetAtoms()))
    try:
        inchi = Chem.MolToInchi(m) or ""
    except (ValueError, RuntimeError):
        inchi = ""
    parts = inchi.split("/")
    ik = Chem.InchiToInchiKey(inchi)[:14] if inchi else None
    loose = ((re.sub(r"H(?![a-z])\d*", "", parts[1]), next((p for p in parts[2:] if p.startswith("c")), ""))
             if len(parts) > 1 else None)
    del _block
    return res, ik, loose


def mass_delta_label(d: float, m: float) -> str:
    if not np.isfinite(d):
        return "?"
    if abs(d) <= max(0.002, 20e-6 * m):
        return "та же масса (≤20 ppm)"
    for name, v in MASS_DELTAS.items():
        if abs(abs(d) - v) <= 0.003:
            return f"{'+' if d > 0 else '−'}{name}"
    return "другая масса"


# ------------------------------------------------------------------------------------------ вывод -------
def _fmt(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    if isinstance(v, (float, np.floating)):
        if float(v).is_integer():
            return str(int(v))
        return f"{v:.4f}" if abs(v) < 10 else f"{v:.1f}"
    return str(v)


def md(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    out += ["| " + " | ".join(_fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(out)


def jsonable(o):
    """Строгий JSON: NaN / ±inf → null, типы numpy → питоновские, ключи — строки, кортежи → списки."""
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)):
        return [jsonable(v) for v in o]
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(o) else None
    if o is None or o is pd.NA or o is pd.NaT or isinstance(o, str):
        return None if o is pd.NA or o is pd.NaT else o
    return str(o)


def section(title: str, df: pd.DataFrame, note: str = "") -> None:
    print(f"\n### {title}\n")
    if note:
        print(note + "\n")
    print(md(df))


# ------------------------------------------------------------------------------------------ разбор -------
class Decomp:
    def __init__(self, dump: dict, answers: pd.DataFrame, spectra: pd.DataFrame | None, *, replay: Replay | None = None,
                 strata: bool = False, post_rank2: bool = False):
        """replay — Replay этого дампа (с итогом после rank2 и режимом rank2; None — Replay(dump)); strata — колонка
        contributor answers — страта как есть (без свёртки в EAWAG / MLU / прочие); post_rank2 — разбирается
        отправленный список: варианты (оракулы, перестановки) — тоже после rank2 и FILL (ship)."""
        self.d, self.a = dump, answers
        self.R = replay if replay is not None else Replay(dump)
        self.L, self.S = dump["lists"], dump["smiles"]
        self.spec = spectra
        self.strata = strata
        self.levels = (sorted(answers.contributor.astype(str).unique()) if strata else ["EAWAG", "MLU", "other"])
        th0 = self.R.theta0()
        self.post = (th0["rank2_mode"], th0["fill"]) if post_rank2 else None
        self._id: dict = {}
        self._acc: dict = {}
        self._var: dict = {}

    def ship(self, mid: str, lst: list) -> list:
        """Список молекулы так, как он уходит в сабмит: с post_rank2 — после rank2 и FILL (как Replay.post)."""
        if self.post is None:
            return list(lst)
        return self.R.post({mid: list(lst)}, *self.post)[0][mid]

    def variants(self, s: str):
        if s not in self._var:
            self._var[s] = variant_keys(s)
        return self._var[s]

    def accept(self, mid: str) -> set:
        """Допустимые тождества ответа; ключи ответов — из KEY_CACHE (e006_key = официальная канонизация)."""
        if mid not in self._acc:
            sm = str(self.a.set_index("molecule_id").smiles[mid])
            out = set()
            for s in (x for x in sm.split(",") if x):
                k = KEY_CACHE.get(s) or official.canonicalize_smiles_to_ik14(s)
                c = official.heavy_atom_composition(s)
                if k and c:
                    out.add((k, c))
            self._acc[mid] = out
        return self._acc[mid]

    def ident(self, s: str):
        if s not in self._id:
            v = self.S.get(s, {}).get("ident")
            self._id[s] = (v[0], tuple(tuple(x) for x in v[1])) if v else identity(s)
        return self._id[s]

    def form(self, s: str) -> str | None:
        return self.S.get(s, {}).get("formula") or formula_of(s)

    def window(self, mid: str, **kw) -> tuple[list, list]:
        """(финальный список, окно слияния после перестановки групп формулы). Перехват safe_extend внутри Replay.row:
        row отдаёт safe_extend(cands[:25], cands[25:] + original) — окно = первый аргумент + начало второго."""
        cap = {}
        real = self.R.safe_extend

        def spy(original, extra, limit=25):
            cap["w"] = (list(original), list(extra))
            return real(original, extra, limit)

        self.R.safe_extend = spy
        try:
            final = self.R.row(mid, **kw)
        finally:
            del self.R.safe_extend
        if "w" not in cap:                                   # нет Engine 2 → финал = эталонный список
            return final, list(final)
        head, extra = cap["w"]
        ref = self.L["submission_reference.csv"][mid]
        return final, head + extra[:len(extra) - len(ref)]

    @staticmethod
    def pos(ids: list, target) -> int | None:
        """1-based позиция первого вхождения тождества."""
        for i, x in enumerate(ids, 1):
            if x == target:
                return i
        return None

    def run(self, final_lists: dict, windows: dict) -> pd.DataFrame:
        recs = []
        for r in self.a.itertuples(index=False):
            mid = r.molecule_id
            accept = self.accept(mid)
            F, W = final_lists[mid], windows[mid]
            ids = {name: [self.ident(s) for s in self.L[key].get(mid, []) or []] for name, key in SOURCES}
            idF, idW = [self.ident(s) for s in F], [self.ident(s) for s in W]
            union_smiles = {s for k, v in self.L.items() for s in (v.get(mid) or [])} | set(W)

            def hit(lst):
                for i, x in enumerate(lst, 1):
                    if x in accept:
                        return i
                return None

            rank = hit(idF)
            rw = hit(idW)
            src_rank = {name: hit(v) for name, v in ids.items()}
            hits = sorted(s for s in union_smiles if self.ident(s) in accept)
            in_union = bool(hits)
            salt = "." in str(r.smiles)
            par = parent_smiles(str(r.smiles)) if salt else None
            # формула ответа так, как её видит конвейер: у найденного кандидата; иначе — у ответа (у соли — у родителя)
            hit_smiles = next((s for s in list(F) + list(W) if self.ident(s) in accept), hits[0] if hits else None)
            aform_rd = formula_of(par or str(r.smiles))
            aform = self.form(hit_smiles) if hit_smiles else aform_rd
            amass = mass_of(par or str(r.smiles))
            r1 = F[0] if F else None
            f1 = self.form(r1) if r1 else None
            # базовый класс
            if rank == 1:
                cls_base = "R1"
            elif rank is not None:
                cls_base = "ISO" if f1 == aform else "FORM"
            elif in_union:
                cls_base = "DEEP"
            else:
                cls_base = "ABSENT"
            # то же вещество в другой записи (variant_keys): резонанс / заряд или та же InChI, но другой ключ метрики
            var_rank = loose_rank = None
            var_ids, loose_ids, var_smiles, var_how = set(), set(), None, ""
            if rank != 1:
                av = [v for v in (self.variants(s) for s in str(r.smiles).split(",") if s) if v]
                a_res, a_ik, a_loose = ({v[i] for v in av if v[i]} for i in range(3))

                def how(s):
                    v = self.variants(s)
                    if not v or self.ident(s) in accept:
                        return ""
                    return "+".join(nm for nm, ok in (("резонанс/заряд", v[0] in a_res), ("InChI", v[1] in a_ik)) if ok)

                def is_loose(s):
                    v = self.variants(s)
                    return bool(v) and v[2] in a_loose and self.ident(s) not in accept

                var_rank = next((i for i, s in enumerate(F, 1) if how(s)), None)
                loose_rank = next((i for i, s in enumerate(F, 1) if is_loose(s)), None)
                var_all = sorted(s for s in union_smiles if how(s))
                var_ids = {self.ident(s) for s in var_all}
                loose_ids = {self.ident(s) for s in union_smiles if is_loose(s)}
                var_smiles = F[var_rank - 1] if var_rank else (var_all[0] if var_all else None)
                var_how = how(var_smiles) if var_smiles else ""
            is_repr = rank != 1 and ((var_rank is not None and var_rank < (rank or 10**6))
                                     or (not in_union and bool(var_ids)))
            cls = "REPR" if is_repr else cls_base
            rr = 1.0 / rank if rank else 0.0
            # формула ответа в топ-25 / окне / объединении
            forms_F = [self.form(s) for s in F]
            forms_W = [self.form(s) for s in W]
            distinct_F = list(dict.fromkeys(forms_F))
            form_rank = distinct_F.index(aform) + 1 if aform in distinct_F else None
            block_F = [i for i, f in enumerate(forms_F) if f == aform]
            block_W = [i for i, f in enumerate(forms_W) if f == aform]
            union_ids_form = {self.ident(s) for s in union_smiles if self.form(s) == aform}
            pc_forms = {self.form(s) for s in self.L["pubchem"].get(mid, []) or []}
            # скоры симуляторов по тождеству (только конечные)
            gl_raw, ice_raw = self.d["gl"].get(mid, {}) or {}, self.d["ice"].get(mid, {}) or {}

            def fin(dct):
                out = {}
                for s, v in dct.items():
                    try:
                        v = float(v)
                    except (TypeError, ValueError):
                        continue
                    if np.isfinite(v):
                        out.setdefault(self.ident(s), v)
                return out

            gl, ice = fin(gl_raw), fin(ice_raw)
            gl_block = sum(1 for s, v in gl_raw.items() if self.form(s) == aform and v is not None and np.isfinite(float(v)))
            ice_block = sum(1 for s, v in ice_raw.items() if self.form(s) == aform and v is not None
                            and np.isfinite(float(v)))
            if gl_block >= 2:
                ev_block = "GLACIER"
            elif ice_block >= 2:
                ev_block = "только ICEBERG"
            elif union_ids_form:
                ev_block = "пробел (gap)"
            else:
                ev_block = "нет формулы ответа"
            if gl_raw:
                ev_mol = "GLACIER"
            elif self.R.finite(ice_raw, W):
                ev_mol = "только ICEBERG"
            else:
                ev_mol = "пробел (gap)"
            # сравнение ответа с 1-м местом по каждому сигналу (для ISO и DEEP с изомером на 1-м месте)
            aid = next((self.ident(s) for s in hits), None) if hits else None
            id1 = self.ident(r1) if r1 else None
            sig = {}
            members = [idW[i] for i in block_W]                # члены блока формулы ответа в окне слияния
            for name, vals in (("GLACIER", gl), ("ICEBERG", ice)):
                va, v1 = vals.get(aid), vals.get(id1)
                sig[name] = None if va is None or v1 is None else bool(va > v1)
                mv = [vals[m] for m in members if m in vals and m != aid]
                sig[name + "_best"] = None if va is None else bool(all(va > x for x in mv))
            for name, key in (("A4P", "A4P (ours)"), ("E2", "E2 (engine)"), ("E1", "E1 глубокий (base_tail)"),
                              ("PC", "PubChem")):
                lst = ids[key]
                pa, p1 = self.pos(lst, aid), self.pos(lst, id1)
                sig[name] = None if pa is None and p1 is None else bool((pa or 10**6) < (p1 or 10**6))
                pm = [self.pos(lst, m) for m in members if m != aid]
                sig[name + "_best"] = None if pa is None else bool(all(pa < (p or 10**6) for p in pm))
                sig[name + "_pos"] = (pa, p1)
            # откуда 1-е место: в каких списках-источниках оно есть
            origin = "+".join(k for k, nm in ORIGIN if id1 is not None and id1 in ids[nm]) or "—"
            # проверка прекурсора: масса ответа как записан (у соли — с Na) + аддукт против precursor_mz спектров;
            # у соли дополнительно — против нейтрального родителя
            ppm = ppm_par = float("nan")
            if self.spec is not None:
                sp = self.spec[self.spec.molecule_id == mid]

                def med_ppm(m):
                    errs = [(p - (m + ADDUCT_SHIFT[ad])) / (m + ADDUCT_SHIFT[ad]) * 1e6
                            for p, ad in zip(sp.precursor_mz, sp.adduct) if ad in ADDUCT_SHIFT]
                    return float(np.median(np.abs(errs))) if errs else float("nan")

                ppm = med_ppm(mass_of(str(r.smiles)))
                ppm_par = med_ppm(amass) if salt else ppm
            m1 = mass_of(r1) if r1 else float("nan")
            par_rank, par_union = None, False
            if salt and par:                                    # соль: есть ли её нейтральный родитель среди кандидатов
                pid = identity(par)
                par_rank = next((i for i, x in enumerate(idF, 1) if x == pid), None)
                par_union = any(self.ident(x) == pid for x in union_smiles)
            contrib = str(r.contributor) if self.strata or r.contributor in ("EAWAG", "MLU") else "other"
            recs.append(dict(
                molecule_id=mid, contributor=contrib, contributor_raw=r.contributor, adducts=r.adducts,
                lib=("lib_max≥0.9" if float(self.d["lib_max"].get(mid, 0.0)) >= self.d["consts"]["LIB_TAU"]
                     else "lib_max<0.9"), lib_max=float(self.d["lib_max"].get(mid, 0.0)),
                ev_block=ev_block, ev_mol=ev_mol, ans_no_gl=bool(gl_block >= 2 and aid is not None and aid not in gl),
                ans_no_ice=bool(ice_block >= 2 and aid is not None and aid not in ice), cls=cls, cls_base=cls_base,
                rank=rank, rr=rr, rank_window=rw,
                var_rank=var_rank, n_var=len(var_ids), var_how=var_how, var_smiles=var_smiles,
                var_key=self.ident(var_smiles)[0] if var_smiles and self.ident(var_smiles) else None,
                loose_rank=loose_rank, n_loose=len(loose_ids),
                deep_iso=(cls == "DEEP" and f1 == aform), salt=salt, parent_rank=par_rank,
                formula=aform, formula_rd=aform_rd, formula_answer=formula_of(str(r.smiles)),
                formula_parent=formula_of(par) if par else None,
                mass=amass, ppm=ppm, ppm_parent=ppm_par, parent_in_union=par_union,
                rank1_formula=f1, rank1_origin=origin,
                rank1_dmass=m1 - amass, rank1_dlabel=mass_delta_label(m1 - amass, amass) if f1 != aform else "изомер",
                form_rank=form_rank, nF=len(F), nW=len(W), block_F=len(block_F), block_W=len(block_W),
                pos_in_block=(block_F.index(rank - 1) + 1 if rank and (rank - 1) in block_F else None),
                form_in_F=bool(block_F), form_in_W=bool(block_W), form_in_union=bool(union_ids_form),
                n_union_form=len(union_ids_form), pc_has_form=aform in pc_forms,
                in_union=in_union, **{f"src:{k}": v for k, v in src_rank.items()},
                **{f"sig:{k}": v for k, v in sig.items()}))
        return pd.DataFrame(recs)


# ------------------------------------------------------------------------------------------ оракулы ------
def oracle_rr(D: Decomp, df: pd.DataFrame, lists: dict, mode: str, on: str) -> pd.Series:
    """mode 'iso': ответ переносится на первое место своего блока формулы (блоки остаются на местах);
    'form': блок формулы ответа целиком вперёд (порядок внутри блоков сохраняется) — только если на 1-м месте другая
    формула: чистый выбор формулы, внутри блока ответ остаётся на своём месте;
    'compact': то же, но только если на 1-м месте уже формула ответа — сжатие блока: члены блока перепрыгивают
    вклинившиеся кандидаты других формул (это часть потерь ISO, а не выбор формулы);
    'block': блок вперёд всегда (= 'form' + 'compact', у каждой молекулы срабатывает ровно один из двух).
    on 'F': только финальный топ-25; 'W': окно слияния (≤ 40), затем дозаполнение как в E006 (safe_extend)."""
    out = {}
    for r in df.itertuples(index=False):
        mid = r.molecule_id
        accept = D.accept(mid)
        lst = list(lists[mid])
        ids = [D.ident(s) for s in lst]
        forms = [D.form(s) for s in lst]
        ia = next((i for i, x in enumerate(ids) if x in accept), None)
        if ia is not None:
            f = forms[ia]
            if mode == "iso":
                j = forms.index(f)
                lst.insert(j, lst.pop(ia))
            elif {"block": True, "form": forms[0] != f, "compact": forms[0] == f}[mode]:
                lst = [s for s, g in zip(lst, forms) if g == f] + [s for s, g in zip(lst, forms) if g != f]
        if on == "W":                                   # окно — до rank2: как уходит в сабмит (ship)
            lst = D.ship(mid, D.R.safe_extend(lst[:25], lst[25:] + D.L["submission_reference.csv"][mid]))
        lst = lst[:25]
        out[mid] = next((1.0 / i for i, s in enumerate(lst, 1) if D.ident(s) in accept), 0.0)
    return pd.Series(out).reindex(df.molecule_id).fillna(0.0)


def run_pinned(D: Decomp, kw: dict, pinned: bool) -> dict:
    """Финальные списки кернела; pinned — перестановка GLACIER/ICEBERG двигает только членов со скором (подмена функций
    модулей gl_fuse / ice_fuse на время прохода)."""
    if not pinned:
        return {m: D.ship(m, v) for m, v in D.R.run(**kw).items()}
    gl_mod, ice_mod = D.R.gl_fuse, D.R.ice_fuse
    orig_multi, orig_ice = gl_mod.rerank_multi, ice_mod.rerank

    def multi(smis, keys, scores, formulas, score_dicts, lams, top_n=60, min_covered=2, tie_eps=1e-9):
        act = [sc for sc in score_dicts if sc]

        def cov(i):
            for sc in act:
                v = sc.get(smis[i])
                if v is None and keys is not None:
                    v = sc.get(keys[i])
                try:
                    if v is not None and math.isfinite(float(v)):
                        return True
                except (TypeError, ValueError):
                    pass
            return False

        n = len(smis)
        idx = [i for i in range(min(int(top_n), n)) if cov(i)]
        sub = orig_multi([smis[i] for i in idx], [keys[i] for i in idx] if keys is not None else None,
                         [scores[i] for i in idx], [formulas[i] for i in idx], score_dicts, lams,
                         top_n=len(idx), min_covered=min_covered, tie_eps=tie_eps)
        order = list(range(n))
        for slot, k in zip(idx, sub):
            order[slot] = idx[k]
        return order

    def ice(smis, keys, scores, formulas, ice_scores, lam=0.5, top_n=60, min_covered=2):
        return multi(smis, keys, scores, formulas, [ice_scores], [lam], top_n, min_covered, tie_eps=0)

    gl_mod.rerank_multi, ice_mod.rerank = multi, ice
    try:
        return {m: D.ship(m, v) for m, v in D.R.run(**kw).items()}
    finally:
        gl_mod.rerank_multi, ice_mod.rerank = orig_multi, orig_ice


def signal_reorder_rr(D: Decomp, df: pd.DataFrame, windows: dict, signal: str) -> np.ndarray:
    """RR, если каждый блок одной формулы в окне слияния упорядочить только сигналом signal (слоты блока на местах)."""
    lists = {"A4P": "ours", "E2": "engine", "E1": "base_tail"}
    out = []
    for mid in df.molecule_id:
        W = list(windows[mid])
        ids = [D.ident(s) for s in W]
        forms = [D.form(s) for s in W]
        if signal in lists:
            lst = [D.ident(s) for s in D.L[lists[signal]].get(mid, []) or []]
            first = {}
            for i, x in enumerate(lst):
                first.setdefault(x, i)
            val = {x: -float(first[x]) for x in ids if x in first}
        else:
            raw = D.d["gl" if signal == "GLACIER" else "ice"].get(mid, {}) or {}
            val = {}
            for s, v in raw.items():
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    continue
                if np.isfinite(v):
                    val.setdefault(D.ident(s), v)
        order = list(range(len(W)))
        groups: dict = {}
        for i, f in enumerate(forms):
            groups.setdefault(f, []).append(i)
        for idx in groups.values():
            if len(idx) < 2 or sum(ids[i] in val for i in idx) < 2:
                continue
            new = sorted(idx, key=lambda i: (ids[i] not in val, -val.get(ids[i], 0.0), i))
            for slot, src in zip(idx, new):
                order[slot] = src
        W2 = [W[i] for i in order]
        fin = D.ship(mid, D.R.safe_extend(W2[:25], W2[25:] + D.L["submission_reference.csv"][mid]))
        acc = D.accept(mid)
        out.append(next((1.0 / i for i, s in enumerate(fin, 1) if D.ident(s) in acc), 0.0))
    return np.array(out)


# ------------------------------------------------------------------------------------------ main ---------
def class_table(df: pd.DataFrame, n_total: int) -> pd.DataFrame:
    rows = []
    lost_total = (1 - df.rr).sum()
    for c in CLASSES:
        g = df[df.cls == c]
        rows.append({"класс": c, "n": len(g), "доля": len(g) / len(df), "MRR-вклад": g.rr.sum() / n_total,
                     "потеря": (1 - g.rr).sum() / n_total,
                     "доля потери": (1 - g.rr).sum() / lost_total if lost_total else 0.0,
                     "ср. RR в классе": g.rr.mean() if len(g) else float("nan")})
    rows.append({"класс": "всего", "n": len(df), "доля": 1.0, "MRR-вклад": df.rr.sum() / n_total,
                 "потеря": (1 - df.rr).sum() / n_total, "доля потери": 1.0, "ср. RR в классе": df.rr.mean()})
    return pd.DataFrame(rows)


def strat_table(df: pd.DataFrame, col: str, n_total: int) -> pd.DataFrame:
    rows = []
    for v, g in df.groupby(col, sort=True):
        row = {col: v, "n": len(g), "MRR": g.rr.mean()}
        for c in CLASSES:
            row[c] = int((g.cls == c).sum())
        for c in CLASSES[1:]:
            row[f"потеря {c}"] = (1 - g.rr[g.cls == c]).sum() / n_total
        row["потеря всего"] = (1 - g.rr).sum() / n_total
        rows.append(row)
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", required=True)
    ap.add_argument("--answers", required=True)
    ap.add_argument("--spectra", default=None, help="pseudo_test.parquet — проверка прекурсора массой ответа")
    ap.add_argument("--out", default=None, help="json: молекулы + таблицы")
    ap.add_argument("--no-official", action="store_true",
                    help="не сверять с официальной метрикой (она канонизирует заново, ~10 мин)")
    ap.add_argument("--strata", default=None,
                    help="колонка answers вместо вкладчика MassBank, уровни как есть (бенчмарк: source_split и т.п.)")
    ap.add_argument("--final-dump", default=None,
                    help="итог после rank2 (по умолчанию <дамп>_final.json рядом, если есть)")
    ap.add_argument("--rank2", default=None, choices=RANK2_MODES,
                    help="режим rank2 прогона, если дамп его не записал (старые дампы)")
    ap.add_argument("--post-rank2", action="store_true",
                    help="разбирать отправленный список (после rank2 и FILL), а не submission.csv до rank2")
    args = ap.parse_args(argv)
    official.install_dependencies()
    R0 = Replay.from_path(args.dump, args.final_dump, rank2_mode=args.rank2)   # дамп и итог после rank2 (если есть)
    dump = R0.d
    answers = read_answers(args.answers)                # molecule_id / cls — строки; без маркушевых (как pseudo_eval)
    miss = sorted(set(answers.molecule_id) - set(R0.mids))
    if miss:
        raise SystemExit(f"молекул ответов нет в дампе: {len(miss)} из {len(answers)}, напр. {miss[:3]}")
    if args.strata:                                    # страты разбора — колонка answers (по умолчанию вкладчик MassBank)
        answers["contributor"] = answers[args.strata].astype(str)
    for col in ("contributor", "adducts"):             # ответы бенчмарка без колонок псевдотеста
        if col not in answers:
            answers[col] = ""
    spectra = pd.read_parquet(args.spectra, columns=["molecule_id", "adduct", "precursor_mz"]) if args.spectra else None
    D = Decomp(dump, answers, spectra, replay=R0, strata=bool(args.strata), post_rank2=args.post_rank2)
    KEY_CACHE.update({s: v["ident"][0] for s, v in dump["smiles"].items() if v.get("ident")})
    KEY_CACHE.update({s: e006_key(s) for s in answers.smiles})

    # сверка: Replay воспроизводит контроль и вариант кернела; окно слияния — из того же прохода. Вариант кернела —
    # константы прогона (consts: β OURS по веткам OURS_GAP / OURS_ALL / OURS_NOGL, окно, запасной ICE, covered, fill —
    # Replay.row_kw(θ0), как в pseudo_eval); контроль идёт с covered-only сборки (ячейка оверлея)
    L = dump["lists"]
    th0 = D.R.theta0()
    kw = D.R.row_kw(th0)
    cov, fill = th0["covered"], th0["fill"]
    finals, windows = {}, {}
    for m in L["submission_reference.csv"]:
        finals[m], windows[m] = D.window(m, **kw)
    mism = [m for m in finals if finals[m] != L["submission.csv"][m]]
    assert not mism, f"submission.csv не воспроизведён: {mism[:3]}"
    ctrl = D.R.run(ice_fallback=False, covered=cov)       # контроль = вариант pseudo_eval 'E004 (без запасного ICE)'
    assert ctrl == L["submission_e004_control.csv"], "контроль не воспроизведён"
    what = "submission.csv"
    sub_lists = L["submission.csv"]
    if args.post_rank2:                                   # отправленный список: rank2 + FILL при θ0 (сверка с итогом)
        what = f"lists.final (после rank2 {th0['rank2_mode']})"
        sub_lists = D.R.final()
        if D.R.final_lists is not None:
            bad = [m for m in D.R.mids if sub_lists[m] != D.R.final_lists.get(m)]
            assert not bad, f"lists.final не воспроизведён: {bad[:3]}"
    ans = dict(zip(answers.molecule_id, answers.smiles))
    mids = list(answers.molecule_id)
    df = D.run({m: sub_lists[m] for m in mids}, windows)
    off_sub = df.rr.mean() if args.no_official else mrr({m: sub_lists[m] for m in mids}, ans)
    off_ctrl = float("nan") if args.no_official else mrr({m: L["submission_e004_control.csv"][m] for m in mids}, ans)
    pe_sub = score(sub_lists, answers)
    pe_ctrl = score(ctrl, answers)
    assert np.allclose(pe_sub.values, df.rr.values), "RR по тождествам ≠ pseudo_eval.score"
    assert abs(off_sub - df.rr.mean()) < 1e-12, (off_sub, df.rr.mean())
    if not args.no_official:
        assert abs(off_ctrl - pe_ctrl.mean()) < 1e-12, (off_ctrl, pe_ctrl.mean())
    n = len(df)
    beta = {k: kw[k] for k in ("beta_gl", "beta_ice", "beta_gap") if kw[k]}
    print(f"сверка: Replay воспроизводит submission.csv и контроль побайтно; {n} молекул")
    print(f"MRR {what} (кернел, окно {kw['window']}, β OURS {beta or 0}): официальная {off_sub:.4f}, pseudo_eval.score "
          f"{pe_sub.mean():.4f}, по классам {df.rr.mean():.4f}")
    print(f"MRR контроля submission_e004_control.csv: официальная {off_ctrl:.4f}; pseudo_eval "
          f"'E004 (без запасного ICE)' {pe_ctrl.mean():.4f}")
    nform = df[(df.formula != df.formula_rd) & ~df.salt]
    if len(nform):
        print(f"формула найденного кандидата ≠ формула ответа RDKit у {len(nform)}: "
              f"{list(zip(nform.molecule_id, nform.formula, nform.formula_rd))[:5]}")

    salt = df[df.salt]
    if len(salt):
        print(f"соли: {len(salt)} ответов MassBank — Na-соли (ключ метрики и тяжёлые атомы с Na; прекурсор = [кислота+Na]+ "
              f"с меткой [M+H]+). Засчитался бы только кандидат-соль с тем же Na, а наши пулы кандидатов обессолены: "
              f"все ABSENT: {bool((salt.cls == 'ABSENT').all())}, нейтральный родитель среди кандидатов: "
              f"{int(salt.parent_in_union.sum())}; MRR без солей {df.rr[~df.salt].mean():.4f} на {int((~df.salt).sum())}")

    tables = {}

    def show(name, title, t, note=""):
        tables[name] = t.to_dict(orient="records")
        section(title, t, note)

    # 1) классы исходов
    show("classes", f"1. Классы исходов ({what})", class_table(df, n),
         "MRR-вклад и потеря — в единицах общего MRR (сумма по классу / N); потеря = 1 − RR. REPR — выше ответа стоит то же "
         "вещество в другой записи (резонанс / заряд или та же InChI) с другим ключом метрики; без REPR эти молекулы "
         "попали бы в базовый класс (1c).")
    deep = df[df.cls == "DEEP"]
    dsub = pd.DataFrame([{"подкласс": "DEEP: на 1-м месте изомер", "n": int(deep.deep_iso.sum()),
                          "потеря": (1 - deep.rr[deep.deep_iso]).sum() / n},
                         {"подкласс": "DEEP: на 1-м другая формула", "n": int((~deep.deep_iso).sum()),
                          "потеря": (1 - deep.rr[~deep.deep_iso]).sum() / n}])
    show("deep_split", "1a. DEEP по формуле 1-го места", dsub)
    for col, title in (("contributor", "вкладчик MassBank"), ("contributor_raw", "вкладчик MassBank подробно"),
                       ("ev_block", "сигнал в блоке формулы ответа (≥ 2 конечных скоров)"),
                       ("ev_mol", "сигнал молекулы (ворота конвейера: GLACIER есть / только ICEBERG / пробел → голос A4P)"),
                       ("lib", "библиотечное совпадение"), ("adducts", "набор аддуктов")):
        show(f"by_{col}", f"1b. По страте: {title}", strat_table(df, col, n))
    rp = df[df.cls == "REPR"]
    show("repr_detail", "1c. REPR: то же вещество в другой записи стоит выше ответа", pd.DataFrame([{
        "молекула": r["molecule_id"], "вкладчик": r["contributor_raw"], "базовый класс": r["cls_base"],
        "ранг ответа": r["rank"], "ранг другой записи": r["var_rank"], "совпадение": r["var_how"],
        "ключ ответа": next(iter(D.accept(r["molecule_id"])), ("",))[0], "ключ записи": r["var_key"],
        "запись-кандидат": r["var_smiles"], "ответ": ans[r["molecule_id"]], "lib_max": r["lib_max"]}
        for r in rp.to_dict(orient="records")], columns=["молекула", "вкладчик", "базовый класс", "ранг ответа",
                                                         "ранг другой записи", "совпадение", "ключ ответа", "ключ записи",
                                                         "запись-кандидат", "ответ", "lib_max"]),
         "Метрика сравнивает ключи (канонический таутомер → InChIKey14), резонансные / зарядовые формы она не сводит. "
         "Лечение в выдаче: при попадании такого кандидата дописать рядом его другую запись (для флавилиевых — "
         "заряженную форму пирилий-олата), каждая запись — отдельная догадка.")
    nr1 = df[df.cls_base != "R1"]

    def above(c):
        return nr1[c].notna() & (nr1[c] < nr1["rank"].fillna(10**6))

    show("repr_defs", "1d. Другая запись того же вещества у не-R1 молекул (кандидат с другим ключом метрики)",
         pd.DataFrame([{"определение": nm, "не-R1 молекул": len(nr1), "запись есть среди кандидатов": int((nr1[cnt] > 0).sum()),
                        "в топ-25": int(nr1[rk].notna().sum()), "выше ответа": int(above(rk).sum()),
                        "выше ответа: молекулы": ", ".join(nr1.molecule_id[above(rk)])}
                       for nm, cnt, rk in (("резонанс/заряд или InChI (класс REPR)", "n_var", "var_rank"),
                                           ("свободный скелет: формула без H + /c", "n_loose", "loose_rank"))]),
         "Свободный скелет (формула InChI без H + слой /c) шире «того же вещества»: в него попадают и позиционные изомеры "
         "двойной связи, и дигидро-аналоги, поэтому в класс он не идёт — только сверка. Другая запись ниже ответа MRR не "
         "стоит (например, амид ↔ имидовая кислота, которые канонизация таутомера метрики в крупных молекулах не сводит).")

    # 2) присутствие ответа в списках
    rows = []
    srcs = [name for name, _ in SOURCES]
    for name in srcs + ["окно слияния (≤40)", "финал топ-25", "объединение всех списков"]:
        if name in srcs:
            rk = df[f"src:{name}"]
        elif name.startswith("окно"):
            rk = df.rank_window
        elif name.startswith("финал"):
            rk = df["rank"]
        else:
            rk = pd.Series(np.where(df.in_union, 1, np.nan))
        present = rk.notna()
        row = {"список": name, "есть": present.mean()}
        if not name.startswith("объед"):
            rkv = rk.astype(float)
            row.update({"на 1-м": (rkv == 1).mean(), "в топ-25": (rkv <= 25).mean(),
                        "MRR@25 списка": np.where(rkv <= 25, 1 / rkv, 0).mean(), "медиана ранга": rkv.median()})
        for c in CLASSES[1:]:
            g = present[df.cls == c]
            row[f"есть: {c}"] = f"{int(g.sum())}/{len(g)}"
        rows.append(row)
    show("presence", "2. Присутствие ответа в списках (любая глубина)", pd.DataFrame(rows),
         "«есть: класс» — у скольких молекул класса ответ есть в этом списке.")
    pat = df.apply(lambda r: "+".join(k for k, nm in (("E1", "E1 глубокий (base_tail)"), ("E2", "E2 (engine)"),
                                                       ("A4P", "A4P (ours)"), ("PC", "PubChem"))
                                      if pd.notna(r[f"src:{nm}"])) or "—", axis=1)
    pt = pd.crosstab(pat, df.cls).reindex(columns=CLASSES, fill_value=0)
    pt.insert(0, "n", pt.sum(axis=1))
    pt["MRR"] = df.groupby(pat).rr.mean()
    pt = pt.sort_values("n", ascending=False).reset_index().rename(columns={"row_0": "в каких списках"})
    pt.columns = ["в каких списках"] + list(pt.columns[1:])
    show("presence_patterns", "2a. Сочетания источников, где есть ответ (E1 = base_tail, E2, A4P, PubChem)", pt)

    # 3) ISO: какой сигнал поставил бы ответ выше изомера на 1-м месте
    iso = df[(df.cls == "ISO") | df.deep_iso]
    rows = []
    for s in ("GLACIER", "ICEBERG", "A4P", "E2", "E1", "PC"):
        for grp, g in (("ISO", iso[iso.cls == "ISO"]), ("DEEP-изомер", iso[iso.cls == "DEEP"])):
            v, b = g[f"sig:{s}"], g[f"sig:{s}_best"]
            rows.append({"сигнал": s, "группа": grp, "n": len(g), "ответ выше 1-го": int((v == True).sum()),  # noqa: E712
                         "1-е выше ответа": int((v == False).sum()), "нет данных": int(v.isna().sum()),  # noqa: E712
                         "ответ лучший в блоке": int((b == True).sum())})  # noqa: E712
    for grp, g in (("ISO", iso[iso.cls == "ISO"]), ("DEEP-изомер", iso[iso.cls == "DEEP"])):
        anyfix = g[[f"sig:{s}" for s in ("GLACIER", "ICEBERG", "A4P", "E2", "E1", "PC")]].eq(True).any(axis=1)
        rows.append({"сигнал": "любой из 6", "группа": grp, "n": len(g), "ответ выше 1-го": int(anyfix.sum())})
    show("iso_signals", "3. ISO: какой сигнал ставит ответ выше изомера на 1-м месте", pd.DataFrame(rows),
         "GLACIER/ICEBERG — скоры симуляторов (нет данных: у ответа или у 1-го места нет конечного скора); A4P/E2/E1 — "
         "позиция в своём списке (нет в списке = ∞, нет данных = нет обоих). «Лучший в блоке» — ответ выше всех членов "
         "блока формулы ответа в окне слияния.")
    g = iso[iso.cls == "ISO"]
    bs = pd.DataFrame([{"группа": grp, "n": len(x), "блок в топ-25 медиана": x.block_F.median(),
                        "блок в окне медиана": x.block_W.median(), "блок в окне макс": x.block_W.max(),
                        "ранг ответа медиана": x["rank"].median(), "место в блоке медиана": x.pos_in_block.median(),
                        "место в блоке = 2": int((x.pos_in_block == 2).sum()),
                        "стратa GLACIER": int((x.ev_block == "GLACIER").sum()),
                        "только ICEBERG": int((x.ev_block == "только ICEBERG").sum()),
                        "пробел": int((x.ev_block == "пробел (gap)").sum()),
                        "у ответа нет GL при покрытом блоке": int(x.ans_no_gl.sum())}
                       for grp, x in (("ISO", g), ("DEEP-изомер", iso[iso.cls == "DEEP"]))])
    show("iso_blocks", "3a. ISO: размер блока формулы и место ответа", bs)

    def mark(v):
        return "" if v is None or (isinstance(v, float) and math.isnan(v)) else ("+" if v else "−")

    def pair(p):
        return "{}/{}".format(*(x or "—" for x in p))

    det = pd.DataFrame([{
        "молекула": r["molecule_id"], "вкладчик": r["contributor_raw"], "класс": r["cls"], "ранг": r["rank"],
        "блок F/W": f"{r['block_F']}/{r['block_W']}", "место в блоке": r["pos_in_block"], "страта": r["ev_block"],
        "GL": mark(r["sig:GLACIER"]), "ICE": mark(r["sig:ICEBERG"]), "A4P отв/1-е": pair(r["sig:A4P_pos"]),
        "E2 отв/1-е": pair(r["sig:E2_pos"]), "E1 отв/1-е": pair(r["sig:E1_pos"]), "PC отв/1-е": pair(r["sig:PC_pos"]),
        "1-е из": r["rank1_origin"]} for r in iso.to_dict(orient="records")])
    show("iso_detail", "3b. ISO и DEEP-изомер по молекулам", det,
         "GL/ICE: + ответ выше 1-го места, − ниже, пусто — нет скора; отв/1-е — позиции ответа и 1-го места в списке.")

    org = pd.crosstab(df.rank1_origin, df.cls).reindex(columns=CLASSES, fill_value=0)
    org.insert(0, "n", org.sum(axis=1))
    org["потеря"] = df.groupby("rank1_origin").rr.apply(lambda x: (1 - x).sum() / n)
    show("rank1_origin", "3c. Откуда 1-е место финала (в каких списках оно есть: E1 = base_tail, E2, A4P, PubChem)",
         org.sort_values("n", ascending=False).reset_index().rename(columns={"rank1_origin": "1-е место из"}),
         "«PC» без E1/E2/A4P — кандидат PubChem, поднятый правилом продвижения / слотами E006.")
    t = pd.crosstab(df.ev_block, [df.ans_no_gl]).reindex(columns=[False, True], fill_value=0)
    t = pd.DataFrame({"страта": t.index, "ответ со скором GL": t[False].values, "ответ без скора GL": t[True].values})
    for flag, nm in ((False, "со скором"), (True, "без скора")):
        g2 = df[(df.ev_block == "GLACIER") & (df.ans_no_gl == flag)]
        t.loc[t.страта == "GLACIER", f"MRR {nm}"] = g2.rr.mean() if len(g2) else float("nan")
        t.loc[t.страта == "GLACIER", f"R1 {nm}"] = int((g2.cls == "R1").sum())
    # без covered-only: «закреплённые» непокрытые — вариант перестановки gl_fuse / ice_fuse (с covered она их не зовёт)
    rr_pin = {p: score(run_pinned(D, dict(kw, covered=None), p), D.a).values for p in (False, True)}
    no_gl = ((df.ev_block == "GLACIER") & df.ans_no_gl).values
    up = df.molecule_id[no_gl & (rr_pin[True] - df.rr.values > 1e-9)].tolist()
    show("gl_coverage", "3d. Покрытие GLACIER: есть ли скор у самого ответа, когда блок его формулы покрыт (≥ 2 скора)",
         t, f"Отсутствие скора GL у ответа само по себе не вредит: в среднем такие ответы стоят выше (MRR "
            f"{df.rr[no_gl].mean():.3f} без скора против {df.rr[(df.ev_block == 'GLACIER').values & ~no_gl].mean():.3f} "
            f"со скором). Место z(GL) = 0 стоит ответу у {len(up)} из {int(no_gl.sum())} ({', '.join(up) or '—'}): "
            f"покрытый изомер обгоняет ответ, лидирующий по слитому скору; перестановка только покрытых членов (3e) их "
            f"чинит.")
    rows = []
    for name, pinned in (("E006 как есть" + (" (без covered-only)" if cov else ""), False),
                         ("непокрытые члены блока стоят на своих слотах", True)):
        rr2 = rr_pin[pinned]
        d = rr2 - df.rr.values
        rows.append({"перестановка GLACIER/ICEBERG": name, "MRR": rr2.mean(), "Δ": rr2.mean() - df.rr.mean(),
                     "лучше": int((d > 1e-9).sum()), "хуже": int((d < -1e-9).sum()),
                     **{f"MRR {c}": rr2[df.contributor.values == c].mean() for c in D.levels}})
    show("pinned", "3e. Что если: в перестановке групп формулы двигаются только члены со скором симулятора", pd.DataFrame(rows),
         "Вариант gl_fuse.rerank_multi / ice_fuse.rerank: z-слияние только по покрытым членам группы, непокрытые не двигаются.")
    rows = []
    for sname in ("GLACIER", "ICEBERG", "A4P", "E2", "E1"):
        rr2 = signal_reorder_rr(D, df, windows, sname)
        d = rr2 - df.rr.values
        rows.append({"порядок блоков формулы по": sname, "MRR": rr2.mean(), "Δ": rr2.mean() - df.rr.mean(),
                     "лучше": int((d > 1e-9).sum()), "хуже": int((d < -1e-9).sum()),
                     **{f"MRR {c}": rr2[df.contributor.values == c].mean() for c in D.levels}})
    show("signal_reorder", "3f. Блоки одной формулы в окне слияния упорядочены одним сигналом (вместо слитого скора)",
         pd.DataFrame(rows), "Как перестановка E006 (слоты блока сохраняются, ≥ 2 члена с сигналом), но порядок — только "
         "по сигналу; члены без сигнала — в конец блока. Не оракул: портит и R1, если сигнал ошибается.")

    # 4) оракулы
    sub = {m: sub_lists[m] for m in mids}
    rows = [(f"текущий {what}", df.rr)]
    rows.append(("изомеры идеально — только топ-25", oracle_rr(D, df, sub, "iso", "F")))
    rows.append(("изомеры идеально — окно слияния", oracle_rr(D, df, windows, "iso", "W")))
    rows.append(("формула идеально (на 1-м другая формула) — только топ-25", oracle_rr(D, df, sub, "form", "F")))
    rows.append(("формула идеально (на 1-м другая формула) — окно слияния", oracle_rr(D, df, windows, "form", "W")))
    rows.append(("сжатие блока формулы (на 1-м уже формула ответа) — только топ-25", oracle_rr(D, df, sub, "compact", "F")))
    rows.append(("сжатие блока формулы (на 1-м уже формула ответа) — окно слияния",
                 oracle_rr(D, df, windows, "compact", "W")))
    rows.append(("блок формулы ответа вперёд везде (= формула + сжатие) — только топ-25", oracle_rr(D, df, sub, "block", "F")))
    rows.append(("запись REPR засчитана (ответ на месте другой записи)",
                 pd.Series(np.where(df.cls == "REPR", 1.0 / df.var_rank.astype(float).fillna(np.inf), df.rr.values))))
    rows.append(("потолок: ответ в топ-25", (df["rank"].notna()).astype(float)))
    rows.append(("потолок: ответ в окне слияния", (df.rank_window.notna()).astype(float)))
    rows.append(("потолок: объединение всех списков", df.in_union.astype(float)))
    orc = pd.DataFrame([{"оракул": name, "MRR": s.mean(), "Δ к текущему": s.mean() - df.rr.mean(),
                         **{f"MRR {c}": s[df.contributor.values == c].mean() for c in D.levels}}
                        for name, s in rows])
    show("oracles", "4. Оракулы", orc,
         "Изомеры идеально: ответ встаёт на первое место своего блока формулы, блоки на своих местах. Формула идеально: "
         "если на 1-м месте другая формула, блок формулы ответа целиком вперёд, порядок внутри блоков прежний (чистый "
         "выбор формулы; остаток — место ответа внутри блока). Сжатие блока: та же операция там, где на 1-м месте уже "
         "формула ответа — члены блока перепрыгивают вклинившиеся другие формулы; это часть выигрыша оракула изомеров "
         "(те же ISO), с ним не складывается. «Блок вперёд везде» = формула + сжатие (прежняя строка «формула "
         "идеально»). «Окно слияния» — перестановка в ≤ 40 кандидатах до обрезки до 25 (как перестановка GLACIER/ICEBERG "
         "в E006), «только топ-25» — внутри сабмита.")

    # 5) FORM / DEEP / ABSENT: формула и масса
    nonr1 = df[df.cls != "R1"]
    rows = []
    for c in CLASSES[1:]:
        g = nonr1[nonr1.cls == c]
        fr = g.form_rank
        rows.append({"класс": c, "n": len(g), "формула ответа на 1-м": int((fr == 1).sum()), "2-я формула": int((fr == 2).sum()),
                     "3-я": int((fr == 3).sum()), "4–5-я": int(fr.between(4, 5).sum()), "≥6-я": int((fr >= 6).sum()),
                     "нет в топ-25, есть в окне": int((~g.form_in_F & g.form_in_W).sum()),
                     "только глубже окна": int((~g.form_in_W & g.form_in_union).sum()),
                     "нет ни у одного кандидата": int((~g.form_in_union).sum()),
                     "|ppm прекурсора| > 10": int((g.ppm > 10).sum())})
    show("formula_split", "5. Формула ответа среди кандидатов (по порядку различных формул финального топ-25)",
         pd.DataFrame(rows))
    fd = nonr1[nonr1.rank1_dlabel != "изомер"]
    t = pd.crosstab(fd.rank1_dlabel, fd.cls).reindex(columns=[c for c in CLASSES[1:] if c != "ISO"], fill_value=0)
    t.insert(0, "n", t.sum(axis=1))
    show("rank1_mass", "5a. Масса 1-го места против массы ответа (классы, где на 1-м месте другая формула)",
         t.sort_values("n", ascending=False).reset_index().rename(columns={"rank1_dlabel": "Δ масса (1-е − ответ)"}))
    fdd = df[df.cls.isin(["FORM", "DEEP"])]
    show("form_deep_detail", "5b. FORM и DEEP по молекулам", pd.DataFrame([{
        "молекула": r["molecule_id"], "вкладчик": r["contributor_raw"], "класс": r["cls"], "ранг": r["rank"],
        "аддукты": r["adducts"], "формула ответа": r["formula"], "формула 1-го": r["rank1_formula"],
        "Δ масса 1-го": r["rank1_dlabel"], "место формулы в топ-25": r["form_rank"], "1-е из": r["rank1_origin"],
        "ответ в": "+".join(k for k, nm in ORIGIN if pd.notna(r[f"src:{nm}"])) or "—", "страта": r["ev_block"]}
        for r in fdd.to_dict(orient="records")]))
    ab = df[df.cls == "ABSENT"].sort_values(["contributor", "mass"])
    abt = pd.DataFrame([{"молекула": r["molecule_id"], "вкладчик": r["contributor_raw"], "аддукты": r["adducts"],
                         "формула ответа": r["formula_answer"], "родитель соли": r["formula_parent"] if r["salt"] else "",
                         "масса (у соли — родителя)": r["mass"], "|ppm|": r["ppm"],
                         "кандидатов с формулой": r["n_union_form"], "формула в топ-25": r["form_rank"],
                         "формула в PubChem": "да" if r["pc_has_form"] else "",
                         "1-е: Δ масса": r["rank1_dlabel"], "lib_max": r["lib_max"],
                         "соль: |ppm| к родителю": r["ppm_parent"] if r["salt"] else None,
                         "соль: родитель среди кандидатов": ("да" if r["parent_in_union"] else "нет") if r["salt"] else ""}
                        for r in ab.to_dict(orient="records")])
    show("absent_detail", "5c. ABSENT по молекулам", abt,
         "«Формула ответа» — как записан ответ (у соли — с Na), «родитель соли» — нейтральный крупнейший фрагмент; масса, "
         "«кандидатов с формулой» (различных тождеств во всех списках дампа), «формула в топ-25 / PubChem» и Δ массы "
         "1-го места — по формуле ответа, у соли — по родителю (её видит конвейер). |ppm| — медиана по спектрам "
         "расхождения precursor_mz с массой ответа как записан + аддукт. Ответа нет и в PubChem-списке — по определению "
         "ABSENT (PubChem-список входит в объединение).")
    sm = pd.DataFrame([{"ABSENT": len(ab), "соли": int(ab.salt.sum()),
                        "есть кандидаты с формулой ответа": int((ab.n_union_form > 0).sum()),
                        "формула ответа в финальном топ-25": int(ab.form_rank.notna().sum()),
                        "формула ответа на 1-м месте": int((ab.form_rank == 1).sum()),
                        "формула ответа в PubChem-списке": int(ab.pc_has_form.sum()),
                        "|ppm| > 10": int((ab.ppm > 10).sum())}])
    show("absent_summary", "5d. ABSENT: сводка", sm)

    if args.out:
        recs = df.rename(columns=lambda c: c.replace(":", "_")).to_dict(orient="records")
        out = jsonable(dict(mrr_official=off_sub, mrr_control_official=off_ctrl, n=n, molecules=recs, tables=tables))
        with open(args.out, "w") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=1, allow_nan=False)
        print(f"\nзаписано: {args.out}")


if __name__ == "__main__":
    main()
