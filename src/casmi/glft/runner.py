"""Свой скорер GLACIER (WP11; docs/glacier-ft-plan.md §3–4): официальный или дообученный чекпойнт MSG на вендоре ms-pred
(casmi.glft.msp), без кода обёрток SIM-4. Контракт — как у раннера в ноутбуке (подпроцесс, in.json → out.json), чтобы
скоры дообученной модели подменяли официальные без правок пайплайна.

  python -m casmi.glft.runner in.json out.json --ckpt glacier.pt [--device cuda] [--budget SEC] [--bs 32]
         [--chunk-jobs 3000] [--site DIR]

in.json  : [{"mid": str, "cands": [SMILES, ...], "spectra": [{"mz": [...], "it": [...], "prec": float, "adduct": str,
             "mode": "positive" | 1 | -1, "instrument": str, "ce_ev": [...], "ce_orig": str, "ce_units": "eV" | "NCE"}]}]
out.json : {mid: {SMILES: скор | null}} (null — нет покрытого спектра, SMILES отклонён, предсказание не удалось или не
           успели по бюджету); out.json.meta.json — статистика (status ok / budget / error, счётчики, времена).

Скор gl_ex_mean (определение, по которому работает пайплайн):
  покрытый спектр — положительная мода и аддукт [M+H]+ / [M+Na]+; токен прибора и CE-корзина — casmi.glft.data
  (Orbitrap, если семейство прибора 1, иначе QTOF; NCE — числа collision_energy_orig, иначе среднее ce_ev; round(/5)·5,
  ≥ 5; нет CE — суммарное предсказание 20 + 40 + 60, spectra.merge);
  кандидат — канонизация prepare_entry ms-pred (только атомы VALID_ATOM_NUM, RemoveHs, ≤ 100 тяжёлых атомов,
  MolToSmiles), иначе null;
  предсказание — TreeProcessor.featurize_tree → IntenDataset.collate_fn → JointModel.predict_inten_frag_batch
  (collision_engs = корзина, прибор — токен, аддукт как есть, precursor 0) → spectra.post (топ-100);
  запрос — spectra.prep_spectrum; сходство — spectra.entropy_sim (0.01 Да / 20 ppm, топ-256, энтропийные веса);
  скор кандидата — среднее по покрытым спектрам молекулы с предсказанием.
Батчи: задания (каноническая форма, аддукт, прибор, CE) по (тяжёлые атомы, форма, …), размер min(bs, bs·1600 // N²).
Надёжность: out.json пишется сразу (всё null) и после каждого чанка; бюджет времени; падение батча — деление на части;
OOM — меньший батч; первые FAILFAST_N предсказаний все упали — стоп со статусом error.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import traceback
from collections import OrderedDict

import numpy as np

COV = ("[M+H]+", "[M+Na]+")
SUM_CE = (20.0, 40.0, 60.0)
FLOOR, TOPK, POWER, ENTW, TOL, PPM = 0.002, 256, 1.0, True, 0.01, 20.0
ATOM_BUDGET_PER_BS = 40 * 40
FAILFAST_N = 64
MAX_HEAVY = 100


def write_json(path: str, obj) -> None:
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, allow_nan=False)
    os.replace(tmp, path)


class Log:
    def __init__(self, quiet: bool = False):
        self.quiet, self.lines, self.t0 = quiet, [], time.time()

    def __call__(self, *a):
        s = f"[glft {time.time() - self.t0:7.1f}s] " + " ".join(str(x) for x in a)
        self.lines.append(s)
        if not self.quiet:
            print(s, file=sys.stderr, flush=True)


# ---------------- условия запроса ----------------

def is_covered(sp: dict) -> bool:
    from casmi.glft.data import is_positive
    return bool(is_positive(sp.get("mode")) and sp.get("adduct") in COV)


def spectrum_ce(sp: dict) -> float:
    from casmi.glft import data as gd
    if "ce_units" in sp or "ce_ev" in sp:
        return gd.spectrum_ce(sp.get("ce_ev"), sp.get("ce_orig"), sp.get("ce_units"))
    v = sp.get("ce")
    try:
        f = float(v)
    except (TypeError, ValueError):
        return float("nan")
    return f if math.isfinite(f) else float("nan")


def instr_token(sp: dict) -> str:
    from casmi.glft.data import instr_token as tok
    return sp["instr"] if sp.get("instr") in ("Orbitrap", "QTOF") else tok(sp.get("instrument"))


def molecule_plan(mol: dict) -> list:
    """Покрытые спектры молекулы → [(m/z запроса, веса, аддукт, прибор, корзина CE)]."""
    from casmi.glft import data as gd
    from casmi.glft import spectra as sx
    out = []
    for sp in mol.get("spectra") or []:
        if not is_covered(sp):
            continue
        qm, qp = sx.prep_spectrum(sp["mz"], sp["it"], float(sp["prec"]), FLOOR, TOPK, POWER, ENTW)
        out.append((qm, qp, sp["adduct"], instr_token(sp), gd.ce_bucket(spectrum_ce(sp))))
    return out


def molecule_jobs(plan: list, cands: list) -> set:
    jobs = set()
    for _, _, ad, ins, ceb in plan:
        for c in cands:
            if math.isfinite(ceb):
                jobs.add((c, ad, ins, ceb))
            else:
                for ce in SUM_CE:
                    jobs.add((c, ad, ins, ce))
    return jobs


def score_molecule(plan: list, cands: list, cache: dict) -> dict:
    from casmi.glft import spectra as sx
    res, sums = {}, {}
    for c in cands:
        sims = []
        for qm, qp, ad, ins, ceb in plan:
            if math.isfinite(ceb):
                pr = cache.get((c, ad, ins, ceb))
            else:
                k = (c, ad, ins)
                if k not in sums:
                    parts = [cache.get((c, ad, ins, ce)) for ce in SUM_CE]
                    parts = [p for p in parts if p is not None]
                    sums[k] = sx.merge(parts) if len(parts) == len(SUM_CE) else None
                pr = sums[k]
            if pr is None:
                continue
            pm, pp = sx.prep_query(np.asarray(pr[0], np.float64), np.asarray(pr[1], np.float64), FLOOR, TOPK, POWER,
                                   ENTW)
            s = sx.entropy_sim(qm, qp, pm, pp, TOL, PPM)
            if np.isfinite(s):
                sims.append(s)
        res[c] = float(np.mean(sims)) if sims else None
    return res


# ---------------- модель ----------------

def align_tables(sd: dict) -> list[str]:
    """Таблицы аддуктов / приборов ms_pred.common под буферы чекпойнта: у чекпойнта MSG прибор — 2 слота
    {Orbitrap 0, QTOF 1} (в текущем ms-pred таблица шире) — лишние записи удаляются; аддукты должны совпасть."""
    import ms_pred.common as common
    notes = []
    if "instrument_embedder" in sd:
        n_ck = int(sd["instrument_embedder"].shape[0])
        n_now = len(set(common.instrument2onehot_pos.values()))
        if n_ck != n_now:
            if n_ck == 2:
                for k in [k for k, v in common.instrument2onehot_pos.items() if v >= 2]:
                    del common.instrument2onehot_pos[k]
                notes.append("прибор: 2 слота {Orbitrap 0, QTOF 1}")
            else:
                raise RuntimeError(f"instrument_embedder: {n_ck} слотов, в ms_pred.common {n_now}")
    if "adduct_embedder" in sd:
        n_ck = int(sd["adduct_embedder"].shape[0])
        n_now = len(set(common.ion2onehot_pos.values()))
        if n_ck != n_now:
            raise RuntimeError(f"adduct_embedder: {n_ck} строк, в ms_pred.common {n_now} аддуктов")
    return notes


def read_checkpoint(path: str) -> tuple[dict, dict]:
    """{hyper_parameters, state_dict} (формат casmi26-glacier и экспорта casmi.glft.train) или PL-чекпойнт ms-pred →
    (гиперпараметры без служебных «_»-ключей, state_dict)."""
    import torch
    c = torch.load(path, map_location="cpu", weights_only=False)
    sd = c["state_dict"]
    hp = {k: v for k, v in dict(c["hyper_parameters"]).items() if not str(k).startswith("_")}
    return hp, sd


def build_model(hp: dict, sd: dict | None = None):
    """JointModel(**hp) + state_dict строго (strict=True) — тот же путь у раннера и у обучения."""
    from casmi.glft import msp
    msp.load()
    from ms_pred.glacier import joint_model
    notes = align_tables(sd) if sd is not None else []
    m = joint_model.JointModel(**hp)
    if sd is not None:
        m.load_state_dict(sd, strict=True)
    m._casmi_notes = notes
    return m


def load_model(path: str, device: str, log=print):
    hp, sd = read_checkpoint(path)
    m = build_model(hp, sd).to(device).eval()
    m.freeze()
    m._predict_prepared = True
    log("GLACIER:", path, f"{sum(p.numel() for p in m.parameters()):,} параметров", m._casmi_notes or "")
    return m


_CANON: dict = {}


def canon(smi: str):
    """Канонизация prepare_entry ms-pred → (каноническая форма | None, тяжёлые атомы, причина)."""
    if smi in _CANON:
        return _CANON[smi]
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")
    import ms_pred.common.chem_utils as cu
    out = (None, 0, "empty")
    try:
        if isinstance(smi, str) and smi:
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                out = (None, 0, "rdkit parse")
            elif any(a.GetAtomicNum() not in cu.VALID_ATOM_NUM for a in mol.GetAtoms()):
                out = (None, 0, "element outside VALID_ATOM_NUM")
            else:
                mol = Chem.RemoveHs(mol)
                if mol.GetNumAtoms() > MAX_HEAVY:
                    out = (None, 0, f"> {MAX_HEAVY} heavy atoms")
                else:
                    c = Chem.MolToSmiles(mol)
                    mc = Chem.MolFromSmiles(c)
                    out = (c, int(mc.GetNumHeavyAtoms()), "") if mc is not None and mc.GetNumAtoms() else (
                        None, 0, "canonical re-parse")
    except Exception as e:  # noqa: BLE001 — один плохой SMILES не роняет батч
        out = (None, 0, f"exception {e!r}"[:200])
    _CANON[smi] = out
    return out


class Featurizer:
    """TreeProcessor.featurize_tree с LRU по (каноническая форма, аддукт): CE на граф не влияет."""

    def __init__(self, model, cap: int = 512):
        import ms_pred.common as common
        from ms_pred.glacier import dataset as gl_ds
        self.common = common
        self.tp = gl_ds.TreeProcessor(pe_embed_k=model.pe_embed_k, root_encode="graphormer",
                                      embed_elem_group=model.embed_elem_group,
                                      multi_hop_max_dist=model.multi_hop_max_dist)
        self.cache, self.cap = OrderedDict(), cap

    def item(self, smi_c: str, adduct: str, ce: float, instr: str, name: str = "") -> dict:
        key = (smi_c, adduct)
        feat = self.cache.get(key)
        if feat is None:
            feat = self.tp.featurize_tree({"root_canonical_smiles": smi_c, "adduct": adduct, "collision_energy": ce},
                                          include_inten_targs=False, include_frag_targs=False)
            self.cache[key] = feat
            if len(self.cache) > self.cap:
                self.cache.popitem(last=False)
        else:
            self.cache.move_to_end(key)
        feat = dict(feat)
        feat["collision_energy"] = float(ce)
        c = self.common
        it = {"name": name, "adduct": c.ion2onehot_pos[adduct], "precursor": 0.0,
              "instrument": c.instrument2onehot_pos.get(instr, c.instrument2onehot_pos.get("Orbitrap", 0))}
        it.update(feat)
        return it


def batch_to_device(batch: dict, device):
    import torch
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            batch[k] = v.to(device, non_blocking=True)
        elif k == "graphormer_input" and v is not None:
            for gk in v:
                v[gk] = v[gk].to(device, non_blocking=True)
    return batch


def batch_size_for(n_atoms: int, bs_max: int = 32, budget: int = 40 * 40 * 32) -> int:
    return int(max(1, min(bs_max, budget // max(1, n_atoms * n_atoms))))


class Predictor:
    def __init__(self, model, device, bs: int, log):
        from ms_pred.glacier import dataset as gl_ds
        self.m, self.dev, self.bs, self.log = model, device, bs, log
        self.collate = gl_ds.IntenDataset.collate_fn
        self.fz = Featurizer(model)
        self.cache, self.pcache = {}, {}
        self.n_pred = self.n_fail = self.n_feat_fail = 0
        self.t_pred, self.last_err = 0.0, ""

    def _run(self, keys: list) -> list:
        from casmi.glft import spectra as sx
        outs, items, idx = [None] * len(keys), [], []
        for n, (c, ad, ins, ce) in enumerate(keys):
            try:
                items.append(self.fz.item(c, ad, float(ce), ins))
                idx.append(n)
            except Exception as e:  # noqa: BLE001
                self.n_feat_fail += 1
                if self.n_feat_fail <= 5:
                    self.log("featurize fail", c[:80], ad, repr(e)[:160])
        if items:
            batch = batch_to_device(self.collate(items), self.dev)
            raw = self.m.predict_inten_frag_batch(batch)["spec"]
            for n, s in zip(idx, raw):
                outs[n] = sx.post(s.float().cpu().numpy())
        return outs

    def _safe(self, keys: list) -> list:
        import torch
        try:
            return self._run(keys)
        except Exception as e:  # noqa: BLE001
            self.last_err = repr(e)[:300]
            self.log("batch fail -> split", len(keys), repr(e)[:160])
            if str(self.dev).startswith("cuda"):
                torch.cuda.empty_cache()
            if "out of memory" in str(e).lower() and len(keys) > 4:
                nb = max(4, len(keys) // 2)
                if nb < self.bs:
                    self.log(f"OOM -> max batch {self.bs} -> {nb}")
                    self.bs = nb
        if len(keys) == 1:
            return [None]
        out, cs = [], max(1, len(keys) // 4)
        for c0 in range(0, len(keys), cs):
            out.extend(self._safe(keys[c0:c0 + cs]))
        return out

    def predict(self, jobs: set, deadline: float) -> bool:
        need = {}
        for smi, ad, ins, ce in sorted(j for j in jobs if j not in self.cache):
            c = canon(smi)[0]
            if c is None:
                self.cache[(smi, ad, ins, ce)] = None
                continue
            k = (c, ad, ins, float(ce))
            if k in self.pcache:
                self.cache[(smi, ad, ins, ce)] = self.pcache[k]
                continue
            need.setdefault(k, []).append((smi, ad, ins, ce))
        heavy = {k: canon(v[0][0])[1] for k, v in need.items()}
        keys = sorted(need, key=lambda k: (heavy[k], k[0], k[1], k[2], k[3]))
        t0, i = time.time(), 0
        while i < len(keys):
            if time.time() > deadline:
                self.t_pred += time.time() - t0
                return False
            n_at = max(heavy[k] for k in keys[i:i + self.bs])
            sub = keys[i:i + batch_size_for(n_at, self.bs, self.bs * ATOM_BUDGET_PER_BS)]
            i += len(sub)
            for k, o in zip(sub, self._safe(sub)):
                ok = o is not None and len(o[0]) > 0
                v = (o[0].astype(np.float64), o[1].astype(np.float64)) if ok else None
                self.pcache[k] = v
                for j in need[k]:
                    self.cache[j] = v
                self.n_pred += 1
                self.n_fail += int(o is None)
            if self.n_pred >= FAILFAST_N and self.n_fail == self.n_pred:
                raise RuntimeError(f"первые {self.n_pred} предсказаний не удались; последняя ошибка: {self.last_err}")
        self.t_pred += time.time() - t0
        return True


# ---------------- вход из таблиц ----------------

def _list(v) -> list:
    if v is None:
        return []
    if isinstance(v, (list, tuple, np.ndarray)):
        return [float(x) for x in np.asarray(v, dtype=np.float64).ravel()]
    try:
        f = float(v)
    except (TypeError, ValueError):
        return []
    return [f] if math.isfinite(f) else []


def _str(v):
    return None if v is None or (isinstance(v, float) and not math.isfinite(v)) else str(v)


def items_from_queries(cands, queries, adducts=("[M+H]+",)) -> list[dict]:
    """Вход раннера из пар (molecule_id, cand_smiles) и спектров запросов в формате test.parquet / gl_queries
    (ms2_mzs, ms2_normalized_intensities, precursor_mz, adduct, ionization_mode, instrument_type, collision_energy_ev,
    collision_energy_orig, collision_energy_orig_units). Спектры — только аддуктов adducts (в пайплайне GLACIER
    работает на [M+H]+); m/z — как в таблице. Молекулы без таких спектров — без spectra (скоры null)."""
    q = queries[queries["adduct"].astype(str).str.strip().isin(adducts).to_numpy()]
    if "spectrum_id" in q.columns:
        q = q.sort_values(["molecule_id", "spectrum_id"], kind="stable")
    spec = {}
    for r in q.itertuples(index=False):
        spec.setdefault(str(r.molecule_id), []).append({
            "mz": _list(r.ms2_mzs), "it": _list(r.ms2_normalized_intensities), "prec": float(r.precursor_mz),
            "adduct": str(r.adduct).strip(), "mode": _str(getattr(r, "ionization_mode", "positive")),
            "instrument": _str(getattr(r, "instrument_type", None)), "ce_ev": _list(getattr(r, "collision_energy_ev", None)),
            "ce_orig": _str(getattr(r, "collision_energy_orig", None)),
            "ce_units": _str(getattr(r, "collision_energy_orig_units", None))})
    out = []
    for m, g in cands.groupby("molecule_id", sort=False):
        out.append({"mid": str(m), "cands": list(dict.fromkeys(g["cand_smiles"].tolist())),
                    "spectra": spec.get(str(m), [])})
    return out


def scores_frame(result: dict, cands) -> "pd.DataFrame":
    """out.json раннера → кадр пар cands с колонками gl (NaN — null) и status (ok / none / missing)."""
    import pandas as pd
    gl, st = [], []
    for m, s in zip(cands["molecule_id"].astype(str), cands["cand_smiles"]):
        d = result.get(m)
        if not isinstance(d, dict) or s not in d:
            gl.append(np.nan)
            st.append("missing")
            continue
        v = d[s]
        ok = v is not None and np.isfinite(float(v))
        gl.append(float(v) if ok else np.nan)
        st.append("ok" if ok else "none")
    return pd.DataFrame({"gl": gl, "status": st}, index=cands.index)


# ---------------- прогон ----------------

def run(mols: list, ckpt: str, out: str, device: str = "cuda", budget: float = 0.0, bs: int = 32,
        chunk_jobs: int = 3000, log=None, model=None) -> dict:
    """Скоры gl_ex_mean всех пар → out (json, пишется сразу и после каждого чанка) и out.meta.json; → meta."""
    log = log or Log()
    t_start = time.time()
    deadline = t_start + budget if budget > 0 else float("inf")
    meta = dict(model="glacier", runner="casmi.glft.runner", ckpt=ckpt, status="init", n_mols=0, n_mols_covered=0,
                n_mols_scored=0, n_cands=0, n_scored=0, errors=[])
    result = {str(m.get("mid")): {c: None for c in (m.get("cands") or [])} for m in mols}
    meta.update(n_mols=len(result), n_cands=sum(len(v) for v in result.values()))
    write_json(out, result)

    def done(status):
        meta.update(status=status, seconds=round(time.time() - t_start, 2), log_tail=log.lines[-40:])
        write_json(out, result)
        write_json(out + ".meta.json", meta)
        log("status", status, {k: meta[k] for k in ("n_mols", "n_mols_covered", "n_mols_scored", "n_cands",
                                                    "n_scored")})
        return meta

    try:
        import torch
        from casmi.glft import msp, spectra
        msp.load()
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            log("cuda недоступна -> cpu")
            device = "cpu"
        meta.update(device=str(device), torch=torch.__version__, numba=spectra.HAVE_NUMBA)
        from rdkit import rdBase
        meta["rdkit"] = rdBase.rdkitVersion
        m = model if model is not None else load_model(ckpt, device, log)
        pred = Predictor(m, device, bs, log)
        plans = {}
        for mol in mols:
            mid = str(mol.get("mid"))
            try:
                plans[mid] = molecule_plan(mol)
            except Exception as e:  # noqa: BLE001
                meta["errors"].append(f"{mid}: plan {repr(e)[:200]}")
                plans[mid] = []
        meta["n_mols_covered"] = sum(1 for p in plans.values() if p)
        chunk, chunk_jobs_set, n_bad = [], set(), 0

        def flush() -> bool:
            nonlocal chunk, chunk_jobs_set
            if not chunk:
                return True
            t0 = time.time()
            finished = pred.predict(chunk_jobs_set, deadline)
            if finished:
                for mid, cands in chunk:
                    try:
                        sc = score_molecule(plans[mid], cands, pred.cache)
                        result[mid].update(sc)
                        meta["n_mols_scored"] += 1
                        meta["n_scored"] += sum(v is not None for v in sc.values())
                    except Exception as e:  # noqa: BLE001
                        meta["errors"].append(f"{mid}: score {repr(e)[:200]}")
                write_json(out, result)
                log(f"чанк: {len(chunk)} молекул, {len(chunk_jobs_set)} заданий, {time.time() - t0:.1f} с "
                    f"({meta['n_mols_scored']}/{meta['n_mols_covered']})")
            chunk, chunk_jobs_set = [], set()
            return finished

        stopped = False
        for mol in mols:
            mid = str(mol.get("mid"))
            if not plans.get(mid):
                continue
            cands = []
            for c in dict.fromkeys(mol.get("cands") or []):
                ok = canon(c)[0] is not None
                if not ok:
                    n_bad += 1
                    if n_bad <= 5:
                        meta["errors"].append(f"SMILES отклонён ({canon(c)[2]}): {str(c)[:100]}")
                else:
                    cands.append(c)
            if not cands:
                continue
            chunk.append((mid, cands))
            chunk_jobs_set |= molecule_jobs(plans[mid], cands)
            if len(chunk_jobs_set) >= chunk_jobs and not flush():
                stopped = True
                break
        if not stopped and not flush():
            stopped = True
        meta["jit"] = dict(spectra._JIT)          # ядра: ok — numba, py — откат на python
        meta.update(n_pred=pred.n_pred, n_pred_fail=pred.n_fail, n_feat_fail=pred.n_feat_fail,
                    t_pred=round(pred.t_pred, 2), n_bad_smiles=n_bad,
                    pred_per_s=round(pred.n_pred / max(pred.t_pred, 1e-9), 2), bs_final=pred.bs)
        if str(device).startswith("cuda"):
            meta["max_mem_gb"] = round(torch.cuda.max_memory_allocated() / 2 ** 30, 2)
        return done("budget" if stopped else "ok")
    except BaseException as e:  # noqa: BLE001 — не ронять вызывающий кернел
        meta["errors"].append(traceback.format_exc()[-3000:])
        log("ERROR", repr(e)[:300])
        return done("error")


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("--ckpt", required=True, help="{hyper_parameters, state_dict} или PL-чекпойнт ms-pred")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--budget", type=float, default=0.0, help="бюджет времени, с (0 — без него)")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--chunk-jobs", type=int, default=3000)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--site", default=None, help="каталог с пакетами впереди sys.path (например, RDKit 2025.03)")
    ap.add_argument("--nondeterministic", dest="deterministic", action="store_false")
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    a = parse(argv)
    if a.site:
        sys.path.insert(0, a.site)
    if a.deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    log = Log(a.quiet)
    try:
        mols = json.load(open(a.inp))
    except Exception as e:  # noqa: BLE001
        write_json(a.out, {})
        write_json(a.out + ".meta.json", {"status": "bad_input", "errors": [repr(e)[:500]]})
        return 0
    import torch
    if a.threads > 0:
        torch.set_num_threads(a.threads)
    if a.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
    run(mols, a.ckpt, a.out, a.device, a.budget, a.bs, a.chunk_jobs, log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
