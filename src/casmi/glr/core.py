"""Ядро раннера GLACIER (docs/glr-spec.md §2.9–2.13): SMILES кандидатов, план молекулы и задания, скор gl_ex_mean,
пакетное предсказание (Predictor) и цикл чанков (score_all).

Уровень модуля — только stdlib, numpy и свои модули без torch (.conds, .peaks, .kernels): ядро импортирует фасад
gl_runner.py в процессе ноутбука (§1.9). RDKit, torch и вендор ms-pred подключаются внутри smiles_ok, Featurizer и
Predictor — к этому моменту setup_env уже поставил site и вендор.

_CANON — общий для процесса словарь SMILES → (canonical | None, heavy, reason): его пишет smiles_ok, читает Predictor
(сам он SMILES не канонизирует), а драйвер N1 читает и пишет его напрямую через атрибут фасада. Поэтому это один объект,
который api и фасад переэкспортируют, а не копируют.
"""
from __future__ import annotations

import math
import time
from collections import OrderedDict

import numpy as np

from .conds import SUM_CE, ce_bucket, instr_token, is_covered, spectrum_ce
from .kernels import entropy_sim, prep_query
from .peaks import ENTW, FLOOR, POST_K, POWER, PPM, TOL, TOPK, merge, post, prep_spectrum

MAX_ATOMS = 100              # канонизация: больше атомов после RemoveHs → отказ «размер»
REASON_CHARS = 200           # причина отказа из текста исключения
ATOM_BUDGET = 1600           # размер батча: ⌊1600·bs / L²⌋ ключей, L — максимум тяжёлых атомов в окне bs
FAIL_FAST_MIN = 64           # fail-fast: после ≥ 64 предсказаний, если все неудачны
OOM_MIN_KEYS = 4             # OOM: bs уменьшается, только если в упавшем батче больше 4 ключей, и не ниже 4
SPLIT_PARTS = 4              # упавший батч делится на части по ⌊n/4⌋ ключей
FEAT_CACHE = 512             # кэш признаков по (canonical, adduct); на результат не влияет
GUARD_REJECTS = 50           # страж SMILES: ≥ 50 отказов и ни одного принятого → ошибка прогона
LOGGED_REJECTS = 5           # в errors — только первые пять отказов
LOGGED_FEAT_FAILS = 5        # в лог — только первые пять сбоев фичеризации

_CANON: dict = {}            # SMILES → (canonical | None, heavy: int, reason: str); общий объект процесса
_VALID_ATOMS = None          # атомные номера вендора (ms_pred.common.chem_utils.VALID_ATOM_NUM), при первом вызове


# ------------------------------------------------------------------------------------------------------ SMILES ----
def _chem():
    from rdkit import Chem
    return Chem


def _valid_atoms():
    global _VALID_ATOMS
    if _VALID_ATOMS is None:
        from ms_pred.common.chem_utils import VALID_ATOM_NUM
        _VALID_ATOMS = frozenset(int(x) for x in VALID_ATOM_NUM)
    return _VALID_ATOMS


def canon(smi):
    """Каноническая SMILES (MolToSmiles по умолчанию после RemoveHs) или None — отказ (§2.11): не разбирается; есть атом
    вне VALID_ATOM_NUM вендора; больше 100 атомов после RemoveHs; любое исключение RDKit на этих шагах.

    RDKit и таблица элементов вендора берутся до перехвата: если они не импортируются, исключение уходит в smiles_ok,
    и причина отказа — «исключение», а не «элемент» (как у эталона)."""
    Chem = _chem()
    valid = _valid_atoms()
    try:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        if any(a.GetAtomicNum() not in valid for a in mol.GetAtoms()):
            return None
        mol = Chem.RemoveHs(mol)
        if mol.GetNumAtoms() > MAX_ATOMS:
            return None
        return Chem.MolToSmiles(mol)
    except Exception:
        return None


def _reject_reason(smi):
    """Категория отказа канонизации, определяемая заново по первой сработавшей: разбор → размер → элемент (§2.11)."""
    Chem = _chem()
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return 'parse: RDKit cannot parse the SMILES'
    if Chem.RemoveHs(mol).GetNumAtoms() > MAX_ATOMS:
        return f'size: more than {MAX_ATOMS} atoms'
    return 'element: atom outside the GLACIER element set'


def _canon_record(smi):
    """Запись _CANON для SMILES, которого там ещё нет (§2.11, таблица smiles_ok)."""
    from rdkit import RDLogger
    RDLogger.DisableLog('rdApp.*')            # побочный эффект на весь процесс, как у эталона
    if not isinstance(smi, str) or not smi:
        return None, 0, 'empty: not a non-empty string'
    c = canon(smi)
    if c is None:
        return None, 0, _reject_reason(smi)
    mol = _chem().MolFromSmiles(c)
    if mol is None or mol.GetNumAtoms() == 0:
        return None, 0, 'reparse: canonical SMILES does not parse back'
    return c, int(mol.GetNumHeavyAtoms()), ''


def smiles_ok(smi):
    """Принят ли SMILES кандидата → (ok, reason); запись — в _CANON (один раз на SMILES за процесс). Повторный вызов
    отвечает из _CANON: ok — есть ли каноническая форма, reason — сохранённая причина (пусто у принятых)."""
    if smi in _CANON:
        rec = _CANON[smi]
        return rec[0] is not None, rec[2]
    try:
        rec = _canon_record(smi)
    except Exception as e:
        rec = (None, 0, f'exception: {e!r}'[:REASON_CHARS])
    _CANON[smi] = rec
    return rec[0] is not None, rec[2]


# ------------------------------------------------------------------------------------------- план, задания, скор ----
def molecule_plan(spectra):
    """Покрытые спектры молекулы по порядку → записи (qm, qp, adduct, instr, bucket) (§2.9). Запрос считается первым,
    затем токен прибора и корзина CE. Исключение на любом спектре — исключение плана целиком (вызывающий пишет его в
    errors и оставляет план пустым)."""
    plan = []
    for sp in spectra or []:
        if not is_covered(sp):
            continue
        qm, qp = prep_spectrum(sp)
        plan.append((qm, qp, sp['adduct'], instr_token(sp), ce_bucket(spectrum_ce(sp))))
    return plan


def _bucket_ces(b):
    """Энергии заданий одной записи плана: конечная корзина — она сама, NaN — три корзины SUM_CE."""
    return (b,) if math.isfinite(b) else SUM_CE


def molecule_jobs(plan, cands):
    """Множество заданий (smiles, adduct, instr, ce) записей плана для кандидатов cands (исходные строки) (§2.9)."""
    jobs = set()
    for entry in plan:
        _, _, adduct, instr, b = entry
        ces = _bucket_ces(b)
        for c in cands:
            jobs.update((c, adduct, instr, ce) for ce in ces)
    return jobs


def _summed(cache, c, adduct, instr):
    """Объединённое предсказание корзин SUM_CE: merge(p20, p40, p60), если все три есть, иначе None (§2.10)."""
    parts = [cache.get((c, adduct, instr, ce)) for ce in SUM_CE]
    if any(p is None for p in parts):
        return None
    return merge(parts)


def _entry_prediction(cache, merged, c, adduct, instr, b):
    """Предсказание кандидата c для записи плана: конечная корзина b — cache[(c, adduct, instr, b)]; NaN — объединённое
    по SUM_CE, которое считается один раз за вызов score_molecule (merged — его память по (c, adduct, instr))."""
    if math.isfinite(b):
        return cache.get((c, adduct, instr, b))
    tag = (c, adduct, instr)
    if tag not in merged:
        merged[tag] = _summed(cache, c, adduct, instr)
    return merged[tag]


def _plan_sims(plan, c, cache, merged):
    """Конечные сходства кандидата c по записям плана, в порядке плана; записи без предсказания пропускаются."""
    found = []
    for qm, qp, adduct, instr, b in plan:
        hit = _entry_prediction(cache, merged, c, adduct, instr, b)
        if hit is None:
            continue
        pm, pp = prep_query(hit[0], hit[1], FLOOR, TOPK, POWER, ENTW)
        sim = float(entropy_sim(qm, qp, pm, pp, TOL, PPM))
        if math.isfinite(sim):
            found.append(sim)
    return found


def score_molecule(plan, cands, cache):
    """gl_ex_mean кандидатов → {c: float | None} в порядке cands (§2.10).

    Сходство записи плана — entropy_sim запроса и prep_query предсказания кандидата (_entry_prediction); скор — np.mean
    конечных сходств в порядке плана (при n ≥ 8 numpy суммирует попарно), без сходств — None, а не NaN."""
    merged = {}
    result = {}
    for c in cands:
        sims = _plan_sims(plan, c, cache, merged)
        result[c] = float(np.mean(sims)) if sims else None
    return result


# ------------------------------------------------------------------------------------------------- Featurizer ----
class Featurizer:
    """Элемент батча модели для канонического ключа (canonical, adduct, instr, ce) (§3.7): featurize_tree вендора на
    канонической строке (кэш по (canonical, adduct): от CE в признаках зависит только collision_energy, а она
    перезаписывается корзиной ключа), плюс name / adduct / precursor / instrument, как у IntenPredDataset."""

    def __init__(self, model, cache_size=FEAT_CACHE):
        from ms_pred import common
        from ms_pred.glacier.dataset import TreeProcessor
        self.common = common
        self.tp = TreeProcessor(pe_embed_k=model.pe_embed_k, root_encode='graphormer',
                                embed_elem_group=model.embed_elem_group, multi_hop_max_dist=model.multi_hop_max_dist)
        self.cache_size = cache_size
        self._feats = OrderedDict()

    def _features(self, canonical, adduct, ce):
        """Признаки featurize_tree по (canonical, adduct) с LRU-кэшем на cache_size пар."""
        pair = (canonical, adduct)
        hit = self._feats.get(pair)
        if hit is None:
            hit = self.tp.featurize_tree(dict(root_canonical_smiles=canonical, adduct=adduct, collision_energy=ce),
                                         include_inten_targs=False, include_frag_targs=False)
            self._feats[pair] = hit
            while len(self._feats) > self.cache_size:
                self._feats.popitem(last=False)
        else:
            self._feats.move_to_end(pair)
        return hit

    def instrument_index(self, instr):
        """Индекс токена в instrument2onehot_pos (после выравнивания таблиц); нет — индекс Orbitrap; нет и его — 0."""
        tab = self.common.instrument2onehot_pos
        return tab[instr] if instr in tab else tab.get('Orbitrap', 0)

    def __call__(self, key):
        canonical, adduct, instr, ce = key
        feat = self._features(canonical, adduct, ce)
        item = {'name': '', 'adduct': self.common.ion2onehot_pos[adduct], 'precursor': 0.0,
                'instrument': self.instrument_index(instr)}
        item.update(feat)                     # поверхностная копия: кэш признаков не меняется
        item['collision_energy'] = float(ce)
        return item


# -------------------------------------------------------------------------------------------------- Predictor ----
def batch_size(bs, heavy_max):
    """Размер батча по бюджету атомов: max(1, min(bs, ⌊1600·bs / max(1, L²)⌋)) (§2.12, таблица §5.5)."""
    return max(1, min(bs, (ATOM_BUDGET * bs) // max(1, heavy_max * heavy_max)))


class Predictor:
    """Пакетные предсказания GLACIER для заданий (smiles, adduct, instr, ce) (§2.12).

    cache — задание → (mz float64, it float64) или None; by_key — то же по каноническому ключу (canonical, adduct,
    instr, ce): задания с одинаковым ключом предсказываются один раз за прогон, оба кэша живут между вызовами predict
    (между чанками). bs — текущий максимальный батч (OOM уменьшает его до конца прогона). Счётчики: n_pred — ключи,
    прошедшие через модель; n_fail — из них без выхода (сбой фичеризации или батча); n_feat_fail — сбои фичеризации,
    каждая попытка (в том числе после дробления батча); t_pred — секунды цикла батчей predict (от первой проверки
    дедлайна до конца; распределение заданий по ключам и сортировка ключей не входят). В лог — строка на каждый сбой
    батча (число ключей, repr исключения) и на первые LOGGED_FEAT_FAILS сбоев фичеризации.
    """

    def __init__(self, model, dev, bs, log):
        self.model, self.dev, self.bs, self.log = model, dev, bs, log
        self.cache = {}
        self.by_key = {}
        self.n_pred = self.n_fail = self.n_feat_fail = 0
        self.t_pred = 0.0
        self.featurize = Featurizer(model)
        self._on_cpu = str(dev).split(':')[0] == 'cpu'

    # ---- задания → канонические ключи ----
    def _assign(self, jobs):
        """Новые задания (по возрастанию как кортежи) → {ключ: [задания]}; задания без канонической формы и с уже
        предсказанным ключом получают ответ сразу."""
        groups = {}
        for job in sorted(j for j in jobs if j not in self.cache):
            canonical = _CANON.get(job[0], (None,))[0]
            if canonical is None:
                self.cache[job] = None
                continue
            key = (canonical, job[1], job[2], float(job[3]))
            if key in self.by_key:
                self.cache[job] = self.by_key[key]
                continue
            groups.setdefault(key, []).append(job)
        return groups

    def predict(self, jobs, deadline):
        """Предсказать задания jobs, которых ещё нет в cache → True; False — дедлайн (time.time()) прошёл перед
        очередным батчем (сделанное остаётся в кэшах). Fail-fast — исключение (§2.12)."""
        groups = self._assign(jobs)
        if not groups:
            return True
        heavy = {k: _CANON[js[0][0]][1] for k, js in groups.items()}
        keys = sorted(groups, key=lambda k: (heavy[k],) + k)
        t0 = time.time()
        try:
            i = 0
            while i < len(keys):
                if time.time() > deadline:
                    return False
                L = max(heavy[k] for k in keys[i:i + self.bs])
                part = keys[i:i + batch_size(self.bs, L)]
                outs = self._run(part)
                i += len(part)
                for k, o in zip(part, outs):
                    v = (o[0].astype(np.float64), o[1].astype(np.float64)) if o is not None and len(o[0]) else None
                    self.by_key[k] = v
                    for job in groups[k]:
                        self.cache[job] = v
                    self.n_pred += 1
                    self.n_fail += o is None
                if self.n_pred >= FAIL_FAST_MIN and self.n_fail == self.n_pred:
                    raise RuntimeError(f'GLACIER fail-fast: all {self.n_pred} predictions failed')
            return True
        finally:
            self.t_pred += time.time() - t0

    # ---- батч ----
    def _forward(self, keys):
        """Один проход модели: фичеризация по ключам (сбой → None в позиции), collate вендора, перенос на устройство,
        predict_inten_frag_batch, post каждого выхода. Исключение сборки или модели уходит в _run."""
        import torch
        from ms_pred.glacier.dataset import IntenDataset
        out = [None] * len(keys)
        items, pos = [], []
        for j, k in enumerate(keys):
            try:
                items.append(self.featurize(k))
                pos.append(j)
            except Exception as e:
                self.n_feat_fail += 1
                if self.n_feat_fail <= LOGGED_FEAT_FAILS:
                    self.log(f'featurization failed for {k}: {e!r}'[:500])
        if not items:
            return out
        batch = IntenDataset.collate_fn(items)
        for name, v in batch.items():
            if isinstance(v, torch.Tensor):
                batch[name] = v.to(self.dev, non_blocking=True)
        g = batch.get('graphormer_input')
        if g is not None:
            for name, v in g.items():
                if isinstance(v, torch.Tensor):
                    g[name] = v.to(self.dev, non_blocking=True)
        specs = self.model.predict_inten_frag_batch(batch)['spec']
        for j, s in zip(pos, specs):
            out[j] = post(s.to(torch.float32).cpu().numpy(), POST_K)
        return out

    def _run(self, keys):
        """Батч с откатом (§2.12): при исключении — empty_cache (не cpu), OOM уменьшает bs, батч из одного ключа →
        [None], иначе рекурсивно части по max(1, ⌊n/4⌋) ключей (бюджет атомов к частям не применяется)."""
        try:
            return self._forward(keys)
        except Exception as e:
            n = len(keys)
            self.log(f'batch of {n} keys failed: {e!r}'[:500])
            if not self._on_cpu:
                import torch
                torch.cuda.empty_cache()
            if 'out of memory' in str(e).lower() and n > OOM_MIN_KEYS:
                nb = max(OOM_MIN_KEYS, n // 2)
                if nb < self.bs:
                    self.bs = nb
                    self.log(f'OOM on a batch of {n} keys -> bs {nb}')
            if n == 1:
                return [None]
            step = max(1, n // SPLIT_PARTS)
            out = []
            for s in range(0, n, step):
                out.extend(self._run(keys[s:s + step]))
            return out


# ----------------------------------------------------------------------------------------------- цикл чанков ----
def build_plans(mols, errors):
    """Планы всех молекул во входном порядке → {str(mid): план}; повторный mid — план последнего вхождения. Исключение
    плана — пустой план и одна запись в errors (§2.9)."""
    plans = {}
    for m in mols:
        mid = str(m.get('mid'))
        try:
            plans[mid] = molecule_plan(m.get('spectra'))
        except Exception as e:
            plans[mid] = []
            errors.append(f'{mid}: plan failed: {e!r}'[:500])
    return plans


class _Chunk:
    """Накопитель чанка: записи (mid, план, принятые кандидаты) и объединение их заданий над исходными SMILES."""

    def __init__(self):
        self.mols, self.jobs = [], set()

    def add(self, mid, plan, cands):
        self.mols.append((mid, plan, cands))
        self.jobs |= molecule_jobs(plan, cands)

    def clear(self):
        self.mols, self.jobs = [], set()


def score_all(mols, plans, pred, out, meta, *, chunk_jobs, deadline, save=None, log=None, check=None):
    """Цикл чанков (§2.13) → (finished, n_bad_smiles). finished False — бюджет: predict вернул False.

    Молекулы — во входном порядке; молекула с пустым планом пропускается (её SMILES не проверяются). Кандидаты
    дедуплицируются по первому вхождению, каждый уникальный SMILES проверяется check (по умолчанию smiles_ok) один раз
    за прогон; первые пять отказов — в meta['errors']; страж: ≥ 50 отказов и все проверенные отклонены — исключение.
    Молекула без принятых кандидатов в чанк не попадает. Порог |J_chunk| ≥ chunk_jobs проверяется после добавления
    молекулы; flush: predict → (если завершился) score_molecule каждой молекулы чанка, слияние в out[mid], счётчики
    meta['n_mols_scored'] / meta['n_scored'], save(); чанк очищается в любом случае."""
    check = check or smiles_ok
    log = log or (lambda *a: None)
    errors = meta['errors']
    checked = {}                           # уникальный SMILES → принят ли (memo smiles_ok за прогон)
    n_bad = 0
    chunk = _Chunk()

    def flush():
        if not chunk.mols:
            return True
        t0 = time.time()
        finished = pred.predict(chunk.jobs, deadline)
        if finished:
            for mid, plan, cands in chunk.mols:
                try:
                    got = score_molecule(plan, cands, pred.cache)
                except Exception as e:
                    errors.append(f'{mid}: score failed: {e!r}'[:500])
                    continue
                n_ok = len(got) - list(got.values()).count(None)
                out[mid].update(got)
                meta['n_scored'] += n_ok
                meta['n_mols_scored'] += 1
            if save is not None:
                save()
            log(f'chunk: {len(chunk.mols)} mols {len(chunk.jobs)} jobs {time.time() - t0:.1f}s '
                f'({meta["n_mols_scored"]}/{meta.get("n_mols_covered", 0)} covered mols scored)')
        chunk.clear()
        return finished

    for m in mols:
        mid = str(m.get('mid'))
        plan = plans.get(mid) or []
        if not plan:
            continue
        accepted = []
        for c in dict.fromkeys(m.get('cands') or []):
            if c not in checked:
                ok, why = check(c)
                checked[c] = bool(ok)
                if not ok:
                    n_bad += 1
                    if n_bad <= LOGGED_REJECTS:
                        errors.append(f'smiles rejected ({why}): {str(c)[:100]}')
                    if n_bad >= GUARD_REJECTS and n_bad == len(checked):
                        raise RuntimeError(f'SMILES guard: all {n_bad} checked candidate SMILES rejected')
            if checked[c]:
                accepted.append(c)
        if not accepted:
            continue
        chunk.add(mid, plan, accepted)
        if len(chunk.jobs) >= chunk_jobs and not flush():
            return False, n_bad
    return flush(), n_bad
