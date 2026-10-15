# Перенесено из casmi/traindata.py ahmedberatozer (MIT, Copyright (c) 2026 Ahmed Berat Özer; см. LICENSE-MIT-ahmedberatozer.txt;
# источник: ahmedberatozer/casmi26-v3-models code/casmi/traindata.py, sha256 cecb329d…bc).
# Изменения (наши):
#  - рабочая папка — параметр workdir (было зашито 'work'); массивы пиков открываются через mmap (два процесса обучения
#    на одной машине делят page cache);
#  - split.parquet — наши фолды IK14: {sid, fold: int} (casmi.fpnet.fold_of(ключ метрики), 0..3), holdout_folds — номера
#    фолдов; exclude_sids — дополнительное исключение структур; проверка sid == номер строки train_structs;
#  - sample_ids: выбор с возвратом, если популяция меньше запроса (крошечные синтетические тесты);
#  - batch_np — CPU-часть batch (для потока предвыборки), batch собирается из неё как раньше;
#  - window_mrr: autocast по устройству (fp16 на T4, bf16 на Ampere+, без autocast на CPU) вместо жёсткого bf16 на cuda;
#  - защита от sid < 0 (спектр, чьего inchikey14 нет в train_structs): такие спектры не идут ни в обучение, ни в контроль
#    (раньше индекс -1 молча давал последнюю структуру);
#  - коды ключа и формулы строк пула (pkid, pform): дубли ключа истинной структуры не попадают в негативы (batch_np) и
#    в соперники при оценке; window_ranks — наш вариант window_mrr: ранги в окне и внутри формулы за один проход;
#  - excl — маска структур exclude_sids (не берутся и в контрольную выборку).
# item, peers, negatives и логика окна ±10 ppm — дословно.
"""Training data access shared by the fingerprint model and the cross-encoder."""
import os, sys, time, math
import numpy as np, pandas as pd, torch, torch.nn.functional as F
from . import fpnet, chem
from .spectra import merge_spectra

ELEMS = ['C', 'H', 'N', 'O', 'P', 'S', 'F', 'Cl', 'Br', 'I']


class Data:
    def __init__(self, device, K=63, ppm=10.0, seed=0, holdout_folds=(), workdir='work', exclude_sids=None, mmap=True):
        self.device = device; self.K = K; self.ppm = ppm
        self.rng = np.random.default_rng(seed)
        mm = 'r' if mmap else None
        self.off = np.load(f'{workdir}/spec_off.npy')
        self.mz = np.load(f'{workdir}/spec_mz.npy', mmap_mode=mm); self.it = np.load(f'{workdir}/spec_it.npy', mmap_mode=mm)
        meta = pd.read_parquet(f'{workdir}/spec_meta.parquet', columns=['sid', 'adduct_ix', 'mode', 'precursor_mz',
                                                                          'ce_mean', 'ce_n', 'lib'])
        self.sid = meta.sid.values.astype(np.int64); self.adduct = meta.adduct_ix.values.astype(np.int64)
        self.mode = meta['mode'].values.astype(np.int64); self.prec = meta.precursor_mz.values.astype(np.float64)
        self.ce = meta.ce_mean.values.astype(np.float64); self.ce_n = meta.ce_n.values.astype(np.int64)
        self.lib = meta.lib.values.astype(np.int64)
        split = pd.read_parquet(f'{workdir}/split.parquet')
        st = pd.read_parquet(f'{workdir}/train_structs.parquet', columns=['sid', 'key'])
        assert (st.sid.values == np.arange(len(st))).all(), 'train_structs.sid must equal the row number'
        pool = pd.read_parquet(f'{workdir}/pool_meta.parquet', columns=['key', 'mass', 'formula'])
        k2p = dict(zip(pool.key.values, np.arange(len(pool))))
        # (наше) коды ключа и формулы строк пула: дубли ключа — одна группа; формула — для MRR внутри формулы
        self.pkid = pd.factorize(pool.key.astype(str).values)[0].astype(np.int64)
        self.pform = pd.factorize(pool.formula.astype(str).values)[0].astype(np.int64)
        self.n_dup_keys = int(len(pool) - (self.pkid.max() + 1 if len(pool) else 0))
        self.sid2pid = np.array([k2p.get(k, -1) for k in st.key.values], dtype=np.int64)
        self.pmass = pool.mass.values.astype(np.float64)
        assert np.all(np.diff(self.pmass) >= 0), 'pool not mass-sorted'
        pfp = np.load(f'{workdir}/pool_fp.npy')
        self.nbits = int(np.load(f'{workdir}/fp_bits.npy').shape[0])
        self.PFP = torch.from_numpy(pfp).to(device)          # packed uint8 on GPU
        # element targets per pool entry
        el = np.zeros((len(pool), len(ELEMS)), np.float32)
        for i, f in enumerate(pool.formula.values):
            c = chem.parse_formula(f)
            if c:
                for j, e in enumerate(ELEMS):
                    el[i, j] = c.get(e, 0)
        self.elem = torch.from_numpy(np.log1p(el)).to(device)
        fold = np.full(len(st), -1, np.int64)
        fold[split.sid.values] = split.fold.values
        self.fold = fold
        is_hold = np.isin(fold, np.asarray(list(holdout_folds), np.int64))
        self.excl = np.zeros(len(st), bool)
        if exclude_sids is not None and len(exclude_sids):
            self.excl[np.asarray(exclude_sids, np.int64)] = True
            is_hold |= self.excl
        self.is_hold = is_hold
        # (наше) sid < 0 — спектр без структуры в train_structs: индекс -1 дал бы последнюю структуру
        self.valid = self.sid >= 0
        s0 = np.where(self.valid, self.sid, 0)
        ok = self.valid & (~is_hold[s0]) & (self.sid2pid[s0] >= 0)
        self.tr = np.where(ok)[0]
        # structure groups (sid, mode) -> spectra, for merge augmentation and structure-uniform sampling
        key = self.sid * 2 + (self.mode > 0)
        order = np.argsort(key, kind='mergesort'); ks = key[order]
        bounds = np.flatnonzero(np.diff(ks)) + 1
        starts = np.concatenate([[0], bounds]); ends = np.concatenate([bounds, [len(ks)]])
        self.grp_order = order; self.grp_start = {}; self.grp_end = {}
        gk = ks[starts]
        self.gk = gk; self.gs = starts; self.ge = ends
        self.key2g = dict(zip(gk.tolist(), range(len(gk))))
        tr_groups = np.unique(key[self.tr])
        self.tr_groups = np.array([self.key2g[k] for k in tr_groups])
        print(f'[Data] train spectra {len(self.tr):,} groups {len(self.tr_groups):,} pool {len(self.pmass):,} nbits {self.nbits}', flush=True)

    def peers(self, i, kmax=4):
        k = self.sid[i] * 2 + (self.mode[i] > 0)
        g = self.key2g[k]
        members = self.grp_order[self.gs[g]:self.ge[g]]
        if len(members) <= 1:
            return [i]
        n = int(self.rng.integers(2, min(kmax, len(members)) + 1))
        pick = self.rng.choice(members, size=min(n, len(members)), replace=False)
        if i not in pick:
            pick[0] = i
        return list(pick)

    def item(self, i, merge_p=0.0, aug=False):
        idxs = [i]
        if merge_p > 0 and self.rng.random() < merge_p:
            idxs = self.peers(i)
        if len(idxs) == 1:
            mz = self.mz[self.off[i]:self.off[i + 1]].astype(np.float64); it = self.it[self.off[i]:self.off[i + 1]].astype(np.float64)
            ce = self.ce[i]; ce_known = 0.0 if np.isnan(ce) else 1.0
            n_merged = max(1, self.ce_n[i])
        else:
            mz, it = merge_spectra([(self.mz[self.off[j]:self.off[j + 1]], self.it[self.off[j]:self.off[j + 1]]) for j in idxs])
            ces = self.ce[idxs]; ces = ces[~np.isnan(ces)]
            ce = float(ces.mean()) if len(ces) else np.nan; ce_known = 1.0 if len(ces) else 0.0
            n_merged = int(sum(max(1, self.ce_n[j]) for j in idxs))
        prec = float(self.prec[i])
        if aug:
            # peak dropout, intensity jitter, ppm jitter
            if len(mz) > 4:
                keep = self.rng.random(len(mz)) > self.rng.uniform(0.0, 0.3)
                if keep.sum() >= 3:
                    mz, it = mz[keep], it[keep]
            it = it * np.exp(self.rng.normal(0.0, 0.3, size=len(it)))
            mz = mz * (1.0 + self.rng.normal(0.0, 4e-6, size=len(mz)))
            if not np.isnan(ce) and self.rng.random() < 0.1:
                ce_known = 0.0
        pm, pi = fpnet.prep_peaks(mz, it, prec)
        return dict(mz=pm, it=pi, prec=prec, adduct_ix=int(self.adduct[i]), ce=0.0 if np.isnan(ce) else float(ce),
                    ce_known=ce_known, n_merged=min(n_merged, 8), mode=float(self.mode[i]))

    def sample_ids(self, B):
        h = B // 2
        a = self.rng.choice(self.tr, size=h, replace=len(self.tr) < h)
        gs = self.rng.choice(self.tr_groups, size=B - h, replace=len(self.tr_groups) < B - h)
        b = np.array([self.rng.choice(self.grp_order[self.gs[g]:self.ge[g]]) for g in gs])
        return np.concatenate([a, b])

    def negatives(self, pos):
        m = self.pmass[pos]; tol = m * self.ppm * 1e-6
        lo = np.searchsorted(self.pmass, m - tol, 'left'); hi = np.searchsorted(self.pmass, m + tol, 'right')
        out = np.empty((len(pos), self.K), np.int64)
        for r in range(len(pos)):
            n = hi[r] - lo[r]
            if n <= 1:
                out[r] = self.rng.integers(0, len(self.pmass), self.K)
            else:
                c = self.rng.integers(lo[r], hi[r], self.K)
                bad = c == pos[r]
                c[bad] = np.where(c[bad] + 1 < hi[r], c[bad] + 1, lo[r])
                if n < 8:   # tiny windows: mix in random decoys so the softmax is not trivial
                    k = self.K // 2
                    c[k:] = self.rng.integers(0, len(self.pmass), self.K - k)
                    c[k:][c[k:] == pos[r]] = (pos[r] + 1) % len(self.pmass)
                out[r] = c
        return out

    def batch_np(self, ids, merge_p, aug):
        """CPU part of batch(): (items, pos (B,), cand (B, 1+K) with the true pool row first)."""
        items = [self.item(int(i), merge_p, aug) for i in ids]
        pos = self.sid2pid[self.sid[ids]]
        negs = self.negatives(pos)
        if self.n_dup_keys:
            negs = self.drop_same_key(pos, negs)
        return items, pos, np.concatenate([pos[:, None], negs], 1)

    def drop_same_key(self, pos, negs, tries=8):
        """(наше) Негатив с ключом истинной структуры (дубль ключа в пуле) -> случайная строка пула другого ключа."""
        for _ in range(tries):
            bad = self.pkid[negs] == self.pkid[pos][:, None]
            if not bad.any():
                break
            negs[bad] = self.rng.integers(0, len(self.pmass), int(bad.sum()))
        return negs

    def batch(self, ids, merge_p, aug):
        items, pos, cand = self.batch_np(ids, merge_p, aug)
        inp = fpnet.collate(items, self.device)
        cand = torch.as_tensor(cand, device=self.device)
        return inp, torch.as_tensor(pos, device=self.device), cand


def window_mrr(model, D, spec_ids, device, merged=False, bs=128, K=25):
    """MRR@K of the true structure inside its +-10ppm pool window, scored by f.z."""
    model.eval()
    rr = []
    with torch.no_grad():
        if merged:
            # group by (sid, mode): merge all spectra of the group
            groups = {}
            for i in spec_ids:
                groups.setdefault((D.sid[i], D.mode[i]), []).append(i)
            entries = list(groups.values())
        else:
            entries = [[i] for i in spec_ids]
        for s in range(0, len(entries), bs):
            chunk = entries[s:s + bs]
            items = []
            for idxs in chunk:
                i = idxs[0]
                if len(idxs) == 1:
                    mz = D.mz[D.off[i]:D.off[i + 1]]; it = D.it[D.off[i]:D.off[i + 1]]
                    ce = D.ce[i]; nm = max(1, D.ce_n[i])
                else:
                    mz, it = merge_spectra([(D.mz[D.off[j]:D.off[j + 1]], D.it[D.off[j]:D.off[j + 1]]) for j in idxs])
                    ces = D.ce[idxs]; ces = ces[~np.isnan(ces)]; ce = ces.mean() if len(ces) else np.nan
                    nm = int(sum(max(1, D.ce_n[j]) for j in idxs))
                pm, pi = fpnet.prep_peaks(mz, it, D.prec[i])
                items.append(dict(mz=pm, it=pi, prec=float(D.prec[i]), adduct_ix=int(D.adduct[i]),
                                  ce=0.0 if np.isnan(ce) else float(ce), ce_known=0.0 if np.isnan(ce) else 1.0,
                                  n_merged=min(nm, 8), mode=float(D.mode[i])))
            inp = fpnet.collate(items, device)
            dev_type = torch.device(device).type
            with torch.autocast(dev_type, dtype=fpnet.autocast_dtype(dev_type), enabled=dev_type == 'cuda'):
                z = model(*inp)[0].float()
            for r, idxs in enumerate(chunk):
                pid = D.sid2pid[D.sid[idxs[0]]]
                m = D.pmass[pid]; tol = m * 10e-6
                lo = np.searchsorted(D.pmass, m - tol, 'left'); hi = np.searchsorted(D.pmass, m + tol, 'right')
                cand = torch.arange(lo, hi, device=device)
                fp = fpnet.unpack_gpu(D.PFP[cand], D.nbits)
                sc = fp @ z[r]
                rank = int((sc > sc[pid - lo]).sum().item()) + 1
                rr.append(1.0 / rank if rank <= K else 0.0)
    model.train()
    return float(np.mean(rr)), len(rr)


def _eval_items(D, chunk):
    """Входы сети для записей оценки (как в window_mrr): одиночный спектр или объединение спектров записи."""
    items = []
    for idxs in chunk:
        i = idxs[0]
        if len(idxs) == 1:
            mz = D.mz[D.off[i]:D.off[i + 1]]; it = D.it[D.off[i]:D.off[i + 1]]
            ce = D.ce[i]; nm = max(1, D.ce_n[i])
        else:
            mz, it = merge_spectra([(D.mz[D.off[j]:D.off[j + 1]], D.it[D.off[j]:D.off[j + 1]]) for j in idxs])
            ces = D.ce[idxs]; ces = ces[~np.isnan(ces)]; ce = ces.mean() if len(ces) else np.nan
            nm = int(sum(max(1, D.ce_n[j]) for j in idxs))
        pm, pi = fpnet.prep_peaks(mz, it, D.prec[i])
        items.append(dict(mz=pm, it=pi, prec=float(D.prec[i]), adduct_ix=int(D.adduct[i]),
                          ce=0.0 if np.isnan(ce) else float(ce), ce_known=0.0 if np.isnan(ce) else 1.0,
                          n_merged=min(nm, 8), mode=float(D.mode[i])))
    return items


def window_ranks(model, D, spec_ids, device, merged=False, bs=128):
    """(наше) Ранги истинной структуры по f.z за один проход: в окне ±ppm пула и внутри её формулы (строки пула той же
    формулы; у одной формулы одна масса, так что все они в окне). Дубли ключа истинной (другие строки пула с тем же
    ключом) не соперничают. Записи — одиночные спектры или (merged) объединения по (структура, полярность), как в
    window_mrr. -> (первый спектр записи, ранг в окне, ранг в формуле), ранги с 1."""
    model.eval()
    spec_ids = np.asarray(spec_ids, np.int64)
    if merged:
        groups = {}
        for i in spec_ids:
            groups.setdefault((D.sid[i], D.mode[i]), []).append(int(i))
        entries = list(groups.values())
    else:
        entries = [[int(i)] for i in spec_ids]
    dev_type = torch.device(device).type
    first, rw, rf = [], [], []
    with torch.no_grad():
        for s in range(0, len(entries), bs):
            chunk = entries[s:s + bs]
            inp = fpnet.collate(_eval_items(D, chunk), device)
            with torch.autocast(dev_type, dtype=fpnet.autocast_dtype(dev_type), enabled=dev_type == 'cuda'):
                z = model(*inp)[0].float()
            for r, idxs in enumerate(chunk):
                pid = int(D.sid2pid[D.sid[idxs[0]]])
                m = D.pmass[pid]; tol = m * D.ppm * 1e-6
                lo = int(np.searchsorted(D.pmass, m - tol, 'left')); hi = int(np.searchsorted(D.pmass, m + tol, 'right'))
                sc = fpnet.unpack_gpu(D.PFP[lo:hi], D.nbits) @ z[r]
                other = D.pkid[lo:hi] != D.pkid[pid]
                same_f = other & (D.pform[lo:hi] == D.pform[pid])
                gt = (sc > sc[pid - lo]).cpu().numpy()
                first.append(idxs[0]); rw.append(int(gt[other].sum()) + 1); rf.append(int(gt[same_f].sum()) + 1)
    model.train()
    return np.asarray(first, np.int64), np.asarray(rw, np.int64), np.asarray(rf, np.int64)


def mrr_at(ranks, K=25) -> float:
    """MRR@K по рангам (1 — первый); пусто -> 0."""
    ranks = np.asarray(ranks)
    return float(np.where(ranks <= K, 1.0 / np.maximum(ranks, 1), 0.0).mean()) if len(ranks) else 0.0


