"""e2_rows.py run with queries of enveda-np-examples only (c23, EXPERIMENTS §71): the rows a timsTOF NP query gives the E2 rankers.

Our rows -ob have no such query: these structures sit in the val split, which World.groups leaves out. Here the group is every
structure with a spectrum in enveda-np-examples, the query is drawn from those spectra, and the fold and val filters do not apply.
With --classes 2 all spectra of the group leave the library, as for a test molecule without a library match. Pseudotest keys stay out.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

try:
    from casmi import e2rows
except ImportError:          # запуск из клона без установленного пакета
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from casmi import e2rows

NPEX = "enveda-np-examples"


def groups(self, cfg, fp_fold, excl):
    S, P = self.S, self.P
    code = self.lib_code[NPEX]
    rows = np.flatnonzero((self.lib == code) & (self.L["row_p"] >= 0))
    npex_p = {int(p) for p in self.L["row_p"][rows]}
    k2i = P["k2i"]
    by_mk = {}
    for i, mk in enumerate(S["mk"].astype(str)):
        by_mk.setdefault(mk, []).append(i)
    out, n_excl = [], 0
    for mk in sorted(by_mk):
        keys = [str(S["keys"][i]) for i in by_mk[mk]]
        pt = [int(k2i[k]) for k in keys if k in k2i.index]
        if not npex_p.intersection(pt):
            continue
        if mk in excl:
            n_excl += 1
            continue
        out.append(dict(mk=mk, member_keys=keys, p_true=pt, np=True))
    return out, dict(npex_rows=int(len(rows)), npex_pool=len(npex_p), excl_keys=n_excl, shard=len(out))


def make_task(self, g, rng, cfg):
    rows_all = self.group_rows(g)
    if not len(rows_all):
        return None
    code = self.lib_code[NPEX]
    el = rows_all[self.eligible(rows_all, cfg)]
    el = el[self.lib[el] == code]
    if not len(el):
        return None
    q = rng.permutation(el)[:cfg.max_q_np].astype(np.int64)
    hide1 = rows_all[self.lib[rows_all] == code]
    n_rest1 = int(len(rows_all) - len(hide1))
    classes = [c for c in cfg.classes if not (c == 1 and n_rest1 == 0)]
    return dict(g, rows=q, mode="np", src_lib=int(code), hide={1: np.asarray(hide1, np.int64), 2: rows_all}, classes=classes,
                n_rows_all=int(len(rows_all)), n_rest1=n_rest1)


if __name__ == "__main__":
    e2rows.World.groups, e2rows.World.make_task = groups, make_task
    e2rows.main(sys.argv[1:])
