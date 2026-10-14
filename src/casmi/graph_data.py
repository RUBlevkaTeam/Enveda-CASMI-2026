"""Графы целей и декоев MSNet (кандидатный энкодер GNN) → датасет <user>/casmi-graph-data.

Молекулы: сначала T целей в порядке targets.npy / target_keys.parquet, затем декои в порядке строк decoy_fps.npy
(граф декоя j — номер T + j; decoy_idx.npy тот же, что в casmi-fpnet-data). Номера строк пула для декоев
build_fpnet_decoys.py не сохранял (только биты): они восстанавливаются по битам morgan2048_taut.npy — decoy_fps =
fps[used]; при нескольких строках с теми же битами берётся строка с массой цели (recover_decoy_rows).
SMILES строки пула — как при сборке фингерпринтов (build_fingerprints.py): COCONUT → train → PubChem-lit, первый
по ключу метрики. Граф — каноничного таутомера (casmi.molgraph.featurize).

Тяжёлое (канонизация таутомеров ~13 мс/мол, ~1.85 млн молекул) — на Kaggle CPU, шардами:
  python -m casmi.graph_data shard --static <casmi-static> --fpdata <casmi-fpnet-data> --shard 0 --n-shards 4 --out <dir>
  python -m casmi.graph_data merge --shards <dir1> <dir2> ... --fpdata <папка с decoy_idx.npy> --out <папка датасета>
Кернелы шардов (CPU): scripts/prepare_kaggle_msnet.py --graph-build 4.

Жёсткие декои (самые похожие по Танимото изомеры той же формулы — как списки кандидатов движков, а не случайные
изомеры): python -m casmi.graph_data hard ... --shard k --n-shards 4 (Kaggle CPU, --hard-build 4), затем
python -m casmi.graph_data merge-hard --shards <выводы> --out <папка датасета после merge> (дописывает графы новых
молекул, hard_idx.npy в номерах графов, hard_tan.npy, extra_fps.npy).
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import multiprocessing.connection
import time
from pathlib import Path

import numpy as np
import pandas as pd

from casmi import molgraph

ARRAYS = ["atom_off", "atoms", "bond_off", "bonds", "bfeat"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def _row_hash(w: np.ndarray, c: np.ndarray, chunk: int = 200_000) -> np.ndarray:
    out = np.empty(len(w), np.uint64)
    with np.errstate(over="ignore"):
        for i in range(0, len(w), chunk):
            out[i:i + chunk] = (np.asarray(w[i:i + chunk]) * c).sum(1, dtype=np.uint64)
    return out


def recover_decoy_rows(fps: np.ndarray, dfp: np.ndarray, mass: np.ndarray, tmass: np.ndarray) -> tuple[np.ndarray, dict]:
    """Строки пула с fps[row] == dfp[j]. fps uint64 [N, 32], dfp uint8 [n, 256], tmass — масса цели, ссылающейся
    на декой. Среди строк с одинаковыми битами — с массой цели (тот же состав), при равенстве — первая после
    предыдущего декоя (при сборке used возрастал), иначе первая. Порядок строк пула в casmi-static может не совпадать
    с тем, что был при сборке декоев, поэтому возрастание — только подсказка, а проверка — по массе."""
    W, D = fps, np.ascontiguousarray(dfp).view(np.uint64)
    c = np.random.default_rng(12345).integers(1, 2**63, W.shape[1], dtype=np.uint64) | np.uint64(1)
    hf, hd = _row_hash(W, c), _row_hash(D, c)
    order = np.argsort(hf, kind="stable")
    hs = hf[order]
    lo, hi = np.searchsorted(hs, hd, "left"), np.searchsorted(hs, hd, "right")
    assert (hi > lo).all(), f"нет строки пула для {(hi <= lo).sum()} декоев"
    used = order[lo].astype(np.int64)
    single = (hi - lo) == 1
    prev, amb, amb_mass = -1, 0, 0
    for j in np.flatnonzero(~single):
        cand = np.sort(order[lo[j]:hi[j]])
        cand = cand[(np.asarray(W[cand]) == D[j]).all(1)]
        ok = cand[np.abs(mass[cand] - tmass[j]) < 2e-3]
        pool = ok if len(ok) else cand
        prev = used[j - 1] if j > 0 else -1
        after = pool[pool > prev]
        used[j] = after[0] if len(after) else pool[0]
        amb += 1
        amb_mass += int(len(ok) > 0)
    assert all((np.asarray(W[used[i:i + 100_000]]) == D[i:i + 100_000]).all() for i in range(0, len(D), 100_000)), \
        "коллизия хеша: биты не совпали"
    mass_ok = np.abs(mass[used] - tmass) < 2e-3
    return used, {"ambiguous": amb, "ambiguous_mass_ok": amb_mass, "mass_ok": float(mass_ok.mean()),
                  "single_mass_ok": float(mass_ok[single].mean()), "monotone": float((np.diff(used) > 0).mean())}


def resolve(static: Path, fpdata: Path, ctx: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """→ таблица молекул (kind 0 — цель, 1 — декой; fp_row; metric_key; src_smiles) в порядке графов.
    ctx (dict) — заполняется пулом (keys, src, fps, trow, used) для жёстких декоев."""
    t0 = time.time()
    keys = pd.read_parquet(static / "fp_keys.parquet")
    parts = [pd.read_parquet(static / "coconut.parquet", columns=["metric_key", "smiles"]),
             pd.read_parquet(static / "structures.parquet", columns=["metric_key", "normalized_smiles"])
             .rename(columns={"normalized_smiles": "smiles"}),
             pd.read_parquet(static / "lit.parquet", columns=["metric_key", "smiles"])]
    smi = pd.concat(parts, ignore_index=True).drop_duplicates("metric_key").set_index("metric_key")["smiles"]
    src = smi.reindex(keys["metric_key"]).to_numpy()
    mass = keys["mass"].to_numpy(np.float64)
    row_of = pd.Series(np.arange(len(keys)), index=keys["metric_key"].to_numpy())
    tkeys = pd.read_parquet(fpdata / "target_keys.parquet")["metric_key"].to_numpy()
    trow = row_of.reindex(tkeys).to_numpy()
    assert not np.isnan(trow.astype(float)).any(), "цели без строки в fp_keys"
    trow = trow.astype(np.int64)
    fps = np.load(static / "morgan2048_taut.npy")
    targets = np.load(fpdata / "targets.npy")
    t_ok = (np.ascontiguousarray(fps[trow]).view(np.uint8) == targets).all(1)
    log(f"пул {len(keys)}, без SMILES {pd.isna(src).sum()}; целей {len(trow)}, биты совпали у {t_ok.mean():.4f} "
        f"({time.time() - t0:.0f}s)")
    didx = np.load(fpdata / "decoy_idx.npy")
    dfp = np.load(fpdata / "decoy_fps.npy")
    tref = np.full(len(dfp), -1, np.int64)
    ti, _ = np.nonzero(didx >= 0)
    tref[didx[didx >= 0]] = ti
    used, st = recover_decoy_rows(fps, dfp, mass, mass[trow[tref]])
    log(f"декоев {len(used)}, неоднозначных по битам {st['ambiguous']} (с массой цели {st['ambiguous_mass_ok']}), "
        f"масса = масса цели у {st['mass_ok']:.4f} (однозначных {st['single_mass_ok']:.4f}), "
        f"возрастают {st['monotone']:.4f} "
        f"({time.time() - t0:.0f}s)")
    rows = np.r_[trow, used]
    mols = pd.DataFrame({"kind": np.r_[np.zeros(len(trow), np.int8), np.ones(len(used), np.int8)],
                         "fp_row": rows.astype(np.int32), "metric_key": keys["metric_key"].to_numpy()[rows],
                         "src_smiles": src[rows]})
    info = {"targets": int(len(trow)), "decoys": int(len(used)), "target_bits_match": float(t_ok.mean()), **st}
    if ctx is not None:
        ctx.update(keys=keys, src=src, fps=fps, trow=trow, used=used)
    return mols, info


def _formula_chunk(smiles: list) -> list:
    from rdkit import Chem, RDLogger
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    RDLogger.DisableLog("rdApp.*")
    out = []
    for x in smiles:
        m = Chem.MolFromSmiles(x) if isinstance(x, str) else None
        out.append(CalcMolFormula(m) if m is not None else None)
    return out


def pool_formula_codes(static: Path, keys: pd.DataFrame, src: np.ndarray, jobs: int) -> np.ndarray:
    """Код канонической формулы (adducts.canonical_formula) для каждой строки пула; −1 — нет формулы.
    COCONUT/PubChem-lit — из их таблиц, структуры train (в casmi-static без формулы) — RDKit по SMILES."""
    from casmi.adducts import canonical_formula
    kk = keys["metric_key"].to_numpy()
    tab = pd.concat([pd.read_parquet(static / "coconut.parquet", columns=["metric_key", "formula"]),
                     pd.read_parquet(static / "lit.parquet", columns=["metric_key", "formula"])], ignore_index=True)
    f = tab.drop_duplicates("metric_key").set_index("metric_key")["formula"].reindex(kk).to_numpy(object)
    miss = np.flatnonzero(pd.isna(f))
    sm = src[miss].tolist()
    with mp.get_context("fork").Pool(jobs) as pool:
        got = pool.map(_formula_chunk, [sm[i:i + 5000] for i in range(0, len(sm), 5000)])
    f[miss] = [x for part in got for x in part]
    canon = {}
    for x in pd.unique(f[~pd.isna(f)]):
        try:
            canon[x] = canonical_formula(x)
        except Exception:  # noqa: BLE001 — неразборчивая формула: строка вне групп изомеров
            canon[x] = None
    code, _ = pd.factorize(pd.Series(f).map(canon).to_numpy(), sort=False)
    log(f"формулы: из таблиц {len(kk) - len(miss)}, RDKit {len(miss)}, без формулы {(code < 0).sum()}")
    return code


def hard_decoy_rows(fps: np.ndarray, code: np.ndarray, eligible: np.ndarray, trow: np.ndarray, groups: np.ndarray,
                    d: int = 31, block: int = 4096, log_every: int = 2000) -> tuple[np.ndarray, np.ndarray]:
    """Жёсткие декои: для цели t — d строк пула той же формулы (code) с наибольшим Танимото по битам Morgan,
    из eligible, без строк с битами, идентичными цели (и её самой). Только цели с кодом формулы из groups.
    → (строки [T, d] int64, −1 — нет; Танимото [T, d] float16)."""
    import torch
    T = len(trow)
    hard = np.full((T, d), -1, np.int64)
    tan = np.zeros((T, d), np.float16)
    bits8 = np.ascontiguousarray(fps).view(np.uint8)
    unpack = lambda r: torch.from_numpy(np.unpackbits(bits8[r], axis=1, bitorder="little")).float()  # noqa: E731
    order = np.flatnonzero(eligible)
    order = order[np.argsort(code[order], kind="stable")]
    gc = code[order]
    st = np.flatnonzero(np.r_[True, gc[1:] != gc[:-1]])
    bounds = dict(zip(gc[st].tolist(), zip(st.tolist(), np.r_[st[1:], len(order)].tolist())))
    tcode = code[trow]
    tsort = np.argsort(tcode, kind="stable")
    tst = np.flatnonzero(np.r_[True, tcode[tsort][1:] != tcode[tsort][:-1]])
    tgroups = dict(zip(tcode[tsort][tst].tolist(), np.split(tsort, tst[1:])))
    t0, done, flops = time.time(), 0, 0.0
    for gi, c in enumerate(groups.tolist()):
        tg = tgroups.get(c)
        b = bounds.get(c)
        if tg is None or b is None:
            continue
        mem = order[b[0]:b[1]]
        Tb = unpack(trow[tg])
        pt = Tb.sum(1, keepdim=True)
        bs = torch.full((len(tg), d), -math.inf)
        br = torch.full((len(tg), d), -1, dtype=torch.long)
        for i in range(0, len(mem), block):
            mr = mem[i:i + block]
            Mb = unpack(mr)
            pm = Mb.sum(1).unsqueeze(0)
            inter = Tb @ Mb.T
            s = inter / (pt + pm - inter).clamp(min=1)
            s = s.masked_fill((inter == pt) & (inter == pm), -math.inf)       # те же биты (и сама цель)
            v, ix = torch.cat([bs, s], 1).topk(d, dim=1)
            br = torch.cat([br, torch.as_tensor(mr).expand(len(tg), -1)], 1).gather(1, ix)
            bs = v
            flops += 2.0 * len(tg) * len(mr) * 2048
        ok = torch.isfinite(bs)
        hard[tg] = torch.where(ok, br, -1).numpy()
        tan[tg] = torch.where(ok, bs, 0).numpy().astype(np.float16)
        done += len(tg)
        if (gi + 1) % log_every == 0:
            log(f"  жёсткие: групп {gi + 1}/{len(groups)}, целей {done}, {flops / 1e12:.1f} TFLOP, "
                f"{(time.time() - t0) / 60:.1f} мин")
    return hard, tan


def _feat_worker(conn) -> None:
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    te = molgraph._te()
    while True:
        job = conn.recv()
        if job is None:
            return
        conn.send([molgraph.featurize(s, True, te) for s in job])


def featurize_many(smiles: list, jobs: int, batch: int = 50, timeout: float = 120.0, t0: float | None = None) -> tuple[list, int]:
    """featurize для списка SMILES в jobs процессах со сторожем: пачка дольше timeout (зависшая канонизация таутомера
    на редких огромных молекулах) → процесс убивается, её молекулы — по одной; одиночная дольше timeout —
    без канонизации таутомера (как при сбое канонизации). → (графы по порядку, число молекул без канонизации)."""
    ctx = mp.get_context("fork")
    t0 = t0 or time.time()
    queue = [(i, smiles[i:i + batch]) for i in range(0, len(smiles), batch)]
    queue.reverse()
    out: list = [None] * len(smiles)
    fallback, done, last_log = [], 0, time.time()
    workers: list[list] = []                        # [process, conn, (start, mols) | None, started_at]

    def spawn():
        a, b = ctx.Pipe()
        p = ctx.Process(target=_feat_worker, args=(b,), daemon=True)
        p.start()
        return [p, a, None, 0.0]

    workers = [spawn() for _ in range(jobs)]
    while queue or any(w[2] is not None for w in workers):
        for w in workers:
            if w[2] is None and queue:
                w[2], w[3] = queue.pop(), time.time()
                w[1].send(w[2][1])
        mp.connection.wait([w[1] for w in workers if w[2] is not None], timeout=1.0)
        for k, w in enumerate(workers):
            res = None
            if w[2] is not None and w[1].poll():
                try:
                    res = w[1].recv()
                except EOFError:           # процесс умер (например, OOM на огромной молекуле) — как по таймауту
                    w[3] = -math.inf
            if res is not None:
                st, mols = w[2]
                for j, g in enumerate(res):
                    out[st + j] = g
                done += len(mols)
                w[2] = None
            elif w[2] is not None and (time.time() - w[3] > timeout or not w[0].is_alive()):
                st, mols = w[2]
                w[0].kill()
                w[0].join()
                if len(mols) > 1:
                    queue.extend((st + j, [s]) for j, s in enumerate(mols))
                else:
                    fallback.append(st)
                log(f"  сторож: пачка {st} ({len(mols)} мол.) дольше {timeout:.0f} с или процесс умер — "
                    + ("по одной" if len(mols) > 1 else f"без канонизации: {str(mols[0])[:100]}"))
                workers[k] = spawn()
        if time.time() - last_log > 300:
            log(f"  графы: {done}/{len(smiles)}, {(time.time() - t0) / 60:.1f} мин")
            last_log = time.time()
    for w in workers:
        w[1].send(None)
        w[0].join(timeout=5)
    for i in fallback:
        out[i] = molgraph.featurize(smiles[i], taut=False)
    return out, len(fallback)


def concat_csr(parts: list[dict]) -> dict[str, np.ndarray]:
    out = {}
    for off, arr in (("atom_off", "atoms"), ("bond_off", "bonds")):
        o = [parts[0][off]]
        base = parts[0][off][-1]
        for p in parts[1:]:
            o.append(p[off][1:] + base)
            base += p[off][-1]
        out[off] = np.concatenate(o)
        out[arr] = np.concatenate([p[arr] for p in parts])
    out["bfeat"] = np.concatenate([p["bfeat"] for p in parts])
    return out


def cmd_shard(args) -> None:
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    mols, info = resolve(Path(args.static), Path(args.fpdata))
    M = len(mols)
    a, b = M * args.shard // args.n_shards, M * (args.shard + 1) // args.n_shards
    if args.sub:                    # перезапуск части шарда: --sub i/k — i-я из k частей [a, b)
        i, k = map(int, args.sub.split("/"))
        a, b = a + (b - a) * i // k, a + (b - a) * (i + 1) // k
    if args.limit:
        b = min(b, a + args.limit)
    smiles = mols["src_smiles"].iloc[a:b].tolist()
    log(f"шард {args.shard}/{args.n_shards} {args.sub or ''}: молекулы {a}…{b} ({b - a}), {args.jobs} процессов")
    gs, nfb = featurize_many(smiles, args.jobs, timeout=args.timeout, t0=t0)
    csr = molgraph.pack(gs)
    for k in ARRAYS:
        np.save(out / f"{k}.npy", csr[k])
    m = mols.iloc[a:b].reset_index(drop=True).drop(columns=["src_smiles"])
    m["smiles"] = [g["smiles"] for g in gs]
    m["formula"] = [g["formula"] for g in gs]
    m["ok"] = [g["ok"] for g in gs]
    m.to_parquet(out / "mols.parquet")
    (out / "info.json").write_text(json.dumps({**info, "shard": args.shard, "n_shards": args.n_shards,
                                               "start": a, "stop": b, "M": M, "no_taut": nfb}, indent=1))
    log(f"шард готов: {b - a} молекул, атомов {len(csr['atoms'])}, связей {len(csr['bonds'])}, "
        f"не разобрано {(~m['ok']).sum()}, {(time.time() - t0) / 60:.1f} мин")


def cmd_merge(args) -> None:
    shards = sorted((Path(p) for p in args.shards), key=lambda p: json.loads((p / "info.json").read_text())["start"])
    infos = [json.loads((p / "info.json").read_text()) for p in shards]
    assert infos[0]["start"] == 0 and all(x["stop"] == y["start"] for x, y in zip(infos, infos[1:]))
    assert infos[-1]["stop"] == infos[0]["M"], "не все молекулы"
    csr = concat_csr([{k: np.load(p / f"{k}.npy") for k in ARRAYS} for p in shards])
    mols = pd.concat([pd.read_parquet(p / "mols.parquet") for p in shards], ignore_index=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if csr["bonds"].size:
        assert int(csr["bonds"].max()) < 32767
    for k in ARRAYS:
        np.save(out / f"graph_{k}.npy", csr[k])
    mols.to_parquet(out / "graph_mols.parquet")
    T = infos[0]["targets"]
    didx = np.load(Path(args.fpdata) / "decoy_idx.npy") if args.fpdata else None
    info = {k: infos[0][k] for k in ("targets", "decoys", "target_bits_match", "ambiguous", "ambiguous_mass_ok",
                                     "mass_ok", "single_mass_ok", "monotone")}
    na = np.diff(csr["atom_off"])
    info.update(molecules=int(len(mols)), atoms=int(len(csr["atoms"])), bonds=int(len(csr["bonds"])),
                not_parsed=int((~mols["ok"]).sum()), atoms_median=float(np.median(na)), atoms_max=int(na.max()),
                atom_dims=molgraph.ATOM_DIMS)
    if didx is not None:
        f = mols["formula"].to_numpy()
        ti, k = np.nonzero(didx >= 0)
        same = f[T + didx[ti, k]] == f[ti]
        info["decoy_formula_match"] = float(same.mean())
        sm = mols["smiles"].to_numpy()
        info["decoy_same_smiles_as_target"] = int((sm[T + didx[ti, k]] == sm[ti]).sum())
        np.save(out / "decoy_idx.npy", didx)
    (out / "graph_info.json").write_text(json.dumps(info, indent=1))
    size = sum(p.stat().st_size for p in out.iterdir()) / 1e6
    print(json.dumps(info, indent=1), f"\nразмер {size:.0f} МБ")


def cmd_hard(args) -> None:
    """Шард жёстких декоев: группы формул с code % n_shards == shard → строки пула, их Танимото, графы и биты
    новых молекул (не целей и не случайных декоев; группы шардов не пересекаются — новые молекулы тоже)."""
    import torch
    torch.set_num_threads(args.jobs)
    t0 = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ctx: dict = {}
    _, info = resolve(Path(args.static), Path(args.fpdata), ctx)
    static, keys, trow, used = Path(args.static), ctx["keys"], ctx["trow"], ctx["used"]
    code = pool_formula_codes(static, keys, ctx["src"], args.jobs)
    kk = keys["metric_key"].to_numpy()
    st_keys = set(pd.read_parquet(static / "structures.parquet", columns=["metric_key"])["metric_key"])
    train = pd.Series(kk).isin(st_keys).to_numpy()
    is_t = np.zeros(len(kk), bool)
    is_t[trow] = True
    # структуры сплитов валидации — из train; их список на Kaggle недоступен, поэтому исключаются все структуры train,
    # не ставшие целями (надмножество отложенных; целями не стали и структуры без одномерных аддуктов и т.п.)
    eligible = (code >= 0) & ~(train & ~is_t)
    tcode = code[trow]
    groups = np.unique(tcode[tcode >= 0])
    mine = groups[groups % args.n_shards == args.shard]
    if args.limit:
        mine = mine[:args.limit]
    log(f"шард {args.shard}/{args.n_shards}: групп формул {len(mine)} из {len(groups)}, допустимых строк пула "
        f"{eligible.sum()} (исключено структур train не-целей {(train & ~is_t).sum()})")
    hard, tan = hard_decoy_rows(ctx["fps"], code, eligible, trow, mine, args.d)
    sel = np.flatnonzero(np.isin(tcode, mine))
    hard, tan = hard[sel], tan[sel]
    hr = np.unique(hard[hard >= 0])
    extra = hr[~np.isin(hr, trow) & ~np.isin(hr, used)]
    n = (hard >= 0).sum(1)
    top1 = float(np.median(tan[n > 0, 0])) if (n > 0).any() else 0.0
    log(f"жёсткие декои: целей {len(sel)}, медиана {np.median(n) if len(n) else 0:.0f}, без декоев {(n == 0).sum()}, "
        f"уникальных строк {len(hr)}, новых молекул {len(extra)}, медиана Танимото top-1 {top1:.3f} "
        f"({(time.time() - t0) / 60:.1f} мин)")
    np.save(out / "hard_t.npy", sel.astype(np.int32))
    np.save(out / "hard_rows.npy", hard)
    np.save(out / "hard_tan.npy", tan)
    np.save(out / "extra_rows.npy", extra)
    np.save(out / "extra_fps.npy", np.ascontiguousarray(ctx["fps"][extra]).view(np.uint8).reshape(len(extra), 8 * ctx["fps"].shape[1]))
    gs, nfb = featurize_many(ctx["src"][extra].tolist(), args.jobs, timeout=args.timeout, t0=t0)
    csr = molgraph.pack(gs)
    for k in ARRAYS:
        np.save(out / f"extra_{k}.npy", csr[k])
    m = pd.DataFrame({"kind": np.full(len(extra), 2, np.int8), "fp_row": extra.astype(np.int32),
                      "metric_key": kk[extra], "smiles": [g["smiles"] for g in gs],
                      "formula": [g["formula"] for g in gs], "ok": [g["ok"] for g in gs]})
    m.to_parquet(out / "extra_mols.parquet")
    (out / "info.json").write_text(json.dumps({**info, "shard": args.shard, "n_shards": args.n_shards, "d": args.d,
                                               "groups": int(len(mine)), "targets_in_shard": int(len(sel)),
                                               "extra": int(len(extra)), "tan_top1_median": top1, "no_taut": nfb},
                                              indent=1))
    log(f"шард готов, {(time.time() - t0) / 60:.1f} мин")


def cmd_merge_hard(args) -> None:
    """Дописывает к датасету графов (после merge) жёсткие декои: графы новых молекул — в конец (kind 2);
    hard_idx.npy — номера графов [T, d] (−1 — нет); hard_tan.npy; extra_fps.npy — биты новых молекул.
    Биты кандидата с номером графа g: g < T — targets.npy, g < T + D — decoy_fps.npy[g − T], иначе extra_fps[g − T − D]."""
    out = Path(args.out)
    mols = pd.read_parquet(out / "graph_mols.parquet")
    info = json.loads((out / "graph_info.json").read_text())
    assert (mols["kind"] < 2).all(), "жёсткие декои уже дописаны"
    T, M = int((mols["kind"] == 0).sum()), len(mols)
    shards = [Path(p) for p in args.shards]
    infos = [json.loads((p / "info.json").read_text()) for p in shards]
    assert sorted(x["shard"] for x in infos) == list(range(infos[0]["n_shards"])), "не все шарды"
    d = infos[0]["d"]
    fr = mols["fp_row"].to_numpy()
    gid = pd.Series(np.arange(M), index=fr)
    gid = gid[~gid.index.duplicated(keep="first")]             # строка и цель, и декой → номер графа цели (они первые)
    parts, emols, efps, ext = [], [], [], []
    base = M
    for p in shards:
        er = np.load(p / "extra_rows.npy")
        ext.append(pd.Series(base + np.arange(len(er)), index=er))
        base += len(er)
        parts.append({k: np.load(p / f"extra_{k}.npy") for k in ARRAYS})
        emols.append(pd.read_parquet(p / "extra_mols.parquet"))
        efps.append(np.load(p / "extra_fps.npy"))
    allg = pd.concat([gid, *ext])
    assert not allg.index.duplicated().any(), "новая молекула уже есть среди графов"
    hard = np.full((T, d), -1, np.int64)
    tan = np.zeros((T, d), np.float16)
    for p in shards:
        t, rows = np.load(p / "hard_t.npy"), np.load(p / "hard_rows.npy")
        g = allg.reindex(rows.ravel()).to_numpy().reshape(rows.shape)
        assert not np.isnan(g[rows >= 0]).any(), "строка жёсткого декоя без графа"
        hard[t] = np.where(rows >= 0, np.nan_to_num(g, nan=-1), -1).astype(np.int64)
        tan[t] = np.load(p / "hard_tan.npy")
    csr = concat_csr([{k: np.load(out / f"graph_{k}.npy") for k in ARRAYS}, *parts])
    for k in ARRAYS:
        np.save(out / f"graph_{k}.npy", csr[k])
    allm = pd.concat([mols, *emols], ignore_index=True)
    allm.to_parquet(out / "graph_mols.parquet")
    np.save(out / "hard_idx.npy", hard.astype(np.int32))
    np.save(out / "hard_tan.npy", tan)
    np.save(out / "extra_fps.npy", np.concatenate(efps))
    n = (hard >= 0).sum(1)
    f = allm["formula"].to_numpy()
    ti, k = np.nonzero(hard >= 0)
    rnd = np.load(out / "decoy_idx.npy")
    rg = np.where(rnd >= 0, T + rnd, -1)
    ov = [(np.isin(hard[t][:n[t]], rg[t][rg[t] >= 0])).mean() for t in np.flatnonzero(n)]
    info["hard"] = {"d": d, "extra_molecules": int(base - M), "median": float(np.median(n)), "zero": int((n == 0).sum()),
                    "tan_top1_median": float(np.median(tan[n > 0, 0])), "tan_mean": float(tan[hard >= 0].mean()),
                    "formula_match": float((f[hard[ti, k]] == f[ti]).mean()), "overlap_with_random": float(np.mean(ov)),
                    "graph_is_target": float((hard[hard >= 0] < T).mean())}
    info["molecules"] = int(len(allm))
    (out / "graph_info.json").write_text(json.dumps(info, indent=1))
    size = sum(p.stat().st_size for p in out.iterdir()) / 1e6
    print(json.dumps(info["hard"], indent=1), f"\nразмер {size:.0f} МБ")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("shard")
    s.add_argument("--static", required=True)
    s.add_argument("--fpdata", required=True)
    s.add_argument("--shard", type=int, default=0)
    s.add_argument("--n-shards", type=int, default=1)
    s.add_argument("--jobs", type=int, default=4)
    s.add_argument("--timeout", type=float, default=120.0, help="с на пачку молекул (сторож featurize_many)")
    s.add_argument("--sub", default=None, help="i/k: только i-я из k частей шарда (перезапуск)")
    s.add_argument("--limit", type=int, default=None, help="молекул в шарде (проверка)")
    s.add_argument("--out", required=True)
    h = sub.add_parser("hard")
    h.add_argument("--static", required=True)
    h.add_argument("--fpdata", required=True)
    h.add_argument("--shard", type=int, default=0)
    h.add_argument("--n-shards", type=int, default=1)
    h.add_argument("--d", type=int, default=31)
    h.add_argument("--jobs", type=int, default=4)
    h.add_argument("--timeout", type=float, default=120.0, help="с на пачку молекул (сторож featurize_many)")
    h.add_argument("--limit", type=int, default=None, help="групп формул в шарде (проверка)")
    h.add_argument("--out", required=True)
    mh = sub.add_parser("merge-hard")
    mh.add_argument("--shards", nargs="+", required=True)
    mh.add_argument("--out", required=True, help="папка датасета после merge (дописывается)")
    m = sub.add_parser("merge")
    m.add_argument("--shards", nargs="+", required=True)
    m.add_argument("--fpdata", default=None, help="папка casmi-fpnet-data: decoy_idx + проверка формул")
    m.add_argument("--out", required=True)
    args = ap.parse_args()
    {"shard": cmd_shard, "merge": cmd_merge, "hard": cmd_hard, "merge-hard": cmd_merge_hard}[args.cmd](args)


if __name__ == "__main__":
    main()
