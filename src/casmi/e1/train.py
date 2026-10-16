"""Обучение FPNet Engine 1 / PubChem-канала (архитектура ahmedberatozer, 10 226 бит) нашим циклом (WP6).

Документ: docs/compliance-2026-10-15.md, WP6. Архитектура, данные и окно негативов — перенесённый MIT-код
(casmi.e1.fpnet / traindata / build); цикл, потери, расписание, сплит и выбор чекпойнта — наши.

Подкоманды (`python -m casmi.e1.train …` или scripts/train_e1_fpnet.py):
  prepare — рабочая папка: ссылки на файлы пула (датасет ahmedberatozer/casmi26-v2-pool — данные: train.parquet +
            COCONUT; pool_meta, pool_fp, fp_bits, train_structs), кэш спектров train.parquet (casmi.e1.build, та же
            чистка, что у библиотеки Engine 1 в E006) и наш split.parquet {sid, fold}: фолд IK14 =
            casmi.fpnet.fold_of(ключ метрики) = crc32 % 4 — те же фолды, что у LTR и нашего FPNet Morgan-2048.
  fit     — одна модель на одной карте. Пресеты (одинаковый рецепт и число шагов):
            H  — без структур фолдов --holdout-folds (по умолчанию 0): структуры симуляции WP7 берутся только из них;
                 чекпойнт выбирается по window_mrr на отложенном фолде (контрольные структуры — val_H.parquet: WP7
                 их не берёт); в кернеле ещё без структур наших сплитов (--exclude-keys);
            S0, S1 — весь train, сиды 0 и 1; берётся последний шаг (контроль window_mrr на фолде 0 — внутри обучения).
            Число шагов не урезается (одинаково у H, S0, S1): --hours — только аварийная остановка (stopped_early в
            json); урезать план под бюджет — --allow-cut (перебор рецептов). Нечисловая потеря подряд
            --max-nonfinite шагов — ошибка (fp16 не «застывает» молча).
  check   — продукт грузится как fpnet_full1.pt: ровно ключи save_ckpt, (--strict) 10226/512/8/8, ModelBank даёт логиты.
  parity  — критерий WP6 на псевдотесте (casmi.e1.parity): window и formula MRR@25 банков чекпойнтов, --gate.

Потери (на шаг, батч B спектров):
  CE   — softmax-кросс-энтропия по f·z/τ: истинная структура против K = 63 структур пула в ±10 ppm (Data.negatives);
         τ по умолчанию √nbits / 4 — та же температура, что у признака fz_softmax движка (Engine.run);
  MSE  — голова элементов против log1p счётчиков C, H, N, O, P, S, F, Cl, Br, I формулы истинной структуры (вес --w-el);
  BCE  — биты истинной структуры, сумма по битам (вес --w-bce; 0 — выключить): держит z логитами вероятностей,
         как их читает движок (fp_ll, fp_cos, fp_tan берут sigmoid(z)).
AdamW (без затухания весов у норм, смещений и эмбеддингов), разогрев + косинус, fp16 autocast + GradScaler на T4
(bf16 на Ampere+), обрезка градиента. Аугментации — Data.item: merge спектров одной структуры и полярности (p = --merge-p),
выпадение пиков, шум интенсивности и m/z. Батчи собирает фоновый поток (CPU), карта считает предыдущий.

Продукты в --out: <prefix>_<name>.pt — чекпойнт ровно в формате fpnet.save_ckpt {model, step, nbits, d, layers, heads}
(грузится fpnet.ModelBank / load_model ahmedberatozer и E006 так же, как fpnet_full1.pt); prefix fpnet — модель видела
все фолды (S0, S1), holdout — с отложенными фолдами (H и варианты): её имя не попадает под glob fpnet_*.pt у pc_runner
(пара H + S0 не соберётся случайно). Рядом <prefix>_<name>.json — рецепт, история window_mrr, sha256, cut/stopped_early;
у моделей с выбором по wmrr ещё ckpt_<name>_last.pt и val_<name>.parquet {sid} (структуры выбора чекпойнта).
Потребители берут продукт явным путём (S0/fpnet_S0.pt, S1/fpnet_S1.pt), а не рекурсивным glob.

W&B (casmi.tracking, только запись — продукты те же, что без него): проект --wandb или $CASMI_WANDB (без них — ничего),
группа --wandb-group или $CASMI_WANDB_GROUP (кернел casmi-e1fpnet-<x>: e1fpnet-<x>), прогон e1fpnet_<x>_<name> — имена
и ключи как у scripts/wandb_backfill.py (e1_specs); fit — каждые --log-every шагов train/{ce, mse, top1, bce, gnorm, lr,
queue, ms_per_step, steps_total}, контроль val/{wmrr, fmrr, single, …}, итог (best_wmrr, шаги, final/*, sha256); parity —
прогон e1fpnet_<x>_parity: метрики банков и вердикты. На Kaggle — offline в WANDB_DIR, выгрузка scripts/wandb_sync.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from casmi.e1 import fpnet, traindata

POOL_FILES = ["pool_meta.parquet", "pool_fp.npy", "fp_bits.npy", "train_structs.parquet"]
CKPT_KEYS = ("model", "step", "nbits", "d", "layers", "heads")   # формат fpnet.save_ckpt (без extra)
E1_NBITS, E1_D, E1_LAYERS, E1_HEADS = 10226, 512, 8, 8           # fpnet_full1 / FPNet A, B
PRESETS = {
    "H": dict(holdout_folds=(0,), seed=0, select="wmrr"),
    "S0": dict(holdout_folds=(), seed=0, select="last"),
    "S1": dict(holdout_folds=(), seed=1, select="last"),
}
VAL_SEED = 12345        # контрольная выборка одна для всех моделей (не зависит от сида обучения)
N_TEST_ADDUCTS = 10     # chem.ADDUCT_LIST[:10] — аддукты скрытого теста


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def load_keys(path: str | None) -> set:
    """Ключи метрики из .parquet/.csv (колонка key или metric_key) или .txt (по ключу в строке)."""
    if not path:
        return set()
    p = Path(path)
    if p.suffix in (".parquet", ".csv"):
        df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
        col = "key" if "key" in df.columns else "metric_key"
        return set(df[col].dropna().astype(str))
    return {s.strip() for s in p.read_text().splitlines() if s.strip()}


class Track:
    """W&B-прогон (casmi.tracking: offline в WANDB_DIR). Без проекта, без wandb или без casmi/tracking.py в датасете
    кода — пустой; сбой W&B (импорт, init, log) выключает логирование, а не обучение. Числа обучения от него не зависят."""

    def __init__(self, project: str | None, name: str, config: dict, group: str, tags: list[str]):
        self.run = None
        if not project:
            return
        try:
            from casmi import tracking
            self.run = tracking.init(project, name, config, group=group, tags=tags)
        except Exception as e:  # noqa: BLE001 — W&B необязателен
            log(f"W&B выключен: {e!r}")

    def _call(self, method: str, *a, **k) -> None:
        if self.run is not None:
            try:
                getattr(self.run, method)(*a, **k)
            except Exception as e:  # noqa: BLE001
                log(f"W&B {method}: {e!r} — логирование выключено")
                self.run = None

    def log(self, metrics: dict, step: int | None = None) -> None:
        self._call("log", metrics, step=step)

    def summary(self, metrics: dict) -> None:
        self._call("summary", metrics)

    def finish(self) -> None:
        self._call("finish")
        self.run = None


def wandb_ids(args, job: str) -> tuple[str | None, str, str]:
    """(проект, группа, имя прогона) W&B: --wandb / $CASMI_WANDB; --wandb-group / $CASMI_WANDB_GROUP / e1fpnet; имя —
    e1fpnet_<x>_<job> для группы e1fpnet-<x> (как у scripts/wandb_backfill.py), e1fpnet_<job> без кернела."""
    group = getattr(args, "wandb_group", None) or os.environ.get("CASMI_WANDB_GROUP") or "e1fpnet"
    return (getattr(args, "wandb", None) or os.environ.get("CASMI_WANDB") or None, group,
            f"{group.replace('-', '_', 1)}_{job}")


def code_hashes() -> dict:
    """sha256 файлов кода, которыми идёт обучение (casmi/__init__, casmi/fpnet — fold_of, casmi/e1/*)."""
    pkg = Path(__file__).resolve().parents[1]
    files = [pkg / "__init__.py", pkg / "fpnet.py", *sorted((pkg / "e1").glob("*.py")),
             pkg / "e1" / "LICENSE-MIT-ahmedberatozer.txt"]
    return {str(f.relative_to(pkg.parent)): sha256(f) for f in files if f.exists()}


# ---------------------------------------------------------------------------------------------------- prepare
def prepare(args) -> dict:
    """Рабочая папка для traindata.Data: ссылки на пул, наш split.parquet, кэш спектров."""
    from casmi.e1 import build
    from casmi.fpnet import fold_of

    t0 = time.time()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    pool = Path(args.pool)
    for f in POOL_FILES:
        dst = work / f
        if not dst.exists():
            assert (pool / f).exists(), f"нет {pool / f}"
            os.symlink((pool / f).resolve(), dst)
    st = pd.read_parquet(work / "train_structs.parquet", columns=["sid", "key"])
    assert (st["sid"].to_numpy() == np.arange(len(st))).all(), "train_structs.sid ≠ номер строки"
    fold = fold_of(st["key"].astype(str).to_numpy())
    split = pd.DataFrame({"sid": st["sid"].to_numpy(np.int64), "fold": fold.astype(np.int64)})
    split.to_parquet(work / "split.parquet", index=False)
    pd.DataFrame({"sid": split["sid"], "key": st["key"], "fold": split["fold"]}).to_parquet(
        work / "split_keys.parquet", index=False)
    if args.force or not (work / "spec_meta.parquet").exists():
        build.build_spec_cache(args.train, str(work), max_row_groups=args.max_row_groups)
    meta = pd.read_parquet(work / "spec_meta.parquet", columns=["sid"])
    missing = int((meta["sid"] < 0).sum())
    if missing:   # Data такие спектры не берёт; на casmi26-v2-pool (E006) их 0 — иначе другая версия пула
        log(f"ВНИМАНИЕ: {missing} спектров без структуры в train_structs (sid < 0) — исключены из обучения и контроля")
    pkeys = pd.read_parquet(work / "pool_meta.parquet", columns=["key"])["key"]
    dup = int(pkeys.duplicated().sum())
    if dup:       # Data не берёт дубли ключа истинной в негативы и в соперники при оценке
        log(f"ВНИМАНИЕ: в pool_meta {dup} повторов ключа — дубли истинной исключаются из негативов и оценки")
    info = {"n_structs": int(len(st)), "fold_structs": np.bincount(fold, minlength=4).tolist(),
            "n_spectra": int(len(meta)), "spectra_sid_missing": missing, "pool_rows": int(len(pkeys)),
            "pool_dup_keys": dup, "max_row_groups": args.max_row_groups,
            "split_sha256": sha256(work / "split.parquet"), "code_sha256": code_hashes(),
            "seconds": round(time.time() - t0, 1)}
    (work / "prepare.json").write_text(json.dumps(info, indent=1))
    log("prepare:", json.dumps(info))
    return info


# ---------------------------------------------------------------------------------------------------- обучение
class Prefetch:
    """Фоновый поток: Data.batch_np (CPU: пики, merge, аугментации, негативы) → очередь; rng Data — только у потока."""

    def __init__(self, D, B: int, merge_p: float, aug: bool, depth: int = 6):
        self.D, self.B, self.merge_p, self.aug = D, B, merge_p, aug
        self.q: queue.Queue = queue.Queue(depth)
        self.stop = threading.Event()
        self.err: BaseException | None = None
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        try:
            while not self.stop.is_set():
                b = self.D.batch_np(self.D.sample_ids(self.B), self.merge_p, self.aug)
                while not self.stop.is_set():
                    try:
                        self.q.put(b, timeout=1)
                        break
                    except queue.Full:
                        continue
        except BaseException as e:  # noqa: BLE001 — ошибку отдаём главному потоку
            self.err = e

    def get(self):
        while True:
            try:
                return self.q.get(timeout=5)
            except queue.Empty:
                if self.err is not None:
                    raise RuntimeError("поток батчей упал") from self.err
                if not self.t.is_alive():
                    raise RuntimeError("поток батчей остановился")

    def close(self):
        self.stop.set()
        self.t.join(timeout=30)


def batch_loss(model, D, batch, device: torch.device, tau: float, w_el: float, w_bce: float, amp_dtype):
    """Потери на батче из Data.batch_np → (loss, части и top-1 в окне — отсоединённые тензоры на карте: без .item()
    на каждом шаге главный поток не ждёт карту; в числа — только при записи в лог)."""
    items, pos, cand = batch
    inp = fpnet.collate(items, device)
    pos_t = torch.as_tensor(pos, device=device)
    cand_t = torch.as_tensor(cand, device=device)
    with torch.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
        z, el = model(*inp)
    z, el = z.float(), el.float()
    bits = fpnet.unpack_gpu(D.PFP[cand_t], D.nbits)                   # (B, 1+K, nbits), истинная — столбец 0
    sc = torch.einsum("bkn,bn->bk", bits, z) / tau
    ce = F.cross_entropy(sc, torch.zeros(len(pos), dtype=torch.long, device=device))
    mse = F.mse_loss(el, D.elem[pos_t])
    loss = ce + w_el * mse
    parts = {"ce": ce.detach(), "mse": mse.detach(), "top1": (sc.detach().argmax(1) == 0).float().mean()}
    if w_bce > 0:
        bce = F.binary_cross_entropy_with_logits(z, bits[:, 0], reduction="none").sum(-1).mean()
        loss = loss + w_bce * bce
        parts["bce"] = bce.detach()
    return loss, parts


@torch.no_grad()
def init_head_bias(model, D, n: int = 50000, seed: int = 0):
    """Смещение выхода = лог-шансы частоты битов у обучающих структур: старт z с априорного распределения."""
    rng = np.random.default_rng(seed)
    pids = np.unique(D.sid2pid[D.sid[D.tr]])
    pids = pids[pids >= 0]
    if len(pids) > n:
        pids = np.sort(rng.choice(pids, n, replace=False))
    s = torch.zeros(D.nbits, dtype=torch.float64, device=D.PFP.device)
    for a in range(0, len(pids), 4096):
        idx = torch.as_tensor(pids[a:a + 4096], device=D.PFP.device)
        s += fpnet.unpack_gpu(D.PFP[idx], D.nbits).sum(0).double()
    freq = (s / max(len(pids), 1)).clamp(1e-4, 1 - 1e-4)
    model.head[-1].bias.copy_(torch.log(freq / (1 - freq)).float().to(model.head[-1].bias.device))


def val_ids(D, n_structs: int, folds, per_struct: int = 8) -> np.ndarray:
    """Контрольные спектры: n_structs структур фолдов folds (есть в пуле, не из --exclude-keys), их спектры с аддуктами
    теста — не больше per_struct на структуру (объединённый вид — по структуре и полярности, как запрос теста); сид
    VAL_SEED."""
    s0 = np.where(D.valid, D.sid, 0)                       # sid < 0 — спектр без структуры (Data.valid)
    ok = (D.valid & np.isin(D.fold[s0], np.asarray(list(folds), np.int64)) & (D.sid2pid[s0] >= 0) & ~D.excl[s0]
          & (D.adduct < N_TEST_ADDUCTS))
    ids = np.flatnonzero(ok)
    rng = np.random.default_rng(VAL_SEED)
    sids = np.unique(D.sid[ids])
    if len(sids) > n_structs:
        ids = ids[np.isin(D.sid[ids], rng.choice(sids, n_structs, replace=False))]
    ids = ids[rng.permutation(len(ids))]
    s = D.sid[ids]
    o = np.argsort(s, kind="stable")
    ids, s = ids[o], s[o]
    rank = np.arange(len(s)) - np.searchsorted(s, s, "left")
    return np.sort(ids[rank < per_struct])


def evaluate(model, D, ids: np.ndarray, device: torch.device) -> dict:
    """window_mrr (MRR@25 истинной структуры в окне ±10 ppm пула по f·z) и fmrr (то же среди структур пула её формулы):
    одиночные спектры и объединённые по (структура, полярность), отдельно enveda-180 (lib 0) и прочие библиотеки;
    wmrr / fmrr — среднее одиночных и объединённых. Выбор чекпойнта — по wmrr."""
    out = {}
    for view in ("single", "merged"):
        first, rw, rf = traindata.window_ranks(model, D, ids, str(device), merged=view == "merged")
        out[view], out[f"f_{view}"] = traindata.mrr_at(rw), traindata.mrr_at(rf)
        env = D.lib[first] == 0
        for part, sel in (("env", env), ("pub", ~env)):
            if sel.any():
                out[f"{part}_{view}"] = traindata.mrr_at(rw[sel])
                out[f"{part}_f_{view}"] = traindata.mrr_at(rf[sel])
    out["wmrr"] = 0.5 * (out["single"] + out["merged"])
    out["fmrr"] = 0.5 * (out["f_single"] + out["f_merged"])
    model.train()
    return out


def product_stem(name: str, holdout) -> str:
    """fpnet_<name> — модель видела все фолды; holdout_<name> — нет (не попадает под glob fpnet_*.pt у pc_runner)."""
    return f"{'holdout' if holdout else 'fpnet'}_{name}"


def save_ckpt(path: Path, model, step: int) -> str:
    """Ровно формат fpnet.save_ckpt (тензоры на CPU), запись атомарно; → sha256."""
    ck = {"model": {k: v.detach().cpu() for k, v in model.state_dict().items()}, "step": int(step),
          "nbits": int(model.nbits), "d": int(model.d), "layers": int(model.layers), "heads": int(model.heads)}
    assert tuple(ck) == CKPT_KEYS
    tmp = path.with_suffix(".tmp")
    torch.save(ck, tmp)
    os.replace(tmp, path)
    return sha256(path)


def lr_at(step: int, total: int, args) -> float:
    warm = min(1.0, (step + 1) / max(args.warmup, 1))
    cos = 0.5 * (1 + math.cos(math.pi * min(step / max(total, 1), 1.0)))
    return args.lr * warm * (args.min_lr + (1 - args.min_lr) * cos)


def fit(args) -> dict:
    preset = PRESETS.get(args.name, {})
    holdout = tuple(args.holdout_folds) if args.holdout_folds is not None else preset.get("holdout_folds", ())
    seed = args.seed if args.seed is not None else preset.get("seed", 0)
    select = args.select or preset.get("select", "last")
    assert select == "last" or holdout, "--select wmrr требует отложенных фолдов"
    # W&B — до сидов и данных: init не трогает их генераторы, числа обучения те же, что без логирования
    project, group, wname = wandb_ids(args, args.name)
    wb = Track(project, wname,
               {**{k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(args).items()
                   if k not in ("func", "wandb", "wandb_group")},
                "holdout_folds": list(holdout), "seed": seed, "select": select, "torch": torch.__version__},
               group, ["e1fpnet", args.name])
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.cuda.set_device(device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    excl = None
    keys = load_keys(args.exclude_keys)
    if keys:
        st = pd.read_parquet(Path(args.work) / "train_structs.parquet", columns=["key"])
        excl = np.flatnonzero(st["key"].astype(str).isin(keys).to_numpy())
        log(f"исключено структур по --exclude-keys: {len(excl)} из {len(keys)} ключей")
    D = traindata.Data(str(device), K=args.K, ppm=args.ppm, seed=seed, holdout_folds=holdout, workdir=args.work,
                       exclude_sids=excl)
    vids = val_ids(D, args.n_val, holdout or (0,))
    if (D.nbits, args.d, args.layers, args.heads) != (E1_NBITS, E1_D, E1_LAYERS, E1_HEADS):
        log(f"ВНИМАНИЕ: nbits {D.nbits}, d {args.d}, layers {args.layers}, heads {args.heads} — не конфигурация "
            f"fpnet_full1 ({E1_NBITS}/{E1_D}/{E1_LAYERS}/{E1_HEADS}); годится только для проверки кода")
    model = fpnet.FPNet(D.nbits, d=args.d, layers=args.layers, heads=args.heads, drop=args.drop).to(device)
    init_head_bias(model, D, seed=seed)
    tau = args.tau if args.tau > 0 else math.sqrt(D.nbits) / 4.0
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and not n.startswith("ad.")]
    no_decay = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and not n.startswith("ad."))]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": args.wd}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.98))
    amp_dtype = fpnet.autocast_dtype(device.type) if device.type == "cuda" else torch.float32
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and amp_dtype == torch.float16)
    n_par = sum(p.numel() for p in model.parameters())
    recipe = {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(args).items()
              if k not in ("func", "wandb", "wandb_group")}
    recipe.update(holdout_folds=list(holdout), seed=seed, select=select, tau=tau, amp=str(amp_dtype))
    log(f"{args.name}: train спектров {len(D.tr):,}, групп {len(D.tr_groups):,}, пул {len(D.pmass):,}, nbits {D.nbits}, "
        f"отложено фолдов {list(holdout)}, контроль {len(vids)} спектров / {len(np.unique(D.sid[vids]))} структур, "
        f"параметров {n_par / 1e6:.1f}M, τ {tau:.2f}, {amp_dtype}, device {device}, данные {time.time() - t0:.0f}s")

    total, budget = args.steps, (args.hours * 3600 if args.hours > 0 else float("inf"))
    stem = product_stem(args.name, holdout)
    product = out / f"{stem}.pt"
    last = out / f"ckpt_{args.name}_last.pt"
    if select == "wmrr":      # структуры выбора чекпойнта: WP7 не берёт их в симуляцию
        pd.DataFrame({"sid": np.unique(D.sid[vids]).astype(np.int64)}).to_parquet(out / f"val_{args.name}.parquet",
                                                                                 index=False)
    hist, best, best_step, sha = [], -1.0, -1, None
    run, n_run, cut = {}, 0, False
    streak = torch.zeros((), dtype=torch.int64, device=device)     # подряд нечисловых потерь (считается на карте)
    chk = max(1, min(50, args.max_nonfinite))
    pf = Prefetch(D, args.batch, args.merge_p, not args.no_aug)
    model.train()
    t_train, step, probe_t = time.time(), 0, None
    try:
        while step < total:
            lr = lr_at(step, total, args)
            for g in opt.param_groups:
                g["lr"] = lr
            loss, parts = batch_loss(model, D, pf.get(), device, tau, args.w_el, args.w_bce, amp_dtype)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(model.parameters(), args.clip)
            scaler.step(opt)
            scaler.update()
            step += 1
            streak = torch.where(torch.isfinite(loss.detach()), torch.zeros_like(streak), streak + 1)
            for k, v in parts.items():
                run[k] = run[k] + v if k in run else v
            n_run += 1
            if step % chk == 0 and int(streak) >= args.max_nonfinite:
                raise RuntimeError(f"{args.name}: потеря не число {int(streak)} шагов подряд (шаг {step}, масштаб "
                                   f"GradScaler {scaler.get_scale():.3g}) — обучение остановлено")
            if step == 20:
                probe_t = time.time()
            if step == args.probe_steps and probe_t is not None and step > 20:   # скорость → влезает ли план в бюджет
                per = (time.time() - probe_t) / (step - 20)
                fit_steps = step + int((budget * 0.93 - (time.time() - t0)) / per) if budget < float("inf") else total
                if fit_steps < total and args.allow_cut:
                    fit_steps = max(fit_steps, step + 1)
                    log(f"{args.name}: {per * 1000:.0f} мс/шаг, бюджет {args.hours} ч → {fit_steps} шагов вместо {total}")
                    total, cut = fit_steps, True
                elif fit_steps < total:
                    log(f"{args.name}: ВНИМАНИЕ: {per * 1000:.0f} мс/шаг, план {total} шагов ≈ "
                        f"{(time.time() - t0 + (total - step) * per) / 3600:.2f} ч не влезает в --hours {args.hours}: "
                        f"остановка по времени около шага {fit_steps}, до конца косинуса (план не урезается: "
                        f"одинаковые шаги у H, S0, S1; урезать — --allow-cut)")
                else:
                    log(f"{args.name}: {per * 1000:.0f} мс/шаг, план {total} шагов ≈ {total * per / 3600:.2f} ч")
                if device.type == "cuda":
                    log(f"{args.name}: память карты (пик) {torch.cuda.max_memory_allocated(device) / 2**30:.1f} ГБ")
                wb.summary({"probe_ms_per_step": per * 1000, "fit_steps": fit_steps})
            if step % args.log_every == 0 or step == total:
                vals = torch.stack([v.float() for v in run.values()]).cpu().tolist() if run else []
                msg = " ".join(f"{k} {v / n_run:.4f}" for k, v in zip(run, vals))
                ms = (time.time() - t_train) / step * 1000
                log(f"{args.name} step {step}/{total} {msg} gnorm {float(gn):.2f} lr {lr:.2e} "
                    f"очередь {pf.q.qsize()} {ms:.0f} мс/шаг")
                wb.log({**{f"train/{k}": v / n_run for k, v in zip(run, vals)}, "train/gnorm": float(gn),
                        "train/lr": lr, "train/queue": pf.q.qsize(), "train/ms_per_step": ms,
                        "train/steps_total": total}, step=step)
                run, n_run = {}, 0
            stop = time.time() - t0 > budget
            if step % args.eval_every == 0 or step == total or stop:
                ev = evaluate(model, D, vids, device)
                ev.update(step=step, minutes=round((time.time() - t0) / 60, 1))
                hist.append(ev)
                log(f"{args.name} eval " + ", ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}"
                                                     for k, v in ev.items()))
                if select == "wmrr" and ev["wmrr"] > best:
                    best, best_step = ev["wmrr"], step
                    sha = save_ckpt(product, model, step)
                    log(f"{args.name}: лучший wmrr {best:.4f} на шаге {step} → {product.name}")
                save_ckpt(last, model, step)
                wb.log({**{f"val/{k}": v for k, v in ev.items() if k != "step"},
                        **({"val/best_wmrr": best} if select == "wmrr" else {})}, step=step)
            if stop:
                log(f"{args.name}: бюджет времени {args.hours} ч исчерпан на шаге {step}")
                break
    except BaseException as e:
        wb.summary({"error": repr(e)[:500], "step": step})
        wb.finish()
        raise
    finally:
        pf.close()
    if select == "last" or sha is None:
        sha = save_ckpt(product, model, step)
        best_step = step
        if select == "last":
            last.unlink(missing_ok=True)
    stopped = step < total
    if stopped:
        log(f"{args.name}: ВНИМАНИЕ: остановка по времени на шаге {step} из {total} — косинус не завершён")
    res = {"name": args.name, "product": product.name, "sha256": sha, "step": step, "steps_planned": args.steps,
           "steps_final_plan": total, "cut": cut, "stopped_early": stopped, "complete": step == args.steps,
           "select": select, "best_step": best_step,
           "best_wmrr": best if select == "wmrr" else None, "final": hist[-1] if hist else None,
           "val_in_train": not holdout, "n_val": int(len(vids)), "n_val_structs": int(len(np.unique(D.sid[vids]))),
           "n_excluded_structs": int(D.excl.sum()), "n_train_spectra": int(len(D.tr)),
           "n_train_groups": int(len(D.tr_groups)), "n_pool": int(len(D.pmass)), "pool_dup_keys": int(D.n_dup_keys),
           "nbits": int(D.nbits), "params_m": round(n_par / 1e6, 2), "hours": round((time.time() - t0) / 3600, 2),
           "torch": torch.__version__, "recipe": recipe, "history": hist}
    (out / f"{stem}.json").write_text(json.dumps(res, indent=1))
    log(f"{args.name}: готово, {product} (шаг {best_step}, sha256 {sha[:16]}…), {res['hours']} ч")
    wb.summary({**{k: v for k, v in res.items() if k not in ("recipe", "history", "final", "best_wmrr")},
                **({"best_wmrr": best} if select == "wmrr" else {}),
                **{f"final/{k}": v for k, v in (res["final"] or {}).items()}})
    wb.finish()
    return res


def check(args) -> None:
    """Продукт грузится как fpnet_full1.pt: ровно ключи save_ckpt, размеры банка E1, ModelBank даёт конечные логиты."""
    item = dict(mz=np.array([91.05, 119.05, 147.04], np.float32), it=np.array([1.0, 0.6, 0.3], np.float32), prec=300.1,
                adduct_ix=0, ce=20.0, ce_known=1.0, n_merged=1, mode=1.0)
    for p in args.paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        assert sorted(ck) == sorted(CKPT_KEYS), f"{p}: ключи {sorted(ck)}"
        dims = (ck["nbits"], ck["d"], ck["layers"], ck["heads"])
        assert not args.strict or dims == (E1_NBITS, E1_D, E1_LAYERS, E1_HEADS), f"{p}: {dims}"
        z, el = fpnet.ModelBank([p], device="cpu").logits_el([item])
        assert z.shape == (1, ck["nbits"]) and el.shape == (1, len(traindata.ELEMS)), (z.shape, el.shape)
        assert np.isfinite(z).all() and np.isfinite(el).all(), p
        log(f"check {p}: ok, step {ck['step']}, nbits/d/layers/heads {dims}, sha256 {sha256(Path(p))[:16]}…")


# ---------------------------------------------------------------------------------------------------- CLI
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare", help="рабочая папка: пул, split.parquet, кэш спектров")
    p.add_argument("--train", required=True, help="train.parquet соревнования")
    p.add_argument("--pool", required=True, help="папка ahmedberatozer/casmi26-v2-pool (pool_meta.parquet, …)")
    p.add_argument("--work", required=True)
    p.add_argument("--max-row-groups", type=int, default=None, help="только первые группы строк (проверка кода)")
    p.add_argument("--force", action="store_true", help="пересобрать кэш спектров")
    p.set_defaults(func=prepare)

    f = sub.add_parser("fit", help="обучение одной модели (пресет H / S0 / S1 или своё имя)")
    f.add_argument("--work", required=True)
    f.add_argument("--name", required=True, help="H, S0, S1 — пресеты; иное имя — без пресета (сид 0, select last)")
    f.add_argument("--out", required=True)
    f.add_argument("--device", default=None)
    f.add_argument("--holdout-folds", type=int, nargs="*", default=None, help="перекрыть пресет (фолды IK14 0..3)")
    f.add_argument("--exclude-keys", default=None, help="ключи метрики, исключаемые из обучения (.parquet/.csv/.txt)")
    f.add_argument("--seed", type=int, default=None)
    f.add_argument("--select", choices=["wmrr", "last"], default=None)
    f.add_argument("--steps", type=int, default=120000)
    f.add_argument("--hours", type=float, default=10.5,
                   help="аварийный предел времени (0 — без предела): остановка, план шагов не урезается")
    f.add_argument("--allow-cut", action="store_true",
                   help="урезать план шагов под --hours по замеру скорости (перебор рецептов; не для H/S0/S1)")
    f.add_argument("--max-nonfinite", type=int, default=200, help="подряд нечисловых потерь до ошибки")
    f.add_argument("--probe-steps", type=int, default=300, help="шаг замера скорости")
    f.add_argument("--batch", type=int, default=128)
    f.add_argument("--lr", type=float, default=3e-4)
    f.add_argument("--min-lr", type=float, default=0.02, help="доля lr в конце косинуса")
    f.add_argument("--warmup", type=int, default=2000)
    f.add_argument("--wd", type=float, default=0.01)
    f.add_argument("--drop", type=float, default=0.1)
    f.add_argument("--clip", type=float, default=1.0)
    f.add_argument("--K", type=int, default=63, help="негативов пула в окне")
    f.add_argument("--ppm", type=float, default=10.0)
    f.add_argument("--merge-p", type=float, default=0.3)
    f.add_argument("--no-aug", action="store_true")
    f.add_argument("--tau", type=float, default=0.0, help="температура CE по f·z (0 — √nbits/4)")
    f.add_argument("--w-el", type=float, default=1.0)
    f.add_argument("--w-bce", type=float, default=0.02, help="вес BCE битов (сумма по битам); 0 — без BCE")
    f.add_argument("--d", type=int, default=E1_D)
    f.add_argument("--layers", type=int, default=E1_LAYERS)
    f.add_argument("--heads", type=int, default=E1_HEADS)
    f.add_argument("--eval-every", type=int, default=5000)
    f.add_argument("--n-val", type=int, default=1000, help="структур в контроле window_mrr (до 8 спектров у каждой)")
    f.add_argument("--log-every", type=int, default=500)
    f.add_argument("--threads", type=int, default=2, help="потоки torch на CPU (на машине 2×T4 — 4 ядра на 2 процесса)")
    f.add_argument("--wandb", default=None, help="проект W&B (иначе $CASMI_WANDB; без них — не логируется)")
    f.add_argument("--wandb-group", default=None, help="группа W&B (иначе $CASMI_WANDB_GROUP, затем e1fpnet)")
    f.set_defaults(func=fit)

    c = sub.add_parser("check", help="проверка формата и загрузки продуктов (как fpnet_full1.pt в ModelBank)")
    c.add_argument("paths", nargs="+")
    c.add_argument("--strict", action="store_true", help="требовать nbits/d/layers/heads = 10226/512/8/8")
    c.set_defaults(func=check)

    q = sub.add_parser("parity", help="критерий WP6 на псевдотесте: window / formula MRR@25 банков чекпойнтов")
    q.add_argument("--test", required=True, help="pseudo_test.parquet (kratosyan/casmi-pseudo)")
    q.add_argument("--answers", required=True, help="answers.csv псевдотеста (molecule_id, smiles, metric_key, …)")
    q.add_argument("--pool", required=True, help="папка с pool_meta.parquet, pool_fp.npy, fp_bits.npy")
    q.add_argument("--bank", action="append", required=True, help="ИМЯ=путь[,путь…] (несколько — среднее логитов)")
    q.add_argument("--gate", action="append", default=[], help="КАНДИДАТ=ЭТАЛОН1,ЭТАЛОН2 (критерий паритета)")
    q.add_argument("--delta", type=float, default=0.01)
    q.add_argument("--device", default=None)
    q.add_argument("--out", default=None, help="json с метриками и вердиктом")
    q.add_argument("--strict", action="store_true", help="код возврата ≠ 0 при FAIL")
    q.add_argument("--wandb", default=None, help="проект W&B (иначе $CASMI_WANDB; без них — не логируется)")
    q.add_argument("--wandb-group", default=None, help="группа W&B (иначе $CASMI_WANDB_GROUP, затем e1fpnet)")
    q.set_defaults(func=parity_cmd)
    return ap


def parity_cmd(args) -> dict:
    from casmi.e1 import parity
    t0, res = time.time(), None
    try:
        res = parity.run(args)
        return res
    finally:   # --strict при FAIL выходит через SystemExit — итог тогда берётся из свежего --out
        if res is None and args.out and Path(args.out).exists() and Path(args.out).stat().st_mtime >= t0:
            res = json.loads(Path(args.out).read_text())
        project, group, wname = wandb_ids(args, "parity")
        if res is not None and project:
            wb = Track(project, wname, {"bank": args.bank, "gate": args.gate, "delta": args.delta,
                                        **res.get("info", {})}, group, ["e1fpnet", "parity"])
            wb.summary({**{f"{b}/{k}": v for b, r in res.get("results", {}).items() for k, v in r.items()
                           if k != "paths"},
                        **{f"gate/{g}": {True: "PASS", False: "FAIL"}.get(r["ok"], "нет эталонов")
                           for g, r in res.get("gate", {}).items()}})
            wb.finish()


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
