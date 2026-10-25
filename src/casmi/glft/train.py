"""G1 / G3: дообучение GLACIER на элементах G2 (docs/glacier-ft-plan.md §4) — свой цикл без pytorch_lightning.

Старт — чекпойнт {hyper_parameters, state_dict} (официальный MSG из casmi26-glacier, тензоры сверены с ms-pred, §28).

Лосс (на батч):
  e2e     — end-to-end косинус ms-pred (JointModel.cos_loss_sparse: бины 0.01 Да, максимум в бине) между предсказанием
            forward(include_magma=False) и пиками-таргетом элемента; MAGMa не считается;
  frag_kd — согласие выбора фрагментов с замороженной стартовой моделью (учитель): KL по атомам (температура
            frag_kd_t) логитов точек разрыва frag_logits и KL по классам числа разрывов frag_card_logits последнего
            слоя декодера фрагментов. Зачем: выбор фрагментов (breakpoint_inference, LinSAT) дискретный и идёт под
            no_grad, без MAGMa декодер фрагментов градиента не получает, а в режимах cal / full меняется граформер —
            вход декодера. Без якоря выбор фрагментов дрейфует, и поправить его нечем (в ms-pred его держит член
            frag_w · w_m · L_frag). В режиме dec граформер заморожен, выбор не меняется — учитель только для замера;
  iso     — изомерный отступ (дешёвая замена контрастного этапа CF): в батче пары элементов одной формулы, аддукта,
            CE и прибора с разными структурами (батчи собираются кластерами формулы, iso_cluster); предсказание
            изомера j не должно быть ближе к спектру i, чем предсказание самой структуры i:
            relu(iso_margin + L(pred_i, y_i) − L(pred_j, y_i)). Цель задачи — порядок изомеров (iso-MRR), а не косинус.
  итог = e2e + frag_kd · KD + iso_w · iso.
model.step = magma_step — как у чекпойнта; на наш цикл не влияет (вес MAGMa в нашем лоссе 0).

Режимы (что учится):
  cal  — F-cal: вход граформера (graph_node_feature: проекция признаков атома вместе с эмбеддингами CE / аддукта /
         прибора), output_map и нормы — калибровка CE и прибора при минимальном забывании;
  dec  — F1: граформер заморожен, учатся декодер интенсивностей и проекции токенов;
  full — F2: все веса; lr граформера × enc_lr_mult.
Регуляризация L2-SP — развязанная (как weight decay в AdamW): после шага оптимизатора θ ← θ − lr_группы · λ · (θ − θ₀)
по обучаемым весам (через Adam штраф нормировался бы и переставал быть квадратичной тягой к θ₀). lr — разогрев +
косинус по max(шаг / max_steps, время обучения / бюджет); время — только цикл обучения (без загрузки и val старта),
копится по сессиям. AMP fp16 (+ GradScaler) с LinSAT в fp32; шаги, пропущенные scaler (inf / NaN), считаются; OOM —
батч пропускается, scaler остаётся согласованным. K2 (заместитель, --k2-drop-b): после трети бюджета лосс val B хуже
старта больше порога — стоп.
Данные: батчи по молекулам (элементы одной структуры и аддукта подряд — граф featurize один раз), кластеры формулы
(iso_cluster структур одной формулы и аддукта подряд), бюджет B·N²; смесь A:B (--mix-b — строк B на строку A за эпоху,
с возвращением); внутренний val (val = True) не обучается — на его фиксированной части считаются val-косинус по
источникам (шаг 0 — стартовая модель), доля верно упорядоченных пар изомеров и Jaccard наборов фрагментов с учителем;
по val-косинусу выбирается лучший экспорт.
Пропускная способность: элементы / (шаг GPU + ожидание загрузчика) — по стене; доля ожидания загрузчика — в сводке.
Резюме: state.pt (модель, оптимизатор, scaler, шаг, эпоха и позиция в ней, лучший val, RNG, θ₀) каждые ckpt_minutes и
в конце; экспорт export_best.pt / export_last.pt — {hyper_parameters, state_dict} (строгая загрузка раннером); при
резюме export_best.pt прошлой сессии переносится в --out, если его там нет.

  python -m casmi.glft.train --items artifacts/glft/data --init glacier.pt --out artifacts/glft/run_F2 --mode full \\
         [--src AB --mix-b 1.0] [--hours 10.5] [--max-steps 100000] [--resume artifacts/glft/run_F2/state.pt]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd

ENC_PREFIX = "root_module."
CAL_PREFIXES = ("root_module.graph_node_feature.", "output_map.")
LOSS_KEYS = ("A", "B", "all")


@dataclass
class TrainConfig:
    mode: str = "full"              # cal | dec | full
    src: str = "AB"                 # A | AB
    mix_b: float = 1.0              # строк B на строку A за эпоху (AB)
    lr: float = 1e-4
    enc_lr_mult: float = 0.1
    warmup: int = 500
    max_steps: int = 100_000
    hours: float = 10.5             # бюджет этой сессии (стена, вместе с загрузкой)
    total_hours: float = 0.0        # бюджет косинуса — время цикла обучения всех сессий (0 — эта сессия последняя)
    reserve_min: float = -1.0       # запас до конца бюджета (финальный val, экспорт); < 0 — авто: 10% hours, 5…20 мин
    l2sp: float = 0.1               # развязанная L2-SP: доля тяги к θ₀ на единицу lr за шаг
    weight_decay: float = 0.0
    frag_kd: float = 1.0            # вес согласия выбора фрагментов с учителем (cal / full; dec — не нужен)
    frag_kd_t: float = 1.0          # температура KL по атомам
    iso_w: float = 0.5              # вес изомерного отступа
    iso_margin: float = 0.05        # отступ в единицах косинуса
    iso_cluster: int = 3            # структур одной формулы и аддукта подряд в порядке эпохи (≤ 1 — без кластеров)
    bs: int = 16                    # элементов в батче, не больше
    atom_budget: int = 40 * 40 * 16  # B · N² (N — максимум тяжёлых атомов батча)
    max_heavy: int = 80             # крупнее — не учим (память)
    grad_clip: float = 1.0
    amp: bool = True
    val_items: int = 2000
    val_every: int = 1000
    patience: int = 0               # остановка без улучшения val столько оценок (0 — нет)
    k2_drop_b: float = 0.0          # K2 (заместитель): после трети бюджета лосс val B (публичные / NP) хуже старта
                                    # больше чем на столько — стоп (лучший экспорт остаётся); 0 — выкл.
    ckpt_minutes: float = 30.0
    num_workers: int = 3
    seed: int = 0
    magma_step: int = 74352
    log_every: int = 50


def reserve_minutes(cfg: TrainConfig) -> float:
    """Запас до конца сессии: заданный или авто — 10% бюджета, не меньше 5 и не больше 20 мин."""
    if cfg.reserve_min >= 0:
        return float(cfg.reserve_min)
    return float(min(20.0, max(5.0, 0.1 * cfg.hours * 60)))


# ---------------- данные ----------------

def load_items(items_dir: Path, src: str = "AB") -> pd.DataFrame:
    """items_*.parquet (G2) → кадр элементов с канонической формой prepare_entry (как у раннера) и числом тяжёлых
    атомов; элементы с отклонённым SMILES — мимо."""
    from casmi.glft import msp, score
    msp.load()
    files = sorted(Path(items_dir).glob("items_*.parquet"))
    if not files:
        raise FileNotFoundError(f"нет items_*.parquet в {items_dir}")
    d = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    d = d[d["src"].isin(list(src))].reset_index(drop=True)
    if "form" not in d.columns:
        d["form"] = ""
    d["form"] = d["form"].fillna("").astype(str)
    can = {s: score.canon_heavy(s) for s in pd.unique(d["smiles"])}
    d["can"] = d["smiles"].map(lambda s: can[s][0])
    d["heavy"] = d["smiles"].map(lambda s: can[s][1]).astype(np.int64)
    return d[d["can"].notna()].reset_index(drop=True)


def cluster_order(order: np.ndarray, ckey: np.ndarray, size: int, rng) -> np.ndarray:
    """Порядок групп эпохи → кластеры: группы с одним ключом кластера (формула | аддукт) подряд кусками ≤ size,
    куски — в случайном порядке (внутри ключа порядок — исходный, уже перемешанный)."""
    if size <= 1 or len(order) == 0:
        return order
    codes = pd.factorize(ckey)[0]
    o = np.lexsort((np.arange(len(order)), codes))
    oc, cs = order[o], codes[o]
    chunks, start = [], 0
    for i in range(1, len(o) + 1):
        if i == len(o) or cs[i] != cs[start] or i - start >= size:
            chunks.append(oc[start:i])
            start = i
    return np.concatenate([chunks[i] for i in rng.permutation(len(chunks))])


def epoch_batches(d: pd.DataFrame, cfg: TrainConfig, epoch: int) -> list[list[int]]:
    """Батчи эпохи (позиции строк d): группы (ключ, аддукт) в случайном порядке, B прореживается / добирается до
    mix_b · |A| с возвращением; группы одной формулы и аддукта — кластерами по iso_cluster (пары изомеров в батче);
    внутри группы порядок CE сохраняется; батч — до bs элементов и бюджета B·N²."""
    rng = np.random.default_rng(cfg.seed * 1_000_003 + epoch)
    g = d.groupby(["key", "adduct"], sort=False).indices
    groups = list(g.values())
    src = np.array([d["src"].iat[ix[0]] for ix in groups])
    heavy = np.array([int(d["heavy"].iat[ix[0]]) for ix in groups])
    ok = heavy <= cfg.max_heavy
    ia = np.flatnonzero(ok & (src == "A"))
    ib = np.flatnonzero(ok & (src == "B"))
    order = list(ia)
    if len(ib) and ("B" in cfg.src):
        if len(ia):
            n_a = sum(len(groups[i]) for i in ia)
            mean_b = np.mean([len(groups[i]) for i in ib])
            n_take = int(round(cfg.mix_b * n_a / max(mean_b, 1e-9)))
            order += list(rng.choice(ib, n_take, replace=n_take > len(ib)))
        else:
            order += list(ib)
    order = np.array(order, np.int64)
    rng.shuffle(order)
    if cfg.iso_cluster > 1 and "form" in d.columns and len(order):
        form, add = d["form"].to_numpy(), d["adduct"].to_numpy()
        ckey = np.array([f"{form[groups[gi][0]]}|{add[groups[gi][0]]}" for gi in order], dtype=object)
        order = cluster_order(order, ckey, cfg.iso_cluster, rng)
    batches, cur, n_max = [], [], 0
    for gi in order:
        ix = list(groups[gi])
        h = int(heavy[gi])
        nm = max(n_max, h)
        if cur and (len(cur) + len(ix) > cfg.bs or (len(cur) + len(ix)) * nm * nm > cfg.atom_budget):
            batches.append(cur)
            cur, nm = [], h
        cur = cur + ix
        n_max = nm
        while len(cur) > cfg.bs:                 # группа больше батча (много CE) — режется
            batches.append(cur[:cfg.bs])
            cur = cur[cfg.bs:]
    if cur:
        batches.append(cur)
    return batches


def iso_pairs(form, key, adduct, ce, instr) -> np.ndarray:
    """Пары (i, j) элементов батча: одна формула (непустая), аддукт, CE и прибор, разные структуры — предсказание j
    против спектра i (изомерный отступ). → int64 [P, 2]."""
    n = len(form)
    out = [(i, j) for i in range(n) for j in range(n)
           if i != j and form[i] and form[i] == form[j] and key[i] != key[j] and adduct[i] == adduct[j]
           and ce[i] == ce[j] and instr[i] == instr[j]]
    return np.asarray(out, np.int64).reshape(-1, 2)


class BatchData:
    """Батч позиций → собранный батч IntenDataset.collate_fn (CPU) с таргетами и парами изомеров; featurize с LRU в
    каждом процессе."""

    def __init__(self, d: pd.DataFrame, hp: dict, batches: list[list[int]]):
        cols = ("can", "adduct", "ce", "instr", "mz", "it", "prec", "key", "form")
        self.cols = {c: (d[c].to_numpy() if c in d.columns else np.full(len(d), "", dtype=object)) for c in cols}
        self.hp, self.batches, self.fz = hp, batches, None

    def __len__(self):
        return len(self.batches)

    def _featurizer(self):
        if self.fz is None:
            from casmi.glft import msp
            from casmi.glr.core import Featurizer
            msp.load()

            class _M:  # параметры TreeProcessor из гиперпараметров (модель в воркере не нужна)
                pe_embed_k = self.hp.get("pe_embed_k", 0)
                embed_elem_group = self.hp.get("embed_elem_group", False)
                multi_hop_max_dist = self.hp.get("multi_hop_max_dist", 5)

            self.fz = Featurizer(_M, cache_size=2048)
        return self.fz

    def __getitem__(self, i: int) -> dict:
        from ms_pred.glacier import dataset as gl_ds
        fz, c = self._featurizer(), self.cols
        pos = self.batches[i]
        items = []
        for j in pos:
            it = fz((c["can"][j], c["adduct"][j], c["instr"][j], float(c["ce"][j])))
            it["name"] = str(c["key"][j])
            it["inten_targs"] = np.stack([np.asarray(c["mz"][j], np.float32), np.asarray(c["it"][j], np.float32)], 1)
            it["precursor"] = float(c["prec"][j])
            items.append(it)
        out = gl_ds.IntenDataset.collate_fn(items)
        out["iso_pairs"] = iso_pairs(*(c[k][pos] for k in ("form", "key", "adduct", "ce", "instr")))
        return out


# ---------------- модель ----------------

FIXED_ATTR = "_casmi_fixed"


def mark_fixed(model) -> set:
    """Параметры, которые в ms-pred не обучаются (one-hot таблицы, частоты эмбеддингов) — их requires_grad не трогаем."""
    fixed = {n for n, p in model.named_parameters() if not p.requires_grad}
    setattr(model, FIXED_ATTR, fixed)
    return fixed


def set_trainable(model, mode: str) -> dict:
    """requires_grad по режиму → {'n_train', 'n_frozen'} (без фиксированных параметров ms-pred)."""
    fixed = getattr(model, FIXED_ATTR, None)
    if fixed is None:
        fixed = mark_fixed(model)
    if mode not in ("cal", "dec", "full"):
        raise ValueError(f"режим {mode}: cal | dec | full")
    n_tr = n_fr = 0
    for n, p in model.named_parameters():
        if n in fixed:
            p.requires_grad = False
            continue
        if mode == "full":
            on = True
        elif mode == "dec":
            on = not n.startswith(ENC_PREFIX)
        else:
            on = n.startswith(CAL_PREFIXES) or "norm" in n.lower()
        p.requires_grad = on
        if on:
            n_tr += p.numel()
        else:
            n_fr += p.numel()
    return {"n_train": n_tr, "n_frozen": n_fr}


def param_groups(model, cfg: TrainConfig) -> list[dict]:
    enc, rest = [], []
    for n, p in model.named_parameters():
        if p.requires_grad:
            (enc if n.startswith(ENC_PREFIX) else rest).append(p)
    out = []
    if enc:
        out.append({"params": enc, "lr": cfg.lr * cfg.enc_lr_mult, "base_lr": cfg.lr * cfg.enc_lr_mult, "name": "enc"})
    if rest:
        out.append({"params": rest, "lr": cfg.lr, "base_lr": cfg.lr, "name": "rest"})
    return out


def anchor(model) -> dict:
    """θ₀ обучаемых весов (на устройстве модели)."""
    return {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}


def l2sp(model, theta0: dict):
    """Σ‖θ − θ₀‖² по обучаемым весам — расстояние до старта (для журнала; тяга — l2sp_pull)."""
    import torch
    tot = None
    for n, p in model.named_parameters():
        if p.requires_grad and n in theta0:
            v = (p.detach() - theta0[n].to(p.device)).pow(2).sum()
            tot = v if tot is None else tot + v
    return tot if tot is not None else torch.zeros((), device=next(model.parameters()).device)


def l2sp_pull(opt, anchors: dict, lam: float) -> None:
    """Развязанная L2-SP после шага оптимизатора: θ ← θ − lr_группы · λ · (θ − θ₀) (anchors — id(параметра) → θ₀)."""
    import torch
    if lam <= 0:
        return
    with torch.no_grad():
        for gr in opt.param_groups:
            a = float(gr["lr"]) * lam
            for p in gr["params"]:
                t0 = anchors.get(id(p))
                if t0 is not None:
                    p.add_(p - t0, alpha=-a)


def lr_factor(step: int, frac_time: float, cfg: TrainConfig) -> float:
    """Линейный разогрев, затем косинус по прогрессу max(шаг / max_steps, время / бюджет); время — накопленное по
    всем сессиям время цикла обучения."""
    if step < cfg.warmup:
        return (step + 1) / cfg.warmup
    prog = max((step - cfg.warmup) / max(1, cfg.max_steps - cfg.warmup), frac_time)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))


def fp32_linsat(model) -> None:
    """node_ranking (LinSAT, внутри выбора фрагментов) — всегда в fp32, вне autocast."""
    import torch
    orig = model.node_ranking

    def node_ranking(breakpoint_logit, num_atoms):
        dev = breakpoint_logit.device.type
        with torch.autocast(device_type=dev, enabled=False):
            return orig(breakpoint_logit.float(), num_atoms)

    model.node_ranking = node_ranking


def build_teacher(hp: dict, sd: dict, device):
    """Замороженная стартовая модель (учитель выбора фрагментов)."""
    from casmi.glft import score
    t = score.build_model(hp, sd)
    for p in t.parameters():
        p.requires_grad = False
    fp32_linsat(t)
    return t.to(device).eval()


def _fwd_kwargs(model, b: dict) -> dict:
    return dict(graphormer_input=b["graphormer_input"], num_atoms=b["num_atoms"], adducts=b["adducts"],
                collision_engs=b["collision_engs"], root_form_vecs=b["root_form_vecs"], masses=b["masses"],
                adduct_mass_shifts=b["adduct_mass_shifts"], atom_form_vecs=b["atom_form_vecs"],
                adj_matrices=b["adj_matrices"], atom_hs=b["atom_hs"], total_hs=b["total_hs"],
                instruments=b["instruments"] if model.embed_instrument else None)


def teacher_breakpoints(teacher, b: dict) -> dict:
    """Логиты точек разрыва и числа разрывов учителя (граформер + декодер фрагментов, без интенсивностей)."""
    import torch
    with torch.no_grad():
        emb = teacher.molecular_embedding(b["adducts"], b["collision_engs"], graphormer_input=b["graphormer_input"],
                                          instruments=b["instruments"] if teacher.embed_instrument else None)
        return teacher.breakpoint_forward(emb["node_embeddings"], emb["root_tokens"], b["num_atoms"],
                                          b["root_form_vecs"])


def frag_kd_loss(s_bp: dict, t_bp: dict, num_atoms, temp: float = 1.0):
    """KL(учитель ‖ ученик) по атомам логитов точек разрыва (паддинг атомов замаскирован) + KL по числу разрывов;
    последний слой декодера, среднее по слотам точек разрыва."""
    import torch
    import torch.nn.functional as F
    s = s_bp["frag_logits"][-1].float()
    t = t_bp["frag_logits"][-1].float()
    B, M, N = s.shape
    m = (torch.arange(N, device=s.device)[None, :] < num_atoms[:, None].to(s.device))[:, None, :].expand(B, M, N)
    ls = torch.log_softmax((s / temp).masked_fill(~m, -1e9), -1)
    lt = torch.log_softmax((t / temp).masked_fill(~m, -1e9), -1)
    kl_at = (lt.exp() * (lt - ls)).masked_fill(~m, 0.0).sum(-1)
    cs = s_bp["frag_card_logits"][-1].float()
    ct = t_bp["frag_card_logits"][-1].float()
    lct = F.log_softmax(ct, -1)
    kl_card = (lct.exp() * (lct - F.log_softmax(cs, -1))).sum(-1)
    return (kl_at + kl_card).mean()


def step_losses(model, b: dict, cfg: TrainConfig, teacher=None) -> dict:
    """Лоссы батча: e2e (среднее и по элементам), изомерный отступ (и число верно упорядоченных пар), KD фрагментов
    (если задан учитель) и итог. → dict(loss, e2e, per, iso, iso_n, iso_hits, kd, pred)."""
    import torch
    t_bp = teacher_breakpoints(teacher, b) if teacher is not None else None
    pred = model.forward(**_fwd_kwargs(model, b), include_magma=False)
    out = pred["inten_pred_end_to_end"]["output"].float()
    targ = b["inten_targs"].float()
    per = model.cos_loss_sparse(out, targ)["loss"]
    e2e = per.mean()
    total = e2e
    res = {"e2e": e2e, "per": per, "iso": None, "iso_n": 0, "iso_hits": 0, "kd": None, "pred": pred}
    pairs = b.get("iso_pairs")
    if pairs is not None and len(pairs):
        pr = (pairs.to(out.device).long() if isinstance(pairs, torch.Tensor)
              else torch.as_tensor(np.asarray(pairs), dtype=torch.long, device=out.device)).view(-1, 2)
        ii, jj = pr[:, 0], pr[:, 1]
        l_ij = model.cos_loss_sparse(out[jj], targ[ii])["loss"]
        l_ii = per[ii]
        iso = torch.relu(cfg.iso_margin + l_ii - l_ij).mean()
        res.update(iso=iso, iso_n=int(len(pr)), iso_hits=int((l_ii.detach() < l_ij.detach()).sum()))
        if cfg.iso_w > 0:
            total = total + cfg.iso_w * iso
    if t_bp is not None:
        kd = frag_kd_loss(pred["breakpoints_pred"], t_bp, b["num_atoms"], cfg.frag_kd_t)
        res["kd"] = kd
        if cfg.frag_kd > 0:
            total = total + cfg.frag_kd * kd
    res["loss"] = total
    return res


def frag_sets(pred: dict) -> list[frozenset]:
    """Наборы предсказанных фрагментов по элементам батча (маска атомов фрагмента → байты)."""
    fr = pred["frags_pred"]["fragments"].detach().cpu().numpy().astype(bool)
    cnt = pred["frags_pred"]["fragment_count"].detach().cpu().numpy().astype(np.int64)
    pk = np.packbits(fr, axis=1) if fr.ndim == 2 and len(fr) else np.zeros((0, 0), np.uint8)
    out, s = [], 0
    for c in cnt:
        out.append(frozenset(pk[i].tobytes() for i in range(s, s + int(c))))
        s += int(c)
    return out


def jaccard(a: frozenset, b: frozenset) -> float:
    u = len(a | b)
    return 1.0 if u == 0 else len(a & b) / u


def export(model, hp: dict, path: Path, meta: dict) -> None:
    """{hyper_parameters, state_dict} (fp32, CPU) + мета — формат casmi26-glacier, строгая загрузка раннером."""
    import torch
    sd = {k: v.detach().float().cpu() if v.is_floating_point() else v.detach().cpu()
          for k, v in model.state_dict().items()}
    tmp = Path(str(path) + ".tmp")
    torch.save({"hyper_parameters": dict(hp), "state_dict": sd, "casmi_meta": meta}, tmp)
    os.replace(tmp, path)


def make_val(dv: pd.DataFrame, hp: dict, cfg: TrainConfig) -> dict:
    """Фиксированные батчи внутреннего val по источникам (A — timsTOF, B — публичные)."""
    out = {}
    vcfg = TrainConfig(**{**asdict(cfg), "seed": 0, "src": "A"})
    for s in ("A", "B"):
        x = dv[dv["src"].to_numpy() == s].reset_index(drop=True)
        if len(x):
            out[s] = BatchData(x, hp, epoch_batches(x.assign(src="A"), vcfg, 0))
    return out


def run_val(model, vals: dict, device, amp: bool, cfg: TrainConfig, ref: dict | None = None,
            want_frags: bool = False) -> tuple[dict, dict | None]:
    """Внутренний val: средний e2e-лосс (1 − косинус) по источникам и общий (взвешенный по элементам), доля верно
    упорядоченных пар изомеров iso_acc_<src> и (если задан ref — наборы фрагментов учителя) средний Jaccard наборов
    фрагментов jac_<src>, jac_min. → (метрики, наборы фрагментов по источникам и батчам, если want_frags)."""
    import torch
    from casmi.glft.score import batch_to_device
    was = model.training
    model.eval()
    res, tot, n = {}, 0.0, 0
    frags = {} if want_frags else None
    with torch.no_grad():
        for s, data in vals.items():
            ts, ns, ih, ip, js, jn = 0.0, 0, 0, 0, 0.0, 0
            fl = []
            for i in range(len(data)):
                b = batch_to_device(data[i], device)
                with torch.autocast(device_type=device.type, dtype=torch.float16,
                                    enabled=amp and device.type == "cuda"):
                    r = step_losses(model, b, cfg, None)
                ts += float(r["per"].sum())
                ns += int(r["per"].numel())
                ih, ip = ih + r["iso_hits"], ip + r["iso_n"]
                if want_frags or ref is not None:
                    fs = frag_sets(r["pred"])
                    if want_frags:
                        fl.append(fs)
                    if ref is not None and s in ref:
                        js += sum(jaccard(a, c) for a, c in zip(fs, ref[s][i]))
                        jn += len(fs)
            res[s] = ts / max(ns, 1)
            res[f"iso_acc_{s}"] = ih / ip if ip else None
            if ref is not None:
                res[f"jac_{s}"] = js / jn if jn else None
            if want_frags:
                frags[s] = fl
            tot, n = tot + ts, n + ns
    if was:
        model.train()
    res["all"] = tot / max(n, 1)
    if ref is not None:
        js = [res[f"jac_{s}"] for s in vals if res.get(f"jac_{s}") is not None]
        res["jac_min"] = min(js) if js else None
    return res, frags


def _fmt_val(v: dict) -> str:
    d = {k: round(1 - v[k], 4) for k in LOSS_KEYS if k in v}
    d.update({k: round(x, 4) for k, x in v.items() if (k.startswith("jac") or k.startswith("iso_acc")) and x is not None})
    return json.dumps(d)


# ---------------- цикл ----------------

def _rng_state() -> dict:
    import torch
    st = {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def _set_rng(st: dict) -> None:
    import torch
    random.setstate(st["py"])
    np.random.set_state(st["np"])
    torch.set_rng_state(st["torch"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def train(cfg: TrainConfig, items_dir: Path, init: Path, out: Path, resume: Path | None = None,
          device: str | None = None, log=print, max_batches: int | None = None) -> dict:
    """Дообучение → сводка (summary.json): шаги, пропускная способность (по стене и по шагам), ожидание загрузчика,
    память, val-косинус / Jaccard фрагментов / порядок пар изомеров старта, лучший и последний, экспорт."""
    import torch
    from torch.utils.data import DataLoader

    from casmi.glft import score
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    hp, sd = score.read_checkpoint(str(init))
    model = score.build_model(hp, sd)
    model.step = cfg.magma_step
    mark_fixed(model)
    counts = set_trainable(model, cfg.mode)
    fp32_linsat(model)
    model.to(dev).train()
    teacher = build_teacher(hp, sd, dev)
    use_kd = cfg.frag_kd > 0 and cfg.mode != "dec"
    theta0 = anchor(model)
    groups = param_groups(model, cfg)
    opt = torch.optim.AdamW(groups, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and dev.type == "cuda")
    d = load_items(items_dir, cfg.src)
    dv = d[d["val"].to_numpy(bool)].sort_values(["key", "adduct", "ce"])
    dv = pd.concat([g.head(cfg.val_items) for _, g in dv.groupby("src")]) if len(dv) else dv
    dt = d[~d["val"].to_numpy(bool)].reset_index(drop=True)
    val = make_val(dv, hp, cfg)
    st = {"step": 0, "epoch": 0, "pos": 0, "best": None, "val0": None, "items": 0, "hist": [], "vals": [],
          "t_train": 0.0, "n_oom": 0, "amp_skipped": 0}
    if resume is not None and Path(resume).exists():
        ck = torch.load(resume, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        st.update(ck["state"])
        theta0 = {k: v.to(dev) for k, v in ck["theta0"].items()}          # на устройство один раз
        _set_rng(ck["rng"])
        rdir = Path(resume).resolve().parent
        if rdir != out.resolve():                       # лучший экспорт прошлой сессии — в эту папку
            for f in ("export_best.pt",):
                if (rdir / f).exists() and not (out / f).exists():
                    shutil.copy2(rdir / f, out / f)
        if not (out / "export_best.pt").exists():
            log("резюме: нет export_best.pt прошлой сессии — лучший экспорт будет только из этой сессии")
        log(f"резюме: шаг {st['step']}, эпоха {st['epoch']}, позиция {st['pos']}, лучший val {st['best']}")
    anchors = {id(p): theta0[n] for n, p in model.named_parameters() if p.requires_grad and n in theta0}
    reserve = reserve_minutes(cfg)
    meta = {"init": str(init), "config": asdict(cfg), "params": counts, "n_items": int(len(dt)),
            "n_val_items": int(len(dv)), "by_src": {str(k): int(v) for k, v in dt["src"].value_counts().items()},
            "reserve_min": reserve, "frag_kd_active": use_kd}
    log(f"GLACIER-ft: режим {cfg.mode}, обучаемых {counts['n_train']:,} / заморожено {counts['n_frozen']:,}; элементов "
        f"{len(dt)} ({meta['by_src']}), val {len(dv)}; KD фрагментов {'да' if use_kd else 'нет'}, изомерный отступ "
        f"{cfg.iso_w}; устройство {dev}")
    _, ref = run_val(teacher, val, dev, cfg.amp, cfg, want_frags=True)      # фрагменты учителя на val
    if st["val0"] is None:
        st["val0"], _ = run_val(model, val, dev, cfg.amp, cfg, ref=ref)
        st["best"] = st["val0"]["all"]
        st["vals"].append({"step": 0, **st["val0"]})
        export(model, hp, out / "export_best.pt", {**meta, "step": 0, "val": st["val0"]})
        log(f"val старта {_fmt_val(st['val0'])}")
    deadline = t0 + cfg.hours * 3600 - reserve * 60
    t_prev = float(st.get("t_train", st.get("t_used", 0.0)))          # время цикла прошлых сессий
    t_loop0 = time.time()
    budget = (cfg.total_hours * 3600 - reserve * 60) if cfg.total_hours > 0 else t_prev + max(deadline - t_loop0, 1.0)
    budget = max(budget, 1.0)
    last_ck = time.time()
    t_items, t_run, t_wait, stop, bad, n_steps = 0, 0.0, 0.0, None, 0, 0
    t_loop_end = None

    def loop_time() -> float:
        return (t_loop_end or time.time()) - t_loop0

    def save_state():
        st["t_train"] = t_prev + loop_time()
        tmp = out / "state.pt.tmp"
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(), "state": st,
                    "theta0": theta0, "rng": _rng_state(), "config": asdict(cfg), "hp": hp}, tmp)
        os.replace(tmp, out / "state.pt")

    def record_val(vv: dict) -> None:
        st["vals"].append({"step": st["step"], **vv})

    while stop is None:
        batches = epoch_batches(dt, cfg, st["epoch"])
        data = BatchData(dt, hp, batches[st["pos"]:])
        loader = DataLoader(data, batch_size=None, shuffle=False, num_workers=cfg.num_workers,
                            persistent_workers=False, prefetch_factor=4 if cfg.num_workers else None)
        t_ep, ep_items = time.time(), 0
        t_last = time.time()
        for batch in loader:
            t_wait += time.time() - t_last              # ожидание загрузчика (featurize на CPU)
            if time.time() > deadline:
                stop = "budget"
                break
            if st["step"] >= cfg.max_steps:
                stop = "max_steps"
                break
            if max_batches is not None and st["step"] >= max_batches:
                stop = "max_batches"
                break
            frac = (t_prev + time.time() - t_loop0) / budget
            f = lr_factor(st["step"], frac, cfg)
            for gr in opt.param_groups:
                gr["lr"] = gr["base_lr"] * f
            ts = time.time()
            st["pos"] += 1
            unscaled, skipped = False, False
            try:
                b = score.batch_to_device(batch, dev)
                with torch.autocast(device_type=dev.type, dtype=torch.float16,
                                    enabled=cfg.amp and dev.type == "cuda"):
                    r = step_losses(model, b, cfg, teacher if use_kd else None)
                opt.zero_grad(set_to_none=True)
                scaler.scale(r["loss"]).backward()
                scaler.unscale_(opt)
                unscaled = True
                gn = torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], cfg.grad_clip)
                s0 = scaler.get_scale() if scaler.is_enabled() else None
                scaler.step(opt)
                scaler.update()
                skipped = s0 is not None and scaler.get_scale() < s0     # inf / NaN — шаг пропущен scaler
                if not skipped:
                    l2sp_pull(opt, anchors, cfg.l2sp)
            except torch.OutOfMemoryError:          # батч не влез: пропуск (счёт — в сводку и ворота K1)
                opt.zero_grad(set_to_none=True)
                b = r = None
                if unscaled and scaler.is_enabled():  # unscale_ уже записан — без update следующий unscale_ упадёт
                    try:
                        scaler.update()
                    except RuntimeError as e:
                        log(f"scaler.update после OOM: {e}")
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                st["n_oom"] = st.get("n_oom", 0) + 1
                log(f"OOM на шаге {st['step']} (всего {st['n_oom']})")
                t_last = time.time()
                continue
            n_b = int(r["per"].numel())
            st["step"] += 1
            n_steps += 1
            st["items"] += n_b
            if skipped:
                st["amp_skipped"] = st.get("amp_skipped", 0) + 1
            t_items += n_b
            ep_items += n_b
            t_run += time.time() - ts
            if st["step"] % cfg.log_every == 0:
                rec = {"step": st["step"], "epoch": st["epoch"], "loss": float(r["loss"].detach()),
                       "e2e": float(r["e2e"].detach()),
                       "iso": float(r["iso"].detach()) if r["iso"] is not None else None, "iso_n": r["iso_n"],
                       "kd": float(r["kd"].detach()) if r["kd"] is not None else None,
                       "l2sp_dist": float(l2sp(model, theta0)), "lr": opt.param_groups[-1]["lr"], "gn": float(gn),
                       "scale": scaler.get_scale() if scaler.is_enabled() else None,
                       "amp_skipped": st.get("amp_skipped", 0),
                       "items_s": ep_items / max(time.time() - t_ep, 1e-9),
                       "wait_share": t_wait / max(t_wait + t_run, 1e-9),
                       "mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0.0,
                       "elapsed_h": (time.time() - t0) / 3600}
                st["hist"].append(rec)
                log(json.dumps(rec))
            if st["step"] % cfg.val_every == 0:
                vv, _ = run_val(model, val, dev, cfg.amp, cfg, ref=ref)
                record_val(vv)
                v = vv["all"]
                log(f"шаг {st['step']}: val {_fmt_val(vv)} (старт {1 - st['val0']['all']:.4f}, лучший "
                    f"{1 - st['best']:.4f})")
                if v < st["best"]:
                    st["best"] = v
                    bad = 0
                    export(model, hp, out / "export_best.pt", {**meta, "step": st["step"], "val": vv})
                else:
                    bad += 1
                    if cfg.patience and bad >= cfg.patience:
                        stop = "patience"
                        break
                if (cfg.k2_drop_b > 0 and "B" in vv and (t_prev + time.time() - t_loop0) > budget / 3
                        and vv["B"] - st["val0"]["B"] > cfg.k2_drop_b):
                    stop = "k2"
                    log(f"K2: val B хуже старта на {vv['B'] - st['val0']['B']:.4f} > {cfg.k2_drop_b} — стоп")
                    break
            if time.time() - last_ck > cfg.ckpt_minutes * 60:
                save_state()
                last_ck = time.time()
            t_last = time.time()                         # val и сохранение — не ожидание загрузчика
        else:
            st["epoch"] += 1
            st["pos"] = 0
            continue
    t_loop_end = time.time()
    vl, _ = run_val(model, val, dev, cfg.amp, cfg, ref=ref)
    record_val(vl)
    if vl["all"] < st["best"]:
        st["best"] = vl["all"]
        export(model, hp, out / "export_best.pt", {**meta, "step": st["step"], "val": vl})
    export(model, hp, out / "export_last.pt", {**meta, "step": st["step"], "val": vl})
    save_state()
    best = min(st["vals"], key=lambda r: r["all"])
    v0 = st["val0"]
    steps_all = max(st["step"], 1)
    summ = {"stop": stop, "step": st["step"], "epoch": st["epoch"], "items": st["items"],
            "n_oom": st.get("n_oom", 0), "amp_skipped": st.get("amp_skipped", 0),
            "amp_skip_share": st.get("amp_skipped", 0) / steps_all,
            "items_per_s_wall": t_items / max(t_run + t_wait, 1e-9),
            "items_per_s_train": t_items / max(t_run, 1e-9),
            "loader_wait_share": t_wait / max(t_run + t_wait, 1e-9),
            "setup_minutes": (t_loop0 - t0) / 60, "train_minutes": loop_time() / 60,
            "train_minutes_total": (t_prev + loop_time()) / 60, "steps_session": n_steps,
            "val0": v0, "val_best": best, "val_last": vl, "val_loss_last": vl["all"],
            "d_cos_best": {k: v0[k] - best[k] for k in LOSS_KEYS if k in v0 and k in best},
            "d_cos_last": {k: v0[k] - vl[k] for k in LOSS_KEYS if k in v0 and k in vl},
            "frag_jaccard_best": best.get("jac_min"), "frag_jaccard_last": vl.get("jac_min"),
            "frag_jaccard_min": min((r["jac_min"] for r in st["vals"] if r.get("jac_min") is not None), default=None),
            "vals": st["vals"],
            "max_mem_gb": torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else None,
            "hours": (time.time() - t0) / 3600, **meta}
    (out / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False, default=str))
    log(f"итог: {json.dumps({k: summ[k] for k in ('stop', 'step', 'items_per_s_wall', 'loader_wait_share', 'd_cos_best', 'frag_jaccard_best', 'amp_skip_share', 'train_minutes', 'max_mem_gb')}, default=str)}")
    return summ


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--items", required=True)
    ap.add_argument("--init", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--max-batches", type=int, default=None, help="смоук: столько шагов")
    for f in fields(TrainConfig):
        name = "--" + f.name.replace("_", "-")
        if f.type in ("bool", bool):
            ap.add_argument(name, type=lambda s: s.lower() in ("1", "true", "yes"), default=f.default)
        else:
            typ = {"int": int, "float": float, "str": str}.get(str(f.type), str)
            ap.add_argument(name, type=typ, default=f.default)
    return ap


def main(argv=None) -> dict:
    a = build_parser().parse_args(argv)
    cfg = TrainConfig(**{f.name: getattr(a, f.name) for f in fields(TrainConfig)})
    return train(cfg, Path(a.items), Path(a.init), Path(a.out), Path(a.resume) if a.resume else None, a.device,
                 max_batches=a.max_batches)


if __name__ == "__main__":
    main()
