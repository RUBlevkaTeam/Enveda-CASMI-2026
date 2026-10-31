"""FPNet на torch: трансформер над пиками спектра → логиты 2048 бит Morgan.

Токен пика = фурье-признаки m/z и нейтральной потери (прекурсор − m/z; точная масса несёт состав)
+ эмбеддинги номинальных масс + интенсивность. Глобальный токен = масса прекурсора, аддукт, прибор,
энергия соударения, полярность. Выход — [глобальный токен; среднее по пикам] → MLP → 2048 логитов.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from casmi import fpnet

DEFAULT_CFG = {"d": 256, "layers": 4, "heads": 8, "ff": 1024, "dropout": 0.1, "n_fourier": 48,
               "lam_lo": 0.004, "lam_hi": 1000.0, "head_hidden": 1024}


class Fourier(nn.Module):
    """sin/cos(2π·x/λ) для λ, логарифмически равномерных в [lo, hi]. Фаза берётся по модулю 1 до умножения
    на 2π — аргумент синуса мал, точность ограничена только float32 самого x (~0.06 ppm)."""

    def __init__(self, n: int, lo: float, hi: float):
        super().__init__()
        self.register_buffer("inv", 1.0 / torch.logspace(math.log10(lo), math.log10(hi), n), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ph = torch.frac(x.float().unsqueeze(-1) * self.inv) * (2 * math.pi)
        return torch.cat([ph.sin(), ph.cos()], -1)


def _mlp(i: int, o: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(i, o), nn.GELU(), nn.Linear(o, o))


class FPNet(nn.Module):
    def __init__(self, cfg: dict | None = None):
        super().__init__()
        self.cfg = c = {**DEFAULT_CFG, **(cfg or {})}
        d = c["d"]
        self.four = Fourier(c["n_fourier"], c["lam_lo"], c["lam_hi"])
        nf = 2 * c["n_fourier"]
        self.mz_mlp, self.nl_mlp, self.prec_mlp = _mlp(nf, d), _mlp(nf, d), _mlp(nf, d)
        self.nom = nn.Embedding(2048, d)
        self.nl_nom = nn.Embedding(2048, d)
        self.int_proj = nn.Linear(3, d)
        self.adduct = nn.Embedding(len(fpnet.ADDUCTS) + 2, d)
        self.instr = nn.Embedding(len(fpnet.INSTRUMENTS), d)
        self.pol = nn.Embedding(2, d)
        self.ce_proj = nn.Linear(4, d)
        layer = nn.TransformerEncoderLayer(d, c["heads"], c["ff"], c["dropout"], activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, c["layers"], enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.head = nn.Sequential(nn.Linear(2 * d, c["head_hidden"]), nn.GELU(), nn.Dropout(c["dropout"]),
                                  nn.Linear(c["head_hidden"], fpnet.N_BITS))

    def forward(self, mz, it, pmz, adduct, instr, pol, ce):
        """mz, it: [B, L] (пустые пики — it = 0); pmz: [B]; adduct/instr/pol: [B] long; ce: [B, 4]."""
        it = it.float()
        valid = it > 0
        nl = (pmz.unsqueeze(1) - mz).clamp(min=0)
        rank = torch.arange(mz.shape[1], device=mz.device).float().div(fpnet.K_PEAKS).expand_as(it)
        itf = torch.stack([it.sqrt(), torch.log(it.clamp(min=1e-4)) / 10, rank], -1)
        tok = (self.mz_mlp(self.four(mz)) + self.nom(mz.round().long().clamp(0, 2047))
               + (self.nl_mlp(self.four(nl)) + self.nl_nom(nl.round().long().clamp(0, 2047))) * (nl > 0.5).unsqueeze(-1)
               + self.int_proj(itf))
        g = (self.prec_mlp(self.four(pmz)) + self.adduct(adduct) + self.instr(instr) + self.pol(pol)
             + self.ce_proj(ce)).unsqueeze(1)
        x = torch.cat([g, tok], 1)
        pad = torch.cat([torch.zeros_like(valid[:, :1]), ~valid], 1)
        x = self.norm(self.enc(x, src_key_padding_mask=pad))
        w = valid.unsqueeze(-1).float()
        mean = (x[:, 1:] * w).sum(1) / w.sum(1).clamp(min=1)
        return self.head(torch.cat([x[:, 0], mean], -1))


def batch_to_device(enc: dict[str, np.ndarray], sl, device) -> tuple:
    """Срез кодированных строк (fpnet.encode_rows) → тензоры входа; длина обрезается по максимуму пиков."""
    it = enc["it"][sl]
    n_pk = (it > 0).sum(1)
    L = max(int(n_pk.max()) if len(n_pk) else 1, 1)
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=device)  # noqa: E731
    return (t(enc["mz"][sl, :L], torch.float32), t(it[:, :L].astype(np.float32), torch.float32),
            t(enc["pmz"][sl], torch.float32), t(enc["adduct"][sl], torch.long), t(enc["instr"][sl], torch.long),
            t(enc["pol"][sl], torch.long), t(enc["ce"][sl], torch.float32))


def save_model(model: FPNet, path: Path, meta: dict | None = None) -> None:
    sd = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
    torch.save({"cfg": model.cfg, "state": sd, "meta": meta or {}}, path)


def load_model(path: Path, device="cpu") -> FPNet:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = FPNet(ck["cfg"])
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state"].items()})
    m.meta = ck.get("meta", {})
    return m.to(device).eval()


class Predictor:
    """Модели фолдов: models[k] обучена без структур фолда k."""

    def __init__(self, models: dict[int, FPNet], device="cpu"):
        self.models, self.device = models, device

    @classmethod
    def load(cls, d: Path, device="cpu", name: str = "fpnet") -> Predictor:
        import re
        models = {}
        for p in sorted(Path(d).glob(f"{name}_f*.pt")):
            m = re.fullmatch(rf"{name}_f(\d+)", p.stem)   # fpnet_f0_last.pt и т.п. — не модели ансамбля
            if m:
                models[int(m.group(1))] = load_model(p, device)
        if not models:
            raise FileNotFoundError(f"нет моделей fpnet_f*.pt в {d}")
        return cls(models, device)

    @torch.no_grad()
    def spectrum_logits(self, enc: dict[str, np.ndarray], folds: np.ndarray | None = None,
                        batch: int = 256) -> np.ndarray:
        """Логиты по спектрам [n, 2048]. folds: модель для каждой строки (OOF); None — среднее всех моделей."""
        n = len(enc["pmz"])
        out = np.zeros((n, fpnet.N_BITS), np.float32)
        order = np.argsort((enc["it"] > 0).sum(1), kind="stable")   # похожие длины в одном батче
        for k, m in self.models.items():
            sel = order if folds is None else order[folds[order] == k]
            for i in range(0, len(sel), batch):
                idx = sel[i:i + batch]
                lg = m(*batch_to_device(enc, idx, self.device)).float().cpu().numpy()
                out[idx] += lg / (len(self.models) if folds is None else 1)
        return out

    def molecule_logits(self, rows, folds: np.ndarray | None = None) -> dict[str, np.ndarray]:
        """Строки спектров (колонка molecule_id) → {молекула: средний логит по её спектрам}."""
        enc = fpnet.encode_rows(rows)
        lg = self.spectrum_logits(enc, folds)
        mol = rows["molecule_id"].to_numpy()
        order = np.argsort(mol, kind="stable")
        starts = np.flatnonzero(np.r_[True, mol[order][1:] != mol[order][:-1]])
        sums = np.add.reduceat(lg[order], starts, axis=0)
        counts = np.diff(np.r_[starts, len(order)])
        return {m: s / c for m, s, c in zip(mol[order][starts], sums, counts)}


def write_config(path: Path, **kw) -> None:
    Path(path).write_text(json.dumps(kw, indent=1, ensure_ascii=False))
