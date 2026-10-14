"""MSNet: молекула по всем её спектрам → логиты 2048 бит Morgan + эмбеддинг для сравнения с кандидатами.

Энкодер спектра — ствол FPNet (трансформер над пиками, глобальный токен прекурсора/аддукта/прибора/энергии) без
головы: [глобальный токен; среднее по пикам]. Спектры одной молекулы (разные энергии и аддукты) сводит малый
трансформер с CLS-токеном. Головы: (1) логиты битов (BCE, как у FPNet), (2) нормированный эмбеддинг молекулы;
кандидат кодируется MLP по своим битам Morgan (би-энкодер), скор = масштаб · косинус. Би-энкодер учится выбирать
правильную структуру среди изомеров той же формулы (InfoNCE, casmi.msnet_train).
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from casmi import fpnet
from casmi.fpnet_model import DEFAULT_CFG as FP_CFG
from casmi.fpnet_model import FPNet

DEFAULT_CFG = {**FP_CFG, "set_layers": 2, "emb": 256, "cand_hidden": 1024, "tau": 0.05, "max_spectra": 4}


class MSNet(nn.Module):
    def __init__(self, cfg: dict | None = None):
        super().__init__()
        self.cfg = c = {**DEFAULT_CFG, **(cfg or {})}
        d = c["d"]
        self.spec = FPNet(c)
        self.spec.head = nn.Identity()                  # ствол FPNet → [B, 2d]
        self.proj = nn.Linear(2 * d, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        layer = nn.TransformerEncoderLayer(d, c["heads"], c["ff"], c["dropout"], activation="gelu",
                                           batch_first=True, norm_first=True)
        self.set_enc = nn.TransformerEncoder(layer, c["set_layers"], enable_nested_tensor=False)
        self.set_norm = nn.LayerNorm(d)
        self.fp_head = nn.Sequential(nn.Linear(2 * d, c["head_hidden"]), nn.GELU(), nn.Dropout(c["dropout"]),
                                     nn.Linear(c["head_hidden"], fpnet.N_BITS))
        self.emb_head = nn.Sequential(nn.Linear(2 * d, d), nn.GELU(), nn.Linear(d, c["emb"]))
        self.cand = nn.Sequential(nn.Linear(fpnet.N_BITS, c["cand_hidden"]), nn.GELU(),
                                  nn.Linear(c["cand_hidden"], c["emb"]))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / c["tau"])))

    def forward(self, mz, it, pmz, adduct, instr, pol, ce, smask):
        """Входы спектров — плоско по валидным спектрам [N, …] (как у FPNet); smask [B, S] bool: какие из S мест
        молекулы заняты (их ровно N, по строкам). → (логиты [B, 2048], эмбеддинг [B, emb] нормированный)."""
        B, S = smask.shape
        h = self.proj(self.spec(mz, it, pmz, adduct, instr, pol, ce))
        x = h.new_zeros(B * S, h.shape[-1])
        x[smask.reshape(-1)] = h.to(x.dtype)
        x = torch.cat([self.cls.expand(B, 1, -1).to(x.dtype), x.view(B, S, -1)], 1)
        pad = torch.cat([torch.zeros_like(smask[:, :1]), ~smask], 1)
        x = self.set_norm(self.set_enc(x, src_key_padding_mask=pad))
        w = smask.unsqueeze(-1).to(x.dtype)
        z = torch.cat([x[:, 0], (x[:, 1:] * w).sum(1) / w.sum(1).clamp(min=1)], -1)
        return self.fp_head(z), F.normalize(self.emb_head(z).float(), dim=-1)

    def embed_candidates(self, bits: torch.Tensor) -> torch.Tensor:
        """Биты кандидатов [..., 2048] (0/1) → нормированные эмбеддинги [..., emb]."""
        return F.normalize(self.cand(bits.to(self.cand[0].weight.dtype)).float(), dim=-1)

    def scale(self) -> torch.Tensor:
        return self.logit_scale.clamp(max=math.log(100)).exp()


def save_model(model: MSNet, path: Path, meta: dict | None = None) -> None:
    sd = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
    torch.save({"cfg": model.cfg, "state": sd, "meta": meta or {}}, path)


def load_model(path: Path, device="cpu") -> MSNet:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = MSNet(ck["cfg"])
    m.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ck["state"].items()})
    m.meta = ck.get("meta", {})
    return m.to(device).eval()


@torch.no_grad()
def score_molecule(model: MSNet, enc: dict[str, np.ndarray], cand_bits: np.ndarray, device="cpu") -> dict:
    """Спектры одной молекулы (fpnet.encode_rows, ≤ max_spectra·4 строк) и биты кандидатов [n, 2048] →
    скоры кандидатов: emb (косинус би-энкодера), ll (z·bits по логитам), cos (как fp_cos)."""
    n = len(enc["pmz"])
    it = enc["it"]
    L = max(int((it > 0).sum(1).max()) if n else 1, 1)
    t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt, device=device)  # noqa: E731
    x = (t(enc["mz"][:, :L], torch.float32), t(it[:, :L].astype(np.float32), torch.float32),
         t(enc["pmz"], torch.float32), t(enc["adduct"], torch.long), t(enc["instr"], torch.long),
         t(enc["pol"], torch.long), t(enc["ce"], torch.float32))
    lg, z = model(*x, torch.ones(1, n, dtype=torch.bool, device=device))
    b = t(cand_bits, torch.float32)
    p = torch.sigmoid(lg[0])
    return {"emb": (model.embed_candidates(b) @ z[0]).cpu().numpy(),
            "ll": (b @ lg[0]).cpu().numpy(),
            "cos": ((b @ p) / (b.norm(dim=1) * p.norm()).clamp(min=1e-9)).cpu().numpy()}
