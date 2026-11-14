"""Self-contained PyTorch port of the DreaMS backbone (Bushuiev et al., Nat Biotechnol 2025; github.com/pluskal-lab/DreaMS,
MIT, (c) 2024 Roman Bushuiev; weights ssl_model.ckpt, Zenodo 10997887, CC BY 4.0). Only the inference/fine-tuning path of
DreaMS.forward is reproduced (Fourier features of m/z + peak feed-forward + "transformers without tears" encoder); module
names follow the original so the checkpoint's state_dict loads with strict=True. No pytorch_lightning / dreams package.

Input (as DreaMS SpectrumPreprocessor, DataFormatA, n_highest_peaks): the precursor token (prec_mz, 1.1) first, then the top
peaks by intensity in m/z order, intensities relative to the base peak, zero padding. Output: [B, n, d_model]; the spectrum
embedding is the precursor token, out[:, 0].

load_ssl_ckpt reads the Lightning checkpoint with a restricted unpickler: classes outside torch/collections/numpy are replaced
by inert stubs (no third-party code runs), so the hyper-parameters come back as plain attribute bags.
"""
from __future__ import annotations

import pickle
import zipfile
from math import ceil
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

MAX_MZ = 1000.0          # DataFormatA.max_mz
PREC_INTENS = 1.1


class FourierFeatures(nn.Module):
    def __init__(self, strategy, x_min, x_max, trainable=True, num_freqs=512):
        super().__init__()
        if strategy == "voronov_et_al":
            b = torch.tensor([1 / (x_min * (x_max / x_min) ** (2 * i / (num_freqs - 2))) for i in range(1, num_freqs)])
        elif strategy == "lin_float_int":
            b = torch.tensor([1 / (x_min * i) for i in range(2, ceil(1 / x_min), 2)] + [1 / (1 * i) for i in range(2, ceil(x_max), 1)])
        else:
            raise NotImplementedError(strategy)
        self.b = nn.Parameter(b.unsqueeze(0), requires_grad=trainable)
        self.register_parameter("Fourier frequencies", self.b)

    def forward(self, x):
        x = 2 * torch.pi * x @ self.b
        return torch.cat((torch.cos(x), torch.sin(x)), dim=-1)

    def num_features(self):
        return 2 * self.b.shape[1]


def _interp(a, b, n):
    lo, hi = min(a, b), max(a, b)
    res = [lo + i * (hi - lo) / (n + 1) for i in range(1, n + 1)]
    if hi == a:
        res.reverse()
    return [round(x) for x in res]


class FeedForward(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_dim, depth=None, act_last=True, bias=True, dropout=0.0):
        super().__init__()
        if isinstance(hidden_dim, int):
            hidden_dim = [hidden_dim] * depth
        elif hidden_dim == "interpolated":
            hidden_dim = _interp(in_dim, out_dim, depth - 1)
        else:
            depth = len(hidden_dim)
        ff = []
        for l in range(depth):
            d1 = hidden_dim[l - 1] if l != 0 else in_dim
            d2 = hidden_dim[l] if l != depth - 1 else out_dim
            ff.append(nn.Linear(d1, d2, bias=bias))
            if l != depth - 1:
                ff.append(nn.Dropout(p=dropout))
            if l != depth - 1 or act_last:
                ff.append(nn.ReLU())
        self.ff = nn.Sequential(*ff)

    def forward(self, x):
        return self.ff(x)


class MultiheadAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout, bias):
        super().__init__()
        self.d_model, self.n_heads, self.dropout = d_model, n_heads, dropout
        self.head_dim = d_model // n_heads
        self.weights = nn.Parameter(torch.empty(4 * d_model, d_model))
        self.biases = nn.Parameter(torch.zeros(4 * d_model)) if bias else None
        nn.init.normal_(self.weights, std=(2 / (5 * d_model)) ** 0.5)

    def forward(self, x, mask, bias=None):
        """bias: additive attention logits broadcastable to [b, h, n, n] (graphormer m/z distances) or None."""
        bs, n, d = x.shape
        b = self.biases
        qkv = F.linear(x, self.weights[:3 * d], None if b is None else b[:3 * d])
        q, k, v = (t.reshape(bs, n, self.n_heads, self.head_dim).transpose(1, 2) for t in qkv.chunk(3, dim=-1))
        # the original: softmax(q k^T * scale) with masked keys filled by -1e9 -> same as SDPA with a boolean key mask
        # NB the original masks QUERY rows (mask.unsqueeze(1).unsqueeze(-1) on [b, h, n_q, n_k]): every real token attends to
        # all tokens, padding included, and a padding row gets uniform weights (the mean of v). Reproduced exactly.
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=None if bias is None else bias.to(q.dtype),
                                           dropout_p=self.dropout if self.training else 0.0)
        o = torch.where(mask[:, None, :, None], v.mean(2, keepdim=True).expand_as(o), o)
        o = o.transpose(1, 2).reshape(bs, n, d)
        return F.linear(o, self.weights[3 * d:], None if b is None else b[3 * d:])


class TFeedForward(nn.Module):
    def __init__(self, d_model, dropout, bias):
        super().__init__()
        self.dropout = dropout
        self.in_proj = nn.Linear(d_model, 4 * d_model, bias=bias)
        self.out_proj = nn.Linear(4 * d_model, d_model, bias=bias)

    def forward(self, x):
        return self.out_proj(F.dropout(F.relu(self.in_proj(x)), p=self.dropout, training=self.training))


class ScaleNorm(nn.Module):
    def __init__(self, scale, eps=1e-5):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(scale))
        self.eps = eps

    def forward(self, x):
        return x * (self.scale / torch.norm(x, dim=-1, keepdim=True).clamp(min=self.eps))


class TransformerEncoder(nn.Module):
    def __init__(self, a):
        super().__init__()
        self.residual_dropout, self.n_layers, self.pre_norm = a.residual_dropout, a.n_layers, a.pre_norm
        bias = not a.no_transformer_bias
        self.atts = nn.ModuleList([MultiheadAttention(a.d_model, a.n_heads, a.att_dropout, bias) for _ in range(a.n_layers)])
        self.ffs = nn.ModuleList([TFeedForward(a.d_model, a.ff_dropout, bias) for _ in range(a.n_layers)])
        ns = a.n_layers * 2 + 1 if a.pre_norm else a.n_layers * 2
        self.scales = nn.ModuleList([ScaleNorm(a.d_model ** 0.5) if a.scnorm else nn.LayerNorm(a.d_model) for _ in range(ns)])
        self.checkpointing = False

    def _layer(self, i, x, mask, bias):
        pre = self.pre_norm
        r = x
        x = self.scales[2 * i](x) if pre else x
        x = r + F.dropout(self.atts[i](x, mask, bias), p=self.residual_dropout, training=self.training)
        x = x if pre else self.scales[2 * i](x)
        r = x
        x = self.scales[2 * i + 1](x) if pre else x
        x = r + F.dropout(self.ffs[i](x), p=self.residual_dropout, training=self.training)
        return x if pre else self.scales[2 * i + 1](x)

    def forward(self, x, mask, bias=None):
        x = F.dropout(x, p=self.residual_dropout, training=self.training)
        for i in range(self.n_layers):
            if self.checkpointing and self.training:
                x = torch.utils.checkpoint.checkpoint(self._layer, i, x, mask, bias, use_reentrant=False)
            else:
                x = self._layer(i, x, mask, bias)
        return self.scales[-1](x) if self.pre_norm else x


class DreaMSBackbone(nn.Module):
    """DreaMS.forward for the fourier variant without charge feature / graphormer distances (the ssl_model.ckpt setup;
    other setups raise at construction)."""

    def __init__(self, a):
        super().__init__()
        assert a.d_fourier and not a.charge_feature and not a.vanilla_transformer, "unsupported DreaMS setup"
        assert not (a.graphormer_mz_diffs and a.graphormer_parametrized), "parametrized graphormer distances are not ported"
        self.graphormer = bool(a.graphormer_mz_diffs)
        assert getattr(a, "attn_mech", "dot-product") == "dot-product"
        self.a = a
        a.d_model = sum(d for d in [a.d_fourier, a.d_peak, a.d_mz_token] if d)
        self.fourier_enc = FourierFeatures(a.fourier_strategy, a.fourier_min_freq or a.max_tbxic_stdev, MAX_MZ,
                                           a.fourier_trainable, a.fourier_num_freqs)
        self.ff_fourier = FeedForward(self.fourier_enc.num_features(), a.d_fourier, a.ff_fourier_d, a.ff_fourier_depth,
                                      dropout=a.dropout, bias=not a.no_ffs_bias)
        self.ff_peak = FeedForward(2, a.d_peak, a.d_peak, a.ff_peak_depth, dropout=a.dropout, bias=not a.no_ffs_bias)
        self.transformer_encoder = TransformerEncoder(a)
        self.d_model = a.d_model

    def forward(self, spec):
        """spec [B, n, 2] raw m/z (precursor first) and relative intensities; padding rows have m/z 0."""
        mask = spec[:, :, 0] == 0
        peak = self.ff_peak(spec / spec.new_tensor([MAX_MZ, 1.0]))
        with torch.autocast(device_type=spec.device.type, enabled=False):     # as trained: fp32 (args.train_precision 32)
            ff = self.fourier_enc(spec[..., [0]].float())
        four = self.ff_fourier(ff)
        bias = None
        if self.graphormer:
            # original: dists = f.unsqueeze(2) - f.unsqueeze(1) (f = ff_fourier output), bias = dists.sum(-1) -> S_i - S_j;
            # S_i is constant along the softmax axis, so only -S_j matters (shifted by its max for range)
            S = four.float().sum(-1)
            bias = (-(S - S.max(1, keepdim=True).values)).unsqueeze(1).unsqueeze(1)    # [b, 1, 1, n]
        return self.transformer_encoder(torch.cat([peak, four], -1), mask, bias)


class _Stub:
    def __init__(self, *a, **k):
        self.__dict__["_args"] = a

    def __setstate__(self, st):
        if isinstance(st, dict):
            self.__dict__.update(st)
        elif isinstance(st, tuple) and len(st) == 2 and isinstance(st[1], dict):
            self.__dict__.update(st[0] or {})
            self.__dict__.update(st[1])

    def __call__(self, *a, **k):
        return _Stub()


_ALLOWED = ("torch", "collections", "numpy", "builtins", "_codecs", "copyreg")


class _Unpickler(pickle.Unpickler):
    def __init__(self, f, zf, prefix):
        super().__init__(f)
        self.zf, self.prefix = zf, prefix

    def find_class(self, module, name):
        if module == "argparse" and name == "Namespace":
            return SimpleNamespace
        if module == "builtins" and name in ("eval", "exec", "compile", "open", "__import__", "getattr", "setattr", "delattr"):
            raise pickle.UnpicklingError(f"blocked {module}.{name}")
        if module.split(".")[0] in _ALLOWED:
            return super().find_class(module, name)
        return type(name, (_Stub,), {})                          # third-party class -> inert attribute bag

    def persistent_load(self, pid):
        _, storage_type, key, _, _ = pid
        dtype = storage_type if isinstance(storage_type, torch.dtype) else storage_type.dtype
        raw = bytearray(self.zf.read(f"{self.prefix}/data/{key}"))
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return torch.storage.TypedStorage(wrap_storage=torch.UntypedStorage.from_buffer(raw, dtype=torch.uint8), dtype=dtype, _internal=True)


def load_ssl_ckpt(path) -> tuple[dict, SimpleNamespace]:
    """→ (state_dict of DreaMS, hyper-parameters `args`)."""
    zf = zipfile.ZipFile(path)
    prefix = zf.namelist()[0].split("/")[0]
    with zf.open(f"{prefix}/data.pkl") as f:
        ck = _Unpickler(f, zf, prefix).load()
    hp = ck.get("hyper_parameters", {})
    a = hp.get("args")
    if not isinstance(a, SimpleNamespace):
        a = SimpleNamespace(**{k: v for k, v in getattr(a, "__dict__", {}).items() if k != "_args"})
    dfm = getattr(a, "dformat", None)
    a.max_tbxic_stdev = getattr(dfm, "max_tbxic_stdev", 1e-4) if dfm is not None else 1e-4
    return ck["state_dict"], a


def build_from_ckpt(path) -> DreaMSBackbone:
    sd, a = load_ssl_ckpt(path)
    m = DreaMSBackbone(a)
    own = m.state_dict()
    sd = {k: v for k, v in sd.items() if k in own}
    missing = [k for k in own if k not in sd]
    assert not missing, ("DreaMS port: keys missing in the checkpoint", missing[:10])
    m.load_state_dict(sd, strict=True)
    return m


def preprocess(mz: np.ndarray, it: np.ndarray, pmz: float, n: int = 100) -> np.ndarray:
    """One spectrum → [n + 1, 2] as SpectrumPreprocessor(DataFormatA, n_highest_peaks=n, prec_intens 1.1)."""
    ok = (it > 0) & (mz > 0)
    mz, it = mz[ok], it[ok]
    idx = np.sort(np.argsort(it, kind="stable")[-n:])
    out = np.zeros((n + 1, 2), np.float32)
    out[0] = (pmz, PREC_INTENS)
    if len(idx):
        out[1:1 + len(idx), 0] = mz[idx]
        out[1:1 + len(idx), 1] = it[idx] / it[idx].max()
    return out
