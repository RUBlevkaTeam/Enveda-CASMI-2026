"""Граф молекулы-кандидата для MSNet: признаки атомов и связей (RDKit) + GNN на чистом torch.

Кандидат кодируется по каноничному таутомеру (TautomerEnumerator, как в ключе метрики), стереохимия не входит.
Хранение (CSR, scripts/build_graph_data.py): atom_off int64 [M+1], atoms int8 [NA, F] (категории, ATOM_DIMS),
bond_off int64 [M+1], bonds int16 [NB, 2] (локальные номера атомов молекулы), bfeat int8 [NB] (BOND_DIM категорий).
GNN — GINE (сообщение = ReLU(h_j + e_ij), сумма по соседям через index_add_, MLP, пре-норма, остаток),
считывание — среднее + внимание по атомам + log(число атомов). torch_geometric не нужен.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

ELEMENTS = ["C", "N", "O", "S", "F", "Cl", "Br", "I", "P", "B", "Si", "Se"]       # прочие → len(ELEMENTS)
# категории признаков атома: элемент, степень, формальный заряд, число H, гибридизация, ароматичность, цикл
ATOM_DIMS = [len(ELEMENTS) + 1, 7, 5, 5, 7, 2, 7]
BOND_DIM = 5 * 2 * 2                                     # тип (1/2/3/аром./прочий) × сопряжённость × в цикле
_HYB = {"S": 0, "SP": 1, "SP2": 2, "SP3": 3, "SP3D": 4, "SP3D2": 5}
_BT = {"SINGLE": 0, "DOUBLE": 1, "TRIPLE": 2, "AROMATIC": 3}
_RING = {3: 1, 4: 2, 5: 3, 6: 4, 7: 5}                   # 0 — не в цикле, 6 — цикл ≥ 8
_EL = {e: i for i, e in enumerate(ELEMENTS)}


def _te():
    from rdkit.Chem.MolStandardize import rdMolStandardize
    return rdMolStandardize.TautomerEnumerator()


def mol_graph(mol) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """RDKit Mol → (atoms int8 [n, 7], bonds int16 [m, 2], bfeat int8 [m])."""
    ri = mol.GetRingInfo()
    n = mol.GetNumAtoms()
    atoms = np.zeros((n, len(ATOM_DIMS)), np.int8)
    for a in mol.GetAtoms():
        i = a.GetIdx()
        ring = 0
        if a.IsInRing():
            ring = next((c for s, c in _RING.items() if ri.IsAtomInRingOfSize(i, s)), 6)
        atoms[i] = (_EL.get(a.GetSymbol(), len(ELEMENTS)), min(a.GetDegree(), 6),
                    min(max(a.GetFormalCharge(), -2), 2) + 2, min(a.GetTotalNumHs(), 4),
                    _HYB.get(str(a.GetHybridization()), 6), int(a.GetIsAromatic()), ring)
    m = mol.GetNumBonds()
    bonds = np.zeros((m, 2), np.int16)
    bfeat = np.zeros(m, np.int8)
    for b in mol.GetBonds():
        j = b.GetIdx()
        bonds[j] = (b.GetBeginAtomIdx(), b.GetEndAtomIdx())
        bfeat[j] = _BT.get(str(b.GetBondType()), 4) * 4 + int(b.GetIsConjugated()) * 2 + int(b.IsInRing())
    return atoms, bonds, bfeat


def featurize(smiles: str, taut: bool = True, te=None) -> dict:
    """SMILES → граф каноничного таутомера (при сбое канонизации — исходная молекула, как у morgan2048_taut).
    → {atoms, bonds, bfeat, smiles (канон. таутомер), formula, ok}; не разобрался — пустой граф, ok=False."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    m = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if m is None:
        return {"atoms": np.zeros((0, len(ATOM_DIMS)), np.int8), "bonds": np.zeros((0, 2), np.int16),
                "bfeat": np.zeros(0, np.int8), "smiles": "", "formula": "", "ok": False}
    if taut:
        try:
            m = (te or _te()).Canonicalize(m)
        except Exception:  # noqa: BLE001 — редкие сбои канонизации: остаётся исходная молекула
            pass
    atoms, bonds, bfeat = mol_graph(m)
    return {"atoms": atoms, "bonds": bonds, "bfeat": bfeat, "smiles": Chem.MolToSmiles(m),
            "formula": CalcMolFormula(m), "ok": True}


def pack(graphs: list[dict]) -> dict[str, np.ndarray]:
    """Список графов (featurize) → CSR: atom_off, atoms, bond_off, bonds, bfeat."""
    na = np.array([len(g["atoms"]) for g in graphs], np.int64)
    nb = np.array([len(g["bonds"]) for g in graphs], np.int64)
    F = len(ATOM_DIMS)
    return {"atom_off": np.r_[0, np.cumsum(na)].astype(np.int64),
            "atoms": np.concatenate([g["atoms"] for g in graphs]) if len(graphs) else np.zeros((0, F), np.int8),
            "bond_off": np.r_[0, np.cumsum(nb)].astype(np.int64),
            "bonds": np.concatenate([g["bonds"] for g in graphs]) if len(graphs) else np.zeros((0, 2), np.int16),
            "bfeat": np.concatenate([g["bfeat"] for g in graphs]) if len(graphs) else np.zeros(0, np.int8)}


def from_smiles(smiles: list[str], taut: bool = True) -> dict[str, np.ndarray]:
    te = _te() if taut else None
    return pack([featurize(s, taut, te) for s in smiles])


class GraphStore:
    """CSR-графы на устройстве; batch(ids) собирает батч графов без циклов Python."""

    def __init__(self, csr: dict[str, np.ndarray], device="cpu"):
        t = lambda a, dt: torch.as_tensor(np.ascontiguousarray(a), dtype=dt).to(device)  # noqa: E731
        self.device = torch.device(device)
        self.atom_off = t(csr["atom_off"], torch.long)
        self.bond_off = t(csr["bond_off"], torch.long)
        self.atoms = t(csr["atoms"], torch.uint8)       # категории < 128: int8 → uint8 без потерь
        self.bonds = t(csr["bonds"], torch.int16)
        self.bfeat = t(csr["bfeat"], torch.uint8)
        self.n = len(self.atom_off) - 1

    @staticmethod
    def _ranges(off: torch.Tensor, ids: torch.Tensor):
        """Индексы элементов CSR для молекул ids → (индексы [K], номер молекулы в батче [K], длины [len(ids)])."""
        st, ln = off[ids], off[ids + 1] - off[ids]
        owner = torch.repeat_interleave(torch.arange(len(ids), device=ids.device), ln)
        first = torch.cumsum(ln, 0) - ln
        idx = torch.arange(len(owner), device=ids.device) - first[owner] + st[owner]
        return idx, owner, ln

    def batch(self, ids: torch.Tensor) -> dict[str, torch.Tensor]:
        ids = ids.to(self.device, torch.long)
        ai, node_graph, na = self._ranges(self.atom_off, ids)
        bi, bond_graph, _ = self._ranges(self.bond_off, ids)
        first = torch.cumsum(na, 0) - na                       # номер первого атома молекулы в батче
        b = self.bonds[bi].long() + first[bond_graph].unsqueeze(1)
        ea = self.bfeat[bi].long()
        return {"x": self.atoms[ai].long(), "src": torch.cat([b[:, 0], b[:, 1]]), "dst": torch.cat([b[:, 1], b[:, 0]]),
                "ea": torch.cat([ea, ea]), "graph": node_graph, "n_atoms": na, "n_graphs": len(ids)}


def to_batch(csr: dict[str, np.ndarray], device="cpu") -> dict[str, torch.Tensor]:
    """Все графы CSR одним батчем (инференс: кандидаты одной молекулы)."""
    gs = GraphStore(csr, device)
    return gs.batch(torch.arange(gs.n, device=gs.device))


class MolGNN(nn.Module):
    """GINE над графом молекулы → вектор [n_graphs, out] (не нормирован)."""

    def __init__(self, hidden: int = 256, layers: int = 5, out: int = 256, dropout: float = 0.1):
        super().__init__()
        self.register_buffer("feat_off", torch.tensor(np.r_[0, np.cumsum(ATOM_DIMS)[:-1]], dtype=torch.long),
                             persistent=False)
        self.atom_emb = nn.Embedding(int(sum(ATOM_DIMS)), hidden)
        self.bond_emb = nn.ModuleList([nn.Embedding(BOND_DIM, hidden) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(layers)])
        self.mlps = nn.ModuleList([nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.GELU(), nn.Linear(2 * hidden, hidden))
                                   for _ in range(layers)])
        self.eps = nn.Parameter(torch.zeros(layers))
        self.drop = nn.Dropout(dropout)
        self.final_norm = nn.LayerNorm(hidden)
        self.gate = nn.Linear(hidden, 1)
        self.readout = nn.Sequential(nn.Linear(2 * hidden + 1, hidden), nn.GELU(), nn.Linear(hidden, out))

    def forward(self, g: dict[str, torch.Tensor]) -> torch.Tensor:
        G, gi = g["n_graphs"], g["graph"]
        h = self.atom_emb(g["x"] + self.feat_off).sum(1)
        src, dst = g["src"], g["dst"]
        for l, (norm, mlp, bemb) in enumerate(zip(self.norms, self.mlps, self.bond_emb)):
            hn = norm(h)
            msg = torch.relu(hn[src] + bemb(g["ea"]).to(hn.dtype))
            agg = torch.zeros_like(hn).index_add_(0, dst, msg)
            h = h + self.drop(mlp((1 + self.eps[l]) * hn + agg))
        h = self.final_norm(h).float()
        na = g["n_atoms"].float()
        mean = torch.zeros(G, h.shape[1], device=h.device).index_add_(0, gi, h) / na.clamp(min=1).unsqueeze(1)
        a = self.gate(h).squeeze(-1).float()
        amax = torch.full((G,), -math.inf, device=h.device).scatter_reduce(0, gi, a, "amax", include_self=True)
        e = torch.exp(a - amax[gi])
        den = torch.zeros(G, device=h.device).index_add_(0, gi, e)
        att = torch.zeros(G, h.shape[1], device=h.device).index_add_(0, gi, (e / den[gi]).unsqueeze(1) * h)
        z = torch.cat([mean, att, torch.log1p(na).unsqueeze(1)], 1)
        return self.readout(z)
