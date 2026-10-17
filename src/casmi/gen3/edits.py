"""R1 — расширенные правила правок для генерации кандидатов класса 3 (трек A, docs/class3-plan.md §2).

R0 — правила Engine 1 (casmi.e1.derive, MIT-порт): 46 реакций SMARTS с объявленным сдвигом формулы. Аудит R0 (тест
tests/test_class3_edits.py на пробных молекулах):
  - `carboxyl_CH3` (CH3 → COOH) объявлен как +O2, на деле +O2 −H2 → его продукты никогда не проходят фильтр массы;
  - `depentose` и `dedeoxyhexose` без счётчиков H совпадают и с гексозидами (снимают C6H10O5 под чужим сдвигом),
    `dehexose` — с глюкуронидами; `demalonyl` и `desulfate` совпадают «задом наперёд» (кислотный OH как место,
    снимается арильная часть); `dehexose2` дублирует `dehexose` (лишние продукты отсекает фильтр массы, но бюджет тратится);
  - нет обратных к ацил-эфирам (кофеоил, кумароил, ферулоил, галлоил, бензоил), глюкурониду, O-пренилу, O-этилу,
    C-метилу, C-гексозиду, ароматическому NH2, Cl; нет метиловых эфиров и ацилгликозидов по COOH.
R1 = R0 с исправленными сдвигами и SMARTS сахаров со счётчиками H + обратные правила + новые семейства (ацилгликозиды
и метиловые эфиры COOH, C-пентозид, гомологи ±CH2 в цепи, гидратация/дегидратация C=C, перенос двойной связи,
метилендиокси ↔ OH + OMe, конъюгаты Gly/Tau, ацилы тиглоил/сенециоил/изовалерил/синапоил/ванилоил/p-гидроксибензоил,
CH3 ↔ COOH). Замкнутость: у каждого правила есть обратное в R1 (INVERSE), T → P → T проверяется на пробах (PROBES).

Перебор (`derive_r`): все одиночные правила и упорядоченные пары (a, b) с суммарным сдвигом Δ ± tol (порядок важен:
место для b может создать a), все места применения (до step_cap молекул на шаг, бюджет применений), продукты
стандартизуются (casmi.e1.chem), дедуп по ключу v14 пула (score_key), проверка массы против массы родителя + Δ. `neighbors` — окрестность на один шаг всеми
правилами (обратный оракул: родитель истинной есть в базе ⇔ N1(T) ∩ ключи пула ≠ ∅).
"""
from __future__ import annotations

import itertools
from functools import lru_cache
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from casmi.e1 import chem
from casmi.e1 import derive as r0

_HEX = "[CH1]1-O-[CH1](-[CH2]-[OH])-[CH1](-[OH])-[CH1](-[OH])-[CH1]-1-[OH]"
_PEN = "[CH1]1-O-[CH2]-[CH1](-[OH])-[CH1](-[OH])-[CH1]-1-[OH]"
_DHX = "[CH1]1-O-[CH1](-[CH3])-[CH1](-[OH])-[CH1](-[OH])-[CH1]-1-[OH]"
_GLA = "[CH1]1-O-[CH1](-C(=O)-[OH])-[CH1](-[OH])-[CH1](-[OH])-[CH1]-1-[OH]"
_EST = "[O;H0;X2:1]-C(=O)"            # эфирный O (не кислотный OH)
_OH = "[O;H1;!$(OC=O):1]"             # спиртовой/фенольный OH, как у R0
_ACID = "[C:1](=O)-[OH]"

# правила, которые R1 заменяет у R0 (исправления)
R0_FIXES: Dict[str, Tuple[str, Dict[str, int]]] = {
    'carboxyl_CH3': ('[C;H3:1]>>[C:1](=O)O', dict(O=2, H=-2)),
    'dehexose': (f'[O:1]-{_HEX}>>[O:1]', dict(C=-6, H=-10, O=-5)),
    'depentose': (f'[O:1]-{_PEN}>>[O:1]', dict(C=-5, H=-8, O=-4)),
    'dedeoxyhexose': (f'[O:1]-{_DHX}>>[O:1]', dict(C=-6, H=-10, O=-4)),
    # у R0 шаблон совпадает и «задом наперёд» (кислотный OH как [O:1]) — снимается чужой фрагмент
    'demalonyl': ('[O;H0;X2:1]-C(=O)-[CH2]-C(=O)-[OH]>>[O:1]', dict(C=-3, H=-2, O=-3)),
    'desulfate': ('[O;H0;X2:1]-S(=O)(=O)-[OH]>>[O:1]', dict(S=-1, O=-3)),
}
R0_DROP = ('dehexose2',)

R1_EXTRA: Dict[str, Tuple[str, Dict[str, int]]] = {
    # обратные к R0
    'deglucuronyl': (f'[O:1]-{_GLA}>>[O:1]', dict(C=-6, H=-8, O=-6)),
    'dehexose_C': (f'[c:1]-{_HEX}>>[c:1]', dict(C=-6, H=-10, O=-5)),
    'decoumaroyl': (f'{_EST}-[CH1]=[CH1]-c1[cH][cH]c(-[OH])[cH][cH]1>>[O:1]', dict(C=-9, H=-6, O=-2)),
    'decaffeoyl': (f'{_EST}-[CH1]=[CH1]-c1[cH][cH]c(-[OH])c(-[OH])[cH]1>>[O:1]', dict(C=-9, H=-6, O=-3)),
    'deferuloyl': (f'{_EST}-[CH1]=[CH1]-c1[cH][cH]c(-[OH])c(-O-[CH3])[cH]1>>[O:1]', dict(C=-10, H=-8, O=-3)),
    'degalloyl': (f'{_EST}-c1[cH]c(-[OH])c(-[OH])c(-[OH])[cH]1>>[O:1]', dict(C=-7, H=-4, O=-4)),
    'debenzoyl': (f'{_EST}-c1[cH][cH][cH][cH][cH]1>>[O:1]', dict(C=-7, H=-4, O=-1)),
    'deprenyl_O': ('[O;H0;X2:1]-[CH2]-[CH1]=C(-[CH3])-[CH3]>>[O:1]', dict(C=-5, H=-8)),
    'deethyl_O': ('[O;H0;X2:1]-[CH2]-[CH3]>>[O:1]', dict(C=-2, H=-4)),
    'demethyl_c': ('[c:1]-[CH3]>>[c:1]', dict(C=-1, H=-2)),
    'deamine_c': ('[c:1]-[NH2]>>[c:1]', dict(N=-1, H=-1)),
    'dechloro_c': ('[c:1]-Cl>>[c:1]', dict(Cl=-1, H=1)),
    'deacetyl_N': ('[N:1]-C(=O)-[CH3]>>[N:1]', dict(C=-2, H=-2, O=-1)),
    'COOH_to_CH3': ('[C;X3:1](=O)-[OH]>>[C:1]', dict(O=-2, H=2)),
    'carboxyl_aliph': ('[C;H1,H2;!$(C=O);!$(C-[O,N]):1]>>[C:1]C(=O)O', dict(C=1, O=2)),
    # новые семейства: COOH
    'methyl_ester': (f'{_ACID}>>[C:1](=O)OC', dict(C=1, H=2)),
    'hexose_ester': (f'{_ACID}>>[C:1](=O)OC1OC(CO)C(O)C(O)C1O', dict(C=6, H=10, O=5)),
    'glycine_amide': (f'{_ACID}>>[C:1](=O)NCC(=O)O', dict(C=2, H=3, N=1, O=1)),
    'deglycine': ('[C:1](=O)-[NH1]-[CH2]-C(=O)-[OH]>>[C:1](=O)O', dict(C=-2, H=-3, N=-1, O=-1)),
    'taurine_amide': (f'{_ACID}>>[C:1](=O)NCCS(=O)(=O)O', dict(C=2, H=5, N=1, O=2, S=1)),
    'detaurine': ('[C:1](=O)-[NH1]-[CH2]-[CH2]-S(=O)(=O)-[OH]>>[C:1](=O)O', dict(C=-2, H=-5, N=-1, O=-2, S=-1)),
    # C-пентозид
    'pentose_C': ('[c;H1:1]>>[c:1]C1OCC(O)C(O)C1O', dict(C=5, H=8, O=4)),
    'depentose_C': (f'[c:1]-{_PEN}>>[c:1]', dict(C=-5, H=-8, O=-4)),
    # цепь: гомологи, C-метил
    'homolog_in': ('[CH2;!R:1]-[CH2;!R:2]>>[C:1]-C-[C:2]', dict(C=1, H=2)),
    'homolog_out': ('[CH2;!R:1]-[CH2;!R]-[CH2;!R:2]>>[C:1]-[C:2]', dict(C=-1, H=-2)),
    # C-метил в цепи (удлинение и ветвление); не у карбонила и не у C–O/N/S — иначе взрыв изомеров сахаров
    'methyl_C_aliph': ('[C;!R;!H0;!$(C=O);!$(C-[O,N,S]):1]>>[C:1]-C', dict(C=1, H=2)),
    'demethyl_C_aliph': ('[C;!R;!$(C=O);!$(C-[O,N,S]):1]-[CH3]>>[C:1]', dict(C=-1, H=-2)),
    # ±H2O по C=C, перенос двойной связи (Δ 0)
    'hydrate_CC': ('[C:1]=[C:2]>>[C:1](O)-[C:2]', dict(H=2, O=1)),
    'dehydrate': ('[C;!$(C=O):1](-[OH])-[C;!H0:2]>>[C:1]=[C:2]', dict(H=-2, O=-1)),
    'shift_CC': ('[C:1]=[C:2]-[C;!H0;!$(C=*):3]>>[C:1]-[C:2]=[C:3]', dict()),
    # метилендиокси ↔ OH + OMe (орто)
    'methylenedioxy': ('[c:1](-[OH1:3]):[c:2]-[O:4]-[CH3:5]>>[c:1]1:[c:2]-[O:4]-[CH2:5]-[O:3]-1', dict(H=-2)),
    'demethylenedioxy': ('[c:1]1:[c:2]-[O:4]-[CH2:5]-[O:3]-1>>[c:1](-[O:3]):[c:2]-[O:4]-[CH3:5]', dict(H=2)),
    # ацилы: прямые и обратные
    'tigloyl_O': (f'{_OH}>>[O:1]C(=O)C(C)=CC', dict(C=5, H=6, O=1)),
    'detigloyl': (f'{_EST}-C(-[CH3])=[CH1]-[CH3]>>[O:1]', dict(C=-5, H=-6, O=-1)),
    'senecioyl_O': (f'{_OH}>>[O:1]C(=O)C=C(C)C', dict(C=5, H=6, O=1)),
    'desenecioyl': (f'{_EST}-[CH1]=C(-[CH3])-[CH3]>>[O:1]', dict(C=-5, H=-6, O=-1)),
    'isovaleryl_O': (f'{_OH}>>[O:1]C(=O)CC(C)C', dict(C=5, H=8, O=1)),
    'deisovaleryl': (f'{_EST}-[CH2]-[CH1](-[CH3])-[CH3]>>[O:1]', dict(C=-5, H=-8, O=-1)),
    'sinapoyl_O': (f'{_OH}>>[O:1]C(=O)C=Cc1cc(OC)c(O)c(OC)c1', dict(C=11, H=10, O=4)),
    'desinapoyl': (f'{_EST}-[CH1]=[CH1]-c1[cH]c(-O-[CH3])c(-[OH])c(-O-[CH3])[cH]1>>[O:1]', dict(C=-11, H=-10, O=-4)),
    'vanilloyl_O': (f'{_OH}>>[O:1]C(=O)c1ccc(O)c(OC)c1', dict(C=8, H=6, O=3)),
    'devanilloyl': (f'{_EST}-c1[cH][cH]c(-[OH])c(-O-[CH3])[cH]1>>[O:1]', dict(C=-8, H=-6, O=-3)),
    'hbenzoyl_O': (f'{_OH}>>[O:1]C(=O)c1ccc(O)cc1', dict(C=7, H=4, O=2)),
    'dehbenzoyl': (f'{_EST}-c1[cH][cH]c(-[OH])[cH][cH]1>>[O:1]', dict(C=-7, H=-4, O=-2)),
}


def _r1_table() -> Dict[str, Tuple[str, Dict[str, int]]]:
    t = {k: v for k, v in r0._TRANSFORMS.items() if k not in R0_DROP}
    t.update(R0_FIXES)
    t.update(R1_EXTRA)
    return t


R1: Dict[str, Tuple[str, Dict[str, int]]] = _r1_table()
R0: Dict[str, Tuple[str, Dict[str, int]]] = dict(r0._TRANSFORMS)

# обратное правило (для замкнутости и обратного оракула); пары взаимны
_PAIRS = [
    ('hydroxyl_arom', 'dehydroxyl_arom'), ('hydroxyl_aliph', 'dehydroxyl_aliph'), ('hydroxyl_ch', 'dehydroxyl_aliph'),
    ('methyl_O', 'demethyl_O'), ('methyl_N', 'demethyl_N'), ('methyl_c', 'demethyl_c'), ('methoxy_arom', 'demethoxy'),
    ('acetyl_O', 'deacetyl_O'), ('acetyl_N', 'deacetyl_N'), ('malonyl_O', 'demalonyl'), ('hexose_O', 'dehexose'),
    ('pentose_O', 'depentose'), ('deoxyhexose_O', 'dedeoxyhexose'), ('glucuronyl_O', 'deglucuronyl'),
    ('hexose_C', 'dehexose_C'), ('sulfate_O', 'desulfate'), ('prenyl_c', 'deprenyl'), ('prenyl_O', 'deprenyl_O'),
    ('ethyl_O', 'deethyl_O'), ('hydrogenate_CC', 'dehydrogenate'), ('hydrogenate_CO', 'oxidize_CHOH'),
    ('carboxyl_c', 'decarboxyl'), ('carboxyl_aliph', 'decarboxyl'), ('carboxyl_CH3', 'COOH_to_CH3'), ('amine_c', 'deamine_c'), ('chloro_c', 'dechloro_c'),
    ('coumaroyl_O', 'decoumaroyl'), ('feruloyl_O', 'deferuloyl'), ('caffeoyl_O', 'decaffeoyl'),
    ('galloyl_O', 'degalloyl'), ('benzoyl_O', 'debenzoyl'), ('methyl_ester', 'demethyl_O'), ('hexose_ester', 'dehexose'),
    ('glycine_amide', 'deglycine'), ('taurine_amide', 'detaurine'), ('pentose_C', 'depentose_C'),
    ('homolog_in', 'homolog_out'), ('methyl_C_aliph', 'demethyl_C_aliph'), ('hydrate_CC', 'dehydrate'),
    ('shift_CC', 'shift_CC'), ('methylenedioxy', 'demethylenedioxy'), ('tigloyl_O', 'detigloyl'),
    ('senecioyl_O', 'desenecioyl'), ('isovaleryl_O', 'deisovaleryl'), ('sinapoyl_O', 'desinapoyl'),
    ('vanilloyl_O', 'devanilloyl'), ('hbenzoyl_O', 'dehbenzoyl'),
]
INVERSE: Dict[str, List[str]] = {}
for _a, _b in _PAIRS:
    INVERSE.setdefault(_a, []).append(_b)
    if _a != _b:
        INVERSE.setdefault(_b, []).append(_a)

# пробные молекулы: правило применимо и сдвиг формулы равен объявленному (tests/test_class3_edits.py, check_rules)
PROBES: Dict[str, str] = {
    'hydroxyl_arom': 'Oc1ccccc1', 'hydroxyl_aliph': 'CCCC(=O)O', 'hydroxyl_ch': 'CC(C)CC(=O)O',
    'methyl_O': 'Oc1ccccc1', 'methyl_N': 'NCc1ccccc1', 'methyl_c': 'Oc1ccccc1', 'methoxy_arom': 'Oc1ccccc1',
    'acetyl_O': 'Oc1ccccc1', 'acetyl_N': 'NCc1ccccc1', 'malonyl_O': 'Oc1ccccc1', 'hexose_O': 'Oc1ccccc1',
    'pentose_O': 'Oc1ccccc1', 'deoxyhexose_O': 'Oc1ccccc1', 'glucuronyl_O': 'Oc1ccccc1', 'hexose_C': 'Oc1ccccc1',
    'sulfate_O': 'Oc1ccccc1', 'prenyl_c': 'Oc1ccccc1', 'prenyl_O': 'Oc1ccccc1', 'ethyl_O': 'Oc1ccccc1',
    'hydrogenate_CC': 'OC(=O)C=Cc1ccccc1', 'hydrogenate_CO': 'CC(=O)CCO', 'dehydrogenate': 'OCCCC(=O)O',
    'oxidize_CHOH': 'CC(O)CCO', 'carboxyl_c': 'Oc1ccccc1', 'carboxyl_CH3': 'CC(C)CO', 'amine_c': 'Oc1ccccc1',
    'chloro_c': 'Oc1ccccc1', 'coumaroyl_O': 'OCC1CCCCC1', 'feruloyl_O': 'OCC1CCCCC1', 'caffeoyl_O': 'OCC1CCCCC1',
    'galloyl_O': 'OCC1CCCCC1', 'benzoyl_O': 'OCC1CCCCC1', 'demethyl_O': 'COc1ccccc1', 'demethyl_N': 'CNCc1ccccc1',
    'dehydroxyl_arom': 'Oc1ccccc1C', 'dehydroxyl_aliph': 'OCCCC(=O)O', 'deacetyl_O': 'CC(=O)Oc1ccccc1',
    'dehexose': 'OCC1OC(Oc2ccccc2)C(O)C(O)C1O', 'depentose': 'OC1COC(Oc2ccccc2)C(O)C1O',
    'dedeoxyhexose': 'CC1OC(Oc2ccccc2)C(O)C(O)C1O', 'demalonyl': 'O=C(O)CC(=O)Oc1ccccc1',
    'desulfate': 'O=S(=O)(O)Oc1ccccc1', 'deprenyl': 'CC(C)=CCc1ccccc1O', 'decarboxyl': 'O=C(O)c1ccccc1O',
    'demethoxy': 'COc1ccccc1O', 'deglucuronyl': 'O=C(O)C1OC(Oc2ccccc2)C(O)C(O)C1O',
    'dehexose_C': 'OCC1OC(c2ccccc2O)C(O)C(O)C1O', 'decoumaroyl': 'O=C(C=Cc1ccc(O)cc1)OCC1CCCCC1',
    'decaffeoyl': 'O=C(C=Cc1ccc(O)c(O)c1)OCC1CCCCC1', 'deferuloyl': 'COc1cc(C=CC(=O)OCC2CCCCC2)ccc1O',
    'degalloyl': 'O=C(OCC1CCCCC1)c1cc(O)c(O)c(O)c1', 'debenzoyl': 'O=C(OCC1CCCCC1)c1ccccc1',
    'deprenyl_O': 'CC(C)=CCOc1ccccc1', 'deethyl_O': 'CCOc1ccccc1', 'demethyl_c': 'Cc1ccccc1O',
    'deamine_c': 'Nc1ccccc1O', 'dechloro_c': 'Clc1ccccc1O', 'deacetyl_N': 'CC(=O)NCc1ccccc1',
    'COOH_to_CH3': 'CC(C)(CO)C(=O)O', 'carboxyl_aliph': 'CC(C)(C)CCO', 'methyl_ester': 'O=C(O)c1ccccc1O', 'hexose_ester': 'O=C(O)c1ccccc1O',
    'glycine_amide': 'O=C(O)c1ccccc1O', 'deglycine': 'O=C(O)CNC(=O)c1ccccc1O', 'taurine_amide': 'O=C(O)c1ccccc1O',
    'detaurine': 'O=C(NCCS(=O)(=O)O)c1ccccc1O', 'pentose_C': 'Oc1ccccc1', 'depentose_C': 'OC1COC(c2ccccc2O)C(O)C1O',
    'homolog_in': 'CCCCCC(=O)O', 'homolog_out': 'CCCCCC(=O)O', 'methyl_C_aliph': 'CCCC(=O)O',
    'demethyl_C_aliph': 'CC(C)CC(=O)O', 'hydrate_CC': 'CC=CCC(=O)O', 'dehydrate': 'CC(O)CCC(=O)O',
    'shift_CC': 'C=CCCC(=O)O', 'methylenedioxy': 'COc1cc(C=O)ccc1O', 'demethylenedioxy': 'O=Cc1ccc2c(c1)OCO2',
    'tigloyl_O': 'OCC1CCCCC1', 'detigloyl': 'CC=C(C)C(=O)OCC1CCCCC1', 'senecioyl_O': 'OCC1CCCCC1',
    'desenecioyl': 'CC(C)=CC(=O)OCC1CCCCC1', 'isovaleryl_O': 'OCC1CCCCC1', 'deisovaleryl': 'CC(C)CC(=O)OCC1CCCCC1',
    'sinapoyl_O': 'OCC1CCCCC1', 'desinapoyl': 'COc1cc(C=CC(=O)OCC2CCCCC2)cc(OC)c1O', 'vanilloyl_O': 'OCC1CCCCC1',
    'devanilloyl': 'COc1cc(C(=O)OCC2CCCCC2)ccc1O', 'hbenzoyl_O': 'OCC1CCCCC1', 'dehbenzoyl': 'O=C(OCC1CCCCC1)c1ccc(O)cc1',
}


# ------------------------------------------------------------------------------------------------ применение правил
def delta_mass(d: Dict[str, int]) -> float:
    return float(sum(chem.MASS[e] * n for e, n in d.items()))


@lru_cache(maxsize=None)
def _rxn(smarts: str):
    from rdkit.Chem import AllChem

    return AllChem.ReactionFromSmarts(smarts)


def apply_rule(mol, name: str, rules: Dict = R1, max_products: int = 64) -> list:
    """Продукты одного правила во всех местах применения (санитизированные, уникальные по SMILES)."""
    from rdkit import Chem

    try:
        prods = _rxn(rules[name][0]).RunReactants((mol,))
    except Exception:
        return []
    out, seen = [], set()
    for p in prods:
        m = p[0]
        try:
            Chem.SanitizeMol(m)
            s = Chem.MolToSmiles(m)
        except Exception:
            continue
        if s in seen:
            continue
        seen.add(s)
        out.append(m)
        if len(out) >= max_products:
            break
    return out


def formula_delta(parent_formula: str, child_formula: str) -> Dict[str, int]:
    a, b = chem.parse_formula(parent_formula) or {}, chem.parse_formula(child_formula) or {}
    d = {e: b.get(e, 0) - a.get(e, 0) for e in set(a) | set(b)}
    return {e: v for e, v in d.items() if v}


def check_rules(rules: Dict = R1, probes: Dict = PROBES) -> dict:
    """Каждое правило на своей пробе: применимо и сдвиг формулы равен объявленному. → {имя: 'ok' | причина}."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula

    out = {}
    for name, (_, d) in rules.items():
        smi = probes.get(name)
        if smi is None:
            out[name] = "нет пробы"
            continue
        m = Chem.MolFromSmiles(smi)
        prods = apply_rule(m, name, rules, 8)
        if not prods:
            out[name] = "не применилось"
            continue
        want = {e: v for e, v in d.items() if v}
        got = [formula_delta(CalcMolFormula(m), CalcMolFormula(p)) for p in prods]
        out[name] = "ok" if all(g == want for g in got) else f"сдвиг {got[0]} ≠ {want}"
    return out


@lru_cache(maxsize=8)
def _combos(rules_id: int, max_steps: int) -> Tuple[Tuple[Tuple[str, ...], ...], np.ndarray]:
    rules = _RULESETS[rules_id]
    names = sorted(rules)
    out = [((n,), delta_mass(rules[n][1])) for n in names]
    if max_steps >= 2:
        for a, b in itertools.product(names, names):     # упорядоченные пары: место для b может создать a
            out.append(((a, b), delta_mass(rules[a][1]) + delta_mass(rules[b][1])))
    return tuple(c for c, _ in out), np.array([m for _, m in out], np.float64)


_RULESETS: Dict[int, Dict] = {}


def _rid(rules: Dict) -> int:
    i = id(rules)
    _RULESETS.setdefault(i, rules)
    return i


def matching(delta: float, tol: float, max_steps: int = 2, rules: Dict = R1) -> List[Tuple[str, ...]]:
    """Одиночные правила и упорядоченные пары со сдвигом массы Δ ± tol (сначала одиночные, затем по |отклонению|)."""
    combos, mass = _combos(_rid(rules), max_steps)
    ok = np.flatnonzero(np.abs(mass - delta) <= tol)
    return [combos[i] for i in sorted(ok, key=lambda i: (len(combos[i]), abs(mass[i] - delta), combos[i]))]


def _std(m, keyfn=None) -> Optional[Tuple[str, str, str, float]]:
    """(стандартизованный SMILES, ключ, формула, масса) или None. Ключ — keyfn(SMILES), по умолчанию ключ v14 пула
    (chem.score_key: канонизация таутомера — 0.05–0.4 с на полифенол); chem.raw_key — стандартный IK14 (~5 мс)."""
    from rdkit import Chem

    try:
        s = Chem.MolToSmiles(m)
    except Exception:
        return None
    std = chem.standardize_smiles(s)
    if std is None:
        return None
    k = (keyfn or chem.score_key)(std)
    p = chem.mol_props(std)
    if k is None or p is None:
        return None
    return std, k, p[0], p[1]


def derive_r(smiles: str, delta: float, tol: float = 0.004, max_steps: int = 2, rules: Dict = R1,
             max_products: int = 300, per_rule: int = 64, per_rule2: int = 16, step_cap: int = 32, budget: int = 2000,
             exclude_keys: Iterable[str] = (), keyfn=None) -> List[dict]:
    """Продукты правок родителя со сдвигом массы Δ ± tol: [{smiles, key, formula, mass, combo}], дедуп по ключу,
    без родителя и exclude_keys. Порядок дешёвых фильтров: канонический SMILES (дубли мест) → точная масса продукта против
    массы родителя + Δ → стандартизация и ключ v14 (канонизация таутомера — самое дорогое, только у прошедших)."""
    from rdkit import Chem
    from rdkit.Chem.rdMolDescriptors import CalcExactMolWt

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    pp = _std(mol, keyfn)
    if pp is None:
        return []
    target = pp[3] + delta
    seen = set(exclude_keys) | {pp[1]}
    seen_smi = {Chem.MolToSmiles(mol)}
    out: List[dict] = []
    for combo in matching(delta, tol, max_steps, rules):
        mols = [mol]
        for depth, name in enumerate(combo):
            nxt: Dict[str, object] = {}
            for m in mols[:step_cap]:
                for p in apply_rule(m, name, rules, per_rule if depth == 0 else per_rule2):
                    nxt.setdefault(Chem.MolToSmiles(p), p)
                budget -= 1
                if budget <= 0:
                    break
            mols = list(nxt.values())
            if not mols or budget <= 0:
                break
        for m in mols:
            s = Chem.MolToSmiles(m)
            if s in seen_smi:
                continue
            seen_smi.add(s)
            try:
                if abs(CalcExactMolWt(m) - target) > tol:
                    continue
            except Exception:
                continue
            r = _std(m, keyfn)
            if r is None or r[1] in seen or abs(r[3] - target) > tol:
                continue
            seen.add(r[1])
            out.append(dict(smiles=r[0], key=r[1], formula=r[2], mass=r[3], combo="+".join(combo)))
            if len(out) >= max_products:
                return out
        if budget <= 0:
            break
    return out


def neighbors(smiles: str, rules: Dict = R1, per_rule: int = 16, keyfn=None) -> Dict[str, Tuple[str, str]]:
    """Окрестность на один шаг всеми правилами: {ключ: (SMILES, правило)} без самой молекулы; ключ — keyfn
    (по умолчанию ключ v14; для массовых проверок — стандартизованный SMILES или стандартный IK14)."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return {}
    me = _std(mol, keyfn)
    out: Dict[str, Tuple[str, str]] = {}
    for name in sorted(rules):
        for p in apply_rule(mol, name, rules, per_rule):
            r = _std(p, keyfn)
            if r is None or (me is not None and r[1] == me[1]):
                continue
            out.setdefault(r[1], (r[0], name))
    return out


def closure_check(smiles: str, rules: Dict = R1, per_rule: int = 8) -> Dict[str, bool]:
    """T → P (правило) → T (обратное): {правило: истинная восстановлена} для применимых к T правил."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles)
    me = _std(mol) if mol is not None else None
    if me is None:
        return {}
    out = {}
    for name in sorted(rules):
        prods = apply_rule(mol, name, rules, per_rule)
        if not prods:
            continue
        ok = False
        for p in prods:
            for inv in INVERSE.get(name, []):
                if inv not in rules:
                    continue
                if any((_std(q) or (None, None))[1] == me[1] for q in apply_rule(p, inv, rules, 64)):
                    ok = True
                    break
            if ok:
                break
        out[name] = ok
    return out


def summarize_products(prods: Sequence[dict], truth_key: str | None, truth_formula: str | None = None) -> dict:
    keys = [p["key"] for p in prods]
    return dict(n=len(prods), hit=bool(truth_key in keys) if truth_key else False,
                n_same_formula=int(sum(p["formula"] == truth_formula for p in prods)) if truth_formula else None)
