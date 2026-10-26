"""Синтетический RowCache для тестов."""
from __future__ import annotations

import numpy as np
import pandas as pd

from casmi import io
from casmi.library import RowCache, SpectraStore
from casmi.spectrum import prep_spectrum


def make_cache(rows: pd.DataFrame, peaks: list[tuple[list, list]]) -> RowCache:
    """rows: колонки кэша (без n_peaks); peaks[i] = (mzs, intensities) строки i."""
    rows = rows.reset_index(drop=True).copy()
    rows["n_peaks"] = [len(p[0]) for p in peaks]
    rows.index.name = "row_id"
    offs, bins, ws = [0], [], []
    for (mz, it), pmz in zip(peaks, rows[io.C_PMZ]):
        s = prep_spectrum(mz, it, pmz)
        if s is not None:
            bins.append(s[0])
            ws.append(s[1])
        offs.append(offs[-1] + (0 if s is None else len(s[0])))
    store = SpectraStore(np.array(offs, np.int64),
                         np.concatenate(bins) if bins else np.zeros(0, np.int64),
                         np.concatenate(ws) if ws else np.zeros(0))
    return RowCache(rows, store)


# ---- E2-BANKS: синтетические источники банков кандидатов Engine 2 (scripts/build_e2_banks.py) ----
# COCONUT: (identifier, canonical_smiles, np_likeness, ожидание: причина отказа или «keep»); строки train — отдельно
BANK_QUERCETIN = "O=c1c(O)c(-c2ccc(O)c(O)c2)oc2cc(O)cc(O)c12"
BANK_IBU = ("CC(C)Cc1ccc([C@H](C)C(=O)O)cc1", "CC(C)Cc1ccc([C@@H](C)C(=O)O)cc1")   # один ik14, np_likeness 0.3 / 0.9
BANK_COCO = [
    ("CNP0000001.1", BANK_QUERCETIN, 0.5, "keep"),
    ("CNP0000002.1", "CC(=O)Oc1ccccc1C(=O)O.Cl", 0.1, "keep"),          # соль: крупнейший фрагмент — аспирин
    ("CNP0000003.1", "C[N+](C)(C)C", 0.2, "charged"),
    ("CNP0000004.1", "CCO", 0.2, "heavy"),
    ("CNP0000005.1", "CCCCC", 0.2, "mass"),
    ("CNP0000006.1", "C" * 130, 0.2, "heavy"),                           # и тяжёлых атомов, и массы больше нормы
    ("CNP0000007.1", "C1CC((", 0.2, "parse"),
    ("CNP0000008.1", BANK_IBU[0], 0.3, "keep"),                          # проигрывает дубль ключа (0.3 < 0.9)
    ("CNP0000009.1", BANK_IBU[1], 0.9, "keep"),
    ("CNP0000011.1", "COc1cc(C=O)ccc1O", float("nan"), "keep"),          # np_likeness NaN → 0
]
BANK_PALMITIC, BANK_OLEIC = "CCCCCCCCCCCCCCCC(=O)O", "CCCCCCCC/C=C\\CCCCCCCC(=O)O"


def _bank_good(smi: str) -> bool:
    """Структура проходит норму COCONUT (5–120 тяжёлых атомов, 100–1300 Да, без заряда)."""
    from rdkit import Chem
    from rdkit.Chem.Descriptors import ExactMolWt
    from rdkit.Chem.rdMolDescriptors import CalcMolFormula
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None or "." in smi:
        return False
    f = CalcMolFormula(m)
    return 5 <= m.GetNumHeavyAtoms() <= 120 and 100 <= ExactMolWt(m) <= 1300 and "+" not in f and "-" not in f


def bank_train_picks(train_smiles) -> tuple[str, str]:
    """Две разные структуры train, годные для COCONUT: первая — строка COCONUT, вторая — запись ChEBI (обе — в train)."""
    good = list(dict.fromkeys(s for s in train_smiles if _bank_good(s)))
    assert len(good) >= 2, good
    return good[0], good[1]


def _sdf_record(smi: str | None, fields: dict, molblock: str | None = None) -> str:
    from rdkit import Chem
    mb = molblock if molblock is not None else Chem.MolToMolBlock(Chem.MolFromSmiles(smi))
    body = mb.rstrip("\n") + "\n\n" + "".join(f"> <{k}>\n{v}\n\n" for k, v in fields.items())
    return body + "$$$$\n"


def write_bank_sources(d, train_smiles) -> dict:
    """Синтетические источники банков (как официальные файлы): coconut_csv-09-2026.zip (один CSV-член; лишняя колонка
    name с запятой и переводом строки в кавычках), chebi.sdf.gz (поля ChEBI ID / STAR / SMILES) и LMSD.sdf.zip (член
    structures.sdf, поле LM_ID). → {имя: путь}. Ожидания — BANK_COCO, bank_chebi(), bank_lmsd()."""
    import gzip
    import zipfile
    from pathlib import Path
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    tr_coco, _ = bank_train_picks(train_smiles)
    rows = BANK_COCO + [("CNP0000010.1", tr_coco, 0.4, "in_train")]
    csv = pd.DataFrame({"identifier": [r[0] for r in rows], "canonical_smiles": [r[1] for r in rows],
                        "name": ['quercetin, "flavonol"\nsecond line'] + [f"n{i}" for i in range(len(rows) - 1)],
                        "np_likeness": [r[2] for r in rows]}).to_csv(index=False)
    paths = {"coconut": d / "coconut_csv-09-2026.zip", "chebi": d / "chebi.sdf.gz", "lmsd": d / "LMSD.sdf.zip"}
    with zipfile.ZipFile(paths["coconut"], "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("coconut_csv-09-2026.csv", csv)
    with gzip.open(paths["chebi"], "wt", encoding="utf-8") as f:
        for sid, smi, star, _, mb in bank_chebi(train_smiles):
            f.write(_sdf_record(smi, {"ChEBI ID": sid, "ChEBI NAME": f"name of {sid}", "STAR": star, "SMILES": smi},
                                molblock=mb))
    with zipfile.ZipFile(paths["lmsd"], "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("structures.sdf", "".join(_sdf_record(smi, {"LM_ID": lid, "SMILES": smi}) for lid, smi, _ in bank_lmsd()))
    return paths


def bank_chebi(train_smiles) -> list[tuple]:
    """Записи ChEBI: (ChEBI ID, SMILES поля, STAR, ожидание, молблок или None — из SMILES)."""
    _, tr_chebi = bank_train_picks(train_smiles)
    garbage = "garbage\n\nnot a molblock\nM  END"
    return [("CHEBI:3", "*OC(C)CC(*)=O", 2, "dummy", None),
            ("CHEBI:4", "[13CH3]C(=O)O", 3, "isotope", None),
            ("CHEBI:5", "O=S(=O)(O)O", 3, "no_carbon", None),
            ("CHEBI:6", "CC(=O)[O-].[Na+]", 3, "keep:CC(=O)O", None),       # органический фрагмент, нейтрализован
            ("CHEBI:7", "OCC(O)CO", 1, "star_lt2", None),
            ("CHEBI:8", "OC(=O)CCC(=O)O", 2, "keep:O=C(O)CCC(=O)O", garbage),   # молблок испорчен → поле SMILES
            ("CHEBI:9", BANK_QUERCETIN, 3, "in_coco", None),
            ("CHEBI:10", tr_chebi, 3, "in_train", None),
            ("CHEBI:100", "[NH3+]c1ccccc1", 2, "dup", None),                 # тот же ключ, 2 звезды — проигрывает
            ("CHEBI:200", "Nc1ccccc1", 3, "keep:Nc1ccccc1", None),
            ("CHEBI:15756", BANK_PALMITIC, 3, "keep:" + BANK_PALMITIC, None)]


def bank_lmsd() -> list[tuple]:
    """Записи LMSD: (LM_ID, SMILES, ожидание)."""
    return [("LMFA01010001", BANK_PALMITIC, "dup"),                         # ключ уже есть у ChEBI — ChEBI выигрывает
            ("LMFA01030002", BANK_OLEIC, "keep:" + BANK_OLEIC)]


# ---- banks_key (scripts/e2banks_key.py): эталонная формула и варианты манифеста банков для тестов цепочки E2-BANKS ----
# список файлов ключа — литералом (= build_e2_banks.BANK_FILES; сверяет test_banks_key_same_everywhere)
BANK_KEY_FILES = ("coco_fp.npy", "coco_mass.npy", "coco_meta.pkl", "fp_bits.npy", "bio_fp.npy", "bio_mass.npy",
                  "bio_meta.pkl")
BANK_VOLATILE = ("downloaded_utc", "last_modified", "etag", "content_length", "final_url")   # поля источника


def banks_key_ref(man: dict) -> str:
    """Эталон banks_key напрямую по формуле (не через e2banks_key): sha256 JSON {"nbits", "files": {файл: sha256}} семи
    файлов банков, sort_keys, separators без пробелов."""
    import hashlib
    import json
    key = {"nbits": man["nbits"], "files": {n: man["files"][n]["sha256"] for n in BANK_KEY_FILES}}
    return hashlib.sha256(json.dumps(key, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def manifest_rerun(man: dict, tag: str = "rerun") -> dict:
    """Копия манифеста банков, как после перезапуска кернела банков с теми же файлами: другие created_utc и у каждого
    источника downloaded_utc / last_modified / etag / content_length / final_url (у LMSD сервер их не отдаёт — None);
    nbits и sha256 файлов те же."""
    import copy
    m = copy.deepcopy(man)
    m["created_utc"] = f"2099-01-01T00:00:00Z {tag}"
    src = m.setdefault("sources", {})
    src.setdefault("lmsd", {})
    for name, s in src.items():
        s.update({k: f"{tag}:{name}:{k}" for k in BANK_VOLATILE})
        if name == "lmsd":
            s.update(last_modified=None, etag=None, content_length=None)
    return m


def manifest_file_changed(man: dict, name: str = "bio_meta.pkl") -> dict:
    """Копия манифеста банков с другим sha256 файла name (другой снимок источника, например LMSD)."""
    import copy
    m = copy.deepcopy(man)
    m["files"][name]["sha256"] = "f" * 64 if m["files"][name]["sha256"] != "f" * 64 else "e" * 64
    return m


# ---- T14: записанные векторы перестановки E006 (tests/fixtures/t14; формат — поле encoding файлов) --------------------
# vectors_gc — блок covered-only сборщика (prepare_kaggle_e006.GL_COVERED_CELL): reorder[] и z[]; vectors_ref — поведение
# модулей перестановки на Kaggle: multi[] = casmi.glr.fuse.rerank_multi, single[] = casmi.icr.fuse.rerank.
T14_FIXTURES = __import__("pathlib").Path(__file__).resolve().parent / "fixtures" / "t14"


def t14_vectors(name: str) -> dict:
    """tests/fixtures/t14/<name>.json.gz → dict (name: vectors_gc | vectors_ref)."""
    import gzip
    import json
    with gzip.open(T14_FIXTURES / f"{name}.json.gz", "rt", encoding="utf-8") as f:
        return json.load(f)


def t14_value(v):
    """Значение вектора → объект Python: null → None, {'float': hex}, {'int': str}, {'bool'}, {'str'}, {'decimal'},
    {'np_float32': hex}, {'np_float64': hex}, {'np_int64': str}."""
    if not isinstance(v, dict):
        return v
    (kind, x), = v.items()
    if kind == "float":
        return float.fromhex(x)
    if kind == "int":
        return int(x)
    if kind == "bool":
        return bool(x)
    if kind == "str":
        return x
    if kind == "decimal":
        from decimal import Decimal
        return Decimal(x)
    if kind == "np_float32":
        return np.float32(float.fromhex(x))
    if kind == "np_float64":
        return np.float64(float.fromhex(x))
    if kind == "np_int64":
        return np.int64(int(x))
    raise ValueError(f"t14_value: {v!r}")


def t14_sim(s):
    """sim вектора: {'by_name': [[имя, значение], ...]} → dict (порядок вставки), {'by_position': [...]} → list,
    null → None."""
    if s is None:
        return None
    (kind, x), = s.items()
    if kind == "by_name":
        return {k: t14_value(v) for k, v in x}
    if kind == "by_position":
        return [t14_value(v) for v in x]
    raise ValueError(f"t14_sim: {s!r}")


def t14_call(fn, args: tuple, kwargs: dict) -> dict:
    """Вызов fn → {'order': ...} или {'raises': имя класса исключения}."""
    try:
        return {"order": list(fn(*args, **kwargs))}
    except Exception as e:  # noqa: BLE001 — сравнивается класс исключения
        return {"raises": type(e).__name__}
